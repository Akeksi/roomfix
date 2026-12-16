"""Peaking-EQ fitting with anti-clustering regularization, simplification, and diagnostics.

`fit` approximates a target correction curve `wanted` (dB on a log-frequency grid `f`)
using at most `n` RBJ peaking biquads. `n` is a maximum budget, not a quota:

1. Exact transfer-function evaluation & analytic Jacobian:
   Every peaking section is evaluated using the exact RBJ Audio EQ Cookbook magnitude
   response (matching `dsp.coeffs`, `dsp.response`, CamillaDSP, Equalizer APO, and the
   native Rust engine) in cancellation-free real arithmetic with an analytic Jacobian.
2. Unified regularized forward selection:
   Each step proposes candidate centers from both sharp residual peaks and 1/3-octave
   smoothed broad bumps, then optimizes with a C1-smooth joint objective combining:
   - weighted response error (1.0 inside [f_lo, f_hi], 0.5 outside);
   - excess opposite-sign cancellation beyond `CANCEL_FREE_DB` (dB);
   - a smooth local target-demand envelope cap on positive and negative gross filter
     envelopes (bounded by `max_boost` / `max_cut`), naturally preventing same-sign
     stacking, concentric Q-ceiling wing-cancellation, and fake opposing boosts inside
     all-cut regions while preserving legitimate peak-next-to-dip and M-shaped targets;
   - a mild gain ridge to break flat collinear directions.
   Fitting stops early when no candidate improves weighted RMS by at least
   `MIN_RMS_GAIN_DB` (0.02 dB) or localized 1/3-octave RMS by at least
   `MIN_LOCAL_GAIN_DB` (0.40 dB, with at least `MIN_LOCAL_GLOBAL_DB` global improvement).
3. Single-tier transfer-function simplification:
   After Q-limit tightening and polishing, merges near-duplicate same-sign filters
   (based on `abs(log2(f1 / f2))` and normalized shape overlap), prunes low-value
   filters, and tests removing strongly overlapping opposing filters, refitting after
   each candidate change and keeping it only when global and localized accuracy remain
   within `MIN_RMS_GAIN_DB` / `MIN_LOCAL_GAIN_DB`.
4. Safety and stability:
   Frequencies are clamped strictly below Nyquist (`0.48 * fs`), final Q strictly obeys
   `q_limit(freq)` at the final center frequency, tiny filters (`< 0.5 dB`) are dropped
   with refit, and every emitted biquad is verified for finite coefficients and strict
   stability (`pole_radius < 0.999999`).
"""
import numpy as np
from scipy.optimize import least_squares

from . import dsp

NEAR_DUPLICATE_OCT = 1.0 / 12  # initial log-frequency near-duplicate threshold (octaves)
MIN_RMS_GAIN_DB = 0.02         # global weighted RMS improvement threshold (dB)
MIN_LOCAL_GAIN_DB = 0.40       # localized 1/3-octave RMS improvement threshold (dB)
MIN_LOCAL_GLOBAL_DB = 0.010    # minimum global RMS improvement when accepted via local gain
LOCAL_OCT = 1.0 / 3            # localized evaluation window width (octaves)
MAX_SIMPLIFY_LOSS_DB = 0.04    # maximum cumulative weighted RMS drift during simplification

CANCEL_FREE_DB = 3.0           # opposite-sign cancellation allowance (gross - |net|, dB)
CANCEL_WEIGHT = 0.03           # weight on squared excess cancellation beyond CANCEL_FREE_DB
ENV_WEIGHT = 0.70              # weight on gross boost/cut exceeding local target demand envelope
ENV_FLAT_OCT = 0.30            # flat local demand radius around target features (octaves)
ENV_TAIL_OCT = 0.25            # Lorentzian skirt decay width beyond ENV_FLAT_OCT (octaves)
ENV_SCALE = 1.35               # skirt-compensation headroom multiplier on local target demand
ENV_FLOOR_DB = 0.20            # small floor on target demand envelope (dB)
GAIN_L2_WEIGHT = 0.003         # mild gain ridge breaking collinear directions

DUP_SHAPE_OVERLAP = 0.55       # normalized shape overlap for near-duplicate same-sign pair
HIGH_SHAPE_OVERLAP = 0.85      # shape overlap flagging same-sign redundancy even > 1/12 oct
OPPOSING_CONTAIN = 0.55        # normalized containment flagging strongly overlapping opposing pair
OPPOSING_SHAPE = 0.50          # normalized shape overlap flagging strongly overlapping opposing pair
OPPOSING_CANCEL_DB = 3.0       # minimum pairwise cancellation (dB) to flag an opposing pair

MIN_START_DB = 0.7             # minimum sharp residual peak to start a candidate
MIN_SMOOTH_START_DB = 0.5      # minimum 1/3-octave smoothed residual to start a candidate
MIN_FILTER_DB = 0.5            # minimum exported filter |gain| (dB)
NYQUIST_FRAC = 0.48            # maximum filter center frequency as a fraction of fs

_K = 10.0 / np.log(10.0)
_LN2 = np.log(2.0)
_EPS_SIGN = 0.05               # smooth sign split half-width (dB)
_EPS_CANC = 0.25               # smooth cancellation corner radius (dB)


def q_limit(freq):
    """Maximum Q allowed at `freq` (Hz): narrow cuts/boosts in the bass, broader above 1 kHz."""
    return float(np.interp(np.log(max(float(freq), 1.0)), np.log([150.0, 1000.0]), [10.0, 3.0]))


def log_distance_octaves(f1, f2):
    """Log-frequency distance in octaves: abs(log2(f1 / f2))."""
    return float(abs(np.log2(float(f1) / float(f2))))


def peaking_db_and_jac(P, fs, f, need_jac=True):
    """Exact RBJ peaking biquad magnitude (dB) and analytic Jacobian wrt (log2_f, gain, log2_q).

    Uses |H(e^{jw})|^2 = (u + a^2 v) / (u + a^{-2} v) with
    u = (cos w - cos w0)^2 = [2 sin((w0+w)/2) sin((w0-w)/2)]^2 and v = (alpha sin w)^2,
    avoiding low-frequency catastrophic cancellation at all sample rates.
    """
    P = np.atleast_2d(np.asarray(P, float))
    n = len(P)
    f = np.asarray(f, float)
    if n == 0:
        z = np.zeros((0, len(f)))
        return (z, np.zeros((0, 3, len(f)))) if need_jac else z

    w0 = (2.0 * np.pi / fs) * (2.0 ** P[:, 0:1])
    gain = P[:, 1:2]
    q = 2.0 ** P[:, 2:3]
    w = (2.0 * np.pi / fs) * f[None, :]

    diff_cos = 2.0 * np.sin(0.5 * (w0 + w)) * np.sin(0.5 * (w0 - w))
    u = diff_cos * diff_cos
    sn0 = np.sin(w0)
    alpha = sn0 / (2.0 * q)
    sin_w = np.sin(w)
    v = (alpha * sin_w) ** 2
    a2 = 10.0 ** (gain / 20.0)
    am2 = 1.0 / a2

    num = np.maximum(u + a2 * v, 1e-300)
    den = np.maximum(u + am2 * v, 1e-300)
    D = 10.0 * np.log10(num / den)
    if not need_jac:
        return D

    inv_n = 1.0 / num
    inv_d = 1.0 / den
    dD_du = _K * (inv_n - inv_d)
    dD_dv = _K * (a2 * inv_n - am2 * inv_d)
    cs0 = np.cos(w0)
    du_dw0 = 2.0 * diff_cos * sn0
    dv_dw0 = 2.0 * (sn0 * cs0 / (4.0 * q * q)) * (sin_w * sin_w)

    dD_dlf = (w0 * _LN2) * (dD_du * du_dw0 + dD_dv * dv_dw0)
    dD_dg = 0.5 * v * (a2 * inv_n + am2 * inv_d)
    dD_dlq = (-2.0 * _LN2) * v * dD_dv
    return D, np.stack([dD_dlf, dD_dg, dD_dlq], axis=1)


def _normalized_overlaps(D, dlog):
    """Pairwise transfer-function bandwidth overlap metrics on a log-frequency grid.

    Returns (shape_overlap, containment, pair_cancel_db):
    - shape_overlap: symmetric cosine similarity of gain-normalized |D_i(f)| shapes.
    - containment: shared normalized area divided by the smaller filter's normalized area.
    - pair_cancel_db: peak pairwise cancellation 2 * min(|D_i(f)|, |D_j(f)|) across f.
    """
    n = len(D)
    if n == 0:
        z = np.zeros((0, 0))
        return z, z, z
    abs_d = np.abs(D)
    peaks = np.maximum(abs_d.max(axis=1, keepdims=True), 1e-12)
    shapes = abs_d / peaks
    weighted = shapes * np.sqrt(np.maximum(dlog, 0.0))[None, :]
    norms = np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-12)
    unit = weighted / norms
    shape_ov = np.clip(unit @ unit.T, 0.0, 1.0)
    area = shapes @ dlog
    shared = np.minimum(shapes[:, None, :], shapes[None, :, :]) @ dlog
    contain = np.clip(shared / np.maximum(np.minimum(area[:, None], area[None, :]), 1e-12), 0.0, 1.0)
    pair_db = 2.0 * np.minimum(abs_d[:, None, :], abs_d[None, :, :]).max(axis=2)
    return shape_ov, contain, pair_db


def _smooth_pos_neg(D):
    """C-infinity split of D into positive and negative envelopes with zero bias at D=0."""
    r = np.sqrt(D * D + _EPS_SIGN * _EPS_SIGN)
    pos_i = 0.5 * (r - _EPS_SIGN + D)
    neg_i = 0.5 * (r - _EPS_SIGN - D)
    dpos_dD = 0.5 * (1.0 + D / r)
    dneg_dD = 0.5 * (D / r - 1.0)
    return pos_i, neg_i, dpos_dD, dneg_dD


class _Fitter:
    def __init__(self, f, wanted, fs, f_lo, f_hi, max_boost, max_cut,
                 cancel_weight, cancel_free_db, env_weight, gain_l2_weight,
                 min_rms_gain, min_local_gain, min_local_global,
                 max_simplify_loss, near_dup_oct):
        self.f = f
        self.wanted = wanted
        self.fs = fs
        self.f_lo = f_lo
        self.f_hi = f_hi
        self.max_boost = max_boost
        self.max_cut = max_cut
        self.cancel_weight = cancel_weight
        self.cancel_free_db = cancel_free_db
        self.env_weight = env_weight
        self.gain_l2_weight = gain_l2_weight
        self.min_rms_gain = min_rms_gain
        self.min_local_gain = min_local_gain
        self.min_local_global = min_local_global
        self.max_simplify_loss = max_simplify_loss
        self.near_dup_oct = near_dup_oct

        self.mask = (f >= f_lo) & (f <= f_hi)
        self.weight = np.where(self.mask, 1.0, 0.5)
        self.lf = np.log2(f)
        self.dlog = np.gradient(self.lf) if len(self.lf) > 1 else np.ones(1)
        dist_mat = np.abs(self.lf[:, None] - self.lf[None, :])
        self.local_mat = ((dist_mat <= LOCAL_OCT / 2.0) & self.mask[None, :]).astype(float)
        self.local_n = np.maximum(self.local_mat.sum(1), 1.0)

        # Smooth local target-demand envelopes (flat within +-ENV_FLAT_OCT, Lorentzian skirt outside)
        excess_d = np.maximum(dist_mat - ENV_FLAT_OCT, 0.0)
        bell = 1.0 / (1.0 + (excess_d / ENV_TAIL_OCT) ** 2)
        w_pos_env = np.max(np.maximum(wanted, 0.0)[None, :] * bell, axis=1)
        w_neg_env = np.max(np.maximum(-wanted, 0.0)[None, :] * bell, axis=1)
        self.cap_pos = np.minimum(ENV_SCALE * w_pos_env + ENV_FLOOR_DB, max_boost)
        self.cap_neg = np.minimum(ENV_SCALE * w_neg_env + ENV_FLOOR_DB, max_cut)

        self._cw = float(np.sqrt(max(cancel_weight, 0.0)))
        self._ew = float(np.sqrt(max(env_weight, 0.0)))
        self._gl2 = float(np.sqrt(max(gain_l2_weight, 0.0)))

    def responses(self, P):
        return peaking_db_and_jac(P, self.fs, self.f, need_jac=False)

    def eq(self, P):
        return self.responses(P).sum(0) if len(P) else np.zeros_like(self.f)

    def wrms(self, P):
        return float(np.sqrt(np.mean(((self.eq(P) - self.wanted) * self.weight) ** 2)))

    def local_rms(self, P):
        e2 = np.where(self.mask, (self.eq(P) - self.wanted) ** 2, 0.0)
        return np.sqrt(self.local_mat @ e2 / self.local_n)

    def bounds_for(self, fk):
        lo = np.array([max(np.log2(fk) - 0.5, np.log2(self.f_lo)), -self.max_cut, np.log2(0.4)])
        hi = np.array([min(np.log2(fk) + 0.5, np.log2(self.f_hi)), self.max_boost, np.log2(q_limit(fk))])
        return lo, np.maximum(hi, lo + 1e-6)

    def tighten_q_bounds(self, P, lo, hi):
        """Enforce q_limit(freq) at each filter's current center frequency."""
        if not len(P):
            return P, hi
        q_hi_now = np.array([np.log2(q_limit(2.0 ** lf_i)) for lf_i in P[:, 0]])
        hi = hi.copy()
        hi[:, 2] = np.maximum(np.minimum(hi[:, 2], q_hi_now), lo[:, 2] + 1e-6)
        P = P.copy()
        P[:, 2] = np.minimum(P[:, 2], hi[:, 2] - 1e-9)
        return P, hi

    def solve(self, P, lo, hi, free=None, max_nfev=30, tol=1e-4):
        m = len(P)
        free = np.ones(m, bool) if free is None else np.asarray(free, bool)
        if not m or not free.any():
            return P
        fixed = self.responses(P[~free])
        fix_sum = fixed.sum(0)
        cw, ew, gl2 = self._cw, self._ew, self._gl2
        if cw or ew:
            fp, fn, _, _ = _smooth_pos_neg(fixed)
            fix_pos, fix_neg = fp.sum(0), fn.sum(0)
        else:
            fix_pos = fix_neg = None
        nf = int(free.sum())
        f, fs, wanted, weight = self.f, self.fs, self.wanted, self.weight
        cf_db, cap_pos, cap_neg = self.cancel_free_db, self.cap_pos, self.cap_neg

        def fun(x):
            Q = x.reshape(nf, 3)
            D = peaking_db_and_jac(Q, fs, f, need_jac=False)
            parts = [(D.sum(0) + fix_sum - wanted) * weight]
            if cw or ew:
                pi, ni, _, _ = _smooth_pos_neg(D)
                pos = pi.sum(0) + fix_pos
                neg = ni.sum(0) + fix_neg
                if cw:
                    diff = pos - neg
                    c_sm = (pos + neg) - np.sqrt(diff * diff + _EPS_CANC * _EPS_CANC)
                    parts.append(cw * weight * np.maximum(c_sm - cf_db, 0.0))
                if ew:
                    parts.append(ew * weight * np.maximum(pos - cap_pos, 0.0))
                    parts.append(ew * weight * np.maximum(neg - cap_neg, 0.0))
            if gl2:
                parts.append(gl2 * Q[:, 1])
            return np.concatenate(parts)

        def jac(x):
            Q = x.reshape(nf, 3)
            D, dD = peaking_db_and_jac(Q, fs, f, need_jac=True)
            parts = [(weight[None, None, :] * dD).reshape(nf * 3, -1).T]
            if cw or ew:
                pi, ni, dp, dn = _smooth_pos_neg(D)
                pos = pi.sum(0) + fix_pos
                neg = ni.sum(0) + fix_neg
                if cw:
                    diff = pos - neg
                    rad = np.sqrt(diff * diff + _EPS_CANC * _EPS_CANC)
                    c_sm = (pos + neg) - rad
                    act = (c_sm > cf_db).astype(float)
                    dC_dD = (1.0 - diff / rad)[None, :] * dp + (1.0 + diff / rad)[None, :] * dn
                    scale = (cw * weight * act)[None, :] * dC_dD
                    parts.append((scale[:, None, :] * dD).reshape(nf * 3, -1).T)
                if ew:
                    sp = (ew * weight * (pos > cap_pos).astype(float))[None, :] * dp
                    sn = (ew * weight * (neg > cap_neg).astype(float))[None, :] * dn
                    parts.append((sp[:, None, :] * dD).reshape(nf * 3, -1).T)
                    parts.append((sn[:, None, :] * dD).reshape(nf * 3, -1).T)
            if gl2:
                J = np.zeros((nf, nf * 3))
                J[np.arange(nf), np.arange(nf) * 3 + 1] = gl2
                parts.append(J)
            return np.vstack(parts)

        lo_f, hi_f = lo[free].ravel(), hi[free].ravel()
        x0 = np.clip(P[free].ravel(), lo_f + 1e-9, hi_f - 1e-9)
        fit = least_squares(fun, x0, jac=jac, bounds=(lo_f, hi_f),
                            ftol=tol, xtol=tol, gtol=tol, max_nfev=max_nfev)
        out = P.copy()
        out[free] = fit.x.reshape(nf, 3)
        return out

    def objective(self, P):
        D = self.responses(P)
        eq = D.sum(0) if len(P) else np.zeros_like(self.f)
        cost = float(np.sum(((eq - self.wanted) * self.weight) ** 2))
        if (self._cw or self._ew) and len(P):
            pi, ni, _, _ = _smooth_pos_neg(D)
            pos, neg = pi.sum(0), ni.sum(0)
            if self._cw:
                diff = pos - neg
                c_sm = (pos + neg) - np.sqrt(diff * diff + _EPS_CANC * _EPS_CANC)
                cost += float(self.cancel_weight
                              * np.sum((self.weight * np.maximum(c_sm - self.cancel_free_db, 0.0)) ** 2))
            if self._ew:
                cost += float(self.env_weight * np.sum((self.weight * np.maximum(pos - self.cap_pos, 0.0)) ** 2))
                cost += float(self.env_weight * np.sum((self.weight * np.maximum(neg - self.cap_neg, 0.0)) ** 2))
        if self._gl2 and len(P):
            cost += float(self.gain_l2_weight * np.sum(P[:, 1] ** 2))
        return cost

    def candidates(self, P):
        resid = np.where(self.mask, self.wanted - self.eq(P), 0.0)
        if self.max_boost < MIN_FILTER_DB:
            resid = np.minimum(resid, 0.0)
        if self.max_cut < MIN_FILTER_DB:
            resid = np.maximum(resid, 0.0)
        smooth_r = np.where(self.mask, (self.local_mat @ resid) / self.local_n, 0.0)
        lf = self.lf

        def pick(vec, min_val, limit):
            a = np.abs(vec)
            left, right = np.r_[a[:1], a[:-1]], np.r_[a[1:], a[-1:]]
            peaks = [int(k) for k in np.argsort(-a, kind="stable")
                     if a[k] >= min_val and a[k] >= left[k] and a[k] >= right[k]]
            chosen = []
            for k in peaks:
                if any(abs(lf[k] - lf[j]) < self.near_dup_oct and vec[j] * vec[k] > 0 for j in chosen):
                    continue
                chosen.append(k)
                if len(chosen) >= limit:
                    break
            return chosen

        idx_raw = pick(resid, MIN_START_DB, 5)
        idx_sm = pick(smooth_r, MIN_SMOOTH_START_DB, 4)
        out, taken = [], []
        for k, src in [(i, resid) for i in idx_raw] + [(i, smooth_r) for i in idx_sm]:
            if any(abs(lf[k] - lf[j]) < self.near_dup_oct and src[k] * resid[j] > 0 for j in taken):
                continue
            taken.append(k)
            val = resid[k] if abs(resid[k]) >= MIN_FILTER_DB else src[k]
            a_, b_ = k, k
            while a_ > 0 and src[a_ - 1] * src[k] > 0 and abs(src[a_ - 1]) > abs(src[k]) / 2.0:
                a_ -= 1
            while b_ < len(self.f) - 1 and src[b_ + 1] * src[k] > 0 and abs(src[b_ + 1]) > abs(src[k]) / 2.0:
                b_ += 1
            bw = max(lf[b_] - lf[a_], 0.1)
            lo, hi = self.bounds_for(self.f[k])
            q_init = np.sqrt(2.0 ** bw) / (2.0 ** bw - 1.0)
            p = np.clip([lf[k], val, np.log2(q_init)], lo + 1e-6, hi - 1e-6)
            out.append((p, lo, hi))
            if len(out) >= 7:
                break
        return out

    def helps(self, before_w, before_loc, after_P):
        aw = self.wrms(after_P)
        if before_w - aw >= self.min_rms_gain:
            return True
        if before_w - aw >= self.min_local_global:
            if float(np.max(before_loc - self.local_rms(after_P))) >= self.min_local_gain:
                return True
        return False

    def forward(self, n):
        P = np.zeros((0, 3))
        lo = np.zeros((0, 3))
        hi = np.zeros((0, 3))
        recycles = 0
        while len(P) < n:
            cands = self.candidates(P)
            if not cands:
                break
            cur_w, cur_loc, cur_obj = self.wrms(P), self.local_rms(P), self.objective(P)
            scored = []
            for p, plo, phi in cands:
                P2, lo2, hi2 = np.vstack([P, p]), np.vstack([lo, plo]), np.vstack([hi, phi])
                free = np.zeros(len(P2), bool)
                free[-1] = True
                P2 = self.solve(P2, lo2, hi2, free, max_nfev=15, tol=1e-3)
                scored.append((self.objective(P2), P2, lo2, hi2))
            scored.sort(key=lambda t: t[0])

            accepted = False
            for _, P2, lo2, hi2 in scored[:4]:
                fc_new = P2[-1, 0]
                near = np.abs(P2[:, 0] - fc_new) <= 1.25
                near[-1] = True
                P2 = self.solve(P2, lo2, hi2, near, max_nfev=20, tol=1e-4)
                if len(P2) > int(near.sum()):
                    P2 = self.solve(P2, lo2, hi2, max_nfev=12, tol=5e-4)
                if self.helps(cur_w, cur_loc, P2) and self.objective(P2) < cur_obj - 1e-3:
                    P, lo, hi = P2, lo2, hi2
                    accepted = True
                    break
            if not accepted:
                break
            if recycles < 3 and len(P) >= 2:
                dead = np.abs(P[:, 1]) < MIN_FILTER_DB * 0.9
                if dead.any():
                    recycles += 1
                    P, lo, hi = P[~dead], lo[~dead], hi[~dead]
                    if len(P):
                        P = self.solve(P, lo, hi, max_nfev=20, tol=1e-4)
        if len(P):
            P, hi = self.tighten_q_bounds(P, lo, hi)
            P = self.solve(P, lo, hi, max_nfev=40, tol=1e-5)
        return P, lo, hi

    def simplify(self, P, lo, hi, max_trials=28):
        """Merge near-duplicate same-sign pairs, prune low-value filters, and resolve redundant opposing pairs."""
        if not len(P):
            return P, lo, hi
        ref_w, ref_loc = self.wrms(P), self.local_rms(P)
        trials = 0
        while trials < max_trials and len(P):
            small = np.abs(P[:, 1]) < MIN_FILTER_DB
            if small.any():
                P, lo, hi = P[~small], lo[~small], hi[~small]
                if len(P):
                    P = self.solve(P, lo, hi, max_nfev=30, tol=1e-5)
                continue

            cur_w, cur_loc = self.wrms(P), self.local_rms(P)
            D = self.responses(P)
            shape_ov, contain, pair_db = _normalized_overlaps(D, self.dlog)
            m = len(P)
            actions = []

            # Priority 0: Near-duplicate same-sign pairs (merge)
            for i in range(m):
                for j in range(i + 1, m):
                    dist = abs(P[i, 0] - P[j, 0])
                    if P[i, 1] * P[j, 1] > 0 and (
                        (dist < self.near_dup_oct and shape_ov[i, j] >= DUP_SHAPE_OVERLAP)
                        or shape_ov[i, j] >= HIGH_SHAPE_OVERLAP
                    ):
                        actions.append((0, -shape_ov[i, j], ("merge", i, j)))

            # Priority 1: Low-value individual filters (never starved by opposing pairs)
            loo = []
            for i in range(m):
                keep = np.ones(m, bool)
                keep[i] = False
                loo.append((self.wrms(P[keep]) - cur_w, i))
            for delta, i in sorted(loo)[:6]:
                actions.append((1, delta, ("drop", i)))

            # Priority 2: Top strongly overlapping opposite-sign pairs
            opp = []
            for i in range(m):
                for j in range(i + 1, m):
                    if P[i, 1] * P[j, 1] < 0 and (
                        contain[i, j] >= OPPOSING_CONTAIN or shape_ov[i, j] >= OPPOSING_SHAPE
                    ) and pair_db[i, j] >= OPPOSING_CANCEL_DB:
                        weak, strong = (i, j) if abs(P[i, 1]) <= abs(P[j, 1]) else (j, i)
                        opp.append((-pair_db[i, j], weak, strong))
            for neg_c, weak, strong in sorted(opp)[:4]:
                actions.append((2, neg_c, ("drop", weak)))
                actions.append((2, neg_c + 1e-6, ("drop", strong)))

            seen, ordered = set(), []
            for _, _, act in sorted(actions, key=lambda t: (t[0], t[1])):
                if act not in seen:
                    seen.add(act)
                    ordered.append(act)

            changed = False
            for act in ordered:
                trials += 1
                keep = np.ones(m, bool)
                if act[0] == "drop":
                    fc_act = P[act[1], 0]
                    keep[act[1]] = False
                    P2, lo2, hi2 = P[keep], lo[keep], hi[keep]
                else:
                    _, i, j = act
                    wi, wj = abs(P[i, 1]), abs(P[j, 1])
                    fc_act = (wi * P[i, 0] + wj * P[j, 0]) / max(wi + wj, 1e-9)
                    mlo, mhi = self.bounds_for(2.0 ** fc_act)
                    mlo[0] = min(lo[i, 0], lo[j, 0], mlo[0])
                    mhi[0] = max(hi[i, 0], hi[j, 0], mhi[0])
                    mhi = np.maximum(mhi, mlo + 1e-6)
                    merged = np.clip([fc_act, P[i, 1] + P[j, 1], 0.5 * (P[i, 2] + P[j, 2])],
                                     mlo + 1e-6, mhi - 1e-6)
                    keep[[i, j]] = False
                    P2 = np.vstack([P[keep], merged])
                    lo2 = np.vstack([lo[keep], mlo])
                    hi2 = np.vstack([hi[keep], mhi])

                if len(P2):
                    near = np.abs(P2[:, 0] - fc_act) <= 1.5
                    P2 = self.solve(P2, lo2, hi2, near if near.any() else None, max_nfev=25, tol=1e-4)
                new_w, new_loc = self.wrms(P2), self.local_rms(P2)
                if (new_w - cur_w < self.min_rms_gain
                        and new_w - ref_w <= self.max_simplify_loss
                        and float(np.max(new_loc - np.minimum(cur_loc, ref_loc), initial=0.0)) < self.min_local_gain):
                    if len(P2):
                        P2 = self.solve(P2, lo2, hi2, max_nfev=25, tol=1e-4)
                    P, lo, hi = P2, lo2, hi2
                    changed = True
                    break
                if trials >= max_trials:
                    break
            if not changed:
                break
        return P, lo, hi

    def finalize(self, P, lo, hi):
        """Enforce final Q limits at actual center frequencies, drop tiny filters, and polish."""
        while len(P):
            P, hi = self.tighten_q_bounds(P, lo, hi)
            P = self.solve(P, lo, hi, max_nfev=35, tol=1e-5)
            small = np.abs(P[:, 1]) < MIN_FILTER_DB
            if not small.any():
                break
            P, lo, hi = P[~small], lo[~small], hi[~small]
        if len(P):
            P, hi = self.tighten_q_bounds(P, lo, hi)
        return P, lo, hi


def fit(f, wanted, fs, n, f_lo, f_hi, max_boost, max_cut, *,
        cancel_weight=CANCEL_WEIGHT, cancel_free_db=CANCEL_FREE_DB,
        env_weight=ENV_WEIGHT, gain_l2_weight=GAIN_L2_WEIGHT,
        min_rms_gain=MIN_RMS_GAIN_DB, min_local_gain=MIN_LOCAL_GAIN_DB,
        min_local_global=MIN_LOCAL_GLOBAL_DB, max_simplify_loss=MAX_SIMPLIFY_LOSS_DB,
        near_dup_oct=NEAR_DUPLICATE_OCT, simplify=True):
    """Fit at most `n` peaking filters (sorted by ascending frequency) to `wanted` (dB) on `f`."""
    f = np.asarray(f, float)
    wanted = np.asarray(wanted, float)
    fs = float(fs)
    n = int(n)
    if n <= 0 or not np.isfinite(fs) or fs <= 0.0:
        return []
    nyq = 0.5 * fs
    f_lo_eff = max(float(f_lo), 1.0)
    f_hi_eff = min(float(f_hi), NYQUIST_FRAC * fs)
    max_boost = max(float(max_boost), 0.0)
    max_cut = max(float(max_cut), 0.0)
    if f_hi_eff <= f_lo_eff or (max_boost < MIN_FILTER_DB and max_cut < MIN_FILTER_DB):
        return []

    valid = (f > 0.0) & (f < nyq) & np.isfinite(wanted)
    f = f[valid]
    wanted = wanted[valid]
    if not len(f) or not ((f >= f_lo_eff) & (f <= f_hi_eff)).any():
        return []

    fitter = _Fitter(
        f, wanted, fs, f_lo_eff, f_hi_eff, max_boost, max_cut,
        cancel_weight, cancel_free_db, env_weight, gain_l2_weight,
        min_rms_gain, min_local_gain, min_local_global, max_simplify_loss, near_dup_oct,
    )
    P, lo, hi = fitter.forward(n)
    if simplify and len(P):
        P, lo, hi = fitter.simplify(P, lo, hi)
    if len(P):
        P, lo, hi = fitter.finalize(P, lo, hi)

    filters = []
    for lf_i, g_i, lq_i in P:
        freq = round(float(2.0 ** lf_i), 1)
        q = round(min(float(2.0 ** lq_i), q_limit(freq)), 2)
        gain = round(float(g_i), 1)
        if abs(gain) < MIN_FILTER_DB or not (0.0 < freq < nyq) or q <= 0.0:
            continue
        flt = {"type": "Peaking", "freq": freq, "q": q, "gain": gain}
        c = dsp.coeffs(flt, fs)
        if all(np.isfinite(c)) and dsp.pole_radius(flt, fs) < 0.999999:
            filters.append(flt)
    return sorted(filters, key=lambda x: x["freq"])


def diagnose(filters, fs, f, preamp_db=0.0):
    """Evaluate actual biquad transfer-function diagnostics and cascade headroom.

    At each frequency f:
      gross_db(f) = sum_i |filter_db_i(f)|
      net_db(f)   = sum_i filter_db_i(f)  (== combined cascade response in dB)
      cancellation_db(f) = gross_db(f) - |net_db(f)|

    Also evaluates the cascade in processing order:
      - `stage_peaks_db`: peak |H| (dB) after each biquad stage before `preamp_db`
      - `max_intermediate_db`: maximum peak across all intermediate stages before `preamp_db`
      - `max_intermediate_with_preamp_db`: maximum peak across stages when `preamp_db` is first
      - `final_peak_db`: peak of the final combined EQ response (before `preamp_db`)
      - `positive_gain_sum_db`: sum of positive nominal filter gains (diagnostic only)
      - `pairs`: flagged near-duplicate or strongly overlapping opposing pairs
    """
    f = np.asarray(f, float)
    fs = float(fs)
    n = len(filters)
    if n == 0 or len(f) == 0:
        z = np.zeros(len(f))
        return {
            "gross_db": z, "net_db": z, "cancellation_db": z,
            "max_cancellation_db": 0.0, "max_cancellation_hz": 0.0,
            "max_gross_db": 0.0, "stage_peaks_db": [],
            "max_intermediate_db": 0.0,
            "max_intermediate_with_preamp_db": float(preamp_db),
            "final_peak_db": 0.0, "positive_gain_sum_db": 0.0,
            "pairs": [],
        }

    D = np.array([dsp.db(dsp.response([x], fs, f)) for x in filters]).reshape(n, len(f))
    gross = np.abs(D).sum(0)
    net = dsp.db(dsp.response(filters, fs, f))
    canc = np.maximum(gross - np.abs(net), 0.0)

    h = np.ones(len(f), complex)
    stage_peaks = []
    for x in filters:
        h = h * dsp.response([x], fs, f)
        stage_peaks.append(float(np.max(dsp.db(h))))
    max_inter = max(stage_peaks)

    lf = np.log2(np.maximum(f, 1e-12))
    dlog = np.gradient(lf) if len(f) > 1 else np.ones(1)
    shape_ov, contain, pair_db = _normalized_overlaps(D, dlog)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = filters[i], filters[j]
            dist = log_distance_octaves(a["freq"], b["freq"])
            same = a["gain"] * b["gain"] > 0
            if same and ((dist < NEAR_DUPLICATE_OCT and shape_ov[i, j] >= DUP_SHAPE_OVERLAP)
                         or shape_ov[i, j] >= HIGH_SHAPE_OVERLAP):
                kind = "near_duplicate"
            elif not same and (contain[i, j] >= OPPOSING_CONTAIN or shape_ov[i, j] >= OPPOSING_SHAPE) \
                    and pair_db[i, j] >= OPPOSING_CANCEL_DB:
                kind = "opposing"
            else:
                continue
            pairs.append({
                "i": i, "j": j, "kind": kind,
                "distance_oct": dist,
                "shape_overlap": float(shape_ov[i, j]),
                "containment": float(contain[i, j]),
                "pair_cancel_db": float(pair_db[i, j]),
            })

    k = int(np.argmax(canc))
    return {
        "gross_db": gross, "net_db": net, "cancellation_db": canc,
        "max_cancellation_db": float(canc[k]), "max_cancellation_hz": float(f[k]),
        "max_gross_db": float(gross.max()),
        "stage_peaks_db": stage_peaks,
        "max_intermediate_db": float(max_inter),
        "max_intermediate_with_preamp_db": float(max_inter + float(preamp_db)),
        "final_peak_db": float(net.max()),
        "positive_gain_sum_db": float(sum(x["gain"] for x in filters if x["gain"] > 0)),
        "pairs": pairs,
    }
