"""Peaking-EQ fitting with anti-clustering regularization, simplification, and diagnostics.

`fit` approximates a target correction curve `wanted` (dB on a log-frequency grid `f`)
using at most `n` RBJ peaking biquads. `n` is a maximum budget, not a quota:

1. Exact transfer-function evaluation & analytic Jacobian:
   Every peaking section is evaluated using the exact RBJ Audio EQ Cookbook magnitude
   response (matching `dsp.coeffs`, `dsp.response`, CamillaDSP, Equalizer APO, and the
   native Rust engine) in cancellation-free real arithmetic with an analytic Jacobian.
2. Regularized forward selection:
   Each step proposes candidate centers from both sharp residual peaks and 1/3-octave
   smoothed broad residual bumps, evaluates top candidates, and performs local + global
   joint least-squares optimization with:
   - a smooth excess-cancellation penalty beyond `CANCEL_FREE_DB` (dB), suppressing
     pathological opposing clusters while leaving legitimate adjacent boost/cut skirts
     essentially untouched;
   - a smooth gross-envelope penalty preventing same-sign filter stacking from bypassing
     `max_boost` or `max_cut`;
   - a small gain ridge to break collinear directions;
   - a concentric-opposing guard preventing a broad opposing filter from sitting right on
     top of a narrower filter (`< 1/12` oct) purely to circumvent the frequency-dependent
     Q ceiling.
   Fitting stops early when no candidate improves weighted RMS by at least
   `MIN_RMS_GAIN_DB` (0.02 dB) or localized 1/3-octave RMS by at least
   `MIN_LOCAL_GAIN_DB` (0.30 dB, with positive global improvement).
3. Transfer-function-aware simplification:
   Evaluates pairwise log-frequency distance `abs(log2(f1 / f2))`, scale-invariant
   normalized bandwidth overlap, bandwidth containment, and pairwise cancellation.
   Merges near-duplicate same-sign filters, resolves concentric or strongly overlapping
   opposing filters, and prunes low-value filters, refitting after each candidate change
   and accepting it only when global and localized accuracy remain within tight tolerances.
4. Safety and stability:
   Frequency bounds are clamped strictly below Nyquist (`0.48 * fs`), final Q values
   strictly obey `q_limit(freq)` at the final center frequency, tiny filters (`< 0.5 dB`)
   are dropped and the remaining filters refitted, and every emitted biquad is verified
   for finite coefficients and strict stability (`pole_radius < 0.999999`).
"""
import numpy as np
from scipy.optimize import least_squares

from . import dsp

NEAR_DUPLICATE_OCT = 1.0 / 12  # initial log-frequency near-duplicate threshold (octaves)
MIN_RMS_GAIN_DB = 0.02         # global weighted RMS improvement threshold (dB)
MIN_LOCAL_GAIN_DB = 0.30       # localized 1/3-octave RMS improvement threshold (dB)
MIN_LOCAL_GLOBAL_DB = 0.005    # minimum global RMS improvement when accepted via local gain
LOCAL_OCT = 1.0 / 3            # localized evaluation window width (octaves)
MAX_SIMPLIFY_LOSS_DB = 0.05    # maximum cumulative weighted RMS drift during simplification
CANCEL_FREE_DB = 3.0           # opposite-sign cancellation allowance (gross - |net|, dB)
CANCEL_WEIGHT = 0.03           # weight on squared excess cancellation beyond CANCEL_FREE_DB
GROSS_BOUND_WEIGHT = 0.05      # weight preventing stacked gross boost/cut exceeding limits
GAIN_L2_WEIGHT = 0.002         # mild gain ridge breaking collinear directions
DUP_SHAPE_OVERLAP = 0.55       # normalized shape overlap for near-duplicate same-sign pair
HIGH_SHAPE_OVERLAP = 0.85      # shape overlap flagging same-sign redundancy even > 1/12 oct
OPPOSING_CONTAIN = 0.55        # normalized containment flagging strongly overlapping opposing pair
OPPOSING_SHAPE = 0.50          # normalized shape overlap flagging strongly overlapping opposing pair
OPPOSING_CANCEL_DB = 2.0       # minimum pairwise cancellation (dB) to flag an opposing pair
CONCENTRIC_CONTAIN = 0.75      # containment threshold for concentric Q-cheating opposing pairs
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
    - containment: shared normalized area divided by the smaller filter's normalized area
      (detects a narrow filter nested inside a broader filter's passband).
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


def _is_concentric_opposing(lf_i, g_i, q_i, lf_j, g_j, q_j, contain_ij, pair_db_ij,
                            near_dup_oct=NEAR_DUPLICATE_OCT):
    """Whether opposite-sign filters (i, j) form a concentric Q-cheating / dipole pair.

    Distinguishes pathological wing-cancellation (strong narrow filter + weaker broader
    or equal-Q opposing filter at virtually the same center frequency) from a legitimate
    narrow feature riding on a much broader opposing shelf (where the strong filter has
    much lower Q than the weak filter).
    """
    if g_i * g_j >= 0.0:
        return False
    if abs(lf_i - lf_j) >= near_dup_oct:
        return False
    if contain_ij < CONCENTRIC_CONTAIN or pair_db_ij < OPPOSING_CANCEL_DB:
        return False
    if abs(g_i) > abs(g_j) or (abs(g_i) == abs(g_j) and q_i >= q_j):
        q_strong, q_weak = q_i, q_j
    else:
        q_strong, q_weak = q_j, q_i
    return q_strong >= 0.85 * q_weak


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
                 cancel_weight, cancel_free_db, gross_bound_weight, gain_l2_weight,
                 min_rms_gain, min_local_gain, max_simplify_loss, near_dup_oct):
        self.f = f
        self.wanted = wanted
        self.fs = fs
        self.f_lo = f_lo
        self.f_hi = f_hi
        self.max_boost = max_boost
        self.max_cut = max_cut
        self.cancel_weight = cancel_weight
        self.cancel_free_db = cancel_free_db
        self.gross_bound_weight = gross_bound_weight
        self.gain_l2_weight = gain_l2_weight
        self.min_rms_gain = min_rms_gain
        self.min_local_gain = min_local_gain
        self.max_simplify_loss = max_simplify_loss
        self.near_dup_oct = near_dup_oct

        self.mask = (f >= f_lo) & (f <= f_hi)
        self.weight = np.where(self.mask, 1.0, 0.5)
        self.lf = np.log2(f)
        self.dlog = np.gradient(self.lf) if len(self.lf) > 1 else np.ones(1)
        self.local_mat = ((np.abs(self.lf[:, None] - self.lf[None, :]) <= LOCAL_OCT / 2.0)
                          & self.mask[None, :]).astype(float)
        self.local_n = np.maximum(self.local_mat.sum(1), 1.0)

        self._cw = float(np.sqrt(max(cancel_weight, 0.0)))
        self._gbw = float(np.sqrt(max(gross_bound_weight, 0.0)))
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

    def solve(self, P, lo, hi, free=None, max_nfev=30, tol=1e-4):
        m = len(P)
        free = np.ones(m, bool) if free is None else np.asarray(free, bool)
        if not m or not free.any():
            return P
        fixed = self.responses(P[~free])
        fix_sum = fixed.sum(0)
        cw, gbw, gl2 = self._cw, self._gbw, self._gl2
        if cw or gbw:
            fp, fn, _, _ = _smooth_pos_neg(fixed)
            fix_pos, fix_neg = fp.sum(0), fn.sum(0)
        else:
            fix_pos = fix_neg = None
        nf = int(free.sum())
        f, fs, wanted, weight = self.f, self.fs, self.wanted, self.weight
        cf_db, max_boost, max_cut = self.cancel_free_db, self.max_boost, self.max_cut

        def fun(x):
            Q = x.reshape(nf, 3)
            D = peaking_db_and_jac(Q, fs, f, need_jac=False)
            parts = [(D.sum(0) + fix_sum - wanted) * weight]
            if cw or gbw:
                pi, ni, _, _ = _smooth_pos_neg(D)
                pos = pi.sum(0) + fix_pos
                neg = ni.sum(0) + fix_neg
                if cw:
                    diff = pos - neg
                    c_sm = (pos + neg) - np.sqrt(diff * diff + _EPS_CANC * _EPS_CANC)
                    parts.append(cw * weight * np.maximum(c_sm - cf_db, 0.0))
                if gbw:
                    parts.append(gbw * weight * np.maximum(pos - max_boost, 0.0))
                    parts.append(gbw * weight * np.maximum(neg - max_cut, 0.0))
            if gl2:
                parts.append(gl2 * Q[:, 1])
            return np.concatenate(parts)

        def jac(x):
            Q = x.reshape(nf, 3)
            D, dD = peaking_db_and_jac(Q, fs, f, need_jac=True)
            parts = [(weight[None, None, :] * dD).reshape(nf * 3, -1).T]
            if cw or gbw:
                pi, ni, dp, dn = _smooth_pos_neg(D)
                pos = pi.sum(0) + fix_pos
                neg = ni.sum(0) + fix_neg
                if cw:
                    diff = pos - neg
                    rad = np.sqrt(diff * diff + _EPS_CANC * _EPS_CANC)
                    c_sm = (pos + neg) - rad
                    act = (c_sm > cf_db).astype(float)
                    dc_dpos = 1.0 - diff / rad
                    dc_dneg = 1.0 + diff / rad
                    dC_dD = dc_dpos[None, :] * dp + dc_dneg[None, :] * dn
                    scale = (cw * weight * act)[None, :] * dC_dD
                    parts.append((scale[:, None, :] * dD).reshape(nf * 3, -1).T)
                if gbw:
                    act_p = (pos > max_boost).astype(float)
                    act_n = (neg > max_cut).astype(float)
                    sp = (gbw * weight * act_p)[None, :] * dp
                    sn = (gbw * weight * act_n)[None, :] * dn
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
        if (self._cw or self._gbw) and len(P):
            pi, ni, _, _ = _smooth_pos_neg(D)
            pos, neg = pi.sum(0), ni.sum(0)
            if self._cw:
                diff = pos - neg
                c_sm = (pos + neg) - np.sqrt(diff * diff + _EPS_CANC * _EPS_CANC)
                cost += float(self.cancel_weight
                              * np.sum((self.weight * np.maximum(c_sm - self.cancel_free_db, 0.0)) ** 2))
            if self._gbw:
                cost += float(self.gross_bound_weight
                              * np.sum((self.weight * np.maximum(pos - self.max_boost, 0.0)) ** 2))
                cost += float(self.gross_bound_weight
                              * np.sum((self.weight * np.maximum(neg - self.max_cut, 0.0)) ** 2))
        if self._gl2 and len(P):
            cost += float(self.gain_l2_weight * np.sum(P[:, 1] ** 2))
        return cost

    def _count_concentric_opposing(self, P):
        if len(P) < 2:
            return 0
        D = self.responses(P)
        _, contain, pair_db = _normalized_overlaps(D, self.dlog)
        qs = 2.0 ** P[:, 2]
        cnt = 0
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                if not _is_concentric_opposing(P[i, 0], P[i, 1], qs[i], P[j, 0], P[j, 1], qs[j],
                                               contain[i, j], pair_db[i, j], self.near_dup_oct):
                    continue
                # Distinguish wing-cancellation cheating Q_max (broader/weaker filter's sign
                # is unsupported by `wanted` in its passband) from a legitimate M-shaped
                # response (e.g. a narrow dip inside a genuine broader boost).
                weak = i if abs(P[i, 1]) <= abs(P[j, 1]) else j
                in_band = (np.abs(D[weak]) >= 0.3 * abs(P[weak, 1])) & self.mask
                if in_band.any():
                    support = float(np.max(np.sign(P[weak, 1]) * self.wanted[in_band]))
                    if support >= MIN_FILTER_DB:
                        continue
                cnt += 1
        return cnt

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
        if before_w - aw >= MIN_LOCAL_GLOBAL_DB:
            aloc = self.local_rms(after_P)
            if float(np.max(before_loc - aloc)) >= self.min_local_gain:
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
            cur_w = self.wrms(P)
            cur_loc = self.local_rms(P)
            cur_obj = self.objective(P)
            cur_conc = self._count_concentric_opposing(P)
            scored = []
            for p, plo, phi in cands:
                P2 = np.vstack([P, p])
                lo2 = np.vstack([lo, plo])
                hi2 = np.vstack([hi, phi])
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
                if self._count_concentric_opposing(P2) > cur_conc:
                    continue
                if self.helps(cur_w, cur_loc, P2) and self.objective(P2) < cur_obj - 1e-3:
                    P, lo, hi = P2, lo2, hi2
                    accepted = True
                    break
            if not accepted:
                break
            # Recycle any filter that collapsed below MIN_FILTER_DB so budget isn't wasted
            if recycles < 3 and len(P) >= 2:
                dead = np.abs(P[:, 1]) < MIN_FILTER_DB * 0.9
                if dead.any():
                    recycles += 1
                    P, lo, hi = P[~dead], lo[~dead], hi[~dead]
                    if len(P):
                        P = self.solve(P, lo, hi, max_nfev=20, tol=1e-4)
        if len(P):
            P = self.solve(P, lo, hi, max_nfev=40, tol=1e-5)
        return P, lo, hi

    def simplify(self, P, lo, hi, max_trials=28):
        if not len(P):
            return P, lo, hi
        ref_w, ref_loc = self.wrms(P), self.local_rms(P)
        trials = 0
        while trials < max_trials and len(P):
            cur_w, cur_loc = self.wrms(P), self.local_rms(P)
            D = self.responses(P)
            shape_ov, contain, pair_db = _normalized_overlaps(D, self.dlog)
            cur_canc = float((np.abs(D).sum(0) - np.abs(D.sum(0))).max())
            qs = 2.0 ** P[:, 2]
            m = len(P)
            actions = []

            # 1. Near-duplicate same-sign pairs (merge candidates)
            for i in range(m):
                for j in range(i + 1, m):
                    dist = abs(P[i, 0] - P[j, 0])
                    if P[i, 1] * P[j, 1] > 0 and (
                        (dist < self.near_dup_oct and shape_ov[i, j] >= DUP_SHAPE_OVERLAP)
                        or shape_ov[i, j] >= HIGH_SHAPE_OVERLAP
                    ):
                        severe = dist < self.near_dup_oct and shape_ov[i, j] >= 0.80
                        actions.append((0, -shape_ov[i, j], ("merge", i, j, severe)))

            # 2. Concentric or strongly overlapping opposite-sign pairs
            for i in range(m):
                for j in range(i + 1, m):
                    if P[i, 1] * P[j, 1] < 0 and (
                        contain[i, j] >= OPPOSING_CONTAIN or shape_ov[i, j] >= OPPOSING_SHAPE
                    ) and pair_db[i, j] >= OPPOSING_CANCEL_DB:
                        concentric = _is_concentric_opposing(
                            P[i, 0], P[i, 1], qs[i], P[j, 0], P[j, 1], qs[j],
                            contain[i, j], pair_db[i, j], self.near_dup_oct,
                        )
                        weak, strong = (i, j) if abs(P[i, 1]) <= abs(P[j, 1]) else (j, i)
                        if concentric:
                            in_band = (np.abs(D[weak]) >= 0.3 * abs(P[weak, 1])) & self.mask
                            if in_band.any() and float(np.max(np.sign(P[weak, 1]) * self.wanted[in_band])) >= MIN_FILTER_DB:
                                concentric = False
                        prio = 1 if concentric else 2
                        actions.append((prio, -pair_db[i, j], ("drop", weak, concentric)))
                        actions.append((prio, -pair_db[i, j] + 1e-6, ("drop", strong, concentric)))

            # 3. Low-value individual filters (leave-one-out ranking)
            loo = []
            for i in range(m):
                keep = np.ones(m, bool)
                keep[i] = False
                loo.append((self.wrms(P[keep]) - cur_w, i))
            for delta, i in sorted(loo)[:4]:
                actions.append((3, delta, ("drop", i, False)))

            seen, ordered = set(), []
            for _, _, act in sorted(actions, key=lambda t: (t[0], t[1])):
                key = act[:-1]
                if key not in seen:
                    seen.add(key)
                    ordered.append(act)

            changed = False
            for act in ordered:
                trials += 1
                keep = np.ones(m, bool)
                is_severe = act[-1]
                if act[0] == "drop":
                    fc_act = P[act[1], 0]
                    keep[act[1]] = False
                    P2, lo2, hi2 = P[keep], lo[keep], hi[keep]
                else:
                    _, i, j, _ = act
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
                    if near.any():
                        P2 = self.solve(P2, lo2, hi2, near, max_nfev=25, tol=1e-4)
                    else:
                        P2 = self.solve(P2, lo2, hi2, max_nfev=20, tol=1e-4)
                new_w, new_loc = self.wrms(P2), self.local_rms(P2)
                D2 = self.responses(P2)
                new_canc = float((np.abs(D2).sum(0) - np.abs(D2.sum(0))).max()) if len(P2) else 0.0

                if is_severe:
                    step_tol = 0.06
                    loc_tol = 0.65
                    tot_tol = max(self.max_simplify_loss, 0.07)
                elif cur_canc - new_canc >= 3.0:
                    step_tol = 0.03
                    loc_tol = 0.45
                    tot_tol = self.max_simplify_loss
                else:
                    step_tol = self.min_rms_gain
                    loc_tol = self.min_local_gain
                    tot_tol = self.max_simplify_loss

                if (new_w - cur_w < step_tol
                        and new_w - ref_w <= tot_tol
                        and float(np.max(new_loc - np.minimum(cur_loc, ref_loc), initial=0.0)) < loc_tol):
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
            q_hi_now = np.array([np.log2(q_limit(2.0 ** lf_i)) for lf_i in P[:, 0]])
            hi[:, 2] = np.maximum(np.minimum(hi[:, 2], q_hi_now), lo[:, 2] + 1e-6)
            P[:, 2] = np.minimum(P[:, 2], hi[:, 2] - 1e-9)
            small = np.abs(P[:, 1]) < MIN_FILTER_DB
            if not small.any():
                break
            P, lo, hi = P[~small], lo[~small], hi[~small]
            if len(P):
                P = self.solve(P, lo, hi, max_nfev=30, tol=1e-5)
        if len(P):
            P = self.solve(P, lo, hi, max_nfev=40, tol=1e-5)
            q_hi_now = np.array([np.log2(q_limit(2.0 ** lf_i)) for lf_i in P[:, 0]])
            P[:, 2] = np.minimum(P[:, 2], q_hi_now)
        return P, lo, hi


def fit(f, wanted, fs, n, f_lo, f_hi, max_boost, max_cut, *,
        cancel_weight=CANCEL_WEIGHT, cancel_free_db=CANCEL_FREE_DB,
        gross_bound_weight=GROSS_BOUND_WEIGHT, gain_l2_weight=GAIN_L2_WEIGHT,
        min_rms_gain=MIN_RMS_GAIN_DB, min_local_gain=MIN_LOCAL_GAIN_DB,
        max_simplify_loss=MAX_SIMPLIFY_LOSS_DB, near_dup_oct=NEAR_DUPLICATE_OCT,
        simplify=True):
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
        cancel_weight, cancel_free_db, gross_bound_weight, gain_l2_weight,
        min_rms_gain, min_local_gain, max_simplify_loss, near_dup_oct,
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
      - `pairs`: flagged near-duplicate, concentric-opposing, or strongly overlapping opposing pairs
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
            elif not same and _is_concentric_opposing(
                np.log2(a["freq"]), a["gain"], a["q"],
                np.log2(b["freq"]), b["gain"], b["q"],
                contain[i, j], pair_db[i, j],
            ):
                kind = "concentric_opposing"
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
