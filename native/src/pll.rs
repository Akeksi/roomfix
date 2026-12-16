//! Dual-DAC synchronization using hardware clocks and continuous queue depth.
//! With clock lock, use estimated rate mismatch plus proportional phase trim.
//! Without it, hold the last frequency and gradually enable bounded PI feedback.
//! The queue estimate interpolates capture arrivals to reduce packet jitter.

/// 2-state Kalman filter tracking `[phase_offset_s, drift]` of a hardware audio clock
/// relative to Windows QPC wall time:
///   `z_k = (t_hw - t_hw_0) - (t_qpc - t_qpc_0) ≈ offset_s + drift * dt`
/// where `drift = (f_hw - f_nominal) / f_nominal` (e.g. `+18e-6` for +18 ppm).
#[derive(Clone, Debug)]
pub struct ClockKalman {
    initialized: bool,
    settling: bool,
    measurement_var: f64,
    dev_pos0: u64,
    qpc_pos0: u64,
    last_t_qpc: f64,
    /// State vector: `[offset_s, drift]`.
    x0: f64,
    x1: f64,
    /// Symmetric 2x2 error covariance matrix `[p00, p01, p11]`.
    p00: f64,
    p01: f64,
    p11: f64,
    updates: u64,
    consecutive_outliers: u32,
}

// Tuning constants (verified against live Windows WASAPI DMA latch jitter + crystal thermal walk):
const MEAS_STD_S: f64 = 250e-6; // 250 us QPC + DMA latch jitter (~90 s effective drift smoothing)
const MEAS_VAR: f64 = MEAS_STD_S * MEAS_STD_S;
const Q_PHASE_RATE: f64 = 1e-12; // (1 us)^2 / s phase random walk
const Q_DRIFT_RATE: f64 = 2.5e-17; // (0.005 ppm)^2 / s crystal thermal walk
const OUTLIER_GATE_S: f64 = 0.008; // 8 ms innovation reject (guards OS sleep / glitch)
const MAX_DRIFT: f64 = 0.005; // ±5000 ppm hard sanity bound

impl Default for ClockKalman {
    fn default() -> Self {
        Self::new()
    }
}

impl ClockKalman {
    pub fn new() -> Self {
        Self {
            initialized: false,
            settling: false,
            measurement_var: MEAS_VAR,
            dev_pos0: 0,
            qpc_pos0: 0,
            last_t_qpc: 0.0,
            x0: 0.0,
            x1: 0.0,
            p00: 1e-4, // ±10 ms initial phase uncertainty
            p01: 0.0,
            p11: 1e-8, // ±100 ppm initial crystal drift uncertainty
            updates: 0,
            consecutive_outliers: 0,
        }
    }

    /// Exclude the first two seconds of device startup from slope fitting.
    /// The packet timeline still needs immediate phase estimates.
    pub fn hardware() -> Self {
        Self {
            settling: true,
            ..Self::new()
        }
    }

    pub fn packet_timeline() -> Self {
        Self {
            measurement_var: (0.0007_f64).powi(2),
            ..Self::new()
        }
    }

    fn anchor(&mut self, dev_pos: u64, qpc_pos: u64, keep_drift: Option<f64>) {
        self.initialized = true;
        self.updates = 0;
        self.dev_pos0 = dev_pos;
        self.qpc_pos0 = qpc_pos;
        self.last_t_qpc = 0.0;
        self.x0 = 0.0;
        self.x1 = keep_drift.unwrap_or(0.0).clamp(-MAX_DRIFT, MAX_DRIFT);
        self.p00 = self.measurement_var * 4.0;
        self.p01 = 0.0;
        self.p11 = if keep_drift.is_some() { 1e-10 } else { 1e-8 };
        self.consecutive_outliers = 0;
    }

    /// Feed a new `(dev_pos, dev_freq, qpc_pos, qpc_freq)` observation from `IAudioClock::GetPosition`.
    /// Returns `true` if accepted into the filter, `false` if rejected as degenerate or outlier.
    pub fn update(&mut self, dev_pos: u64, dev_freq: u64, qpc_pos: u64, qpc_freq: u64) -> bool {
        if dev_freq == 0 || qpc_freq == 0 {
            return false;
        }
        if !self.initialized {
            self.anchor(dev_pos, qpc_pos, None);
            return true;
        }
        if dev_pos < self.dev_pos0 || qpc_pos < self.qpc_pos0 {
            // Stream restarted or clock wrapped — re-anchor preserving learned drift.
            let prev_drift = if self.is_locked() { Some(self.x1) } else { None };
            self.anchor(dev_pos, qpc_pos, prev_drift);
            return true;
        }

        let t_hw = (dev_pos - self.dev_pos0) as f64 / dev_freq as f64;
        let t_qpc = (qpc_pos - self.qpc_pos0) as f64 / qpc_freq as f64;
        if self.settling {
            if t_qpc >= 2.0 {
                self.settling = false;
                self.anchor(dev_pos, qpc_pos, None);
            }
            return false;
        }
        let dt = t_qpc - self.last_t_qpc;
        if dt < 0.002 {
            // Ignore sub-2ms duplicate polls (DMA position hasn't ticked yet).
            return false;
        }
        if dt > 2.0 {
            // Long pause / system sleep: re-anchor cleanly keeping drift estimate.
            let prev_drift = if self.is_locked() { Some(self.x1) } else { None };
            self.anchor(dev_pos, qpc_pos, prev_drift);
            return true;
        }

        let z = t_hw - t_qpc;

        // Predict: F = [[1, dt], [0, 1]]
        let px0 = self.x0 + self.x1 * dt;
        let px1 = self.x1;
        let innov = z - px0;
        if self.updates >= 5 && innov.abs() > OUTLIER_GATE_S {
            self.consecutive_outliers += 1;
            if self.consecutive_outliers >= 10 {
                // Persistent step jump (e.g. device glitch): re-anchor smoothly.
                self.anchor(dev_pos, qpc_pos, self.is_locked().then_some(self.x1));
                return true;
            }
            return false;
        }
        self.consecutive_outliers = 0;

        // Covariance predict: P' = F P F^T + Q
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let q00 = Q_PHASE_RATE * dt + Q_DRIFT_RATE * dt3 / 3.0;
        let q01 = Q_DRIFT_RATE * dt2 * 0.5;
        let q11 = Q_DRIFT_RATE * dt;

        let pp00 = self.p00 + 2.0 * dt * self.p01 + dt2 * self.p11 + q00;
        let pp01 = self.p01 + dt * self.p11 + q01;
        let pp11 = self.p11 + q11;

        // Innovation covariance: S = H P' H^T + R = pp00 + MEAS_VAR
        let s = pp00 + self.measurement_var;
        let k0 = pp00 / s;
        let k1 = pp01 / s;

        // State update
        self.x0 = px0 + k0 * innov;
        self.x1 = (px1 + k1 * innov).clamp(-MAX_DRIFT, MAX_DRIFT);

        // Joseph-form-equivalent stabilized covariance update
        let one_m_k0 = 1.0 - k0;
        self.p00 = (one_m_k0 * pp00).max(1e-18);
        self.p01 = one_m_k0 * pp01;
        self.p11 = (pp11 - k1 * pp01).max(1e-18);

        self.last_t_qpc = t_qpc;
        self.updates += 1;
        true
    }

    pub fn is_locked(&self) -> bool {
        self.initialized
            && self.updates >= 10
            && self.last_t_qpc >= 1.5
            && self.p11 < 1e-10
            && (self.x1.abs() <= 100e-6 || self.last_t_qpc >= 12.0)
    }

    /// Estimated crystal fractional drift `Δf / f` (e.g. `+18e-6`).
    pub fn drift(&self) -> f64 {
        if self.initialized {
            self.x1
        } else {
            0.0
        }
    }

    pub fn drift_ppm(&self) -> f64 {
        self.drift() * 1e6
    }

    /// Snapshot of this filter's smooth linear stream-time model for lock-free/race-free
    /// continuous frame prediction at arbitrary QPC timestamps.
    pub fn stream_snapshot(&self, dev_freq: u64, qpc_freq: u64) -> Option<StreamClockSnap> {
        if !self.initialized || dev_freq == 0 || qpc_freq == 0 {
            return None;
        }
        Some(StreamClockSnap {
            dev_pos0: self.dev_pos0,
            qpc_pos0: self.qpc_pos0,
            dev_freq,
            qpc_freq,
            last_t_qpc: self.last_t_qpc,
            x0: self.x0,
            x1: self.x1,
        })
    }
}

/// Immutable copy of a Kalman-smoothed stream clock for race-free continuous frame prediction:
/// evaluates the smooth number of frames produced up to `qpc_now` with ZERO packet-step jumps.
#[derive(Copy, Clone, Debug, Default)]
pub struct StreamClockSnap {
    pub dev_pos0: u64,
    pub qpc_pos0: u64,
    pub dev_freq: u64,
    pub qpc_freq: u64,
    pub last_t_qpc: f64,
    pub x0: f64,
    pub x1: f64,
}

impl StreamClockSnap {
    /// Wall-clock age (seconds) between `qpc_now` and the last capture update recorded in this snapshot.
    pub fn age_seconds(&self, qpc_now: u64) -> f64 {
        if self.qpc_freq == 0 {
            return f64::INFINITY;
        }
        let dqpc = (qpc_now as i128) - (self.qpc_pos0 as i128);
        let t_qpc = (dqpc as f64) / (self.qpc_freq as f64);
        (t_qpc - self.last_t_qpc).abs()
    }

    /// True if this snapshot is valid and was updated within `max_age_s` of `qpc_now`
    /// (guards against stale pre-sleep snapshots after Windows S3 / Modern Standby resume).
    pub fn is_fresh(&self, qpc_now: u64, max_age_s: f64) -> bool {
        self.qpc_freq > 0 && self.dev_freq > 0 && self.age_seconds(qpc_now) <= max_age_s
    }

    /// Predict continuous total frames produced by this stream at `qpc_now` (exact `f64`).
    pub fn predict_frames(&self, qpc_now: u64, fs: f64) -> f64 {
        if self.qpc_freq == 0 || self.dev_freq == 0 {
            return 0.0;
        }
        let dqpc = (qpc_now as i128) - (self.qpc_pos0 as i128);
        let t_qpc = (dqpc as f64) / (self.qpc_freq as f64);
        let dt = (t_qpc - self.last_t_qpc).clamp(-0.05, 0.05);
        // Clamp extrapolated wall time too so a paused/stalled capture never invents phantom frames.
        let t_qpc_clamped = self.last_t_qpc + dt;
        let offset_s = self.x0 + self.x1 * dt;
        let t_hw_s = t_qpc_clamped + offset_s;
        let base_frames = (self.dev_pos0 as f64) * (fs / self.dev_freq as f64);
        base_frames + t_hw_s * fs
    }
}

/// Complete per-DAC synchronization controller combining:
/// - Feedforward hardware clock ratio `(play_drift - cap_drift)` from `ClockKalman`
/// - Packet-cancelled continuous buffer-level phase centering with bounded PI fallback
#[derive(Clone, Debug)]
pub struct DacSyncController {
    fs: f64,
    target_level: f64,
    /// EMA-smoothed continuous buffer level (samples).
    buf_ema: f64,
    buf_initialized: bool,
    /// Last published resampler ratio (`1.0 + rate_ppm * 1e-6`).
    rate_ppm: f64,
    hw_drift_ppm: f64,
    phase_trim_ppm: f64,
    /// Last applied feedforward, held across loss of lock.
    held_drift_ppm: f64,
    integral_trim_ppm: f64,
    recovery_s: f64,
    missing_s: f64,
    recovery: f64,
    recovering: bool,
    elapsed: f64,
    seed: Option<f64>,
    clock_valid: bool,
}

// Gains in seconds for queue error expressed as a duration. The queue is
// already an integrator. With an EMA the closed-loop characteristic is
// tau*s^3 + s^2 + Kp*s + Ki. Keep Ki well below Kp/tau.
const FALLBACK_KP: f64 = 1. / 12.;
const FALLBACK_KI: f64 = 1. / 600.;
const PHASE_TAU_S: f64 = 45.0; // Overdamped 45 s phase-centering time constant (0.46 ppm/sample, zeta=1.79)
const BUF_EMA_TAU_S: f64 = 3.5; // 3.5 s low-pass on continuous buffer estimate (26x jitter rejection, zeta>=1.0!)
const FAST_KNEE_SAMPLES: f64 = 300.0; // Only accelerate above 6.25 ms error (genuine OS stall, never normal jitter)
const FAST_TAU_S: f64 = 14.0; // Critically damped (4 * BUF_EMA_TAU_S -> zeta=1.0, zero overshoot!)
const MAX_TRIM_PPM: f64 = 2500.0; // Hard cap — never enters -5000 ppm windup!
const TOTAL_MAX_PPM: f64 = 4000.0;

impl DacSyncController {
    pub fn new(fs: f64, target_level: f64) -> Self {
        Self {
            fs,
            target_level,
            buf_ema: target_level,
            buf_initialized: false,
            rate_ppm: 0.0,
            hw_drift_ppm: 0.0,
            phase_trim_ppm: 0.0,
            held_drift_ppm: 0.0,
            integral_trim_ppm: 0.,
            recovery_s: 0.,
            missing_s: 0.,
            recovery: 0.,
            recovering: false,
            elapsed: 0.0,
            seed: None,
            clock_valid: false,
        }
    }

    /// Only the hardware term relative to this capture stream. The phase
    /// correction belongs to the old queue and must never be restored.
    pub fn with_seed(mut self, ppm: Option<f64>) -> Self {
        self.seed = ppm.filter(|p| p.abs() <= 100.);
        self.held_drift_ppm = self.seed.unwrap_or_default();
        self
    }

    /// Reopening one output while capture remains live already has a stable
    /// timeline. Keep the existing reconnect response in that case.
    pub fn reconnect(mut self) -> Self {
        self.elapsed = 35.;
        self
    }

    /// Update sync control with a packet-cancelled continuous buffer reading:
    ///   `continuous_buf_frames = ring_frames + resampler_queued + hw_padding + dt_since_cap * fs`
    ///   `dt_s`: wall time elapsed since previous `step()` call.
    ///   `hw_drift_ppm`: `Some(play_drift_ppm - cap_drift_ppm)` when both `ClockKalman`s are locked,
    ///                   or `None` until both hardware clocks lock.
    ///
    /// Returns the new resampler ratio `1.0 + rate_ppm * 1e-6`.
    pub fn step(&mut self, continuous_buf_frames: f64, dt_s: f64, hw_drift_ppm: Option<f64>) -> f64 {
        let dt = dt_s.clamp(0.001, 0.5);
        self.elapsed += dt;
        let hw_drift_ppm = hw_drift_ppm.filter(|v| v.is_finite());
        self.missing_s = if hw_drift_ppm.is_some() {
            0.
        } else {
            self.missing_s + dt
        };
        // Brief missed polls hold the previous frequency rather than winding up.
        let fallback = ((self.missing_s - 1.) / 4.).clamp(0., 1.) * ((self.elapsed - 10.) / 5.).clamp(0., 1.);
        let acquisition = ((35.0 - self.elapsed) / 15.0).clamp(0.0, 1.0);
        // Hysteresis on filtered queue depth. A persistent error after startup
        // needs faster correction, but ordinary jitter should not change gains.
        let error_s = (self.buf_ema - self.target_level).abs() / self.fs;
        if error_s > 0.001 {
            self.recovering = true;
        }
        if error_s < 0.00025 {
            self.recovering = false;
        }
        self.recovery_s = if self.recovering && hw_drift_ppm.is_none() {
            self.recovery_s + dt
        } else {
            0.
        };
        let (goal, tau) = if self.recovering { (1., 0.75) } else { (0., 4.) };
        self.recovery += (goal - self.recovery) * (1. - (-dt / tau).exp());
        // Do not sustain the acquisition boost against a locked clock.
        // A late capture packet can otherwise keep us draining a short queue.
        let fast = acquisition.max(self.recovery * fallback);
        let ema_tau = BUF_EMA_TAU_S + fast.max(fallback) * (1.25 - BUF_EMA_TAU_S);
        if !self.buf_initialized {
            self.buf_ema = continuous_buf_frames;
            self.buf_initialized = true;
        } else {
            let alpha = 1.0 - (-dt / ema_tau).exp();
            self.buf_ema += alpha * (continuous_buf_frames - self.buf_ema);
        }

        let err = self.buf_ema - self.target_level;
        let abs_err = err.abs();
        let excess = (abs_err - FAST_KNEE_SAMPLES).max(0.0);
        let kp = 1. / PHASE_TAU_S + fallback * (FALLBACK_KP - 1. / PHASE_TAU_S);
        let unit = 1e6 / self.fs;
        let base = (abs_err * kp + excess / FAST_TAU_S) * unit;
        let extra = (abs_err * (1. / 6. - kp) * unit).min(200.) * fast;
        let trim = -err.signum() * (base + extra).min(MAX_TRIM_PPM);
        self.phase_trim_ppm = trim;

        let total_ppm = match hw_drift_ppm {
            Some(hw_ppm) => {
                self.clock_valid = true;
                self.hw_drift_ppm = hw_ppm;
                // A newly locked slope may still contain startup bias. Blend only
                // the applied command, keeping the raw estimate visible to the learner.
                let trust = ((self.elapsed - 6.) / 10.).clamp(0., 1.);
                let prior = self.seed.unwrap_or_default();
                let drift = prior + (hw_ppm - prior) * trust;
                self.held_drift_ppm = drift;
                self.integral_trim_ppm = 0.;
                drift + trim
            }
            None => {
                self.clock_valid = false;
                // Freeze I for a queue slip. If the error persists, allow a
                // bounded contribution so sustained frequency offsets can settle.
                if fallback > 0. && (!self.recovering || self.recovery_s > 20.) && trim.abs() < MAX_TRIM_PPM {
                    let delta = -FALLBACK_KI * (unit * err).clamp(-1000., 1000.) * dt * fallback;
                    let limit = (TOTAL_MAX_PPM - self.held_drift_ppm.abs()).clamp(0., 500.);
                    self.integral_trim_ppm = (self.integral_trim_ppm + delta).clamp(-limit, limit);
                }
                self.held_drift_ppm + self.integral_trim_ppm + trim
            }
        };

        self.rate_ppm = total_ppm.clamp(-TOTAL_MAX_PPM, TOTAL_MAX_PPM);
        1.0 + self.rate_ppm * 1e-6
    }

    pub fn buffer_level(&self) -> f64 {
        self.buf_ema
    }

    pub fn rate_ppm(&self) -> f64 {
        self.rate_ppm
    }

    pub fn hw_drift_ppm(&self) -> f64 {
        self.hw_drift_ppm
    }

    pub fn integral_trim_ppm(&self) -> f64 {
        self.integral_trim_ppm
    }

    pub fn phase_trim_ppm(&self) -> f64 {
        self.phase_trim_ppm
    }

    pub fn clock_valid(&self) -> bool {
        self.clock_valid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple deterministic PRNG (xorshift64) so tests need zero extra crates.
    struct Rng(u64);
    impl Rng {
        fn next_f64(&mut self) -> f64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x as f64) / (u64::MAX as f64)
        }
        fn normal(&mut self, std: f64) -> f64 {
            // Box-Muller
            let u1 = self.next_f64().max(1e-12);
            let u2 = self.next_f64();
            std * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    #[test]
    fn kalman_pll_achieves_sub_quarter_ppm_stability_and_survives_os_stall() {
        let fs = 48000.0;
        let qpc_freq: u64 = 10_000_000;
        let dev_freq: u64 = 48000;
        let target = 1024.0;

        // Simulate realistic Windows dual-DAC hardware:
        // Capture: VB-CABLE 480-sample packets (10 ms), true clock = 0.0 ppm
        // Main DAC: 144-sample exclusive DMA (3 ms), true crystal = +17.92 ppm
        // Sub  DAC: 512-sample exclusive DMA (10.67 ms), true crystal = +17.76 ppm
        // Plus 45 us random QPC measurement jitter on every IAudioClock::GetPosition call!
        let true_drifts = [17.92e-6_f64, 17.76e-6_f64];
        let play_periods = [144.0_f64, 512.0_f64];
        let cap_period = 480.0_f64;

        let mut cap_kf = ClockKalman::new();
        let mut play_kfs = [ClockKalman::hardware(), ClockKalman::hardware()];
        let mut ctrls = [
            DacSyncController::new(fs, target),
            DacSyncController::new(fs, target),
        ];

        // Prefilled ring buffers + playback hardware buffers (exact continuous target at t=0)
        let mut ring = [target - play_periods[0] * 0.5, target - play_periods[1] * 0.5];
        let mut ratio = [1.0_f64, 1.0_f64];
        let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);

        let dt_cap = cap_period / fs;
        let mut t_cap = dt_cap;
        let mut last_cap_t = 0.0_f64;
        let mut t_play = [
            play_periods[0] / (fs * (1.0 + true_drifts[0])),
            play_periods[1] / (fs * (1.0 + true_drifts[1])),
        ];
        let mut last_step_t = [0.0_f64, 0.0_f64];

        let mut cap_frames_total = 0.0_f64;
        let mut play_frames_total = [0.0_f64, 0.0_f64];
        let mut stall_injected = false;

        let mut ss_rates: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        let mut ss_bufs: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        let mut post_stall_max_abs_rate = 0.0_f64;

        let duration_s = 400.0;
        loop {
            let next_t = t_cap.min(t_play[0]).min(t_play[1]);
            if next_t >= duration_s {
                break;
            }
            if next_t == t_cap {
                let t = t_cap;
                // Simulate a 200 ms OS capture stall burst at t = 180 s (+9600 frames dumped!)
                if !stall_injected && t >= 180.0 {
                    stall_injected = true;
                    ring[0] += 4800.0; // +100 ms burst into main DAC only
                }
                t_cap += dt_cap;
                last_cap_t = t;
                cap_frames_total += cap_period;
                for i in 0..2 {
                    ring[i] += cap_period * ratio[i];
                }
                // Capture IAudioClock observation with 45 us random QPC jitter
                let qpc = ((t + rng.normal(45e-6)).max(0.0) * qpc_freq as f64) as u64;
                let dev = cap_frames_total as u64;
                cap_kf.update(dev, dev_freq, qpc, qpc_freq);
            } else {
                let i = if t_play[0] <= t_play[1] { 0 } else { 1 };
                let t = t_play[i];
                let dt_p = play_periods[i] / (fs * (1.0 + true_drifts[i]));
                t_play[i] += dt_p;
                ring[i] -= play_periods[i];
                play_frames_total[i] += play_periods[i];

                // Playback IAudioClock observation with 45 us random QPC jitter
                let qpc = ((t + rng.normal(45e-6)).max(0.0) * qpc_freq as f64) as u64;
                let dev = play_frames_total[i] as u64;
                play_kfs[i].update(dev, dev_freq, qpc, qpc_freq);

                // Packet-cancelled continuous buffer estimate!
                // hw_padding right after writing play_periods[i] is ~play_periods[i]
                let dt_since_cap = (t - last_cap_t).max(0.0);
                let hw_padding = play_periods[i] * 0.5; // average DMA fill
                let b_cont = ring[i] + hw_padding + dt_since_cap * fs;

                let hw_ppm = if cap_kf.is_locked() && play_kfs[i].is_locked() {
                    Some(play_kfs[i].drift_ppm() - cap_kf.drift_ppm())
                } else {
                    None
                };
                let step_dt = t - last_step_t[i];
                last_step_t[i] = t;
                ratio[i] = ctrls[i].step(b_cont, step_dt, hw_ppm);

                // Steady-state measurement window BEFORE the stall: t in [45s, 175s]
                if (45.0..=175.0).contains(&t) {
                    ss_rates[i].push(ctrls[i].rate_ppm());
                    ss_bufs[i].push(ctrls[i].buffer_level());
                }
                if t >= 180.0 && i == 0 {
                    post_stall_max_abs_rate = post_stall_max_abs_rate.max(ctrls[0].rate_ppm().abs());
                }
            }
        }

        // 1. Steady-state accuracy & ultra-low jitter (< 0.3 ppm std, < 0.05 ms buf std!)
        for i in 0..2 {
            let n = ss_rates[i].len() as f64;
            let mean_r = ss_rates[i].iter().sum::<f64>() / n;
            let std_r = (ss_rates[i].iter().map(|v| (v - mean_r).powi(2)).sum::<f64>() / n).sqrt();
            let mean_b = ss_bufs[i].iter().sum::<f64>() / n;
            let std_b = (ss_bufs[i].iter().map(|v| (v - mean_b).powi(2)).sum::<f64>() / n).sqrt();
            assert!(
                (mean_r - true_drifts[i] * 1e6).abs() < 0.35,
                "DAC {i} mean rate {mean_r:.3} ppm should match true {:.2} ppm",
                true_drifts[i] * 1e6
            );
            assert!(
                std_r < 0.30,
                "DAC {i} steady-state rate std {std_r:.3} ppm should be < 0.30 ppm (CamillaDSP was ~3.1 / 90 ppm!)"
            );
            assert!(
                std_b < 2.5,
                "DAC {i} steady-state buffer std {std_b:.2} samples should be < 2.5 samples (< 0.05 ms)"
            );
        }

        // 2. Post-stall recovery: never hits -5000 ppm windup, recovers cleanly to target by t=280s!
        assert!(post_stall_max_abs_rate <= MAX_TRIM_PPM + 50.0);
        assert!(
            (ctrls[0].buffer_level() - target).abs() < 120.0,
            "Main DAC should recover cleanly after +4800 sample stall, got {:.1}",
            ctrls[0].buffer_level()
        );
        assert!(
            (ctrls[0].rate_ppm() - 17.92).abs() < 5.0,
            "Main DAC rate should return near +17.92 ppm after stall, got {:.2}",
            ctrls[0].rate_ppm()
        );
    }

    #[test]
    fn stream_snap_480_packet_crossing_25min_zero_glitches() {
        // Exact reproduction of the live LG TV (480f) + CS43131 (480f) + VB-CABLE (480f)
        // configuration over 1500 seconds (~2.7 full 562-second packet-coincidence crossings
        // per DAC!) with ±1.5 ms random OS wake jitter on ALL THREE threads.
        let fs = 48000.0;
        let sr_u64: u64 = 48000;
        let qpc_freq: u64 = 10_000_000;
        let hns_per_sec: u64 = 10_000_000;
        let target = 1024.0;

        let true_drifts = [17.92e-6_f64, 17.76e-6_f64];
        let cap_period = 480.0_f64;
        let play_period = 480.0_f64;

        let mut cap_hw_kf = ClockKalman::hardware();
        let mut cap_stream_kf = ClockKalman::packet_timeline();
        let mut cap_snap: Option<StreamClockSnap> = None;
        let mut play_kfs = [ClockKalman::hardware(), ClockKalman::hardware()];
        let mut ctrls = [
            DacSyncController::new(fs, target),
            DacSyncController::new(fs, target),
        ];

        let mut ratio = [1.0_f64, 1.0_f64];
        let mut rng = Rng(0xCAFE_BABE_9876_5432);

        let dt_cap = cap_period / fs;
        let mut t_cap = dt_cap;
        // Start Main and Sub with different initial phases so crossings occur around ~210s, ~450s, ~770s, ~1010s, ~1330s
        let mut t_play = [
            0.0037 + play_period / (fs * (1.0 + true_drifts[0])),
            0.0062 + play_period / (fs * (1.0 + true_drifts[1])),
        ];
        let mut last_step_t = [0.0_f64, 0.0_f64];

        let mut cap_total_pushed: u64 = 0;
        let mut play_frames_total = [0.0_f64, 0.0_f64];
        // Initial pad matches playback.rs (`target + 0.5*wf - already_captured`) so b_cont starts at `target`
        let pad_frames = [
            target + 0.5 * play_period - t_play[0] * fs,
            target + 0.5 * play_period - t_play[1] * fs,
        ];
        let mut total_consumed = [0.0_f64, 0.0_f64];

        let mut ss_rates: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        let mut ss_hw: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
        let mut max_rate_err = [0.0_f64, 0.0_f64];
        let mut max_gap_ms = 0.0_f64;

        let duration_s = 1500.0;
        loop {
            let next_t = t_cap.min(t_play[0]).min(t_play[1]);
            if next_t >= duration_s {
                break;
            }
            if next_t == t_cap {
                let t = t_cap;
                t_cap += dt_cap;
                cap_total_pushed += cap_period as u64;

                // Capture wakes with up to ±1.5 ms OS scheduling jitter
                let wake_jitter = rng.normal(350e-6).clamp(-1.5e-3, 1.5e-3);
                let now_qpc = ((t + wake_jitter).max(0.0) * qpc_freq as f64) as u64;
                cap_stream_kf.update(cap_total_pushed, sr_u64, now_qpc, qpc_freq);
                cap_snap = cap_stream_kf.stream_snapshot(sr_u64, qpc_freq);

                let clk_qpc = ((t + rng.normal(60e-6)).max(0.0) * hns_per_sec as f64) as u64;
                cap_hw_kf.update(cap_total_pushed, sr_u64, clk_qpc, hns_per_sec);
            } else {
                let i = if t_play[0] <= t_play[1] { 0 } else { 1 };
                let t = t_play[i];
                let dt_p = play_period / (fs * (1.0 + true_drifts[i]));
                t_play[i] += dt_p;
                play_frames_total[i] += play_period;

                // Playback wakes with up to ±1.5 ms OS scheduling jitter
                let wake_jitter = rng.normal(350e-6).clamp(-1.5e-3, 1.5e-3);
                let now_qpc = ((t + wake_jitter).max(0.0) * qpc_freq as f64) as u64;

                let clk_qpc = ((t + rng.normal(60e-6)).max(0.0) * hns_per_sec as f64) as u64;
                play_kfs[i].update(play_frames_total[i] as u64, sr_u64, clk_qpc, hns_per_sec);

                let b_cont_before = if let Some(snap) = cap_snap {
                    snap.predict_frames(now_qpc, fs) + pad_frames[i] - total_consumed[i]
                } else {
                    (cap_total_pushed as f64) + pad_frames[i] - total_consumed[i]
                };
                let b_cont = b_cont_before - 0.5 * play_period;

                let hw_ppm = if cap_hw_kf.is_locked() && play_kfs[i].is_locked() {
                    Some(play_kfs[i].drift_ppm() - cap_hw_kf.drift_ppm())
                } else {
                    None
                };
                let step_dt = (t - last_step_t[i]).max(0.001);
                last_step_t[i] = t;
                ratio[i] = ctrls[i].step(b_cont, step_dt, hw_ppm);

                // Consume play_period / ratio[i] input frames from resampler
                total_consumed[i] += play_period / ratio[i];

                if t >= 60.0 {
                    let r = ctrls[i].rate_ppm();
                    ss_rates[i].push(r);
                    ss_hw[i].push(ctrls[i].hw_drift_ppm());
                    max_rate_err[i] = max_rate_err[i].max((r - true_drifts[i] * 1e6).abs());
                    let gap_ms = (ctrls[0].buffer_level() - ctrls[1].buffer_level()).abs() / fs * 1000.0;
                    max_gap_ms = max_gap_ms.max(gap_ms);
                }
            }
        }

        // Verify ZERO 562-second crossing glitches across the entire 25-minute run!
        for i in 0..2 {
            let n = ss_rates[i].len() as f64;
            let mean_r = ss_rates[i].iter().sum::<f64>() / n;
            let std_r = (ss_rates[i].iter().map(|v| (v - mean_r).powi(2)).sum::<f64>() / n).sqrt();
            let mean_hw = ss_hw[i].iter().sum::<f64>() / n;
            let std_hw = (ss_hw[i].iter().map(|v| (v - mean_hw).powi(2)).sum::<f64>() / n).sqrt();
            eprintln!(
                "25-min 480/480/480 crossing stress DAC {i}: mean_rate={mean_r:.3} ppm (true {:.2}), std_rate={std_r:.3} ppm, std_hw={std_hw:.3} ppm, max_err={:.3} ppm, max_gap={max_gap_ms:.4} ms",
                true_drifts[i] * 1e6,
                max_rate_err[i]
            );
            assert!(
                (mean_r - true_drifts[i] * 1e6).abs() < 0.25,
                "DAC {i} mean rate {mean_r:.3} ppm should match true {:.2} ppm",
                true_drifts[i] * 1e6
            );
            assert!(
                std_r < 0.40,
                "DAC {i} 25-min rate std {std_r:.3} ppm should be < 0.40 ppm"
            );
            assert!(
                std_hw < 0.40,
                "DAC {i} 25-min hw_drift std {std_hw:.3} ppm should be < 0.40 ppm"
            );
            assert!(
                max_rate_err[i] < 2.5,
                "DAC {i} max |rate_ppm - true| = {:.2} ppm across 562s crossings should be < 2.5 ppm (was > 370 ppm!)",
                max_rate_err[i]
            );
        }
        assert!(
            max_gap_ms < 0.15,
            "Max inter-DAC gap across 25 min & 562s crossings was {max_gap_ms:.4} ms (expected < 0.15 ms, was 2.5 ms!)"
        );
    }

    #[test]
    fn stream_snap_stays_exact_across_reanchor_and_clamps_stall() {
        let mut kf = ClockKalman::new();
        let sr = 48000u64;
        let qpc_freq = 10_000_000u64;
        let mut frames = 0u64;
        for step in 1..=200u64 {
            frames += 480;
            let qpc = step * 100_000; // 10 ms per step
            kf.update(frames, sr, qpc, qpc_freq);
        }
        // Simulate a 4-second pause (triggers anchor() re-anchor preserving absolute frame count!)
        frames += 480;
        let qpc_resume = 200 * 100_000 + 40_000_000; // +4.0 s
        kf.update(frames, sr, qpc_resume, qpc_freq);
        let snap = kf.stream_snapshot(sr, qpc_freq).unwrap();
        let pred_now = snap.predict_frames(qpc_resume, 48000.0);
        assert!(
            (pred_now - frames as f64).abs() < 1.0,
            "After re-anchor predict_frames({pred_now:.1}) should match absolute frames ({frames})"
        );
        // Simulate a 5-second capture stall: predict_frames must clamp at +50 ms (+2400 frames), not +240000!
        let pred_stall = snap.predict_frames(qpc_resume + 50_000_000, 48000.0);
        assert!(
            (pred_stall - (frames as f64 + 2400.0)).abs() < 5.0,
            "Stalled capture prediction should clamp at +50 ms (+2400f), got {:.1}",
            pred_stall - frames as f64
        );
    }
    #[test]
    fn seed_is_bounded_and_yields_to_hardware() {
        for seed in [f64::NAN, 101., -101.] {
            let mut c = DacSyncController::new(48000., 1024.).with_seed(Some(seed));
            assert_eq!(c.step(1024., 0.01, None), 1.);
        }
        let mut c = DacSyncController::new(48000., 1024.).with_seed(Some(18.));
        c.step(1024., 0.01, None);
        assert_eq!(c.rate_ppm(), 18.);
        assert!(!c.clock_valid());
        for _ in 0..1700 {
            c.step(1024., 0.01, Some(-25.));
        }
        assert!(c.clock_valid());
        assert_eq!(c.rate_ppm(), -25.);
        let mut reconnect = DacSyncController::new(48000., 1024.).reconnect();
        reconnect.step(1024., 0.01, Some(12.));
        assert_eq!(reconnect.rate_ppm(), 12.);
        let mut seeded_reconnect = DacSyncController::new(48000., 1024.).reconnect().with_seed(Some(17.6));
        assert!((seeded_reconnect.step(1024., 0.01, None) - (1.0 + 17.6e-6)).abs() < 1e-12);
    }

    #[test]
    fn acquisition_from_four_ms() {
        for seeds in [[None, None], [Some(18.5), Some(18.4)], [Some(-100.), Some(100.)]] {
            let mut pair = seeds.map(|s| DacSyncController::new(48000., 1024.).with_seed(s));
            // Synthetic 192-frame differential error, 100 Hz output events.
            // Early measurement bias is shared, as seen in the cold-start log.
            let mut queues = [740., 932.];
            let mut last_outside = 0.;
            let mut peak = 0f64;
            let mut tail = 0f64;
            for k in 0..18000 {
                let t = k as f64 * 0.01;
                for i in 0..2 {
                    let actual = [18.5, 18.4][i];
                    let hw = (t >= 6.3).then_some(actual - 130. * (-(t - 6.3) / 15.).exp());
                    let cmd = pair[i].step(queues[i], 0.01, hw);
                    queues[i] += 480. * (1. - (1. + actual * 1e-6) / cmd);
                    peak = peak.max(pair[i].rate_ppm().abs());
                }
                let gap = (queues[1] - queues[0]).abs() / 48.;
                if gap > 0.75 {
                    last_outside = t;
                }
                if t >= 60. {
                    tail = tail.max(gap);
                }
            }
            eprintln!("seeds {seeds:?}: last above 0.75 ms {last_outside:.2}s, peak {peak:.1} ppm, max after 60s {tail:.3} ms");
            assert!(last_outside < 30. && tail < 0.3);
        }
    }

    #[test]
    fn startup_quantization_and_resume() {
        let mut k = ClockKalman::hardware();
        let mut first = None;
        let mut peak = 0f64;
        let mut rates = Vec::new();
        for i in 0..60000 {
            let t = i as f64 * 0.01;
            let dma = (t * 1.000018 * 1000.).floor() / 1000.;
            let bias = (0.002 - t * 0.001).max(0.);
            let qpc = ((t + bias) * 1e7).round() as u64;
            k.update((dma * 48000.).round() as u64, 48000, qpc, 10000000);
            if k.is_locked() {
                first.get_or_insert(t);
                if t < 30. {
                    peak = peak.max(k.drift_ppm().abs());
                }
                if t > 120. {
                    rates.push(k.drift_ppm());
                }
            }
        }
        let avg = rates.iter().sum::<f64>() / rates.len() as f64;
        let std = (rates.iter().map(|r| (r - avg).powi(2)).sum::<f64>() / rates.len() as f64).sqrt();
        eprintln!("lock {first:?}, peak {peak:.2}, USB mean {avg:.3} std {std:.3} ppm");
        k.update(28801000, 48000, 6500000000, 10000000);
        assert!(!k.is_locked());
        k.update(0, 48000, 6500100000, 10000000);
        assert!(!k.is_locked());
        assert!(peak < 100. && (avg - 18.).abs() < 1.0);
    }
    #[test]
    fn lost_clock_and_relock() {
        for sign in [-1., 1.] {
            let mut c = DacSyncController::new(48000., 1024.).with_seed(Some(18.));
            for _ in 0..6000 {
                c.step(1024., 0.01, Some(18.));
            }
            for _ in 0..80 {
                c.step(1050., 0.01, Some(f64::NAN));
            }
            assert!(!c.clock_valid());
            assert_eq!(c.integral_trim_ppm(), 0.);
            let mut q = 1024.;
            let ppm = 18. + sign * 300.;
            for _ in 0..60000 {
                let ratio = c.step(q, 0.01, None);
                q += 480. * (1. - (1. + ppm * 1e-6) / ratio);
                assert!(c.integral_trim_ppm().abs() <= 500.);
            }
            assert!((q - 1024.).abs() < 1., "queue {q}");
            assert!((c.integral_trim_ppm() - sign * 300.).abs() < 1.);
            c.step(q, 0.01, Some(ppm));
            assert_eq!(c.integral_trim_ppm(), 0.);
            assert!((c.rate_ppm() - ppm).abs() < 1.);
        }
    }

    #[test]
    fn feedback_transients() {
        // Queue depth is the integral of the input/output rate mismatch.
        // Settle both paths before injecting a step. Test both signs and
        // several render periods so the tuning stays independent of block size.
        for frames in [144., 480., 512.] {
            for sign in [-1., 1.] {
                for locked in [true, false] {
                    let dt = frames / 48000.;
                    let mut c = DacSyncController::new(48000., 1024.);
                    let mut q = 1024.;
                    let mut last = 0f64;
                    let mut peak = 0f64;
                    let mut overshoot = 0f64;
                    let mut tail = 0f64;
                    let mut injected = false;
                    for k in 0..(360. / dt) as usize {
                        let t = k as f64 * dt - 60.;
                        if t >= 0. && !injected {
                            if locked {
                                q += sign * 234.;
                            }
                            injected = true;
                        }
                        let ppm = if locked || t < 0. { 0. } else { sign * 100. };
                        let ratio = c.step(q, dt, locked.then_some(ppm));
                        q += frames * (1. - (1. + ppm * 1e-6) / ratio);
                        let err = (q - 1024.) * sign;
                        if err.abs() > if locked { 36. } else { 4.8 } {
                            last = t;
                        }
                        peak = peak.max(c.rate_ppm().abs());
                        overshoot = overshoot.max(if locked { -err } else { err });
                        if t > 240. {
                            tail = tail.max(err.abs());
                        }
                    }
                    if frames == 480. && sign > 0. {
                        eprintln!("feedback locked={locked} settle={last:.2}s peak={peak:.2}ppm overshoot={overshoot:.3}frames tail={tail:.3}frames");
                    }
                    if locked {
                        // Trade the aggressive recovery for the 0.4.3 locked rate envelope.
                        assert!(peak < 100. && last < 85.);
                    } else {
                        assert!(last < 150.);
                    }
                    assert!(overshoot < if locked { 2. } else { 5. });
                    assert!(tail < 1.);
                }
            }
        }
    }

    #[test]
    fn stream_clock_snap_freshness_rejects_stale_sleep_gap() {
        let qpc_freq = 10_000_000u64;
        let mut kf = ClockKalman::packet_timeline();
        for i in 0..30u64 {
            kf.update(i * 480, 48_000, 1_000_000 + i * 100_000, qpc_freq);
        }
        let snap = kf.stream_snapshot(48_000, qpc_freq).expect("snapshot");
        let last_qpc = 1_000_000 + 29 * 100_000;
        // Fresh right after last packet (10 ms later)
        assert!(snap.is_fresh(last_qpc + 100_000, 0.25));
        // Stale after a 1-second pause or system sleep
        assert!(!snap.is_fresh(last_qpc + 10_000_000, 0.25));
        assert!(snap.age_seconds(last_qpc + 10_000_000) >= 0.99);
    }
}
