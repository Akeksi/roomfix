//! Rolling 60 s timing statistics and long-term post-warmup clock-rate telemetry.
//! Purely observational: CamillaDSP remains the sole asynchronous rate controller.

const CAP: usize = 65;
const WINDOW_S: f64 = 60.0;
const WARMUP_S: f64 = 60.0;

#[derive(Copy, Clone)]
#[repr(C)]
pub struct HistoryEntry {
    now_s: f64,
    abs_gap_ms: f64,
    gap_ms: f64,
    main_ppm: f64,
    sub_ppm: f64,
}

impl Default for HistoryEntry {
    fn default() -> Self {
        Self {
            now_s: 0.0,
            abs_gap_ms: 0.0,
            gap_ms: 0.0,
            main_ppm: 0.0,
            sub_ppm: 0.0,
        }
    }
}

#[derive(Copy, Clone)]
#[repr(C)]
pub struct HistoryState {
    // Rolling 60 s window ring buffer
    ring: [HistoryEntry; CAP],
    head: u32,
    len: u32,
    // Rolling 60 s outputs
    pub ready: u32,
    pub seconds: f64,
    pub count: u32,
    pub gap_p95_ms: f64,
    pub gap_rms_ms: f64,
    pub mean_main_ppm: f64,
    pub mean_sub_ppm: f64,
    // Long-term post-warmup (uptime >= 60 s) Welford accumulators
    pub steady_count: u64,
    pub long_main_ppm: f64,
    pub long_sub_ppm: f64,
    pub long_diff_ppm: f64,
    diff_m2: f64,
    long_gap_mean: f64,
    gap_m2: f64,
    pub long_diff_std_ppm: f64,
    pub long_gap_std_ms: f64,
}

impl Default for HistoryState {
    fn default() -> Self {
        Self {
            ring: [HistoryEntry::default(); CAP],
            head: 0,
            len: 0,
            ready: 0,
            seconds: 0.0,
            count: 0,
            gap_p95_ms: 0.0,
            gap_rms_ms: 0.0,
            mean_main_ppm: 0.0,
            mean_sub_ppm: 0.0,
            steady_count: 0,
            long_main_ppm: 0.0,
            long_sub_ppm: 0.0,
            long_diff_ppm: 0.0,
            diff_m2: 0.0,
            long_gap_mean: 0.0,
            gap_m2: 0.0,
            long_diff_std_ppm: 0.0,
            long_gap_std_ms: 0.0,
        }
    }
}

#[export_name = "history_step_v1"]
pub extern "C" fn history_step(
    mut state: HistoryState,
    now_s: f64,
    uptime_s: f64,
    gap_ms: f64,
    main_ppm: f64,
    sub_ppm: f64,
    valid: u32,
) -> HistoryState {
    if valid == 0
        || ![now_s, uptime_s, gap_ms, main_ppm, sub_ppm]
            .iter()
            .all(|v| v.is_finite())
    {
        return HistoryState::default();
    }

    // Drop stale entries older than 60 s (or clock jump backwards)
    while state.len > 0 {
        let oldest = state.ring[state.head as usize];
        if now_s - oldest.now_s > WINDOW_S || now_s < oldest.now_s {
            state.head = ((state.head as usize + 1) % CAP) as u32;
            state.len -= 1;
        } else {
            break;
        }
    }

    // Evict oldest if ring is full
    if state.len as usize == CAP {
        state.head = ((state.head as usize + 1) % CAP) as u32;
        state.len -= 1;
    }

    let tail = (state.head as usize + state.len as usize) % CAP;
    state.ring[tail] = HistoryEntry {
        now_s,
        abs_gap_ms: gap_ms.abs(),
        gap_ms,
        main_ppm,
        sub_ppm,
    };
    state.len += 1;

    // Update long-term post-warmup observational statistics (uptime >= 60 s).
    // Before 300 s, skip clear startup transients (large rate/buffer ring) so long-term
    // clock estimates are not pulled off by slow-period startup overshoot.
    let settled_reading = uptime_s >= 300.0
        || (gap_ms.abs() <= 0.75 && main_ppm.abs() <= 75.0 && sub_ppm.abs() <= 75.0);
    if uptime_s >= WARMUP_S && settled_reading {
        state.steady_count = state.steady_count.saturating_add(1);
        let n = state.steady_count as f64;
        state.long_main_ppm += (main_ppm - state.long_main_ppm) / n;
        state.long_sub_ppm += (sub_ppm - state.long_sub_ppm) / n;

        let diff = sub_ppm - main_ppm;
        let d_diff = diff - state.long_diff_ppm;
        state.long_diff_ppm += d_diff / n;
        state.diff_m2 += d_diff * (diff - state.long_diff_ppm);

        let d_gap = gap_ms - state.long_gap_mean;
        state.long_gap_mean += d_gap / n;
        state.gap_m2 += d_gap * (gap_ms - state.long_gap_mean);

        if state.steady_count >= 2 {
            state.long_diff_std_ppm = (state.diff_m2 / (n - 1.0)).max(0.0).sqrt();
            state.long_gap_std_ms = (state.gap_m2 / (n - 1.0)).max(0.0).sqrt();
        }
    }

    let n = state.len as usize;
    state.count = state.len;
    if n < 5 {
        state.ready = 0;
        return state;
    }

    let mut abs_gaps = [0.0_f64; CAP];
    let mut sum_sq = 0.0;
    let mut sum_main = 0.0;
    let mut sum_sub = 0.0;
    for (i, slot) in abs_gaps.iter_mut().enumerate().take(n) {
        let entry = state.ring[(state.head as usize + i) % CAP];
        *slot = entry.abs_gap_ms;
        sum_sq += entry.gap_ms * entry.gap_ms;
        sum_main += entry.main_ppm;
        sum_sub += entry.sub_ppm;
    }
    let slice = &mut abs_gaps[..n];
    slice.sort_by(f64::total_cmp);
    let p95_idx = ((0.95 * n as f64).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);

    let oldest = state.ring[state.head as usize];
    state.seconds = (now_s - oldest.now_s).round();
    state.gap_p95_ms = slice[p95_idx];
    state.gap_rms_ms = (sum_sq / n as f64).sqrt();
    state.mean_main_ppm = sum_main / n as f64;
    state.mean_sub_ppm = sum_sub / n as f64;
    state.ready = 1;
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_window_p95_expiry_and_reset() {
        let mut st = HistoryState::default();
        for now in 0..=20 {
            let gap = if now == 0 { -5.0 } else { -0.5 };
            st = history_step(st, now as f64, now as f64, gap, now as f64, -(now as f64), 1);
        }
        assert_eq!(st.ready, 1);
        assert_eq!(st.count, 21);
        assert!((st.seconds - 20.0).abs() < 1e-9);
        assert!((st.gap_p95_ms - 0.5).abs() < 1e-9);
        assert!((st.mean_main_ppm - 10.0).abs() < 1e-9);
        assert!((st.mean_sub_ppm + 10.0).abs() < 1e-9);
        assert_eq!(st.steady_count, 0);

        // Expire window after jump to 90 s (also >= 60 s warmup so steady_count increments)
        st = history_step(st, 90.0, 90.0, 0.25, 20.0, 15.0, 1);
        assert_eq!(st.ready, 0);
        assert_eq!(st.count, 1);
        assert_eq!(st.steady_count, 1);
        assert!((st.long_diff_ppm + 5.0).abs() < 1e-9);

        // Invalid reading resets everything
        st = history_step(st, 91.0, 91.0, 0.0, 0.0, 0.0, 0);
        assert_eq!(st.count, 0);
        assert_eq!(st.steady_count, 0);
    }

    #[test]
    fn long_term_welford_tracks_steady_clock_offset() {
        let mut st = HistoryState::default();
        for i in 0..100 {
            let t = 60.0 + i as f64;
            let gap = if i % 2 == 0 { 0.4 } else { -0.4 };
            let main = 20.0 + if i % 2 == 0 { 10.0 } else { -10.0 };
            let sub = 12.0;
            st = history_step(st, t, t, gap, main, sub, 1);
        }
        assert_eq!(st.steady_count, 100);
        assert!((st.long_main_ppm - 20.0).abs() < 1e-6);
        assert!((st.long_sub_ppm - 12.0).abs() < 1e-6);
        assert!((st.long_diff_ppm + 8.0).abs() < 1e-6);
        assert!((st.long_gap_std_ms - 0.402).abs() < 0.01);
        assert!((st.long_diff_std_ppm - 10.05).abs() < 0.1);
    }
}
