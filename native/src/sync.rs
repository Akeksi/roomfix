//! Pair observations at 48 kHz. CamillaDSP remains the sole resampler controller.
//! Each caller owns its state, so a reconnect cannot inherit another DAC's history.
#[derive(Default, Copy, Clone)]
#[repr(C)]
pub struct Sync {
    seconds: f64,
    differential_ppm: f64,
    weight: f64,
    gap_ms: f64,
    ready: u32,
    count: u32,
    gaps: [f64; 5],
    near: [u32; 5],
    recent: [[f64; 4]; 8],
    centered: u32,
}

/// Estimate the sustained difference in rate commands with a 30 s time constant.
/// Check a quiet five-reading window or eight readings with bounded, centered jitter.
#[export_name = "sync_step_v2"]
pub extern "C" fn sync_step(mut state: Sync, dt: f64, left: Reading, sub: Reading) -> Sync {
    if !dt.is_finite()
        || !(0.0..=6.0).contains(&dt)
        || [left.samples, sub.samples, left.rate, sub.rate]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
    {
        return Sync::default();
    }
    let gap = (sub.samples - left.samples) / 48.0;
    let ppm = (sub.rate - left.rate) * 1e6;
    let elapsed = if state.count == 0 { 1.0 } else { dt };
    let keep = (-elapsed / 30.0).exp();
    state.weight = keep * state.weight + (1.0 - keep);
    state.differential_ppm += (1.0 - keep) / state.weight * (ppm - state.differential_ppm);
    state.seconds += dt;
    state.count = state.count.saturating_add(1);
    state.gap_ms = gap;
    state.gaps.rotate_left(1);
    state.near.rotate_left(1);
    state.gaps[4] = gap;
    state.near[4] = u32::from(
        gap.abs() <= 1.0
            && [left.samples, sub.samples]
                .iter()
                .all(|v| (v - 1024.0).abs() < 61.44),
    );
    let g = state.gaps;
    let drift = (g[3] + g[4] - g[0] - g[1]).abs() / 2.0;
    let mut sorted = g;
    sorted.sort_by(f64::total_cmp);
    let spread = (sorted[3] - sorted[0]).min(sorted[4] - sorted[1]);
    // At 100 ppm the relative rate correction amounts to 0.1 ms per second.
    // Gate on a small current gap and reject unusually large differential changes.
    // This is a conservative start criterion, not a prediction of acoustic delay.
    let quiet = state.count >= 5
        && state.near.iter().sum::<u32>() >= 4
        && sorted[0] >= -1.5
        && sorted[4] <= 1.5
        && drift <= 0.5
        && spread <= 0.75
        && g.iter().sum::<f64>().abs() / 5. <= 0.5;
    // The buffer level and resampling command need not describe the same
    // controller update. Test sustained error separately from individual peaks.
    state.recent.rotate_left(1);
    state.recent[7] = [left.samples - 1024., sub.samples - 1024., gap, ppm];
    let rows = &state.recent;
    let mean = |i: usize| rows.iter().map(|r| r[i]).sum::<f64>() / 8.;
    let half_delta = rows[..4]
        .iter()
        .zip(&rows[4..])
        .map(|(a, b)| b[2] - a[2])
        .sum::<f64>()
        / 4.;
    let centered = state.count >= 8
        && mean(0).abs() <= 30.
        && mean(1).abs() <= 30.
        && mean(2).abs() <= 0.35
        && half_delta.abs() <= 0.85
        && mean(3).abs() <= 75.
        && (mean(3) - state.differential_ppm).abs() <= 100.
        && rows
            .iter()
            .all(|r| r[2].abs() <= 2.25 && r[0].abs() <= 144. && r[1].abs() <= 144.)
        && rows.iter().map(|r| r[2] * r[2]).sum::<f64>() <= 8. * 1.1 * 1.1;
    state.centered = u32::from(centered);
    state.ready = u32::from(
        (quiet || centered)
            && gap.abs() <= 0.75
            && state.near[4] == 1
            && ppm.abs() <= 250.0
            && (ppm - state.differential_ppm).abs() <= 150.0,
    );
    state
}

use super::Reading;

#[cfg(test)]
mod tests {
    use super::*;

    fn step(state: Sync, dt: f64, samples: f64, ppm: f64) -> Sync {
        sync_step(
            state,
            dt,
            Reading {
                samples: 1024.,
                rate: 1.,
            },
            Reading {
                samples,
                rate: 1. + ppm / 1e6,
            },
        )
    }

    #[test]
    fn bounded_jitter_can_settle_but_bias_and_oscillation_cannot() {
        let run = |gaps: [f64; 8], ppm: f64| {
            gaps.iter()
                .fold(Sync::default(), |s, g| step(s, 1., 1024. + g, ppm))
        };
        let centered = [-55., 40., 25., -12., 50., -45., -28., 21.];
        assert_eq!(run(centered, 25.).ready, 1);
        assert_eq!(run(centered, 135.).ready, 0);
        assert_eq!(
            run([-65., 65., -65., 65., -65., 65., -65., 20.], 0.).ready,
            0
        );
        assert_eq!(run([45., 45., 12., 32., 55., 5., 38., 20.], 0.).ready, 0);
        assert_eq!(
            run([-55., 40., 25., -12., 50., -45., -28., 37.], 0.).ready,
            0
        );
    }

    #[test]
    fn unsettled_pair_rejected() {
        for gaps in [
            [40., 30., 20., 10., 0.],
            [42., -42., 42., -42., 0.],
            [0., 0., 80., 0., 0.],
        ] {
            let mut state = Sync::default();
            for gap in gaps {
                state = step(state, 1., 1024. + gap, 0.);
            }
            assert_eq!(state.ready, 0);
        }
    }

    #[test]
    fn stable_offset_and_transient() {
        let mut state = Sync::default();
        for i in 0..60 {
            state = step(state, 1., 1020., 20.);
            assert_eq!(state.ready, u32::from(i >= 4));
        }
        assert!((state.differential_ppm - 20.).abs() < 0.001);
        assert_eq!(step(state, 1., 1062., 20.).ready, 0);
        let spike = step(state, 1., 1024., -195.);
        assert_eq!(spike.ready, 0);
        assert!((spike.differential_ppm - 20.).abs() < 10.);
    }

    #[test]
    fn missing_or_stale_data_resets() {
        let state = step(Sync::default(), 0., 1024., 42.);
        assert_eq!(step(state, 7., 1024., 0.).count, 0);
        assert_eq!(step(state, 1., 0., 0.).count, 0);
        assert_eq!(step(state, 1., 1024., f64::NAN).count, 0);
    }
}
