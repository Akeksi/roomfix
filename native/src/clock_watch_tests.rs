use super::*;

const FS: f64 = 48000.;

struct Simulation {
    watch: Watch,
    reports: Reports,
    reference: Reference,
    drift: f64,
    correction: f64,
    seed: u64,
}

impl Simulation {
    fn new() -> Self {
        let mut watch = Watch::default();
        watch.open(100.);
        Self {
            watch,
            reports: Reports::default(),
            reference: Reference::default(),
            drift: 0.,
            correction: 0.,
            seed: 12345,
        }
    }

    fn noise(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        2. * (self.seed >> 32) as f64 / u32::MAX as f64 - 1.
    }

    fn point(&mut self, i: u64, ppm: f64, queue: f64, device: f64) -> Point {
        let t = i as f64 / 100.;
        let submitted = i * 480;
        let rate = ppm + 120. * (t * 0.5).sin();
        self.drift += ppm * 480e-6;
        self.correction += 480. - 480. / (1. + rate * 1e-6);
        let jitter = 9. * self.noise() + if i.is_multiple_of(71) { 96. } else { 0. };
        let stamp = 100. + t + (queue - self.drift + jitter) / FS;
        let lag = (device - self.drift + 4. * self.noise()) / FS;
        let continuous = 1984. + queue - self.drift + self.correction + jitter;
        Point {
            locked: 1,
            predicted: 1,
            block: 480,
            submitted,
            produced: submitted,
            rate_ppm: rate,
            consumed: submitted as f64 - self.correction,
            time_s: stamp,
            continuous,
            smoothed: 1984.,
            raw: continuous + 240. + 240. * self.noise(),
            device_frequency: FS as u64,
            device_position: ((stamp - 100. - lag) * FS).round() as u64,
            device_qpc_100ns: (stamp * 1e7).round() as u64,
            padding: f64::NAN,
            capture_lag_s: 100.,
            ..Point::default()
        }
    }

    fn send(&mut self, p: Point) {
        self.watch
            .update(p, FS, &self.reference, false, &self.reports);
    }
}

#[test]
fn signed_steps_multiples_jitter_and_smoothing() {
    let mut sim = Simulation::new();
    let mut step = 0.;
    let mut truth = Vec::new();
    for i in 1..=60000 {
        if i % 500 == 0 && (1000..60000).contains(&i) {
            let s = [48., -48., 96., -144.][(i / 500 % 4) as usize];
            step += s;
            truth.push(s);
        }
        let excursion = if i % 500 >= 250 && i % 500 < 260 {
            48.
        } else {
            0.
        };
        let p = sim.point(i, 11.5, step + excursion, step);
        sim.send(p);
        if i % 500 == 499 {
            let n = sim.watch.prev.events as usize;
            assert_eq!(n, truth.len(), "callback {i}");
            if n > 0 {
                let event = sim.reports.events[(n - 1) % HISTORY].load().unwrap();
                assert!((event.frames - truth[n - 1]).abs() < 10.);
                assert!((event.device_step - truth[n - 1]).abs() < 6.);
                assert_eq!(event.smoothed_step, 0.);
            }
        }
    }
    let status = sim.reports.status();
    assert_eq!(status["recent_events"].as_array().unwrap().len(), HISTORY);
    assert_eq!(status["events"], 118);
    assert_eq!(status["positive"], 59);
    assert_eq!(status["negative"], 59);
}

#[test]
fn stable_rate_then_real_frequency_change_no_slips() {
    let mut sim = Simulation::new();
    let mut start = (0., 0.);
    for i in 1..=120000 {
        let p = sim.point(i, if i <= 60000 { 11.5 } else { -39. }, 0., 0.);
        sim.send(p);
        let x = sim.watch.prev;
        if i == 1000 || i == 61000 {
            start = (x.phase_time_s, x.phase_us);
        }
        if i % 60000 == 0 {
            let ppm = (x.phase_us - start.1) / (x.phase_time_s - start.0);
            assert!(
                (ppm - if i == 60000 { 11.5 } else { -39. }).abs() < 0.25,
                "{ppm}"
            );
        }
    }
    assert_eq!(sim.watch.prev.events, 0);
}

#[test]
fn repeated_then_decaying_steps_do_not_depend_on_reporting() {
    for period in [100, 3000, 6000] {
        let mut sim = Simulation::new();
        let mut count = 0;
        let mut next = 2000;
        let mut seen = 0;
        for i in 1..=60000 {
            if i == next {
                count += 1;
                next += if i < 24000 {
                    2000
                } else {
                    2000 + (i - 24000) / 4
                };
            }
            let s = count as f64 * 48.;
            let p = sim.point(i, 11.5, s, s);
            sim.send(p);
            if i % period == 0 {
                let status = sim.reports.status();
                for e in status["recent_events"].as_array().unwrap() {
                    let id = e["events"].as_u64().unwrap();
                    if id > seen {
                        assert_eq!(id, seen + 1);
                        assert_eq!(e["possible_ms_multiple"], 1);
                        assert_eq!(e["confidence"], "queue_and_position");
                        seen = id;
                    }
                }
            }
        }
        assert_eq!(seen, count);
        assert_eq!(sim.watch.prev.events, count);
    }
}

#[test]
fn exclusions_and_position_only_or_queue_only_evidence() {
    let mut sim = Simulation::new();
    let mut q = 0.;
    for i in 1..=3600 {
        if i % 300 == 100 {
            q += 48.;
        }
        let mut p = sim.point(i, 11.5, q, q);
        p.missing = if i < 700 { 0 } else { 48 };
        p.discarded = if i < 1000 { 0 } else { 480 };
        p.injected = (1300..1600).contains(&i) as u64;
        p.capture_stream = (i >= 1900) as u64;
        if i == 2200 {
            sim.watch.open(p.time_s);
        }
        if i == 2800 {
            p.device_position = 0;
        }
        if i == 3100 {
            p.swap = 1;
        }
        if i == 3400 {
            p.predicted = 0;
        }
        sim.send(p);
    }
    assert_eq!(sim.watch.prev.events, 0);
    assert_eq!(sim.watch.prev.reconnects, 1);
    assert!(sim.watch.prev.resets > 0);
    for i in 3601..=4400 {
        let mut p = sim.point(
            i,
            11.5,
            q + if i >= 3800 { 48. } else { 0. },
            q + if i >= 4100 { -48. } else { 0. },
        );
        p.missing = 48;
        p.discarded = 480;
        p.capture_stream = 1;
        sim.send(p);
    }
    let status = sim.reports.status();
    assert_eq!(status["events"], 2);
    assert_eq!(status["recent_events"][0]["confidence"], "queue_only");
    assert_eq!(status["recent_events"][1]["confidence"], "position_only");
}

#[test]
fn shared_padding_and_variable_block_are_not_steps() {
    let mut sim = Simulation::new();
    for i in 1..=6000 {
        let mut p = sim.point(i, 11.5, 0., 0.);
        p.padding = if i % 600 < 300 { 96. } else { 24. };
        p.block = 480 - p.padding as u64;
        p.continuous -= p.padding * 0.5;
        sim.send(p);
    }
    assert_eq!(sim.watch.prev.events, 0);
}

#[test]
fn actual_sinc_consumption_excludes_alignment_and_compaction() {
    use crate::resampler::AsyncSincResampler;
    let mut rs = AsyncSincResampler::new(1, 4096);
    let mut sim = Simulation::new();
    let mut out = vec![vec![0.; 480]];
    let input = [0.; 2048];
    rs.push_interleaved_f32(&input, 2048);
    rs.align_start(73, 480);
    let mut expected = 0.;
    for i in 1..=1400 {
        let mut p = sim.point(i, 11.5, 0., 0.);
        p.alignment = 73.;
        p.produced = (i - 1) * 480;
        p.consumed = rs.total_consumed_exact();
        p.continuous = 1984. + expected;
        sim.send(p);
        assert!((sim.watch.prev.correction - expected).abs() < 1e-6);
        let ratio = if i < 700 { 1.00085 } else { 0.99975 };
        rs.set_ratio(ratio);
        rs.push_interleaved_f32(&input, 480);
        assert_eq!(rs.process_into(&mut out, 480), 480);
        expected += 480. - 480. / ratio;
    }
    assert_eq!(sim.watch.prev.events, 0);
}

#[test]
fn pair_residual_cancels_common_capture_movement() {
    let mut sim = Simulation::new();
    let mut hdmi = Watch::default();
    hdmi.open(100.);
    let reports = Reports::default();
    for i in 1..=1800 {
        let mut p = sim.point(i, 11.5, 0., 0.);
        if i >= 800 {
            p.continuous += 48.;
        }
        hdmi.update(p, FS, &sim.reference, true, &reports);
        if i >= 1200 {
            p.continuous += 48.;
        }
        sim.send(p);
    }
    let status = sim.reports.status();
    let edges = &status["recent_events"];
    assert_eq!(status["events"], 2);
    assert_eq!(edges[0]["relative_step"], 0.);
    assert_eq!(edges[1]["relative_step"], 48.);
}

#[test]
fn missed_render_period_is_a_gap_and_absent_position_still_allows_queue_evidence() {
    let mut sim = Simulation::new();
    for i in 1..=2000 {
        let q = if i < 800 {
            0.
        } else if i < 1300 {
            480.
        } else {
            432.
        };
        let mut p = sim.point(i, 11.5, q, 0.);
        p.device_frequency = 0;
        p.device_qpc_100ns = 0;
        sim.send(p);
    }
    let status = sim.reports.status();
    assert_eq!(status["late_callbacks"], 1);
    assert_eq!(status["events"], 1);
    assert_eq!(status["recent_events"][0]["confidence"], "queue_only");
    assert_eq!(status["phase_us"], Value::Null);
}

#[test]
fn capture_clock_jump_invalidates_learning_without_blame_on_playback() {
    let mut sim = Simulation::new();
    let mut initial_epoch = 0;
    for i in 1..=1400 {
        let mut p = sim.point(i, 11.5, 0., 0.);
        if i >= 1000 {
            p.capture_lag_s += 0.001;
        }
        sim.send(p);
        if i == 900 {
            initial_epoch = sim.watch.prev.epoch;
        }
    }
    assert!(sim.watch.prev.epoch > initial_epoch);
    assert_eq!(sim.watch.prev.events, 0);
}

#[test]
fn dma_latch_noise_and_signed_one_ms_thresholds() {
    let mut sim = Simulation::new();
    let mut step = 0.;
    let mut detected = 0;
    for i in 1..=60000 {
        if i % 1000 == 0 && i < 60000 {
            step += if i % 2000 == 0 { -36. } else { 60. };
        }
        let mut p = sim.point(i, 11.5, step, step);
        // Sum twelve uniform samples for approximately 250 us RMS
        // independent latch noise, the scale assumed by ClockKalman.
        let mut jitter = || (0..12).map(|_| sim.noise() * 6.).sum::<f64>();
        p.device_position = (p.device_position as f64 + jitter()).round() as u64;
        p.capture_lag_s += jitter() / FS;
        sim.send(p);
        if i % 1000 == 999 && i >= 1000 {
            let n = sim.watch.prev.events;
            assert_eq!(n, i / 1000);
            if n > detected {
                let event = sim.reports.events[(n - 1) as usize % HISTORY]
                    .load()
                    .unwrap();
                assert!((event.event_s - 100. - (i / 1000) as f64 * 10.).abs() < 0.25);
            }
            detected = n;
        }
    }
    assert_eq!(sim.watch.prev.events, 59);
}
