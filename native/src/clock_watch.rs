//! Passive render-clock diagnostics. One writer per output. Never feed an
//! observation back to the controller or alter a render request.
use serde_json::{json, Value};
use std::sync::atomic::{fence, AtomicU64, Ordering::*};

const HISTORY: usize = 16;
const BIN_S: f64 = 0.125;

// Atomic fields keep even a concurrent read well-defined. A sequence check
// prevents mixing callbacks. Only the non-RT status reader ever retries.
macro_rules! snapshot {
    ($($counter:ident),* ; $($value:ident),*) => {
        #[derive(Default, Clone, Copy)]
        pub struct Point {
            $(pub $counter: u64,)*
            $(pub $value: f64,)*
        }
        #[derive(Default)]
        struct Published {
            seq: AtomicU64,
            $($counter: AtomicU64,)*
            $($value: AtomicU64,)*
        }
        impl Published {
            fn store(&self, p: Point) {
                let seq = self.seq.load(Relaxed);
                self.seq.store(seq + 1, Relaxed);
                fence(Release);
                $(self.$counter.store(p.$counter, Relaxed);)*
                $(self.$value.store(p.$value.to_bits(), Relaxed);)*
                self.seq.store(seq + 2, Release);
            }
            fn load(&self) -> Option<Point> {
                for _ in 0..8 {
                    let seq = self.seq.load(Acquire);
                    if seq == 0 {return None;}
                    if seq & 1 != 0 {continue;}
                    let p = Point {
                        $($counter: self.$counter.load(Relaxed),)*
                        $($value: f64::from_bits(self.$value.load(Relaxed)),)*
                    };
                    fence(Acquire);
                    if self.seq.load(Relaxed) == seq {return Some(p);}
                }
                None
            }
        }
        impl Point {
            fn json(self) -> Value {
                let mut v = serde_json::Map::new();
                $(v.insert(stringify!($counter).into(), json!(self.$counter));)*
                $(v.insert(stringify!($value).into(), json!(self.$value));)*
                Value::Object(v)
            }
        }
    };
}

snapshot!(
    device_position, device_frequency, device_qpc_100ns, block, produced, submitted,
    missing, underruns, discarded, dropped, capture_faults, capture_stream,
    injected, swap, locked, predicted, reconnects, resets, epoch, events, pending,
    positive, negative, late_callbacks, capture_anchor, startup_pad, base_read;
    time_s, raw, continuous, smoothed, padding, consumed, alignment, correction, rate_ppm,
    hw_ppm, trim_ppm, integral_ppm, capture_lag_s, lag_s, phase_us, phase_time_s,
    residual, relative_residual, scheduling, queue_step, device_step, event_s,
    relative_step, scheduling_step, padding_step, raw_step, smoothed_step,
    frames, ms, monitored_s, events_per_min, net_frames, absolute_frames
);

#[derive(Default)]
pub struct Reports {
    latest: Published,
    events: [Published; HISTORY],
}

impl Reports {
    pub fn status(&self) -> Value {
        let Some(p) = self.latest.load() else {
            return Value::Null;
        };
        let mut v = p.json();
        let mut events = Vec::new();
        for n in p.events.saturating_sub(HISTORY as u64)..p.events {
            if let Some(e) = self.events[n as usize % HISTORY]
                .load()
                .filter(|e| e.events == n + 1)
            {
                let mut row = e.json();
                row["confidence"] = json!(if (e.queue_step - e.device_step).abs() <= 12.
                    && e.queue_step.abs().min(e.device_step.abs()) >= 24.
                {
                    "queue_and_position"
                } else if e.queue_step.abs().min(e.device_step.abs()) >= 24. {
                    "disagree"
                } else if e.queue_step.abs() >= 24. {
                    "queue_only"
                } else {
                    "position_only"
                });
                let multiple = e.ms.abs().round();
                row["possible_ms_multiple"] = json!((multiple >= 1.
                    && (e.ms.abs() - multiple).abs() <= 0.25)
                    .then_some(multiple as u64));
                events.push(row);
            }
        }
        v["recent_events"] = Value::Array(events);
        v
    }
}

// One slot publishes its instantaneous residual for the other. The pair is
// asynchronous by at most a callback in normal operation. Never wait for O0.
#[derive(Default)]
pub struct Reference {
    residual: AtomicU64,
    time: AtomicU64,
}

#[derive(Default, Clone, Copy)]
struct Bin {
    time: f64,
    queue: f64,
    device: f64,
    capture: f64,
    phase: f64,
    relative: f64,
    scheduling: f64,
    padding: f64,
    raw: f64,
    smoothed: f64,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) * 0.5
}

struct Detector {
    start: f64,
    samples: [Bin; 128],
    count: usize,
    history: [Bin; 7],
    filled: usize,
}

impl Default for Detector {
    fn default() -> Self {
        Self {
            start: 0.,
            samples: [Bin::default(); 128],
            count: 0,
            history: [Bin::default(); 7],
            filled: 0,
        }
    }
}

// Three quiet bins on both sides, allowing one bin to straddle the edge.
// A steady slope, late callback and one-bin excursions fail this test.
fn step(values: [f64; 7]) -> f64 {
    let mut before = [values[0], values[1], values[2]];
    let mut after = [values[4], values[5], values[6]];
    let delta = median(&mut after) - median(&mut before);
    if delta.abs() >= 24.
        && before[2] - before[0] <= 20.
        && after[2] - after[0] <= 20.
        && (after[0] - before[2] >= 16. || before[0] - after[2] >= 16.)
    {
        delta
    } else {
        0.
    }
}

impl Detector {
    fn clear(&mut self) {
        self.count = 0;
        self.filled = 0;
    }

    fn observe(&mut self, p: &mut Point, fs: f64) -> bool {
        if self.count == 0 {
            self.start = p.time_s;
        }
        let s = Bin {
            time: p.time_s,
            queue: p.residual,
            device: p.lag_s * fs,
            capture: p.capture_lag_s * fs,
            relative: p.relative_residual,
            scheduling: p.scheduling,
            padding: p.padding,
            raw: p.raw,
            smoothed: p.smoothed,
            phase: (p.capture_lag_s - p.lag_s) * 1e6,
        };
        self.samples[self.count] = s;
        self.count += 1;
        if p.time_s - self.start < BIN_S && self.count < self.samples.len() {
            return false;
        }
        let n = self.count;
        self.count = 0;
        let col = |extract: fn(Bin) -> f64| {
            let mut values = [0.; 128];
            for (dst, sample) in values.iter_mut().zip(&self.samples[..n]) {
                *dst = extract(*sample);
            }
            median(&mut values[..n])
        };
        let b = Bin {
            time: (self.start + p.time_s) * 0.5,
            queue: col(|x| x.queue),
            device: col(|x| x.device),
            capture: col(|x| x.capture),
            phase: col(|x| x.phase),
            relative: col(|x| x.relative),
            scheduling: col(|x| x.scheduling),
            padding: col(|x| x.padding),
            raw: col(|x| x.raw),
            smoothed: col(|x| x.smoothed),
        };
        p.phase_us = b.phase;
        p.phase_time_s = b.time;
        self.history.rotate_left(1);
        self.history[6] = b;
        self.filled = (self.filled + 1).min(7);
        // Freeze publication of learned rates as soon as an edge is suspected.
        p.pending = u64::from(self.history[7 - self.filled..].iter().any(|x| {
            (x.queue - b.queue).abs() >= 24.
                || (x.device - b.device).abs() >= 24.
                || (x.capture - b.capture).abs() >= 24.
        }));
        if self.filled < 7 {
            return false;
        }
        let q = step(self.history.map(|x| x.queue));
        let d = step(self.history.map(|x| x.device));
        if q == 0. && d == 0. {
            return false;
        }
        let change = |extract: fn(Bin) -> f64| {
            let mut v = self.history.map(extract);
            median(&mut v[4..]) - median(&mut v[..3])
        };
        p.relative_step = change(|x| x.relative);
        p.scheduling_step = change(|x| x.scheduling);
        p.padding_step = change(|x| x.padding);
        p.raw_step = change(|x| x.raw);
        p.smoothed_step = change(|x| x.smoothed);
        p.queue_step = q;
        p.device_step = d;
        p.frames = if q != 0. { q } else { d };
        p.ms = p.frames * 1000. / fs;
        p.event_s = self.history[3].time;
        self.filled = 3; // retain the new plateau, never count the same edge twice
        true
    }
}

#[derive(Default)]
pub struct Watch {
    detector: Detector,
    prev: Point,
    opened: f64,
    cooldown: f64,
    has_opened: bool,
}

impl Watch {
    pub fn open(&mut self, now: f64) {
        if self.has_opened {
            self.prev.reconnects += 1;
        }
        self.has_opened = true;
        self.opened = now;
        self.cooldown = now + 5.;
        self.detector.clear();
        self.prev.epoch += 1;
    }

    pub fn update(
        &mut self,
        mut p: Point,
        fs: f64,
        reference: &Reference,
        is_reference: bool,
        reports: &Reports,
    ) {
        let prev = self.prev;
        p.reconnects = prev.reconnects;
        p.resets = prev.resets;
        p.epoch = prev.epoch;
        p.events = prev.events;
        p.positive = prev.positive;
        p.negative = prev.negative;
        p.net_frames = prev.net_frames;
        p.absolute_frames = prev.absolute_frames;
        p.monitored_s = prev.monitored_s;
        p.phase_us = prev.phase_us;
        p.phase_time_s = prev.phase_time_s;
        p.pending = prev.pending;
        // Pre-render queue and correction refer to the SAME block boundary.
        // Shared-mode padding belongs to the endpoint, not to the sinc FIFO.
        p.correction = p.produced as f64 - (p.consumed - p.alignment);
        p.residual = p.continuous + 0.5 * p.block as f64 + p.padding.max(0.) - p.correction;
        p.scheduling = (p.time_s - self.opened) * fs - p.submitted as f64 + p.padding.max(0.);
        p.relative_residual = f64::NAN;
        if is_reference {
            reference.residual.store(p.residual.to_bits(), Relaxed);
            reference.time.store(p.time_s.to_bits(), Release);
        } else if (p.time_s - f64::from_bits(reference.time.load(Acquire))).abs() < 0.05 {
            p.relative_residual = p.residual - f64::from_bits(reference.residual.load(Relaxed));
        }
        p.lag_s = if p.device_frequency > 0
            && p.device_qpc_100ns > 0
            && (p.time_s - p.device_qpc_100ns as f64 / 1e7).abs() < 0.05
        {
            p.device_qpc_100ns as f64 / 1e7 - p.device_position as f64 / p.device_frequency as f64
        } else {
            f64::NAN
        };
        let dt = p.time_s - prev.time_s;
        let reset = prev.time_s >= self.opened
            && p.device_frequency != 0
            && (p.device_position < prev.device_position
                || p.device_qpc_100ns < prev.device_qpc_100ns
                || ((p.lag_s - prev.lag_s) * fs).abs() > 0.008 * fs);
        if reset {
            p.resets += 1;
        }
        // An entire missed event period can look like a large, persistent
        // queue step. Treat a late exclusive wake as a gap, never a slip.
        let late = prev.time_s >= self.opened
            && (dt > 0.05 || (p.padding.is_nan() && dt * fs > 1.8 * p.block as f64));
        p.late_callbacks = prev.late_callbacks + u64::from(late);
        let interrupted = reset
            || dt <= 0.
            || late
            || p.capture_stream != prev.capture_stream
            || p.capture_anchor != prev.capture_anchor
            || p.lag_s.is_finite() != prev.lag_s.is_finite()
            || p.capture_lag_s.is_finite() != prev.capture_lag_s.is_finite()
            || p.capture_faults != prev.capture_faults
            || p.dropped != prev.dropped
            || p.discarded != prev.discarded
            || p.missing != prev.missing
            || p.injected != prev.injected
            || p.swap != 0
            || p.swap != prev.swap
            || p.predicted == 0
            || p.locked != prev.locked;
        if interrupted {
            self.cooldown = self.cooldown.max(p.time_s + 0.5);
            self.detector.clear();
            p.epoch += 1;
        }
        if p.time_s < self.cooldown {
            p.phase_time_s = 0.;
            p.pending = 1;
        } else {
            p.monitored_s += dt;
            let confirmed = self.detector.observe(&mut p, fs);
            // Keep a durable boundary even if an entire suspect interval
            // falls between supervisor polls or only one plateau is quiet.
            if confirmed || (p.pending != 0 && prev.pending == 0) {
                p.epoch += 1;
            }
            if confirmed {
                p.events += 1;
                p.positive += u64::from(p.frames > 0.);
                p.negative += u64::from(p.frames < 0.);
                p.net_frames += p.frames;
                p.absolute_frames += p.frames.abs();
                p.events_per_min = 60. * p.events as f64 / p.monitored_s;
                reports.events[(p.events - 1) as usize % HISTORY].store(p);
            }
        }
        p.events_per_min = 60. * p.events as f64 / p.monitored_s.max(0.001);
        reports.latest.store(p);
        self.prev = p;
    }
}

#[cfg(test)]
#[path = "clock_watch_tests.rs"]
mod tests;
