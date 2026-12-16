//! 64-bit audio DSP graph compatible with RoomFix's CamillaDSP YAML pipeline format.
//!
//! Supports `Mixer`, `Biquad` (`Peaking`, `Lowpass`, `Highpass`, `LowpassFO`, `HighpassFO`,
//! `Lowshelf`, `Highshelf`, `Allpass`), `Gain`, and `Delay` (`samples` or `ms`, with optional
//! linear subsample interpolation). All filter arithmetic runs in IEEE-754 `f64` Transposed
//! Direct Form II for minimal quantization noise even on deep 20 Hz room-EQ filters.

use serde_json::Value;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

const DENORMAL_GUARD: f64 = 1e-30;

#[inline]
pub fn db_to_lin(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

#[derive(Clone, Debug)]
pub struct BiquadCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl BiquadCoeffs {
    /// Exact match to `roomfix/dsp.py:coeffs()` (RBJ Audio EQ Cookbook / bilinear 1st-order).
    pub fn from_params(params: &Value, fs: f64) -> Result<Self, String> {
        let kind = params
            .get("type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Biquad missing 'type'".to_string())?;
        let freq = params
            .get("freq")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("Biquad {kind} missing 'freq'"))?;
        if !(freq > 0.0 && freq < 0.5 * fs) {
            return Err(format!("Biquad {kind} freq {freq} out of range for fs={fs}"));
        }

        if kind == "LowpassFO" || kind == "HighpassFO" {
            let k = (PI * freq / fs).tan();
            let a1 = (k - 1.0) / (k + 1.0);
            if kind == "LowpassFO" {
                let b = k / (k + 1.0);
                return Ok(Self { b0: b, b1: b, b2: 0.0, a1, a2: 0.0 });
            } else {
                let b = 1.0 / (k + 1.0);
                return Ok(Self { b0: b, b1: -b, b2: 0.0, a1, a2: 0.0 });
            }
        }

        let w = 2.0 * PI * freq / fs;
        let cs = w.cos();
        let sn = w.sin();
        let q = params.get("q").and_then(|v| v.as_f64()).unwrap_or(FRAC_1_SQRT_2);
        if !q.is_finite() || q <= 0.0 {
            return Err(format!("Biquad {kind} invalid q={q}"));
        }
        let alpha = sn / (2.0 * q);

        let (b0, b1, b2, a0, a1, a2) = match kind {
            "Peaking" => {
                let gain = params.get("gain").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let a = 10.0_f64.powf(gain / 40.0);
                (
                    1.0 + alpha * a,
                    -2.0 * cs,
                    1.0 - alpha * a,
                    1.0 + alpha / a,
                    -2.0 * cs,
                    1.0 - alpha / a,
                )
            }
            "Lowpass" => (
                (1.0 - cs) * 0.5,
                1.0 - cs,
                (1.0 - cs) * 0.5,
                1.0 + alpha,
                -2.0 * cs,
                1.0 - alpha,
            ),
            "Highpass" => (
                (1.0 + cs) * 0.5,
                -(1.0 + cs),
                (1.0 + cs) * 0.5,
                1.0 + alpha,
                -2.0 * cs,
                1.0 - alpha,
            ),
            "Lowshelf" => {
                let gain = params.get("gain").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let a = 10.0_f64.powf(gain / 40.0);
                let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) - (a - 1.0) * cs + two_sqrt_a_alpha),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cs),
                    a * ((a + 1.0) - (a - 1.0) * cs - two_sqrt_a_alpha),
                    (a + 1.0) + (a - 1.0) * cs + two_sqrt_a_alpha,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cs),
                    (a + 1.0) + (a - 1.0) * cs - two_sqrt_a_alpha,
                )
            }
            "Highshelf" => {
                let gain = params.get("gain").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let a = 10.0_f64.powf(gain / 40.0);
                let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) + (a - 1.0) * cs + two_sqrt_a_alpha),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cs),
                    a * ((a + 1.0) + (a - 1.0) * cs - two_sqrt_a_alpha),
                    (a + 1.0) - (a - 1.0) * cs + two_sqrt_a_alpha,
                    2.0 * ((a - 1.0) - (a + 1.0) * cs),
                    (a + 1.0) - (a - 1.0) * cs - two_sqrt_a_alpha,
                )
            }
            "Allpass" => (
                1.0 - alpha,
                -2.0 * cs,
                1.0 + alpha,
                1.0 + alpha,
                -2.0 * cs,
                1.0 - alpha,
            ),
            other => return Err(format!("Unsupported biquad type: {other}")),
        };

        Ok(Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        })
    }
}

#[derive(Clone, Debug)]
struct BiquadState {
    c: BiquadCoeffs,
    z1: f64,
    z2: f64,
}

impl BiquadState {
    fn new(c: BiquadCoeffs) -> Self {
        Self { c, z1: 0.0, z2: 0.0 }
    }

    #[inline]
    fn process_sample(&mut self, x: f64) -> f64 {
        let y = self.c.b0 * x + self.z1;
        self.z1 = self.c.b1 * x - self.c.a1 * y + self.z2;
        self.z2 = self.c.b2 * x - self.c.a2 * y;
        if self.z1.abs() < DENORMAL_GUARD {
            self.z1 = 0.0;
        }
        if self.z2.abs() < DENORMAL_GUARD {
            self.z2 = 0.0;
        }
        y
    }

    fn process_slice(&mut self, data: &mut [f64]) {
        for s in data.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

#[derive(Clone, Debug)]
struct DelayState {
    buf: Vec<f64>,
    pos: usize,
    delay_int: usize,
    frac: f64,
}

impl DelayState {
    fn new(delay_samples: f64) -> Self {
        let clamped = delay_samples.max(0.0);
        let delay_int = clamped.floor() as usize;
        let frac = clamped - delay_int as f64;
        // Allocate at least delay_int + 2 slots so linear fractional interpolation never aliases.
        let len = (delay_int + 2).next_power_of_two().max(4);
        Self {
            buf: vec![0.0; len],
            pos: 0,
            delay_int,
            frac,
        }
    }

    fn process_slice(&mut self, data: &mut [f64]) {
        if self.delay_int == 0 && self.frac <= 1e-9 {
            return;
        }
        let mask = self.buf.len() - 1;
        for s in data.iter_mut() {
            let x = *s;
            self.buf[self.pos] = x;
            let idx0 = self.pos.wrapping_sub(self.delay_int) & mask;
            let y = if self.frac > 1e-9 {
                let idx1 = self.pos.wrapping_sub(self.delay_int + 1) & mask;
                self.buf[idx0] * (1.0 - self.frac) + self.buf[idx1] * self.frac
            } else {
                self.buf[idx0]
            };
            self.pos = (self.pos + 1) & mask;
            *s = y;
        }
    }
}

#[derive(Clone, Debug)]
struct MixerSpec {
    out_ch: usize,
    /// `(dest_ch, Vec<(src_ch, linear_gain)>)`
    routes: Vec<(usize, Vec<(usize, f64)>)>,
}

#[derive(Clone, Debug)]
enum FilterNode {
    Biquad(BiquadState),
    Gain(f64),
    Delay(DelayState),
}

#[derive(Clone, Debug)]
enum PipelineStep {
    Mixer(MixerSpec),
    Filter {
        channels: Vec<usize>,
        /// One independent chain of nodes per channel in `channels`.
        chains: Vec<Vec<FilterNode>>,
    },
}

/// Complete compiled, stateful DSP graph for one output DAC.
#[derive(Clone, Debug)]
pub struct Pipeline {
    pub in_ch: usize,
    pub out_ch: usize,
    steps: Vec<PipelineStep>,
    /// Reusable planar scratch buffers to guarantee zero allocations in `process()`.
    buf_a: Vec<Vec<f64>>,
    buf_b: Vec<Vec<f64>>,
}

impl Pipeline {
    /// Compile a CamillaDSP-compatible JSON config object (`devices`, `mixers`, `filters`, `pipeline`).
    pub fn from_config_json(conf: &Value, fs: f64) -> Result<Self, String> {
        let dev = conf
            .get("devices")
            .ok_or_else(|| "Config missing 'devices'".to_string())?;
        let in_ch = dev
            .get("capture")
            .and_then(|c| c.get("channels"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "Config missing devices.capture.channels".to_string())?
            as usize;
        let out_ch = dev
            .get("playback")
            .and_then(|p| p.get("channels"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "Config missing devices.playback.channels".to_string())?
            as usize;
        if in_ch == 0 || out_ch == 0 || in_ch > 32 || out_ch > 32 {
            return Err(format!("Unsupported channel counts in={in_ch} out={out_ch}"));
        }

        let mixers_map = conf.get("mixers").and_then(|v| v.as_object());
        let filters_map = conf.get("filters").and_then(|v| v.as_object());
        let raw_steps = conf
            .get("pipeline")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "Config missing 'pipeline' array".to_string())?;

        let mut steps = Vec::with_capacity(raw_steps.len());
        let mut cur_ch = in_ch;
        let mut max_ch = in_ch.max(out_ch);

        for step in raw_steps {
            let stype = step
                .get("type")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Pipeline step missing 'type'".to_string())?;
            match stype {
                "Mixer" => {
                    let name = step
                        .get("name")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "Mixer step missing 'name'".to_string())?;
                    let mobj = mixers_map
                        .and_then(|m| m.get(name))
                        .ok_or_else(|| format!("Unknown mixer '{name}'"))?;
                    let ch = mobj
                        .get("channels")
                        .ok_or_else(|| format!("Mixer '{name}' missing 'channels'"))?;
                    let m_in = ch.get("in").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let m_out = ch.get("out").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    if m_in != cur_ch {
                        return Err(format!(
                            "Mixer '{name}' expects {m_in} inputs but previous stage has {cur_ch}"
                        ));
                    }
                    let mut routes = Vec::new();
                    if let Some(mapping) = mobj.get("mapping").and_then(|v| v.as_array()) {
                        for entry in mapping {
                            let dest = entry
                                .get("dest")
                                .and_then(|v| v.as_u64())
                                .ok_or_else(|| format!("Mixer '{name}' mapping missing 'dest'"))?
                                as usize;
                            if dest >= m_out {
                                return Err(format!(
                                    "Mixer '{name}' dest {dest} out of bounds for {m_out} outputs"
                                ));
                            }
                            let mut srcs = Vec::new();
                            if let Some(sarr) = entry.get("sources").and_then(|v| v.as_array()) {
                                for s in sarr {
                                    let sch = s
                                        .get("channel")
                                        .and_then(|v| v.as_u64())
                                        .ok_or_else(|| format!("Mixer '{name}' source missing channel"))?
                                        as usize;
                                    if sch >= m_in {
                                        return Err(format!(
                                            "Mixer '{name}' source {sch} out of bounds for {m_in} inputs"
                                        ));
                                    }
                                    let gain_db = s.get("gain").and_then(|v| v.as_f64()).unwrap_or(0.0);
                                    let inverted = s.get("inverted").and_then(|v| v.as_bool()).unwrap_or(false);
                                    let mut lin = db_to_lin(gain_db);
                                    if inverted {
                                        lin = -lin;
                                    }
                                    srcs.push((sch, lin));
                                }
                            }
                            routes.push((dest, srcs));
                        }
                    }
                    cur_ch = m_out;
                    max_ch = max_ch.max(cur_ch);
                    steps.push(PipelineStep::Mixer(MixerSpec {
                        out_ch: m_out,
                        routes,
                    }));
                }
                "Filter" => {
                    let channels: Vec<usize> = match step.get("channels").and_then(|v| v.as_array()) {
                        Some(arr) => arr
                            .iter()
                            .filter_map(|v| v.as_u64().map(|x| x as usize))
                            .collect(),
                        None => (0..cur_ch).collect(),
                    };
                    for &c in &channels {
                        if c >= cur_ch {
                            return Err(format!(
                                "Filter channel {c} out of bounds for {cur_ch} active channels"
                            ));
                        }
                    }
                    let names = step
                        .get("names")
                        .and_then(|v| v.as_array())
                        .ok_or_else(|| "Filter step missing 'names'".to_string())?;
                    let mut template = Vec::with_capacity(names.len());
                    for nv in names {
                        let fname = nv
                            .as_str()
                            .ok_or_else(|| "Filter name must be string".to_string())?;
                        let fobj = filters_map
                            .and_then(|m| m.get(fname))
                            .ok_or_else(|| format!("Unknown filter '{fname}'"))?;
                        let ftype = fobj
                            .get("type")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| format!("Filter '{fname}' missing 'type'"))?;
                        let params = fobj
                            .get("parameters")
                            .ok_or_else(|| format!("Filter '{fname}' missing 'parameters'"))?;
                        let node = match ftype {
                            "Biquad" => FilterNode::Biquad(BiquadState::new(
                                BiquadCoeffs::from_params(params, fs)?,
                            )),
                            "Gain" => {
                                let g = params.get("gain").and_then(|v| v.as_f64()).unwrap_or(0.0);
                                let inv = params.get("inverted").and_then(|v| v.as_bool()).unwrap_or(false);
                                let mut lin = db_to_lin(g);
                                if inv {
                                    lin = -lin;
                                }
                                FilterNode::Gain(lin)
                            }
                            "Delay" => {
                                let d = params.get("delay").and_then(|v| v.as_f64()).unwrap_or(0.0);
                                let unit = params.get("unit").and_then(|v| v.as_str()).unwrap_or("ms");
                                let sub = params.get("subsample").and_then(|v| v.as_bool()).unwrap_or(false);
                                let raw_samples = match unit {
                                    "samples" => d,
                                    "ms" => d * fs / 1000.0,
                                    "mm" => d * fs / 343000.0,
                                    other => return Err(format!("Unsupported delay unit '{other}'")),
                                };
                                let samples = if sub { raw_samples } else { raw_samples.round() };
                                FilterNode::Delay(DelayState::new(samples))
                            }
                            other => return Err(format!("Unsupported filter type '{other}'")),
                        };
                        template.push(node);
                    }
                    let chains = (0..channels.len()).map(|_| template.clone()).collect();
                    steps.push(PipelineStep::Filter { channels, chains });
                }
                other => return Err(format!("Unsupported pipeline step type '{other}'")),
            }
        }

        if cur_ch != out_ch {
            return Err(format!(
                "Pipeline outputs {cur_ch} channels, expected playback channels {out_ch}"
            ));
        }

        let init_cap = 2048;
        let buf_a = (0..max_ch).map(|_| Vec::with_capacity(init_cap)).collect();
        let buf_b = (0..max_ch).map(|_| Vec::with_capacity(init_cap)).collect();

        Ok(Self {
            in_ch,
            out_ch,
            steps,
            buf_a,
            buf_b,
        })
    }

    /// Build a silent pipeline passing `in_ch` -> `out_ch` all zeros (used during safe mute swaps).
    pub fn silent(in_ch: usize, out_ch: usize) -> Self {
        let max_ch = in_ch.max(out_ch);
        Self {
            in_ch,
            out_ch,
            steps: vec![PipelineStep::Mixer(MixerSpec {
                out_ch,
                routes: Vec::new(),
            })],
            buf_a: (0..max_ch).map(|_| Vec::with_capacity(2048)).collect(),
            buf_b: (0..max_ch).map(|_| Vec::with_capacity(2048)).collect(),
        }
    }

    /// Process planar input `input[ch][frame]` into `output[ch][frame]` (both must have `frames` samples).
    pub fn process_planar(&mut self, input: &[&[f64]], output: &mut [Vec<f64>], frames: usize) {
        debug_assert_eq!(input.len(), self.in_ch);
        debug_assert_eq!(output.len(), self.out_ch);
        for ch in 0..self.in_ch {
            self.buf_a[ch].resize(frames, 0.0);
            self.buf_a[ch][..frames].copy_from_slice(&input[ch][..frames]);
        }

        let mut use_a = true;
        for step in &mut self.steps {
            match step {
                PipelineStep::Mixer(spec) => {
                    let (src_bufs, dst_bufs) = if use_a {
                        (&self.buf_a, &mut self.buf_b)
                    } else {
                        (&self.buf_b, &mut self.buf_a)
                    };
                    for dst in dst_bufs.iter_mut().take(spec.out_ch) {
                        dst.resize(frames, 0.0);
                        dst[..frames].fill(0.0);
                    }
                    for (dst_ch, srcs) in &spec.routes {
                        let dst = &mut dst_bufs[*dst_ch][..frames];
                        for &(src_ch, gain) in srcs {
                            let src = &src_bufs[src_ch][..frames];
                            for i in 0..frames {
                                dst[i] += src[i] * gain;
                            }
                        }
                    }
                    use_a = !use_a;
                }
                PipelineStep::Filter { channels, chains } => {
                    let cur_bufs = if use_a { &mut self.buf_a } else { &mut self.buf_b };
                    for (&ch, chain) in channels.iter().zip(chains.iter_mut()) {
                        let data = &mut cur_bufs[ch][..frames];
                        for node in chain.iter_mut() {
                            match node {
                                FilterNode::Biquad(bq) => bq.process_slice(data),
                                FilterNode::Gain(g) => {
                                    let gain = *g;
                                    for s in data.iter_mut() {
                                        *s *= gain;
                                    }
                                }
                                FilterNode::Delay(dl) => dl.process_slice(data),
                            }
                        }
                    }
                }
            }
        }

        let final_bufs = if use_a { &self.buf_a } else { &self.buf_b };
        for ch in 0..self.out_ch {
            output[ch].resize(frames, 0.0);
            output[ch][..frames].copy_from_slice(&final_bufs[ch][..frames]);
        }
    }
}

/// Smooth master volume & mute ramp (100 ms ramp time matching CamillaDSP `volume_ramp_time: 100`).
#[derive(Clone, Debug)]
pub struct VolumeRamp {
    current: f64,
    target: f64,
    step: f64,
    remaining: usize,
    ramp_samples: usize,
}

impl VolumeRamp {
    pub fn new(initial_db: f64, muted: bool, fs: f64, ramp_ms: f64) -> Self {
        let g = if muted { 0.0 } else { db_to_lin(initial_db.min(0.0)) };
        let ramp_samples = ((fs * ramp_ms / 1000.0).round() as usize).max(1);
        Self {
            current: g,
            target: g,
            step: 0.0,
            remaining: 0,
            ramp_samples,
        }
    }

    pub fn set_target(&mut self, db: f64, muted: bool) {
        let want = if muted { 0.0 } else { db_to_lin(db.min(0.0)) };
        if (want - self.target).abs() > 1e-12 {
            self.target = want;
            self.remaining = self.ramp_samples;
            self.step = (want - self.current) / self.remaining as f64;
        }
    }

    #[inline]
    pub fn next_gain(&mut self) -> f64 {
        if self.remaining > 0 {
            self.current += self.step;
            self.remaining -= 1;
            if self.remaining == 0 {
                self.current = self.target;
            }
        }
        self.current
    }

    pub fn apply_planar(&mut self, buffers: &mut [Vec<f64>], frames: usize) {
        if self.remaining == 0 {
            let g = self.current;
            if (g - 1.0).abs() <= 1e-12 {
                return;
            }
            if g <= 1e-12 {
                for ch in buffers.iter_mut() {
                    ch[..frames].fill(0.0);
                }
                return;
            }
            for ch in buffers.iter_mut() {
                for s in &mut ch[..frames] {
                    *s *= g;
                }
            }
            return;
        }
        for i in 0..frames {
            let g = self.next_gain();
            for ch in buffers.iter_mut() {
                ch[i] *= g;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn biquad_peaking_gain_and_crossover_sum_accurately() {
        let fs = 48000.0;
        // Test Peaking +6 dB at 1000 Hz Q=2.0 on a 1000 Hz sine wave
        let params = json!({"type": "Peaking", "freq": 1000.0, "q": 2.0, "gain": 6.0});
        let mut bq = BiquadState::new(BiquadCoeffs::from_params(&params, fs).unwrap());
        let n = 4800;
        let mut sig: Vec<f64> = (0..n).map(|i| (2.0 * PI * 1000.0 * i as f64 / fs).sin()).collect();
        bq.process_slice(&mut sig);
        let rms_in = (0.5_f64).sqrt();
        let tail = &sig[n / 2..];
        let rms_out = (tail.iter().map(|x| x * x).sum::<f64>() / tail.len() as f64).sqrt();
        let gain_db = 20.0 * (rms_out / rms_in).log10();
        assert!((gain_db - 6.0).abs() < 0.01, "expected +6.0 dB, got {gain_db}");

        // Test LR4 (two 2nd-order Butterworth Q=0.7071068) HP + LP sums flat at crossover 1000 Hz!
        let lp_p = json!({"type": "Lowpass", "freq": 1000.0, "q": FRAC_1_SQRT_2});
        let hp_p = json!({"type": "Highpass", "freq": 1000.0, "q": FRAC_1_SQRT_2});
        let mut lp1 = BiquadState::new(BiquadCoeffs::from_params(&lp_p, fs).unwrap());
        let mut lp2 = BiquadState::new(BiquadCoeffs::from_params(&lp_p, fs).unwrap());
        let mut hp1 = BiquadState::new(BiquadCoeffs::from_params(&hp_p, fs).unwrap());
        let mut hp2 = BiquadState::new(BiquadCoeffs::from_params(&hp_p, fs).unwrap());
        let orig: Vec<f64> = (0..n).map(|i| (2.0 * PI * 1000.0 * i as f64 / fs).sin()).collect();
        let mut lo = orig.clone();
        let mut hi = orig.clone();
        lp1.process_slice(&mut lo);
        lp2.process_slice(&mut lo);
        hp1.process_slice(&mut hi);
        hp2.process_slice(&mut hi);
        let sum_tail: Vec<f64> = lo[n / 2..].iter().zip(&hi[n / 2..]).map(|(a, b)| a + b).collect();
        let sum_rms = (sum_tail.iter().map(|x| x * x).sum::<f64>() / sum_tail.len() as f64).sqrt();
        let sum_db = 20.0 * (sum_rms / rms_in).log10();
        assert!(sum_db.abs() < 0.01, "LR4 sum at fc should be 0.0 dB, got {sum_db}");
    }

    #[test]
    fn full_pipeline_mixer_delay_invert_and_volume_ramp() {
        let conf = json!({
            "devices": {
                "samplerate": 48000,
                "capture": {"channels": 2},
                "playback": {"channels": 2}
            },
            "mixers": {
                "m1": {
                    "channels": {"in": 2, "out": 2},
                    "mapping": [
                        {"dest": 0, "sources": [{"channel": 0, "gain": 0.0, "inverted": false}]},
                        {"dest": 1, "sources": [{"channel": 0, "gain": -6.020599913, "inverted": true}]}
                    ]
                }
            },
            "filters": {
                "dly": {"type": "Delay", "parameters": {"delay": 5, "unit": "samples"}}
            },
            "pipeline": [
                {"type": "Mixer", "name": "m1"},
                {"type": "Filter", "channels": [1], "names": ["dly"]}
            ]
        });
        let mut pipe = Pipeline::from_config_json(&conf, 48000.0).unwrap();
        let mut ch0 = vec![0.0; 16];
        let ch1 = vec![0.0; 16];
        ch0[2] = 1.0;
        let mut out = vec![vec![0.0; 16]; 2];
        pipe.process_planar(&[&ch0, &ch1], &mut out, 16);
        assert!((out[0][2] - 1.0).abs() < 1e-12);
        assert!((out[1][7] - (-0.5)).abs() < 1e-6);

        // Volume ramp smoothly moves from 0 dB to mute over 100 ms
        let mut vr = VolumeRamp::new(0.0, false, 48000.0, 10.0); // 480 samples
        vr.set_target(0.0, true);
        let mut ones = vec![vec![1.0; 600]];
        vr.apply_planar(&mut ones, 600);
        assert!((ones[0][0] - (1.0 - 1.0 / 480.0)).abs() < 1e-6);
        assert!((ones[0][239] - 0.5).abs() < 0.01);
        assert_eq!(ones[0][479], 0.0);
        assert_eq!(ones[0][599], 0.0);
    }
}
