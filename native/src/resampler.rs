//! High-precision 128-tap 1024-phase Kaiser-Bessel windowed polyphase sinc resampler.
//!
//! Designed specifically for continuous asynchronous clock-drift compensation (`Â±5000 ppm`)
//! at 48 kHz. See band_accuracy for the tested passband and error bounds.

use std::f64::consts::PI;

pub const SINC_TAPS: usize = 128;
pub const HALF_TAPS: usize = SINC_TAPS / 2; // 64 samples group delay (1.333 ms @ 48 kHz)
const OVERSAMPLE: usize = 1024;
const KAISER_BETA: f64 = 12.0; // > 115 dB sidelobe attenuation
const CUTOFF: f64 = 0.945; // flat past 21.5 kHz @ 48 kHz, full aliasing rejection at Nyquist

/// Modified Bessel function of the first kind, order 0: I_0(x).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half_x = 0.5 * x;
    for k in 1..40 {
        term *= (half_x / k as f64).powi(2);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Precomputed polyphase sinc table: `(OVERSAMPLE + 1)` rows of `SINC_TAPS` coefficients.
/// Row `p` evaluates the windowed sinc shifted by fractional offset `frac = p / OVERSAMPLE`
/// in `[0.0, 1.0]`, normalized to exact unity DC gain per phase.
#[derive(Clone)]
struct SincTable {
    /// Flat `[phase * SINC_TAPS + tap]` for cache-friendly inner loop.
    coeffs: Vec<f64>,
    stereo: StereoKernel,
}

type StereoKernel = unsafe fn(&[f64], &[f64], &[f64], &[f64], f64) -> (f64, f64);

fn stereo_scalar(l: &[f64], r: &[f64], a: &[f64], b: &[f64], f: f64) -> (f64, f64) {
    let mut x = [0.; 4];
    let mut y = [0.; 4];
    for i in 0..SINC_TAPS {
        let c = a[i] + (b[i] - a[i]) * f;
        x[i % 4] += l[i] * c;
        y[i % 4] += r[i] * c;
    }
    (x.iter().sum(), y.iter().sum())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn stereo_avx(l: &[f64], r: &[f64], a: &[f64], b: &[f64], f: f64) -> (f64, f64) {
    use std::arch::x86_64::*;
    let f = _mm256_set1_pd(f);
    let mut x = [_mm256_setzero_pd(); 4];
    let mut y = x;
    // Caller slices exactly one full row. Unaligned loads allow any history cursor.
    const {
        assert!(SINC_TAPS.is_multiple_of(16));
    }
    for i in (0..SINC_TAPS).step_by(16) {
        for j in 0..4 {
            let k = i + 4 * j;
            let v = _mm256_loadu_pd(a.as_ptr().add(k));
            let w = _mm256_loadu_pd(b.as_ptr().add(k));
            let c = _mm256_fmadd_pd(_mm256_sub_pd(w, v), f, v);
            x[j] = _mm256_fmadd_pd(_mm256_loadu_pd(l.as_ptr().add(k)), c, x[j]);
            y[j] = _mm256_fmadd_pd(_mm256_loadu_pd(r.as_ptr().add(k)), c, y[j]);
        }
    }
    let reduce = |v: [__m256d; 4]| {
        let sum = _mm256_add_pd(_mm256_add_pd(v[0], v[1]), _mm256_add_pd(v[2], v[3]));
        let mut lanes = [0.; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), sum);
        lanes.iter().sum()
    };
    (reduce(x), reduce(y))
}

fn stereo_kernel() -> StereoKernel {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return stereo_avx;
    }
    stereo_scalar
}

impl SincTable {
    fn build() -> Self {
        let mut coeffs = vec![0.0_f64; (OVERSAMPLE + 1) * SINC_TAPS];
        let inv_i0 = 1.0 / bessel_i0(KAISER_BETA);
        let half = HALF_TAPS as f64;

        for p in 0..=OVERSAMPLE {
            let frac = p as f64 / OVERSAMPLE as f64;
            let row = &mut coeffs[p * SINC_TAPS..(p + 1) * SINC_TAPS];
            let mut sum = 0.0;
            for (k, slot) in row.iter_mut().enumerate() {
                // Sample index relative to the interpolation instant (k_center = HALF_TAPS - 1 + frac)
                // For input samples x[i - HALF_TAPS + 1 + k] evaluated at time (i + frac):
                // distance d = (i + frac) - (i - HALF_TAPS + 1 + k) = (HALF_TAPS - 1 - k) + frac
                let d = (HALF_TAPS as f64 - 1.0 - k as f64) + frac;
                let norm = d / half;
                let w = if norm.abs() < 1.0 {
                    bessel_i0(KAISER_BETA * (1.0 - norm * norm).sqrt()) * inv_i0
                } else {
                    0.0
                };
                let x = CUTOFF * d;
                let sinc = if x.abs() < 1e-12 {
                    CUTOFF
                } else {
                    (PI * x).sin() / (PI * d)
                };
                let val = sinc * w;
                *slot = val;
                sum += val;
            }
            if sum.abs() > 1e-12 {
                for slot in row.iter_mut() {
                    *slot /= sum;
                }
            }
        }
        Self {
            coeffs,
            stereo: stereo_kernel(),
        }
    }

    #[inline]
    fn interpolate(&self, hist: &[f64], base: usize, frac: f64) -> f64 {
        let scaled = frac.clamp(0.0, 1.0) * OVERSAMPLE as f64;
        let idx = (scaled.floor() as usize).min(OVERSAMPLE - 1);
        let alpha = scaled - idx as f64;
        let one_minus = 1.0 - alpha;
        let row0 = &self.coeffs[idx * SINC_TAPS..(idx + 1) * SINC_TAPS];
        let row1 = &self.coeffs[(idx + 1) * SINC_TAPS..(idx + 2) * SINC_TAPS];
        let src = &hist[base..base + SINC_TAPS];
        let mut acc0 = 0.0_f64;
        let mut acc1 = 0.0_f64;
        for k in 0..SINC_TAPS {
            let s = src[k];
            acc0 += s * row0[k];
            acc1 += s * row1[k];
        }
        acc0 * one_minus + acc1 * alpha
    }
}

/// Multi-channel continuous-ratio asynchronous polyphase sinc resampler.
///
/// Ratio convention matches CamillaDSP:
/// `ratio = f_out / f_in = 1.0 + rate_ppm * 1e-6`.
/// - `ratio > 1.0` produces MORE output samples per input sample (input step `1.0 / ratio < 1.0`).
/// - `ratio < 1.0` produces FEWER output samples per input sample (input step `1.0 / ratio > 1.0`).
pub struct AsyncSincResampler {
    channels: usize,
    table: &'static SincTable,
    /// Per-channel contiguous input history buffer.
    /// Ready samples sit at `history[ch][0..buffered]`.
    /// Read cursor is `read_pos` (integer part) + `frac_pos` in `[0.0, 1.0)`.
    /// Evaluating an output sample at `(read_pos + frac_pos)` reads
    /// `history[ch][read_pos - (HALF_TAPS - 1) .. read_pos + HALF_TAPS + 1]`.
    history: Vec<Vec<f64>>,
    buffered: usize,
    read_pos: usize,
    frac_pos: f64,
    total_dropped: u64,
    ratio: f64,
}

impl AsyncSincResampler {
    pub fn new(channels: usize, max_history: usize) -> Self {
        let cap = max_history.max(SINC_TAPS * 8);
        // Pre-seed HALF_TAPS zeros so the first real input sample aligns cleanly at `read_pos = HALF_TAPS - 1`.
        let mut history = Vec::with_capacity(channels);
        for _ in 0..channels {
            let mut v = Vec::with_capacity(cap);
            v.resize(HALF_TAPS - 1, 0.0);
            history.push(v);
        }
        Self {
            channels,
            table: {
                static TABLE: std::sync::OnceLock<SincTable> = std::sync::OnceLock::new();
                TABLE.get_or_init(SincTable::build)
            },
            history,
            buffered: HALF_TAPS - 1,
            read_pos: HALF_TAPS - 1,
            frac_pos: 0.0,
            total_dropped: 0,
            ratio: 1.0,
        }
    }

    /// Drop only queued source frames before the first render, retaining enough
    /// lookahead for a full block. total_consumed_exact includes this advance.
    pub fn align_start(&mut self, excess: usize, block: usize) {
        let available = self
            .buffered
            .saturating_sub(self.read_pos + HALF_TAPS + block + 1);
        self.read_pos += excess.min(available);
    }

    pub fn set_ratio(&mut self, ratio: f64) {
        self.ratio = ratio.clamp(0.95, 1.05);
    }

    /// Exact cumulative number of input frames consumed by this resampler since construction.
    pub fn total_consumed_exact(&self) -> f64 {
        (self.total_dropped as f64) + (self.read_pos as f64 - (HALF_TAPS - 1) as f64) + self.frac_pos
    }

    /// Number of unconsumed input samples currently queued inside the resampler (exact fractional).
    pub fn input_queued_exact(&self) -> f64 {
        (self.buffered as f64) - (self.read_pos as f64 + self.frac_pos)
    }

    /// Append `frames` interleaved `f32` input samples (channels = `self.channels`) into history.
    pub fn push_interleaved_f32(&mut self, interleaved: &[f32], frames: usize) {
        debug_assert!(interleaved.len() >= frames * self.channels);
        self.compact_if_needed(frames);
        for ch in 0..self.channels {
            let dst = &mut self.history[ch];
            dst.reserve(frames);
            for i in 0..frames {
                dst.push(interleaved[i * self.channels + ch] as f64);
            }
        }
        self.buffered += frames;
    }

    /// Append `frames` planar `f64` input samples into history.
    pub fn push_planar_f64(&mut self, input: &[&[f64]], frames: usize) {
        debug_assert_eq!(input.len(), self.channels);
        self.compact_if_needed(frames);
        for ch in 0..self.channels {
            self.history[ch].extend_from_slice(&input[ch][..frames]);
        }
        self.buffered += frames;
    }

    fn compact_if_needed(&mut self, incoming: usize) {
        let keep_before = HALF_TAPS - 1;
        if self.read_pos > keep_before + 1024 || self.buffered + incoming > self.history[0].capacity() {
            let drop_n = self.read_pos.saturating_sub(keep_before);
            if drop_n > 0 {
                for ch in 0..self.channels {
                    self.history[ch].drain(0..drop_n);
                }
                self.buffered -= drop_n;
                self.read_pos -= drop_n;
                self.total_dropped = self.total_dropped.saturating_add(drop_n as u64);
            }
        }
    }

    /// Maximum output frames producible from currently buffered input without underrunning.
    pub fn available_output_frames(&self) -> usize {
        // Need `base + SINC_TAPS <= buffered`, where `base = read_pos - (HALF_TAPS - 1)`.
        // Thus max valid `read_pos` is `buffered - HALF_TAPS - 1`.
        if self.buffered <= self.read_pos + HALF_TAPS + 1 {
            return 0;
        }
        let avail_in = (self.buffered - HALF_TAPS - 1) as f64 - (self.read_pos as f64 + self.frac_pos);
        if avail_in <= 0.0 {
            return 0;
        }
        (avail_in * self.ratio).floor().max(0.0) as usize
    }

    /// Produce up to `max_out` planar `f64` output frames into `out[ch][0..produced]`.
    /// Returns the number of output frames actually generated.
    pub fn process_into(&mut self, out: &mut [Vec<f64>], max_out: usize) -> usize {
        debug_assert_eq!(out.len(), self.channels);
        let step = 1.0 / self.ratio;
        let max_read = self.buffered.saturating_sub(HALF_TAPS + 1);
        for ch in out.iter_mut() {
            if ch.len() < max_out {
                ch.resize(max_out, 0.0);
            }
        }

        let mut produced = 0;
        while produced < max_out && self.read_pos <= max_read {
            let base = self.read_pos - (HALF_TAPS - 1);
            let frac = self.frac_pos;
            if self.channels == 2 {
                let t = frac * OVERSAMPLE as f64;
                let idx = (t as usize).min(OVERSAMPLE - 1);
                let (a, b) = self.table.coeffs[idx * SINC_TAPS..(idx + 2) * SINC_TAPS].split_at(SINC_TAPS);
                let l = &self.history[0][base..base + SINC_TAPS];
                let r = &self.history[1][base..base + SINC_TAPS];
                // SAFETY: all four slices have SINC_TAPS entries and dispatch
                // checked CPU capabilities once, before entering the audio loop.
                let (x, y) = unsafe { (self.table.stereo)(l, r, a, b, t - idx as f64) };
                out[0][produced] = x;
                out[1][produced] = y;
            } else {
                for ch in 0..self.channels {
                    out[ch][produced] = self.table.interpolate(&self.history[ch], base, frac);
                }
            }
            produced += 1;
            self.frac_pos += step;
            let whole = self.frac_pos.floor() as usize;
            if whole > 0 {
                self.read_pos += whole;
                self.frac_pos -= whole as f64;
            }
        }
        produced
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_unity_and_18ppm_snr_exceeds_110db() {
        let fs = 48000.0;
        let ratio = 1.0 + 18.0e-6; // +18 ppm exact hardware crystal drift
        let f_tone = 1000.0;
        let n_in = 48000;
        let inp: Vec<f64> = (0..n_in)
            .map(|i| (2.0 * PI * f_tone * i as f64 / fs).sin())
            .collect();

        let mut rs = AsyncSincResampler::new(1, 65536);
        rs.set_ratio(ratio);
        rs.push_planar_f64(&[&inp], n_in);

        let avail = rs.available_output_frames();
        let mut out = vec![vec![0.0; avail]];
        let got = rs.process_into(&mut out, avail);
        assert!(got > 47800);

        // Evaluate SNR against exact continuous ground-truth sine at output time `k / ratio`!
        let mut sig_pow = 0.0;
        let mut err_pow = 0.0;
        for (k, &y) in out[0][512..got - 512].iter().enumerate() {
            let idx = (k + 512) as f64 / ratio;
            let exact = (2.0 * PI * f_tone * idx / fs).sin();
            sig_pow += exact * exact;
            err_pow += (y - exact) * (y - exact);
        }
        let snr_db = 10.0 * (sig_pow / err_pow.max(1e-30)).log10();
        assert!(
            snr_db > 110.0,
            "Expected > 110 dB SNR at +18 ppm, got {snr_db:.2} dB"
        );
    }

    #[test]
    fn resampler_high_frequency_flatness_and_continuous_ratio_change() {
        let fs = 48000.0;
        let f_hi = 18000.0;
        let n_in = 24000;
        let inp: Vec<f64> = (0..n_in)
            .map(|i| (2.0 * PI * f_hi * i as f64 / fs).sin())
            .collect();
        let mut rs = AsyncSincResampler::new(1, 32768);
        rs.set_ratio(1.00025);
        rs.push_planar_f64(&[&inp], n_in);
        let mut out = vec![vec![0.0; 20000]];
        let got = rs.process_into(&mut out, 20000);
        let rms = (out[0][1000..got - 1000].iter().map(|x| x * x).sum::<f64>() / (got - 2000) as f64).sqrt();
        let gain_db = 20.0 * (rms / (0.5_f64).sqrt()).log10();
        assert!(
            gain_db.abs() < 0.02,
            "18 kHz flatness should be < 0.02 dB, got {gain_db:.4} dB"
        );
    }
    #[test]
    #[ignore = "release microbenchmark"]
    fn stereo_throughput() {
        let input: Vec<f32> = (0..960).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut rs = AsyncSincResampler::new(2, 16384);
        rs.set_ratio(1.000018);
        let mut out = vec![vec![0.0; 480]; 2];
        let mut times = Vec::new();
        for _ in 0..7 {
            let start = std::time::Instant::now();
            for _ in 0..1000 {
                rs.push_interleaved_f32(std::hint::black_box(&input), 480);
                rs.process_into(&mut out, 480);
                std::hint::black_box(&out);
            }
            times.push(start.elapsed().as_secs_f64() * 1e9 / 480000.);
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "stereo ns/frame {:.2}, estimated two resamplers {:.3}% core",
            times[3],
            times[3] * 0.0096
        );
    }

    #[test]
    fn fallback_matches_dispatch_and_alignment_counts() {
        let table = SincTable::build();
        let (a, b) = table.coeffs[..2 * SINC_TAPS].split_at(SINC_TAPS);
        let x = std::array::from_fn::<_, SINC_TAPS, _>(|i| (i as f64).sin());
        let y = std::array::from_fn::<_, SINC_TAPS, _>(|i| (i as f64).cos());
        let result = unsafe { (table.stereo)(&x, &y, a, b, 0.27) };
        let reference = stereo_scalar(&x, &y, a, b, 0.27);
        assert!((result.0 - reference.0).abs() < 1e-12 && (result.1 - reference.1).abs() < 1e-12);
        let mut rs = AsyncSincResampler::new(2, 2048);
        rs.push_interleaved_f32(&[0.; 1920], 960);
        rs.align_start(175, 480);
        assert_eq!(rs.total_consumed_exact(), 175.);
        assert_eq!(rs.input_queued_exact(), 785.);
    }

    #[test]
    fn band_accuracy() {
        let mut worst = 999f64;
        let mut ripple = 0f64;
        let ratio = 1.00025;
        let mut rs = AsyncSincResampler::new(2, 16384);
        for hz in [20., 1000., 5000., 10000., 15000., 18000., 19000., 20000.] {
            let omega = 2. * PI * hz / 48000.;
            let x: Vec<_> = (0..10000).map(|i| (omega * i as f64).sin()).collect();
            let y: Vec<_> = (0..10000).map(|i| (omega * i as f64).cos()).collect();
            rs.set_ratio(ratio);
            rs.push_planar_f64(&[&x, &y], 10000);
            let mut out = vec![vec![0.; 9800]; 2];
            assert_eq!(rs.process_into(&mut out, 9800), 9800);
            let mut err = 0.;
            for k in 200..9800 {
                let (s, c) = (omega * k as f64 / ratio).sin_cos();
                let (a, b) = (out[0][k], out[1][k]);
                err += (a - s).powi(2) + (b - c).powi(2);
                ripple = ripple.max((10. * (a * a + b * b).log10()).abs());
            }
            worst = worst.min(-10. * (err / 9600.).log10());
            rs = AsyncSincResampler::new(2, 16384);
        }
        eprintln!("minimum SNR {worst:.2} dB, worst gain {ripple:.7} dB");
        assert!(worst > 115. && ripple < 0.01);
    }
}
