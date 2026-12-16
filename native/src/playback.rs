//! Native multi-output Windows WASAPI exclusive playback engine with hardware-clock
//! Kalman PLL (`IAudioClock::GetPosition`), single shared capture stream, 128-tap Kaiser
//! `AsyncSinc` resampling, 64-bit TDF-II DSP pipelines, and glitch-free atomic pipeline swaps.

use crate::clock_watch::{Point, Reference, Reports, Watch};
use crate::dsp::{Pipeline, VolumeRamp};

// A smooth capture timeline can lead actual packet delivery. Reserve
// two 10 ms packets on BOTH PC outputs, independent of render block size.
// Apply a floor so an already larger target does not gain extra latency.
fn pc_pair_target(requested: f64, fs: u32) -> f64 {
    requested.max(1024. + (fs as f64 * 0.020).ceil())
}

fn initial_alignment(raw: f64, predicted: Option<f64>, target: usize, block: usize) -> (usize, usize) {
    let fill = predicted.filter(|x| (x - raw).abs() <= 4096.).unwrap_or(raw);
    let delta = (target as f64 + block as f64 * 0.5 - fill).round();
    (delta.max(0.) as usize, (-delta).max(0.) as usize)
}
use crate::pll::{ClockKalman, DacSyncController, StreamClockSnap};
use crate::resampler::AsyncSincResampler;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

// ---- Lock-free SPSC audio frame ring buffer -------------------------------------------------

/// Power-of-two lock-free SPSC ring buffer storing interleaved `f32` audio frames.
pub(crate) struct SpscRing {
    channels: usize,
    cap_frames: usize,
    mask: usize,
    data: Box<[AtomicU32]>,
    write_pos: AtomicUsize,
    read_pos: AtomicUsize,
}

impl SpscRing {
    pub fn new(channels: usize, min_frames: usize) -> Self {
        let cap_frames = min_frames.next_power_of_two().max(16384);
        Self {
            channels: channels.max(1),
            cap_frames,
            mask: cap_frames - 1,
            data: (0..cap_frames * channels.max(1))
                .map(|_| AtomicU32::new(0))
                .collect(),
            write_pos: AtomicUsize::new(0),
            read_pos: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn len_frames(&self) -> usize {
        let w = self.write_pos.load(Ordering::Acquire);
        let r = self.read_pos.load(Ordering::Acquire);
        w.wrapping_sub(r)
    }

    #[inline]
    pub fn read_pos(&self) -> usize {
        self.read_pos.load(Ordering::Acquire)
    }

    /// Producer-only: push `frames` interleaved `f32` samples. Drops excess if ring is full.
    pub fn push(&self, src: &[f32], frames: usize) -> usize {
        let w = self.write_pos.load(Ordering::Relaxed);
        let r = self.read_pos.load(Ordering::Acquire);
        let free = self.cap_frames.saturating_sub(w.wrapping_sub(r));
        let n = frames.min(free);
        if n == 0 {
            return 0;
        }
        let ch = self.channels;
        let n = n.min(src.len() / ch);
        for (f, frame) in src.chunks_exact(ch).take(n).enumerate() {
            let start = (w.wrapping_add(f) & self.mask) * ch;
            for (dst, sample) in self.data[start..start + ch].iter().zip(frame) {
                dst.store(sample.to_bits(), Ordering::Relaxed);
            }
        }
        self.write_pos.store(w.wrapping_add(n), Ordering::Release);
        n
    }

    /// Consumer-only: pop up to `max_frames` into `dst`.
    pub fn pop(&self, dst: &mut [f32], max_frames: usize) -> usize {
        let r = self.read_pos.load(Ordering::Relaxed);
        let w = self.write_pos.load(Ordering::Acquire);
        let avail = w.wrapping_sub(r);
        let n = max_frames.min(avail);
        if n == 0 {
            return 0;
        }
        let ch = self.channels;
        let n = n.min(dst.len() / ch);
        for (f, frame) in dst.chunks_exact_mut(ch).take(n).enumerate() {
            let start = (r.wrapping_add(f) & self.mask) * ch;
            for (src, sample) in self.data[start..start + ch].iter().zip(frame) {
                *sample = f32::from_bits(src.load(Ordering::Relaxed));
            }
        }
        self.read_pos.store(r.wrapping_add(n), Ordering::Release);
        n
    }

    /// Consumer-only: discard excess frames when resetting/re-centering a reconnected output.
    /// Returns the number of frames discarded.
    pub fn drain_to(&self, keep_frames: usize) -> usize {
        let r = self.read_pos.load(Ordering::Relaxed);
        let w = self.write_pos.load(Ordering::Acquire);
        let avail = w.wrapping_sub(r);
        if avail > keep_frames {
            let drop_n = avail - keep_frames;
            self.read_pos.store(r.wrapping_add(drop_n), Ordering::Release);
            drop_n
        } else {
            0
        }
    }
}

// ---- Output sample packing (F32 / I32 / I24In32 / I24Packed / I16 with TPDF dither) ---------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SampleFormat {
    F32,
    I32,
    I24In32,
    I24Packed,
    I16,
}

impl SampleFormat {
    pub fn name(self) -> &'static str {
        match self {
            SampleFormat::F32 => "F32",
            SampleFormat::I32 => "I32",
            SampleFormat::I24In32 => "I24In32",
            SampleFormat::I24Packed => "I24",
            SampleFormat::I16 => "I16",
        }
    }

    pub fn bytes_per_sample(self) -> usize {
        match self {
            SampleFormat::F32 | SampleFormat::I32 | SampleFormat::I24In32 => 4,
            SampleFormat::I24Packed => 3,
            SampleFormat::I16 => 2,
        }
    }
}

#[inline]
fn next_tpdf(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    let u1 = (x as f64) * (1.0 / (u64::MAX as f64));
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    let u2 = (x as f64) * (1.0 / (u64::MAX as f64));
    *state = x;
    u1 - u2 // triangular distribution in [-1.0, 1.0]
}

/// Convert planar `f64` samples `planar[ch][0..frames]` into interleaved WASAPI output bytes,
/// hard-clamping at Â±1.0, counting clipped samples, and applying TPDF dither for 16/24-bit PCM.
pub(crate) fn pack_samples(
    planar: &[Vec<f64>],
    frames: usize,
    out_bytes: &mut [u8],
    fmt: SampleFormat,
    clipped: &AtomicU64,
    dither_rng: &mut u64,
) {
    let n_ch = planar.len();
    let bps = fmt.bytes_per_sample();
    debug_assert!(out_bytes.len() >= frames * n_ch * bps);
    let mut clip_count: u64 = 0;

    let mut off = 0usize;
    for i in 0..frames {
        for ch in planar.iter().take(n_ch) {
            let mut s = ch[i];
            if !s.is_finite() {
                s = 0.0;
            }
            if s > 1.0 {
                s = 1.0;
                clip_count += 1;
            } else if s < -1.0 {
                s = -1.0;
                clip_count += 1;
            }
            match fmt {
                SampleFormat::F32 => {
                    let bytes = (s as f32).to_le_bytes();
                    out_bytes[off..off + 4].copy_from_slice(&bytes);
                }
                SampleFormat::I32 => {
                    let v = (s * 2_147_483_647.0)
                        .round()
                        .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32;
                    out_bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                SampleFormat::I24In32 => {
                    let d = next_tpdf(dither_rng);
                    let q24 = (s * 8_388_607.0 + d).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                    let v = q24 << 8; // left-justified in 32-bit container
                    out_bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                SampleFormat::I24Packed => {
                    let d = next_tpdf(dither_rng);
                    let q24 = (s * 8_388_607.0 + d).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                    let b = q24.to_le_bytes();
                    out_bytes[off] = b[0];
                    out_bytes[off + 1] = b[1];
                    out_bytes[off + 2] = b[2];
                }
                SampleFormat::I16 => {
                    let d = next_tpdf(dither_rng);
                    let v = (s * 32_767.0 + d).round().clamp(-32_768.0, 32_767.0) as i16;
                    out_bytes[off..off + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
            off += bps;
        }
    }
    if clip_count > 0 {
        clipped.fetch_add(clip_count, Ordering::Relaxed);
    }
}

// ---- Shared Engine State & Telemetry --------------------------------------------------------

const STATUS_STOPPED: u32 = 0;
const STATUS_STARTING: u32 = 1;
const STATUS_RUNNING: u32 = 2;
const STATUS_WAITING: u32 = 3;

fn status_str(code: u32) -> &'static str {
    match code {
        STATUS_STARTING => "starting",
        STATUS_RUNNING => "running",
        STATUS_WAITING => "waiting",
        _ => "stopped",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OutputKey {
    device: String,
    channels: usize,
    exclusive: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct EngineTopology {
    samplerate: u32,
    capture_device: String,
    capture_channels: usize,
    capture_loopback: bool,
    outputs: Vec<OutputKey>,
}

// Exclusive-mode events consume one fixed-size block. The first events after
// Start can be bunched together, so extrapolating from event zero alone can
// give each DAC a different queue origin. Prime with silence before consuming
// any audio. Use a fixed-size median, with no locks or allocations.
const PRIME_PERIODS: usize = 10;

struct StartupCadence {
    projected: [u64; PRIME_PERIODS + 1],
    count: usize,
    ticks: f64,
}

impl StartupCadence {
    fn new(ticks: f64) -> Self {
        Self {
            projected: [0; PRIME_PERIODS + 1],
            count: 0,
            ticks,
        }
    }

    // Return the common timebase estimate for the first non-silent event,
    // plus the measured offset from an extrapolation of the initial wake.
    fn observe(&mut self, now: u64) -> Option<(u64, f64)> {
        let remaining = PRIME_PERIODS - self.count;
        self.projected[self.count] = now.saturating_add((remaining as f64 * self.ticks).round() as u64);
        self.count += 1;
        if remaining > 0 {
            return None;
        }
        let first = self.projected[0];
        let tail = &mut self.projected[2..];
        tail.sort_unstable();
        let mid = tail.len() / 2;
        let median = tail[mid];
        // Don't project through a missed period or a scheduling discontinuity.
        let reliable = (tail[mid + 2] - tail[mid - 2]) as f64 <= self.ticks * 0.25
            && median.abs_diff(now) as f64 <= self.ticks * 0.5;
        let reference = if reliable { median } else { now };
        Some((reference, reference as f64 - first as f64))
    }
}

/// In-engine test-signal injection state used during continuous calibration & verification.
/// Replaces the live VB-CABLE audio samples inside `run_capture_thread` while keeping
/// VB-CABLE's capture clock cadence and dual-DAC PLL completely undisturbed.
#[derive(Debug, Default)]
enum InjectState {
    #[default]
    Inactive,
    Playing {
        samples: Vec<f32>,
        channels: usize,
        pos_frames: usize,
        total_frames: usize,
        fade_in_done: usize,
        fade_len: usize,
        hold_max_frames: usize,
    },
    FadeOut {
        pos: usize,
        fade_len: usize,
    },
}

impl InjectState {
    fn start(samples: Vec<f32>, channels: usize, total_frames: usize, fade_len: usize, hold_max_frames: usize) -> Self {
        Self::Playing {
            samples,
            channels,
            pos_frames: 0,
            total_frames,
            fade_in_done: 0,
            fade_len: fade_len.max(1),
            hold_max_frames,
        }
    }

    fn request_clear(&mut self, fade_len: usize) {
        if matches!(self, Self::Playing { .. }) {
            *self = Self::FadeOut {
                pos: 0,
                fade_len: fade_len.max(1),
            };
        }
    }

    /// Fill `out[..frames * out_ch]` with injected test audio (smoothly crossfaded from/to `live`).
    /// Returns `true` while injection/fade-out remains active, `false` once cleanly back to live.
    fn fill_block(&mut self, live: &[f32], out: &mut [f32], frames: usize, out_ch: usize) -> bool {
        match self {
            Self::Inactive => {
                let n = frames * out_ch;
                out[..n].copy_from_slice(&live[..n]);
                false
            }
            Self::Playing {
                samples,
                channels,
                pos_frames,
                total_frames,
                fade_in_done,
                fade_len,
                hold_max_frames,
            } => {
                let inj_ch = *channels;
                let copy_ch = inj_ch.min(out_ch);
                let fl = *fade_len;
                let mut auto_done = false;
                for f in 0..frames {
                    let o_off = f * out_ch;
                    let g_in = if *fade_in_done < fl {
                        let g = *fade_in_done as f32 / fl as f32;
                        *fade_in_done += 1;
                        Some(g)
                    } else {
                        None
                    };
                    if *pos_frames < *total_frames {
                        let s_off = *pos_frames * inj_ch;
                        for ch in 0..out_ch {
                            let inj = if ch < copy_ch { samples[s_off + ch] } else { 0.0 };
                            out[o_off + ch] = match g_in {
                                Some(g) => live[o_off + ch] * (1.0 - g) + inj * g,
                                None => inj,
                            };
                        }
                    } else {
                        for ch in 0..out_ch {
                            out[o_off + ch] = match g_in {
                                Some(g) => live[o_off + ch] * (1.0 - g),
                                None => 0.0,
                            };
                        }
                    }
                    *pos_frames += 1;
                    if *pos_frames >= total_frames.saturating_add(*hold_max_frames) {
                        auto_done = true;
                        // Fill remaining frames in this block with silence before fading back in.
                        let rem_start = (f + 1) * out_ch;
                        if rem_start < frames * out_ch {
                            out[rem_start..frames * out_ch].fill(0.0);
                        }
                        break;
                    }
                }
                if auto_done {
                    *self = Self::FadeOut { pos: 0, fade_len: fl };
                }
                true
            }
            Self::FadeOut { pos, fade_len } => {
                let fl = (*fade_len).max(1);
                for f in 0..frames {
                    let o_off = f * out_ch;
                    let g = (*pos as f32 / fl as f32).min(1.0);
                    for ch in 0..out_ch {
                        out[o_off + ch] = live[o_off + ch] * g;
                    }
                    if *pos < fl {
                        *pos += 1;
                    }
                }
                if *pos >= fl {
                    *self = Self::Inactive;
                    false
                } else {
                    true
                }
            }
        }
    }
}

struct CaptureShared {
    reference: Reference,
    stream: AtomicU64,
    lag_bits: AtomicU64,
    lag_qpc: AtomicU64,
    dual: bool,
    qpc_freq: u64,
    stream_snap: Mutex<Option<StreamClockSnap>>,
    drift_ppm_bits: AtomicU64,
    clock_locked: AtomicBool,
    peak_db_bits: AtomicU64,
    status: AtomicU32,
    detail: Mutex<String>,
    raw_mode: AtomicBool,
    discontinuities: AtomicU64,
    pos_skips: AtomicU64,
    dropped_frames: AtomicU64,
    inject_active: AtomicBool,
    inject: Mutex<InjectState>,
}

impl CaptureShared {
    fn new(qpc_freq: u64, dual: bool) -> Self {
        Self {
            reference: Reference::default(),
            stream: AtomicU64::new(0),
            lag_bits: AtomicU64::new(f64::NAN.to_bits()),
            lag_qpc: AtomicU64::new(0),
            dual,
            qpc_freq,
            stream_snap: Mutex::new(None),
            drift_ppm_bits: AtomicU64::new(0.0_f64.to_bits()),
            clock_locked: AtomicBool::new(false),
            peak_db_bits: AtomicU64::new((-1000.0_f64).to_bits()),
            status: AtomicU32::new(STATUS_STARTING),
            detail: Mutex::new(String::new()),
            raw_mode: AtomicBool::new(false),
            discontinuities: AtomicU64::new(0),
            pos_skips: AtomicU64::new(0),
            dropped_frames: AtomicU64::new(0),
            inject_active: AtomicBool::new(false),
            inject: Mutex::new(InjectState::Inactive),
        }
    }
}

struct ClockSeed {
    format: String,
    ppm: f64,
}

impl ClockSeed {
    fn matching(&self, format: &str) -> Option<f64> {
        (self.format == format).then_some(self.ppm)
    }

    fn parse(output: &Value) -> Option<Self> {
        let v = output.get("clock_seed")?;
        let ppm = v.get("ppm")?.as_f64()?;
        let format = v.get("format")?.as_str()?.to_owned();
        (ppm.abs() <= 100. && !format.is_empty()).then_some(Self { format, ppm })
    }
}

struct OutputSlot {
    is_reference: bool,
    reports: Reports,
    clock_seed: Option<ClockSeed>,
    seed_used: AtomicBool,
    startup_shift_bits: AtomicU64,
    device: String,
    channels: usize,
    exclusive: bool,
    target_level: f64,
    ring: Arc<SpscRing>,
    missing_frames: AtomicU64,
    cap_dropped: AtomicU64,
    pending_pipeline: Mutex<Option<Pipeline>>,
    swap_requested: AtomicBool,
    active_config_json: Mutex<String>,
    status: AtomicU32,
    detail: Mutex<String>,
    format_name: Mutex<String>,
    samples_bits: AtomicU64,
    rate_ppm_bits: AtomicU64,
    hw_drift_ppm_bits: AtomicU64,
    phase_trim_ppm_bits: AtomicU64,
    integral_trim_ppm_bits: AtomicU64,
    clock_valid: AtomicBool,
    clipped: AtomicU64,
}

impl OutputSlot {
    fn new(
        key: &OutputKey,
        is_reference: bool,
        target_level: f64,
        in_ch: usize,
        initial_pipe: Pipeline,
        config: (String, Option<ClockSeed>),
    ) -> Self {
        Self {
            device: key.device.clone(),
            channels: key.channels,
            exclusive: key.exclusive,
            is_reference,
            target_level,
            reports: Reports::default(),
            ring: Arc::new(SpscRing::new(in_ch, 32768)),
            missing_frames: AtomicU64::new(0),
            cap_dropped: AtomicU64::new(0),
            pending_pipeline: Mutex::new(Some(initial_pipe)),
            swap_requested: AtomicBool::new(true),
            active_config_json: Mutex::new(config.0),
            clock_seed: config.1,
            seed_used: AtomicBool::new(false),
            startup_shift_bits: AtomicU64::new(f64::NAN.to_bits()),
            status: AtomicU32::new(STATUS_STARTING),
            detail: Mutex::new(String::new()),
            format_name: Mutex::new(String::new()),
            samples_bits: AtomicU64::new(0.0_f64.to_bits()),
            rate_ppm_bits: AtomicU64::new(0.0_f64.to_bits()),
            hw_drift_ppm_bits: AtomicU64::new(0.0_f64.to_bits()),
            phase_trim_ppm_bits: AtomicU64::new(0.0_f64.to_bits()),
            integral_trim_ppm_bits: AtomicU64::new(0.0_f64.to_bits()),
            clock_valid: AtomicBool::new(false),
            clipped: AtomicU64::new(0),
        }
    }
}

struct RunningEngine {
    topology: EngineTopology,
    stop: Arc<AtomicBool>,
    volume_db_bits: Arc<AtomicU64>,
    mute: Arc<AtomicBool>,
    capture: Arc<CaptureShared>,
    outputs: Vec<Arc<OutputSlot>>,
    threads: Vec<std::thread::JoinHandle<()>>,
    generation: u64,
}

static ENGINE_STATE: OnceLock<Mutex<Option<RunningEngine>>> = OnceLock::new();
static NEXT_GEN: AtomicU64 = AtomicU64::new(1);

fn engine_mutex() -> &'static Mutex<Option<RunningEngine>> {
    ENGINE_STATE.get_or_init(|| Mutex::new(None))
}

// ---- Windows WASAPI Exclusive + IAudioClock Backend -----------------------------------------

#[cfg(windows)]
mod win_audio {
    use super::*;
    use crate::wasapi::{
        default_channel_mask, AudioClientProperties, Guid, PacketTracker, PropVariant, WaveFormatEx,
        WaveFormatExtensible,
    };
    use std::ffi::c_void;
    use std::ptr;
    use std::time::{Duration, Instant};

    type Hresult = i32;
    type Handle = *mut c_void;

    const S_OK: Hresult = 0;
    const S_FALSE: Hresult = 1;
    const RPC_E_CHANGED_MODE: Hresult = -2_147_417_850;
    const AUDCLNT_E_DEVICE_INVALIDATED: Hresult = -2_004_287_484; // 0x88890004
    const AUDCLNT_E_RESOURCES_INVALIDATED: Hresult = -2_004_287_450; // 0x88890026
    const AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED: Hresult = -2_004_287_463; // 0x88890019
    const AUDCLNT_E_BUFFER_TOO_LARGE: Hresult = -2_004_287_482; // 0x88890006
    const AUDCLNT_E_INVALID_DEVICE_PERIOD: Hresult = -2_004_287_456; // 0x88890020

    const COINIT_MULTITHREADED: u32 = 0x0;
    const CLSCTX_ALL: u32 = 23;
    const STGM_READ: u32 = 0x0;
    const VT_LPWSTR: u16 = 31;
    const E_RENDER: u32 = 0;
    const E_CAPTURE: u32 = 1;
    const DEVICE_STATE_ACTIVE: u32 = 0x1;

    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const AUDCLNT_SHAREMODE_EXCLUSIVE: u32 = 1;
    const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
    const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
    const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
    const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
    const AUDCLNT_STREAMOPTIONS_RAW: u32 = 0x1;
    const AUDIO_CATEGORY_OTHER: u32 = 0;
    const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;
    const AVRT_PRIORITY_CRITICAL: i32 = 2;
    const WAIT_OBJECT_0: u32 = 0;

    const WAVE_FORMAT_PCM: u16 = 0x0001;
    const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
    /// MSDN: `IAudioClock::GetPosition` and `IAudioCaptureClient::GetBuffer` always report
    /// `pu64QPCPosition` in 100-nanosecond units (`10_000_000` ticks/second), independent of
    /// `QueryPerformanceFrequency()`.
    const HNS_PER_SEC: u64 = 10_000_000;

    const CLSID_MMDEVICE_ENUMERATOR: Guid = Guid::new(
        0xBCDE_0395,
        0xE52F,
        0x467C,
        [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
    );
    const IID_IMMDEVICE_ENUMERATOR: Guid = Guid::new(
        0xA956_64D2,
        0x9614,
        0x4F35,
        [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
    );
    const IID_IAUDIO_CLIENT: Guid = Guid::new(
        0x1CB9_AD4C,
        0xDBFA,
        0x4C32,
        [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
    );
    const IID_IAUDIO_CLIENT2: Guid = Guid::new(
        0x7267_78CD,
        0xF60A,
        0x4EDA,
        [0x82, 0xDE, 0xE4, 0x76, 0x10, 0xCD, 0x78, 0xAA],
    );
    const IID_IAUDIO_RENDER_CLIENT: Guid = Guid::new(
        0xF294_ACFC,
        0x3146,
        0x4483,
        [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
    );
    const IID_IAUDIO_CAPTURE_CLIENT: Guid = Guid::new(
        0xC8AD_BD64,
        0xE71E,
        0x48A0,
        [0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17],
    );
    const IID_IAUDIO_CLOCK: Guid = Guid::new(
        0xCD63_314F,
        0x3FBA,
        0x4A1B,
        [0x81, 0x2C, 0xEF, 0x96, 0x35, 0x87, 0x28, 0xE7],
    );
    const KSDATAFORMAT_SUBTYPE_PCM: Guid = Guid::new(
        0x0000_0001,
        0x0000,
        0x0010,
        [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    );
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid::new(
        0x0000_0003,
        0x0000,
        0x0010,
        [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    );

    #[repr(C)]
    struct PropertyKey {
        fmtid: Guid,
        pid: u32,
    }
    const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
        fmtid: Guid::new(
            0xA45C_254E,
            0xDF1C,
            0x4EFD,
            [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
        ),
        pid: 14,
    };

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> Hresult;
        fn CoUninitialize();
        fn CoCreateInstance(
            rclsid: *const Guid,
            outer: *mut c_void,
            clsctx: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> Hresult;
        fn PropVariantClear(pvar: *mut PropVariant) -> Hresult;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateEventW(attrs: *mut c_void, manual: i32, init: i32, name: *const u16) -> Handle;
        fn WaitForSingleObject(handle: Handle, millis: u32) -> u32;
        fn CloseHandle(handle: Handle) -> i32;
        fn QueryPerformanceCounter(out: *mut i64) -> i32;
        fn QueryPerformanceFrequency(out: *mut i64) -> i32;
    }

    #[link(name = "avrt")]
    extern "system" {
        fn AvSetMmThreadCharacteristicsW(task_name: *const u16, task_index: *mut u32) -> Handle;
        fn AvSetMmThreadPriority(avrt_handle: Handle, priority: i32) -> i32;
        fn AvRevertMmThreadCharacteristics(avrt_handle: Handle) -> i32;
    }

    pub fn qpc_freq() -> u64 {
        let mut f: i64 = 0;
        unsafe { QueryPerformanceFrequency(&mut f) };
        f.max(1) as u64
    }

    pub fn qpc_now() -> u64 {
        let mut t: i64 = 0;
        unsafe { QueryPerformanceCounter(&mut t) };
        t.max(0) as u64
    }

    #[repr(C)]
    struct IUnknownVtbl {
        query_interface: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
        add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    #[repr(C)]
    struct IMMDeviceEnumeratorVtbl {
        base: IUnknownVtbl,
        enum_audio_endpoints: unsafe extern "system" fn(
            *mut IMMDeviceEnumerator,
            u32,
            u32,
            *mut *mut IMMDeviceCollection,
        ) -> Hresult,
        get_default_audio_endpoint:
            unsafe extern "system" fn(*mut IMMDeviceEnumerator, u32, u32, *mut *mut IMMDevice) -> Hresult,
        get_device:
            unsafe extern "system" fn(*mut IMMDeviceEnumerator, *const u16, *mut *mut IMMDevice) -> Hresult,
        _r: *const c_void,
        _u: *const c_void,
    }
    #[repr(C)]
    struct IMMDeviceEnumerator {
        vtbl: *const IMMDeviceEnumeratorVtbl,
    }

    #[repr(C)]
    struct IMMDeviceCollectionVtbl {
        base: IUnknownVtbl,
        get_count: unsafe extern "system" fn(*mut IMMDeviceCollection, *mut u32) -> Hresult,
        item: unsafe extern "system" fn(*mut IMMDeviceCollection, u32, *mut *mut IMMDevice) -> Hresult,
    }
    #[repr(C)]
    struct IMMDeviceCollection {
        vtbl: *const IMMDeviceCollectionVtbl,
    }

    #[repr(C)]
    struct IMMDeviceVtbl {
        base: IUnknownVtbl,
        activate: unsafe extern "system" fn(
            *mut IMMDevice,
            *const Guid,
            u32,
            *mut PropVariant,
            *mut *mut c_void,
        ) -> Hresult,
        open_property_store:
            unsafe extern "system" fn(*mut IMMDevice, u32, *mut *mut IPropertyStore) -> Hresult,
        get_id: unsafe extern "system" fn(*mut IMMDevice, *mut *mut u16) -> Hresult,
        get_state: unsafe extern "system" fn(*mut IMMDevice, *mut u32) -> Hresult,
    }
    #[repr(C)]
    struct IMMDevice {
        vtbl: *const IMMDeviceVtbl,
    }

    #[repr(C)]
    struct IPropertyStoreVtbl {
        base: IUnknownVtbl,
        get_count: unsafe extern "system" fn(*mut IPropertyStore, *mut u32) -> Hresult,
        get_at: unsafe extern "system" fn(*mut IPropertyStore, u32, *mut PropertyKey) -> Hresult,
        get_value:
            unsafe extern "system" fn(*mut IPropertyStore, *const PropertyKey, *mut PropVariant) -> Hresult,
        _s: *const c_void,
        _c: *const c_void,
    }
    #[repr(C)]
    struct IPropertyStore {
        vtbl: *const IPropertyStoreVtbl,
    }

    #[repr(C)]
    struct IAudioClientVtbl {
        base: IUnknownVtbl,
        initialize: unsafe extern "system" fn(
            *mut IAudioClient,
            u32,
            u32,
            i64,
            i64,
            *const WaveFormatEx,
            *const Guid,
        ) -> Hresult,
        get_buffer_size: unsafe extern "system" fn(*mut IAudioClient, *mut u32) -> Hresult,
        get_stream_latency: unsafe extern "system" fn(*mut IAudioClient, *mut i64) -> Hresult,
        get_current_padding: unsafe extern "system" fn(*mut IAudioClient, *mut u32) -> Hresult,
        is_format_supported: unsafe extern "system" fn(
            *mut IAudioClient,
            u32,
            *const WaveFormatEx,
            *mut *mut WaveFormatEx,
        ) -> Hresult,
        get_mix_format: unsafe extern "system" fn(*mut IAudioClient, *mut *mut WaveFormatEx) -> Hresult,
        get_device_period: unsafe extern "system" fn(*mut IAudioClient, *mut i64, *mut i64) -> Hresult,
        start: unsafe extern "system" fn(*mut IAudioClient) -> Hresult,
        stop: unsafe extern "system" fn(*mut IAudioClient) -> Hresult,
        reset: unsafe extern "system" fn(*mut IAudioClient) -> Hresult,
        set_event_handle: unsafe extern "system" fn(*mut IAudioClient, Handle) -> Hresult,
        get_service: unsafe extern "system" fn(*mut IAudioClient, *const Guid, *mut *mut c_void) -> Hresult,
    }
    #[repr(C)]
    struct IAudioClient {
        vtbl: *const IAudioClientVtbl,
    }

    #[repr(C)]
    struct IAudioClient2Vtbl {
        client: IAudioClientVtbl,
        is_offload_capable: unsafe extern "system" fn(*mut IAudioClient2, u32, *mut i32) -> Hresult,
        set_client_properties: unsafe extern "system" fn(*mut IAudioClient2, *const AudioClientProperties) -> Hresult,
        get_buffer_size_limits:
            unsafe extern "system" fn(*mut IAudioClient2, *const WaveFormatEx, i32, *mut i64, *mut i64) -> Hresult,
    }
    #[repr(C)]
    struct IAudioClient2 {
        vtbl: *const IAudioClient2Vtbl,
    }

    #[repr(C)]
    struct IAudioRenderClientVtbl {
        base: IUnknownVtbl,
        get_buffer: unsafe extern "system" fn(*mut IAudioRenderClient, u32, *mut *mut u8) -> Hresult,
        release_buffer: unsafe extern "system" fn(*mut IAudioRenderClient, u32, u32) -> Hresult,
    }
    #[repr(C)]
    struct IAudioRenderClient {
        vtbl: *const IAudioRenderClientVtbl,
    }

    #[repr(C)]
    struct IAudioCaptureClientVtbl {
        base: IUnknownVtbl,
        get_buffer: unsafe extern "system" fn(
            *mut IAudioCaptureClient,
            *mut *mut u8,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
        ) -> Hresult,
        release_buffer: unsafe extern "system" fn(*mut IAudioCaptureClient, u32) -> Hresult,
        get_next_packet_size: unsafe extern "system" fn(*mut IAudioCaptureClient, *mut u32) -> Hresult,
    }
    #[repr(C)]
    struct IAudioCaptureClient {
        vtbl: *const IAudioCaptureClientVtbl,
    }

    #[repr(C)]
    struct IAudioClockVtbl {
        base: IUnknownVtbl,
        get_frequency: unsafe extern "system" fn(*mut IAudioClock, *mut u64) -> Hresult,
        get_position: unsafe extern "system" fn(*mut IAudioClock, *mut u64, *mut u64) -> Hresult,
        get_characteristics: unsafe extern "system" fn(*mut IAudioClock, *mut u32) -> Hresult,
    }
    #[repr(C)]
    struct IAudioClock {
        vtbl: *const IAudioClockVtbl,
    }

    struct ComGuard(bool);
    impl ComGuard {
        fn init() -> Self {
            let hr = unsafe { CoInitializeEx(ptr::null_mut(), COINIT_MULTITHREADED) };
            Self(hr == S_OK || hr == S_FALSE || hr != RPC_E_CHANGED_MODE && hr >= 0)
        }
    }
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    struct ComPtr<T>(*mut T);
    impl<T> ComPtr<T> {
        fn as_ptr(&self) -> *mut T {
            self.0
        }
    }
    impl<T> Drop for ComPtr<T> {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let vtbl = *(self.0 as *const *const IUnknownVtbl);
                    ((*vtbl).release)(self.0 as *mut c_void);
                }
            }
        }
    }

    struct EventGuard(Handle);
    impl EventGuard {
        fn create() -> Option<Self> {
            let h = unsafe { CreateEventW(ptr::null_mut(), 0, 0, ptr::null()) };
            if h.is_null() {
                None
            } else {
                Some(Self(h))
            }
        }
    }
    impl Drop for EventGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    struct MmcssGuard(Handle);
    impl MmcssGuard {
        fn enter() -> Self {
            let task: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
            let mut idx: u32 = 0;
            let h = unsafe { AvSetMmThreadCharacteristicsW(task.as_ptr(), &mut idx) };
            if !h.is_null() {
                unsafe { AvSetMmThreadPriority(h, AVRT_PRIORITY_CRITICAL) };
            }
            Self(h)
        }
    }
    impl Drop for MmcssGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { AvRevertMmThreadCharacteristics(self.0) };
            }
        }
    }

    unsafe fn wstr_to_string(ptr: *const u16) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        while *ptr.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
    }

    unsafe fn device_friendly_name(dev: *mut IMMDevice) -> String {
        let mut store: *mut IPropertyStore = ptr::null_mut();
        if ((*(*dev).vtbl).open_property_store)(dev, STGM_READ, &mut store) < 0 || store.is_null() {
            return String::new();
        }
        let _guard = ComPtr(store);
        let mut pv: PropVariant = std::mem::zeroed();
        let mut out = String::new();
        if ((*(*store).vtbl).get_value)(store, &PKEY_DEVICE_FRIENDLY_NAME, &mut pv) >= 0 && pv.vt == VT_LPWSTR
        {
            out = wstr_to_string(pv.ptr);
        }
        PropVariantClear(&mut pv);
        out
    }

    /// Find an active WASAPI endpoint by exact friendly name or device ID (or default if empty).
    unsafe fn find_endpoint(name_or_id: &str, data_flow: u32) -> Result<ComPtr<IMMDevice>, String> {
        let mut raw_enum: *mut c_void = ptr::null_mut();
        let hr = CoCreateInstance(
            &CLSID_MMDEVICE_ENUMERATOR,
            ptr::null_mut(),
            CLSCTX_ALL,
            &IID_IMMDEVICE_ENUMERATOR,
            &mut raw_enum,
        );
        if hr < 0 || raw_enum.is_null() {
            return Err(format!(
                "CoCreateInstance(MMDeviceEnumerator) failed: 0x{:08X}",
                hr as u32
            ));
        }
        let enumerator = ComPtr(raw_enum as *mut IMMDeviceEnumerator);

        if name_or_id.is_empty() {
            let mut dev: *mut IMMDevice = ptr::null_mut();
            let hr = ((*(*enumerator.as_ptr()).vtbl).get_default_audio_endpoint)(
                enumerator.as_ptr(),
                data_flow,
                1,
                &mut dev,
            );
            if hr < 0 || dev.is_null() {
                return Err(format!(
                    "Default audio endpoint unavailable (0x{:08X})",
                    hr as u32
                ));
            }
            return Ok(ComPtr(dev));
        }

        // First try direct endpoint ID lookup
        if name_or_id.starts_with('{') {
            let wide: Vec<u16> = name_or_id.encode_utf16().chain(std::iter::once(0)).collect();
            let mut dev: *mut IMMDevice = ptr::null_mut();
            if ((*(*enumerator.as_ptr()).vtbl).get_device)(enumerator.as_ptr(), wide.as_ptr(), &mut dev) >= 0
                && !dev.is_null()
            {
                return Ok(ComPtr(dev));
            }
        }

        // Enumerate active endpoints and match friendly name
        let mut coll: *mut IMMDeviceCollection = ptr::null_mut();
        let hr = ((*(*enumerator.as_ptr()).vtbl).enum_audio_endpoints)(
            enumerator.as_ptr(),
            data_flow,
            DEVICE_STATE_ACTIVE,
            &mut coll,
        );
        if hr < 0 || coll.is_null() {
            return Err(format!("EnumAudioEndpoints failed: 0x{:08X}", hr as u32));
        }
        let coll = ComPtr(coll);
        let mut count: u32 = 0;
        ((*(*coll.as_ptr()).vtbl).get_count)(coll.as_ptr(), &mut count);
        let want_plain = crate::wasapi::plain_device_name(name_or_id);
        let mut plain_match: Option<ComPtr<IMMDevice>> = None;
        for i in 0..count {
            let mut dev: *mut IMMDevice = ptr::null_mut();
            if ((*(*coll.as_ptr()).vtbl).item)(coll.as_ptr(), i, &mut dev) >= 0 && !dev.is_null() {
                let d = ComPtr(dev);
                let fname = device_friendly_name(d.as_ptr());
                if fname == name_or_id {
                    return Ok(d);
                }
                if plain_match.is_none() && crate::wasapi::plain_device_name(&fname) == want_plain {
                    plain_match = Some(d);
                }
            }
        }
        if let Some(d) = plain_match {
            return Ok(d);
        }
        Err(format!("{name_or_id} is not connected"))
    }

    unsafe fn activate_audio_client(dev: *mut IMMDevice) -> Result<ComPtr<IAudioClient>, String> {
        let mut raw: *mut c_void = ptr::null_mut();
        let hr = ((*(*dev).vtbl).activate)(dev, &IID_IAUDIO_CLIENT, CLSCTX_ALL, ptr::null_mut(), &mut raw);
        if hr < 0 || raw.is_null() {
            return Err(format!("Activate(IAudioClient) failed: 0x{:08X}", hr as u32));
        }
        Ok(ComPtr(raw as *mut IAudioClient))
    }

    /// Activate `IAudioClient` for capture, requesting `AUDCLNT_STREAMOPTIONS_RAW` via
    /// `IAudioClient2` when `want_raw` is true (bypasses Windows capture audio enhancements).
    unsafe fn activate_capture_client(dev: *mut IMMDevice, want_raw: bool) -> Result<(ComPtr<IAudioClient>, bool), String> {
        if want_raw {
            let mut raw2: *mut c_void = ptr::null_mut();
            let hr2 = ((*(*dev).vtbl).activate)(dev, &IID_IAUDIO_CLIENT2, CLSCTX_ALL, ptr::null_mut(), &mut raw2);
            if hr2 >= 0 && !raw2.is_null() {
                let c2 = raw2 as *mut IAudioClient2;
                let props = AudioClientProperties {
                    cb_size: std::mem::size_of::<AudioClientProperties>() as u32,
                    is_offload: 0,
                    category: AUDIO_CATEGORY_OTHER,
                    options: AUDCLNT_STREAMOPTIONS_RAW,
                };
                let raw_ok = ((*(*c2).vtbl).set_client_properties)(c2, &props) >= 0;
                return Ok((ComPtr(raw2 as *mut IAudioClient), raw_ok));
            }
        }
        Ok((activate_audio_client(dev)?, false))
    }

    fn build_extensible(sr: u32, ch: u16, fmt: SampleFormat) -> WaveFormatExtensible {
        let (bits, valid, sub) = match fmt {
            SampleFormat::F32 => (32, 32, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT),
            SampleFormat::I32 => (32, 32, KSDATAFORMAT_SUBTYPE_PCM),
            SampleFormat::I24In32 => (32, 24, KSDATAFORMAT_SUBTYPE_PCM),
            SampleFormat::I24Packed => (24, 24, KSDATAFORMAT_SUBTYPE_PCM),
            SampleFormat::I16 => (16, 16, KSDATAFORMAT_SUBTYPE_PCM),
        };
        let block_align = ch.saturating_mul(bits / 8);
        WaveFormatExtensible {
            format: WaveFormatEx {
                format_tag: WAVE_FORMAT_EXTENSIBLE,
                channels: ch,
                samples_per_sec: sr,
                avg_bytes_per_sec: sr.saturating_mul(u32::from(block_align)),
                block_align,
                bits_per_sample: bits,
                cb_size: 22,
            },
            valid_bits_per_sample: valid,
            channel_mask: default_channel_mask(ch),
            sub_format: sub,
        }
    }

    fn build_plain(sr: u32, ch: u16, fmt: SampleFormat) -> Option<WaveFormatEx> {
        if ch > 2 {
            return None;
        }
        let (tag, bits) = match fmt {
            SampleFormat::F32 => (WAVE_FORMAT_IEEE_FLOAT, 32),
            SampleFormat::I32 => (WAVE_FORMAT_PCM, 32),
            SampleFormat::I24Packed => (WAVE_FORMAT_PCM, 24),
            SampleFormat::I16 => (WAVE_FORMAT_PCM, 16),
            SampleFormat::I24In32 => return None,
        };
        let block_align = ch.saturating_mul(bits / 8);
        Some(WaveFormatEx {
            format_tag: tag,
            channels: ch,
            samples_per_sec: sr,
            avg_bytes_per_sec: sr.saturating_mul(u32::from(block_align)),
            block_align,
            bits_per_sample: bits,
            cb_size: 0,
        })
    }

    /// Negotiate an exclusive-mode WASAPI format and initialize event-driven stream (handling
    /// MSDN `AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED` automatically).
    unsafe fn open_playback_client(
        dev: *mut IMMDevice,
        sr: u32,
        channels: usize,
        exclusive: bool,
    ) -> Result<(ComPtr<IAudioClient>, SampleFormat, u32, bool), String> {
        let ch = channels as u16;
        let ladder = [
            SampleFormat::F32,
            SampleFormat::I32,
            SampleFormat::I24In32,
            SampleFormat::I24Packed,
            SampleFormat::I16,
        ];

        if exclusive {
            let probe_client = activate_audio_client(dev)?;
            let mut chosen: Option<(SampleFormat, bool)> = None; // (fmt, use_extensible)
            for fmt in ladder {
                let ext = build_extensible(sr, ch, fmt);
                let hr = ((*(*probe_client.as_ptr()).vtbl).is_format_supported)(
                    probe_client.as_ptr(),
                    AUDCLNT_SHAREMODE_EXCLUSIVE,
                    &ext.format as *const WaveFormatEx,
                    ptr::null_mut(),
                );
                if hr == S_OK {
                    chosen = Some((fmt, true));
                    break;
                }
                if let Some(plain) = build_plain(sr, ch, fmt) {
                    let hr2 = ((*(*probe_client.as_ptr()).vtbl).is_format_supported)(
                        probe_client.as_ptr(),
                        AUDCLNT_SHAREMODE_EXCLUSIVE,
                        &plain as *const WaveFormatEx,
                        ptr::null_mut(),
                    );
                    if hr2 == S_OK {
                        chosen = Some((fmt, false));
                        break;
                    }
                }
            }
            let (fmt, use_ext) =
                chosen.ok_or_else(|| format!("No supported exclusive {sr} Hz {ch}-ch format on device"))?;

            let mut def_period: i64 = 100_000;
            let mut min_period: i64 = 30_000;
            let _ = ((*(*probe_client.as_ptr()).vtbl).get_device_period)(
                probe_client.as_ptr(),
                &mut def_period,
                &mut min_period,
            );
            drop(probe_client);

            // Try default device period (typically 10 ms), retrying with aligned size or min_period if required.
            let mut req_hns = def_period.max(min_period).max(30_000);
            for attempt in 0..3 {
                let client = activate_audio_client(dev)?;
                let ext = build_extensible(sr, ch, fmt);
                let plain = build_plain(sr, ch, fmt);
                let fmt_ptr: *const WaveFormatEx = if use_ext {
                    &ext.format as *const WaveFormatEx
                } else {
                    plain.as_ref().unwrap() as *const WaveFormatEx
                };
                let hr = ((*(*client.as_ptr()).vtbl).initialize)(
                    client.as_ptr(),
                    AUDCLNT_SHAREMODE_EXCLUSIVE,
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                    req_hns,
                    req_hns,
                    fmt_ptr,
                    ptr::null(),
                );
                if hr == S_OK {
                    let mut buf_frames: u32 = 0;
                    let hr = ((*(*client.as_ptr()).vtbl).get_buffer_size)(client.as_ptr(), &mut buf_frames);
                    if hr < 0 || buf_frames == 0 {
                        return Err(format!("Invalid playback buffer size: {hr:#x}"));
                    }
                    return Ok((client, fmt, buf_frames, true));
                }
                if hr == AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED && attempt < 2 {
                    let mut aligned_frames: u32 = 0;
                    if ((*(*client.as_ptr()).vtbl).get_buffer_size)(client.as_ptr(), &mut aligned_frames) >= 0
                        && aligned_frames > 0
                    {
                        req_hns = ((aligned_frames as f64) * 10_000_000.0 / (sr as f64)).round() as i64;
                        continue;
                    }
                }
                if hr == AUDCLNT_E_INVALID_DEVICE_PERIOD
                    && attempt == 0
                    && min_period > 0
                    && min_period != req_hns
                {
                    req_hns = min_period;
                    continue;
                }
                return Err(format!(
                    "Exclusive WASAPI Initialize({} {sr}Hz {ch}ch) failed: 0x{:08X}",
                    fmt.name(),
                    hr as u32
                ));
            }
        }

        // Shared-mode fallback
        let client = activate_audio_client(dev)?;
        let ext = build_extensible(sr, ch, SampleFormat::F32);
        let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
            | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        let hr = ((*(*client.as_ptr()).vtbl).initialize)(
            client.as_ptr(),
            AUDCLNT_SHAREMODE_SHARED,
            flags,
            200_000,
            0,
            &ext.format as *const WaveFormatEx,
            ptr::null(),
        );
        if hr < 0 {
            return Err(format!("Shared WASAPI Initialize failed: 0x{:08X}", hr as u32));
        }
        let mut buf_frames: u32 = 0;
        let hr = ((*(*client.as_ptr()).vtbl).get_buffer_size)(client.as_ptr(), &mut buf_frames);
        if hr < 0 || buf_frames == 0 {
            return Err(format!("Invalid playback buffer size: {hr:#x}"));
        }
        Ok((client, SampleFormat::F32, buf_frames, false))
    }

    /// Dedicated MMCSS capture thread: reads ONE shared/loopback stream, updates capture
    /// `ClockKalman` via `IAudioClock::GetPosition`, publishes a smooth `StreamClockSnap`
    /// for race-free continuous buffer tracking, and fans out frames to all output rings.
    pub fn run_capture_thread(
        device_name: String,
        samplerate: u32,
        channels: usize,
        loopback: bool,
        stop: Arc<AtomicBool>,
        shared: Arc<CaptureShared>,
        slots: Vec<Arc<OutputSlot>>,
    ) {
        let _com = ComGuard::init();
        let _mmcss = MmcssGuard::enter();
        let qpc_freq = shared.qpc_freq;
        // Monotonic across reconnects so `ring.write_pos + slot.cap_dropped == cap_total_pushed`
        // remains an exact conservation invariant for the entire engine lifetime.
        let mut cap_total_pushed: u64 = 0;

        while !stop.load(Ordering::Acquire) {
            shared.status.store(STATUS_STARTING, Ordering::Release);
            let flow = if loopback { E_RENDER } else { E_CAPTURE };
            let dev = match unsafe { find_endpoint(&device_name, flow) } {
                Ok(d) => d,
                Err(msg) => {
                    *shared.detail.lock().unwrap() = msg;
                    shared.status.store(STATUS_WAITING, Ordering::Release);
                    for _ in 0..20 {
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    continue;
                }
            };

            let res: Result<(), String> = (|| unsafe {
                // Drop the COM client before closing its registered event on all exits.
                let event;
                let (client, raw_ok) = activate_capture_client(dev.as_ptr(), !loopback)?;
                shared.raw_mode.store(raw_ok, Ordering::Release);
                let ext = build_extensible(samplerate, channels as u16, SampleFormat::F32);
                let mut flags = AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
                if loopback {
                    flags |= AUDCLNT_STREAMFLAGS_LOOPBACK;
                } else {
                    flags |= AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
                }
                let hr = ((*(*client.as_ptr()).vtbl).initialize)(
                    client.as_ptr(),
                    AUDCLNT_SHAREMODE_SHARED,
                    flags,
                    400_000, // 40 ms shared capture cushion
                    0,
                    &ext.format as *const WaveFormatEx,
                    ptr::null(),
                );
                if hr < 0 {
                    return Err(format!("Capture Initialize failed: 0x{:08X}", hr as u32));
                }

                event = if !loopback {
                    let ev = EventGuard::create().ok_or_else(|| "CreateEventW failed".to_string())?;
                    let hr = ((*(*client.as_ptr()).vtbl).set_event_handle)(client.as_ptr(), ev.0);
                    if hr < 0 {
                        return Err(format!("Capture SetEventHandle failed: 0x{:08X}", hr as u32));
                    }
                    Some(ev)
                } else {
                    None
                };

                let mut raw_cap: *mut c_void = ptr::null_mut();
                let hr = ((*(*client.as_ptr()).vtbl).get_service)(
                    client.as_ptr(),
                    &IID_IAUDIO_CAPTURE_CLIENT,
                    &mut raw_cap,
                );
                if hr < 0 || raw_cap.is_null() {
                    return Err(format!(
                        "GetService(IAudioCaptureClient) failed: 0x{:08X}",
                        hr as u32
                    ));
                }
                let cap_client = ComPtr(raw_cap as *mut IAudioCaptureClient);

                let mut raw_clk: *mut c_void = ptr::null_mut();
                let clock = if ((*(*client.as_ptr()).vtbl).get_service)(
                    client.as_ptr(),
                    &IID_IAUDIO_CLOCK,
                    &mut raw_clk,
                ) >= 0
                    && !raw_clk.is_null()
                {
                    let c = ComPtr(raw_clk as *mut IAudioClock);
                    let mut freq: u64 = 0;
                    if ((*(*c.as_ptr()).vtbl).get_frequency)(c.as_ptr(), &mut freq) >= 0 && freq > 0 {
                        Some((c, freq))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let hr = ((*(*client.as_ptr()).vtbl).start)(client.as_ptr());
                if hr < 0 {
                    return Err(format!("Capture Start failed: 0x{:08X}", hr as u32));
                }

                shared.detail.lock().unwrap().clear();
                shared.stream.fetch_add(1, Ordering::Relaxed);
                shared.lag_qpc.store(0, Ordering::Release);
                shared.status.store(STATUS_RUNNING, Ordering::Release);
                let mut last_position = (0, 0);

                let mut kf = ClockKalman::hardware();
                let mut cap_stream_kf = ClockKalman::packet_timeline();
                let mut capacity = 0;
                let hr = ((*(*client.as_ptr()).vtbl).get_buffer_size)(client.as_ptr(), &mut capacity);
                if hr < 0 || capacity == 0 {
                    return Err(format!("Invalid capture buffer size: {hr:#x}"));
                }
                let silent_buf = vec![0.0_f32; capacity as usize * channels];
                let mut inject_scratch = vec![0.0_f32; capacity as usize * channels];
                let mut cap_tracker = PacketTracker::new(samplerate);
                let mut peak_window: VecDeque<(Instant, f32)> = VecDeque::with_capacity(256);

                while !stop.load(Ordering::Acquire) {
                    if let Some(ref ev) = event {
                        WaitForSingleObject(ev.0, 50);
                    } else {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    if stop.load(Ordering::Acquire) {
                        break;
                    }

                    let mut wake_frames: usize = 0;
                    let mut last_dev_pos: u64 = 0;
                    let mut last_qpc_pos: u64 = 0;

                    while !stop.load(Ordering::Acquire) {
                        let mut pkt_frames: u32 = 0;
                        let hr = ((*(*cap_client.as_ptr()).vtbl).get_next_packet_size)(
                            cap_client.as_ptr(),
                            &mut pkt_frames,
                        );
                        if hr == AUDCLNT_E_DEVICE_INVALIDATED || hr == AUDCLNT_E_RESOURCES_INVALIDATED {
                            return Err(format!("{device_name} disconnected"));
                        }
                        if hr < 0 {
                            return Err(format!("Capture packet query failed: {hr:#x}"));
                        }
                        if pkt_frames == 0 {
                            break;
                        }

                        let mut data_ptr: *mut u8 = ptr::null_mut();
                        let mut n_frames: u32 = 0;
                        let mut buf_flags: u32 = 0;
                        let mut dev_pos: u64 = 0;
                        let mut qpc_pos: u64 = 0;
                        let hr = ((*(*cap_client.as_ptr()).vtbl).get_buffer)(
                            cap_client.as_ptr(),
                            &mut data_ptr,
                            &mut n_frames,
                            &mut buf_flags,
                            &mut dev_pos,
                            &mut qpc_pos,
                        );
                        if hr == AUDCLNT_E_DEVICE_INVALIDATED || hr == AUDCLNT_E_RESOURCES_INVALIDATED {
                            return Err(format!("{device_name} disconnected"));
                        }
                        if hr < 0 {
                            return Err(format!("Capture GetBuffer failed: {hr:#x}"));
                        }
                        if n_frames == 0 {
                            break;
                        }

                        let nf = n_frames as usize;
                        if nf > capacity as usize {
                            let _ = ((*(*cap_client.as_ptr()).vtbl).release_buffer)(
                                cap_client.as_ptr(),
                                n_frames,
                            );
                            return Err("Invalid capture packet size".into());
                        }
                        if nf > 0 {
                            let prev_disc = cap_tracker.discontinuities;
                            let prev_skips = cap_tracker.pos_skips;
                            let prev_drop = cap_tracker.dropped_frames;
                            cap_tracker.observe(n_frames, buf_flags, dev_pos, qpc_pos);
                            if cap_tracker.discontinuities > prev_disc {
                                shared
                                    .discontinuities
                                    .fetch_add(u64::from(cap_tracker.discontinuities - prev_disc), Ordering::Relaxed);
                            }
                            if cap_tracker.pos_skips > prev_skips {
                                shared
                                    .pos_skips
                                    .fetch_add(u64::from(cap_tracker.pos_skips - prev_skips), Ordering::Relaxed);
                            }
                            if cap_tracker.dropped_frames > prev_drop {
                                shared
                                    .dropped_frames
                                    .fetch_add(u64::from(cap_tracker.dropped_frames - prev_drop), Ordering::Relaxed);
                            }

                            let live_slice: &[f32] =
                                if (buf_flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data_ptr.is_null() {
                                    &silent_buf[..nf * channels]
                                } else {
                                    std::slice::from_raw_parts(data_ptr as *const f32, nf * channels)
                                };

                            let pkt_slice: &[f32] = if shared.inject_active.load(Ordering::Acquire) {
                                let out_s = &mut inject_scratch[..nf * channels];
                                let still_active = {
                                    let mut inj = shared.inject.lock().unwrap();
                                    inj.fill_block(live_slice, out_s, nf, channels)
                                };
                                if !still_active {
                                    shared.inject_active.store(false, Ordering::Release);
                                }
                                &inject_scratch[..nf * channels]
                            } else {
                                live_slice
                            };

                            // Fan out exact same capture frames to every active DAC ring and record any full-ring drops.
                            for slot in &slots {
                                let pushed = slot.ring.push(pkt_slice, nf);
                                if pushed < nf {
                                    slot.cap_dropped
                                        .fetch_add((nf - pushed) as u64, Ordering::Release);
                                }
                            }
                            cap_total_pushed = cap_total_pushed.saturating_add(nf as u64);
                            wake_frames += nf;
                            last_dev_pos = dev_pos;
                            last_qpc_pos = qpc_pos;

                            // Track 2-second rolling capture peak (dBFS) for TV App silence detection
                            let mut pkt_peak = 0.0_f32;
                            for &v in pkt_slice {
                                let a = v.abs();
                                if a > pkt_peak {
                                    pkt_peak = a;
                                }
                            }
                            let now_i = Instant::now();
                            peak_window.push_back((now_i, pkt_peak));
                            while let Some(&(ts, _)) = peak_window.front() {
                                if now_i.duration_since(ts) > Duration::from_secs(2) {
                                    peak_window.pop_front();
                                } else {
                                    break;
                                }
                            }
                            let max_p = peak_window.iter().map(|&(_, p)| p).fold(0.0_f32, f32::max);
                            let peak_db = if max_p > 1e-12 {
                                20.0 * (max_p as f64).log10()
                            } else {
                                -1000.0
                            };
                            shared.peak_db_bits.store(peak_db.to_bits(), Ordering::Relaxed);
                        }

                        let hr =
                            ((*(*cap_client.as_ptr()).vtbl).release_buffer)(cap_client.as_ptr(), n_frames);
                        if hr < 0 {
                            return Err(format!("Capture ReleaseBuffer failed: {hr:#x}"));
                        }
                    }

                    // Update smooth capture stream clock + hardware clock ONCE per wake (after
                    // draining any back-to-back queued packets) so burst catch-up never triggers outliers.
                    if wake_frames > 0 {
                        let now_qpc = qpc_now();
                        cap_stream_kf.update(cap_total_pushed, u64::from(samplerate), now_qpc, qpc_freq);
                        if let Some(snap) = cap_stream_kf.stream_snapshot(u64::from(samplerate), qpc_freq) {
                            *shared.stream_snap.lock().unwrap() = Some(snap);
                        }

                        let mut observed = None;
                        if let Some((ref clk, dev_freq)) = clock {
                            let mut c_pos: u64 = 0;
                            let mut c_qpc: u64 = 0;
                            if ((*(*clk.as_ptr()).vtbl).get_position)(clk.as_ptr(), &mut c_pos, &mut c_qpc)
                                >= 0
                            {
                                observed = Some((c_pos, dev_freq, c_qpc));
                                kf.update(c_pos, dev_freq, c_qpc, HNS_PER_SEC);
                                shared
                                    .drift_ppm_bits
                                    .store(kf.drift_ppm().to_bits(), Ordering::Release);
                                shared.clock_locked.store(kf.is_locked(), Ordering::Release);
                            }
                        } else if last_dev_pos > 0 && last_qpc_pos > 0 {
                            observed = Some((last_dev_pos, u64::from(samplerate), last_qpc_pos));
                            kf.update(last_dev_pos, u64::from(samplerate), last_qpc_pos, HNS_PER_SEC);
                            shared
                                .drift_ppm_bits
                                .store(kf.drift_ppm().to_bits(), Ordering::Release);
                            shared.clock_locked.store(kf.is_locked(), Ordering::Release);
                        }
                        if let Some((pos, freq, stamp)) = observed {
                            if pos < last_position.0 || stamp < last_position.1 {
                                shared.stream.fetch_add(1, Ordering::Relaxed);
                            }
                            last_position = (pos, stamp);
                            let lag = stamp as f64 / HNS_PER_SEC as f64 - pos as f64 / freq as f64;
                            shared.lag_bits.store(lag.to_bits(), Ordering::Relaxed);
                            shared.lag_qpc.store(stamp, Ordering::Release);
                        }
                    }
                }

                let _ = ((*(*client.as_ptr()).vtbl).stop)(client.as_ptr());
                Ok(())
            })();

            *shared.stream_snap.lock().unwrap() = None;
            shared.clock_locked.store(false, Ordering::Release);
            if let Err(msg) = res {
                *shared.detail.lock().unwrap() = msg;
                shared.status.store(STATUS_WAITING, Ordering::Release);
                for _ in 0..20 {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
        shared.status.store(STATUS_STOPPED, Ordering::Release);
    }

    /// Dedicated MMCSS per-DAC exclusive playback thread:
    /// `SpscRing` -> `AsyncSincResampler` (driven by `IAudioClock` Kalman PLL) -> `Pipeline`
    /// -> `VolumeRamp` -> hard-clamped PCM/F32 packer -> `IAudioRenderClient`.
    pub fn run_playback_thread(
        slot: Arc<OutputSlot>,
        samplerate: u32,
        in_ch: usize,
        stop: Arc<AtomicBool>,
        volume_db_bits: Arc<AtomicU64>,
        mute: Arc<AtomicBool>,
        capture: Arc<CaptureShared>,
    ) {
        let _com = ComGuard::init();
        let _mmcss = MmcssGuard::enter();
        let fs = f64::from(samplerate);
        let qpc_freq = capture.qpc_freq;

        let mut watch = Watch::default();
        let mut underruns = 0;
        let mut first_open = true;
        let mut last_hw_drift = None;
        let mut active_pipe = Pipeline::silent(in_ch, slot.channels);
        {
            let mut pending = slot.pending_pipeline.lock().unwrap();
            if let Some(p) = pending.take() {
                active_pipe = p;
            }
            slot.swap_requested.store(false, Ordering::Release);
        }

        while !stop.load(Ordering::Acquire) {
            slot.status.store(STATUS_STARTING, Ordering::Release);
            let dev = match unsafe { find_endpoint(&slot.device, E_RENDER) } {
                Ok(d) => d,
                Err(msg) => {
                    *slot.detail.lock().unwrap() = msg;
                    slot.status.store(STATUS_WAITING, Ordering::Release);
                    slot.samples_bits.store(0.0_f64.to_bits(), Ordering::Release);
                    slot.rate_ppm_bits.store(0.0_f64.to_bits(), Ordering::Release);
                    for _ in 0..20 {
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    continue;
                }
            };

            let res: Result<(), String> = (|| unsafe {
                let event = EventGuard::create().ok_or_else(|| "CreateEventW failed".to_string())?;
                let (client, fmt, buf_frames, is_exclusive) =
                    open_playback_client(dev.as_ptr(), samplerate, slot.channels, slot.exclusive)?;

                let hr = ((*(*client.as_ptr()).vtbl).set_event_handle)(client.as_ptr(), event.0);
                if hr < 0 {
                    return Err(format!("Playback SetEventHandle failed: 0x{:08X}", hr as u32));
                }

                let mut raw_ren: *mut c_void = ptr::null_mut();
                let hr = ((*(*client.as_ptr()).vtbl).get_service)(
                    client.as_ptr(),
                    &IID_IAUDIO_RENDER_CLIENT,
                    &mut raw_ren,
                );
                if hr < 0 || raw_ren.is_null() {
                    return Err(format!(
                        "GetService(IAudioRenderClient) failed: 0x{:08X}",
                        hr as u32
                    ));
                }
                let ren_client = ComPtr(raw_ren as *mut IAudioRenderClient);

                let mut raw_clk: *mut c_void = ptr::null_mut();
                let clock = if ((*(*client.as_ptr()).vtbl).get_service)(
                    client.as_ptr(),
                    &IID_IAUDIO_CLOCK,
                    &mut raw_clk,
                ) >= 0
                    && !raw_clk.is_null()
                {
                    let c = ComPtr(raw_clk as *mut IAudioClock);
                    let mut freq: u64 = 0;
                    if ((*(*c.as_ptr()).vtbl).get_frequency)(c.as_ptr(), &mut freq) >= 0 && freq > 0 {
                        Some((c, freq))
                    } else {
                        None
                    }
                } else {
                    None
                };

                let fmt_name = format!(
                    "{} {}Hz {} ({}f)",
                    fmt.name(),
                    samplerate,
                    if is_exclusive { "exclusive" } else { "shared" },
                    buf_frames
                );
                *slot.format_name.lock().unwrap() = fmt_name.clone();

                // Pre-prime WASAPI buffer with one period of silence before Start()
                let mut init_ptr: *mut u8 = ptr::null_mut();
                let hr = ((*(*ren_client.as_ptr()).vtbl).get_buffer)(
                    ren_client.as_ptr(),
                    buf_frames,
                    &mut init_ptr,
                );
                if hr < 0 || init_ptr.is_null() {
                    return Err(format!("Playback prime failed: {hr:#x}"));
                }
                {
                    let bytes = (buf_frames as usize) * slot.channels * fmt.bytes_per_sample();
                    ptr::write_bytes(init_ptr, 0, bytes);
                    let hr =
                        ((*(*ren_client.as_ptr()).vtbl).release_buffer)(ren_client.as_ptr(), buf_frames, 0);
                    if hr < 0 {
                        return Err(format!("Playback prime release failed: {hr:#x}"));
                    }
                }

                // Use ten silent periods (100 ms at 10 ms cadence) to measure steady exclusive
                // output cadence on both cold starts and dual-DAC reconnects (e.g. TV power-on),
                // aligning the first audio block cleanly to the common capture timeline.
                let period = f64::from(buf_frames) / fs;
                let prime = capture.dual && is_exclusive && period <= 0.015;
                let mut cadence = prime.then(|| StartupCadence::new(period * qpc_freq as f64));
                let capture_lead = if prime {
                    0.25 - PRIME_PERIODS as f64 * period
                } else {
                    0.25
                };
                slot.startup_shift_bits
                    .store(f64::NAN.to_bits(), Ordering::Release);
                let wait_start = Instant::now();
                while !stop.load(Ordering::Acquire)
                    && (capture.status.load(Ordering::Acquire) != STATUS_RUNNING
                        || !capture
                            .stream_snap
                            .lock()
                            .unwrap()
                            .is_some_and(|s| s.last_t_qpc >= capture_lead && s.is_fresh(qpc_now(), 0.25)))
                    && wait_start.elapsed() < Duration::from_secs(2)
                {
                    std::thread::sleep(Duration::from_millis(10));
                }
                if stop.load(Ordering::Acquire) {
                    return Ok(());
                }
                let mut resampler = AsyncSincResampler::new(in_ch, 16384);
                let target_i = (slot.target_level.round() as usize)
                    .max((buf_frames as usize) + crate::resampler::HALF_TAPS + 64);
                // Center pre-consumption fill at `target_i + buf_frames / 2` so cycle-average fill = `target_i`
                let target_center = target_i + (buf_frames as usize) / 2;
                slot.missing_frames.store(0, Ordering::Relaxed);
                let mut first_render = true;
                let mut pad_frames = 0u64;
                let mut ring_base_read = 0u64;
                let mut ring_discarded: u64 = 0;

                let hr = ((*(*client.as_ptr()).vtbl).start)(client.as_ptr());
                if hr < 0 {
                    return Err(format!("Playback Start failed: 0x{:08X}", hr as u32));
                }

                // A reconnect has a running capture clock and uses live measurements.
                // A disk prior is only meaningful for the first successful open.
                let disk_seed = slot.clock_seed.as_ref().and_then(|s| s.matching(&fmt_name));
                let seed = disk_seed.filter(|_| first_open);
                let reconnect = !first_open && capture.clock_locked.load(Ordering::Acquire);
                // Same identity as fmt_name, but Copy so the callback never clones a String.
                let format_key = (fmt, samplerate, is_exclusive, buf_frames);
                let reconnect_seed = last_hw_drift
                    .as_ref()
                    .filter(|(f, _)| f == &format_key)
                    .map(|(_, p)| *p)
                    .or(disk_seed);
                first_open = false;
                slot.seed_used.store(seed.is_some(), Ordering::Release);
                slot.detail.lock().unwrap().clear();

                let mut kf = ClockKalman::hardware();
                let ctrl = DacSyncController::new(fs, target_i as f64);
                let mut ctrl = if reconnect {
                    ctrl.reconnect().with_seed(reconnect_seed)
                } else {
                    ctrl.with_seed(seed)
                };
                let mut capture_paused = false;
                let init_vol = f64::from_bits(volume_db_bits.load(Ordering::Acquire));
                let init_mute = mute.load(Ordering::Acquire);
                let mut vol_ramp = VolumeRamp::new(init_vol, init_mute, fs, 100.0);

                // Pre-allocated audio scratch buffers (zero allocations in steady state!)
                let max_blk = (buf_frames as usize).max(2048);
                let mut pop_buf = vec![0.0_f32; 4096 * in_ch];
                let mut resampled: Vec<Vec<f64>> = (0..in_ch).map(|_| vec![0.0; max_blk]).collect();
                let mut processed: Vec<Vec<f64>> = (0..slot.channels).map(|_| vec![0.0; max_blk]).collect();
                let mut dither_rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (slot.channels as u64);
                let mut last_step_qpc = qpc_now();
                watch.open(last_step_qpc as f64 / qpc_freq as f64);
                let mut submitted = u64::from(buf_frames); // successful pre-prime
                let mut produced_total = 0u64;
                let mut alignment = 0.;
                let mut resumed = false;
                let mut last_write = Instant::now();

                // Hot-swap crossfade state (15 ms fade-out -> swap -> 15 ms fade-in)
                let swap_ramp_len = ((fs * 0.015).round() as usize).max(1);
                let mut swap_stage: u8 = 0; // 0=normal, 1=fading_out, 2=fading_in
                let mut swap_pos: usize = 0;

                while !stop.load(Ordering::Acquire) {
                    let wr = WaitForSingleObject(event.0, 100);
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    if last_write.elapsed() > Duration::from_secs(2) {
                        return Err("Playback stalled, reopening output".into());
                    }
                    if wr != WAIT_OBJECT_0 {
                        continue;
                    }

                    // Determine how many frames to write this event wake
                    let write_frames: u32 = if is_exclusive {
                        buf_frames
                    } else {
                        let mut pad: u32 = 0;
                        let hr = ((*(*client.as_ptr()).vtbl).get_current_padding)(client.as_ptr(), &mut pad);
                        if hr == AUDCLNT_E_DEVICE_INVALIDATED || hr == AUDCLNT_E_RESOURCES_INVALIDATED {
                            return Err(format!("{} disconnected", slot.device));
                        }
                        if hr < 0 {
                            return Err(format!("Playback padding failed: {hr:#x}"));
                        }
                        buf_frames.saturating_sub(pad)
                    };
                    if write_frames == 0 {
                        continue;
                    }
                    let wf = write_frames as usize;

                    // 0. Acquire WASAPI output buffer FIRST before consuming any samples from the
                    // resampler/DSP pipeline so AUDCLNT_E_BUFFER_TOO_LARGE never discards audio!
                    let mut out_ptr: *mut u8 = ptr::null_mut();
                    let hr = ((*(*ren_client.as_ptr()).vtbl).get_buffer)(
                        ren_client.as_ptr(),
                        write_frames,
                        &mut out_ptr,
                    );
                    if hr == AUDCLNT_E_DEVICE_INVALIDATED || hr == AUDCLNT_E_RESOURCES_INVALIDATED {
                        return Err(format!("{} disconnected", slot.device));
                    }
                    if hr == AUDCLNT_E_BUFFER_TOO_LARGE {
                        continue;
                    }
                    if hr < 0 || out_ptr.is_null() {
                        return Err(format!("GetBuffer failed: 0x{:08X}", hr as u32));
                    }

                    // 1. Update playback hardware clock Kalman filter via IAudioClock::GetPosition
                    //    (IAudioClock QPC is always in 100-ns HNS_PER_SEC units).
                    let now_qpc = qpc_now();
                    let mut position = (0, 0, 0);
                    if let Some((ref clk, dev_freq)) = clock {
                        let mut p_pos: u64 = 0;
                        let mut p_qpc: u64 = 0;
                        if ((*(*clk.as_ptr()).vtbl).get_position)(clk.as_ptr(), &mut p_pos, &mut p_qpc) >= 0 {
                            position = (p_pos, dev_freq, p_qpc);
                            kf.update(p_pos, dev_freq, p_qpc, HNS_PER_SEC);
                        }
                    }

                    let now_qpc = if let Some(window) = cadence.as_mut() {
                        let Some((reference, shift)) = window.observe(now_qpc) else {
                            let hr = ((*(*ren_client.as_ptr()).vtbl).release_buffer)(
                                ren_client.as_ptr(),
                                write_frames,
                                AUDCLNT_BUFFERFLAGS_SILENT,
                            );
                            if hr < 0 {
                                return Err(format!("Startup silence release failed: {hr:#x}"));
                            }
                            submitted += u64::from(write_frames);
                            last_step_qpc = now_qpc;
                            last_write = Instant::now();
                            continue;
                        };
                        let shift_ms = shift * 1000. / qpc_freq as f64;
                        slot.startup_shift_bits
                            .store(shift_ms.to_bits(), Ordering::Release);
                        cadence = None;
                        reference
                    } else {
                        now_qpc
                    };

                    if !first_render
                        && capture.status.load(Ordering::Acquire) != STATUS_RUNNING
                        && slot.ring.len_frames() == 0
                        && resampler.input_queued_exact() < 128.0
                    {
                        // Capture stream is offline/reopening (e.g., sleep/resume or device reset):
                        // hold silence without stepping the rate controller on a zeroed ring.
                        capture_paused = true;
                        let hr = ((*(*ren_client.as_ptr()).vtbl).release_buffer)(
                            ren_client.as_ptr(),
                            write_frames,
                            AUDCLNT_BUFFERFLAGS_SILENT,
                        );
                        if hr < 0 {
                            return Err(format!("Playback silence release failed: {hr:#x}"));
                        }
                        submitted += u64::from(write_frames);
                        resumed = true;
                        last_step_qpc = now_qpc;
                        last_write = Instant::now();
                        continue;
                    }
                    if capture_paused {
                        if slot.ring.len_frames() > target_center {
                            ring_discarded =
                                ring_discarded.saturating_add(slot.ring.drain_to(target_center) as u64);
                        }
                        let cur_seed = last_hw_drift
                            .as_ref()
                            .filter(|(f, _)| f == &format_key)
                            .map(|(_, p)| *p)
                            .or(disk_seed);
                        ctrl = DacSyncController::new(fs, target_i as f64)
                            .reconnect()
                            .with_seed(cur_seed);
                        capture_paused = false;
                    }

                    if first_render {
                        slot.ring.drain_to(target_center);
                        ring_base_read = slot.ring.read_pos() as u64;
                        slot.status.store(STATUS_RUNNING, Ordering::Release);
                    }
                    // 2. Drain available capture frames from SPSC ring into resampler input history
                    if slot.ring.len_frames() > 16384 {
                        // Guard against multi-second lag after Windows sleep/resume
                        ring_discarded =
                            ring_discarded.saturating_add(slot.ring.drain_to(target_center) as u64);
                    }
                    // Align once before playing the first audio block, using the
                    // same capture frame origin as the feedback loop below.
                    let mut advance = 0;
                    if first_render {
                        let raw = slot.ring.len_frames() as f64;
                        let predicted = capture
                            .stream_snap
                            .lock()
                            .unwrap()
                            .filter(|s| s.is_fresh(now_qpc, 0.25))
                            .map(|s| {
                                s.predict_frames(now_qpc, fs)
                                    - slot.cap_dropped.load(Ordering::Acquire) as f64
                                    - ring_base_read as f64
                                    - ring_discarded as f64
                            });
                        let (pad, skip) = super::initial_alignment(raw, predicted, target_i, wf);
                        pad_frames = pad as u64;
                        advance = skip;
                        let mut remaining = pad;
                        while remaining > 0 {
                            let n = remaining.min(4096);
                            resampler.push_interleaved_f32(&pop_buf, n);
                            remaining -= n;
                        }
                        first_render = false;
                    }
                    loop {
                        let popped = slot.ring.pop(&mut pop_buf, 4096);
                        if popped == 0 {
                            break;
                        }
                        resampler.push_interleaved_f32(&pop_buf, popped);
                    }

                    if advance > 0 {
                        resampler.align_start(advance, wf);
                        alignment = resampler.total_consumed_exact();
                    }

                    // 3. Race-free, packet-free continuous buffer conservation law + Kalman clock ratio!
                    //    `b_cont = n_cap_smooth(now_qpc) - cap_dropped - ring_base_read - ring_discarded
                    //              + pad_frames - resampler.total_consumed_exact() - 0.5 * wf`
                    //    Completely immune to 480/480/480 packet-crossing spikes and thread races.
                    let raw_total = (slot.ring.len_frames() as f64) + resampler.input_queued_exact();
                    let snap = capture
                        .stream_snap
                        .lock()
                        .unwrap()
                        .filter(|s| s.is_fresh(now_qpc, 0.25));
                    let mut predicted = false;
                    let b_cont_before = if let Some(s) = snap {
                        let est = s.predict_frames(now_qpc, fs)
                            - (slot.cap_dropped.load(Ordering::Acquire) as f64)
                            - (ring_base_read as f64)
                            - (ring_discarded as f64)
                            + (pad_frames as f64)
                            - resampler.total_consumed_exact();
                        if (est - raw_total).abs() <= 4096.0 {
                            predicted = s.is_fresh(now_qpc, 0.05);
                            est
                        } else {
                            raw_total
                        }
                    } else {
                        raw_total
                    };
                    let b_cont = b_cont_before - 0.5 * (wf as f64);

                    let step_dt =
                        ((now_qpc.saturating_sub(last_step_qpc)) as f64 / qpc_freq as f64).clamp(0.001, 0.2);
                    last_step_qpc = now_qpc;

                    let hw_drift_ppm = if kf.is_locked() && capture.clock_locked.load(Ordering::Acquire) {
                        let cap_ppm = f64::from_bits(capture.drift_ppm_bits.load(Ordering::Acquire));
                        let diff = kf.drift_ppm() - cap_ppm;
                        last_hw_drift = Some((format_key, diff));
                        Some(diff)
                    } else {
                        None
                    };
                    let ratio = ctrl.step(b_cont, step_dt, hw_drift_ppm);
                    resampler.set_ratio(ratio);

                    // Publish live lock-free telemetry
                    slot.samples_bits
                        .store(ctrl.buffer_level().to_bits(), Ordering::Release);
                    slot.rate_ppm_bits
                        .store(ctrl.rate_ppm().to_bits(), Ordering::Release);
                    slot.hw_drift_ppm_bits
                        .store(ctrl.hw_drift_ppm().to_bits(), Ordering::Release);
                    slot.phase_trim_ppm_bits
                        .store(ctrl.phase_trim_ppm().to_bits(), Ordering::Release);
                    slot.integral_trim_ppm_bits
                        .store(ctrl.integral_trim_ppm().to_bits(), Ordering::Release);
                    slot.clock_valid.store(ctrl.clock_valid(), Ordering::Release);

                    // 4. Resample `wf` frames (zero-pad gracefully if capture temporarily stalled)
                    let consumed = resampler.total_consumed_exact();
                    let swapping = swap_stage != 0 || slot.swap_requested.load(Ordering::Acquire);
                    let produced = resampler.process_into(&mut resampled, wf);
                    if produced < wf {
                        underruns += 1;
                        slot.missing_frames
                            .fetch_add((wf - produced) as u64, Ordering::Relaxed);
                        for ch in resampled.iter_mut() {
                            ch[produced..wf].fill(0.0);
                        }
                    }

                    // 5. Check for pending atomic pipeline hot-swap
                    if swap_stage == 0 && slot.swap_requested.load(Ordering::Acquire) {
                        swap_stage = 1;
                        swap_pos = 0;
                    }

                    // 6. Run 64-bit DSP graph (stack-allocated slice table: zero heap allocations!)
                    let mut in_refs: [&[f64]; 32] = [&[]; 32];
                    for (dst, src) in in_refs.iter_mut().zip(resampled.iter()) {
                        *dst = &src[..wf];
                    }
                    active_pipe.process_planar(&in_refs[..in_ch], &mut processed, wf);

                    // Apply smooth 15 ms fade-out / swap / fade-in during live pipeline hot-swap
                    if swap_stage == 1 {
                        for i in 0..wf {
                            let g = 1.0 - (swap_pos as f64 / swap_ramp_len as f64).min(1.0);
                            for ch in processed.iter_mut() {
                                ch[i] *= g;
                            }
                            swap_pos += 1;
                        }
                        if swap_pos >= swap_ramp_len {
                            let mut pending = slot.pending_pipeline.lock().unwrap();
                            if let Some(new_pipe) = pending.take() {
                                active_pipe = new_pipe;
                                slot.clipped.store(0, Ordering::Relaxed);
                            }
                            slot.swap_requested.store(false, Ordering::Release);
                            swap_stage = 2;
                            swap_pos = 0;
                        }
                    } else if swap_stage == 2 {
                        for i in 0..wf {
                            let g = (swap_pos as f64 / swap_ramp_len as f64).min(1.0);
                            for ch in processed.iter_mut() {
                                ch[i] *= g;
                            }
                            swap_pos += 1;
                        }
                        if swap_pos >= swap_ramp_len {
                            swap_stage = 0;
                            swap_pos = 0;
                        }
                    }

                    // 7. Apply synchronized master volume & mute ramp
                    let want_vol = f64::from_bits(volume_db_bits.load(Ordering::Acquire));
                    let want_mute = mute.load(Ordering::Acquire);
                    vol_ramp.set_target(want_vol, want_mute);
                    vol_ramp.apply_planar(&mut processed, wf);

                    // 8. Pack samples into already-acquired WASAPI exclusive buffer & release
                    let byte_len = wf * slot.channels * fmt.bytes_per_sample();
                    let out_bytes = std::slice::from_raw_parts_mut(out_ptr, byte_len);
                    pack_samples(&processed, wf, out_bytes, fmt, &slot.clipped, &mut dither_rng);

                    let hr =
                        ((*(*ren_client.as_ptr()).vtbl).release_buffer)(ren_client.as_ptr(), write_frames, 0);
                    if hr < 0 {
                        return Err(format!("Playback ReleaseBuffer failed: {hr:#x}"));
                    }
                    // Snapshot the pre-render boundary only after successful submission.
                    // Current-block starvation invalidates the interval immediately.
                    let time_s = now_qpc as f64 / qpc_freq as f64;
                    let stamp = capture.lag_qpc.load(Ordering::Acquire);
                    let capture_lag_s = if (time_s - stamp as f64 / HNS_PER_SEC as f64).abs() < 0.05 {
                        f64::from_bits(capture.lag_bits.load(Ordering::Relaxed))
                    } else { f64::NAN };
                    let point = Point {
                        time_s, device_position: position.0, device_frequency: position.1,
                        device_qpc_100ns: position.2, block: wf as u64,
                        raw: raw_total, continuous: b_cont, smoothed: ctrl.buffer_level(),
                        alignment, startup_pad: pad_frames, base_read: ring_base_read,
                        padding: if is_exclusive { f64::NAN } else { (buf_frames-write_frames) as f64 },
                        produced: produced_total, submitted, consumed,
                        missing: slot.missing_frames.load(Ordering::Relaxed), underruns,
                        discarded: ring_discarded, dropped: slot.cap_dropped.load(Ordering::Relaxed),
                        capture_faults: capture.discontinuities.load(Ordering::Relaxed)
                            + capture.pos_skips.load(Ordering::Relaxed),
                        capture_stream: capture.stream.load(Ordering::Relaxed),
                        capture_anchor: snap.map_or(0, |s| s.dev_pos0),
                        injected: capture.inject_active.load(Ordering::Acquire) as u64,
                        swap: swapping as u64, locked: ctrl.clock_valid() as u64,
                        predicted: (predicted && !resumed && produced == wf
                            && capture.status.load(Ordering::Acquire) == STATUS_RUNNING) as u64,
                        rate_ppm: ctrl.rate_ppm(), hw_ppm: ctrl.hw_drift_ppm(),
                        trim_ppm: ctrl.phase_trim_ppm(), integral_ppm: ctrl.integral_trim_ppm(),
                        capture_lag_s, ..Point::default()
                    };
                    watch.update(point, fs, &capture.reference, slot.is_reference, &slot.reports);
                    resumed = false;
                    submitted += u64::from(write_frames);
                    produced_total += produced as u64;
                    last_write = Instant::now();
                }

                let _ = ((*(*client.as_ptr()).vtbl).stop)(client.as_ptr());
                Ok(())
            })();

            slot.clock_valid.store(false, Ordering::Release);
            if let Err(msg) = res {
                *slot.detail.lock().unwrap() = msg;
                slot.status.store(STATUS_WAITING, Ordering::Release);
                slot.samples_bits.store(0.0_f64.to_bits(), Ordering::Release);
                slot.rate_ppm_bits.store(0.0_f64.to_bits(), Ordering::Release);
                for _ in 0..20 {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
        slot.status.store(STATUS_STOPPED, Ordering::Release);
    }
}

// ---- Lifecycle Helpers & C-ABI Exports ------------------------------------------------------

fn stop_engine_locked(guard: &mut Option<RunningEngine>) {
    if let Some(eng) = guard.take() {
        eng.stop.store(true, Ordering::Release);
        for handle in eng.threads {
            let _ = handle.join();
        }
    }
}

struct ParsedSpec {
    topology: EngineTopology,
    target_level: f64,
    volume_db: f64,
    mute: bool,
    pipes: Vec<(Pipeline, String, Option<ClockSeed>)>,
}

fn parse_spec(json_bytes: &[u8]) -> Result<ParsedSpec, String> {
    let root: Value = serde_json::from_slice(json_bytes).map_err(|e| format!("Invalid engine JSON: {e}"))?;
    let sr = root.get("samplerate").and_then(|v| v.as_u64()).unwrap_or(48000) as u32;
    let target_level = root
        .get("target_level")
        .and_then(|v| v.as_f64())
        .unwrap_or(1024.0);
    let volume_db = root
        .get("volume_db")
        .and_then(|v| v.as_f64())
        .unwrap_or(-20.0)
        .clamp(-60.0, 0.0);
    let mute = root.get("mute").and_then(|v| v.as_bool()).unwrap_or(false);

    let cap = root
        .get("capture")
        .ok_or_else(|| "Engine spec missing 'capture'".to_string())?;
    let cap_dev = cap
        .get("device")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let cap_ch = cap.get("channels").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
    let cap_loopback = cap.get("loopback").and_then(|v| v.as_bool()).unwrap_or(false);

    let outs = root
        .get("outputs")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Engine spec missing 'outputs'".to_string())?;
    if outs.is_empty() {
        return Err("Engine spec has no outputs".to_string());
    }

    let mut out_keys = Vec::with_capacity(outs.len());
    let mut pipes = Vec::with_capacity(outs.len());
    for o in outs {
        let dev = o.get("device").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let ch = o.get("channels").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
        let excl = o.get("exclusive").and_then(|v| v.as_bool()).unwrap_or(true);
        let conf = o
            .get("config")
            .ok_or_else(|| format!("Output '{dev}' missing 'config'"))?;
        let pipe = Pipeline::from_config_json(conf, f64::from(sr))?;
        if pipe.in_ch != cap_ch || pipe.out_ch != ch {
            return Err(format!(
                "Output '{dev}' pipeline channel mismatch: expected {cap_ch}->{ch}, got {}->{}",
                pipe.in_ch, pipe.out_ch
            ));
        }
        out_keys.push(OutputKey {
            device: dev,
            channels: ch,
            exclusive: excl,
        });
        pipes.push((pipe, conf.to_string(), ClockSeed::parse(o)));
    }

    Ok(ParsedSpec {
        topology: EngineTopology {
            samplerate: sr,
            capture_device: cap_dev,
            capture_channels: cap_ch,
            capture_loopback: cap_loopback,
            outputs: out_keys,
        },
        target_level,
        volume_db,
        mute,
        pipes,
    })
}

/// Start (or hot-reload in-place if topology is unchanged) the native Rust dual-DAC engine.
/// Returns `1` if hot-reloaded without stream restart, `0` if started fresh, `< 0` on error.
#[export_name = "dsp_engine_start_v1"]
pub extern "C" fn dsp_engine_start(json_ptr: *const u8, json_len: usize) -> i32 {
    if json_ptr.is_null() || json_len == 0 {
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts(json_ptr, json_len) };
    let ParsedSpec {
        topology,
        target_level,
        volume_db,
        mute,
        pipes,
    } = match parse_spec(slice) {
        Ok(v) => v,
        Err(_) => return -2,
    };

    let mut guard = engine_mutex().lock().unwrap();

    // Hot-reload in-place when capture + playback device topology is identical!
    if let Some(ref eng) = *guard {
        if eng.topology == topology && eng.outputs.len() == pipes.len() {
            eng.volume_db_bits.store(volume_db.to_bits(), Ordering::Release);
            eng.mute.store(mute, Ordering::Release);
            for (slot, (pipe, cfg_str, _)) in eng.outputs.iter().zip(pipes) {
                *slot.pending_pipeline.lock().unwrap() = Some(pipe);
                *slot.active_config_json.lock().unwrap() = cfg_str;
                slot.swap_requested.store(true, Ordering::Release);
            }
            return 1;
        }
    }

    // Topology changed: stop old engine cleanly and launch fresh threads.
    stop_engine_locked(&mut guard);

    #[cfg(windows)]
    {
        let qpc_freq = win_audio::qpc_freq();
        let stop = Arc::new(AtomicBool::new(false));
        let vol_bits = Arc::new(AtomicU64::new(volume_db.to_bits()));
        let mute_flag = Arc::new(AtomicBool::new(mute));
        let capture = Arc::new(CaptureShared::new(qpc_freq, topology.outputs.len() == 2));

        let target_level = if topology.outputs.len() == 2 && !topology.capture_loopback {
            pc_pair_target(target_level, topology.samplerate)
        } else {
            target_level
        };
        let mut slots = Vec::with_capacity(topology.outputs.len());
        for (ok, (pipe, cfg_str, seed)) in topology.outputs.iter().zip(pipes) {
            let s = Arc::new(OutputSlot::new(
                ok,
                slots.is_empty(),
                target_level,
                topology.capture_channels,
                pipe,
                (cfg_str, seed),
            ));
            slots.push(s);
        }

        let mut threads = Vec::with_capacity(1 + slots.len());
        {
            let cap_dev = topology.capture_device.clone();
            let sr = topology.samplerate;
            let ch = topology.capture_channels;
            let lb = topology.capture_loopback;
            let st = Arc::clone(&stop);
            let cs = Arc::clone(&capture);
            let cap_slots: Vec<Arc<OutputSlot>> = slots.iter().map(Arc::clone).collect();
            let worker = std::thread::Builder::new()
                .name("roomfix-cap".into())
                .spawn(move || win_audio::run_capture_thread(cap_dev, sr, ch, lb, st, cs, cap_slots));
            match worker {
                Ok(thread) => threads.push(thread),
                Err(_) => return -7,
            }
        }
        for (idx, s) in slots.iter().enumerate() {
            let sl = Arc::clone(s);
            let sr = topology.samplerate;
            let in_ch = topology.capture_channels;
            let st = Arc::clone(&stop);
            let vb = Arc::clone(&vol_bits);
            let mf = Arc::clone(&mute_flag);
            let cs = Arc::clone(&capture);
            let worker = std::thread::Builder::new()
                .name(format!("roomfix-play-{idx}"))
                .spawn(move || win_audio::run_playback_thread(sl, sr, in_ch, st, vb, mf, cs));
            match worker {
                Ok(thread) => threads.push(thread),
                Err(_) => {
                    stop.store(true, Ordering::Release);
                    for thread in threads {
                        let _ = thread.join();
                    }
                    return -7;
                }
            }
        }

        let gen = NEXT_GEN.fetch_add(1, Ordering::Relaxed);
        *guard = Some(RunningEngine {
            topology,
            stop,
            volume_db_bits: vol_bits,
            mute: mute_flag,
            capture,
            outputs: slots,
            threads,
            generation: gen,
        });
        0
    }

    #[cfg(not(windows))]
    {
        let _ = (topology, target_level, volume_db, mute, pipes);
        -3
    }
}

/// Atomically hot-swap a single output slot's DSP pipeline (restart-free calibration & verification).
/// Returns `0` on success, `< 0` on validation/slot error.
#[export_name = "dsp_engine_swap_pipeline_v1"]
pub extern "C" fn dsp_engine_swap_pipeline(slot_idx: usize, json_ptr: *const u8, json_len: usize) -> i32 {
    if json_ptr.is_null() || json_len == 0 {
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts(json_ptr, json_len) };
    let conf: Value = match serde_json::from_slice(slice) {
        Ok(v) => v,
        Err(_) => return -2,
    };

    let guard = engine_mutex().lock().unwrap();
    let Some(ref eng) = *guard else {
        return -3;
    };
    let Some(slot) = eng.outputs.get(slot_idx) else {
        return -4;
    };
    let pipe = match Pipeline::from_config_json(&conf, f64::from(eng.topology.samplerate)) {
        Ok(p) => p,
        Err(_) => return -5,
    };
    if pipe.in_ch != eng.topology.capture_channels || pipe.out_ch != slot.channels {
        return -6;
    }
    *slot.pending_pipeline.lock().unwrap() = Some(pipe);
    *slot.active_config_json.lock().unwrap() = conf.to_string();
    slot.swap_requested.store(true, Ordering::Release);
    0
}

/// Inject interleaved `f32` test audio directly into the running capture fan-out (bypassing
/// VB-CABLE audio completely while preserving the capture clock cadence and dual-DAC PLL).
/// After `frames` are played, holds digital silence up to `hold_ms` ms (capped at 5000 ms)
/// until `dsp_engine_inject_clear_v1` smoothly crossfades back to live capture audio.
#[export_name = "dsp_engine_inject_v1"]
pub extern "C" fn dsp_engine_inject(
    samples_ptr: *const f32,
    frames: usize,
    channels: usize,
    hold_ms: u32,
) -> i32 {
    if samples_ptr.is_null() || frames == 0 || channels == 0 {
        return -1;
    }
    let guard = engine_mutex().lock().unwrap();
    let Some(ref eng) = *guard else {
        return -3;
    };
    let sr = eng.topology.samplerate as usize;
    if channels > eng.topology.capture_channels || frames > sr.saturating_mul(30) {
        return -4;
    }
    let count = match frames.checked_mul(channels) {
        Some(n) => n,
        None => return -4,
    };
    let raw = unsafe { std::slice::from_raw_parts(samples_ptr, count) };
    let mut safe = Vec::with_capacity(count);
    for &s in raw {
        if !s.is_finite() {
            return -2;
        }
        safe.push(s.clamp(-1.0, 1.0));
    }
    let fade_len = ((sr as f64) * 0.010).round() as usize;
    let hold_frames = ((sr as f64) * (f64::from(hold_ms.min(5_000)) / 1000.0)).round() as usize;
    {
        let mut inj = eng.capture.inject.lock().unwrap();
        *inj = InjectState::start(safe, channels, frames, fade_len.max(1), hold_frames);
    }
    eng.capture.inject_active.store(true, Ordering::Release);
    0
}

/// Smoothly crossfade out of direct test-signal injection back to live capture audio.
#[export_name = "dsp_engine_inject_clear_v1"]
pub extern "C" fn dsp_engine_inject_clear() -> i32 {
    let guard = engine_mutex().lock().unwrap();
    let Some(ref eng) = *guard else {
        return 0;
    };
    let fade_len = (((eng.topology.samplerate as f64) * 0.010).round() as usize).max(1);
    let mut inj = eng.capture.inject.lock().unwrap();
    inj.request_clear(fade_len);
    0
}

/// Atomically update master playback volume (dB, clamped to [-60, 0]) and mute across all outputs.
#[export_name = "dsp_engine_set_volume_mute_v1"]
pub extern "C" fn dsp_engine_set_volume_mute(volume_db: f64, mute: i32) -> i32 {
    if !volume_db.is_finite() {
        return -1;
    }
    let guard = engine_mutex().lock().unwrap();
    let Some(ref eng) = *guard else {
        return 0;
    };
    eng.volume_db_bits
        .store(volume_db.clamp(-60.0, 0.0).to_bits(), Ordering::Release);
    eng.mute.store(mute != 0, Ordering::Release);
    1
}

/// Stop all native audio threads and release every WASAPI device cleanly.
#[export_name = "dsp_engine_stop_v1"]
pub extern "C" fn dsp_engine_stop() -> i32 {
    let mut guard = engine_mutex().lock().unwrap();
    stop_engine_locked(&mut guard);
    0
}

/// Return current native engine status and real-time PLL telemetry as UTF-8 JSON.
/// Returns byte count written on success, or negative required byte count if buffer too small.
#[export_name = "dsp_engine_status_v1"]
pub extern "C" fn dsp_engine_status(out_ptr: *mut u8, out_cap: usize) -> i32 {
    let payload = {
        let guard = engine_mutex().lock().unwrap();
        match *guard {
            None => json!({"running": false, "generation": 0, "outputs": []}),
            Some(ref eng) => {
                let cap_st = status_str(eng.capture.status.load(Ordering::Acquire));
                let cap_detail = eng.capture.detail.lock().unwrap().clone();
                let cap_peak = f64::from_bits(eng.capture.peak_db_bits.load(Ordering::Relaxed));
                let cap_drift = f64::from_bits(eng.capture.drift_ppm_bits.load(Ordering::Acquire));
                let cap_locked = eng.capture.clock_locked.load(Ordering::Acquire);
                let vol = f64::from_bits(eng.volume_db_bits.load(Ordering::Acquire));
                let muted = eng.mute.load(Ordering::Acquire);
                let outs: Vec<Value> = eng
                    .outputs
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| {
                        let st = status_str(s.status.load(Ordering::Acquire));
                        let detail = s.detail.lock().unwrap().clone();
                        let fmt = s.format_name.lock().unwrap().clone();
                        let samples = f64::from_bits(s.samples_bits.load(Ordering::Acquire));
                        let rate_ppm = f64::from_bits(s.rate_ppm_bits.load(Ordering::Acquire));
                        let hw_ppm = f64::from_bits(s.hw_drift_ppm_bits.load(Ordering::Acquire));
                        let trim_ppm = f64::from_bits(s.phase_trim_ppm_bits.load(Ordering::Acquire));
                        let integral_ppm = f64::from_bits(s.integral_trim_ppm_bits.load(Ordering::Acquire));
                        let clk_ok = s.clock_valid.load(Ordering::Acquire);
                        let clipped = s.clipped.load(Ordering::Relaxed);
                        json!({
                            "slot": idx,
                            "clock_watch": s.reports.status(),
                            "device": s.device,
                            "status": st,
                            "detail": detail,
                            "format": fmt,
                            "samples": samples,
                            "target_samples": s.target_level,
                            "missing_frames": s.missing_frames.load(Ordering::Relaxed),
                            "rate_ppm": rate_ppm,
                            "hw_drift_ppm": hw_ppm,
                            "phase_trim_ppm": trim_ppm,
                            "integral_trim_ppm": integral_ppm,
                            "clock_valid": clk_ok,
                            "startup_shift_ms": f64::from_bits(s.startup_shift_bits.load(Ordering::Acquire)),
                            "startup_seed_ppm": s.clock_seed.as_ref()
                                .filter(|_| s.seed_used.load(Ordering::Acquire)).map(|seed| seed.ppm),
                            "clipped": clipped,
                            "swap_pending": s.swap_requested.load(Ordering::Acquire),
                            "config_json": s.active_config_json.lock().unwrap().clone(),
                        })
                    })
                    .collect();
                json!({
                    "running": true,
                    "generation": eng.generation,
                    "pid": std::process::id(),
                    "samplerate": eng.topology.samplerate,
                    "volume_db": vol,
                    "mute": muted,
                    "capture": {
                        "device": eng.topology.capture_device,
                        "status": cap_st,
                        "detail": cap_detail,
                        "peak_db": cap_peak,
                        "drift_ppm": cap_drift,
                        "clock_locked": cap_locked,
                        "raw_mode": eng.capture.raw_mode.load(Ordering::Acquire),
                        "discontinuities": eng.capture.discontinuities.load(Ordering::Relaxed),
                        "pos_skips": eng.capture.pos_skips.load(Ordering::Relaxed),
                        "dropped_frames": eng.capture.dropped_frames.load(Ordering::Relaxed),
                        "inject_active": eng.capture.inject_active.load(Ordering::Acquire),
                    },
                    "outputs": outs,
                })
            }
        }
    };
    let bytes = payload.to_string().into_bytes();
    if out_ptr.is_null() || out_cap < bytes.len() {
        return -(bytes.len() as i32);
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_ptr, bytes.len());
    }
    bytes.len() as i32
}

/// Offline deterministic DSP + resampler + volume verification entry point (for automated tests).
/// Processes `in_frames` interleaved `f64` input frames through the compiled JSON config pipeline
/// (optionally through `AsyncSincResampler` when `ratio != 1.0`) and writes `out_frames` interleaved
/// `f64` frames to `out_ptr`. Returns number of output frames written, or `< 0` on error.
#[export_name = "dsp_engine_offline_process_v1"]
pub extern "C" fn dsp_engine_offline_process(
    conf_ptr: *const u8,
    conf_len: usize,
    in_ptr: *const f64,
    in_frames: usize,
    ratio: f64,
    volume_db: f64,
    out_ptr: *mut f64,
    out_cap_frames: usize,
) -> i32 {
    if conf_ptr.is_null() || conf_len == 0 || in_ptr.is_null() || out_ptr.is_null() || in_frames == 0 {
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts(conf_ptr, conf_len) };
    let conf: Value = match serde_json::from_slice(slice) {
        Ok(v) => v,
        Err(_) => return -2,
    };
    let fs = conf
        .get("devices")
        .and_then(|d| d.get("samplerate"))
        .and_then(|v| v.as_f64())
        .unwrap_or(48000.0);
    let mut pipe = match Pipeline::from_config_json(&conf, fs) {
        Ok(p) => p,
        Err(_) => return -3,
    };

    let in_ch = pipe.in_ch;
    let out_ch = pipe.out_ch;
    let in_slice = unsafe { std::slice::from_raw_parts(in_ptr, in_frames * in_ch) };

    let mut planar_in: Vec<Vec<f64>> = (0..in_ch).map(|_| vec![0.0; in_frames]).collect();
    for f in 0..in_frames {
        for ch in 0..in_ch {
            planar_in[ch][f] = in_slice[f * in_ch + ch];
        }
    }

    let (mid, mid_frames) = if (ratio - 1.0).abs() > 1e-12 {
        let mut rs = AsyncSincResampler::new(in_ch, in_frames + 1024);
        rs.set_ratio(ratio);
        let refs: Vec<&[f64]> = planar_in.iter().map(|v| v.as_slice()).collect();
        rs.push_planar_f64(&refs, in_frames);
        let avail = rs.available_output_frames().min(out_cap_frames);
        let mut res = vec![vec![0.0; avail]; in_ch];
        let got = rs.process_into(&mut res, avail);
        (res, got)
    } else {
        (planar_in, in_frames.min(out_cap_frames))
    };

    let mut planar_out: Vec<Vec<f64>> = (0..out_ch).map(|_| vec![0.0; mid_frames]).collect();
    let mid_refs: Vec<&[f64]> = mid.iter().map(|v| &v[..mid_frames]).collect();
    pipe.process_planar(&mid_refs, &mut planar_out, mid_frames);

    if volume_db < 0.0 {
        let mut vr = VolumeRamp::new(volume_db, false, fs, 1.0);
        vr.apply_planar(&mut planar_out, mid_frames);
    }

    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr, mid_frames * out_ch) };
    for f in 0..mid_frames {
        for ch in 0..out_ch {
            out_slice[f * out_ch + ch] = planar_out[ch][f];
        }
    }
    mid_frames as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_capture_bursts_leave_room_for_sinc_lookahead() {
        // Start near the end of a capture period, then receive two late
        // packets together with the third. The continuous clock keeps moving.
        let run = |target: usize| {
            let mut rs = AsyncSincResampler::new(2, 4096);
            let mut out = vec![vec![0.; 480]; 2];
            let input = vec![0.1; 8192];
            let predicted = target + 240;
            let raw = predicted - 420;
            let (pad, skip) = initial_alignment(raw as f64, Some(predicted as f64), target, 480);
            rs.push_interleaved_f32(&input, raw + pad);
            rs.align_start(skip, 480);
            let mut missing = 0;
            for k in 0..30 {
                if k > 0 && k % 3 == 0 {
                    rs.push_interleaved_f32(&input, 1440);
                }
                missing += 480 - rs.process_into(&mut out, 480);
            }
            missing
        };
        let target = pc_pair_target(1024., 48000) as usize;
        assert!(run(1024) > 0);
        assert_eq!(run(target), 0);
        assert_eq!(pc_pair_target(3000., 48000), 3000.);
    }

    #[test]
    fn seed_requires_matching_negotiated_format() {
        let fmt = "I32 48000Hz exclusive (480f)";
        let seed = ClockSeed::parse(&json!({"clock_seed":{"format":fmt,"ppm":18.125}})).unwrap();
        assert_eq!(seed.matching(fmt), Some(18.125));
        assert_eq!(seed.matching("I32 48000Hz exclusive (512f)"), None);
        assert!(ClockSeed::parse(&json!({"clock_seed":{"format":fmt,"ppm":500.}})).is_none());
    }

    #[test]
    fn startup_alignment_ignores_first_wake_and_scheduler_jitter() {
        // QPC ticks at 10 MHz. Two 10 ms output periods with different event
        // origins, and a 4 ms first-wake discrepancy. Use separate capture
        // phases so the integer packet edges differ between the outputs.
        let mut errors = [0.; 2];
        for (i, start) in [10_000_000u64, 10_037_000].into_iter().enumerate() {
            let mut cadence = StartupCadence::new(100_000.);
            let mut stamps = [0i64; PRIME_PERIODS + 1];
            stamps[0] = [-10_000, 30_000][i];
            stamps[1] = -5000;
            stamps[3] = 9000;
            stamps[5] = -800;
            stamps[9] = 500;
            stamps[10] = 750;
            for (event, jitter) in stamps.into_iter().enumerate() {
                let ideal = start + event as u64 * 100_000;
                let reading = cadence.observe(ideal.checked_add_signed(jitter).unwrap());
                if event < PRIME_PERIODS {
                    assert!(reading.is_none());
                    continue;
                }
                let (reference, shift) = reading.unwrap();
                assert_eq!(reference, ideal);
                assert_eq!(shift, -(stamps[0] as f64));
                let actual = 1264. + ((ideal - 11_000_000) as f64 * 48000. / 1e7);
                let predicted = actual + (reference as f64 - ideal as f64) * 48000. / 1e7;
                let (pad, skip) = initial_alignment(1264., Some(predicted), 1024, 480);
                let mut rs = AsyncSincResampler::new(2, 4096);
                rs.push_interleaved_f32(&vec![0.; 2 * (1264 + pad)], 1264 + pad);
                rs.align_start(skip, 480);
                errors[i] = actual + pad as f64 - rs.total_consumed_exact() - 1264.;
            }
        }
        assert!((errors[0] - errors[1]).abs() <= 1.);
    }

    #[test]
    fn startup_alignment_discards_prediction_after_a_missed_period() {
        let mut cadence = StartupCadence::new(100_000.);
        for event in 0..PRIME_PERIODS {
            assert!(cadence.observe(1_000_000 + event as u64 * 100_000).is_none());
        }
        assert_eq!(cadence.observe(2_100_000), Some((2_100_000, 100_000.)));
    }

    #[test]
    fn first_render_centers_both_packet_phases() {
        for phase in 0..480 {
            let fill = 960.0 + phase as f64 + 0.25;
            let (pad, skip) = initial_alignment(960., Some(fill), 1024, 480);
            assert!((fill + pad as f64 - skip as f64 - 240. - 1024.).abs() <= 0.5);
        }
        assert_eq!(initial_alignment(960., Some(1e9), 1024, 480), (304, 0));
    }

    #[test]
    fn spsc_ring_wraps_and_preserves_frame_order() {
        let ring = SpscRing::new(2, 64);
        assert_eq!(ring.len_frames(), 0);
        let mut src = Vec::new();
        for i in 0..5000 {
            src.push(i as f32);
            src.push(-(i as f32));
        }
        let mut dst = vec![0.0_f32; 256 * 2];
        let mut pushed = 0;
        let mut popped = 0;
        while popped < 5000 {
            if pushed < 5000 {
                let chunk = (5000 - pushed).min(311);
                pushed += ring.push(&src[pushed * 2..(pushed + chunk) * 2], chunk);
            }
            let got = ring.pop(&mut dst, 197);
            for k in 0..got {
                let idx = popped + k;
                assert_eq!(dst[k * 2], idx as f32);
                assert_eq!(dst[k * 2 + 1], -(idx as f32));
            }
            popped += got;
        }
        assert_eq!(ring.len_frames(), 0);
    }

    #[test]
    fn pack_samples_all_formats_clamp_and_count_clips() {
        let planar = vec![vec![0.0, 0.5, -1.0, 1.5], vec![-0.5, 1.0, -1.5, 0.25]];
        for fmt in [
            SampleFormat::F32,
            SampleFormat::I32,
            SampleFormat::I24In32,
            SampleFormat::I24Packed,
            SampleFormat::I16,
        ] {
            let clipped = AtomicU64::new(0);
            let mut rng = 0x1234_5678_9ABC_DEF0;
            let mut bytes = vec![0_u8; 4 * 2 * fmt.bytes_per_sample()];
            pack_samples(&planar, 4, &mut bytes, fmt, &clipped, &mut rng);
            // Exactly two out-of-range samples: +1.5 and -1.5
            assert_eq!(
                clipped.load(Ordering::Relaxed),
                2,
                "clip count failed for {fmt:?}"
            );
        }

        // Verify I24In32 left-justification bit layout on clean full-scale -1.0
        let full_neg = vec![vec![-1.0]];
        let clipped = AtomicU64::new(0);
        let mut rng = 1;
        let mut out = [0_u8; 4];
        pack_samples(&full_neg, 1, &mut out, SampleFormat::I24In32, &clipped, &mut rng);
        let v = i32::from_le_bytes(out);
        assert_eq!(v & 0xFF, 0, "I24In32 bottom 8 bits must be zero");
        assert!(
            v <= -2_147_483_000,
            "I24In32 -1.0 should sit near i32::MIN, got {v}"
        );
    }

    #[test]
    fn ring_resampler_conservation_identity_holds_across_drops_and_compaction() {
        let ring = SpscRing::new(2, 16384);
        let pkt = vec![0.25_f32; 480 * 2];
        let mut cap_total_pushed: u64 = 0;
        let mut cap_dropped: u64 = 0;

        // Push enough packets before playback starts to overflow ring (testing cap_dropped > 0!)
        for _ in 0..45 {
            let pushed = ring.push(&pkt, 480);
            cap_dropped += (480 - pushed) as u64;
            cap_total_pushed += 480;
        }
        assert!(
            cap_dropped > 0,
            "ring should have overflowed before playback startup"
        );

        // Startup re-center with drain_to + optional pad_frames
        let _ = ring.drain_to(1264);
        let ring_base_read = ring.read_pos() as u64;
        let pad_frames: u64 = 128;
        let mut ring_discarded: u64 = 0;

        let mut rs = AsyncSincResampler::new(2, 4096);
        rs.set_ratio(1.0 + 17.92e-6);
        let zeros = vec![0.0_f32; pad_frames as usize * 2];
        rs.push_interleaved_f32(&zeros, pad_frames as usize);

        let mut pop_buf = vec![0.0_f32; 4096 * 2];
        let mut out = vec![vec![0.0_f64; 480]; 2];

        // Run 250 callbacks (~2.5 s, triggering multiple resampler compactions + mid-stream drain_to)
        for iter in 0..250 {
            // Simulate capture pushing 1 packet (or a 30-packet OS sleep burst on iter 120)
            let bursts = if iter == 120 { 30 } else { 1 };
            for _ in 0..bursts {
                let pushed = ring.push(&pkt, 480);
                cap_dropped += (480 - pushed) as u64;
                cap_total_pushed += 480;
            }
            if ring.len_frames() > 8192 {
                ring_discarded += ring.drain_to(1264) as u64;
            }
            loop {
                let n = ring.pop(&mut pop_buf, 4096);
                if n == 0 {
                    break;
                }
                rs.push_interleaved_f32(&pop_buf, n);
            }

            let raw_total = (ring.len_frames() as f64) + rs.input_queued_exact();
            let conserved = (cap_total_pushed as f64)
                - (cap_dropped as f64)
                - (ring_base_read as f64)
                - (ring_discarded as f64)
                + (pad_frames as f64)
                - rs.total_consumed_exact();
            assert!(
                (conserved - raw_total).abs() < 1e-9,
                "iter {iter}: conservation law violated! conserved={conserved:.6} vs raw={raw_total:.6}"
            );

            let produced = rs.process_into(&mut out, 480);
            assert_eq!(produced, 480);
        }
        assert!(
            ring_discarded > 0,
            "mid-stream sleep drain should have exercised ring_discarded"
        );
    }

    #[test]
    fn inject_state_crossfades_plays_exact_samples_and_auto_releases() {
        // 2-channel live audio constant +1.0; inject 10 frames of -0.5 on ch0, +0.25 on ch1
        // with 4-frame fade-in/out and 4-frame silence hold.
        let mut samples = Vec::new();
        for _ in 0..10 {
            samples.push(-0.5_f32);
            samples.push(0.25_f32);
        }
        let mut state = InjectState::start(samples, 2, 10, 4, 4);
        let live = vec![1.0_f32; 8 * 2];
        let mut out = vec![0.0_f32; 8 * 2];

        // Block 1 (8 frames): frames 0..4 fade live -> injected, frames 4..8 are exact injected
        assert!(state.fill_block(&live, &mut out, 8, 2));
        // Frame 0: g = 0.0 -> live (1.0, 1.0)
        assert!((out[0] - 1.0).abs() < 1e-6 && (out[1] - 1.0).abs() < 1e-6);
        // Frame 2: g = 0.5 -> 0.5*1.0 + 0.5*(-0.5) = 0.25, 0.5*1.0 + 0.5*0.25 = 0.625
        assert!((out[4] - 0.25).abs() < 1e-6 && (out[5] - 0.625).abs() < 1e-6);
        // Frame 4..7: exact injected (-0.5, 0.25)
        for f in 4..8 {
            assert!((out[f * 2] - (-0.5)).abs() < 1e-6);
            assert!((out[f * 2 + 1] - 0.25).abs() < 1e-6);
        }

        // Block 2 (6 frames): frames 0..2 finish injected (pos 8..10), frames 2..6 silence hold (pos 10..14) -> triggers FadeOut!
        assert!(state.fill_block(&live[..12], &mut out[..12], 6, 2));
        assert!((out[0] - (-0.5)).abs() < 1e-6 && (out[1] - 0.25).abs() < 1e-6);
        assert!((out[2] - (-0.5)).abs() < 1e-6 && (out[3] - 0.25).abs() < 1e-6);
        for f in 2..6 {
            assert_eq!(out[f * 2], 0.0);
            assert_eq!(out[f * 2 + 1], 0.0);
        }

        // Block 3 (4 frames): FadeOut smoothly ramps 0 -> live and finishes (returns false)
        assert!(!state.fill_block(&live[..8], &mut out[..8], 4, 2));
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[4] - 0.5).abs() < 1e-6);
        assert!((out[6] - 0.75).abs() < 1e-6);

        // Explicit clear path
        let mut st2 = InjectState::start(vec![0.5; 20], 2, 10, 4, 100);
        st2.request_clear(4);
        assert!(!st2.fill_block(&live[..8], &mut out[..8], 4, 2));
    }
}
