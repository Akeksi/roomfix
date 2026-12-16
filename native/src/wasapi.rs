//! Native Windows WASAPI audio I/O for RoomFix measurements and verification sweeps.
//!
//! Uses direct Win32 COM bindings (zero extra crates, keeping `Cargo.lock` minimal):
//! - Passive, read-only active endpoint enumeration (`wasapi_list_devices_v1`).
//! - Event-driven shared-mode WASAPI playback + capture (`wasapi_playrec_v1`) with:
//!   * MMCSS `"Pro Audio"` + `AVRT_PRIORITY_CRITICAL` thread scheduling on dedicated
//!     render and capture threads (no Python GIL in the audio path).
//!   * `AUDCLNT_STREAMOPTIONS_RAW` to bypass Windows audio enhancements / mic noise gates.
//!   * Explicit hardware/OS discontinuity tracking (`AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY`
//!     and `pu64DevicePosition` frame-skip detection) plus render underflow counters.
//!   * Immediate atomic cancellation (<10 ms silence mute and clean stream teardown).

use std::sync::atomic::AtomicU32;

/// Normalize Windows audio endpoint names across replug / HDMI EDID renumbering
/// (strips leading `"N - "` and inline `"(N- "` tags identically to `supervisor._plain`).
pub(crate) fn plain_device_name(name: &str) -> String {
    let mut s = name.trim();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0 {
        let mut j = i;
        while j < bytes.len() && bytes[j] == b' ' {
            j += 1;
        }
        if j < bytes.len() && bytes[j] == b'-' {
            j += 1;
            while j < bytes.len() && bytes[j] == b' ' {
                j += 1;
            }
            s = &s[j..];
        }
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.char_indices().peekable();
    while let Some((_, ch)) = chars.next() {
        out.push(ch);
        if ch == '(' {
            let rest_start = chars.peek().map(|&(idx, _)| idx).unwrap_or(s.len());
            let rest = &s[rest_start..];
            let mut k = 0;
            let rb = rest.as_bytes();
            while k < rb.len() && rb[k].is_ascii_digit() {
                k += 1;
            }
            if k > 0 {
                let tail = rest[k..].trim_start_matches(' ');
                if let Some(after_dash) = tail.strip_prefix('-').or_else(|| tail.strip_prefix('\u{2013}')) {
                    let skip_tail = after_dash.trim_start_matches(' ');
                    let consumed = rest.len() - skip_tail.len();
                    let target = rest_start + consumed;
                    while let Some(&(idx, _)) = chars.peek() {
                        if idx < target {
                            chars.next();
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Outcome and hardware counters returned by `wasapi_playrec_v1`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct WasapiPlayRecResult {
    /// 0 = Ok, 1 = Cancelled, 2 = Glitch/Discontinuity, 3 = Timeout, <0 = Error.
    pub status: i32,
    /// Last Win32 / COM HRESULT if `status < 0`, else 0.
    pub hresult: i32,
    pub frames_recorded: u32,
    pub frames_played: u32,
    /// Mid-stream `AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY` events (packet 0 ignored).
    pub in_discontinuities: u32,
    /// Mid-stream `pu64DevicePosition` forward frame skips (>= 16 frames).
    pub in_pos_skips: u32,
    /// Total frames estimated skipped across `in_pos_skips`.
    pub in_dropped_frames: u32,
    /// Packets flagged `AUDCLNT_BUFFERFLAGS_SILENT`.
    pub in_silent_packets: u32,
    /// Render buffer padding == 0 observations while playback was still active.
    pub out_underflows: u32,
    /// 1 if `AUDCLNT_STREAMOPTIONS_RAW` succeeded on capture.
    pub in_raw_mode: u32,
    /// 1 if `AUDCLNT_STREAMOPTIONS_RAW` succeeded on render.
    pub out_raw_mode: u32,
    /// Bit 0: capture MMCSS `"Pro Audio"` ok; Bit 1: render MMCSS `"Pro Audio"` ok.
    pub mmcss_ok: u32,
    pub in_buf_frames: u32,
    pub out_buf_frames: u32,
    pub in_first_qpc: u64,
    pub out_start_qpc: u64,
}

const AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY: u32 = 0x1;
const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl Guid {
    pub const fn new(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Self {
        Self {
            data1: d1,
            data2: d2,
            data3: d3,
            data4: d4,
        }
    }
}

#[repr(C, packed)]
#[derive(Copy, Clone)]
pub(crate) struct WaveFormatEx {
    pub format_tag: u16,
    pub channels: u16,
    pub samples_per_sec: u32,
    pub avg_bytes_per_sec: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    pub cb_size: u16,
}

#[repr(C, packed)]
#[derive(Copy, Clone)]
pub(crate) struct WaveFormatExtensible {
    pub format: WaveFormatEx,
    pub valid_bits_per_sample: u16,
    pub channel_mask: u32,
    pub sub_format: Guid,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct AudioClientProperties {
    pub cb_size: u32,
    pub is_offload: i32,
    pub category: u32,
    pub options: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct PropVariant {
    pub vt: u16,
    pub reserved1: u16,
    pub reserved2: u16,
    pub reserved3: u16,
    pub ptr: *mut u16,
    pub pad: u64,
}

const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid::new(
    0x0000_0003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

pub(crate) fn default_channel_mask(channels: u16) -> u32 {
    match channels {
        1 => 0x0004, // FC
        2 => 0x0003, // FL | FR
        4 => 0x0033, // FL | FR | BL | BR
        6 => 0x003F, // 5.1
        8 => 0x063F, // 7.1
        _ => 0,
    }
}

pub(crate) fn build_float_extensible_format(
    sample_rate: u32,
    channels: u16,
    channel_mask: u32,
) -> WaveFormatExtensible {
    let block_align = channels.saturating_mul(4);
    let avg_bytes_per_sec = sample_rate.saturating_mul(u32::from(block_align));
    WaveFormatExtensible {
        format: WaveFormatEx {
            format_tag: WAVE_FORMAT_EXTENSIBLE,
            channels,
            samples_per_sec: sample_rate,
            avg_bytes_per_sec,
            block_align,
            bits_per_sample: 32,
            cb_size: 22,
        },
        valid_bits_per_sample: 32,
        channel_mask,
        sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    }
}

/// Copy `frames` from interleaved `src` (`src_ch` channels) into interleaved `dst` (`dst_ch` channels),
/// zero-padding any destination channels >= `src_ch`.
pub(crate) fn mix_render_chunk(
    src: &[f32],
    src_ch: usize,
    dst: &mut [f32],
    dst_ch: usize,
    frames: usize,
) {
    if frames == 0 || dst_ch == 0 {
        return;
    }
    if src_ch == dst_ch {
        let count = frames * dst_ch;
        dst[..count].copy_from_slice(&src[..count]);
        return;
    }
    let copy_ch = src_ch.min(dst_ch);
    for f in 0..frames {
        let s_off = f * src_ch;
        let d_off = f * dst_ch;
        dst[d_off..d_off + copy_ch].copy_from_slice(&src[s_off..s_off + copy_ch]);
        dst[d_off + copy_ch..d_off + dst_ch].fill(0.0);
    }
}

/// Extract mono channel `in_ch` from interleaved `src` (`src_ch` channels) into `dst`.
/// When `silent` is true, writes digital silence without dereferencing `src`.
pub(crate) fn extract_capture_channel(
    src: &[f32],
    src_ch: usize,
    in_ch: usize,
    dst: &mut [f32],
    frames: usize,
    silent: bool,
) {
    let n = frames.min(dst.len());
    if silent || src_ch == 0 || in_ch >= src_ch {
        dst[..n].fill(0.0);
        return;
    }
    for (f, out) in dst[..n].iter_mut().enumerate() {
        *out = src[f * src_ch + in_ch];
    }
}

/// Tracks WASAPI capture packets for discontinuities, silent packets, and device-position skips.
#[derive(Default, Debug)]
pub(crate) struct PacketTracker {
    pub sample_rate: u32,
    pub packet_idx: u64,
    pub expected_dev_pos: Option<u64>,
    pub discontinuities: u32,
    pub pos_skips: u32,
    pub dropped_frames: u32,
    pub silent_packets: u32,
    pub first_qpc: u64,
}

impl PacketTracker {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            ..Self::default()
        }
    }

    pub fn observe(&mut self, frames: u32, flags: u32, dev_pos: u64, qpc_pos: u64) {
        if frames == 0 {
            return;
        }
        if self.packet_idx == 0 && qpc_pos > 0 {
            self.first_qpc = qpc_pos;
        }
        if (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 {
            self.silent_packets = self.silent_packets.saturating_add(1);
        }
        // Windows WASAPI may flag DATA_DISCONTINUITY on the very first packet after Start();
        // only count discontinuities once streaming is underway.
        if self.packet_idx > 0 && (flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) != 0 {
            self.discontinuities = self.discontinuities.saturating_add(1);
        }
        if dev_pos > 0 {
            if let Some(expected) = self.expected_dev_pos {
                if self.packet_idx > 0 && dev_pos > expected {
                    let delta = dev_pos - expected;
                    // Ignore tiny <=15-frame rounding jitter and bogus >2s driver counter resets
                    let max_sane = u64::from(self.sample_rate.max(48_000)).saturating_mul(2);
                    if (16..=max_sane).contains(&delta) {
                        self.pos_skips = self.pos_skips.saturating_add(1);
                        self.dropped_frames =
                            self.dropped_frames.saturating_add(delta.min(u64::from(u32::MAX)) as u32);
                    }
                }
            }
            self.expected_dev_pos = Some(dev_pos.saturating_add(u64::from(frames)));
        }
        self.packet_idx = self.packet_idx.saturating_add(1);
    }

    pub fn has_glitch(&self) -> bool {
        self.discontinuities > 0 || self.pos_skips > 0
    }
}

#[cfg(windows)]
mod win {
    use super::*;
    use serde_json::json;
    use std::ffi::c_void;
    use std::ptr::{self, NonNull};
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    type Hresult = i32;
    type Handle = *mut c_void;

    const S_OK: Hresult = 0;
    const S_FALSE: Hresult = 1;
    const RPC_E_CHANGED_MODE: Hresult = -2_147_417_850; // 0x80010106
    const COINIT_MULTITHREADED: u32 = 0x0;
    const CLSCTX_ALL: u32 = 23;
    const STGM_READ: u32 = 0x0;
    const VT_LPWSTR: u16 = 31;

    const E_RENDER: u32 = 0;
    const E_CAPTURE: u32 = 1;
    const E_MULTIMEDIA: u32 = 1;
    const DEVICE_STATE_ACTIVE: u32 = 0x1;

    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
    const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
    const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
    const AUDCLNT_STREAMOPTIONS_RAW: u32 = 0x1;
    const AUDIO_CATEGORY_OTHER: u32 = 0;

    const AVRT_PRIORITY_CRITICAL: i32 = 2;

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
        fn CoTaskMemFree(pv: *mut c_void);
        fn PropVariantClear(pvar: *mut PropVariant) -> Hresult;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateEventW(
            attrs: *mut c_void,
            manual_reset: i32,
            initial_state: i32,
            name: *const u16,
        ) -> Handle;
        fn SetEvent(handle: Handle) -> i32;
        fn WaitForSingleObject(handle: Handle, millis: u32) -> u32;
        fn CloseHandle(handle: Handle) -> i32;
        fn QueryPerformanceCounter(out: *mut i64) -> i32;
    }

    #[link(name = "avrt")]
    extern "system" {
        fn AvSetMmThreadCharacteristicsW(task_name: *const u16, task_index: *mut u32) -> Handle;
        fn AvSetMmThreadPriority(avrt_handle: Handle, priority: i32) -> i32;
        fn AvRevertMmThreadCharacteristics(avrt_handle: Handle) -> i32;
    }

    // ---- COM VTables (verified directly against MinGW-w64 mmdeviceapi.h / audioclient.h / propsys.h) ----

    #[repr(C)]
    struct IUnknownVtbl {
        query_interface: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Hresult,
        add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    #[repr(C)]
    struct IMMDeviceEnumeratorVtbl {
        base: IUnknownVtbl,
        enum_audio_endpoints:
            unsafe extern "system" fn(*mut IMMDeviceEnumerator, u32, u32, *mut *mut IMMDeviceCollection) -> Hresult,
        get_default_audio_endpoint:
            unsafe extern "system" fn(*mut IMMDeviceEnumerator, u32, u32, *mut *mut IMMDevice) -> Hresult,
        get_device: unsafe extern "system" fn(*mut IMMDeviceEnumerator, *const u16, *mut *mut IMMDevice) -> Hresult,
        _reg: *const c_void,
        _unreg: *const c_void,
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
        activate:
            unsafe extern "system" fn(*mut IMMDevice, *const Guid, u32, *mut PropVariant, *mut *mut c_void) -> Hresult,
        open_property_store: unsafe extern "system" fn(*mut IMMDevice, u32, *mut *mut IPropertyStore) -> Hresult,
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
        get_value: unsafe extern "system" fn(*mut IPropertyStore, *const PropertyKey, *mut PropVariant) -> Hresult,
        _set: *const c_void,
        _commit: *const c_void,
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
        is_format_supported:
            unsafe extern "system" fn(*mut IAudioClient, u32, *const WaveFormatEx, *mut *mut WaveFormatEx) -> Hresult,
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

    // ---- RAII Guards ----

    struct ComPtr<T>(NonNull<T>);
    impl<T> ComPtr<T> {
        unsafe fn from_raw(ptr: *mut T) -> Option<Self> {
            NonNull::new(ptr).map(Self)
        }
        fn as_ptr(&self) -> *mut T {
            self.0.as_ptr()
        }
    }
    impl<T> Drop for ComPtr<T> {
        fn drop(&mut self) {
            unsafe {
                let raw = self.0.as_ptr() as *mut *const IUnknownVtbl;
                let vtbl = *raw;
                ((*vtbl).release)(self.0.as_ptr() as *mut c_void);
            }
        }
    }

    /// Wrapper permitting MTA COM pointers to cross into scoped MTA worker threads.
    struct SendPtr<T>(*mut T);
    impl<T> Copy for SendPtr<T> {}
    impl<T> Clone for SendPtr<T> {
        fn clone(&self) -> Self {
            *self
        }
    }
    impl<T> SendPtr<T> {
        #[inline]
        fn get(self) -> *mut T {
            self.0
        }
    }
    unsafe impl<T> Send for SendPtr<T> {}
    unsafe impl<T> Sync for SendPtr<T> {}

    struct CoInitGuard(bool);
    impl CoInitGuard {
        fn init_mta() -> Result<Self, Hresult> {
            let hr = unsafe { CoInitializeEx(ptr::null_mut(), COINIT_MULTITHREADED) };
            if hr == S_OK || hr == S_FALSE {
                Ok(Self(true))
            } else {
                Err(hr)
            }
        }
    }
    impl Drop for CoInitGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    struct HandleGuard(Handle);
    impl HandleGuard {
        fn new_auto_event() -> Option<Self> {
            let h = unsafe { CreateEventW(ptr::null_mut(), 0, 0, ptr::null()) };
            if h.is_null() { None } else { Some(Self(h)) }
        }
        fn raw(&self) -> Handle {
            self.0
        }
    }
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    struct CoTaskMemGuard<T>(*mut T);
    impl<T> Drop for CoTaskMemGuard<T> {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CoTaskMemFree(self.0 as *mut c_void) };
            }
        }
    }

    struct MmcssGuard(Handle);
    impl MmcssGuard {
        fn enter_pro_audio() -> Self {
            let name: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
            let mut task_idx: u32 = 0;
            let h = unsafe { AvSetMmThreadCharacteristicsW(name.as_ptr(), &mut task_idx) };
            if !h.is_null() {
                unsafe {
                    let _ = AvSetMmThreadPriority(h, AVRT_PRIORITY_CRITICAL);
                }
            }
            Self(h)
        }
        fn is_active(&self) -> bool {
            !self.0.is_null()
        }
    }
    impl Drop for MmcssGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = AvRevertMmThreadCharacteristics(self.0);
                }
            }
        }
    }

    fn qpc_now() -> u64 {
        let mut v: i64 = 0;
        unsafe {
            let _ = QueryPerformanceCounter(&mut v);
        }
        v.max(0) as u64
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

    fn create_enumerator() -> Result<ComPtr<IMMDeviceEnumerator>, Hresult> {
        let mut raw: *mut c_void = ptr::null_mut();
        let hr = unsafe {
            CoCreateInstance(
                &CLSID_MMDEVICE_ENUMERATOR,
                ptr::null_mut(),
                CLSCTX_ALL,
                &IID_IMMDEVICE_ENUMERATOR,
                &mut raw,
            )
        };
        if hr < 0 {
            return Err(hr);
        }
        unsafe { ComPtr::from_raw(raw as *mut IMMDeviceEnumerator) }.ok_or(-1)
    }

    fn device_id(dev: &ComPtr<IMMDevice>) -> Option<String> {
        let mut wid: *mut u16 = ptr::null_mut();
        let hr = unsafe { ((*(*dev.as_ptr()).vtbl).get_id)(dev.as_ptr(), &mut wid) };
        if hr < 0 || wid.is_null() {
            return None;
        }
        let _guard = CoTaskMemGuard(wid);
        Some(unsafe { wstr_to_string(wid) })
    }

    fn device_friendly_name(dev: &ComPtr<IMMDevice>) -> Option<String> {
        let mut raw_store: *mut IPropertyStore = ptr::null_mut();
        let hr = unsafe {
            ((*(*dev.as_ptr()).vtbl).open_property_store)(dev.as_ptr(), STGM_READ, &mut raw_store)
        };
        if hr < 0 {
            return None;
        }
        let store = unsafe { ComPtr::from_raw(raw_store) }?;
        let mut pv = PropVariant {
            vt: 0,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            ptr: ptr::null_mut(),
            pad: 0,
        };
        let hr = unsafe {
            ((*(*store.as_ptr()).vtbl).get_value)(store.as_ptr(), &PKEY_DEVICE_FRIENDLY_NAME, &mut pv)
        };
        let result = if hr >= 0 && pv.vt == VT_LPWSTR && !pv.ptr.is_null() {
            Some(unsafe { wstr_to_string(pv.ptr) })
        } else {
            None
        };
        unsafe {
            let _ = PropVariantClear(&mut pv);
        }
        result
    }

    fn device_mix_info(dev: &ComPtr<IMMDevice>) -> Option<(u16, u32, u32)> {
        let mut raw_client: *mut c_void = ptr::null_mut();
        let hr = unsafe {
            ((*(*dev.as_ptr()).vtbl).activate)(
                dev.as_ptr(),
                &IID_IAUDIO_CLIENT,
                CLSCTX_ALL,
                ptr::null_mut(),
                &mut raw_client,
            )
        };
        if hr < 0 {
            return None;
        }
        let client = unsafe { ComPtr::from_raw(raw_client as *mut IAudioClient) }?;
        let mut mix: *mut WaveFormatEx = ptr::null_mut();
        let hr = unsafe { ((*(*client.as_ptr()).vtbl).get_mix_format)(client.as_ptr(), &mut mix) };
        if hr < 0 || mix.is_null() {
            return None;
        }
        let _guard = CoTaskMemGuard(mix);
        let fmt = unsafe { ptr::read_unaligned(mix) };
        let mask = if fmt.format_tag == WAVE_FORMAT_EXTENSIBLE && fmt.cb_size >= 22 {
            let ext = unsafe { ptr::read_unaligned(mix as *const WaveFormatExtensible) };
            ext.channel_mask
        } else {
            default_channel_mask(fmt.channels)
        };
        Some((fmt.channels, fmt.samples_per_sec, mask))
    }

    fn enum_flow(enumerator: &ComPtr<IMMDeviceEnumerator>, flow: u32) -> Vec<serde_json::Value> {
        let default_id = {
            let mut raw_def: *mut IMMDevice = ptr::null_mut();
            let hr = unsafe {
                ((*(*enumerator.as_ptr()).vtbl).get_default_audio_endpoint)(
                    enumerator.as_ptr(),
                    flow,
                    E_MULTIMEDIA,
                    &mut raw_def,
                )
            };
            if hr >= 0 {
                unsafe { ComPtr::from_raw(raw_def) }.and_then(|d| device_id(&d))
            } else {
                None
            }
        };

        let mut raw_coll: *mut IMMDeviceCollection = ptr::null_mut();
        let hr = unsafe {
            ((*(*enumerator.as_ptr()).vtbl).enum_audio_endpoints)(
                enumerator.as_ptr(),
                flow,
                DEVICE_STATE_ACTIVE,
                &mut raw_coll,
            )
        };
        if hr < 0 {
            return Vec::new();
        }
        let Some(coll) = (unsafe { ComPtr::from_raw(raw_coll) }) else {
            return Vec::new();
        };
        let mut count: u32 = 0;
        if unsafe { ((*(*coll.as_ptr()).vtbl).get_count)(coll.as_ptr(), &mut count) } < 0 {
            return Vec::new();
        }

        let mut out = Vec::new();
        let mut seen = Vec::<String>::new();
        for i in 0..count {
            let mut raw_dev: *mut IMMDevice = ptr::null_mut();
            if unsafe { ((*(*coll.as_ptr()).vtbl).item)(coll.as_ptr(), i, &mut raw_dev) } < 0 {
                continue;
            }
            let Some(dev) = (unsafe { ComPtr::from_raw(raw_dev) }) else {
                continue;
            };
            let Some(name) = device_friendly_name(&dev) else {
                continue;
            };
            if name.is_empty() || seen.iter().any(|s| s == &name) {
                continue;
            }
            let Some((channels, samplerate, _)) = device_mix_info(&dev) else {
                continue;
            };
            if channels == 0 {
                continue;
            }
            let id = device_id(&dev).unwrap_or_default();
            let is_default = default_id.as_deref() == Some(id.as_str()) && !id.is_empty();
            seen.push(name.clone());
            out.push(json!({
                "name": name,
                "id": id,
                "channels": channels,
                "samplerate": samplerate,
                "default": is_default,
            }));
        }
        out
    }

    fn run_in_mta<T: Send + 'static, F: FnOnce() -> T + Send + 'static>(f: F) -> T {
        match CoInitGuard::init_mta() {
            Ok(_guard) => f(),
            Err(RPC_E_CHANGED_MODE) => std::thread::spawn(move || {
                let _guard = CoInitGuard::init_mta();
                f()
            })
            .join()
            .expect("MTA worker thread panicked"),
            Err(_) => f(),
        }
    }

    pub fn list_devices_json() -> Result<String, i32> {
        run_in_mta(|| {
            let enumerator = create_enumerator()?;
            let inputs = enum_flow(&enumerator, E_CAPTURE);
            let outputs = enum_flow(&enumerator, E_RENDER);
            serde_json::to_string(&json!({ "inputs": inputs, "outputs": outputs })).map_err(|_| -2)
        })
    }

    fn find_endpoint(
        enumerator: &ComPtr<IMMDeviceEnumerator>,
        flow: u32,
        target: &str,
    ) -> Result<ComPtr<IMMDevice>, Hresult> {
        // First try direct GetDevice by endpoint ID (e.g. "{0.0.0.00000000}.{...}")
        if target.starts_with('{') {
            let wid: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
            let mut raw_dev: *mut IMMDevice = ptr::null_mut();
            let hr = unsafe {
                ((*(*enumerator.as_ptr()).vtbl).get_device)(enumerator.as_ptr(), wid.as_ptr(), &mut raw_dev)
            };
            if hr >= 0 {
                if let Some(dev) = unsafe { ComPtr::from_raw(raw_dev) } {
                    let mut st: u32 = 0;
                    if unsafe { ((*(*dev.as_ptr()).vtbl).get_state)(dev.as_ptr(), &mut st) } >= 0
                        && st == DEVICE_STATE_ACTIVE
                    {
                        return Ok(dev);
                    }
                }
            }
        }
        // Fallback: match active endpoint by exact friendly name
        let mut raw_coll: *mut IMMDeviceCollection = ptr::null_mut();
        let hr = unsafe {
            ((*(*enumerator.as_ptr()).vtbl).enum_audio_endpoints)(
                enumerator.as_ptr(),
                flow,
                DEVICE_STATE_ACTIVE,
                &mut raw_coll,
            )
        };
        if hr < 0 {
            return Err(hr);
        }
        let coll = unsafe { ComPtr::from_raw(raw_coll) }.ok_or(-1)?;
        let mut count: u32 = 0;
        let hr = unsafe { ((*(*coll.as_ptr()).vtbl).get_count)(coll.as_ptr(), &mut count) };
        if hr < 0 {
            return Err(hr);
        }
        let want_plain = crate::wasapi::plain_device_name(target);
        let mut plain_match: Option<ComPtr<IMMDevice>> = None;
        for i in 0..count {
            let mut raw_dev: *mut IMMDevice = ptr::null_mut();
            if unsafe { ((*(*coll.as_ptr()).vtbl).item)(coll.as_ptr(), i, &mut raw_dev) } < 0 {
                continue;
            }
            let Some(dev) = (unsafe { ComPtr::from_raw(raw_dev) }) else {
                continue;
            };
            if let Some(fname) = device_friendly_name(&dev) {
                if fname == target {
                    return Ok(dev);
                }
                if plain_match.is_none() && crate::wasapi::plain_device_name(&fname) == want_plain {
                    plain_match = Some(dev);
                }
            }
        }
        if let Some(dev) = plain_match {
            return Ok(dev);
        }
        Err(-2_147_023_728) // HRESULT_FROM_WIN32(ERROR_NOT_FOUND)
    }

    struct OpenedClient {
        client: ComPtr<IAudioClient>,
        channels: u16,
        buf_frames: u32,
        raw_mode: bool,
        event: HandleGuard,
    }

    fn open_shared_client(dev: &ComPtr<IMMDevice>, sample_rate: u32) -> Result<OpenedClient, Hresult> {
        let mut raw_mode = false;
        let client: ComPtr<IAudioClient> = {
            let mut raw2: *mut c_void = ptr::null_mut();
            let hr2 = unsafe {
                ((*(*dev.as_ptr()).vtbl).activate)(
                    dev.as_ptr(),
                    &IID_IAUDIO_CLIENT2,
                    CLSCTX_ALL,
                    ptr::null_mut(),
                    &mut raw2,
                )
            };
            if hr2 >= 0 && !raw2.is_null() {
                let c2 = raw2 as *mut IAudioClient2;
                let props = AudioClientProperties {
                    cb_size: std::mem::size_of::<AudioClientProperties>() as u32,
                    is_offload: 0,
                    category: AUDIO_CATEGORY_OTHER,
                    options: AUDCLNT_STREAMOPTIONS_RAW,
                };
                let phr = unsafe { ((*(*c2).vtbl).set_client_properties)(c2, &props) };
                if phr >= 0 {
                    raw_mode = true;
                }
                // IAudioClient2 inherits directly from IAudioClient (identical leading vtable)
                unsafe { ComPtr::from_raw(raw2 as *mut IAudioClient) }.ok_or(-1)?
            } else {
                let mut raw1: *mut c_void = ptr::null_mut();
                let hr1 = unsafe {
                    ((*(*dev.as_ptr()).vtbl).activate)(
                        dev.as_ptr(),
                        &IID_IAUDIO_CLIENT,
                        CLSCTX_ALL,
                        ptr::null_mut(),
                        &mut raw1,
                    )
                };
                if hr1 < 0 {
                    return Err(hr1);
                }
                unsafe { ComPtr::from_raw(raw1 as *mut IAudioClient) }.ok_or(-1)?
            }
        };

        let mut mix: *mut WaveFormatEx = ptr::null_mut();
        let hr = unsafe { ((*(*client.as_ptr()).vtbl).get_mix_format)(client.as_ptr(), &mut mix) };
        if hr < 0 || mix.is_null() {
            return Err(hr);
        }
        let _mix_guard = CoTaskMemGuard(mix);
        let mfmt = unsafe { ptr::read_unaligned(mix) };
        let mask = if mfmt.format_tag == WAVE_FORMAT_EXTENSIBLE && mfmt.cb_size >= 22 {
            let ext = unsafe { ptr::read_unaligned(mix as *const WaveFormatExtensible) };
            ext.channel_mask
        } else {
            default_channel_mask(mfmt.channels)
        };
        let req = build_float_extensible_format(sample_rate, mfmt.channels, mask);

        let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
            | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        // Request a generous 50 ms shared-mode buffer (5x the 10 ms Windows engine quantum)
        // for resilience against OS scheduling jitter; fall back to engine default (0) if rejected.
        let mut hr = unsafe {
            ((*(*client.as_ptr()).vtbl).initialize)(
                client.as_ptr(),
                AUDCLNT_SHAREMODE_SHARED,
                flags,
                500_000,
                0,
                &req.format as *const WaveFormatEx,
                ptr::null(),
            )
        };
        if hr < 0 {
            hr = unsafe {
                ((*(*client.as_ptr()).vtbl).initialize)(
                    client.as_ptr(),
                    AUDCLNT_SHAREMODE_SHARED,
                    flags,
                    0,
                    0,
                    &req.format as *const WaveFormatEx,
                    ptr::null(),
                )
            };
        }
        if hr < 0 {
            return Err(hr);
        }

        let event = HandleGuard::new_auto_event().ok_or(-1)?;
        let hr = unsafe { ((*(*client.as_ptr()).vtbl).set_event_handle)(client.as_ptr(), event.raw()) };
        if hr < 0 {
            return Err(hr);
        }

        let mut buf_frames: u32 = 0;
        let hr = unsafe { ((*(*client.as_ptr()).vtbl).get_buffer_size)(client.as_ptr(), &mut buf_frames) };
        if hr < 0 || buf_frames == 0 {
            return Err(if hr < 0 { hr } else { -1 });
        }

        Ok(OpenedClient {
            client,
            channels: mfmt.channels,
            buf_frames,
            raw_mode,
            event,
        })
    }

    fn is_cancelled(cancel_flag: *const AtomicU32) -> bool {
        if cancel_flag.is_null() {
            return false;
        }
        unsafe { (*cancel_flag).load(Ordering::Acquire) != 0 }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn playrec_impl(
        out_dev_name: &str,
        in_dev_name: &str,
        sample_rate: u32,
        out_channels: u32,
        in_channel: u32,
        play: &[f32],
        play_frames: u32,
        rec: &mut [f32],
        rec_frames: u32,
        cancel_flag: *const AtomicU32,
        timeout_ms: u32,
    ) -> WasapiPlayRecResult {
        let mut res = WasapiPlayRecResult::default();
        if sample_rate == 0 || out_channels == 0 || rec_frames == 0 {
            res.status = -1;
            return res;
        }
        if play.len() < (play_frames as usize).saturating_mul(out_channels as usize)
            || rec.len() < rec_frames as usize
        {
            res.status = -2;
            return res;
        }

        // Ensure a clean MTA apartment even if caller's thread is STA
        let co_guard = match CoInitGuard::init_mta() {
            Ok(g) => Some(g),
            Err(RPC_E_CHANGED_MODE) => {
                // Delegate entire execution onto a fresh MTA thread using scoped borrows
                let cancel_addr = cancel_flag as usize;
                return std::thread::scope(|s| {
                    s.spawn(|| {
                        playrec_impl(
                            out_dev_name,
                            in_dev_name,
                            sample_rate,
                            out_channels,
                            in_channel,
                            play,
                            play_frames,
                            rec,
                            rec_frames,
                            cancel_addr as *const AtomicU32,
                            timeout_ms,
                        )
                    })
                    .join()
                    .unwrap_or(WasapiPlayRecResult {
                        status: -99,
                        ..Default::default()
                    })
                });
            }
            Err(hr) => {
                res.status = -10;
                res.hresult = hr;
                return res;
            }
        };
        let _co_guard = co_guard;

        let enumerator = match create_enumerator() {
            Ok(e) => e,
            Err(hr) => {
                res.status = -11;
                res.hresult = hr;
                return res;
            }
        };
        let out_dev = match find_endpoint(&enumerator, E_RENDER, out_dev_name) {
            Ok(d) => d,
            Err(hr) => {
                res.status = -12;
                res.hresult = hr;
                return res;
            }
        };
        let in_dev = match find_endpoint(&enumerator, E_CAPTURE, in_dev_name) {
            Ok(d) => d,
            Err(hr) => {
                res.status = -13;
                res.hresult = hr;
                return res;
            }
        };

        let out_opened = match open_shared_client(&out_dev, sample_rate) {
            Ok(c) => c,
            Err(hr) => {
                res.status = -14;
                res.hresult = hr;
                return res;
            }
        };
        let in_opened = match open_shared_client(&in_dev, sample_rate) {
            Ok(c) => c,
            Err(hr) => {
                res.status = -15;
                res.hresult = hr;
                return res;
            }
        };

        if out_channels > u32::from(out_opened.channels) || in_channel >= u32::from(in_opened.channels) {
            res.status = -16;
            return res;
        }
        res.out_raw_mode = u32::from(out_opened.raw_mode);
        res.in_raw_mode = u32::from(in_opened.raw_mode);
        res.out_buf_frames = out_opened.buf_frames;
        res.in_buf_frames = in_opened.buf_frames;

        let mut raw_render: *mut c_void = ptr::null_mut();
        let hr = unsafe {
            ((*(*out_opened.client.as_ptr()).vtbl).get_service)(
                out_opened.client.as_ptr(),
                &IID_IAUDIO_RENDER_CLIENT,
                &mut raw_render,
            )
        };
        if hr < 0 {
            res.status = -17;
            res.hresult = hr;
            return res;
        }
        let Some(render_client) = (unsafe { ComPtr::from_raw(raw_render as *mut IAudioRenderClient) }) else {
            res.status = -17;
            return res;
        };

        let mut raw_capture: *mut c_void = ptr::null_mut();
        let hr = unsafe {
            ((*(*in_opened.client.as_ptr()).vtbl).get_service)(
                in_opened.client.as_ptr(),
                &IID_IAUDIO_CAPTURE_CLIENT,
                &mut raw_capture,
            )
        };
        if hr < 0 {
            res.status = -18;
            res.hresult = hr;
            return res;
        }
        let Some(capture_client) = (unsafe { ComPtr::from_raw(raw_capture as *mut IAudioCaptureClient) }) else {
            res.status = -18;
            return res;
        };

        // Pre-fill render buffer before Start() to eliminate startup underflows
        let dst_ch = usize::from(out_opened.channels);
        let src_ch = out_channels as usize;
        let mut initial_played: u32 = 0;
        {
            let mut dst_ptr: *mut u8 = ptr::null_mut();
            let hr = unsafe {
                ((*(*render_client.as_ptr()).vtbl).get_buffer)(
                    render_client.as_ptr(),
                    out_opened.buf_frames,
                    &mut dst_ptr,
                )
            };
            if hr < 0 || dst_ptr.is_null() {
                res.status = -19;
                res.hresult = hr;
                return res;
            }
            let total_f32 = (out_opened.buf_frames as usize) * dst_ch;
            let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut f32, total_f32) };
            let n = out_opened.buf_frames.min(play_frames);
            if n > 0 && !is_cancelled(cancel_flag) {
                mix_render_chunk(play, src_ch, dst_slice, dst_ch, n as usize);
                dst_slice[(n as usize) * dst_ch..].fill(0.0);
                initial_played = n;
                let hr = unsafe {
                    ((*(*render_client.as_ptr()).vtbl).release_buffer)(
                        render_client.as_ptr(),
                        out_opened.buf_frames,
                        0,
                    )
                };
                if hr < 0 {
                    res.status = -20;
                    res.hresult = hr;
                    return res;
                }
            } else {
                dst_slice.fill(0.0);
                let hr = unsafe {
                    ((*(*render_client.as_ptr()).vtbl).release_buffer)(
                        render_client.as_ptr(),
                        out_opened.buf_frames,
                        AUDCLNT_BUFFERFLAGS_SILENT,
                    )
                };
                if hr < 0 {
                    res.status = -20;
                    res.hresult = hr;
                    return res;
                }
            }
        }

        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms.max(2_000)));
        let capture_started = AtomicBool::new(false);
        let stop_all = AtomicBool::new(false);
        let timed_out = AtomicBool::new(false);
        let cancelled = AtomicBool::new(false);
        let err_hr = AtomicI32::new(0);
        let mmcss_bits = AtomicU32::new(0);

        let in_client_ptr = SendPtr(in_opened.client.as_ptr());
        let cap_client_ptr = SendPtr(capture_client.as_ptr());
        let in_event_ptr = SendPtr(in_opened.event.raw());
        let out_client_ptr = SendPtr(out_opened.client.as_ptr());
        let ren_client_ptr = SendPtr(render_client.as_ptr());
        let out_event_ptr = SendPtr(out_opened.event.raw());
        let cancel_addr = cancel_flag as usize;
        let in_mix_ch = usize::from(in_opened.channels);
        let out_buf_frames = out_opened.buf_frames;

        let (tracker, frames_recorded, frames_played, out_underflows, out_start_qpc) =
            std::thread::scope(|scope| {
                let cap_handle = scope.spawn(|| {
                    let _co = CoInitGuard::init_mta();
                    let mm = MmcssGuard::enter_pro_audio();
                    if mm.is_active() {
                        mmcss_bits.fetch_or(1, Ordering::Relaxed);
                    }
                    let mut tracker = PacketTracker::new(sample_rate);
                    let mut rec_pos: usize = 0;
                    let target = rec_frames as usize;
                    let cancel_ptr = cancel_addr as *const AtomicU32;

                    let in_c = in_client_ptr.get();
                    let cap_c = cap_client_ptr.get();
                    let in_ev = in_event_ptr.get();
                    let out_ev = out_event_ptr.get();

                    let hr = unsafe { ((*(*in_c).vtbl).start)(in_c) };
                    if hr < 0 {
                        let _ = err_hr.compare_exchange(0, hr, Ordering::AcqRel, Ordering::Relaxed);
                        stop_all.store(true, Ordering::Release);
                        capture_started.store(true, Ordering::Release);
                        unsafe {
                            let _ = SetEvent(out_ev);
                        }
                        return (tracker, 0u32);
                    }
                    capture_started.store(true, Ordering::Release);

                    while rec_pos < target && !stop_all.load(Ordering::Acquire) {
                        if is_cancelled(cancel_ptr) {
                            cancelled.store(true, Ordering::Release);
                            stop_all.store(true, Ordering::Release);
                            break;
                        }
                        if Instant::now() >= deadline {
                            timed_out.store(true, Ordering::Release);
                            stop_all.store(true, Ordering::Release);
                            break;
                        }
                        let _ = unsafe { WaitForSingleObject(in_ev, 40) };
                        loop {
                            let mut pkt_frames: u32 = 0;
                            let hr = unsafe {
                                ((*(*cap_c).vtbl).get_next_packet_size)(cap_c, &mut pkt_frames)
                            };
                            if hr < 0 {
                                let _ = err_hr.compare_exchange(0, hr, Ordering::AcqRel, Ordering::Relaxed);
                                stop_all.store(true, Ordering::Release);
                                break;
                            }
                            if pkt_frames == 0 {
                                break;
                            }
                            let mut data_ptr: *mut u8 = ptr::null_mut();
                            let mut num_frames: u32 = 0;
                            let mut flags: u32 = 0;
                            let mut dev_pos: u64 = 0;
                            let mut qpc_pos: u64 = 0;
                            let hr = unsafe {
                                ((*(*cap_c).vtbl).get_buffer)(
                                    cap_c,
                                    &mut data_ptr,
                                    &mut num_frames,
                                    &mut flags,
                                    &mut dev_pos,
                                    &mut qpc_pos,
                                )
                            };
                            if hr < 0 {
                                let _ = err_hr.compare_exchange(0, hr, Ordering::AcqRel, Ordering::Relaxed);
                                stop_all.store(true, Ordering::Release);
                                break;
                            }
                            tracker.observe(num_frames, flags, dev_pos, qpc_pos);
                            let silent = (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data_ptr.is_null();
                            let take = (num_frames as usize).min(target - rec_pos);
                            if take > 0 {
                                let src = if silent {
                                    &[][..]
                                } else {
                                    unsafe {
                                        std::slice::from_raw_parts(
                                            data_ptr as *const f32,
                                            (num_frames as usize) * in_mix_ch,
                                        )
                                    }
                                };
                                extract_capture_channel(
                                    src,
                                    in_mix_ch,
                                    in_channel as usize,
                                    &mut rec[rec_pos..rec_pos + take],
                                    take,
                                    silent,
                                );
                                rec_pos += take;
                            }
                            let rhr = unsafe { ((*(*cap_c).vtbl).release_buffer)(cap_c, num_frames) };
                            if rhr < 0 {
                                let _ = err_hr.compare_exchange(0, rhr, Ordering::AcqRel, Ordering::Relaxed);
                                stop_all.store(true, Ordering::Release);
                                break;
                            }
                            if rec_pos >= target {
                                break;
                            }
                        }
                    }

                    stop_all.store(true, Ordering::Release);
                    unsafe {
                        let _ = ((*(*in_c).vtbl).stop)(in_c);
                        let _ = SetEvent(out_ev);
                    }
                    (tracker, rec_pos as u32)
                });

                let ren_handle = scope.spawn(|| {
                    let _co = CoInitGuard::init_mta();
                    let mm = MmcssGuard::enter_pro_audio();
                    if mm.is_active() {
                        mmcss_bits.fetch_or(2, Ordering::Relaxed);
                    }
                    let cancel_ptr = cancel_addr as *const AtomicU32;
                    let out_c = out_client_ptr.get();
                    let ren_c = ren_client_ptr.get();
                    let out_ev = out_event_ptr.get();
                    let in_ev = in_event_ptr.get();
                    let wait_cap = Instant::now() + Duration::from_millis(500);
                    while !capture_started.load(Ordering::Acquire) && Instant::now() < wait_cap {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    if stop_all.load(Ordering::Acquire) {
                        return (initial_played, 0u32, 0u64);
                    }

                    let start_qpc = qpc_now();
                    let hr = unsafe { ((*(*out_c).vtbl).start)(out_c) };
                    if hr < 0 {
                        let _ = err_hr.compare_exchange(0, hr, Ordering::AcqRel, Ordering::Relaxed);
                        stop_all.store(true, Ordering::Release);
                        unsafe {
                            let _ = SetEvent(in_ev);
                        }
                        return (initial_played, 0u32, start_qpc);
                    }

                    let mut out_pos = initial_played;
                    let mut underflows: u32 = 0;

                    while !stop_all.load(Ordering::Acquire) {
                        if is_cancelled(cancel_ptr) {
                            cancelled.store(true, Ordering::Release);
                            stop_all.store(true, Ordering::Release);
                            break;
                        }
                        let w = unsafe { WaitForSingleObject(out_ev, 40) };
                        if stop_all.load(Ordering::Acquire) {
                            break;
                        }
                        let mut padding: u32 = 0;
                        let hr = unsafe { ((*(*out_c).vtbl).get_current_padding)(out_c, &mut padding) };
                        if hr < 0 {
                            let _ = err_hr.compare_exchange(0, hr, Ordering::AcqRel, Ordering::Relaxed);
                            stop_all.store(true, Ordering::Release);
                            break;
                        }
                        let _ = w;
                        if padding == 0 && out_pos > 0 && out_pos < play_frames {
                            underflows = underflows.saturating_add(1);
                        }
                        let avail = out_buf_frames.saturating_sub(padding);
                        if avail == 0 {
                            continue;
                        }
                        let mut dst_ptr: *mut u8 = ptr::null_mut();
                        let hr = unsafe { ((*(*ren_c).vtbl).get_buffer)(ren_c, avail, &mut dst_ptr) };
                        if hr < 0 || dst_ptr.is_null() {
                            let _ = err_hr.compare_exchange(0, hr, Ordering::AcqRel, Ordering::Relaxed);
                            stop_all.store(true, Ordering::Release);
                            break;
                        }
                        let dst_slice = unsafe {
                            std::slice::from_raw_parts_mut(dst_ptr as *mut f32, (avail as usize) * dst_ch)
                        };
                        if is_cancelled(cancel_ptr) || out_pos >= play_frames {
                            dst_slice.fill(0.0);
                            let rhr = unsafe {
                                ((*(*ren_c).vtbl).release_buffer)(ren_c, avail, AUDCLNT_BUFFERFLAGS_SILENT)
                            };
                            if rhr < 0 {
                                let _ = err_hr.compare_exchange(0, rhr, Ordering::AcqRel, Ordering::Relaxed);
                                stop_all.store(true, Ordering::Release);
                                break;
                            }
                        } else {
                            let n = avail.min(play_frames - out_pos);
                            let s_off = (out_pos as usize) * src_ch;
                            mix_render_chunk(
                                &play[s_off..],
                                src_ch,
                                dst_slice,
                                dst_ch,
                                n as usize,
                            );
                            if n < avail {
                                dst_slice[(n as usize) * dst_ch..].fill(0.0);
                            }
                            out_pos += n;
                            let rhr = unsafe { ((*(*ren_c).vtbl).release_buffer)(ren_c, avail, 0) };
                            if rhr < 0 {
                                let _ = err_hr.compare_exchange(0, rhr, Ordering::AcqRel, Ordering::Relaxed);
                                stop_all.store(true, Ordering::Release);
                                break;
                            }
                        }
                    }

                    unsafe {
                        let _ = ((*(*out_c).vtbl).stop)(out_c);
                        let _ = SetEvent(in_ev);
                    }
                    (out_pos, underflows, start_qpc)
                });

                let (tr, fr) = cap_handle.join().unwrap_or_default();
                let (fp, uf, sq) = ren_handle.join().unwrap_or_default();
                (tr, fr, fp, uf, sq)
            });

        res.frames_recorded = frames_recorded;
        res.frames_played = frames_played;
        res.in_discontinuities = tracker.discontinuities;
        res.in_pos_skips = tracker.pos_skips;
        res.in_dropped_frames = tracker.dropped_frames;
        res.in_silent_packets = tracker.silent_packets;
        res.out_underflows = out_underflows;
        res.mmcss_ok = mmcss_bits.load(Ordering::Relaxed);
        res.in_first_qpc = tracker.first_qpc;
        res.out_start_qpc = out_start_qpc;

        let hr_err = err_hr.load(Ordering::Acquire);
        if cancelled.load(Ordering::Acquire) || is_cancelled(cancel_flag) {
            res.status = 1;
        } else if hr_err < 0 {
            res.status = -30;
            res.hresult = hr_err;
        } else if timed_out.load(Ordering::Acquire) || frames_recorded < rec_frames {
            res.status = 3;
        } else if tracker.has_glitch() || out_underflows > 0 {
            res.status = 2;
        } else {
            res.status = 0;
        }
        res
    }

    /// Capture-only event-driven shared-mode WASAPI microphone recording (`RAW` + MMCSS `"Pro Audio"`
    /// + full `PacketTracker` discontinuity/skip counters). Sets `started_flag = 1` the instant
    /// capture starts so the caller can arm in-engine sweep injection without opening VB-CABLE Input.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_only_impl(
        in_dev_name: &str,
        sample_rate: u32,
        in_channel: u32,
        rec: &mut [f32],
        rec_frames: u32,
        started_flag: *const AtomicU32,
        cancel_flag: *const AtomicU32,
        timeout_ms: u32,
    ) -> WasapiPlayRecResult {
        let mut res = WasapiPlayRecResult::default();
        if sample_rate == 0 || rec_frames == 0 || rec.len() < rec_frames as usize {
            res.status = -1;
            return res;
        }
        let co_guard = match CoInitGuard::init_mta() {
            Ok(g) => Some(g),
            Err(RPC_E_CHANGED_MODE) => {
                let started_addr = started_flag as usize;
                let cancel_addr = cancel_flag as usize;
                return std::thread::scope(|s| {
                    s.spawn(|| {
                        capture_only_impl(
                            in_dev_name,
                            sample_rate,
                            in_channel,
                            rec,
                            rec_frames,
                            started_addr as *const AtomicU32,
                            cancel_addr as *const AtomicU32,
                            timeout_ms,
                        )
                    })
                    .join()
                    .unwrap_or(WasapiPlayRecResult {
                        status: -99,
                        ..Default::default()
                    })
                });
            }
            Err(hr) => {
                res.status = -10;
                res.hresult = hr;
                return res;
            }
        };
        let _co_guard = co_guard;

        let enumerator = match create_enumerator() {
            Ok(e) => e,
            Err(hr) => {
                res.status = -11;
                res.hresult = hr;
                return res;
            }
        };
        let in_dev = match find_endpoint(&enumerator, E_CAPTURE, in_dev_name) {
            Ok(d) => d,
            Err(hr) => {
                res.status = -13;
                res.hresult = hr;
                return res;
            }
        };
        let in_opened = match open_shared_client(&in_dev, sample_rate) {
            Ok(c) => c,
            Err(hr) => {
                res.status = -15;
                res.hresult = hr;
                return res;
            }
        };
        if in_channel >= u32::from(in_opened.channels) {
            res.status = -16;
            return res;
        }
        res.in_raw_mode = u32::from(in_opened.raw_mode);
        res.in_buf_frames = in_opened.buf_frames;

        let mut raw_capture: *mut c_void = ptr::null_mut();
        let hr = unsafe {
            ((*(*in_opened.client.as_ptr()).vtbl).get_service)(
                in_opened.client.as_ptr(),
                &IID_IAUDIO_CAPTURE_CLIENT,
                &mut raw_capture,
            )
        };
        if hr < 0 {
            res.status = -18;
            res.hresult = hr;
            return res;
        }
        let Some(capture_client) = (unsafe { ComPtr::from_raw(raw_capture as *mut IAudioCaptureClient) }) else {
            res.status = -18;
            return res;
        };

        let mm = MmcssGuard::enter_pro_audio();
        res.mmcss_ok = if mm.is_active() { 3 } else { 0 };

        let in_c = in_opened.client.as_ptr();
        let cap_c = capture_client.as_ptr();
        let in_ev = in_opened.event.raw();
        let in_mix_ch = usize::from(in_opened.channels);
        let target = rec_frames as usize;
        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms.max(2_000)));

        let hr = unsafe { ((*(*in_c).vtbl).start)(in_c) };
        if hr < 0 {
            res.status = -30;
            res.hresult = hr;
            return res;
        }
        res.out_start_qpc = qpc_now();
        if !started_flag.is_null() {
            unsafe { (*started_flag).store(1, Ordering::Release) };
        }

        let mut tracker = PacketTracker::new(sample_rate);
        let mut rec_pos: usize = 0;
        let mut err_hr: Hresult = 0;
        let mut timed_out = false;
        let mut cancelled = false;

        while rec_pos < target {
            if is_cancelled(cancel_flag) {
                cancelled = true;
                break;
            }
            if Instant::now() >= deadline {
                timed_out = true;
                break;
            }
            let _ = unsafe { WaitForSingleObject(in_ev, 40) };
            loop {
                let mut pkt_frames: u32 = 0;
                let hr = unsafe { ((*(*cap_c).vtbl).get_next_packet_size)(cap_c, &mut pkt_frames) };
                if hr < 0 {
                    err_hr = hr;
                    break;
                }
                if pkt_frames == 0 {
                    break;
                }
                let mut data_ptr: *mut u8 = ptr::null_mut();
                let mut num_frames: u32 = 0;
                let mut flags: u32 = 0;
                let mut dev_pos: u64 = 0;
                let mut qpc_pos: u64 = 0;
                let hr = unsafe {
                    ((*(*cap_c).vtbl).get_buffer)(
                        cap_c,
                        &mut data_ptr,
                        &mut num_frames,
                        &mut flags,
                        &mut dev_pos,
                        &mut qpc_pos,
                    )
                };
                if hr < 0 {
                    err_hr = hr;
                    break;
                }
                tracker.observe(num_frames, flags, dev_pos, qpc_pos);
                let silent = (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data_ptr.is_null();
                let take = (num_frames as usize).min(target - rec_pos);
                if take > 0 {
                    let src = if silent {
                        &[][..]
                    } else {
                        unsafe {
                            std::slice::from_raw_parts(
                                data_ptr as *const f32,
                                (num_frames as usize) * in_mix_ch,
                            )
                        }
                    };
                    extract_capture_channel(
                        src,
                        in_mix_ch,
                        in_channel as usize,
                        &mut rec[rec_pos..rec_pos + take],
                        take,
                        silent,
                    );
                    rec_pos += take;
                }
                let rhr = unsafe { ((*(*cap_c).vtbl).release_buffer)(cap_c, num_frames) };
                if rhr < 0 {
                    err_hr = rhr;
                    break;
                }
                if rec_pos >= target {
                    break;
                }
            }
            if err_hr < 0 {
                break;
            }
        }

        unsafe {
            let _ = ((*(*in_c).vtbl).stop)(in_c);
        }

        res.frames_recorded = rec_pos as u32;
        res.in_discontinuities = tracker.discontinuities;
        res.in_pos_skips = tracker.pos_skips;
        res.in_dropped_frames = tracker.dropped_frames;
        res.in_silent_packets = tracker.silent_packets;
        res.in_first_qpc = tracker.first_qpc;

        if cancelled || is_cancelled(cancel_flag) {
            res.status = 1;
        } else if err_hr < 0 {
            res.status = -30;
            res.hresult = err_hr;
        } else if timed_out || rec_pos < target {
            res.status = 3;
        } else if tracker.has_glitch() {
            res.status = 2;
        } else {
            res.status = 0;
        }
        res
    }
}

/// Enumerate active Windows WASAPI endpoints as UTF-8 JSON into `out_buf`.
/// Returns byte count written (>0), or negative required byte count if `cap` is too small,
/// or `-1` on error / non-Windows.
#[export_name = "wasapi_list_devices_v1"]
pub extern "C" fn wasapi_list_devices(out_buf: *mut u8, cap: usize) -> i32 {
    #[cfg(windows)]
    {
        let Ok(json) = win::list_devices_json() else {
            return -1;
        };
        let bytes = json.as_bytes();
        if bytes.len() > cap || out_buf.is_null() {
            return -(bytes.len() as i32);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
        }
        bytes.len() as i32
    }
    #[cfg(not(windows))]
    {
        let _ = (out_buf, cap);
        -1
    }
}

/// Play interleaved `f32` audio on `out_dev` and simultaneously capture mono channel `in_channel`
/// from `in_dev` using event-driven WASAPI shared mode + MMCSS `"Pro Audio"` threads.
#[export_name = "wasapi_playrec_v1"]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn wasapi_playrec(
    out_dev_utf8: *const u8,
    out_dev_len: usize,
    in_dev_utf8: *const u8,
    in_dev_len: usize,
    sample_rate: u32,
    out_channels: u32,
    in_channel: u32,
    play_ptr: *const f32,
    play_frames: u32,
    rec_ptr: *mut f32,
    rec_frames: u32,
    cancel_flag: *const AtomicU32,
    timeout_ms: u32,
) -> WasapiPlayRecResult {
    #[cfg(windows)]
    {
        if out_dev_utf8.is_null()
            || in_dev_utf8.is_null()
            || play_ptr.is_null()
            || rec_ptr.is_null()
        {
            return WasapiPlayRecResult {
                status: -1,
                ..Default::default()
            };
        }
        let out_bytes = unsafe { std::slice::from_raw_parts(out_dev_utf8, out_dev_len) };
        let in_bytes = unsafe { std::slice::from_raw_parts(in_dev_utf8, in_dev_len) };
        let (Ok(out_name), Ok(in_name)) = (std::str::from_utf8(out_bytes), std::str::from_utf8(in_bytes)) else {
            return WasapiPlayRecResult {
                status: -2,
                ..Default::default()
            };
        };
        let play_len = (play_frames as usize).saturating_mul(out_channels as usize);
        let play = unsafe { std::slice::from_raw_parts(play_ptr, play_len) };
        let rec = unsafe { std::slice::from_raw_parts_mut(rec_ptr, rec_frames as usize) };
        win::playrec_impl(
            out_name,
            in_name,
            sample_rate,
            out_channels,
            in_channel,
            play,
            play_frames,
            rec,
            rec_frames,
            cancel_flag,
            timeout_ms,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (
            out_dev_utf8,
            out_dev_len,
            in_dev_utf8,
            in_dev_len,
            sample_rate,
            out_channels,
            in_channel,
            play_ptr,
            play_frames,
            rec_ptr,
            rec_frames,
            cancel_flag,
            timeout_ms,
        );
        WasapiPlayRecResult {
            status: -1,
            ..Default::default()
        }
    }
}

/// Capture mono channel `in_channel` from `in_dev` using event-driven WASAPI shared mode +
/// `RAW` + MMCSS `"Pro Audio"` without opening any render stream (used with direct in-engine
/// sweep injection to bypass VB-CABLE completely).
#[export_name = "wasapi_capture_v1"]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn wasapi_capture(
    in_dev_utf8: *const u8,
    in_dev_len: usize,
    sample_rate: u32,
    in_channel: u32,
    rec_ptr: *mut f32,
    rec_frames: u32,
    started_flag: *const AtomicU32,
    cancel_flag: *const AtomicU32,
    timeout_ms: u32,
) -> WasapiPlayRecResult {
    #[cfg(windows)]
    {
        if in_dev_utf8.is_null() || rec_ptr.is_null() {
            return WasapiPlayRecResult {
                status: -1,
                ..Default::default()
            };
        }
        let in_bytes = unsafe { std::slice::from_raw_parts(in_dev_utf8, in_dev_len) };
        let Ok(in_name) = std::str::from_utf8(in_bytes) else {
            return WasapiPlayRecResult {
                status: -2,
                ..Default::default()
            };
        };
        let rec = unsafe { std::slice::from_raw_parts_mut(rec_ptr, rec_frames as usize) };
        win::capture_only_impl(
            in_name,
            sample_rate,
            in_channel,
            rec,
            rec_frames,
            started_flag,
            cancel_flag,
            timeout_ms,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (
            in_dev_utf8,
            in_dev_len,
            sample_rate,
            in_channel,
            rec_ptr,
            rec_frames,
            started_flag,
            cancel_flag,
            timeout_ms,
        );
        WasapiPlayRecResult {
            status: -1,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn win32_struct_sizes_match_abi() {
        assert_eq!(size_of::<Guid>(), 16);
        assert_eq!(size_of::<WaveFormatEx>(), 18);
        assert_eq!(size_of::<WaveFormatExtensible>(), 40);
        assert_eq!(size_of::<AudioClientProperties>(), 16);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<PropVariant>(), 24);
    }

    #[test]
    fn float_extensible_format_fields() {
        let ext = build_float_extensible_format(48_000, 8, default_channel_mask(8));
        let tag = { ext.format.format_tag };
        let ch = { ext.format.channels };
        let sr = { ext.format.samples_per_sec };
        let align = { ext.format.block_align };
        let bps = { ext.format.avg_bytes_per_sec };
        let cb = { ext.format.cb_size };
        let valid = { ext.valid_bits_per_sample };
        let mask = { ext.channel_mask };
        assert_eq!(tag, WAVE_FORMAT_EXTENSIBLE);
        assert_eq!(ch, 8);
        assert_eq!(sr, 48_000);
        assert_eq!(align, 32);
        assert_eq!(bps, 48_000 * 32);
        assert_eq!(cb, 22);
        assert_eq!(valid, 32);
        assert_eq!(mask, 0x063F);
    }

    #[test]
    fn mix_render_and_extract_capture_channels() {
        let src = [0.25f32, -0.5, 0.75, -0.125]; // 2 frames x 2 ch
        let mut dst = [9.0f32; 8]; // 2 frames x 4 ch
        mix_render_chunk(&src, 2, &mut dst, 4, 2);
        assert_eq!(dst, [0.25, -0.5, 0.0, 0.0, 0.75, -0.125, 0.0, 0.0]);

        let mut mono = [9.0f32; 2];
        extract_capture_channel(&dst, 4, 1, &mut mono, 2, false);
        assert_eq!(mono, [-0.5, -0.125]);

        extract_capture_channel(&[], 4, 1, &mut mono, 2, true);
        assert_eq!(mono, [0.0, 0.0]);
    }

    #[test]
    fn packet_tracker_ignores_startup_flag_and_catches_midstream_10ms_drop() {
        let mut tr = PacketTracker::new(48_000);
        // Packet 0 with startup DATA_DISCONTINUITY must NOT false-trigger
        tr.observe(480, AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY, 1000, 123_456);
        assert!(!tr.has_glitch());
        assert_eq!(tr.first_qpc, 123_456);

        // Normal contiguous packet
        tr.observe(480, 0, 1480, 223_456);
        assert!(!tr.has_glitch());

        // Silent 10 ms (480-frame) device-position skip WITHOUT DATA_DISCONTINUITY flag!
        tr.observe(480, 0, 1960 + 480, 323_456);
        assert!(tr.has_glitch());
        assert_eq!(tr.pos_skips, 1);
        assert_eq!(tr.dropped_frames, 480);
        assert_eq!(tr.discontinuities, 0);

        // Explicit mid-stream DATA_DISCONTINUITY + SILENT flag
        tr.observe(480, AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY | AUDCLNT_BUFFERFLAGS_SILENT, 2920, 423_456);
        assert_eq!(tr.discontinuities, 1);
        assert_eq!(tr.silent_packets, 1);
    }

    #[test]
    fn plain_device_name_matches_windows_renumbering() {
        assert_eq!(
            plain_device_name("2 - LG TV SSCR2 (AMD High Definition Audio Device)"),
            plain_device_name("1 - LG TV SSCR2 (AMD High Definition Audio Device)")
        );
        assert_eq!(
            plain_device_name("Kuulokkeet (3- CS43131 HIFI Audio)"),
            plain_device_name("Kuulokkeet (CS43131 HIFI Audio)")
        );
        assert_eq!(
            plain_device_name("Speakers (2 – USB Audio)"),
            "Speakers (USB Audio)"
        );
    }

    #[test]
    #[cfg(windows)]
    fn passive_wasapi_device_enumeration_works() {
        // Read-only enumeration: opens zero streams, plays zero audio, never touches playback.
        let json_str = win::list_devices_json().expect("WASAPI enumeration failed");
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
        assert!(parsed["inputs"].is_array());
        assert!(parsed["outputs"].is_array());
    }
}
