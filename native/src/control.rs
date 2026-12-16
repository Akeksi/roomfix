//! Persistent thread-local WebSocket health & control client for CamillaDSP engines.
//! Eliminates per-second TCP/WebSocket handshake churn in the always-on supervisor.

use serde_json::{json, Value};
use std::cell::RefCell;
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;
use tungstenite::{client, Message, WebSocket};

type Socket = WebSocket<TcpStream>;
const CONTROL_TIMEOUT: Duration = Duration::from_millis(600);
const MAX_SLOTS: usize = 4;

thread_local! {
    static CTRL_CONNS: RefCell<[Option<(u16, Socket)>; MAX_SLOTS]> =
        const { RefCell::new([None, None, None, None]) };
}

fn connect(port: u16) -> Option<Socket> {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let stream = TcpStream::connect_timeout(&addr, CONTROL_TIMEOUT).ok()?;
    stream.set_read_timeout(Some(CONTROL_TIMEOUT)).ok()?;
    stream.set_write_timeout(Some(CONTROL_TIMEOUT)).ok()?;
    stream.set_nodelay(true).ok()?;
    Some(client(format!("ws://{addr}/"), stream).ok()?.0)
}

fn send_recv(socket: &mut Socket, command: &Value, key: &str) -> Option<Value> {
    socket.send(Message::text(command.to_string())).ok()?;
    for _ in 0..4 {
        match socket.read().ok()? {
            Message::Text(text) => {
                let reply: Value = serde_json::from_str(&text).ok()?;
                let body = reply.get(key)?;
                if body.get("result")?.as_str()? != "Ok" {
                    return None;
                }
                return Some(body.get("value").cloned().unwrap_or(Value::Null));
            }
            Message::Ping(_) | Message::Pong(_) => continue,
            _ => return None,
        }
    }
    None
}

fn with_slot<T, F>(slot: usize, port: u16, mut op: F) -> Option<T>
where
    F: FnMut(&mut Socket) -> Option<T>,
{
    CTRL_CONNS.with(|conns| {
        let mut conns = conns.borrow_mut();
        let entry = conns.get_mut(slot)?;
        let mut reused = true;
        if entry.as_ref().map(|(p, _)| *p) != Some(port) {
            reused = false;
            if let Some((_, mut old)) = entry.take() {
                let _ = old.close(None);
            }
            if port != 0 {
                *entry = connect(port).map(|sock| (port, sock));
            }
        }
        if port == 0 {
            return None;
        }
        let (_, socket) = entry.as_mut()?;
        let out = op(socket);
        if out.is_none() {
            if reused {
                // Reconnect once if a previously cached socket closed on the server side
                *entry = connect(port).map(|sock| (port, sock));
                if let Some((_, sock2)) = entry.as_mut() {
                    let retry = op(sock2);
                    if retry.is_none() {
                        *entry = None;
                    }
                    return retry;
                }
            }
            *entry = None;
        }
        out
    })
}

/// Engine state codes returned by `engine_poll_v1`.
/// 0 = unreachable, 1 = Running, 2 = Starting, 3 = Inactive, 4 = Paused, 5 = Stalled.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct EnginePoll {
    pub state: u32,
    pub has_clipped: u32,
    pub clipped: i64,
    pub has_peak: u32,
    pub peak_db: f64,
}

impl Default for EnginePoll {
    fn default() -> Self {
        Self {
            state: 0,
            has_clipped: 0,
            clipped: 0,
            has_peak: 0,
            peak_db: f64::NAN,
        }
    }
}

fn encode_state(s: &str) -> u32 {
    match s {
        "Running" => 1,
        "Starting" => 2,
        "Inactive" => 3,
        "Paused" => 4,
        "Stalled" => 5,
        _ => 0,
    }
}

/// Poll GetState, GetClippedSamples and optionally GetCaptureSignalPeakSince(2.0)
/// over one persistent WebSocket connection. Port 0 releases the slot.
#[export_name = "engine_poll_v1"]
pub extern "C" fn engine_poll(slot: usize, port: u16, listen_peak: u32) -> EnginePoll {
    if port == 0 {
        let _ = with_slot(slot, 0, |_| Some(()));
        return EnginePoll::default();
    }
    with_slot(slot, port, |socket| {
        let st_val = send_recv(socket, &json!("GetState"), "GetState")?;
        let state = encode_state(st_val.as_str()?);
        if state == 0 {
            return None;
        }
        let mut poll = EnginePoll {
            state,
            ..EnginePoll::default()
        };
        if state == 1 || state == 2 {
            if let Some(clip_val) =
                send_recv(socket, &json!("GetClippedSamples"), "GetClippedSamples")
            {
                if let Some(n) = clip_val.as_i64().or_else(|| clip_val.as_f64().map(|v| v as i64)) {
                    poll.has_clipped = 1;
                    poll.clipped = n;
                }
            }
            if listen_peak != 0 {
                if let Some(peaks) = send_recv(
                    socket,
                    &json!({"GetCaptureSignalPeakSince": 2.0}),
                    "GetCaptureSignalPeakSince",
                ) {
                    if let Some(arr) = peaks.as_array() {
                        let mut max_p = f64::NEG_INFINITY;
                        for v in arr {
                            if let Some(f) = v.as_f64() {
                                if f > max_p {
                                    max_p = f;
                                }
                            }
                        }
                        if max_p.is_finite() {
                            poll.has_peak = 1;
                            poll.peak_db = max_p;
                        }
                    }
                }
            }
        }
        Some(poll)
    })
    .unwrap_or_default()
}

/// Push master volume and mute over the persistent WebSocket connection. Returns 1 on Ok, 0 on error.
#[export_name = "engine_set_volume_mute_v1"]
pub extern "C" fn engine_set_volume_mute(slot: usize, port: u16, volume: f64, mute: u32) -> u32 {
    if port == 0 || !volume.is_finite() {
        return 0;
    }
    let ok = with_slot(slot, port, |socket| {
        send_recv(socket, &json!({"SetVolume": volume}), "SetVolume")?;
        send_recv(socket, &json!({"SetMute": mute != 0}), "SetMute")?;
        Some(())
    })
    .is_some();
    u32::from(ok)
}

/// Send Reload (1), Exit (2), or SetMute(true) (3) over the persistent connection. Returns 1 on Ok.
#[export_name = "engine_command_v1"]
pub extern "C" fn engine_command(slot: usize, port: u16, cmd_id: u32) -> u32 {
    if port == 0 {
        return 0;
    }
    let (payload, key) = match cmd_id {
        1 => (json!("Reload"), "Reload"),
        2 => (json!("Exit"), "Exit"),
        3 => (json!({"SetMute": true}), "SetMute"),
        _ => return 0,
    };
    let ok = with_slot(slot, port, |socket| {
        send_recv(socket, &payload, key)?;
        Some(())
    })
    .is_some();
    if cmd_id == 2 {
        let _ = with_slot(slot, 0, |_| Some(()));
    }
    u32::from(ok)
}
