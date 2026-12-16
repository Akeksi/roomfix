//! Read-only CamillaDSP monitoring. Each sampling thread owns its connections.
use serde_json::Value;
use std::cell::RefCell;
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;
use tungstenite::{client, Message, WebSocket};

type Socket = WebSocket<TcpStream>;
mod clock_watch;
mod control;
mod dsp;
mod history;
mod osd;
mod playback;
mod pll;
mod resampler;
mod sync;
mod wasapi;
const TIMEOUT: Duration = Duration::from_millis(300);

thread_local! {
    static CONNECTIONS: RefCell<[Option<(u16, Socket)>; 2]> = const { RefCell::new([None, None]) };
}

fn connect(port: u16) -> Option<Socket> {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let stream = TcpStream::connect_timeout(&addr, TIMEOUT).ok()?;
    stream.set_read_timeout(Some(TIMEOUT)).ok()?;
    stream.set_write_timeout(Some(TIMEOUT)).ok()?;
    stream.set_nodelay(true).ok()?;
    Some(client(format!("ws://{addr}/"), stream).ok()?.0)
}

fn query(socket: &mut Socket, name: &str) -> Option<f64> {
    socket
        .send(Message::text(serde_json::to_string(name).ok()?))
        .ok()?;
    for _ in 0..4 {
        match socket.read().ok()? {
            Message::Text(text) => {
                let reply: Value = serde_json::from_str(&text).ok()?;
                let body = reply.get(name)?;
                if body.get("result")?.as_str()? != "Ok" {
                    return None;
                }
                return body.get("value")?.as_f64();
            }
            Message::Ping(_) | Message::Pong(_) => continue,
            _ => return None,
        }
    }
    None
}

#[repr(C)]
#[derive(Default)]
pub struct Reading {
    samples: f64,
    rate: f64,
}

/// A zero port releases the slot. A zero rate signals an unavailable reading.
#[no_mangle]
pub extern "C" fn sample(slot: usize, port: u16) -> Reading {
    CONNECTIONS.with(|connections| {
        let mut connections = connections.borrow_mut();
        let Some(entry) = connections.get_mut(slot) else {
            return Reading::default();
        };
        if entry.as_ref().map(|(p, _)| *p) != Some(port) {
            if let Some((_, mut socket)) = entry.take() {
                let _ = socket.close(None);
            }
            if port != 0 {
                *entry = connect(port).map(|socket| (port, socket));
            }
        }
        let Some((_, socket)) = entry else {
            return Reading::default();
        };
        let values = query(socket, "GetBufferLevel").and_then(|samples| {
            Some(Reading {
                samples,
                rate: query(socket, "GetRateAdjust")?,
            })
        });
        if values.is_none() {
            *entry = None;
        }
        values.unwrap_or_default()
    })
}
