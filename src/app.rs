//! The miner page: one Start mining button. It listens on this computer only.
use std::process::{Child, Command, Stdio};

use anyhow::Result;
use serde_json::json;
use tch::Device;
use tiny_http::{Header, Method, Response, Server};

use crate::node::Node;

const PAGE: &str = include_str!("page.html");

fn token() -> Result<String> {
    let mut raw = [0u8; 24];
    getrandom::getrandom(&mut raw).map_err(|e| anyhow::anyhow!("no randomness: {e}"))?;
    Ok(hex::encode(raw))
}

fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn running(child: &mut Option<Child>) -> bool {
    matches!(child.as_mut().map(|c| c.try_wait()), Some(Ok(None)))
}

fn stop(child: &mut Option<Child>) {
    if let Some(c) = child.as_ref() {
        // SAFETY: sends a polite stop signal to the miner this page started.
        unsafe { libc::kill(c.id() as i32, libc::SIGTERM) };
    }
}

pub fn serve(home: &str, port: u16) -> Result<()> {
    let server = Server::http(("127.0.0.1", port)).map_err(|e| anyhow::anyhow!("cannot open port {port}: {e}"))?;
    let secret = token()?;
    let hosts = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
    let mut child: Option<Child> = None;
    println!("OSEI miner: http://127.0.0.1:{port}");
    for mut req in server.incoming_requests() {
        let headers: Vec<(String, String)> = req.headers().iter()
            .map(|h| (h.field.as_str().as_str().to_ascii_lowercase(), h.value.as_str().to_string())).collect();
        let header = |name: &str| headers.iter().find(|(k, _)| k == &name.to_ascii_lowercase()).map(|(_, v)| v.clone());
        // Only this computer, and only this page, may talk to the miner.
        let host_ok = header("Host").map(|h| hosts.contains(&h)).unwrap_or(false);
        let post = *req.method() == Method::Post;
        let token_ok = !post || header("X-OSEI").map(|t| same(&t, &secret)).unwrap_or(false);
        let path = req.url().to_string();
        let (code, kind, body) = if !host_ok || !token_ok {
            (403, "text/plain", "forbidden".to_string())
        } else {
            match (post, path.as_str()) {
                (false, "/") => (200, "text/html; charset=utf-8", PAGE.replace("__TOKEN__", &secret)),
                (false, "/api/status") => {
                    let mut s = Node::open(home, Device::Cpu).and_then(|n| n.summary()).unwrap_or_else(|e| json!({ "ready": false, "error": e.to_string() }));
                    s["mining"] = json!(running(&mut child));
                    (200, "application/json", s.to_string())
                }
                (true, "/api/start") => {
                    if !running(&mut child) {
                        let log = std::fs::OpenOptions::new().create(true).append(true).open(format!("{home}/miner.log"))?;
                        child = Command::new(std::env::current_exe()?).args(["--home", home, "mine"])
                            .stdout(Stdio::from(log.try_clone()?)).stderr(Stdio::from(log)).spawn().ok();
                    }
                    (200, "application/json", json!({ "ok": child.is_some() }).to_string())
                }
                (true, "/api/stop") => {
                    stop(&mut child);
                    (200, "application/json", json!({ "ok": true }).to_string())
                }
                _ => (404, "text/plain", "not found".to_string()),
            }
        };
        let mut sink = String::new();
        req.as_reader().read_to_string(&mut sink).ok();
        let resp = Response::from_string(body).with_status_code(code)
            .with_header(Header::from_bytes("Content-Type", kind).unwrap())
            .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap());
        req.respond(resp).ok();
    }
    stop(&mut child);
    Ok(())
}
