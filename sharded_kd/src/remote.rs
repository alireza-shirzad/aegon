//! Running a shard on another machine.
//!
//! [`serve`] exposes any [`VkdServer`] over TCP; [`RemoteShard`] is a
//! [`VkdServer`] that forwards to it. Messages are length-prefixed frames
//! of the scheme's [`Wire`] encodings, so the bytes on the wire are exactly
//! the proof sizes the benchmarks report. Each response carries the time the
//! server spent computing it, so callers can separate proving from network.
//!
//! A directory that supports fast-forward is served with
//! [`serve_fast_forward`], and a [`RemoteShard`] of a [`FastForwardScheme`]
//! forwards [`FastForwardServer::fast_forward_prove`] to it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream, ToSocketAddrs};
use tokio::sync::{Mutex, Semaphore};

use crate::{
    FastForwardScheme, FastForwardServer, Label, Result, Value, VkdError, VkdScheme, VkdServer,
    Wire,
};
use vkd::wire::{Reader, Writer};

const OP_COMMITMENT: u8 = 0;
const OP_PUBLISH: u8 = 1;
const OP_LOOKUP: u8 = 2;
const OP_HISTORY: u8 = 3;
const OP_STATS: u8 = 6;
const OP_AUDIT: u8 = 4;
const OP_FAST_FORWARD: u8 = 5;

/// Frames larger than this are refused (an AKD audit proof for a large
/// epoch can reach hundreds of MB).
const MAX_FRAME: u64 = 8 << 30;

async fn write_frame(s: &mut TcpStream, body: &[u8]) -> std::io::Result<()> {
    s.write_all(&(body.len() as u64).to_le_bytes()).await?;
    s.write_all(body).await
}

async fn read_frame(s: &mut TcpStream) -> std::io::Result<Vec<u8>> {
    let mut len = [0u8; 8];
    s.read_exact(&mut len).await?;
    let len = u64::from_le_bytes(len);
    if len > MAX_FRAME {
        return Err(std::io::Error::other(format!(
            "frame of {len} bytes refused"
        )));
    }
    let mut buf = vec![0u8; len as usize];
    s.read_exact(&mut buf).await?;
    Ok(buf)
}

/// Answers requests for a served directory.
#[async_trait]
trait Handler: Send + Sync + 'static {
    async fn handle(&self, req: &[u8]) -> Result<Vec<u8>>;
    fn breakdown(&self) -> Vec<(String, u64)>;
}

struct Plain<D>(Arc<D>);
struct WithFastForward<D>(Arc<D>);

#[async_trait]
impl<D: VkdServer> Handler for Plain<D> {
    async fn handle(&self, req: &[u8]) -> Result<Vec<u8>> {
        handle(&*self.0, req).await
    }
    fn breakdown(&self) -> Vec<(String, u64)> {
        self.0.last_server_breakdown()
    }
}

#[async_trait]
impl<D: FastForwardServer> Handler for WithFastForward<D> {
    async fn handle(&self, req: &[u8]) -> Result<Vec<u8>> {
        match req.split_first() {
            Some((&OP_FAST_FORWARD, body)) => {
                let mut r = Reader(body);
                Ok(self.0.fast_forward_prove(r.u64()?).await?.to_wire())
            }
            _ => handle(&*self.0, req).await,
        }
    }
    fn breakdown(&self) -> Vec<(String, u64)> {
        self.0.last_server_breakdown()
    }
}

async fn handle<D: VkdServer>(dir: &D, req: &[u8]) -> Result<Vec<u8>> {
    let (&op, body) = req
        .split_first()
        .ok_or_else(|| VkdError::Decode("empty request".into()))?;
    let mut r = Reader(body);
    let out = match op {
        OP_COMMITMENT => dir.commitment().await?.to_wire(),
        OP_PUBLISH => {
            let n = r.u64()?;
            // `n` comes from the peer; don't let it size the allocation.
            let mut updates = Vec::with_capacity((n as usize).min(1 << 20));
            for _ in 0..n {
                updates.push((r.bytes()?.to_vec(), r.bytes()?.to_vec()));
            }
            dir.publish(updates).await?.to_wire()
        }
        OP_LOOKUP => dir.lookup(r.bytes()?).await?.to_wire(),
        OP_HISTORY => {
            let label = r.bytes()?.to_vec();
            let params = <D::Scheme as VkdScheme>::HistoryParams::from_wire(r.bytes()?)?;
            dir.history(&label, &params).await?.to_wire()
        }
        OP_AUDIT => dir.audit(r.u64()?).await?.to_wire(),
        OP_STATS => {
            // The server process's memory, then the directory's own stats.
            let mut stats = process_memory();
            stats.extend(dir.server_stats().await);
            let mut w = Writer::new();
            w.u32(stats.len() as u32);
            for (name, v) in &stats {
                w.bytes(name.as_bytes()).u64(*v);
            }
            w.0
        }
        OP_FAST_FORWARD => {
            return Err(VkdError::Invalid(
                "this directory does not support fast-forward".into(),
            ))
        }
        _ => return Err(VkdError::Decode(format!("unknown op {op}"))),
    };
    Ok(out)
}

/// This process's resident memory now and at its peak, in KiB (Linux).
fn process_memory() -> Vec<(String, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        status
            .lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|r| r.split_whitespace().next())
            .and_then(|kb| kb.parse().ok())
            .unwrap_or(0)
    };
    vec![
        ("rss_kb".into(), field("VmRSS:")),
        ("peak_rss_kb".into(), field("VmHWM:")),
    ]
}

async fn serve_conn<H: Handler>(dir: Arc<H>, mut s: TcpStream) -> std::io::Result<()> {
    loop {
        let req = match read_frame(&mut s).await {
            Ok(r) => r,
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(e),
        };
        let t = Instant::now();
        let res = dir.handle(&req).await;
        let ns = t.elapsed().as_nanos() as u64;
        let mut w = Writer::new();
        let parts = match res {
            Ok(payload) => {
                w.u32(0).u64(ns).bytes(&payload);
                // Lookup, history and fast-forward report their server time
                // by part.
                match req.first() {
                    Some(&OP_LOOKUP | &OP_HISTORY | &OP_FAST_FORWARD) => dir.breakdown(),
                    _ => Vec::new(),
                }
            }
            Err(e) => {
                w.u32(1).u64(ns).bytes(e.to_string().as_bytes());
                Vec::new()
            }
        };
        w.u32(parts.len() as u32);
        for (name, ns) in &parts {
            w.bytes(name.as_bytes()).u64(*ns);
        }
        write_frame(&mut s, &w.0).await?;
    }
}

/// Serves `dir` on `listener` until the process exits. Each connection is
/// handled on its own task; requests on one connection are sequential.
/// Accept errors (e.g. a connection reset during the handshake, or running
/// out of file descriptors) are logged and do not stop the server.
pub async fn serve<D: VkdServer>(dir: Arc<D>, listener: TcpListener) -> std::io::Result<()> {
    serve_with(Arc::new(Plain(dir)), listener).await
}

/// Like [`serve`], for a directory that also answers fast-forward requests.
pub async fn serve_fast_forward<D: FastForwardServer>(
    dir: Arc<D>,
    listener: TcpListener,
) -> std::io::Result<()> {
    serve_with(Arc::new(WithFastForward(dir)), listener).await
}

async fn serve_with<H: Handler>(dir: Arc<H>, listener: TcpListener) -> std::io::Result<()> {
    loop {
        let s = match listener.accept().await {
            Ok((s, _)) => s,
            Err(e) => {
                eprintln!("accept failed: {e}");
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                continue;
            }
        };
        if let Err(e) = s.set_nodelay(true) {
            eprintln!("set_nodelay failed: {e}");
        }
        let dir = Arc::clone(&dir);
        tokio::spawn(async move {
            if let Err(e) = serve_conn(dir, s).await {
                eprintln!("shard connection closed: {e}");
            }
        });
    }
}

/// A shard on another machine, reached over a pool of persistent connections.
///
/// A connection that fails mid-request is dropped rather than returned to the
/// pool, so a later request reconnects. Requests have no timeout: a shard
/// that stops responding stalls its callers, which benchmarks detect by
/// watching progress rather than by failing a request.
pub struct RemoteShard<S: VkdScheme> {
    addr: String,
    pp: S::PublicParams,
    idle: Mutex<Vec<TcpStream>>,
    permits: Semaphore,
    last_server_ns: AtomicU64,
    last_response_bytes: AtomicU64,
    last_breakdown: std::sync::Mutex<Vec<(String, u64)>>,
    bytes_sent: AtomicU64,
    bytes_received: AtomicU64,
}

impl<S: VkdScheme> RemoteShard<S> {
    /// A client for the shard at `addr`, using at most `max_conns`
    /// simultaneous connections. `pp` are the shard's public parameters,
    /// which the caller obtains out of band (e.g. the published VRF key).
    pub async fn connect(
        addr: impl ToSocketAddrs + ToString,
        pp: S::PublicParams,
        max_conns: usize,
    ) -> Result<Self> {
        let shard = Self {
            addr: addr.to_string(),
            pp,
            idle: Mutex::new(Vec::new()),
            permits: Semaphore::new(max_conns.max(1)),
            last_server_ns: AtomicU64::new(0),
            last_response_bytes: AtomicU64::new(0),
            last_breakdown: Default::default(),
            bytes_sent: AtomicU64::new(0),
            bytes_received: AtomicU64::new(0),
        };
        shard.commitment().await?; // fail fast if unreachable
        Ok(shard)
    }

    /// Size of the most recent response on the wire.
    pub fn last_response_bytes(&self) -> u64 {
        self.last_response_bytes.load(Ordering::Relaxed)
    }

    /// Bytes sent to and received from this shard so far, frames included
    /// (for per-publish network cost: read before and after).
    pub fn bytes_transferred(&self) -> (u64, u64) {
        (
            self.bytes_sent.load(Ordering::Relaxed),
            self.bytes_received.load(Ordering::Relaxed),
        )
    }

    async fn call(&self, req: Vec<u8>) -> Result<Vec<u8>> {
        let io = |e: std::io::Error| VkdError::Directory(format!("shard {}: {e}", self.addr));
        let _permit = self.permits.acquire().await.expect("semaphore closed");
        let pooled = self.idle.lock().await.pop();
        let mut conn = match pooled {
            Some(c) => c,
            None => {
                let c = TcpStream::connect(&self.addr).await.map_err(io)?;
                c.set_nodelay(true).map_err(io)?;
                c
            }
        };
        write_frame(&mut conn, &req).await.map_err(io)?;
        let resp = read_frame(&mut conn).await.map_err(io)?;
        // Frames carry an 8-byte length prefix.
        self.bytes_sent
            .fetch_add(req.len() as u64 + 8, Ordering::Relaxed);
        self.bytes_received
            .fetch_add(resp.len() as u64 + 8, Ordering::Relaxed);
        self.idle.lock().await.push(conn);
        let mut r = Reader(&resp);
        let status = r.u32()?;
        self.last_server_ns.store(r.u64()?, Ordering::Relaxed);
        let payload = r.bytes()?;
        let n = r.u32()?;
        let mut parts = Vec::with_capacity((n as usize).min(64));
        for _ in 0..n {
            let name = String::from_utf8_lossy(r.bytes()?).into_owned();
            parts.push((name, r.u64()?));
        }
        *self.last_breakdown.lock().unwrap() = parts;
        self.last_response_bytes
            .store(resp.len() as u64 + 8, Ordering::Relaxed);
        if status == 0 {
            Ok(payload.to_vec())
        } else {
            Err(VkdError::Directory(format!(
                "shard {}: {}",
                self.addr,
                String::from_utf8_lossy(payload)
            )))
        }
    }
}

fn op(op: u8) -> Writer {
    Writer(vec![op])
}

#[async_trait]
impl<S: VkdScheme> VkdServer for RemoteShard<S> {
    type Scheme = S;

    fn public_params(&self) -> S::PublicParams {
        self.pp.clone()
    }

    async fn publish(&self, updates: Vec<(Label, Value)>) -> Result<S::Commitment> {
        let mut w = op(OP_PUBLISH);
        w.u64(updates.len() as u64);
        for (l, v) in &updates {
            w.bytes(l).bytes(v);
        }
        S::Commitment::from_wire(&self.call(w.0).await?)
    }

    async fn commitment(&self) -> Result<S::Commitment> {
        S::Commitment::from_wire(&self.call(op(OP_COMMITMENT).0).await?)
    }

    async fn lookup(&self, label: &[u8]) -> Result<S::LookupProof> {
        let mut w = op(OP_LOOKUP);
        w.bytes(label);
        S::LookupProof::from_wire(&self.call(w.0).await?)
    }

    async fn history(&self, label: &[u8], params: &S::HistoryParams) -> Result<S::HistoryProof> {
        let mut w = op(OP_HISTORY);
        w.bytes(label).bytes(&params.to_wire());
        S::HistoryProof::from_wire(&self.call(w.0).await?)
    }

    async fn audit(&self, prev_epoch: u64) -> Result<S::AuditProof> {
        let mut w = op(OP_AUDIT);
        w.u64(prev_epoch);
        S::AuditProof::from_wire(&self.call(w.0).await?)
    }

    fn last_server_ns(&self) -> Option<u64> {
        Some(self.last_server_ns.load(Ordering::Relaxed))
    }

    fn last_server_breakdown(&self) -> Vec<(String, u64)> {
        self.last_breakdown.lock().unwrap().clone()
    }

    /// The remote server's statistics (process memory and the directory's
    /// own); empty if the shard cannot be reached.
    async fn server_stats(&self) -> Vec<(String, u64)> {
        let Ok(resp) = self.call(op(OP_STATS).0).await else {
            return Vec::new();
        };
        let mut r = Reader(&resp);
        let mut out = Vec::new();
        let Ok(n) = r.u32() else { return out };
        for _ in 0..n {
            let (Ok(name), Ok(v)) = (
                r.bytes().map(|b| String::from_utf8_lossy(b).into_owned()),
                r.u64(),
            ) else {
                break;
            };
            out.push((name, v));
        }
        out
    }
}

#[async_trait]
impl<S: FastForwardScheme> FastForwardServer for RemoteShard<S> {
    async fn fast_forward_prove(&self, epoch: u64) -> Result<S::FastForwardProof> {
        let mut w = op(OP_FAST_FORWARD);
        w.u64(epoch);
        S::FastForwardProof::from_wire(&self.call(w.0).await?)
    }
}
