//! Running a shard on another machine, over gRPC.
//!
//! [`serve`] exposes any [`VkdServer`] as the `Shard` gRPC service
//! (`proto/shard.proto`); [`RemoteShard`] is a [`VkdServer`] that forwards
//! to it. Requests and results carry the scheme's [`Wire`] encodings as
//! bytes, so the payloads are exactly the proof sizes the benchmarks
//! report. Each reply carries the time the server spent computing it, so
//! callers can separate proving from network.
//!
//! Built for shards in other data centers as well as the same rack:
//!
//! * TLS is optional on both ends ([`server_tls`], [`client_tls`]); a
//!   plaintext shard suits a private network or a service mesh that
//!   terminates TLS itself.
//! * HTTP/2 flow-control windows are 64 MiB per connection and 16 MiB per
//!   stream. With tonic's 64 KB defaults a connection holds only a dozen
//!   ~5 KB lookup replies in flight, which capped the old Aegon cluster at
//!   ~960 lookups/s per connection at GCP round-trip times; across data
//!   centers (longer round trips) the cap would be lower still.
//! * Clients send HTTP/2 keepalives, so idle connections survive NATs and
//!   load balancers.
//!
//! A directory that supports fast-forward is served with
//! [`serve_fast_forward`], and a [`RemoteShard`] of a [`FastForwardScheme`]
//! forwards [`FastForwardServer::fast_forward_prove`] to it. Fast-forward
//! can instead run on a server of its own, apart from the shards: a
//! [`FastForwardBackend`] served with [`serve_fast_forward_prover`], which
//! a coordinator reaches through [`RemoteFastForward`].

use std::future::Future;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use prost::Message;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tokio_stream::StreamExt;
use tonic::transport::{Certificate, Channel, Endpoint, Identity, Server};
pub use tonic::transport::{ClientTlsConfig, ServerTlsConfig};
use tonic::{Request, Response, Status};

use crate::{
    FastForwardScheme, FastForwardServer, Label, Result, Value, VkdError, VkdScheme, VkdServer,
    Wire,
};

/// The generated gRPC types (documented in `proto/shard.proto`).
#[allow(missing_docs, clippy::all, clippy::pedantic)]
pub mod pb {
    tonic::include_proto!("sharded_kd.shard");
}
use pb::fast_forward_prover_client::FastForwardProverClient;
use pb::fast_forward_prover_server::{FastForwardProver, FastForwardProverServer};
use pb::shard_client::ShardClient;
use pb::shard_server::{Shard, ShardServer};

/// The largest message either side accepts: gRPC's own limit (a 32-bit
/// length). An AKD audit proof for a large epoch can reach hundreds of MB.
pub(crate) const MAX_MSG_BYTES: usize = u32::MAX as usize;
const CONNECTION_WINDOW: u32 = 64 << 20;
const STREAM_WINDOW: u32 = 16 << 20;
const MAX_STREAMS: u32 = 4096;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const KEEPALIVE: Duration = Duration::from_secs(30);
/// gRPC's per-message prefix (compression flag and length).
const GRPC_PREFIX: u64 = 5;
/// HTTP/2 connections per client: enough to spread decoding over the
/// server's connection tasks, few enough to stay cheap.
pub(crate) const MAX_CHANNELS: usize = 8;

pub(crate) fn io_err(e: impl std::fmt::Display) -> std::io::Error {
    std::io::Error::other(e.to_string())
}

/// A tuned endpoint for `addr` (`host:port`, or a URL), over TLS if `tls`
/// is given.
pub(crate) fn endpoint(
    addr: &str,
    tls: Option<ClientTlsConfig>,
) -> std::result::Result<Endpoint, String> {
    let url = if addr.contains("://") {
        addr.to_string()
    } else if tls.is_some() {
        format!("https://{addr}")
    } else {
        format!("http://{addr}")
    };
    let mut endpoint = Endpoint::from_shared(url)
        .map_err(|e| e.to_string())?
        .initial_connection_window_size(CONNECTION_WINDOW)
        .initial_stream_window_size(STREAM_WINDOW)
        .connect_timeout(CONNECT_TIMEOUT)
        .tcp_nodelay(true)
        .http2_keep_alive_interval(KEEPALIVE)
        .keep_alive_while_idle(true);
    if let Some(tls) = tls {
        endpoint = endpoint.tls_config(tls).map_err(|e| e.to_string())?;
    }
    Ok(endpoint)
}

/// A tuned server, over TLS if `tls` is given.
pub(crate) fn server(tls: Option<ServerTlsConfig>) -> std::io::Result<Server> {
    let mut server = Server::builder()
        .initial_connection_window_size(CONNECTION_WINDOW)
        .initial_stream_window_size(STREAM_WINDOW)
        .max_concurrent_streams(MAX_STREAMS);
    if let Some(tls) = tls {
        server = server.tls_config(tls).map_err(io_err)?;
    }
    Ok(server)
}

/// The connections `listener` accepts, with Nagle off. Accept errors (e.g. a
/// connection reset during the handshake, or running out of file
/// descriptors) are logged and skipped.
pub(crate) fn incoming(
    listener: TcpListener,
    who: &'static str,
) -> impl tokio_stream::Stream<Item = std::io::Result<tokio::net::TcpStream>> {
    tokio_stream::wrappers::TcpListenerStream::new(listener).filter_map(move |s| {
        match s.and_then(|s| s.set_nodelay(true).map(|()| s)) {
            Ok(s) => Some(Ok(s)),
            Err(e) => {
                eprintln!("{who}: accept failed: {e}");
                None
            }
        }
    })
}

/// What a shard reported about one request: the time it spent computing
/// the reply, and that time by part (lookup, history, fast-forward).
#[derive(Clone, Debug, Default)]
pub struct ShardReply {
    /// Server compute time.
    pub server_ns: u64,
    /// The directory's per-part server times.
    pub breakdown: Vec<(String, u64)>,
}

tokio::task_local! {
    static TRACE: std::cell::RefCell<Option<ShardReply>>;
}

/// Runs `f` and returns what the last [`RemoteShard`] request made within
/// it, on the same task, reported. Unlike
/// [`VkdServer::last_server_ns`], correct when many requests run at once
/// (a coordinator serving concurrent lookups). Requests `f` spawns onto
/// other tasks are not seen.
pub async fn traced<F: Future>(f: F) -> (F::Output, Option<ShardReply>) {
    TRACE
        .scope(std::cell::RefCell::new(None), async {
            let out = f.await;
            (out, TRACE.with(|t| t.borrow_mut().take()))
        })
        .await
}

/// Server TLS from a PEM certificate chain and its private key.
pub fn server_tls(
    cert: impl AsRef<Path>,
    key: impl AsRef<Path>,
) -> std::io::Result<ServerTlsConfig> {
    let identity = Identity::from_pem(std::fs::read(cert)?, std::fs::read(key)?);
    Ok(ServerTlsConfig::new().identity(identity))
}

/// Client TLS trusting the PEM CA certificate at `ca`. `domain` overrides
/// the name checked against the server's certificate (default: the host in
/// the shard's address).
pub fn client_tls(ca: impl AsRef<Path>, domain: Option<&str>) -> std::io::Result<ClientTlsConfig> {
    let mut tls = ClientTlsConfig::new().ca_certificate(Certificate::from_pem(std::fs::read(ca)?));
    if let Some(d) = domain {
        tls = tls.domain_name(d);
    }
    Ok(tls)
}

// ---------- server ----------------------------------------------------

/// What a served directory answers beyond [`VkdServer`].
#[async_trait]
trait Handler: Send + Sync + 'static {
    type D: VkdServer;
    fn dir(&self) -> &Self::D;
    async fn fast_forward(&self, epoch: u64) -> Result<Vec<u8>>;
}

struct Plain<D>(Arc<D>);
struct WithFastForward<D>(Arc<D>);

#[async_trait]
impl<D: VkdServer> Handler for Plain<D> {
    type D = D;
    fn dir(&self) -> &D {
        &self.0
    }
    async fn fast_forward(&self, _: u64) -> Result<Vec<u8>> {
        Err(VkdError::Invalid(
            "this directory does not support fast-forward".into(),
        ))
    }
}

#[async_trait]
impl<D: FastForwardServer> Handler for WithFastForward<D> {
    type D = D;
    fn dir(&self) -> &D {
        &self.0
    }
    async fn fast_forward(&self, epoch: u64) -> Result<Vec<u8>> {
        Ok(self.0.fast_forward_prove(epoch).await?.to_wire())
    }
}

struct Service<H>(Arc<H>);

fn stats(v: Vec<(String, u64)>) -> Vec<pb::Stat> {
    v.into_iter()
        .map(|(name, value)| pb::Stat { name, value })
        .collect()
}

fn status(e: VkdError) -> Status {
    match e {
        VkdError::Decode(_) => Status::invalid_argument(e.to_string()),
        _ => Status::internal(e.to_string()),
    }
}

impl<H: Handler> Service<H> {
    /// Runs one request, timing it; `breakdown` adds the directory's
    /// per-part server times (lookup, history, fast-forward).
    async fn reply(
        &self,
        breakdown: bool,
        f: impl Future<Output = Result<Vec<u8>>>,
    ) -> std::result::Result<Response<pb::Reply>, Status> {
        self.reply_with_epochs(breakdown, async { Ok((f.await?, Vec::new())) })
            .await
    }

    /// [`Self::reply`] for a result that also lists epochs (history).
    async fn reply_with_epochs(
        &self,
        breakdown: bool,
        f: impl Future<Output = Result<(Vec<u8>, Vec<u64>)>>,
    ) -> std::result::Result<Response<pb::Reply>, Status> {
        let t = Instant::now();
        let (payload, epochs) = f.await.map_err(status)?;
        let server_ns = t.elapsed().as_nanos() as u64;
        let breakdown = if breakdown {
            stats(self.0.dir().last_server_breakdown())
        } else {
            Vec::new()
        };
        Ok(Response::new(pb::Reply {
            payload,
            server_ns,
            breakdown,
            epochs,
        }))
    }
}

type Rpc<T> = std::result::Result<Response<T>, Status>;

#[async_trait]
impl<H: Handler> Shard for Service<H> {
    async fn commitment(&self, _: Request<pb::Empty>) -> Rpc<pb::Reply> {
        let dir = self.0.dir();
        self.reply(false, async { Ok(dir.commitment().await?.to_wire()) })
            .await
    }

    async fn publish(&self, req: Request<pb::PublishRequest>) -> Rpc<pb::Reply> {
        let updates = req
            .into_inner()
            .updates
            .into_iter()
            .map(|u| (u.label, u.value))
            .collect();
        let dir = self.0.dir();
        // With the directory's time by part (`last_server_breakdown`).
        self.reply(true, async { Ok(dir.publish(updates).await?.to_wire()) })
            .await
    }

    async fn lookup(&self, req: Request<pb::LookupRequest>) -> Rpc<pb::Reply> {
        let label = req.into_inner().label;
        let dir = self.0.dir();
        self.reply(true, async { Ok(dir.lookup(&label).await?.to_wire()) })
            .await
    }

    async fn history(&self, req: Request<pb::HistoryRequest>) -> Rpc<pb::Reply> {
        let req = req.into_inner();
        let dir = self.0.dir();
        self.reply_with_epochs(true, async {
            type S<H> = <<H as Handler>::D as VkdServer>::Scheme;
            let params = <S<H> as VkdScheme>::HistoryParams::from_wire(&req.params)?;
            let proof = dir.history(&req.label, &params).await?;
            let epochs = match req.current_epoch {
                0 => Vec::new(),
                now => S::<H>::history_epochs(&proof, now),
            };
            Ok((proof.to_wire(), epochs))
        })
        .await
    }

    async fn audit(&self, req: Request<pb::AuditRequest>) -> Rpc<pb::Reply> {
        let prev = req.into_inner().prev_epoch;
        let dir = self.0.dir();
        self.reply(false, async { Ok(dir.audit(prev).await?.to_wire()) })
            .await
    }

    async fn fast_forward(&self, req: Request<pb::FastForwardRequest>) -> Rpc<pb::Reply> {
        let epoch = req.into_inner().epoch;
        self.reply(true, self.0.fast_forward(epoch)).await
    }

    async fn cpu(&self, _: Request<pb::Empty>) -> Rpc<pb::StatsReply> {
        Ok(Response::new(pb::StatsReply {
            stats: stats(crate::memwatch::cpu_counters()),
        }))
    }

    async fn stats(&self, _: Request<pb::Empty>) -> Rpc<pb::StatsReply> {
        // The server's memory since the previous stats request (see
        // `memwatch`), then the directory's own stats.
        let mut v = crate::memwatch::take();
        v.extend(self.0.dir().server_stats().await);
        Ok(Response::new(pb::StatsReply { stats: stats(v) }))
    }
}

/// Serves `dir` on `listener` until the process exits, over TLS if `tls`
/// is given. Accept errors (e.g. a connection reset during the handshake,
/// or running out of file descriptors) are logged and do not stop the
/// server.
pub async fn serve<D: VkdServer>(
    dir: Arc<D>,
    listener: TcpListener,
    tls: Option<ServerTlsConfig>,
) -> std::io::Result<()> {
    serve_with(Plain(dir), listener, tls).await
}

/// Like [`serve`], for a directory that also answers fast-forward requests.
pub async fn serve_fast_forward<D: FastForwardServer>(
    dir: Arc<D>,
    listener: TcpListener,
    tls: Option<ServerTlsConfig>,
) -> std::io::Result<()> {
    serve_with(WithFastForward(dir), listener, tls).await
}

async fn serve_with<H: Handler>(
    handler: H,
    listener: TcpListener,
    tls: Option<ServerTlsConfig>,
) -> std::io::Result<()> {
    crate::memwatch::start();
    let service = ShardServer::new(Service(Arc::new(handler)))
        .max_decoding_message_size(MAX_MSG_BYTES)
        .max_encoding_message_size(MAX_MSG_BYTES);
    server(tls)?
        .add_service(service)
        .serve_with_incoming(incoming(listener, "shard"))
        .await
        .map_err(io_err)
}

// ---------- client ----------------------------------------------------

/// A shard on another machine.
///
/// Requests are spread round-robin over a few HTTP/2 connections, at most
/// `max_conns` in flight at once. A connection that breaks reconnects on
/// the next request. Requests have no timeout: a shard that stops
/// responding stalls its callers, which benchmarks detect by watching
/// progress rather than by failing a request.
pub struct RemoteShard<S: VkdScheme> {
    addr: String,
    /// `None` for a coordinator's client, which never verifies.
    pp: Option<S::PublicParams>,
    clients: Vec<ShardClient<Channel>>,
    next: AtomicUsize,
    permits: Semaphore,
    last_server_ns: AtomicU64,
    last_response_bytes: AtomicU64,
    last_breakdown: std::sync::Mutex<Vec<(String, u64)>>,
    bytes_sent: AtomicU64,
    bytes_received: AtomicU64,
}

impl<S: VkdScheme> RemoteShard<S> {
    /// A plaintext client for the shard at `addr` (`host:port`, or a URL),
    /// with at most `max_conns` requests in flight. `pp` are the shard's
    /// public parameters, which the caller obtains out of band (e.g. the
    /// published VRF key).
    pub async fn connect(
        addr: impl ToString,
        pp: S::PublicParams,
        max_conns: usize,
    ) -> Result<Self> {
        Self::connect_with(addr, pp, max_conns, None).await
    }

    /// [`Self::connect`], over TLS if `tls` is given.
    pub async fn connect_with(
        addr: impl ToString,
        pp: S::PublicParams,
        max_conns: usize,
        tls: Option<ClientTlsConfig>,
    ) -> Result<Self> {
        Self::open(addr, Some(pp), max_conns, tls).await
    }

    /// A client for a coordinator, which forwards requests and assembles
    /// proofs but never verifies, so needs no public parameters (for Aegon,
    /// an SRS and IVC setup). Its [`VkdServer::public_params`] panics, and
    /// so does [`ShardedDirectory::params`](crate::ShardedDirectory::params)
    /// over it.
    pub async fn connect_unverified(
        addr: impl ToString,
        max_conns: usize,
        tls: Option<ClientTlsConfig>,
    ) -> Result<Self> {
        Self::open(addr, None, max_conns, tls).await
    }

    async fn open(
        addr: impl ToString,
        pp: Option<S::PublicParams>,
        max_conns: usize,
        tls: Option<ClientTlsConfig>,
    ) -> Result<Self> {
        let addr = addr.to_string();
        let err = |e: &dyn std::fmt::Display| VkdError::Directory(format!("shard {addr}: {e}"));
        let endpoint = endpoint(&addr, tls).map_err(|e| err(&e))?;
        let max_conns = max_conns.max(1);
        let mut clients = Vec::new();
        for _ in 0..max_conns.min(MAX_CHANNELS) {
            let channel = endpoint.connect().await.map_err(|e| err(&e))?;
            clients.push(
                ShardClient::new(channel)
                    .max_decoding_message_size(MAX_MSG_BYTES)
                    .max_encoding_message_size(MAX_MSG_BYTES),
            );
        }
        let shard = Self {
            addr,
            pp,
            clients,
            next: AtomicUsize::new(0),
            permits: Semaphore::new(max_conns),
            last_server_ns: AtomicU64::new(0),
            last_response_bytes: AtomicU64::new(0),
            last_breakdown: Default::default(),
            bytes_sent: AtomicU64::new(0),
            bytes_received: AtomicU64::new(0),
        };
        shard.commitment().await?; // fail fast if it does not answer
        Ok(shard)
    }

    /// Size of the most recent reply on the wire (gRPC message).
    pub fn last_response_bytes(&self) -> u64 {
        self.last_response_bytes.load(Ordering::Relaxed)
    }

    /// Bytes sent to and received from this shard so far, as gRPC messages
    /// (5-byte prefix included; HTTP/2 frame and header overhead, tens of
    /// bytes per call, is not counted). For per-publish network cost: read
    /// before and after.
    pub fn bytes_transferred(&self) -> (u64, u64) {
        (
            self.bytes_sent.load(Ordering::Relaxed),
            self.bytes_received.load(Ordering::Relaxed),
        )
    }

    fn client(&self) -> ShardClient<Channel> {
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.clients.len();
        self.clients[i].clone()
    }

    fn status(&self, s: Status) -> VkdError {
        VkdError::Directory(format!("shard {}: {}", self.addr, s.message()))
    }

    /// Sends one request and returns its reply's payload, recording sizes
    /// and server times.
    async fn call<Req, F, Fut>(&self, req: Req, rpc: F) -> Result<Vec<u8>>
    where
        Req: Message,
        F: FnOnce(ShardClient<Channel>, Request<Req>) -> Fut,
        Fut: Future<Output = std::result::Result<Response<pb::Reply>, Status>>,
    {
        Ok(self.call_with_epochs(req, rpc).await?.0)
    }

    /// [`Self::call`], also returning the reply's epochs.
    async fn call_with_epochs<Req, F, Fut>(&self, req: Req, rpc: F) -> Result<(Vec<u8>, Vec<u64>)>
    where
        Req: Message,
        F: FnOnce(ShardClient<Channel>, Request<Req>) -> Fut,
        Fut: Future<Output = std::result::Result<Response<pb::Reply>, Status>>,
    {
        let _permit = self.permits.acquire().await.expect("semaphore closed");
        let sent = req.encoded_len() as u64 + GRPC_PREFIX;
        let reply = rpc(self.client(), Request::new(req))
            .await
            .map_err(|s| self.status(s))?
            .into_inner();
        let received = reply.encoded_len() as u64 + GRPC_PREFIX;
        self.bytes_sent.fetch_add(sent, Ordering::Relaxed);
        self.bytes_received.fetch_add(received, Ordering::Relaxed);
        self.last_response_bytes.store(received, Ordering::Relaxed);
        self.last_server_ns
            .store(reply.server_ns, Ordering::Relaxed);
        let breakdown: Vec<(String, u64)> = reply
            .breakdown
            .into_iter()
            .map(|s| (s.name, s.value))
            .collect();
        let _ = TRACE.try_with(|t| {
            *t.borrow_mut() = Some(ShardReply {
                server_ns: reply.server_ns,
                breakdown: breakdown.clone(),
            })
        });
        *self.last_breakdown.lock().unwrap() = breakdown;
        Ok((reply.payload, reply.epochs))
    }

    /// The shard's lookup proof for `label`, still encoded: for a
    /// coordinator that forwards it without decoding.
    pub async fn lookup_bytes(&self, label: &[u8]) -> Result<Vec<u8>> {
        let req = pb::LookupRequest {
            label: label.to_vec(),
        };
        self.call(req, |mut c, r| async move { c.lookup(r).await })
            .await
    }

    /// The shard's history proof, still encoded, and the epochs whose
    /// commitments it needs (`VkdScheme::history_epochs` at `current`, the
    /// shard's current epoch, which must be non-zero).
    pub async fn history_bytes(
        &self,
        label: &[u8],
        params: &S::HistoryParams,
        current: u64,
    ) -> Result<(Vec<u8>, Vec<u64>)> {
        let req = pb::HistoryRequest {
            label: label.to_vec(),
            params: params.to_wire(),
            current_epoch: current,
        };
        self.call_with_epochs(req, |mut c, r| async move { c.history(r).await })
            .await
    }
}

#[async_trait]
impl<S: VkdScheme> VkdServer for RemoteShard<S> {
    type Scheme = S;

    fn public_params(&self) -> S::PublicParams {
        self.pp
            .clone()
            .expect("a shard client connected without public parameters (connect_unverified)")
    }

    async fn publish(&self, updates: Vec<(Label, Value)>) -> Result<S::Commitment> {
        let req = pb::PublishRequest {
            updates: updates
                .into_iter()
                .map(|(label, value)| pb::Update { label, value })
                .collect(),
        };
        let out = self
            .call(req, |mut c, r| async move { c.publish(r).await })
            .await?;
        S::Commitment::from_wire(&out)
    }

    async fn commitment(&self) -> Result<S::Commitment> {
        let out = self
            .call(
                pb::Empty {},
                |mut c, r| async move { c.commitment(r).await },
            )
            .await?;
        S::Commitment::from_wire(&out)
    }

    async fn lookup(&self, label: &[u8]) -> Result<S::LookupProof> {
        let req = pb::LookupRequest {
            label: label.to_vec(),
        };
        let out = self
            .call(req, |mut c, r| async move { c.lookup(r).await })
            .await?;
        S::LookupProof::from_wire(&out)
    }

    async fn history(&self, label: &[u8], params: &S::HistoryParams) -> Result<S::HistoryProof> {
        let req = pb::HistoryRequest {
            label: label.to_vec(),
            params: params.to_wire(),
            current_epoch: 0,
        };
        let out = self
            .call(req, |mut c, r| async move { c.history(r).await })
            .await?;
        S::HistoryProof::from_wire(&out)
    }

    async fn audit(&self, prev_epoch: u64) -> Result<S::AuditProof> {
        let req = pb::AuditRequest { prev_epoch };
        let out = self
            .call(req, |mut c, r| async move { c.audit(r).await })
            .await?;
        S::AuditProof::from_wire(&out)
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
        self.server_stats_inner().await
    }
}

impl<S: VkdScheme> RemoteShard<S> {
    /// The shard machine's cumulative CPU counters (see
    /// [`crate::memwatch::cpu_counters`]). Bypasses the request limit, so
    /// it is answered promptly under load.
    pub async fn cpu_counters(&self) -> Result<Vec<(String, u64)>> {
        let r = self
            .client()
            .cpu(pb::Empty {})
            .await
            .map_err(|s| self.status(s))?;
        Ok(r.into_inner()
            .stats
            .into_iter()
            .map(|s| (s.name, s.value))
            .collect())
    }

    async fn server_stats_inner(&self) -> Vec<(String, u64)> {
        let _permit = self.permits.acquire().await.expect("semaphore closed");
        match self.client().stats(pb::Empty {}).await {
            Ok(r) => r
                .into_inner()
                .stats
                .into_iter()
                .map(|s| (s.name, s.value))
                .collect(),
            Err(_) => Vec::new(),
        }
    }
}

#[async_trait]
impl<S: FastForwardScheme> FastForwardServer for RemoteShard<S> {
    async fn fast_forward_prove(&self, epoch: u64) -> Result<S::FastForwardProof> {
        let req = pb::FastForwardRequest { epoch };
        let out = self
            .call(req, |mut c, r| async move { c.fast_forward(r).await })
            .await?;
        S::FastForwardProof::from_wire(&out)
    }
}

// ---------- fast-forward apart from the shards ------------------------

/// Fast-forward proofs for every shard, computed apart from the shards
/// (e.g. on a server of its own that follows the published commitments).
#[async_trait]
pub trait FastForwardBackend<S: FastForwardScheme>: Send + Sync + 'static {
    /// Shard `shard`'s proof for its epoch `epoch`, and the time spent by
    /// part.
    async fn fast_forward_prove(
        &self,
        shard: u32,
        epoch: u64,
    ) -> Result<(S::FastForwardProof, Vec<(String, u64)>)>;
}

struct ProverService<S, B>(Arc<B>, std::marker::PhantomData<fn() -> S>);

#[async_trait]
impl<S: FastForwardScheme, B: FastForwardBackend<S>> FastForwardProver for ProverService<S, B> {
    async fn prove(&self, req: Request<pb::ProveRequest>) -> Rpc<pb::Reply> {
        let req = req.into_inner();
        let t = Instant::now();
        let (proof, parts) = self
            .0
            .fast_forward_prove(req.shard, req.epoch)
            .await
            .map_err(status)?;
        Ok(Response::new(pb::Reply {
            payload: proof.to_wire(),
            server_ns: t.elapsed().as_nanos() as u64,
            breakdown: stats(parts),
            epochs: Vec::new(),
        }))
    }

    async fn stats(&self, _: Request<pb::Empty>) -> Rpc<pb::StatsReply> {
        Ok(Response::new(pb::StatsReply {
            stats: stats(crate::memwatch::take()),
        }))
    }
}

/// Serves `backend` as the `FastForwardProver` gRPC service on `listener`
/// until the process exits, over TLS if `tls` is given.
pub async fn serve_fast_forward_prover<S: FastForwardScheme, B: FastForwardBackend<S>>(
    backend: Arc<B>,
    listener: TcpListener,
    tls: Option<ServerTlsConfig>,
) -> std::io::Result<()> {
    crate::memwatch::start();
    let service =
        FastForwardProverServer::new(ProverService::<S, B>(backend, std::marker::PhantomData))
            .max_decoding_message_size(MAX_MSG_BYTES)
            .max_encoding_message_size(MAX_MSG_BYTES);
    server(tls)?
        .add_service(service)
        .serve_with_incoming(incoming(listener, "fast-forward prover"))
        .await
        .map_err(io_err)
}

/// A [`FastForwardBackend`] on another machine (see
/// [`serve_fast_forward_prover`]). Connects lazily, so it can be created
/// before the prover is up. Like [`RemoteShard`], a request made within
/// [`traced`] reports the prover's time and parts.
pub struct RemoteFastForward<S: FastForwardScheme> {
    addr: String,
    client: FastForwardProverClient<Channel>,
    _s: std::marker::PhantomData<fn() -> S>,
}

impl<S: FastForwardScheme> RemoteFastForward<S> {
    /// The prover process's memory since the previous call (see
    /// [`crate::memwatch::take`]); empty if it cannot be reached. Read
    /// between measurements.
    pub async fn server_stats(&self) -> Vec<(String, u64)> {
        match self.client.clone().stats(pb::Empty {}).await {
            Ok(r) => r
                .into_inner()
                .stats
                .into_iter()
                .map(|s| (s.name, s.value))
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    /// A client for the prover at `addr` (`host:port`, or a URL), over TLS
    /// if `tls` is given.
    pub fn connect_lazy(addr: impl ToString, tls: Option<ClientTlsConfig>) -> Result<Self> {
        let addr = addr.to_string();
        let channel = endpoint(&addr, tls)
            .map_err(|e| VkdError::Directory(format!("fast-forward prover {addr}: {e}")))?
            .connect_lazy();
        Ok(Self {
            addr,
            client: FastForwardProverClient::new(channel)
                .max_decoding_message_size(MAX_MSG_BYTES)
                .max_encoding_message_size(MAX_MSG_BYTES),
            _s: std::marker::PhantomData,
        })
    }
}

#[async_trait]
impl<S: FastForwardScheme> FastForwardBackend<S> for RemoteFastForward<S> {
    async fn fast_forward_prove(
        &self,
        shard: u32,
        epoch: u64,
    ) -> Result<(S::FastForwardProof, Vec<(String, u64)>)> {
        let reply = self
            .client
            .clone()
            .prove(pb::ProveRequest { shard, epoch })
            .await
            .map_err(|s| {
                VkdError::Directory(format!(
                    "fast-forward prover {}: {}",
                    self.addr,
                    s.message()
                ))
            })?
            .into_inner();
        let breakdown: Vec<(String, u64)> = reply
            .breakdown
            .into_iter()
            .map(|s| (s.name, s.value))
            .collect();
        let _ = TRACE.try_with(|t| {
            *t.borrow_mut() = Some(ShardReply {
                server_ns: reply.server_ns,
                breakdown: breakdown.clone(),
            })
        });
        Ok((S::FastForwardProof::from_wire(&reply.payload)?, breakdown))
    }
}
