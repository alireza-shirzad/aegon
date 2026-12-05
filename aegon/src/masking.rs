// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Masking packages for zero-knowledge (value-side) openings.
//!
//! Every hiding opening consumes one opening-point-agnostic *masking
//! package* (`KZHKMaskingPackage`). Building one is a Pedersen MSM, so a
//! dictionary can take that work off its lookup path:
//!
//! * [`MaskingPool`]: in-process background producers (the default).
//! * [`MaskingServer`]: a standalone server that pre-builds packages and
//!   hands them out over gRPC. It never sees the opening point, the
//!   polynomial, or any dictionary secret.
//! * [`MaskingSet`]: masking servers **on demand**. A dictionary holds a
//!   set it can grow and shrink at runtime, draws packages from the
//!   members round-robin, drops a member that keeps failing, and
//!   generates packages inline when the set is empty. A masking server
//!   can serve any number of dictionaries built from the same SRS.
//! * [`MaskingControl`](proto::masking_control_server::MaskingControl):
//!   the gRPC service a dictionary hosts so masking servers (or an
//!   operator) can attach and detach at runtime ([`serve_control`],
//!   [`attach`], [`detach`], [`list`]).
//!
//! Wire encoding is `serialize_uncompressed`: a package is consumed
//! immediately, so deserialisation speed matters more than size.
//!
//! Every connection is gRPC with the same settings as the shards'
//! (`sharded_kd::remote`): 64 MiB / 16 MiB HTTP/2 windows, keepalives, and
//! optional TLS. Servers take a [`ServerTlsConfig`]; clients use TLS for
//! `https://` endpoints, trusting the CA given to [`set_client_tls`] (or
//! the system's roots).

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use ark_ec::pairing::Pairing;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use tokio::sync::mpsc;
use tonic::transport::{Channel, Endpoint, Server};
pub use tonic::transport::{ClientTlsConfig, ServerTlsConfig};
use tonic::{Request, Response, Status};

use super::error::AegonError;
use super::types::AegonPcs;

// Generated tonic code for `aegon.masking.v1`.
// Generated code carries no rustdoc; the crate-level `deny(missing_docs)`
// cannot be satisfied for types we do not author.
#[allow(missing_docs)]
pub mod proto {
    tonic::include_proto!("aegon.masking.v1");
}

use proto::masking_control_client::MaskingControlClient;
use proto::masking_control_server::{MaskingControl, MaskingControlServer};
use proto::masking_service_client::MaskingServiceClient;
use proto::masking_service_server::{MaskingService, MaskingServiceServer};
use proto::{
    ControlRequest, ControlResponse, InfoRequest, InfoResponse, ListRequest, MaskingPackageRequest,
    MaskingPackageResponse,
};

// ---------- wire encoding helpers --------------------------------------

fn encode<T: CanonicalSerialize>(t: &T) -> Result<Vec<u8>, AegonError> {
    let mut buf = Vec::with_capacity(t.uncompressed_size());
    t.serialize_uncompressed(&mut buf)
        .map_err(|e| AegonError::Config(format!("masking encode: {e}")))?;
    Ok(buf)
}

fn decode<T: CanonicalDeserialize>(bytes: &[u8]) -> Result<T, AegonError> {
    T::deserialize_uncompressed_unchecked(bytes)
        .map_err(|e| AegonError::Config(format!("masking decode: {e}")))
}

fn err_to_status(e: AegonError) -> Status {
    Status::internal(format!("{e}"))
}

fn status_to_err(s: Status) -> AegonError {
    AegonError::Config(format!("masking grpc: {} ({})", s.message(), s.code()))
}

// Packages are KZH-k sparse vectors with ~`k · N^{1/k}` non-zero
// coefficients; a generous cap removes size pressure as `num_vars` grows.
const MAX_MSG_BYTES: usize = 8 * 1024 * 1024 * 1024;

const CONNECTION_WINDOW: u32 = 64 << 20;
const STREAM_WINDOW: u32 = 16 << 20;
const MAX_STREAMS: u32 = 4096;
const KEEPALIVE: Duration = Duration::from_secs(30);

static CLIENT_TLS: std::sync::OnceLock<ClientTlsConfig> = std::sync::OnceLock::new();

/// Trust `tls` (e.g. a private CA) for every `https://` masking server and
/// masking-control endpoint this process connects to. Call once, before
/// connecting; without it `https://` endpoints are checked against the
/// system's root certificates.
pub fn set_client_tls(tls: ClientTlsConfig) -> Result<(), AegonError> {
    CLIENT_TLS
        .set(tls)
        .map_err(|_| AegonError::Config("masking client TLS already set".into()))
}

/// Server TLS from a PEM certificate chain and its private key.
pub fn server_tls_from_pem(
    cert: impl AsRef<std::path::Path>,
    key: impl AsRef<std::path::Path>,
) -> std::io::Result<ServerTlsConfig> {
    let identity = tonic::transport::Identity::from_pem(std::fs::read(cert)?, std::fs::read(key)?);
    Ok(ServerTlsConfig::new().identity(identity))
}

/// Client TLS trusting the PEM CA certificate at `ca`.
pub fn client_tls_from_pem(ca: impl AsRef<std::path::Path>) -> std::io::Result<ClientTlsConfig> {
    let ca = tonic::transport::Certificate::from_pem(std::fs::read(ca)?);
    Ok(ClientTlsConfig::new().ca_certificate(ca))
}

/// A tuned client endpoint for `url`, with TLS if it is `https://`.
fn tuned_endpoint(url: &str) -> Result<Endpoint, AegonError> {
    let err =
        |e: &dyn std::fmt::Display| AegonError::Config(format!("masking endpoint '{url}': {e}"));
    let mut ep = Endpoint::from_shared(url.to_string())
        .map_err(|e| err(&e))?
        .initial_connection_window_size(CONNECTION_WINDOW)
        .initial_stream_window_size(STREAM_WINDOW)
        .connect_timeout(FETCH_TIMEOUT)
        .tcp_nodelay(true)
        .http2_keep_alive_interval(KEEPALIVE)
        .keep_alive_while_idle(true);
    if url.starts_with("https://") {
        let tls = CLIENT_TLS
            .get()
            .cloned()
            .unwrap_or_else(|| ClientTlsConfig::new().with_native_roots());
        ep = ep.tls_config(tls).map_err(|e| err(&e))?;
    }
    Ok(ep)
}

/// A tuned server, with TLS if given.
fn server(tls: Option<ServerTlsConfig>) -> Result<Server, tonic::transport::Error> {
    let mut b = Server::builder()
        .initial_connection_window_size(CONNECTION_WINDOW)
        .initial_stream_window_size(STREAM_WINDOW)
        .max_concurrent_streams(MAX_STREAMS)
        .tcp_nodelay(true);
    if let Some(tls) = tls {
        b = b.tls_config(tls)?;
    }
    Ok(b)
}

/// How long a dictionary waits for one package from a masking server
/// before counting the attempt as a failure.
const FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// Consecutive failures after which a [`MaskingSet`] drops a member.
const MAX_CONSECUTIVE_FAILURES: u32 = 3;
/// Most packages one request may ask for (a history proof needs about four
/// per value change it shows).
const MAX_PACKAGES_PER_REQUEST: u32 = 64;

// ---------- masking server --------------------------------------------

/// Server side: a producer queue plus the `MaskingService` handler.
/// Build with [`Self::new`], bind with [`Self::serve`].
pub struct MaskingServer<E, P>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    rx: Arc<tokio::sync::Mutex<mpsc::Receiver<P::MaskingPackage>>>,
    num_vars: u32,
    srs_id: String,
    /// Packages built and the time spent building them.
    built: Arc<(AtomicU64, AtomicU64)>,
    /// Packages served, how many of them had to be waited for, and the
    /// total wait (ns).
    served: Arc<[AtomicU64; 3]>,
}

/// A masking server's counters ([`MaskingClient::stats`]): packages built
/// and the time spent building them (summed over producers), packages
/// served, and how many of those were not ready when asked for, with the
/// total time spent waiting for them. Waits mean the producers are not
/// keeping up with demand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaskingServerStats {
    /// Packages built so far.
    pub packages_built: u64,
    /// Time spent building them (ns, summed over producers).
    pub build_ns: u64,
    /// Packages handed out.
    pub packages_served: u64,
    /// Of those, packages that were not ready when asked for.
    pub packages_waited: u64,
    /// Total time spent waiting for them (ns).
    pub wait_ns: u64,
}

impl std::ops::Add for MaskingServerStats {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            packages_built: self.packages_built + o.packages_built,
            build_ns: self.build_ns + o.build_ns,
            packages_served: self.packages_served + o.packages_served,
            packages_waited: self.packages_waited + o.packages_waited,
            wait_ns: self.wait_ns + o.wait_ns,
        }
    }
}

impl<E, P> MaskingServer<E, P>
where
    E: Pairing + Send + Sync + 'static,
    P: AegonPcs<E> + Send + Sync + 'static,
    P::ProverParam: Send + Sync + 'static,
    P::MaskingPackage: CanonicalSerialize + Send + Sync + 'static,
    E::ScalarField: Send + Sync + 'static,
{
    /// Start `producer_count` producers building packages for `num_vars`
    /// against `prover_param` into a bounded queue of `queue_size`.
    /// `srs_id` ([`crate::srs::srs_id`] of the matching verifier key) is
    /// reported to dictionaries so they can refuse a mismatched server.
    ///
    /// Producers run on `spawn_blocking`: building a package is an MSM.
    /// Must be called within a tokio runtime.
    pub fn new(
        prover_param: Arc<P::ProverParam>,
        num_vars: usize,
        srs_id: String,
        queue_size: usize,
        producer_count: usize,
    ) -> Self {
        let (tx, rx) = mpsc::channel::<P::MaskingPackage>(queue_size.max(1));
        let built = Arc::new((AtomicU64::new(0), AtomicU64::new(0)));
        for worker in 0..producer_count.max(1) {
            let pp = Arc::clone(&prover_param);
            let tx = tx.clone();
            let built = Arc::clone(&built);
            tokio::spawn(async move {
                loop {
                    let pp = Arc::clone(&pp);
                    let pkg = match tokio::task::spawn_blocking(move || {
                        let t = std::time::Instant::now();
                        let r = <P as aegon_crypto::pcs::PolynomialCommitmentScheme<E>>::
                            generate_masking_package(pp.as_ref(), num_vars);
                        (r, t.elapsed().as_nanos() as u64)
                    })
                    .await
                    {
                        Ok((Ok(pkg), ns)) => {
                            built.0.fetch_add(1, Ordering::Relaxed);
                            built.1.fetch_add(ns, Ordering::Relaxed);
                            pkg
                        }
                        Ok((Err(e), _)) => {
                            eprintln!("masking producer {worker}: PCS error {e:?}");
                            tokio::time::sleep(Duration::from_millis(250)).await;
                            continue;
                        }
                        Err(e) => {
                            eprintln!("masking producer {worker}: join error {e}");
                            tokio::time::sleep(Duration::from_millis(250)).await;
                            continue;
                        }
                    };
                    // Waits while the queue is full; a closed channel
                    // means the server is shutting down.
                    if tx.send(pkg).await.is_err() {
                        return;
                    }
                }
            });
        }
        Self {
            rx: Arc::new(tokio::sync::Mutex::new(rx)),
            num_vars: num_vars as u32,
            srs_id,
            built,
            served: Arc::new(Default::default()),
        }
    }

    /// Serve gRPC on `addr` until the runtime shuts down, over TLS if
    /// `tls` is given (plaintext suits a private network: the callers are
    /// the operator's own dictionary servers).
    pub async fn serve(
        self,
        addr: std::net::SocketAddr,
        tls: Option<ServerTlsConfig>,
    ) -> Result<(), tonic::transport::Error> {
        let svc = MaskingServiceServer::new(self)
            .max_decoding_message_size(MAX_MSG_BYTES)
            .max_encoding_message_size(MAX_MSG_BYTES);
        server(tls)?.add_service(svc).serve(addr).await
    }
}

#[tonic::async_trait]
impl<E, P> MaskingService for MaskingServer<E, P>
where
    E: Pairing + Send + Sync + 'static,
    P: AegonPcs<E> + Send + Sync + 'static,
    P::MaskingPackage: CanonicalSerialize + Send + Sync + 'static,
    E::ScalarField: Send + Sync + 'static,
{
    async fn get_masking_package(
        &self,
        req: Request<MaskingPackageRequest>,
    ) -> Result<Response<MaskingPackageResponse>, Status> {
        let req = req.into_inner();
        if req.num_vars != self.num_vars {
            return Err(Status::failed_precondition(format!(
                "masking server serves num_vars={} but client requested {}",
                self.num_vars, req.num_vars
            )));
        }
        let count = req.count.clamp(1, MAX_PACKAGES_PER_REQUEST);
        let pkgs = {
            let mut rx = self.rx.lock().await;
            let mut pkgs = Vec::with_capacity(count as usize);
            let closed = || Status::unavailable("masking queue closed");
            for _ in 0..count {
                let pkg = match rx.try_recv() {
                    Ok(p) => p,
                    Err(mpsc::error::TryRecvError::Empty) => {
                        // Not built yet: the producers are behind.
                        let t = std::time::Instant::now();
                        let p = rx.recv().await.ok_or_else(closed)?;
                        self.served[1].fetch_add(1, Ordering::Relaxed);
                        self.served[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        p
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => return Err(closed()),
                };
                self.served[0].fetch_add(1, Ordering::Relaxed);
                pkgs.push(pkg);
            }
            pkgs
        };
        let mut bytes = pkgs
            .iter()
            .map(encode)
            .collect::<Result<Vec<_>, _>>()
            .map_err(err_to_status)?;
        Ok(Response::new(if count == 1 {
            MaskingPackageResponse {
                package_uncompressed: bytes.pop().expect("one package"),
                packages_uncompressed: Vec::new(),
            }
        } else {
            MaskingPackageResponse {
                package_uncompressed: Vec::new(),
                packages_uncompressed: bytes,
            }
        }))
    }

    async fn info(&self, _: Request<InfoRequest>) -> Result<Response<InfoResponse>, Status> {
        Ok(Response::new(InfoResponse {
            num_vars: self.num_vars,
            srs_id: self.srs_id.clone(),
            packages_built: self.built.0.load(Ordering::Relaxed),
            build_ns: self.built.1.load(Ordering::Relaxed),
            packages_served: self.served[0].load(Ordering::Relaxed),
            packages_waited: self.served[1].load(Ordering::Relaxed),
            wait_ns: self.served[2].load(Ordering::Relaxed),
        }))
    }
}

// ---------- masking client --------------------------------------------

/// A connection to one [`MaskingServer`].
///
/// The client owns a worker thread with its own tokio runtime, and
/// callers talk to it over std channels, so [`Self::fetch_package`] is
/// safe from any thread: rayon workers, tokio workers or the blocking
/// pool. (A `block_on` here would panic inside a runtime.)
pub struct MaskingClient<E, P>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    endpoint: String,
    tx: std::sync::mpsc::Sender<ClientRequest>,
    _worker: Arc<MaskingWorker>,
    _e: std::marker::PhantomData<(E, P)>,
}

enum ClientRequest {
    Fetch {
        num_vars: u32,
        count: u32,
        resp: std::sync::mpsc::SyncSender<Result<Vec<Vec<u8>>, AegonError>>,
    },
    Info {
        resp: std::sync::mpsc::SyncSender<Result<InfoResponse, AegonError>>,
    },
}

/// Joins the worker thread once the last client clone is dropped (which
/// closes the request channel and stops the worker).
struct MaskingWorker {
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for MaskingWorker {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl<E, P> MaskingClient<E, P>
where
    E: Pairing,
    P: AegonPcs<E>,
    P::MaskingPackage: CanonicalDeserialize,
{
    /// Connect to a masking server at `endpoint` (e.g.
    /// `"http://10.0.0.5:50061"`). Blocks until connected.
    pub fn connect(endpoint: impl Into<String>) -> Result<Self, AegonError> {
        let endpoint: String = endpoint.into();
        let (req_tx, req_rx) = std::sync::mpsc::channel::<ClientRequest>();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), AegonError>>(1);
        let ep_worker = endpoint.clone();

        let handle = std::thread::Builder::new()
            .name("aegon-masking-client".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(1)
                    .enable_all()
                    .thread_name("aegon-masking-rt")
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = ready_tx
                            .send(Err(AegonError::Config(format!("build masking rt: {e}"))));
                        return;
                    }
                };
                let client = match rt.block_on(async {
                    let ch = tuned_endpoint(&ep_worker)?.connect().await.map_err(|e| {
                        AegonError::Config(format!("masking connect '{ep_worker}': {e}"))
                    })?;
                    Ok::<_, AegonError>(
                        MaskingServiceClient::new(ch)
                            .max_decoding_message_size(MAX_MSG_BYTES)
                            .max_encoding_message_size(MAX_MSG_BYTES),
                    )
                }) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                if ready_tx.send(Ok(())).is_err() {
                    return;
                }
                drop(ready_tx);

                // Each request runs as its own task, so fetches overlap.
                while let Ok(req) = req_rx.recv() {
                    let mut client = client.clone();
                    rt.spawn(async move {
                        let timed_out = || AegonError::Config("masking request timed out".into());
                        match req {
                            ClientRequest::Fetch {
                                num_vars,
                                count,
                                resp,
                            } => {
                                let call = client.get_masking_package(Request::new(
                                    MaskingPackageRequest { num_vars, count },
                                ));
                                let result = match tokio::time::timeout(FETCH_TIMEOUT, call).await {
                                    Ok(r) => r.map_err(status_to_err).map(|r| {
                                        let r = r.into_inner();
                                        if r.packages_uncompressed.is_empty() {
                                            vec![r.package_uncompressed]
                                        } else {
                                            r.packages_uncompressed
                                        }
                                    }),
                                    Err(_) => Err(timed_out()),
                                };
                                let _ = resp.send(result);
                            }
                            ClientRequest::Info { resp } => {
                                let call = client.info(Request::new(InfoRequest {}));
                                let result = match tokio::time::timeout(FETCH_TIMEOUT, call).await {
                                    Ok(r) => r.map_err(status_to_err).map(|r| r.into_inner()),
                                    Err(_) => Err(timed_out()),
                                };
                                let _ = resp.send(result);
                            }
                        }
                    });
                }
                drop(rt);
            })
            .map_err(|e| AegonError::Config(format!("spawn masking worker: {e}")))?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                return Err(AegonError::Config(
                    "masking worker died during connect".into(),
                ))
            }
        }
        Ok(Self {
            endpoint,
            tx: req_tx,
            _worker: Arc::new(MaskingWorker {
                handle: Some(handle),
            }),
            _e: std::marker::PhantomData,
        })
    }

    /// The endpoint this client is connected to.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Fetch one pre-built package for a `num_vars`-variable opening.
    pub fn fetch_package(&self, num_vars: usize) -> Result<P::MaskingPackage, AegonError> {
        self.fetch_package_sized(num_vars).map(|(p, _)| p)
    }

    /// [`Self::fetch_package`], also returning the package's encoded size.
    pub fn fetch_package_sized(
        &self,
        num_vars: usize,
    ) -> Result<(P::MaskingPackage, usize), AegonError> {
        let (mut pkgs, len) = self.fetch_packages_sized(num_vars, 1)?;
        Ok((pkgs.pop().expect("one package"), len))
    }

    /// `count` packages in one request, with their total encoded size.
    pub fn fetch_packages_sized(
        &self,
        num_vars: usize,
        count: usize,
    ) -> Result<(Vec<P::MaskingPackage>, usize), AegonError> {
        let (resp, rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .send(ClientRequest::Fetch {
                num_vars: num_vars as u32,
                count: count as u32,
                resp,
            })
            .map_err(|_| AegonError::Config("masking worker has stopped".into()))?;
        let all = rx
            .recv()
            .map_err(|_| AegonError::Config("masking response channel dropped".into()))??;
        if all.len() != count {
            return Err(AegonError::Config(format!(
                "masking server sent {} packages, {count} asked for",
                all.len()
            )));
        }
        let len = all.iter().map(Vec::len).sum();
        let pkgs = all
            .iter()
            .map(|b| decode::<P::MaskingPackage>(b))
            .collect::<Result<_, _>>()?;
        Ok((pkgs, len))
    }

    /// The server's `(num_vars, srs_id)`.
    pub fn info(&self) -> Result<(usize, String), AegonError> {
        let (resp, rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .send(ClientRequest::Info { resp })
            .map_err(|_| AegonError::Config("masking worker has stopped".into()))?;
        let info = rx
            .recv()
            .map_err(|_| AegonError::Config("masking response channel dropped".into()))??;
        Ok((info.num_vars as usize, info.srs_id))
    }

    /// The server's counters ([`MaskingServerStats`]).
    pub fn stats(&self) -> Result<MaskingServerStats, AegonError> {
        let (resp, rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .send(ClientRequest::Info { resp })
            .map_err(|_| AegonError::Config("masking worker has stopped".into()))?;
        let info = rx
            .recv()
            .map_err(|_| AegonError::Config("masking response channel dropped".into()))??;
        Ok(MaskingServerStats {
            packages_built: info.packages_built,
            build_ns: info.build_ns,
            packages_served: info.packages_served,
            packages_waited: info.packages_waited,
            wait_ns: info.wait_ns,
        })
    }
}

impl<E, P> Clone for MaskingClient<E, P>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    fn clone(&self) -> Self {
        Self {
            endpoint: self.endpoint.clone(),
            tx: self.tx.clone(),
            _worker: Arc::clone(&self._worker),
            _e: std::marker::PhantomData,
        }
    }
}

// ---------- MaskingSource trait ---------------------------------------

/// A source of [`P::MaskingPackage`]s. [`Aegon`](crate::Aegon) asks its
/// source for one package per value-side opening.
pub trait MaskingSource<E, P>: Send + Sync
where
    E: Pairing,
    P: AegonPcs<E>,
{
    /// Fetch one masking package for a `num_vars`-variable opening.
    fn fetch_package(&self, num_vars: usize) -> Result<P::MaskingPackage, AegonError>;

    /// Fetch `count` packages, for the openings of one proof. Sources
    /// backed by a masking server get them in one request.
    fn fetch_packages(
        &self,
        num_vars: usize,
        count: usize,
    ) -> Result<Vec<P::MaskingPackage>, AegonError> {
        (0..count).map(|_| self.fetch_package(num_vars)).collect()
    }
}

impl<E, P> MaskingSource<E, P> for MaskingClient<E, P>
where
    E: Pairing + Send + Sync,
    P: AegonPcs<E> + Send + Sync,
    P::MaskingPackage: CanonicalDeserialize,
{
    fn fetch_package(&self, num_vars: usize) -> Result<P::MaskingPackage, AegonError> {
        MaskingClient::fetch_package(self, num_vars)
    }

    fn fetch_packages(
        &self,
        num_vars: usize,
        count: usize,
    ) -> Result<Vec<P::MaskingPackage>, AegonError> {
        self.fetch_packages_sized(num_vars, count).map(|(p, _)| p)
    }
}

// ---------- MaskingSet (on-demand masking servers) ---------------------

struct Member<E: Pairing, P: AegonPcs<E>> {
    client: MaskingClient<E, P>,
    failures: AtomicU32,
}

/// Counters of where a [`MaskingSet`]'s packages came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaskingStats {
    /// Packages served by masking servers.
    pub remote: u64,
    /// Packages generated inline (no masking server attached, or none
    /// answered).
    pub inline: u64,
    /// Total time fetching remote packages, as this dictionary waited (ns).
    pub remote_fetch_ns: u64,
    /// Total encoded bytes of remote packages received.
    pub remote_bytes: u64,
    /// Total time generating packages inline (ns).
    pub inline_ns: u64,
}

/// Masking servers on demand: a set of remote masking servers that can be
/// attached and detached while the dictionary is serving.
///
/// * Packages are drawn from the members round-robin.
/// * A member that fails [`MAX_CONSECUTIVE_FAILURES`] times in a row (for
///   example because its machine was removed) is dropped.
/// * With no member, or when every member fails, the package is generated
///   inline on the caller's thread: lookups still succeed, they just pay
///   the masking cost themselves.
/// * [`Self::attach`] checks the server's `num_vars` and SRS id first, so a
///   server built for another SRS is refused rather than producing
///   openings that do not verify.
pub struct MaskingSet<E, P>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    members: RwLock<Vec<Arc<Member<E, P>>>>,
    cursor: AtomicUsize,
    prover_param: Arc<P::ProverParam>,
    num_vars: usize,
    srs_id: String,
    remote: AtomicU64,
    inline: AtomicU64,
    remote_fetch_ns: AtomicU64,
    remote_bytes: AtomicU64,
    inline_ns: AtomicU64,
}

impl<E, P> MaskingSet<E, P>
where
    E: Pairing,
    P: AegonPcs<E>,
    P::MaskingPackage: CanonicalDeserialize,
{
    /// An empty set for a dictionary with `num_vars` variables whose
    /// verifier key has id `srs_id` ([`crate::srs::srs_id`]).
    /// `prover_param` is used for inline generation.
    pub fn new(prover_param: Arc<P::ProverParam>, num_vars: usize, srs_id: String) -> Self {
        Self {
            members: RwLock::new(Vec::new()),
            cursor: AtomicUsize::new(0),
            prover_param,
            num_vars,
            srs_id,
            remote: AtomicU64::new(0),
            inline: AtomicU64::new(0),
            remote_fetch_ns: AtomicU64::new(0),
            remote_bytes: AtomicU64::new(0),
            inline_ns: AtomicU64::new(0),
        }
    }

    /// Connect to the masking server at `endpoint` and add it, after
    /// checking it serves this dictionary's `num_vars` and SRS. Attaching
    /// an endpoint that is already a member is a no-op. Blocks while
    /// connecting; call from a blocking context.
    pub fn attach(&self, endpoint: &str) -> Result<(), AegonError> {
        if self.endpoints().iter().any(|e| e == endpoint) {
            return Ok(());
        }
        let client = MaskingClient::<E, P>::connect(endpoint)?;
        let (num_vars, srs_id) = client.info()?;
        if num_vars != self.num_vars || srs_id != self.srs_id {
            return Err(AegonError::Config(format!(
                "masking server {endpoint} serves num_vars={num_vars} srs={srs_id}, \
                 this dictionary needs num_vars={} srs={}",
                self.num_vars, self.srs_id
            )));
        }
        let mut members = self.members.write().expect("masking set poisoned");
        if !members.iter().any(|m| m.client.endpoint() == endpoint) {
            members.push(Arc::new(Member {
                client,
                failures: AtomicU32::new(0),
            }));
        }
        Ok(())
    }

    /// Remove `endpoint`. Returns whether it was a member. Packages already
    /// being fetched from it complete normally.
    pub fn detach(&self, endpoint: &str) -> bool {
        let mut members = self.members.write().expect("masking set poisoned");
        let before = members.len();
        members.retain(|m| m.client.endpoint() != endpoint);
        members.len() != before
    }

    /// The current members' endpoints.
    pub fn endpoints(&self) -> Vec<String> {
        self.members
            .read()
            .expect("masking set poisoned")
            .iter()
            .map(|m| m.client.endpoint().to_string())
            .collect()
    }

    /// Where packages have come from so far.
    pub fn stats(&self) -> MaskingStats {
        MaskingStats {
            remote: self.remote.load(Ordering::Relaxed),
            inline: self.inline.load(Ordering::Relaxed),
            remote_fetch_ns: self.remote_fetch_ns.load(Ordering::Relaxed),
            remote_bytes: self.remote_bytes.load(Ordering::Relaxed),
            inline_ns: self.inline_ns.load(Ordering::Relaxed),
        }
    }

    /// The attached masking servers' counters, summed over members that
    /// answer. Blocks on one request per member; call between measurements.
    pub fn member_stats(&self) -> MaskingServerStats {
        let members: Vec<Arc<Member<E, P>>> =
            self.members.read().expect("masking set poisoned").clone();
        members
            .iter()
            .filter_map(|m| m.client.stats().ok())
            .fold(MaskingServerStats::default(), |a, b| a + b)
    }

    /// One package: from the next member that answers, else inline.
    pub fn fetch_package(&self, num_vars: usize) -> Result<P::MaskingPackage, AegonError> {
        let mut pkgs = self.fetch_packages(num_vars, 1)?;
        Ok(pkgs.pop().expect("one package"))
    }

    /// `count` packages in one request to the next member that answers,
    /// else built inline.
    pub fn fetch_packages(
        &self,
        num_vars: usize,
        count: usize,
    ) -> Result<Vec<P::MaskingPackage>, AegonError> {
        let members: Vec<Arc<Member<E, P>>> =
            self.members.read().expect("masking set poisoned").clone();
        for _ in 0..members.len() {
            let i = self.cursor.fetch_add(1, Ordering::Relaxed) % members.len();
            let m = &members[i];
            let t = std::time::Instant::now();
            match m.client.fetch_packages_sized(num_vars, count) {
                Ok((pkgs, len)) => {
                    m.failures.store(0, Ordering::Relaxed);
                    self.remote.fetch_add(count as u64, Ordering::Relaxed);
                    self.remote_fetch_ns
                        .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    self.remote_bytes.fetch_add(len as u64, Ordering::Relaxed);
                    return Ok(pkgs);
                }
                Err(e) => {
                    let n = m.failures.fetch_add(1, Ordering::Relaxed) + 1;
                    if n >= MAX_CONSECUTIVE_FAILURES && self.detach(m.client.endpoint()) {
                        eprintln!(
                            "masking: dropped {} after {n} consecutive failures ({e})",
                            m.client.endpoint()
                        );
                    }
                }
            }
        }
        self.inline.fetch_add(count as u64, Ordering::Relaxed);
        let t = std::time::Instant::now();
        let pkgs = (0..count)
            .map(|_| {
                <P as aegon_crypto::pcs::PolynomialCommitmentScheme<E>>::generate_masking_package(
                    self.prover_param.as_ref(),
                    num_vars,
                )
                .map_err(AegonError::from)
            })
            .collect();
        self.inline_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        pkgs
    }
}

impl<E, P> MaskingSource<E, P> for MaskingSet<E, P>
where
    E: Pairing + Send + Sync,
    P: AegonPcs<E> + Send + Sync,
    P::ProverParam: Send + Sync,
    P::MaskingPackage: CanonicalDeserialize,
{
    fn fetch_package(&self, num_vars: usize) -> Result<P::MaskingPackage, AegonError> {
        MaskingSet::fetch_package(self, num_vars)
    }

    fn fetch_packages(
        &self,
        num_vars: usize,
        count: usize,
    ) -> Result<Vec<P::MaskingPackage>, AegonError> {
        MaskingSet::fetch_packages(self, num_vars, count)
    }
}

// ---------- MaskingControl: attach / detach at runtime ------------------

struct ControlService<E: Pairing, P: AegonPcs<E>> {
    set: Arc<MaskingSet<E, P>>,
}

impl<E: Pairing, P: AegonPcs<E>> ControlService<E, P>
where
    P::MaskingPackage: CanonicalDeserialize,
{
    fn response(&self) -> ControlResponse {
        let stats = self.set.stats();
        ControlResponse {
            endpoints: self.set.endpoints(),
            remote_packages: stats.remote,
            inline_packages: stats.inline,
        }
    }
}

#[tonic::async_trait]
impl<E, P> MaskingControl for ControlService<E, P>
where
    E: Pairing + Send + Sync + 'static,
    P: AegonPcs<E> + Send + Sync + 'static,
    P::ProverParam: Send + Sync,
    P::MaskingPackage: CanonicalDeserialize,
{
    async fn attach(
        &self,
        req: Request<ControlRequest>,
    ) -> Result<Response<ControlResponse>, Status> {
        let endpoint = req.into_inner().endpoint;
        let set = Arc::clone(&self.set);
        tokio::task::spawn_blocking(move || set.attach(&endpoint))
            .await
            .map_err(|e| Status::internal(e.to_string()))?
            .map_err(|e| Status::failed_precondition(e.to_string()))?;
        Ok(Response::new(self.response()))
    }

    async fn detach(
        &self,
        req: Request<ControlRequest>,
    ) -> Result<Response<ControlResponse>, Status> {
        self.set.detach(&req.into_inner().endpoint);
        Ok(Response::new(self.response()))
    }

    async fn list(&self, _: Request<ListRequest>) -> Result<Response<ControlResponse>, Status> {
        Ok(Response::new(self.response()))
    }
}

/// Serve the `MaskingControl` service for `set` on `addr` (over TLS if
/// `tls` is given), so masking servers can be attached and detached while
/// the dictionary runs.
pub async fn serve_control<E, P>(
    set: Arc<MaskingSet<E, P>>,
    addr: std::net::SocketAddr,
    tls: Option<ServerTlsConfig>,
) -> Result<(), tonic::transport::Error>
where
    E: Pairing + Send + Sync + 'static,
    P: AegonPcs<E> + Send + Sync + 'static,
    P::ProverParam: Send + Sync,
    P::MaskingPackage: CanonicalDeserialize,
{
    server(tls)?
        .add_service(MaskingControlServer::new(ControlService { set }))
        .serve(addr)
        .await
}

async fn control_client(control: &str) -> Result<MaskingControlClient<Channel>, AegonError> {
    let ch = tuned_endpoint(control)?
        .connect()
        .await
        .map_err(|e| AegonError::Config(format!("masking control connect '{control}': {e}")))?;
    Ok(MaskingControlClient::new(ch))
}

/// A dictionary's masking servers and package counters, as reported by
/// its control service.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ControlState {
    /// Attached masking servers.
    pub endpoints: Vec<String>,
    /// Where its packages have come from.
    pub stats: MaskingStats,
}

impl From<ControlResponse> for ControlState {
    fn from(r: ControlResponse) -> Self {
        Self {
            endpoints: r.endpoints,
            stats: MaskingStats {
                remote: r.remote_packages,
                inline: r.inline_packages,
                ..Default::default()
            },
        }
    }
}

/// Ask the dictionary whose control service is at `control` to attach the
/// masking server at `masking`.
pub async fn attach(control: &str, masking: &str) -> Result<ControlState, AegonError> {
    let r = control_client(control)
        .await?
        .attach(ControlRequest {
            endpoint: masking.to_string(),
        })
        .await
        .map_err(status_to_err)?;
    Ok(r.into_inner().into())
}

/// Ask the dictionary whose control service is at `control` to detach the
/// masking server at `masking`.
pub async fn detach(control: &str, masking: &str) -> Result<ControlState, AegonError> {
    let r = control_client(control)
        .await?
        .detach(ControlRequest {
            endpoint: masking.to_string(),
        })
        .await
        .map_err(status_to_err)?;
    Ok(r.into_inner().into())
}

/// The masking servers attached to the dictionary at `control`.
pub async fn list(control: &str) -> Result<ControlState, AegonError> {
    let r = control_client(control)
        .await?
        .list(ListRequest {})
        .await
        .map_err(status_to_err)?;
    Ok(r.into_inner().into())
}

// ---------- MaskingPool (in-process source) ---------------------------

/// In-process masking-package pool. Mirrors the cluster
/// [`MaskingServer`]'s producer/queue design but skips the gRPC
/// transport entirely — `fetch_package` does a sync `recv()` on a
/// `std::sync::mpsc` channel filled by background producer threads.
///
/// [`Aegon`](crate::Aegon) installs one by default in hiding mode.
pub struct MaskingPool<E, P>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    rx: Arc<std::sync::Mutex<std::sync::mpsc::Receiver<P::MaskingPackage>>>,
    /// Producer threads are joined here on drop (after `rx` drops,
    /// `send` fails, and the loop bails).
    workers: Arc<MaskingPoolWorkers>,
    expected_num_vars: usize,
    _e: std::marker::PhantomData<(E, P)>,
}

struct MaskingPoolWorkers {
    handles: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl Drop for MaskingPoolWorkers {
    fn drop(&mut self) {
        // The pool's `rx` has been dropped (since `Drop` on Self runs
        // after fields are dropped — actually Rust drops fields after
        // Drop::drop returns, so we rely on the rx being dropped *after*
        // this method but before the workers join. To force shutdown
        // here we close the channel by taking the handles out and
        // joining them; the `send` in the workers will fail once the
        // outer pool is dropped because they each hold a clone of `tx`
        // and the receiver-side is in the pool. Joining is best-effort.
        if let Ok(mut hs) = self.handles.lock() {
            for h in hs.drain(..) {
                let _ = h.join();
            }
        }
    }
}

impl<E, P> MaskingPool<E, P>
where
    E: Pairing + Send + Sync + 'static,
    P: AegonPcs<E> + Send + Sync + 'static,
    P::ProverParam: Send + Sync + 'static,
    P::MaskingPackage: Send + 'static,
    E::ScalarField: Send + Sync + 'static,
{
    /// Spawn `producer_count` background threads producing
    /// [`P::MaskingPackage`] for `num_vars` against `prover_param`.
    /// Threads push into a bounded `std::sync::mpsc::sync_channel(queue_size)` —
    /// when the queue is full producers naturally idle on the
    /// blocking `send`, and when the pool is dropped they exit (since
    /// `send` returns `Err` once `rx` is dropped).
    pub fn new(
        prover_param: Arc<P::ProverParam>,
        num_vars: usize,
        queue_size: usize,
        producer_count: usize,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel::<P::MaskingPackage>(queue_size.max(1));
        let producer_count = producer_count.max(1);
        let mut handles = Vec::with_capacity(producer_count);
        for worker in 0..producer_count {
            let pp = Arc::clone(&prover_param);
            let tx = tx.clone();
            let h = std::thread::Builder::new()
                .name(format!("aegon-masking-pool-{worker}"))
                .spawn(move || loop {
                    let pkg = match <P as aegon_crypto::pcs::PolynomialCommitmentScheme<
                        E,
                    >>::generate_masking_package(
                        pp.as_ref(), num_vars
                    ) {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("masking pool producer {worker}: PCS error {e:?}");
                            std::thread::sleep(Duration::from_millis(250));
                            continue;
                        }
                    };
                    if tx.send(pkg).is_err() {
                        return; // receiver dropped → pool shutting down
                    }
                })
                .expect("spawn masking pool producer thread");
            handles.push(h);
        }
        // tx is moved into each spawn; we also hold a copy here so the
        // channel doesn't close prematurely if all producers exit. Drop
        // it explicitly — we want producers to be the only senders so
        // that when they exit, the channel closes naturally for the
        // receiver.
        drop(tx);
        Self {
            rx: Arc::new(std::sync::Mutex::new(rx)),
            workers: Arc::new(MaskingPoolWorkers {
                handles: std::sync::Mutex::new(handles),
            }),
            expected_num_vars: num_vars,
            _e: std::marker::PhantomData,
        }
    }

    /// Pop one pre-built package from the queue. Blocks if the queue
    /// is empty; returns an error only when the pool has been shut
    /// down (all producer threads have exited).
    pub fn fetch_package(&self, num_vars: usize) -> Result<P::MaskingPackage, AegonError> {
        if num_vars != self.expected_num_vars {
            return Err(AegonError::Config(format!(
                "masking pool was built for num_vars={} but caller requested {num_vars}",
                self.expected_num_vars,
            )));
        }
        let rx = self
            .rx
            .lock()
            .map_err(|_| AegonError::Config("masking pool mutex poisoned".into()))?;
        rx.recv()
            .map_err(|_| AegonError::Config("masking pool shut down".into()))
    }
}

impl<E, P> Clone for MaskingPool<E, P>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    fn clone(&self) -> Self {
        Self {
            rx: Arc::clone(&self.rx),
            workers: Arc::clone(&self.workers),
            expected_num_vars: self.expected_num_vars,
            _e: std::marker::PhantomData,
        }
    }
}

impl<E, P> MaskingSource<E, P> for MaskingPool<E, P>
where
    E: Pairing + Send + Sync + 'static,
    P: AegonPcs<E> + Send + Sync + 'static,
    P::ProverParam: Send + Sync + 'static,
    P::MaskingPackage: Send + 'static,
    E::ScalarField: Send + Sync + 'static,
{
    fn fetch_package(&self, num_vars: usize) -> Result<P::MaskingPackage, AegonError> {
        MaskingPool::fetch_package(self, num_vars)
    }
}
