//! Running the coordinator on its own machine, over gRPC.
//!
//! The coordinator is a [`ShardedDirectory`] over [`RemoteShard`]s: it routes
//! labels, fans publishes out to the shards, keeps the vector commitment
//! over their commitments, and assembles sharded proofs. [`serve`] exposes it
//! as the `Coordinator` gRPC service (`proto/coordinator.proto`), and
//! [`RemoteCoordinator`] is what clients and auditors on other machines use.
//!
//! Proofs travel as their [`Wire`] encodings, so the payloads are exactly
//! the proof sizes the benchmarks report. Each reply carries the
//! coordinator's time and the label's shard's time, so a client can split
//! its latency into network, coordinator and shard. The connection tuning
//! and optional TLS are those of [`crate::remote`].

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tonic::transport::Channel;
use tonic::{Request, Response, Status};

use crate::remote::{
    endpoint, incoming, io_err, server, traced, ClientTlsConfig, RemoteShard, ServerTlsConfig,
    ShardReply, MAX_CHANNELS, MAX_MSG_BYTES,
};
use crate::{
    FastForwardScheme, Label, PublishReport, Result, ShardRouter, ShardedAuditProof,
    ShardedDirectory, ShardedFastForwardProof, ShardedHistoryProof, ShardedLookupProof,
    ShardedParams, TopCommitment, Value, VectorCommitment, VkdError, VkdScheme, VkdServer, Wire,
};

/// The generated gRPC types (documented in `proto/coordinator.proto`).
#[allow(missing_docs, clippy::all, clippy::pedantic)]
pub mod pb {
    tonic::include_proto!("sharded_kd.coordinator");
}
use pb::coordinator_client::CoordinatorClient;
use pb::coordinator_server::{Coordinator, CoordinatorServer};

/// A coordinator: the sharded directory over remote shards.
pub type Coord<S, R, V> = ShardedDirectory<RemoteShard<S>, R, V>;

type Rpc<T> = std::result::Result<Response<T>, Status>;

fn status(e: VkdError) -> Status {
    match e {
        VkdError::Decode(_) | VkdError::Invalid(_) => Status::invalid_argument(e.to_string()),
        VkdError::NotFound(_) => Status::not_found(e.to_string()),
        _ => Status::internal(e.to_string()),
    }
}

fn stats(v: Vec<(String, u64)>) -> Vec<pb::Stat> {
    v.into_iter()
        .map(|(name, value)| pb::Stat { name, value })
        .collect()
}

fn unstats(v: Vec<pb::Stat>) -> Vec<(String, u64)> {
    v.into_iter().map(|s| (s.name, s.value)).collect()
}

// ---------- server ----------------------------------------------------

/// What a served coordinator answers beyond the sharded directory.
#[async_trait]
trait Handler: Send + Sync + 'static {
    type S: VkdScheme;
    type R: ShardRouter;
    type V: VectorCommitment;
    fn dir(&self) -> &Coord<Self::S, Self::R, Self::V>;
    /// `label`'s fast-forward proof, encoded, and its shard.
    async fn fast_forward(&self, label: &[u8]) -> Result<(Vec<u8>, u32)>;
    /// A fast-forward server's statistics, if there is one apart from the
    /// shards.
    async fn fast_forward_server_stats(&self) -> Vec<(String, u64)> {
        Vec::new()
    }
}

struct Plain<S: VkdScheme, R: ShardRouter, V: VectorCommitment>(Arc<Coord<S, R, V>>);
struct WithFastForward<S: VkdScheme, R: ShardRouter, V: VectorCommitment>(Arc<Coord<S, R, V>>);

#[async_trait]
impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> Handler for Plain<S, R, V> {
    type S = S;
    type R = R;
    type V = V;
    fn dir(&self) -> &Coord<S, R, V> {
        &self.0
    }
    async fn fast_forward(&self, _: &[u8]) -> Result<(Vec<u8>, u32)> {
        Err(VkdError::Invalid(
            "this directory does not support fast-forward".into(),
        ))
    }
}

#[async_trait]
impl<S: FastForwardScheme, R: ShardRouter, V: VectorCommitment> Handler
    for WithFastForward<S, R, V>
{
    type S = S;
    type R = R;
    type V = V;
    fn dir(&self) -> &Coord<S, R, V> {
        &self.0
    }
    async fn fast_forward(&self, label: &[u8]) -> Result<(Vec<u8>, u32)> {
        let p = self.0.fast_forward_prove(label).await?;
        Ok((p.to_wire(), p.shard))
    }
}

/// Fast-forward from a prover apart from the shards.
struct WithRemoteFastForward<S: FastForwardScheme, R: ShardRouter, V: VectorCommitment>(
    Arc<Coord<S, R, V>>,
    crate::remote::RemoteFastForward<S>,
);

#[async_trait]
impl<S: FastForwardScheme, R: ShardRouter, V: VectorCommitment> Handler
    for WithRemoteFastForward<S, R, V>
{
    type S = S;
    type R = R;
    type V = V;
    fn dir(&self) -> &Coord<S, R, V> {
        &self.0
    }
    async fn fast_forward(&self, label: &[u8]) -> Result<(Vec<u8>, u32)> {
        let p = self.0.fast_forward_prove_via(label, &self.1).await?;
        Ok((p.to_wire(), p.shard))
    }
    async fn fast_forward_server_stats(&self) -> Vec<(String, u64)> {
        self.1.server_stats().await
    }
}

struct Service<H>(Arc<H>);

/// Bytes sent to and received from all shards so far.
fn traffic<S: VkdScheme, R: ShardRouter, V: VectorCommitment>(d: &Coord<S, R, V>) -> (u64, u64) {
    (0..d.n_shards())
        .map(|j| d.shard(j).bytes_transferred())
        .fold((0, 0), |(a, b), (x, y)| (a + x, b + y))
}

fn proof_reply(proof: Vec<u8>, shard: u32, t: Instant, from: Option<ShardReply>) -> pb::ProofReply {
    let from = from.unwrap_or_default();
    pb::ProofReply {
        proof,
        coordinator_ns: t.elapsed().as_nanos() as u64,
        shard,
        shard_server_ns: from.server_ns,
        breakdown: stats(from.breakdown),
    }
}

impl<H: Handler> Service<H> {
    async fn epoch_of(&self, r: &pb::EpochRequest) -> u64 {
        if r.latest {
            self.0.dir().top().await.epoch
        } else {
            r.epoch
        }
    }
}

#[async_trait]
impl<H: Handler> Coordinator for Service<H> {
    async fn info(&self, _: Request<pb::Empty>) -> Rpc<pb::InfoReply> {
        Ok(Response::new(pb::InfoReply {
            log_n_shards: self.0.dir().n_shards().trailing_zeros(),
        }))
    }

    async fn top(&self, req: Request<pb::EpochRequest>) -> Rpc<pb::TopReply> {
        let r = req.into_inner();
        let dir = self.0.dir();
        let top = if r.latest {
            Some(dir.top().await)
        } else {
            dir.top_at(r.epoch).await
        };
        Ok(Response::new(match top {
            Some(t) => pb::TopReply {
                found: true,
                epoch: t.epoch,
                digest: t.digest.to_vec(),
            },
            None => pb::TopReply::default(),
        }))
    }

    async fn commitments(&self, req: Request<pb::EpochRequest>) -> Rpc<pb::CommitmentsReply> {
        let epoch = self.epoch_of(&req.into_inner()).await;
        Ok(Response::new(
            match self.0.dir().commitments_at(epoch).await {
                Some(cs) => pb::CommitmentsReply {
                    found: true,
                    commitments: cs.iter().map(Wire::to_wire).collect(),
                },
                None => pb::CommitmentsReply::default(),
            },
        ))
    }

    async fn route(&self, req: Request<pb::LabelRequest>) -> Rpc<pb::RouteReply> {
        Ok(Response::new(pb::RouteReply {
            shard: self.0.dir().shard_of(&req.into_inner().label),
        }))
    }

    async fn publish(&self, req: Request<pb::PublishRequest>) -> Rpc<pb::PublishReply> {
        let updates: Vec<(Label, Value)> = req
            .into_inner()
            .updates
            .into_iter()
            .map(|u| (u.label, u.value))
            .collect();
        let dir = self.0.dir();
        let before = traffic(dir);
        let (top, r) = dir.publish_with_report(updates).await.map_err(status)?;
        let after = traffic(dir);
        Ok(Response::new(pb::PublishReply {
            epoch: top.epoch,
            digest: top.digest.to_vec(),
            route_ns: r.route_ns,
            shard_ns: r.shard_ns,
            vc_ns: r.vc_ns,
            total_ns: r.total_ns,
            to_shards_bytes: after.0 - before.0,
            from_shards_bytes: after.1 - before.1,
            shard_breakdown: r
                .shard_breakdown
                .into_iter()
                .map(|v| pb::Stats { stats: stats(v) })
                .collect(),
        }))
    }

    async fn lookup(&self, req: Request<pb::LabelRequest>) -> Rpc<pb::ProofReply> {
        let label = req.into_inner().label;
        let t = Instant::now();
        // The shard's proof is forwarded as encoded, not decoded and
        // re-encoded.
        let (p, from) = traced(self.0.dir().lookup_wire(&label)).await;
        let (proof, shard) = p.map_err(status)?;
        Ok(Response::new(proof_reply(proof, shard, t, from)))
    }

    async fn history(&self, req: Request<pb::HistoryRequest>) -> Rpc<pb::ProofReply> {
        let req = req.into_inner();
        let params = <H::S as VkdScheme>::HistoryParams::from_wire(&req.params).map_err(status)?;
        let t = Instant::now();
        let (p, from) = traced(self.0.dir().history_wire(&req.label, &params)).await;
        let (proof, shard) = p.map_err(status)?;
        Ok(Response::new(proof_reply(proof, shard, t, from)))
    }

    async fn fast_forward(&self, req: Request<pb::LabelRequest>) -> Rpc<pb::ProofReply> {
        let label = req.into_inner().label;
        let t = Instant::now();
        let (p, from) = traced(self.0.fast_forward(&label)).await;
        let (proof, shard) = p.map_err(status)?;
        Ok(Response::new(proof_reply(proof, shard, t, from)))
    }

    async fn audit(&self, req: Request<pb::AuditRequest>) -> Rpc<pb::AuditReply> {
        let dir = self.0.dir();
        let t = Instant::now();
        let p = dir
            .audit(req.into_inner().prev_epoch)
            .await
            .map_err(status)?;
        let proof = p.to_wire();
        let coordinator_ns = t.elapsed().as_nanos() as u64;
        // Shards prove on their own tasks, so read each shard's last reply
        // (audits are not run concurrently with each other).
        let shard_server_ns = (0..dir.n_shards())
            .map(|j| dir.shard(j).last_server_ns().unwrap_or(0))
            .collect();
        Ok(Response::new(pb::AuditReply {
            proof,
            coordinator_ns,
            shard_server_ns,
        }))
    }

    async fn cpu(&self, _: Request<pb::Empty>) -> Rpc<pb::StatsReply> {
        let dir = self.0.dir();
        let coordinator = stats(crate::memwatch::cpu_counters());
        let reads = (0..dir.n_shards()).map(|j| dir.shard(j).cpu_counters());
        let mut shards = Vec::with_capacity(dir.n_shards());
        for r in futures::future::join_all(reads).await {
            shards.push(pb::ShardStats {
                stats: stats(r.map_err(status)?),
            });
        }
        Ok(Response::new(pb::StatsReply {
            coordinator,
            shards,
            fast_forward_server: Vec::new(),
        }))
    }

    async fn stats(&self, _: Request<pb::Empty>) -> Rpc<pb::StatsReply> {
        // This process's memory since the previous stats request (see
        // `memwatch`), then every shard's statistics.
        let coordinator = stats(crate::memwatch::take());
        let dir = self.0.dir();
        let mut shards = Vec::with_capacity(dir.n_shards());
        for j in 0..dir.n_shards() {
            shards.push(pb::ShardStats {
                stats: stats(dir.shard(j).server_stats().await),
            });
        }
        let fast_forward_server = stats(self.0.fast_forward_server_stats().await);
        Ok(Response::new(pb::StatsReply {
            coordinator,
            shards,
            fast_forward_server,
        }))
    }
}

/// Serves the coordinator `dir` on `listener` until the process exits, over
/// TLS if `tls` is given.
pub async fn serve<S: VkdScheme, R: ShardRouter, V: VectorCommitment>(
    dir: Arc<Coord<S, R, V>>,
    listener: TcpListener,
    tls: Option<ServerTlsConfig>,
) -> std::io::Result<()> {
    serve_with(Plain(dir), listener, tls).await
}

/// Like [`serve`], for a directory that also answers fast-forward requests.
pub async fn serve_fast_forward<S: FastForwardScheme, R: ShardRouter, V: VectorCommitment>(
    dir: Arc<Coord<S, R, V>>,
    listener: TcpListener,
    tls: Option<ServerTlsConfig>,
) -> std::io::Result<()> {
    serve_with(WithFastForward(dir), listener, tls).await
}

/// Like [`serve_fast_forward`], with fast-forward proofs from the prover
/// `ff` (a [`crate::remote::serve_fast_forward_prover`] apart from the
/// shards) instead of from the shards.
pub async fn serve_remote_fast_forward<
    S: FastForwardScheme,
    R: ShardRouter,
    V: VectorCommitment,
>(
    dir: Arc<Coord<S, R, V>>,
    ff: crate::remote::RemoteFastForward<S>,
    listener: TcpListener,
    tls: Option<ServerTlsConfig>,
) -> std::io::Result<()> {
    serve_with(WithRemoteFastForward(dir, ff), listener, tls).await
}

async fn serve_with<H: Handler>(
    handler: H,
    listener: TcpListener,
    tls: Option<ServerTlsConfig>,
) -> std::io::Result<()> {
    crate::memwatch::start();
    let service = CoordinatorServer::new(Service(Arc::new(handler)))
        .max_decoding_message_size(MAX_MSG_BYTES)
        .max_encoding_message_size(MAX_MSG_BYTES);
    server(tls)?
        .add_service(service)
        .serve_with_incoming(incoming(listener, "coordinator"))
        .await
        .map_err(io_err)
}

// ---------- client ----------------------------------------------------

/// A proof as served, with where its time went.
#[derive(Clone, Debug)]
pub struct Served<T> {
    /// The proof.
    pub proof: T,
    /// Time the coordinator spent answering (the shard's included).
    pub coordinator_ns: u64,
    /// Time the label's shard spent computing its part.
    pub shard_server_ns: u64,
    /// The shard's time by part (lookup, history, fast-forward).
    pub breakdown: Vec<(String, u64)>,
    /// Client side: the round trip, from sending the request to having
    /// the reply (network, the coordinator's time and gRPC framing).
    pub rtt_ns: u64,
    /// Client side: encoding the request and decoding the proof.
    pub codec_ns: u64,
}

/// A publish, as the coordinator reports it.
#[derive(Clone, Debug)]
pub struct Published {
    /// The new top commitment.
    pub top: TopCommitment,
    /// The coordinator's timing of the publish.
    pub report: PublishReport,
    /// Coordinator-to-shard bytes of the publish (gRPC messages).
    pub to_shards_bytes: u64,
    /// Shard-to-coordinator bytes of the publish.
    pub from_shards_bytes: u64,
}

/// An audit proof, as served.
pub struct Audited<S: VkdScheme> {
    /// The proof.
    pub proof: ShardedAuditProof<S>,
    /// Time the coordinator spent answering (the shards' included).
    pub coordinator_ns: u64,
    /// Each shard's time proving its part.
    pub shard_server_ns: Vec<u64>,
    /// Client side: the round trip (see [`Served::rtt_ns`]).
    pub rtt_ns: u64,
    /// Client side: decoding the proof.
    pub codec_ns: u64,
}

/// Statistics of the coordinator and its shards.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// The coordinator process (memory since the previous request).
    pub coordinator: Vec<(String, u64)>,
    /// Each shard's statistics, by shard.
    pub shards: Vec<Vec<(String, u64)>>,
    /// A fast-forward server apart from the shards, if any (memory since
    /// the previous request); empty otherwise.
    pub fast_forward_server: Vec<(String, u64)>,
}

/// A coordinator on another machine: what clients and auditors use.
///
/// Requests are spread round-robin over a few HTTP/2 connections, at most
/// `max_conns` in flight at once.
pub struct RemoteCoordinator<S: VkdScheme, R: ShardRouter, V: VectorCommitment> {
    addr: String,
    /// `None` when connected unverified (load generators).
    params: Option<ShardedParams<S, R, V>>,
    log_n_shards: u32,
    clients: Vec<CoordinatorClient<Channel>>,
    next: AtomicUsize,
    permits: Semaphore,
}

fn top_of(r: pb::TopReply) -> Result<Option<TopCommitment>> {
    if !r.found {
        return Ok(None);
    }
    let digest = r
        .digest
        .try_into()
        .map_err(|_| VkdError::Decode("top digest is not 32 bytes".into()))?;
    Ok(Some(TopCommitment {
        epoch: r.epoch,
        digest,
    }))
}

fn ns_since(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

/// Decodes a proof reply; `encode_ns` is the time spent building the
/// request, `rtt_ns` the round trip.
fn served<T: Wire>(r: pb::ProofReply, encode_ns: u64, rtt_ns: u64) -> Result<Served<T>> {
    let t = Instant::now();
    let proof = T::from_wire(&r.proof)?;
    Ok(Served {
        proof,
        coordinator_ns: r.coordinator_ns,
        shard_server_ns: r.shard_server_ns,
        breakdown: unstats(r.breakdown),
        rtt_ns,
        codec_ns: encode_ns + ns_since(t),
    })
}

fn latest() -> pb::EpochRequest {
    pb::EpochRequest {
        latest: true,
        epoch: 0,
    }
}

fn at(epoch: u64) -> pb::EpochRequest {
    pb::EpochRequest {
        latest: false,
        epoch,
    }
}

impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> RemoteCoordinator<S, R, V> {
    /// Connects to the coordinator at `addr` (`host:port`, or a URL), over
    /// TLS if `tls` is given, with at most `max_conns` requests in flight.
    /// The verification parameters are the inner scheme's `inner`, the
    /// routing key `router_pk` and the vector commitment `vc`, which the
    /// caller obtains out of band; the shard count comes from the
    /// coordinator.
    pub async fn connect(
        addr: impl ToString,
        inner: S::PublicParams,
        router_pk: R::PublicKey,
        vc: V,
        max_conns: usize,
        tls: Option<ClientTlsConfig>,
    ) -> Result<Self> {
        let mut c = Self::connect_unverified(addr, max_conns, tls).await?;
        c.params = Some(ShardedParams {
            inner,
            router_pk,
            vc,
            log_n_shards: c.log_n_shards,
        });
        Ok(c)
    }

    /// Connects without verification parameters, for clients that only
    /// request and decode proofs (load generators); [`Self::params`]
    /// panics on such a connection.
    pub async fn connect_unverified(
        addr: impl ToString,
        max_conns: usize,
        tls: Option<ClientTlsConfig>,
    ) -> Result<Self> {
        let addr = addr.to_string();
        let err =
            |e: &dyn std::fmt::Display| VkdError::Directory(format!("coordinator {addr}: {e}"));
        let endpoint = endpoint(&addr, tls).map_err(|e| err(&e))?;
        let max_conns = max_conns.max(1);
        let mut clients = Vec::new();
        for _ in 0..max_conns.min(MAX_CHANNELS) {
            let channel = endpoint.connect().await.map_err(|e| err(&e))?;
            clients.push(
                CoordinatorClient::new(channel)
                    .max_decoding_message_size(MAX_MSG_BYTES)
                    .max_encoding_message_size(MAX_MSG_BYTES),
            );
        }
        let mut c = Self {
            addr: addr.clone(),
            params: None,
            log_n_shards: 0,
            clients,
            next: AtomicUsize::new(0),
            permits: Semaphore::new(max_conns),
        };
        let info = c
            .call(pb::Empty {}, |mut c, r| async move { c.info(r).await })
            .await?;
        c.log_n_shards = info.log_n_shards;
        Ok(c)
    }

    /// Verification parameters for clients and auditors.
    pub fn params(&self) -> ShardedParams<S, R, V> {
        self.params
            .clone()
            .expect("connected without verification parameters")
    }

    /// Number of shards.
    pub fn n_shards(&self) -> usize {
        1 << self.log_n_shards
    }

    fn client(&self) -> CoordinatorClient<Channel> {
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.clients.len();
        self.clients[i].clone()
    }

    async fn call<Req, Resp, F, Fut>(&self, req: Req, rpc: F) -> Result<Resp>
    where
        F: FnOnce(CoordinatorClient<Channel>, Request<Req>) -> Fut,
        Fut: Future<Output = std::result::Result<Response<Resp>, Status>>,
    {
        self.timed_call(req, rpc).await.map(|(r, _)| r)
    }

    /// [`Self::call`], with the round trip in ns: from sending the request
    /// (once a slot is free) to having the reply.
    async fn timed_call<Req, Resp, F, Fut>(&self, req: Req, rpc: F) -> Result<(Resp, u64)>
    where
        F: FnOnce(CoordinatorClient<Channel>, Request<Req>) -> Fut,
        Fut: Future<Output = std::result::Result<Response<Resp>, Status>>,
    {
        let _permit = self.permits.acquire().await.expect("semaphore closed");
        let t = Instant::now();
        let r = rpc(self.client(), Request::new(req)).await;
        let rtt_ns = ns_since(t);
        r.map(|r| (r.into_inner(), rtt_ns)).map_err(|s| {
            let m = format!("coordinator {}: {}", self.addr, s.message());
            match s.code() {
                tonic::Code::NotFound => VkdError::NotFound(m),
                tonic::Code::InvalidArgument => VkdError::Invalid(m),
                _ => VkdError::Directory(m),
            }
        })
    }

    /// The latest top commitment.
    pub async fn top(&self) -> Result<TopCommitment> {
        let r = self
            .call(latest(), |mut c, r| async move { c.top(r).await })
            .await?;
        top_of(r)?.ok_or_else(|| VkdError::Directory("coordinator has no epoch".into()))
    }

    /// The top commitment of a past global epoch (the bulletin board).
    pub async fn top_at(&self, epoch: u64) -> Result<Option<TopCommitment>> {
        top_of(
            self.call(at(epoch), |mut c, r| async move { c.top(r).await })
                .await?,
        )
    }

    /// Every shard's commitment at a global epoch.
    pub async fn commitments_at(&self, epoch: u64) -> Result<Option<Vec<S::Commitment>>> {
        let r = self
            .call(at(epoch), |mut c, r| async move { c.commitments(r).await })
            .await?;
        if !r.found {
            return Ok(None);
        }
        r.commitments
            .iter()
            .map(|c| S::Commitment::from_wire(c))
            .collect::<Result<_>>()
            .map(Some)
    }

    /// The shard `label` routes to.
    pub async fn shard_of(&self, label: &[u8]) -> Result<u32> {
        let req = pb::LabelRequest {
            label: label.to_vec(),
        };
        Ok(self
            .call(req, |mut c, r| async move { c.route(r).await })
            .await?
            .shard)
    }

    /// Publishes one global epoch.
    pub async fn publish(&self, updates: Vec<(Label, Value)>) -> Result<Published> {
        let req = pb::PublishRequest {
            updates: updates
                .into_iter()
                .map(|(label, value)| pb::Update { label, value })
                .collect(),
        };
        let r = self
            .call(req, |mut c, r| async move { c.publish(r).await })
            .await?;
        let top = top_of(pb::TopReply {
            found: true,
            epoch: r.epoch,
            digest: r.digest,
        })?
        .expect("found");
        Ok(Published {
            top,
            report: PublishReport {
                route_ns: r.route_ns,
                shard_ns: r.shard_ns,
                shard_breakdown: r
                    .shard_breakdown
                    .into_iter()
                    .map(|s| unstats(s.stats))
                    .collect(),
                vc_ns: r.vc_ns,
                total_ns: r.total_ns,
            },
            to_shards_bytes: r.to_shards_bytes,
            from_shards_bytes: r.from_shards_bytes,
        })
    }

    /// Proves the current value of `label`.
    pub async fn lookup(&self, label: &[u8]) -> Result<Served<ShardedLookupProof<S, R, V>>> {
        let t = Instant::now();
        let req = pb::LabelRequest {
            label: label.to_vec(),
        };
        let encode_ns = ns_since(t);
        let (r, rtt_ns) = self
            .timed_call(req, |mut c, r| async move { c.lookup(r).await })
            .await?;
        served(r, encode_ns, rtt_ns)
    }

    /// Answers a history query for `label`.
    pub async fn history(
        &self,
        label: &[u8],
        params: &S::HistoryParams,
    ) -> Result<Served<ShardedHistoryProof<S, R, V>>> {
        let t = Instant::now();
        let req = pb::HistoryRequest {
            label: label.to_vec(),
            params: params.to_wire(),
        };
        let encode_ns = ns_since(t);
        let (r, rtt_ns) = self
            .timed_call(req, |mut c, r| async move { c.history(r).await })
            .await?;
        served(r, encode_ns, rtt_ns)
    }

    /// Proves global epoch `prev_epoch + 1` validly follows `prev_epoch`.
    pub async fn audit(&self, prev_epoch: u64) -> Result<Audited<S>> {
        let (r, rtt_ns) = self
            .timed_call(pb::AuditRequest { prev_epoch }, |mut c, r| async move {
                c.audit(r).await
            })
            .await?;
        let t = Instant::now();
        let proof = ShardedAuditProof::from_wire(&r.proof)?;
        Ok(Audited {
            proof,
            coordinator_ns: r.coordinator_ns,
            shard_server_ns: r.shard_server_ns,
            rtt_ns,
            codec_ns: ns_since(t),
        })
    }

    /// Cumulative CPU counters of the coordinator and every shard machine
    /// (see [`crate::memwatch::cpu_counters`]); resets nothing. Bypasses
    /// the request limit, so it is answered promptly under load.
    pub async fn cpu(&self) -> Result<Stats> {
        let r = self
            .client()
            .cpu(pb::Empty {})
            .await
            .map_err(|s| {
                VkdError::Directory(format!("coordinator {}: {}", self.addr, s.message()))
            })?
            .into_inner();
        Ok(Stats {
            coordinator: unstats(r.coordinator),
            shards: r.shards.into_iter().map(|s| unstats(s.stats)).collect(),
            fast_forward_server: unstats(r.fast_forward_server),
        })
    }

    /// The coordinator's and every shard's statistics; read between
    /// measurements (each read starts a new memory window).
    pub async fn stats(&self) -> Result<Stats> {
        let r = self
            .call(pb::Empty {}, |mut c, r| async move { c.stats(r).await })
            .await?;
        Ok(Stats {
            coordinator: unstats(r.coordinator),
            shards: r.shards.into_iter().map(|s| unstats(s.stats)).collect(),
            fast_forward_server: unstats(r.fast_forward_server),
        })
    }
}

impl<S: FastForwardScheme, R: ShardRouter, V: VectorCommitment> RemoteCoordinator<S, R, V> {
    /// Fast-forward proof for `label`'s shard (see
    /// [`ShardedDirectory::fast_forward_prove`]).
    pub async fn fast_forward_prove(
        &self,
        label: &[u8],
    ) -> Result<Served<ShardedFastForwardProof<S, R, V>>> {
        let t = Instant::now();
        let req = pb::LabelRequest {
            label: label.to_vec(),
        };
        let encode_ns = ns_since(t);
        let (r, rtt_ns) = self
            .timed_call(req, |mut c, r| async move { c.fast_forward(r).await })
            .await?;
        served(r, encode_ns, rtt_ns)
    }
}
