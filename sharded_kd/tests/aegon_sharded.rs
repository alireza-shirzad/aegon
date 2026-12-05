//! Generic sharding over single Aegon dictionaries (small capacity): plain
//! and hiding, per-epoch audits, fast-forward (one IVC per shard), masking
//! servers attached and detached at runtime, in process and over gRPC.
#![cfg(feature = "aegon")]

use std::sync::Arc;

use aegon::masking::{self, MaskingServer};
use aegon::vkd::{AegonHistoryQuery, AegonIvc, AegonScheme, AegonVkd, Pcs};
use aegon::VrfProver;
use ark_bn254::Bn254;
use sharded_kd::remote::{serve, serve_fast_forward, RemoteShard};
use sharded_kd::{
    EcVrfRouter, FastForwardServer, MerkleVc, ShardedAuditProof, ShardedAuditor, ShardedDirectory,
    ShardedFastForwardProof, VkdServer, Wire,
};

type Dir<D> = ShardedDirectory<D, EcVrfRouter, MerkleVc>;

const LOG_CAPACITY: usize = 6;
const KZH_K: usize = 2;

fn label(i: u32) -> Vec<u8> {
    format!("user-{i:05}").into_bytes()
}

fn value(i: u32, v: u32) -> Vec<u8> {
    format!("key-{i}-v{v}").into_bytes()
}

/// Registers labels, updates some, and checks lookups, value histories
/// and every epoch's audit. Returns the directory.
async fn exercise<D: VkdServer<Scheme = AegonScheme>>(shards: Vec<D>) -> Dir<D> {
    let dir = ShardedDirectory::new(shards, EcVrfRouter::insecure_fixed(), MerkleVc)
        .await
        .unwrap();
    let params = dir.params();
    let genesis = dir.top().await;
    let mut auditor = ShardedAuditor::new(
        params.clone(),
        &genesis,
        dir.commitments_at(0).await.unwrap(),
    )
    .unwrap();

    dir.publish((0..8).map(|i| (label(i), value(i, 0))).collect())
        .await
        .unwrap();
    dir.publish((8..12).map(|i| (label(i), value(i, 0))).collect())
        .await
        .unwrap();
    // Key updates only.
    dir.publish((0..2).map(|i| (label(i), value(i, 1))).collect())
        .await
        .unwrap();
    let top = dir.top().await;

    for i in [0u32, 1, 2, 7, 8, 11] {
        let p = dir.lookup(&label(i)).await.unwrap();
        let v = params.verify_lookup(&top, &label(i), &p).unwrap();
        assert_eq!(v, value(i, u32::from(i < 2)), "i={i}");
    }
    let p = dir.lookup(&label(3)).await.unwrap();
    assert!(
        params.verify_lookup(&top, &label(4), &p).is_err(),
        "proof reused for another label"
    );

    // History: the last (up to) 5 value changes. Label 0 changed twice,
    // label 5 once; a proof does not answer another query or label.
    let mut tops = Vec::new();
    for e in 0..=top.epoch {
        tops.push(dir.top_at(e).await.unwrap());
    }
    let board = |e: u64| tops.get(e as usize).cloned();
    for q in [AegonHistoryQuery::full(5), AegonHistoryQuery::unchanged(5)] {
        for (i, n) in [(0u32, 2usize), (5, 1)] {
            let h = dir.history(&label(i), &q).await.unwrap();
            assert_eq!(h.inner.0.changes.len(), n, "i={i}");
            params
                .verify_history(&top, board, &label(i), &q, &h)
                .unwrap();
        }
        let h = dir.history(&label(0), &q).await.unwrap();
        let one = AegonHistoryQuery { changes: 1, ..q };
        assert!(
            params
                .verify_history(&top, board, &label(0), &one, &h)
                .is_err(),
            "two changes answered a request for one"
        );
        assert!(
            params
                .verify_history(&top, board, &label(1), &q, &h)
                .is_err(),
            "proof reused for another label"
        );
    }
    // A proof in one mode does not answer the other.
    let h = dir
        .history(&label(0), &AegonHistoryQuery::full(5))
        .await
        .unwrap();
    assert!(params
        .verify_history(&top, board, &label(0), &AegonHistoryQuery::unchanged(5), &h)
        .is_err());

    for e in 0..top.epoch {
        let proof = dir.audit(e).await.unwrap();
        let proof = ShardedAuditProof::<AegonScheme>::from_wire(&proof.to_wire()).unwrap();
        auditor
            .verify_next(&tops[e as usize + 1], &proof)
            .await
            .unwrap();
    }
    assert_eq!(auditor.epoch(), top.epoch);

    dir
}

/// Fast-forward: each shard proves its own chain from genesis, and a
/// client checks only its own label's shard.
async fn fast_forward<D: FastForwardServer<Scheme = AegonScheme>>(dir: &Dir<D>) {
    let params = dir.params();
    let top = dir.top().await;
    let mut shards_seen = std::collections::HashSet::new();
    for i in 0..12 {
        let l = label(i);
        let p = dir.fast_forward_prove(&l).await.unwrap();
        let p = ShardedFastForwardProof::from_wire(&p.to_wire()).unwrap();
        params.fast_forward_verify(&top, &l, &p).await.unwrap();
        shards_seen.insert(p.shard);
    }
    assert_eq!(shards_seen.len(), dir.n_shards(), "every shard proven");

    let l = label(0);
    let p = dir.fast_forward_prove(&l).await.unwrap();
    // Against an older top commitment.
    let old = dir.top_at(top.epoch - 1).await.unwrap();
    assert!(params.fast_forward_verify(&old, &l, &p).await.is_err());
    // For a label in another shard.
    if let Some(other) = (1..12).map(label).find(|o| dir.shard_of(o) != p.shard) {
        assert!(params.fast_forward_verify(&top, &other, &p).await.is_err());
    }
    // Another shard's IVC proof for this shard's commitment.
    if dir.n_shards() > 1 {
        let other = (1..12)
            .map(label)
            .find(|o| dir.shard_of(o) != p.shard)
            .unwrap();
        let q = dir.fast_forward_prove(&other).await.unwrap();
        let mut bad = ShardedFastForwardProof::from_wire(&p.to_wire()).unwrap();
        bad.inner = q.inner.clone();
        if q.at.commitment.to_wire() != p.at.commitment.to_wire() {
            assert!(params.fast_forward_verify(&top, &l, &bad).await.is_err());
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn sharded_aegon_per_epoch_audits() {
    for n in [1usize, 2] {
        // Same shape => same test SRS => one set of public parameters.
        let shards = (0..n)
            .map(|_| {
                AegonVkd::insecure_setup(LOG_CAPACITY, KZH_K, false, VrfProver::insecure_fixed())
                    .unwrap()
            })
            .collect();
        exercise(shards).await;
    }
}

/// Hiding shards, one IVC per shard (fast-forward), and one masking
/// server serving both.
#[tokio::test(flavor = "multi_thread")]
async fn sharded_aegon_ivc_and_masking_servers() {
    let shards: Vec<AegonVkd> = (0..2)
        .map(|_| {
            AegonVkd::insecure_setup(LOG_CAPACITY, KZH_K, true, VrfProver::insecure_fixed())
                .unwrap()
        })
        .collect();
    let ivc = AegonIvc::setup(&shards[0].public_params().ctx).unwrap();
    let shards: Vec<AegonVkd> = shards
        .into_iter()
        .map(|s| s.with_ivc(Arc::clone(&ivc)).unwrap())
        .collect();

    // A masking server for the shards' SRS, attached to both shards
    // through their control services.
    let set = shards[0].masking().unwrap();
    let ctx = shards[0].public_params().ctx;
    let masking_addr = free_addr();
    let server = MaskingServer::<Bn254, Pcs>::new(
        pp_of(&shards[0]),
        LOG_CAPACITY,
        aegon::srs::srs_id(&ctx.verifier_param),
        8,
        2,
    );
    tokio::spawn(server.serve(masking_addr, None));
    let masking_ep = format!("http://{masking_addr}");
    let mut controls = Vec::new();
    for s in &shards {
        let addr = free_addr();
        tokio::spawn(masking::serve_control(s.masking().unwrap(), addr, None));
        controls.push(format!("http://{addr}"));
    }
    for c in &controls {
        let state = retry(|| masking::attach(c, &masking_ep)).await;
        assert_eq!(state.endpoints, vec![masking_ep.clone()]);
    }

    let dir = exercise(shards).await;
    fast_forward(&dir).await;
    let served = set.stats();
    assert!(served.remote > 0, "masking server never used: {served:?}");
    assert_eq!(served.inline, 0, "{served:?}");

    // Detached: the shards build packages themselves.
    for c in &controls {
        assert!(masking::detach(c, &masking_ep)
            .await
            .unwrap()
            .endpoints
            .is_empty());
    }
}

/// A masking server built for another SRS is refused.
#[tokio::test(flavor = "multi_thread")]
async fn masking_server_for_another_srs_is_refused() {
    let shard: AegonVkd =
        AegonVkd::insecure_setup(LOG_CAPACITY, KZH_K, true, VrfProver::insecure_fixed()).unwrap();
    // Same size, different KZH-k shape, hence a different SRS.
    let other: AegonVkd =
        AegonVkd::insecure_setup(LOG_CAPACITY, 3, true, VrfProver::insecure_fixed()).unwrap();
    let addr = free_addr();
    tokio::spawn(
        MaskingServer::<Bn254, Pcs>::new(
            pp_of(&other),
            LOG_CAPACITY,
            aegon::srs::srs_id(&other.public_params().ctx.verifier_param),
            4,
            1,
        )
        .serve(addr, None),
    );
    let set = shard.masking().unwrap();
    let ep = format!("http://{addr}");
    let (s2, ep2) = (Arc::clone(&set), ep.clone());
    let err = retry_blocking(move || s2.attach(&ep2)).await;
    assert!(err.is_err(), "mismatched masking server accepted");
    assert!(set.endpoints().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn sharded_aegon_remote() {
    let mut shards = Vec::new();
    let mut params = None;
    let mut ivc = None;
    for _ in 0..2 {
        let shard: AegonVkd =
            AegonVkd::insecure_setup(LOG_CAPACITY, KZH_K, true, VrfProver::insecure_fixed())
                .unwrap();
        let ivc = ivc
            .get_or_insert_with(|| AegonIvc::setup(&shard.public_params().ctx).unwrap())
            .clone();
        let shard = shard.with_ivc(ivc).unwrap();
        let pp = shard.public_params();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve_fast_forward(Arc::new(shard), listener, None));
        params = Some(pp.clone());
        shards.push(
            RemoteShard::<AegonScheme>::connect(&addr.to_string(), pp, 4)
                .await
                .unwrap(),
        );
    }
    // The client derives the same context without a dictionary.
    let ctx = AegonVkd::<aegon::Sha256Hash>::insecure_context(
        LOG_CAPACITY,
        KZH_K,
        true,
        aegon::VrfVerifier::insecure_fixed(),
    )
    .unwrap();
    assert_eq!(
        aegon::srs::srs_id(&ctx.verifier_param),
        aegon::srs::srs_id(&params.unwrap().ctx.verifier_param)
    );
    let dir = exercise(shards).await;
    fast_forward(&dir).await;
}

/// A shard served without fast-forward refuses it.
#[tokio::test(flavor = "multi_thread")]
async fn fast_forward_not_served() {
    let shard: AegonVkd =
        AegonVkd::insecure_setup(LOG_CAPACITY, KZH_K, false, VrfProver::insecure_fixed()).unwrap();
    let pp = shard.public_params();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(serve(Arc::new(shard), listener, None));
    let remote = RemoteShard::<AegonScheme>::connect(&addr.to_string(), pp, 1)
        .await
        .unwrap();
    assert!(remote.fast_forward_prove(0).await.is_err());
}

fn pp_of(
    shard: &AegonVkd,
) -> Arc<<Pcs as aegon_crypto::pcs::PolynomialCommitmentScheme<Bn254>>::ProverParam> {
    shard.prover_param()
}

fn free_addr() -> std::net::SocketAddr {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
}

/// Retry while a just-spawned server comes up.
async fn retry<T, F, Fut>(f: F) -> T
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Result<T, aegon::AegonError>>,
{
    for _ in 0..50 {
        if let Ok(v) = f().await {
            return v;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    f().await.unwrap()
}

/// Waits until the server accepts connections, then returns `f`'s result.
async fn retry_blocking<T: Send + 'static>(
    f: impl Fn() -> Result<T, aegon::AegonError> + Send + Sync + 'static,
) -> Result<T, aegon::AegonError> {
    let f = Arc::new(f);
    for _ in 0..50 {
        let g = Arc::clone(&f);
        match tokio::task::spawn_blocking(move || g()).await.unwrap() {
            Err(aegon::AegonError::Config(m)) if m.contains("connect") => {
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
            r => return r,
        }
    }
    tokio::task::spawn_blocking(move || f()).await.unwrap()
}
