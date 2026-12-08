#!/usr/bin/env python3
"""Every number the OSDI paper reports, recomputed from the benchmark results.

    python3 bench-results/plots/paper_numbers.py            # all sections
    python3 bench-results/plots/paper_numbers.py planetary  # one section

Sections and the runs they read (the latest stamp of each; see
docs/reproducing-the-paper.md for the commands that produce them):

  planetary   bench-results/aegon-sharded/planetary-*/      scripts/planetary-run.sh
  comparison  bench-results/<dict>-sharded/size-*, scaleout-*, storage-*
                                                            scripts/scaling-runs.sh
  local       bench-results/local/*.txt                     scripts/local-benchmarks.sh
  whatsapp    bench-results/whatsapp/audit-log.json         scripts/whatsapp-audit-log.py

Each line names the paper's quantity and prints the measured value; a
quantity whose run is missing prints `missing` and the script that makes it.
Standard library only.
"""
import json
import re
import statistics
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent
DICTS = ["aegon", "akd", "irondict"]
NAMES = {"aegon": "Aegon", "akd": "AKD", "irondict": "IronDict"}


class Missing(Exception):
    pass


def latest_dir(sub, pattern):
    runs = sorted((RESULTS / sub).glob(pattern)) if (RESULTS / sub).exists() else []
    runs = [r for r in runs if (r / "result.json").exists()]
    if not runs:
        raise Missing(f"no bench-results/{sub}/{pattern}")
    return runs[-1]


def result(sub, pattern):
    return json.loads((latest_dir(sub, pattern) / "result.json").read_text())


def level(r, fill):
    pcts = r["params"]["fill_percents"]
    if fill not in pcts:
        raise Missing(f"no {fill}% level in the run")
    return r["levels"][pcts.index(fill)]


def med(v):
    return statistics.median(v) if v else float("nan")


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def size_run(d, L):
    return result(f"{d}-sharded", f"size-{d}-8shard-L{L}-*")


def publish_ms(lv, batch, r=None):
    """Median publish time of `batch` updates (and its slowest shard's),
    from the publish sweep, the audit epochs, or (with the run `r`) the
    preload's mean epoch of `--publish-batch-size`, as eval_data.py."""
    for b in lv["publish_bench"]["summary"]:
        if b["batch_size"] == batch:
            return b["ms"]["p50"], b["max_shard_ms"]["p50"]
    for b in lv.get("audit_epochs", []):
        if b.get("updates") == batch:
            return b["publish_ms"], None
    t = lv.get("preload_traffic", {})
    if r is not None and r["params"]["publish_batch_size"] == batch and t.get("epochs"):
        return lv["preload_publish_ms_total"] / t["epochs"], None
    raise Missing(f"no {batch}-update publish")


def audit_epoch(lv, updates):
    for b in lv.get("audit_epochs", []):
        if b["samples"] and b["samples"][0].get("audit_epoch_updates") == updates:
            return b
    raise Missing(f"no {updates}-update audit epoch")


def peak_qps(sweep):
    s = [x["qps"] for x in sweep.get("samples", []) if not x.get("client_bound")]
    if not s:
        raise Missing("no throughput sweep")
    return max(s)


def mem_shards(lv, key):
    m = lv["memory"][-1]["shards"]
    return [s[key] for s in m if s.get(key) is not None]


def preload_rate(r):
    """Labels registered per second over the whole run's preloads."""
    return r["levels"][-1]["current_count_after_topup"] / sum(l["preload_publish_ms_total"] for l in r["levels"]) * 1e3


def key_change_epoch_ms(r, lv):
    return lv["history_updates_publish_ms_total"] / r["params"]["history_updates"]


LINES = []


def show(name, f):
    try:
        LINES.append(f"  {name:<58} {f()}")
    except Missing as e:
        LINES.append(f"  {name:<58} missing ({e})")
    except (KeyError, IndexError, ZeroDivisionError, TypeError, ValueError) as e:
        LINES.append(f"  {name:<58} missing ({type(e).__name__}: {e})")


# --- 6.2 Planetary scale -----------------------------------------------------

def planetary():
    print("6.2 Planetary scale (scripts/planetary-run.sh)")
    sub, pat = "aegon-sharded", "planetary-*"

    def run():
        return result(sub, pat)

    def logs(glob):
        return sorted(latest_dir(sub, pat).glob(glob))

    def deployment():
        r = run()
        n = r["params"]["n_shards"]
        masks = len(logs("kd-mask-*.log"))
        ff = 1 if (latest_dir(sub, pat) / "ff.log").exists() else 0
        return (f"{n} shards of 2^{r['params']['shard_log_capacity']} slots, 2^{r['params']['true_log_capacity']} "
                f"labels, {masks} masking servers, 1 coordinator, {ff} fast-forward server: {n + masks + 1 + ff} instances")
    show("Deployment", deployment)

    def setup():
        secs, pk, vk = [], set(), set()
        for f in logs("shard*.log"):
            m = re.search(r"setup ([\d.]+) s, prover key (\d+) B, verifier key (\d+) B", f.read_text())
            if m:
                secs.append(float(m[1])); pk.add(int(m[2])); vk.add(int(m[3]))
        if not secs:
            raise Missing("no setup line in the shard logs")
        return (f"median {med(secs) / 60:.1f} min, max {max(secs) / 60:.1f} min over {len(secs)} shards; "
                f"prover key {max(pk) / 1e9:.1f} GB, verifier key {max(vk) / 1e6:.2f} MB")
    show("Setup (3.3 min median, 3.6 max; 9.8 GB; 1.2 MB)", setup)

    def publish():
        r = run(); out = []
        for fill in r["params"]["fill_percents"]:
            ms, shard = publish_ms(level(r, fill), 65536)
            out.append((fill, ms, shard))
        t = [x[1] for x in out]
        ms, shard = out[0][1], out[0][2]
        return (f"{ms / 1e3:.1f} s at {out[0][0]}% ({65536 / ms * 1e3:,.0f} updates/s), "
                f"spread {max(t) / min(t) - 1:.0%} over {len(t)} occupancies; slowest shard "
                f"{shard / 1e3:.2f} s, rest {(ms - shard) / 1e3:.1f} s = {(ms - shard) / 65536 * 1e3:.0f} us/update")
    show("Publish 65,536 updates (3.9 s; 16,800/s; <=10%; 0.5 s + 3.4 s)", publish)

    def migration():
        b = level(run(), run()["params"]["fill_percents"][0])["preload_batches"][0]
        rate = b["labels"] / b["ms"] * 1e3
        return f"{rate:,.0f} labels/s over {b['labels']:,} labels; all 2^32 at this rate: {2**32 / rate / 3600:.0f} h"
    show("Migration (18k labels/s over 2^20; 66 h)", migration)

    def table(fill):
        def f():
            lv = level(run(), fill); s = lv["lookup"]["summary"]
            def row(name, server, client, total, kb):
                return (f"\n      {name:<12} server {server['p50']:.0f}/{server['p99']:.0f}  client "
                        f"{client['p50']:.0f}/{client['p99']:.0f}  delay {total['p50']:.0f}/{total['p99']:.0f} ms  {kb:.1f} KB")
            look = lv["lookup"]["samples"]
            lkb = med([x["value_response_wire_bytes"] for x in look]) / 1e3
            hkb = med([x["history_response_wire_bytes"] for x in look]) / 1e3
            a = lv["audit"]["summary"]; ff = lv["fast_forward"]
            akb = med([x["audit_proof_bytes"] for x in lv["audit"]["samples"]]) / 1e3
            fkb = med([x["proof_bytes"] for x in ff["samples"]]) / 1e3
            comp = [x["compress_ns"] / 1e6 for x in ff["samples"] if not x["cached"]]
            server = {"p50": med(comp), "p99": pct(comp, 99)} if comp else {"p50": float("nan"), "p99": float("nan")}
            return (row("Lookup", s["value"]["coordinator_ms"], s["value"]["client_processing_ms"], s["value"]["total_ms"], lkb)
                    + row("Monitoring", s["history"]["coordinator_ms"], s["history"]["client_processing_ms"], s["history"]["total_ms"], hkb)
                    + row("Audit", {"p50": 0, "p99": 0}, a["client_processing_ms"], a["client_e2e_ms"], akb)
                    + row("Fast-fwd", server, ff["verify_ms"], ff["client_e2e_ms"], fkb))
        return f
    show("Table 2 at 1% (p50/p99)", table(1))
    show("Table 2 at 10% (p50/p99)", table(10))

    def tput():
        r = run()
        return ", ".join(f"{fill}%: {peak_qps(level(r, fill)['concurrency_sweep']):,.0f}" for fill in r["params"]["fill_percents"])
    show("Contact lookups/s with the masking pool (2,200)", tput)

    def fold():
        f = latest_dir(sub, pat) / "ff.log"
        ms = [float(x) for x in re.findall(r"folded on all \d+ shards in ([\d.]+) ms", f.read_text())]
        if not ms:
            raise Missing("no fold lines in ff.log")
        return f"median {med(ms) / 1e3:.1f} s per epoch over {len(ms)} epochs"
    show("Fast-forward server, every shard's fold per epoch (6 s)", fold)


# --- 6.3 Comparison on eight shards -----------------------------------------

def comparison():
    print("6.3 Comparison on eight shards (scripts/scaling-runs.sh; figures: eval_data.py)")
    L = 26

    def sizes_publish():
        out = []
        for d in DICTS:
            v = [publish_ms(level(size_run(d, l), 90), 100000)[0] / 1e3 for l in (24, 25, 26)]
            out.append(f"{NAMES[d]} {v[0]:.1f}/{v[1]:.1f}/{v[2]:.1f} s")
        return "; ".join(out)
    show("Table 3 publish 100k updates at 2^24/25/26, 90%", sizes_publish)

    def iron_ratio():
        v = [publish_ms(level(size_run("irondict", l), 90), 100000)[0] / publish_ms(level(size_run("aegon", l), 90), 100000)[0]
             for l in (24, 25, 26)]
        ra, ri = size_run("aegon", L), size_run("irondict", L)
        a, i = level(ra, 90), level(ri, 90)
        big = [publish_ms(i, b, ri)[0] / publish_ms(a, b, ra)[0] for b in (100000, 131072)]
        return f"100k at 2^24/25/26: {v[0]:.1f}x/{v[1]:.1f}x/{v[2]:.1f}x; 2^26 at 100k/131k: {big[0]:.1f}x/{big[1]:.1f}x"
    show("IronDict / Aegon publish (3-7x)", iron_ratio)

    def akd_ratio():
        a1, k1 = level(size_run("aegon", L), 1), level(size_run("akd", L), 1)
        a9, k9 = level(size_run("aegon", L), 90), level(size_run("akd", L), 90)
        big = lambda a, k: publish_ms(k, 100000)[0] / publish_ms(a, 100000)[0]
        small = med([publish_ms(k9, b)[0] / publish_ms(a9, b)[0] for b in (2, 4, 8, 16, 32, 64)])
        return f"100k at 1%: {big(a1, k1):.1f}x, at 90%: {big(a9, k9):.1f}x; small batches at 90%: {small:.1f}x"
    show("AKD / Aegon publish (matches at 1%, 1.7x at 90%, 2.5x small)", akd_ratio)

    def growth():
        out = []
        for d in ("aegon", "irondict"):
            v = [publish_ms(level(size_run(d, l), 90), 100000)[0] for l in (24, 26)]
            out.append(f"{NAMES[d]} {v[1] / v[0]:.2f}x")
        i = level(size_run("irondict", L), 90)
        out.append(f"IronDict 2 vs 100k updates {publish_ms(i, 2)[0] / 1e3:.1f} vs {publish_ms(i, 100000)[0] / 1e3:.1f} s")
        return "; ".join(out)
    show("Publish growth 2^24->2^26 (Aegon +16%, IronDict 2.6x)", growth)

    def migration():
        r = {d: preload_rate(size_run(d, L)) for d in DICTS}
        return f"Aegon {r['aegon']:,.0f}/s, AKD {r['akd']:,.0f}/s ({r['aegon'] / r['akd']:.1f}x), IronDict {r['irondict']:,.0f}/s ({r['aegon'] / r['irondict']:.1f}x)"
    show("Migration rate (1.4x AKD, 4.7x IronDict)", migration)

    def key_change():
        out = []
        for d in DICTS:
            r = size_run(d, L)
            out.append(f"{NAMES[d]} {key_change_epoch_ms(r, level(r, 90)):.0f} ms")
        return "; ".join(out)
    show("Epoch of 100 key changes at 90% (70 ms, 111 ms, 1.8 s)", key_change)

    def lookup():
        out = []
        for fill in (1, 90):
            v = {d: level(size_run(d, L), fill)["lookup"]["summary"]["value"] for d in DICTS}
            out.append(f"{fill}%: " + ", ".join(f"{NAMES[d]} {v[d]['total_ms']['p50']:.0f}/{v[d]['total_ms']['p99']:.0f} ms" for d in DICTS))
        return "; ".join(out)
    show("Lookup latency p50/p99", lookup)

    def proofs():
        out = []
        for d in DICTS:
            s = level(size_run(d, L), 90)["lookup"]["samples"]
            out.append(f"{NAMES[d]} lookup {med([x['value_response_wire_bytes'] for x in s]) / 1e3:.1f} KB, "
                       f"monitor {med([x['history_response_wire_bytes'] for x in s]) / 1e3:.1f} KB")
        return "; ".join(out)
    show("Proof sizes at 90%", proofs)

    def tput():
        v = {d: peak_qps(level(size_run(d, L), 30)["concurrency_sweep"]) for d in DICTS}
        h = {d: peak_qps(level(size_run(d, L), 30)["history_concurrency_sweep"]) for d in DICTS}
        return (f"lookups/s Aegon {v['aegon']:,.0f}, AKD {v['akd'] / v['aegon']:.1f}x, IronDict {v['irondict'] / v['aegon']:.1f}x; "
                f"monitors/s Aegon {h['aegon']:,.0f}, AKD {h['akd'] / h['aegon']:.0f}x, IronDict {h['irondict'] / h['aegon']:.1f}x; "
                f"Aegon lookup/monitor {v['aegon'] / h['aegon']:.1f}x")
    show("Peak throughput at 30%", tput)

    def scaleout():
        out = []
        for d in DICTS:
            pts = []
            for n, l in ((2, 24), (4, 25)):
                pts.append(peak_qps(level(result(f"{d}-sharded", f"scaleout-{d}-{n}shard-L{l}-*"), 30)["concurrency_sweep"]))
            pts.append(peak_qps(level(size_run(d, L), 30)["concurrency_sweep"]))
            out.append(f"{NAMES[d]} " + "/".join(f"{x:,.0f}" for x in pts))
        return "; ".join(out) + " (2/4/8 shards)"
    show("Shard scaling, peak lookups/s", scaleout)

    def audit():
        out = []
        for d in DICTS:
            b = audit_epoch(level(size_run(d, L), 90), 100000)
            out.append(f"{NAMES[d]} {b['summary']['client_processing_ms']['p50']:.1f} ms, "
                       f"{med([x['audit_proof_bytes'] for x in b['samples']]) / 1e3:,.1f} KB")
        return "; ".join(out)
    show("Audit of a 100k-update epoch at 90%", audit)

    def audit_ratios():
        out = []
        for l in (24, 25, 26):
            a = audit_epoch(level(size_run("aegon", l), 90), 100000)
            for d in ("irondict", "akd"):
                b = audit_epoch(level(size_run(d, l), 90), 100000)
                t = b["summary"]["client_processing_ms"]["p50"] / a["summary"]["client_processing_ms"]["p50"]
                kb = med([x["audit_proof_bytes"] for x in b["samples"]]) / med([x["audit_proof_bytes"] for x in a["samples"]])
                out.append(f"2^{l} {NAMES[d]} {t:,.0f}x time {kb:,.0f}x bytes")
        return "; ".join(out)
    show("Audit ratios (IronDict 9-11x/25-27x; AKD 340-1,100x/25k-69k x)", audit_ratios)

    def memory():
        rss = {d: med(mem_shards(level(size_run(d, L), 90), "rss_kb")) / 1e6 for d in DICTS}
        peak = max(mem_shards(level(size_run("irondict", L), 90), "peak_rss_kb")) / 1e6
        return (f"Aegon {rss['aegon']:.1f} GB, AKD {rss['akd'] / rss['aegon']:.1f}x, "
                f"IronDict {rss['irondict'] / rss['aegon']:.1f}x (peak {peak:.0f} GB)")
    show("Shard memory at 90% (10.6 GB, 1.8x, 1.5x, 25 GB)", memory)

    def storage():
        r = size_run("aegon", L); lv = level(r, 90)
        db = med(mem_shards(lv, "mysql_bytes"))
        per = lv["current_count_after_topup"] / r["params"]["n_shards"]
        return f"{db / 1e9:.0f} GB per shard, {db / per / 1e3:.1f} KB per registered label"
    show("Aegon database at 90% of 2^26 (126 GB, 17 KB/label)", storage)

    def storage_growth():
        out = []
        for d in DICTS:
            try:
                r = result(f"{d}-sharded", f"storage-{d}-8shard-L{L}-*")
            except Missing:
                r = size_run(d, L)
            lv = next((l for l in reversed(r["levels"]) if l.get("storage_growth")), None)
            if lv is None:
                out.append(f"{NAMES[d]} no growth phase")
                continue
            g = lv["storage_growth"]
            disk = [med([s["mysql_bytes"] for s in x["memory"]["shards"] if s.get("mysql_bytes") is not None]) for x in g]
            if not disk or disk[-1] != disk[-1]:
                out.append(f"{NAMES[d]} no database readings")
                continue
            out.append(f"{NAMES[d]} {(disk[-1] - disk[0]) / 1e9:.2f} GB over {len(g) - 1} epochs")
        return "; ".join(out) + " (Figure 5(i) projects these, eval_data.py)"
    show("Storage-growth phase, database growth per shard", storage_growth)

    def ff8():
        ff = level(size_run("aegon", L), 90)["fast_forward"]
        fold = med([x["fold_median_ns"] for x in ff["samples"]]) / 1e9
        return (f"fold {fold:.2f} s, compress {ff['compress']['median_ms'] / 1e3:.1f} s, "
                f"proof {med([x['proof_bytes'] for x in ff['samples']]) / 1e3:.1f} KB, verify {ff['verify_ms']['p50'] / 1e3:.2f} s")
    show("Fast-forward on eight shards (0.38 s, 3.5 s, 10.5 KB, 0.53 s)", ff8)


# --- Local measurements ------------------------------------------------------

def local():
    print("Local measurements (scripts/local-benchmarks.sh)")
    d = RESULTS / "local"

    def text(name):
        f = d / name
        if not f.exists():
            raise Missing(f"no bench-results/local/{name}")
        return f.read_text()

    def setup():
        a, i = text("setup-aegon.txt"), text("setup-irondict.txt")
        sa = statistics.mean(float(x) for x in re.findall(r": setup ([\d.]+) s", a))
        si = statistics.mean(float(x) for x in re.findall(r": setup ([\d.]+) s", i))
        ivc = float(re.search(r"fast-forward setup ([\d.]+) s", a)[1])
        pk = int(re.search(r"prover key (\d+) B", i)[1]); vk = int(re.search(r"verifier key (\d+) B", a)[1])
        return f"Aegon {sa:.0f} s, IronDict {si:.0f} s ({si / sa:.1f}x); fast-forward setup {ivc:.1f} s; prover key {pk / 1e9:.1f} GB, verifier key {vk / 1e6:.1f} MB"
    show("Setup at 2^25 slots (2.5x faster, +1.7 s, 2.3 GB, 1.2 MB)", setup)

    def ff():
        t = text("ff-cost.txt")
        g = lambda k: re.search(r"^" + k + r"[^:]*\(median[^:]*: ([\d.]+)", t, re.M)[1]
        return (f"fold {float(g('fold')) / 1e3:.2f} s, compress {float(g('compress')) / 1e3:.1f} s, "
                f"proof {int(re.search(r'proof: (\d+) B', t)[1]) / 1e3:.1f} KB, verify {float(g('verify')) / 1e3:.2f} s, "
                f"audit {float(g('native audit per epoch')):.1f} ms/epoch")
    show("Fast-forward costs (0.38 s, 3.5 s, 10.5 KB, 0.53 s, 1.3 ms)", ff)

    def iron():
        t = text("iron-retain-mysql.txt")
        m = re.search(r"= ([\d.]+) B per label", t)
        return f"{float(m[1]):.0f} B per label per kept epoch"
    show("IronDict epoch in MySQL (40 B per label)", iron)


# --- WhatsApp's public audit log ---------------------------------------------

def whatsapp():
    print("WhatsApp's public audit log (scripts/whatsapp-audit-log.py)")
    f = RESULTS / "whatsapp" / "audit-log.json"

    def load():
        if not f.exists():
            raise Missing("no bench-results/whatsapp/audit-log.json")
        return json.loads(f.read_text())

    show("Epoch interval (30 s)", lambda: f"median {load()['epoch_interval_s']['median']:.0f} s over {load()['epoch_interval_s']['n']} epochs")
    show("Updates/s (700 average, under 1,000 at the busiest hour)",
         lambda: f"mean {load()['updates_per_s']['mean']:.0f}, busiest hour {load()['updates_per_s']['max']:.0f}")


SECTIONS = {"planetary": planetary, "comparison": comparison, "local": local, "whatsapp": whatsapp}

if __name__ == "__main__":
    for name in sys.argv[1:] or SECTIONS:
        LINES.clear()
        SECTIONS[name]()
        print("\n".join(LINES))
        print()
