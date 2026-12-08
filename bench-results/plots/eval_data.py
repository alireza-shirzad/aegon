#!/usr/bin/env python3
"""Data for the OSDI evaluation's comparison figure and tables.

Reads the sharded runs (scripts/scaling-runs.sh) under
bench-results/<dict>-sharded/ and writes, for each system that has
results, whitespace-separated tables that the paper's pgfplots figure
reads (figures/eval/data/<dict>-*.dat), plus the size-trend table
(figures/eval/sizes-table.tex). Systems without results are skipped, so
rerunning after more runs land fills them in. Standard library only.

    python3 bench-results/plots/eval_data.py \
        --out ~/Aegon-Scalable-and-Self-Auditable-Key-Transparency/figures/eval

Runs used (the latest stamp of each):
  size-<dict>-8shard-L<L>-*       8 shards, 2^L labels, fills 1,30,60,90%
  scaleout-<dict>-<n>shard-L*-*   n shards, 2^23 labels per shard, 30% fill
  storage-<dict>-8shard-L26-*     IronDict keeping every epoch (storage only)

The storage figure projects the 2^26 run's storage-growth phase over days
(storage_table); until a run has one, figures/eval/data/<dict>-storage.dat
hold estimates. For IronDict's storage, run it with IRON_STORE_ALL=true.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent
DICTS = ["aegon", "akd", "irondict"]
NAMES = {"aegon": r"\papername", "akd": r"AKD", "irondict": r"IronDict"}
COMPARE_L = 26          # the comparison figure's dictionary size
TPUT_FILL = 30          # the fill of the throughput sweep and scale-out
PUBLISH_FILL = 90       # the fill of the publish panel
AUDIT_UPDATES = 100000  # the audited epoch's size in the audit panels


def latest(dict_, pattern):
    runs = sorted((RESULTS / f"{dict_}-sharded").glob(pattern))
    runs = [r for r in runs if (r / "result.json").is_file()]
    return json.loads((runs[-1] / "result.json").read_text()) if runs else None


def level(result, fill):
    fills = result["params"]["fill_percents"]
    return result["levels"][fills.index(fill)] if fill in fills else None


def median_of(samples, key):
    vals = [s[key] for s in samples if s.get(key) is not None]
    return statistics.median(vals) if vals else None


def peak(sweep):
    """The sweep sample with the most queries per second and no errors."""
    ok = [s for s in sweep["samples"] if not s.get("errors")]
    return max(ok, key=lambda s: s["qps"]) if ok else None


def audit_of(lv):
    for a in lv.get("audit_epochs", []):
        if a["updates"] == AUDIT_UPDATES:
            return a
    return None


def write(path, header, rows):
    with open(path, "w") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join("nan" if v is None else f"{v:.6g}" for v in r) + "\n")


def fill_table(result, out, d):
    """Per fill: lookup and monitoring latency (client end to end, p50 and
    p99), proof sizes (KB), and the audit of an AUDIT_UPDATES epoch."""
    rows = []
    for fill, lv in zip(result["params"]["fill_percents"], result["levels"]):
        s = lv["lookup"]["summary"]
        v, h = s["value"]["total_ms"], s["history"]["total_ms"]
        samples = lv["lookup"]["samples"]
        vb = median_of(samples, "value_response_wire_bytes")
        hb = median_of(samples, "history_response_wire_bytes")
        a = audit_of(lv)
        am = a["summary"]["client_processing_ms"] if a else {}
        ab = a["summary"]["proof_bytes"]["p50"] if a else None
        rows.append([fill, v["p50"], v["p99"], h["p50"], h["p99"],
                     vb and vb / 1000, hb and hb / 1000,
                     am.get("p50"), am.get("p99"), ab and ab / 1000])
    write(out / f"{d}-fill.dat",
          ["fill", "lookup", "lookup99", "monitor", "monitor99", "lookupkb",
           "monitorkb", "audit", "audit99", "auditkb"], rows)


def publish_table(result, out, d):
    """Publish latency by batch size at PUBLISH_FILL: the small-batch
    samples, the audit epochs, and the preload's mean epoch."""
    lv = level(result, PUBLISH_FILL)
    rows = [[b["batch_size"], b["ms"]["p50"], b["ms"]["min"], b["ms"]["max"]]
            for b in lv["publish_bench"]["summary"]]
    for a in lv.get("audit_epochs", []):
        rows.append([a["updates"], a["publish_ms"], a["publish_ms"], a["publish_ms"]])
    t = lv.get("preload_traffic", {})
    if t.get("epochs"):
        mean = lv["preload_publish_ms_total"] / t["epochs"]
        rows.append([result["params"]["publish_batch_size"], mean, mean, mean])
    rows.sort()
    write(out / f"{d}-publish.dat", ["batch", "ms", "min", "max"], rows)


def tput_table(result, out, d):
    """The lookup throughput sweep at TPUT_FILL: QPS against latency."""
    lv = level(result, TPUT_FILL)
    for kind, key in (("lookup", "concurrency_sweep"), ("monitor", "history_concurrency_sweep")):
        rows = [[s["concurrency"], s["qps"], s["latency_ms"]["p50"], s["latency_ms"]["p99"]]
                for s in lv[key]["samples"] if not s.get("errors")]
        write(out / f"{d}-tput-{kind}.dat", ["c", "qps", "p50", "p99"], rows)


def scaleout_table(size_result, out, d):
    """Peak lookup and monitoring QPS by shard count at TPUT_FILL."""
    rows = []
    for n in (1, 2, 4):
        r = latest(d, f"scaleout-{d}-{n}shard-L*")
        if r:
            lv = level(r, TPUT_FILL)
            rows.append([n, peak(lv["concurrency_sweep"])["qps"],
                         peak(lv["history_concurrency_sweep"])["qps"]])
    lv = level(size_result, TPUT_FILL)
    rows.append([size_result["params"]["n_shards"], peak(lv["concurrency_sweep"])["qps"],
                 peak(lv["history_concurrency_sweep"])["qps"]])
    write(out / f"{d}-scaleout.dat", ["shards", "lookup", "monitor"], rows)


def sizes_data(out, d):
    """Lookup and monitoring p50 at 90% fill by dictionary size."""
    rows = []
    for L in (24, 25, 26):
        r = latest(d, f"size-{d}-8shard-L{L}-*")
        if r:
            s = level(r, 90)["lookup"]["summary"]
            rows.append([L, s["value"]["total_ms"]["p50"], s["history"]["total_ms"]["p50"]])
    write(out / f"{d}-sizes.dat", ["logn", "lookup", "monitor"], rows)


# The storage figure's deployment over time: WhatsApp's key changes
# (42,000 per minute, as the intro cites) spread over the run's shards, in
# 30 s epochs, projected over DAYS days.
CHANGES_PER_MIN = 42_000
EPOCH_S = 30
DAYS = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300, 365]
# Bytes per label of one epoch's randomized polynomial on disk, measured by
# kd_bench/examples/iron_retain (8 B slot + 32 B value per occupied slot);
# used when the IronDict run did not write every epoch (IRON_STORE_ALL).
IRON_EPOCH_BYTES_PER_LABEL = 40


def poisson_min(mean, w):
    """E[min(N, w)] for N ~ Poisson(mean)."""
    p, acc, below = math.exp(-mean), 0.0, 0.0
    for k in range(w):
        acc += k * p
        below += p
        p *= mean / (k + 1)
    return acc + w * (1 - below)


def storage_table(result, out, d):
    """Memory and storage per shard over days of the deployment, projected
    from the last level's storage-growth phase (kd_bench): the level's
    storage, plus what a value change costs (the disk the phase's changes
    added per changed label), at CHANGES_PER_MIN spread over the shards in
    EPOCH_S epochs. Aegon keeps a label's last `history_changes` changes,
    so it adds a change's cost only while a label has fewer (labels change
    at random: E[min(Poisson, w)]); AKD keeps every change; IronDict, if it
    writes every epoch's randomized polynomial, adds one per epoch whatever
    changes. Memory is the phase's resident memory (median shard) after
    as many changes per label as the day has had.

    Writes nothing for a run without the phase, so the figure keeps its
    previous data (the estimates committed with the paper) until a run
    measures it."""
    lv = next((l for l in reversed(result["levels"]) if l.get("storage_growth")), None)
    if lv is None:
        print(f"{d}: no storage-growth readings; {d}-storage.dat left as is")
        return
    params = result["params"]
    n = params["n_shards"]
    labels = lv["current_count_after_topup"] / n
    growth = lv["storage_growth"]
    changed = growth[0]["labels_changed"] / n

    def med(reading, key):
        v = sorted(s[key] for s in reading["memory"]["shards"] if s.get(key) is not None)
        return v[len(v) // 2] if v else None

    per_day = CHANGES_PER_MIN * 1440 / n          # changes per shard per day
    rate = per_day / labels                       # changes per label per day
    epochs_per_day = 86_400 / EPOCH_S
    disks = [med(g, "mysql_bytes") for g in growth]
    disk0 = disks[0] or 0
    if d == "aegon":
        # The first change of a label is a retained change.
        per_change = (disks[1] - disk0) / changed
        w = params.get("history_changes", 1)
        disk = lambda t: disk0 + labels * per_change * poisson_min(rate * t, w)
    elif d == "akd":
        # Every change stays: the slope over the whole phase.
        per_change = (disks[-1] - disk0) / (changed * growth[-1]["changes_per_label"])
        disk = lambda t: disk0 + per_day * t * per_change
    else:
        # Every epoch stays, changed or not (one per growth reading).
        if disks[-1]:
            per_epoch = (disks[-1] - disk0) / (len(growth) - 1)
        else:
            per_epoch = IRON_EPOCH_BYTES_PER_LABEL * labels
        disk = lambda t: (disk0 + epochs_per_day * t * per_epoch) if t > 0 else None

    def mem(t):
        c = rate * t
        g = min(growth, key=lambda g: abs(g["changes_per_label"] - c))
        rss = med(g, "rss_kb")
        return rss and rss / 1e6

    rows = []
    for t in DAYS:
        b = disk(t)
        rows.append([t, mem(t), b and b / 1e9])
    write(out / f"{d}-storage.dat", ["days", "memgb", "diskgb"], rows)


def fmt(v, digits=2):
    if v is None:
        return "--"
    if v >= 100:
        return f"{v:,.0f}".replace(",", "{,}")
    return f"{v:.{digits}g}" if v < 10 else f"{v:.0f}"


def num(v):
    """One decimal below 10, whole numbers above."""
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def with_unit(v, units):
    """`v` in the first of `units` ((name, factor) by increasing factor),
    scaled to the largest unit that keeps it at least 1, for the fewest
    digits."""
    if v is None:
        return "--"
    name, f = units[0]
    for n, g in units:
        if v >= g:
            name, f = n, g
    sep = "" if name.startswith(("/", "k")) else "\\,"
    return f"{num(v / f)}{sep}{name}"


def kqps(v):
    """Thousands per second, with two significant digits below 1."""
    v /= 1000
    return f"{v:.2f}" if v < 1 else num(v)


MS = [("ms", 1), ("s", 1000)]
KB = [("KB", 1), ("MB", 1000), ("GB", 1000 ** 2)]


def sizes_table(out):
    """One row per system and size, at 90% fill (publish of a 100k epoch,
    lookup and monitoring p50, audit, peak lookup QPS)."""
    lines = []
    for d in DICTS:
        for L in (24, 25, 26):
            r = latest(d, f"size-{d}-8shard-L{L}-*")
            cells = ["--"] * 6
            if r:
                lv = level(r, 90)
                s = lv["lookup"]["summary"]
                a = audit_of(lv)
                cells = [
                    num(a["publish_ms"] / 1000) if a else "--",
                    num(s["value"]["total_ms"]["p50"]),
                    num(s["history"]["total_ms"]["p50"]),
                    with_unit(a["summary"]["client_processing_ms"]["p50"], MS) if a else "--",
                    with_unit(a["summary"]["proof_bytes"]["p50"] / 1000, KB) if a else "--",
                    kqps(peak(lv["concurrency_sweep"])["qps"]),
                ]
            first = rf"\multirow{{3}}{{*}}{{{NAMES[d]}}}" if L == 24 else ""
            lines.append(f"{first} & $2^{{{L}}}$ & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if d != DICTS[-1] else "")
    head = [
        r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
        r"& \textbf{Size} & \textbf{Pub.} & \multicolumn{2}{c}{\textbf{Latency (ms)}} & \multicolumn{2}{c}{\textbf{Audit}} & \textbf{Peak} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"& & \raisebox{1.1ex}[0pt][0pt]{\textbf{(s)}} & Look. & Mon. & Time & Down. & \raisebox{1.1ex}[0pt][0pt]{\textbf{(k/s)}} \\",
        r"\midrule"]
    (out / "sizes-table.tex").write_text(
        "% Generated by aegon/bench-results/plots/eval_data.py; do not edit.\n"
        + "\n".join(head + [l for l in lines if l] + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    for d in DICTS:
        r = latest(d, f"size-{d}-8shard-L{COMPARE_L}-*")
        if not r:
            print(f"{d}: no 2^{COMPARE_L} run yet; skipped")
            continue
        fill_table(r, data, d)
        publish_table(r, data, d)
        tput_table(r, data, d)
        scaleout_table(r, data, d)
        sizes_data(data, d)
        # IronDict's storage comes from its own run (scaling-runs.sh,
        # step 3), if any.
        storage = latest(d, f"storage-{d}-8shard-L{COMPARE_L}-*") or r
        storage_table(storage, data, d)
        print(f"{d}: written")
    sizes_table(args.out)


if __name__ == "__main__":
    main()
