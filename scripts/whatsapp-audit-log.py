#!/usr/bin/env python3
"""WhatsApp's key-transparency workload, from its public audit-proof log.

WhatsApp publishes the AKD audit proof of every epoch of the namespace
`whatsapp.key-transparency.v1` to a public bucket (the log directory that
Cloudflare's auditor lists); the bucket listing gives each epoch's
publication time. This script measures the two workload numbers the paper
uses:

  * the epoch interval: the median gap between consecutive epochs'
    publication times, over --interval-epochs epochs ending at --end;
  * updates per second: one epoch every hour for --hours hours ending at
    --end. Each epoch's proof is downloaded and its inserted leaves counted.
    A key change inserts a new leaf and marks the label's previous leaf
    stale, and every stale marker carries the same value, so
    updates = leaves - (count of the most common value), and the rate is
    updates / epoch interval.

    python3 scripts/whatsapp-audit-log.py            # -> bench-results/whatsapp/audit-log.json

Downloads one proof (tens of MB) per sampled hour. Standard library only.
"""
import argparse
import collections
import datetime
import json
import re
import statistics
import urllib.request
from pathlib import Path

LOG = "https://d1tfr3x7n136ak.cloudfront.net/"
HEADERS = {"User-Agent": "kt-workload-check"}
OUT = Path(__file__).resolve().parent.parent / "bench-results" / "whatsapp" / "audit-log.json"


def get(url, timeout=300):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout).read()


def listing(after, max_keys=1000):
    """(epoch, publication time, key) of the objects after `after`."""
    x = get(f"{LOG}?list-type=2&max-keys={max_keys}&start-after={after}", 60).decode()
    out = []
    for key, t in re.findall(r"<Key>([^<]+)</Key><LastModified>([^<]+)</LastModified>", x):
        epoch = key.split("/")[0]
        if epoch.isdigit():
            out.append((int(epoch), datetime.datetime.fromisoformat(t.replace("Z", "+00:00")), key))
    return out


def varint(b, i):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, i


def fields(b):
    """Top-level protobuf fields of `b`: (number, bytes or int)."""
    i = 0
    while i < len(b):
        k, i = varint(b, i)
        num, wire = k >> 3, k & 7
        if wire == 2:
            n, i = varint(b, i)
            yield num, b[i:i + n]
            i += n
        elif wire == 0:
            v, i = varint(b, i)
            yield num, v
        else:
            raise ValueError(f"wire type {wire}")


def updates_in(proof):
    """Updates in one epoch's audit proof: inserted leaves (field 1), less
    the stale markers (the most common value, field 2 of a leaf)."""
    values = collections.Counter()
    leaves = 0
    for num, leaf in fields(proof):
        if num != 1:
            continue
        leaves += 1
        for g, v in fields(leaf):
            if g == 2:
                values[v if isinstance(v, int) else bytes(v)] += 1
    stale = values.most_common(1)[0][1] if values else 0
    return leaves, leaves - stale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", type=int, default=2026849, help="last epoch sampled (the log ends in March 2026)")
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--interval-epochs", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    # Epoch interval.
    start = a.end - a.interval_epochs
    seen = {}
    after = f"{start}/"
    while True:
        page = listing(after)
        if not page:
            break
        for e, t, key in page:
            if start <= e <= a.end:
                seen.setdefault(e, t)
        if page[-1][0] > a.end:
            break
        after = page[-1][2]
    gaps = [(seen[e + 1] - seen[e]).total_seconds() for e in sorted(seen) if e + 1 in seen]
    interval = statistics.median(gaps)
    print(f"epoch interval: median {interval:.0f} s over {len(gaps)} epochs ({min(seen)}..{max(seen)})")

    # Updates per second, hourly.
    per_hour = round(3600 / interval)
    samples = []
    for h in range(a.hours):
        e = a.end - per_hour * h
        e_, t, key = listing(f"{e - 1}/", 1)[0]
        leaves, updates = updates_in(get(LOG + key))
        samples.append({"epoch": e_, "published": t.isoformat(), "leaves": leaves,
                        "updates": updates, "updates_per_s": updates / interval})
        print(f"epoch {e_} ({t:%Y-%m-%d %H:%M} UTC): {updates:,} updates, {updates / interval:.0f}/s", flush=True)
    rates = [s["updates_per_s"] for s in samples]

    out = {
        "log": LOG,
        "epoch_interval_s": {"median": interval, "n": len(gaps), "first": min(seen), "last": max(seen)},
        "updates_per_s": {"mean": statistics.mean(rates), "max": max(rates), "min": min(rates), "hours": len(rates)},
        "samples": samples,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"updates/s: mean {out['updates_per_s']['mean']:.0f}, busiest hour {out['updates_per_s']['max']:.0f} -> {a.out}")


if __name__ == "__main__":
    main()
