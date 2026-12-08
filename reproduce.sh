#!/usr/bin/env bash
# Reproduces every number in the paper's evaluation, in one command.
#
# Every number comes from one of four runs: Aegon large (Section 6.2), and
# Aegon, AKD and IronDict medium (Section 6.3). docs/reproducing-the-paper.md
# says which run and which result each number comes from.
#
#   ./reproduce.sh                  the local steps, then the four runs if
#                                   CONFIRM=yes (see below), then the numbers
#   ./reproduce.sh <step> ...       only the named steps, in order
#
# Steps (in the order `all` runs them):
#
#   build       build every binary (scripts/setup-workspace.sh)          ~5 min
#   test        the workspace's unit and integration tests              ~10 min
#   check       every phase of the runs on localhost at a tiny size, for
#               Aegon, IronDict and AKD (scripts/local-cluster-check.sh;
#               AKD needs Docker)                                         ~3 min
#   whatsapp    WhatsApp's epoch length and update rate from its public
#               audit log (scripts/whatsapp-audit-log.py): workload data
#               the paper cites, not a run                     internet access
#   medium      the Aegon, AKD and IronDict medium runs (Section 6.3;
#               scripts/medium-run.sh)                     Google Cloud, hours
#   large       the Aegon large run (Section 6.2; scripts/large-run.sh)
#                                                 Google Cloud, 147 VMs, hours
#   numbers     every number in the paper from the results
#               (bench-results/plots/paper_numbers.py), and Figure 5's data
#               and Table 3 (eval_data.py) in bench-results/figures/
#
# The runs create VMs and cost money (medium: about $9/h per system for 15
# VMs; large: about $129/h for 152 VMs). They need gcloud, logged in, a
# project with billing and enough quota (docs/reproducing-the-paper.md lists
# it), and CONFIRM=yes; without CONFIRM=yes `all` skips them. Each tears its
# VMs down when it ends or fails.
#
#   PROJECT=<gcp project> CONFIRM=yes ./reproduce.sh
#
# `./reproduce.sh numbers` prints each paper number next to the value
# measured from the results in bench-results/, or `missing` and the run that
# produces it when that run's results are not there yet.
set -euo pipefail
cd "$(dirname "$0")"
log() { echo; echo "=== [$(date '+%H:%M:%S')] $*"; }

cloud_ready() {
  if [[ "${CONFIRM:-}" != yes ]]; then
    cat >&2 <<EOF

The four runs run on Google Cloud and create VMs that cost money:
  medium   Aegon, AKD and IronDict, 15 VMs each, about \$9/h, several hours each
  large    Aegon, 152 VMs, about \$129/h, several hours
Run them with:  PROJECT=<gcp project> CONFIRM=yes $0 medium large numbers
(rehearse without creating anything: DRY_RUN=1 scripts/medium-run.sh,
 DRY_RUN=1 scripts/large-run.sh)
EOF
    return 1
  fi
  command -v gcloud >/dev/null || { echo "the runs need gcloud" >&2; exit 1; }
  export PROJECT=${PROJECT:-$(gcloud config get-value project 2>/dev/null)}
  [[ -n "$PROJECT" ]] || { echo "set PROJECT=<gcp project>" >&2; exit 1; }
}

step() {
  case "$1" in
    build)    log "build"; scripts/setup-workspace.sh ;;
    test)     log "tests"; cargo test --release --workspace ;;
    check)    log "local check"; scripts/local-cluster-check.sh ;;
    whatsapp) log "WhatsApp's workload"; python3 scripts/whatsapp-audit-log.py ;;
    medium)   cloud_ready || exit 1; log "medium runs: Aegon, AKD, IronDict"; CONFIRM=yes scripts/medium-run.sh ;;
    large)    cloud_ready || exit 1; log "large run: Aegon"; CONFIRM=yes scripts/large-run.sh ;;
    numbers)  log "the paper's numbers"
              python3 bench-results/plots/paper_numbers.py
              python3 bench-results/plots/eval_data.py --out bench-results/figures
              echo "Figure 5's data and Table 3: bench-results/figures/" ;;
    *) echo "unknown step '$1' (build test check whatsapp medium large numbers)" >&2; exit 1 ;;
  esac
}

if [[ $# -gt 0 && "$1" != all ]]; then
  for s in "$@"; do step "$s"; done
  exit 0
fi

for s in build test check whatsapp; do step "$s"; done
if cloud_ready; then
  step medium
  step large
fi
step numbers
