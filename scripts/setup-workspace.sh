#!/usr/bin/env bash
# Clones the repositories this one builds against next to it, at the
# commits the paper's benchmarks were built with, then builds the
# benchmark binaries:
#
#   ../vkd        the common key-directory interface (sharded_kd, kd_bench)
#   ../akd        AKD with the `vkd` feature (a fork of facebook/akd)
#   ../irondict   IronDict with the `vkd` feature
#
# A checkout that already exists is left as it is (and its commit is
# reported if it differs). Usage: scripts/setup-workspace.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PARENT=$(cd .. && pwd)

# name  url  commit
REPOS=(
  "vkd https://github.com/alireza-shirzad/vkd.git 481892d31958125a2bc0b8366905f2678098a27c"
  "akd https://github.com/alireza-shirzad/akd.git 2248249a66ae7cb86ec55c34bbdaf83320b7e7e8"
  "irondict https://github.com/alireza-shirzad/irondict.git 53627a7fe188e671c9019fc366eaaec4ff7aeb13"
)

for entry in "${REPOS[@]}"; do
  read -r name url commit <<<"$entry"
  dir="$PARENT/$name"
  if [[ -d "$dir/.git" ]]; then
    have=$(git -C "$dir" rev-parse HEAD)
    [[ "$have" == "$commit" ]] && echo "$name: at $commit" \
      || echo "$name: exists at $have (the benchmarks used $commit; git -C $dir checkout $commit)"
    continue
  fi
  echo "$name: cloning $url"
  git clone -q "$url" "$dir"
  git -C "$dir" checkout -q "$commit"
  echo "$name: at $commit"
done

cargo build --release -p kd_bench --bins
cargo build --release -p aegon --bin aegon_masking_server
echo "built: target/release/{kd_shard_server,kd_coordinator,kd_ff_server,kd_bench,aegon_masking_server}"
