#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run a benchmark inside the ParleML image, pinned by its digest.
#
#   ./run_in_image.sh ghcr.io/parleml/parleml:<version> --suite suites/tabarena24.json --roster ensemble
#   ./run_in_image.sh ghcr.io/parleml/parleml:<version> compare_fe.py --families lightgbm
#   ./run_in_image.sh ghcr.io/parleml/parleml:<version> compare_preset.py --datasets maternal_health_risk --cpus 8
#
# The first argument is the image (a tag is resolved to its digest, and the run uses the digest). The second may name
# the script, run.py (the default), compare_fe.py or compare_preset.py; the rest goes to it. The reports (report.py,
# fe_report.py, preset_report.py) fit nothing: run them where the results are. This script's folder is mounted at
# /bench and the results land in it, from wherever the script is run; the dataset cache is mounted too, so the datasets are
# downloaded once (set PARLEML_BENCH_CACHE to move it; --cache is set here and refused among the arguments). A --cpus
# argument also limits the container to that many CPUs. On Linux the container runs as you, so the results are yours,
# not root's. The image carries ParleML and AutoGluon; the small packages the harness reads (pyarrow, psutil, filelock,
# at the versions requirements.txt pins) are installed into the container's /tmp when the image lacks them, and the
# container is removed afterwards, so the image is never changed. The image is linux/amd64: elsewhere (Apple silicon)
# it runs emulated, and its times are not comparable with a native run's.
set -euo pipefail
export MSYS_NO_PATHCONV=1                # Git Bash on Windows: pass the container paths through as written

image="${1:?usage: run_in_image.sh <image> [run.py|compare_fe.py|compare_preset.py] <its arguments>}"
shift
script=run.py
if [ "$#" -gt 0 ] && { [ "$1" = run.py ] || [ "$1" = compare_fe.py ] || [ "$1" = compare_preset.py ]; }; then
  script=$1
  shift
fi
limit=()
previous=""
for arg in "$@"; do
  case "$arg" in
    --cache|--cache=*)
      echo "[bench] the dataset cache is mounted at /cache by this script; set PARLEML_BENCH_CACHE instead of --cache" >&2
      exit 2 ;;
    --cpus=*) limit=(--cpus "${arg#--cpus=}") ;;
  esac
  if [ "$previous" = --cpus ]; then
    limit=(--cpus "$arg")
  fi
  previous=$arg
done
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cache="${PARLEML_BENCH_CACHE:-$HOME/.cache/parleml-bench}"
mkdir -p "$cache"

digest_of() {  # the image's registry digest, empty when it has none locally
  docker image inspect --format '{{if .RepoDigests}}{{index .RepoDigests 0}}{{end}}' "$1" 2>/dev/null || true
}
digest="$(digest_of "$image")"
if [ -z "$digest" ]; then
  if ! docker pull --quiet "$image" >/dev/null; then
    echo "[bench] could not pull $image: check the name and tag (ghcr.io/parleml/parleml:<version>) and that Docker runs" >&2
    exit 1
  fi
  digest="$(digest_of "$image")"
fi
if [ -z "$digest" ]; then
  echo "[bench] $image has no registry digest (an image built locally?): run a published image, so the run is pinned" >&2
  exit 1
fi
echo "[bench] image $digest, $script"

user=()
if [ "$(uname -s)" = Linux ]; then
  user=(--user "$(id -u):$(id -g)" -e HOME=/tmp)
fi

docker run --rm ${user[@]+"${user[@]}"} ${limit[@]+"${limit[@]}"} \
  -e PARLEML_IMAGE_DIGEST="$digest" \
  -v "$here":/bench -v "$cache":/cache -w /bench \
  --entrypoint bash "$digest" -c '
    set -euo pipefail
    py=/app/.venv/bin/python
    if ! "$py" -c "import pyarrow, psutil, filelock" 2>/dev/null; then
      pip --python "$py" install --quiet --no-cache-dir --target /tmp/bench-deps \
        $(grep -E "^(pyarrow|psutil|filelock)==" requirements.txt)
      export PYTHONPATH=/tmp/bench-deps
    fi
    script=$1
    shift
    exec "$py" "$script" --cache /cache "$@"
  ' bash "$script" "$@"
