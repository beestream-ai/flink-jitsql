#!/usr/bin/env bash
#
# Copyright (c) 2026 Beestream Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# The one to run first: one Flink SQL query, on the GPU and then on the CPU.
#
#   ./simple-demo.sh              2,000,000 points
#   ./simple-demo.sh --rows 8000000
#   ./simple-demo.sh --yes        do not ask before the first-time setup
#
# On a machine that is not set up it offers to run 1-fetch.sh, which downloads
# TornadoVM and builds Flink. That happens once; afterwards this takes about a
# minute.
#
# It fails, rather than printing a right answer, if the query did not run on the
# GPU or if the two answers differ.
set -euo pipefail
cd "$(dirname "$0")"

ROWS=2000000; YES=0
while [[ $# -gt 0 ]]; do case "$1" in
    --rows) ROWS="${2:?--rows needs a number}"; shift 2 ;;
    --yes|-y) YES=1; shift ;;
    -h|--help) sed -n '/^# The one to run/,/^set -/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument $1 (try --help)" >&2; exit 2 ;;
esac; done
[[ "$ROWS" =~ ^[1-9][0-9]*$ ]] || { echo "--rows needs a number, not '$ROWS'" >&2; exit 2; }

source ./common.sh

command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q GPU \
    || demo_die "no NVIDIA GPU found (nvidia-smi reports none). This demo needs one."

# --- first-time setup ------------------------------------------------------
is_set_up() {
    [[ -d "${TORNADOVM_HOME:-}" && -x "$FLINK_HOME/bin/flink" ]] \
        && compgen -G "$FLINK_HOME/lib/flink-jitsql-plugin-*.jar" >/dev/null \
        && [[ -f "$PROVIDER_SRC/flink-jitsql-bench/target/HaversineSQLExample.jar" ]]
}
if ! is_set_up; then
    demo_banner "first-time setup"
    cat <<TXT
  This machine is not set up yet. ./1-fetch.sh --skip-llm will:
    - download the latest TornadoVM release and NVIDIA's libcudf
    - clone and build Flink, with the accelerator interface it needs
    - build this repository
  into $DEMO_ROOT. It takes 40-70 minutes, most of it Flink, and happens once.

TXT
    if [[ $YES == 0 ]]; then
        [[ -t 0 ]] || demo_die "not set up, and no terminal to ask on. Re-run with --yes to allow it."
        read -r -p "  Run it now? [y/N] " answer
        [[ "$answer" == [yY]* ]] || { echo "  Nothing was installed."; exit 1; }
    fi
    ./1-fetch.sh --skip-llm
    source ./common.sh
    is_set_up || demo_die "the setup finished but something is still missing; see the output above"
fi

# --- the two runs ----------------------------------------------------------
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

run() {   # name, then demo-haversine.sh's arguments
    local name="$1"; shift
    if ! ./demo-haversine.sh --rows "$ROWS" "$@" > "$OUT/$name" 2>&1; then
        cat "$OUT/$name" >&2
        demo_die "the $name run failed; its output is above"
    fi
}
# The result row: | points | nearest | farthest |
answer() {
    awk -F'|' -v rows="$ROWS" '{ gsub(/ /, "") } $2 == rows { print $3, $4; exit }' "$OUT/$1"
}

demo_banner "the query"
cat <<TXT
  SELECT COUNT(*), MIN(nearest_km), MAX(nearest_km)
  FROM (SELECT LEAST(<distance to each of 20 depots>) AS nearest_km FROM Points)

  $ROWS points on the globe, and how far each is from its nearest depot.
  Ordinary Flink SQL: nothing in it mentions a GPU.
TXT

demo_banner "1/2  on the GPU"
run GPU --print-kernel
grep -q "Accelerated on this TaskManager" "$OUT/GPU" \
    || { cat "$OUT/GPU" >&2; demo_die "the query ran on the CPU, not the GPU; its output is above"; }
KERNEL="$(tm_out)"
grep -q '__global__' "${KERNEL:-/dev/null}" \
    || demo_die "TornadoVM compiled no kernel, so this did not run on the GPU (looked in ${KERNEL:-no log})"
read -r GPU_MIN GPU_MAX <<< "$(answer GPU)" || true
[[ -n "${GPU_MAX:-}" ]] || { cat "$OUT/GPU" >&2; demo_die "no result in the GPU run's output"; }
echo "  nearest $GPU_MIN km, farthest $GPU_MAX km"
echo
echo "  TornadoVM compiled this CUDA from the SQL while the job started. The start of it,"
echo "  up to the distance to the first depot:"
echo
awk '/while \(i < n\)/ { on = 1 } on { sub(/  \/\/ .*/, ""); print "  " $0 } on && /asin/ { getline; sub(/  \/\/ .*/, ""); print "  " $0; print "      ..."; exit }' "$KERNEL"

demo_banner "2/2  the same query on the CPU"
run CPU --cpu
if grep -q "Accelerated on this TaskManager" "$OUT/CPU"; then
    demo_die "the CPU run was accelerated, so there is nothing to compare with"
fi
read -r CPU_MIN CPU_MAX <<< "$(answer CPU)" || true
[[ -n "${CPU_MAX:-}" ]] || { cat "$OUT/CPU" >&2; demo_die "no result in the CPU run's output"; }
echo "  nearest $CPU_MIN km, farthest $CPU_MAX km"

# Not compared as text: a device's sin and asin may differ from Java's in the
# last digit, which the demo configuration allows.
close() { awk -v a="$1" -v b="$2" 'BEGIN { d = a - b; if (d < 0) d = -d; m = (a < 0 ? -a : a); exit !(d <= 1e-9 * m) }'; }
demo_banner "result"
close "$CPU_MIN" "$GPU_MIN" && close "$CPU_MAX" "$GPU_MAX" \
    || demo_die "the GPU and the CPU gave different answers"
cat <<TXT
  Same answer from both, to within floating-point rounding.
  TornadoVM: $TORNADOVM_HOME
  The whole kernel: ./demo-haversine.sh --print-kernel
TXT
