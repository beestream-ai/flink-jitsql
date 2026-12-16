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
# Demo 1 -- a Flink SQL expression compiled to a CUDA kernel.
#
#   ./demo-haversine.sh                 8,000,000 points
#   ./demo-haversine.sh --rows 2000000
#   ./demo-haversine.sh --print-kernel     the generated CUDA, in the TaskManager .out
#   ./demo-haversine.sh --print-bytecodes  the TornadoVM bytecodes, same place
#   ./demo-haversine.sh --cpu           the same query with the accelerator off
#   ./demo-haversine.sh --keep-cluster  leave the cluster up afterwards, so the
#                                       web UI at http://localhost:8081 still
#                                       shows the finished job
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
[[ -f "$DEMO_ROOT/env.sh" ]] && source "$DEMO_ROOT/env.sh" && source ./common.sh

ROWS=8000000; PRINT_KERNEL=0; PRINT_BYTECODES=0; ARM=device; KEEP=0; REUSE=0
while [[ $# -gt 0 ]]; do case "$1" in
    --rows) ROWS="$2"; shift 2 ;;
    --print-kernel) PRINT_KERNEL=1; shift ;;
    --print-bytecodes) PRINT_BYTECODES=1; shift ;;
    --cpu) ARM=cpu; shift ;;
    --keep-cluster) KEEP=1; shift ;;
    --reuse-cluster) REUSE=1; KEEP=1; shift ;;
    *) demo_die "unknown argument $1" ;;
esac; done

JAR="$PROVIDER_SRC/flink-jitsql-bench/target/HaversineSQLExample.jar"
[[ -f "$JAR" ]] || demo_die "no example jar at $JAR -- run ./1-fetch.sh"
DATA="$DATA_ROOT/haversine-$ROWS"

export HADOOP_CLASSPATH="$(hadoop_classpath)"
# A program argument, not a -D: the example sets table.exec.accelerator.enabled on
# its own TableEnvironment, which overrides anything given to the client JVM.
ARGS=()
[[ $ARM == cpu ]] && ARGS+=(--cpu)
TM_FLAGS=""
[[ $PRINT_KERNEL == 1 ]]    && TM_FLAGS="$TM_FLAGS -Dtornado.printKernel=true"
[[ $PRINT_BYTECODES == 1 ]] && TM_FLAGS="$TM_FLAGS -Dtornado.print.bytecodes=true"
if [[ -n "$TM_FLAGS" && "$REUSE" == 1 ]] && cluster_running; then
    demo_die "--reuse-cluster cannot be combined with the print flags: those are
  TaskManager JVM options, read only when the JVM starts. Drop --reuse-cluster,
  or run ./stop.sh first so a fresh cluster picks them up."
fi
tm_opts_add "$TM_FLAGS"

demo_banner "Haversine -- $ROWS points, ${ARM}"
cat <<'TXT'
  SELECT COUNT(*), MIN(nearest_km), MAX(nearest_km)
  FROM (SELECT LEAST(<20 haversine distances>) AS nearest_km FROM Points)

  Ordinary Flink SQL. No hint, no annotation, nothing that names a device.
  The projection -- about 360 weighted operations a row -- is lowered to the
  accelerator IR and compiled to a CUDA kernel at job start.
TXT
cluster_up
trap '[[ $KEEP == 1 ]] || cluster_down; tm_opts_restore' EXIT
# Only decisions logged from here on are this run's. With --reuse-cluster the log
# still holds those of earlier jobs.
TM_LOG="$(ls -t "$FLINK_HOME"/log/*taskexecutor*.log 2>/dev/null | head -1 || true)"
LOG_FROM=1
[[ -n "$TM_LOG" ]] && LOG_FROM=$(( $(wc -l < "$TM_LOG") + 1 ))
"$FLINK_HOME/bin/flink" run -c ai.beestream.flink.jitsql.bench.HaversineSQLExample \
    "$JAR" "$ROWS" "$DATA" ${ARGS[@]+"${ARGS[@]}"} 2>&1 | grep -vE "^SLF4J|^WARNING"

if [[ -n "$TM_FLAGS" ]]; then
    echo
    demo_banner "what TornadoVM printed"
    echo "  TaskManager stdout: $(tm_out)"
    [[ $PRINT_KERNEL == 1 ]]    && echo "    the generated CUDA -- nothing in this repository contains it;"
    [[ $PRINT_KERNEL == 1 ]]    && echo "    the constants are the depot coordinates in radians"
    [[ $PRINT_BYTECODES == 1 ]] && echo "    the TornadoVM bytecodes -- ALLOC / TRANSFER / LAUNCH per task"
fi

echo
demo_banner "where it ran"
# The log line carries the provider's "claims NNx over CPU" estimate. That is a
# static model used to decide whether to offload at all -- it is not measured
# here and it is nothing like the end-to-end speedup, so it is cut rather than
# shown next to a result it does not describe.
tail -n "+$LOG_FROM" "${TM_LOG:-/dev/null}" \
    | grep -E "Accelerated on this TaskManager|Accelerator declined" \
    | tail -1 | sed 's/^.*\] - //; s/: provider \([a-z]*\) claims.*/  (provider: \1)/' \
    || echo "  (no accelerator decision logged -- it ran on the CPU)"

if [[ $KEEP == 1 ]]; then
    echo
    echo "  cluster left running: http://localhost:8081  (stop it with $FLINK_HOME/bin/stop-cluster.sh)"
fi
