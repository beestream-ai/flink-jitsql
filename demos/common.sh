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
# Helpers shared by the demo scripts. Sourced, never run directly.
#
# The paths themselves live in 3-env.sh, which is also the thing a person
# sources by hand to get a shell the demos run in.

_common_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The report is noise inside a script, but swallowing it outright turns any
# failure in there into a script that exits silently, which is how a bug in it
# cost an afternoon. Keep it quiet when it works, show everything when it does
# not.
_env_out="$(source "$_common_dir/3-env.sh" 2>&1)" || {
    printf '%s\n' "$_env_out" >&2
    printf '\n\033[1;31mERROR: 3-env.sh failed -- see above\033[0m\n' >&2
    exit 1
}
# shellcheck source=/dev/null
source "$_common_dir/3-env.sh" > /dev/null
unset _common_dir _env_out

# --- Hadoop ----------------------------------------------------------------
# flink-sql-parquet bundles org.apache.parquet.* and none of org.apache.hadoop.*,
# so a Parquet table needs a real Hadoop client on the classpath -- one
# consistent version of it. A find over ~/.m2 picks up two Hadoop versions and
# three woodstox builds and fails at run time with a NoSuchMethodError, so the
# classpath is resolved by Maven once and cached.
hadoop_classpath() {
    local cache="$DEMO_ROOT/.hadoop-classpath"
    if [[ -s "$cache" ]]; then cat "$cache"; return; fi
    local tmp; tmp="$(mktemp -d)"
    cat > "$tmp/pom.xml" <<'POM'
<project xmlns="http://maven.apache.org/POM/4.0.0"><modelVersion>4.0.0</modelVersion>
  <groupId>local</groupId><artifactId>hadoopcp</artifactId><version>1</version>
  <dependencies><dependency><groupId>org.apache.hadoop</groupId>
    <artifactId>hadoop-client</artifactId><version>3.3.4</version></dependency></dependencies>
</project>
POM
    (cd "$tmp" && mvn -q dependency:build-classpath -Dmdep.outputFile=cp.txt >/dev/null 2>&1)
    mkdir -p "$DEMO_ROOT"; cp "$tmp/cp.txt" "$cache"; rm -rf "$tmp"; cat "$cache"
}


# --- demo 3's query ---------------------------------------------------------
# GpuTriagePipeline is in beestream-ai/flink-jitsql-benchmarking, which is private,
# so on most machines there is no such jar and demo 3 cannot run. Checked before its
# 1.44 GiB model and two engine builds rather than after them.
: "${LLM_PIPELINE_JAR:=$(dirname "$PROVIDER_SRC")/flink-jitsql-benchmarking/target/flink-jitsql-benchmarking-0.1.0-SNAPSHOT.jar}"
export LLM_PIPELINE_JAR
have_llm_pipeline() { [[ -f "$LLM_PIPELINE_JAR" ]]; }
no_llm_pipeline() {
    cat <<TXT
  Demo 3 needs a jar that is not in this repository:
    $LLM_PIPELINE_JAR
  It comes from beestream-ai/flink-jitsql-benchmarking, which is private. With
  access, run 'mvn package' there and set LLM_PIPELINE_JAR to the jar.
  The other demos do not need it.
TXT
}

# --- TaskManager JVM options ----------------------------------------------
# tornado.printKernel and tornado.print.bytecodes are read on the TASKMANAGER,
# into static finals at class init. Setting them in JVM_ARGS reaches only the
# client, which compiles nothing -- so they have to go into config.yaml before
# the cluster starts. Added for the life of one run and always restored.
_TM_CFG_BAK=""
tm_opts_add() {
    local flags="$1"
    local cfg="$FLINK_HOME/conf/config.yaml"
    [[ -n "$flags" ]] || return 0
    _TM_CFG_BAK="$(mktemp)"
    cp "$cfg" "$_TM_CFG_BAK"
    python3 - "$cfg" "$flags" <<'PYCFG'
import re, sys
p, flags = sys.argv[1], sys.argv[2]
s = open(p).read()
# config.yaml is nested YAML -- env: / java: / opts: / all: -- so the key is
# matched by indent, not as a flat env.java.opts.all:.
m = re.search(r'^(\s+)all:[ \t]*(.*)$', s, re.M)
if m is None:
    sys.exit("could not find env.java.opts.all in " + p)
add = " ".join(f for f in flags.split() if f not in m.group(2))
if add:
    s = s[:m.start()] + f"{m.group(1)}all: {m.group(2)} {add}" + s[m.end():]
    open(p, "w").write(s)
PYCFG
}
tm_opts_restore() {
    if [[ -n "${_TM_CFG_BAK:-}" && -f "$_TM_CFG_BAK" ]]; then
        mv -f "$_TM_CFG_BAK" "$FLINK_HOME/conf/config.yaml"
        _TM_CFG_BAK=""
    fi
}

# Where TornadoVM writes kernels and bytecodes: a TaskManager's stdout, which
# is its .out file, not the .log everyone opens first.
tm_out() { ls -t "$FLINK_HOME"/log/*taskexecutor*.out 2>/dev/null | head -1; }

demo_banner() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
demo_die()    { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

cluster_running() { curl -s -m 2 "http://localhost:8081/overview" >/dev/null 2>&1; }

# Hadoop's ShutdownHookManager runs after Flink closes the job classloader and
# trips the leak check, so every Parquet demo ends in an IllegalStateException
# stack trace -- after the result, affecting nothing, but it reads as a failure.
# 1-fetch.sh sets this, but only when it runs: an install made before the
# setting existed, or one whose config.yaml was regenerated, would not have it.
# Ensured here instead, where every demo passes.
ensure_quiet_classloader() {
    local cfg="$FLINK_HOME/conf/config.yaml"
    [[ -f "$cfg" ]] || return 0
    grep -q "^classloader.check-leaked-classloader:" "$cfg" && return 0
    printf '\nclassloader.check-leaked-classloader: false\n' >> "$cfg"
    echo "  config.yaml: disabled the leaked-classloader check (Hadoop shutdown-hook noise)"
}

# A deployment policy, not a query setting -- which is the whole point of
# putting it here rather than in the example's source. A device's SIN and COS
# come from its own math library, which is not required to agree with
# java.lang.Math to the last bit, so a projection computing one is refused
# unless the operator has said that is acceptable. It gives up the output-VALUE
# guarantee and nothing else: a drifting value that could reach a filter, join,
# grouping or sort is refused either way, so which rows come back never depends
# on it. The haversine demo needs it; the regex and triage demos do not.
ensure_approximate_projections() {
    local cfg="$FLINK_HOME/conf/config.yaml"
    [[ -f "$cfg" ]] || return 0
    grep -q "^table.exec.accelerator.approximate-projections:" "$cfg" && return 0
    printf '\ntable.exec.accelerator.approximate-projections: true\n' >> "$cfg"
    echo "  config.yaml: allowed approximate projections (device SIN/COS may differ in the last bit)"
}

# REUSE=1 keeps a cluster that is already up, so successive demos land in the
# same web UI and the earlier jobs stay visible. A restart is still required
# whenever the TaskManager JVM options change -- the print flags -- because
# those are only read at JVM start.
cluster_up() {
    ensure_quiet_classloader
    ensure_approximate_projections
    if [[ "${REUSE:-0}" == 1 ]] && cluster_running; then
        echo "  reusing the cluster already running at http://localhost:8081"
        return 0
    fi
    "$FLINK_HOME/bin/stop-cluster.sh" >/dev/null 2>&1 || true
    "$FLINK_HOME/bin/start-cluster.sh" >/dev/null 2>&1
    sleep 6
}
cluster_down() { "$FLINK_HOME/bin/stop-cluster.sh" >/dev/null 2>&1 || true; }
