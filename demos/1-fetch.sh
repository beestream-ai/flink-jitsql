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
# Step 1 of 3 -- download the latest TornadoVM release, fetch and build Flink and
# this repository against it, then deploy the provider into the Flink distribution.
#
#   ./1-fetch.sh                    everything, including demo 3's jitllm and
#                                   llama.cpp (the model comes from script 2)
#   ./1-fetch.sh --skip-llm         the first two demos only
#   ./1-fetch.sh --only-llm         just the demo 3 parts, onto an existing setup
#   ./1-fetch.sh --skip-flink       when Flink is already built
#   ./1-fetch.sh --skip-tornadovm   keep the TornadoVM SDK already installed
#   ./1-fetch.sh --tornadovm-from-source   build TornadoVM's develop branch instead
#                                   of downloading a release
#   TORNADOVM_VERSION=8.3.0 ./1-fetch.sh   a particular release, not the latest
#
# Idempotent: re-running skips what is already done, so a failed step can be
# fixed and the script re-run. Budget 40-70 minutes on a cold machine; Flink's
# own build is most of it.
#
# Requires: an NVIDIA GPU with a CUDA toolkit, JDK 21, Maven, CMake, Python 3,
# git, and a C++20 compiler. Everything else it fetches or builds.
#
# Then:  ./2-generate-data.sh   and   source ./3-env.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh

SKIP_FLINK=0; SKIP_TORNADO=0; TORNADO_FROM_SOURCE=0; SKIP_PROVIDER=0; WITH_LLM=1
for a in "$@"; do case "$a" in
    --skip-flink) SKIP_FLINK=1 ;;
    --skip-tornadovm) SKIP_TORNADO=1 ;;
    --tornadovm-from-source) TORNADO_FROM_SOURCE=1 ;;
    --skip-llm) WITH_LLM=0 ;;
    --with-llm) WITH_LLM=1 ;;   # kept: it was the opt-in before the default changed
    --only-llm) SKIP_FLINK=1; SKIP_TORNADO=1; SKIP_PROVIDER=1; WITH_LLM=1 ;;
    *) demo_die "unknown argument $a" ;;
esac; done

TORNADOVM_REPO="${TORNADOVM_REPO:-https://github.com/beehive-lab/TornadoVM.git}"
# "latest" is resolved when this runs, so a new TornadoVM release is picked up by
# re-running the script. Set a version, such as 8.3.0, to stay on one.
TORNADOVM_VERSION="${TORNADOVM_VERSION:-latest}"
TORNADOVM_BRANCH="${TORNADOVM_BRANCH:-develop}"   # --tornadovm-from-source only
FLINK_REPO="${FLINK_REPO:-https://github.com/beestream-ai/flink.git}"
FLINK_BRANCH="${FLINK_BRANCH:-gpu-offload}"


# Clone a repository if it is not there; if it is, leave it alone unless it is
# already on the branch we want and clean. A demo setup script has no business
# switching someone's branch or discarding their work, and a tree that is
# deliberately on something else is usually deliberate.
ensure_repo() {
    local dir="$1" url="$2" branch="$3" name="$4"
    # -d "$dir/.git" is not enough: in a git worktree .git is a file.
    if ! git -C "$dir" rev-parse --git-dir >/dev/null 2>&1; then
        echo "  cloning $name -> $dir ($branch)"
        git clone --branch "$branch" "$url" "$dir"
        return
    fi
    local cur; cur="$(git -C "$dir" rev-parse --abbrev-ref HEAD)"
    if [[ -n "$(git -C "$dir" status --porcelain)" ]]; then
        echo "  $name: $dir is on '$cur' with local changes -- left untouched"
    elif [[ "$cur" != "$branch" ]]; then
        echo "  $name: $dir is on '$cur', not '$branch' -- left untouched"
        echo "         (check it out yourself, or point ${name^^}_SRC elsewhere)"
    else
        if git -C "$dir" fetch --quiet origin "$branch" 2>/dev/null \
           && git -C "$dir" merge --quiet --ff-only "origin/$branch" 2>/dev/null; then
            echo "  $name: $dir on '$branch' -- up to date with origin"
        else
            # A fork checked out under a different remote name, or a branch that
            # exists only locally. Nothing to do, and nothing worth failing over.
            echo "  $name: $dir on '$branch' -- kept as is (no fast-forward from origin)"
        fi
    fi
}

# The version of the newest published release, read from where releases/latest
# redirects. Not the REST API, which rate-limits anonymous callers.
latest_tornadovm() {
    local url
    url="$(curl -fsS -o /dev/null -w '%{redirect_url}' "${TORNADOVM_REPO%.git}/releases/latest")" || return 1
    [[ "$url" == */releases/tag/v* ]] || return 1
    printf '%s' "${url##*/v}"
}

# The Maven version matching an SDK: the kernels compiled here and the runtime
# that loads them must come from the same one. A release records "8.3.0" and a
# source build "8.3.1-jdk21-dev", while Maven always wants the JDK qualifier.
sdk_maven_version() {
    local v; v="$(sed -n 's/^version=//p' "$1/etc/tornado.release" 2>/dev/null)"
    [[ -n "$v" ]] || return 1
    [[ "$v" == *-jdk* ]] || v="$v-jdk21"
    printf '%s' "$v"
}

# Download a released CUDA SDK. Each version gets its own root with the layout a
# source build has (<root>/dist/*/*/), because that is where 3-env.sh and
# llm-bench-setup.sh look, and two versions under one root would be ambiguous.
install_tornadovm_release() {
    local v="$TORNADOVM_VERSION" arch name root tmp
    if [[ "$v" == latest ]]; then
        v="$(latest_tornadovm)" || demo_die "could not find the latest TornadoVM release.
  Check the network, or name a version:  TORNADOVM_VERSION=8.3.0 ./1-fetch.sh"
        echo "  latest release: $v"
    fi
    v="${v#v}"; v="${v%-jdk21}"
    case "$(uname -m)" in
        x86_64)  arch=amd64 ;;
        aarch64) arch=aarch64 ;;
        *) demo_die "TornadoVM publishes no Linux CUDA SDK for $(uname -m)" ;;
    esac
    name="tornadovm-$v-jdk21-cuda-linux-$arch"
    root="$DEMO_ROOT/tornadovm-sdk/$v"
    if [[ -d "$root/dist/$name" ]]; then
        echo "  already at $root/dist/$name"
    else
        mkdir -p "$root"
        tmp="$(mktemp -d "$root/.download.XXXXXX")"
        mkdir "$tmp/sdk"
        echo "  downloading $name"
        if ! curl -fL --progress-bar -o "$tmp/sdk.tar.gz" \
                "${TORNADOVM_REPO%.git}/releases/download/v$v/$name.tar.gz" \
           || ! tar -xzf "$tmp/sdk.tar.gz" -C "$tmp/sdk"; then
            rm -rf "$tmp"; rmdir "$root" 2>/dev/null || true
            demo_die "could not download or unpack $name"
        fi
        # Moved into place only once complete, so an interrupted run is not
        # mistaken for an installed SDK.
        mkdir -p "$root/dist"
        mv "$tmp/sdk" "$root/dist/$name"
        rm -rf "$tmp"
    fi
    TORNADOVM_SRC="$root"
    TORNADOVM_HOME="$(ls -d "$root/dist/$name"/*/ | head -1)"; TORNADOVM_HOME="${TORNADOVM_HOME%/}"
    export TORNADOVM_SRC TORNADOVM_HOME
    # A release ships the argfile as a template; a source build writes the real one.
    TORNADOVM_HOME="$TORNADOVM_HOME" envsubst \
        < "$TORNADOVM_HOME/tornado-argfile.template" > "$TORNADOVM_HOME/tornado-argfile"
}

# ---------------------------------------------------------------------------
demo_banner "1/7  preflight"
# ---------------------------------------------------------------------------
command -v nvidia-smi >/dev/null || demo_die "no nvidia-smi: this needs an NVIDIA GPU"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[[ -n "${JAVA_HOME:-}" ]] || demo_die "no JDK 21 found. Set JAVA_HOME to one."
"$JAVA_HOME/bin/javac" -version 2>&1 | grep -q " 21" || demo_die "JAVA_HOME is not a JDK 21: $JAVA_HOME"
echo "JDK      $JAVA_HOME"
for t in mvn cmake python3 git g++ curl envsubst; do command -v $t >/dev/null || demo_die "missing: $t"; done

# A CUDA toolkit that has cudnn.h lets the cuDNN and CUTLASS bindings build,
# which the LLM demo wants for its fused attention. Without one the other two
# demos are unaffected and the LLM demo still runs, on a slower prefill path.
if [[ -z "${CUDA_PATH:-}" && -n "${CUDA_HOME:-}" ]]; then
    [[ -f "${CUDA_HOME}/include/cuda_runtime.h" ]] && export CUDA_PATH="${CUDA_HOME}"
fi
[[ -n "${CUDA_PATH:-}" ]] || demo_die \
    "no CUDA toolkit found. Put nvcc on PATH, or set CUDA_HOME (or CUDA_PATH) to the toolkit."
echo "CUDA     $CUDA_PATH"
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:--allow-unsupported-compiler}"

# The precondition that actually matters is that nvcc accepts this host's C++
# standard library -- not that any library is installed. cudnn-jni and
# cutlass-jni compile C++ through nvcc, and a toolkit older than the host GCC
# fails at cmake's compiler-identification step with errors inside
# <type_traits> ("identifier \"char8_t\" is undefined" and similar). That reads
# like a missing dependency and is not one: CUTLASS is fetched by cutlass-jni
# itself, as a sparse checkout of NVIDIA/cutlass.
_probe="$(mktemp -d)"; printf '#include <type_traits>\nint main(){return 0;}\n' > "$_probe/p.cu"
if ! "$CUDA_PATH/bin/nvcc" -std=c++17 -c "$_probe/p.cu" -o "$_probe/p.o" >"$_probe/err" 2>&1; then
    rm -rf "$_probe"
    demo_die "nvcc at $CUDA_PATH cannot compile against this host's libstdc++ ($(g++ -dumpversion 2>/dev/null)).
  cudnn-jni and cutlass-jni will fail at cmake compiler identification, which
  looks like a missing library and is not one.
  Use a newer CUDA toolkit, or put a wrapper nvcc that passes
  -allow-unsupported-compiler first on PATH, and set CUDA_PATH to it."
fi
rm -rf "$_probe"
mkdir -p "$DEMO_ROOT" "$DATA_ROOT"

# ---------------------------------------------------------------------------
demo_banner "2/7  TornadoVM"
# ---------------------------------------------------------------------------
if [[ $SKIP_TORNADO == 1 ]]; then
    echo "  skipped: using ${TORNADOVM_HOME:-the one under $TORNADOVM_SRC}"
elif [[ $TORNADO_FROM_SOURCE == 1 ]]; then
    echo "  built from source after RAPIDS, which its cuDF shim compiles against"
else
    install_tornadovm_release
fi

# ---------------------------------------------------------------------------
demo_banner "3/7  RAPIDS libcudf"
# ---------------------------------------------------------------------------
# The cuDF shim links against RAPIDS. It is a binary distribution, so it is
# fetched rather than built; the pip wheels are the only packaging that does
# not require conda.
#
# The RAPIDS release has to be the one the shim was compiled against, not the
# newest. RAPIDS puts its version in every symbol (rmm::_RMM_26_8::...), so with
# any other the TaskManager dies on "symbol lookup error" when a kernel starts.
rapids_release() {   # the release a library was built as, or for: 26.8
    # In a mangled name, rmm9_RMM_26_816cuda_stream_view, the next name follows
    # with nothing between; the 9 is how long this one is.
    local m; m="$(grep -aoE -m1 'rmm[0-9]+_RMM_[0-9]+_[0-9]+' "$1" 2>/dev/null | head -1)" || true
    [[ "$m" =~ ^rmm([0-9]+)(_RMM_.*)$ ]] || return 0
    m="${BASH_REMATCH[2]:0:${BASH_REMATCH[1]}}"; m="${m#_RMM_}"
    printf '%s' "${m/_/.}"
}
WANT_RAPIDS=""
if [[ $SKIP_TORNADO == 1 || $TORNADO_FROM_SOURCE == 0 ]]; then
    WANT_RAPIDS="$(rapids_release "${TORNADOVM_HOME:-}/lib/libtornado-cudf.so")"
fi
if [[ -d "$RAPIDS_HOME/libcudf/lib64" ]]; then
    HAVE_RAPIDS="$(rapids_release "$RAPIDS_HOME/librmm/lib64/librmm.so")"
    echo "already at $RAPIDS_HOME (${HAVE_RAPIDS:-unknown release})"
    [[ -z "$WANT_RAPIDS" || -z "$HAVE_RAPIDS" || "$WANT_RAPIDS" == "$HAVE_RAPIDS" ]] || demo_die \
        "this TornadoVM needs RAPIDS $WANT_RAPIDS, and $RAPIDS_HOME holds $HAVE_RAPIDS.
  Remove or rename that directory and re-run; the right release is then downloaded."
else
    RAPIDS_VERSION="${RAPIDS_VERSION:-${WANT_RAPIDS:-26.8}.*}"
    echo "fetching RAPIDS $RAPIDS_VERSION wheels into $RAPIDS_HOME (about 1.3 GB)"
    tmp="$(mktemp -d)"
    python3 -m pip install --quiet --target "$tmp" \
        "libcudf-cu12==$RAPIDS_VERSION" "librmm-cu12==$RAPIDS_VERSION" "libkvikio-cu12==$RAPIDS_VERSION" \
        rapids-logger nvidia-nvcomp-cu12 \
        || demo_die "pip could not fetch the RAPIDS wheels"
    mkdir -p "$RAPIDS_HOME"
    cp -r "$tmp"/* "$RAPIDS_HOME/"
    rm -rf "$tmp"
fi
for d in libcudf/lib64 librmm/lib64 libkvikio/lib64 rapids_logger/lib64 \
         nvidia/libnvcomp/lib64 libkvikio_cu12.libs; do
    [[ -d "$RAPIDS_HOME/$d" ]] || echo "  warning: $RAPIDS_HOME/$d is missing; cuDF may report itself unavailable"
done
_tornado_home="${TORNADOVM_HOME:-}"; _tornado_src="$TORNADOVM_SRC"
source ./common.sh   # re-resolve now that RAPIDS exists
# ...but not the SDK, which an env.sh from an earlier run would put back.
TORNADOVM_SRC="$_tornado_src"; [[ -z "$_tornado_home" ]] || TORNADOVM_HOME="$_tornado_home"
export TORNADOVM_SRC TORNADOVM_HOME

if [[ $SKIP_TORNADO == 0 ]]; then
    if [[ $TORNADO_FROM_SOURCE == 1 ]]; then
        # env.sh from an earlier run may point at a downloaded release.
        [[ "$TORNADOVM_SRC" == "$DEMO_ROOT"/tornadovm-sdk/* ]] && TORNADOVM_SRC="$DEMO_ROOT/TornadoVM"
        ensure_repo "$TORNADOVM_SRC" "$TORNADOVM_REPO" "$TORNADOVM_BRANCH" tornadovm
        (
          cd "$TORNADOVM_SRC"
          # bin/compile is the canonical build: it also writes etc/tornado.backend,
          # share/java/graalJars and the argfile, none of which a plain `mvn
          # install` produces -- without the argfile every demo reports "no
          # TornadoVM CUDA SDK".
          # cuda-backend already builds cuda, cudnn-jni, cudf-jni and cutlass-jni,
          # and cutlass-jni fetches CUTLASS itself (a sparse checkout of
          # NVIDIA/cutlass); none of the three needs a separate step or a library
          # installed up front.
          python3 bin/compile --jdk jdk21 --backend cuda
        )
        export TORNADOVM_HOME="$(ls -d "$TORNADOVM_SRC"/dist/*/*/ | head -1)"; TORNADOVM_HOME="${TORNADOVM_HOME%/}"
    fi
    PATH="$JAVA_HOME/bin:$PATH" "$TORNADOVM_HOME/bin/tornado" --devices | sed -n '1,8p'
    # A missing cuDF shim is the most expensive silent failure here: the SDK
    # loads, reports CUDADriver, lists tornado.cudf in --add-modules, and every
    # cuDF region then declines and returns the right answer on the CPU. The
    # only symptom is that demo 2 takes 35 s instead of 5 s.
    if [[ -z "$(find "$TORNADOVM_HOME" -name 'libtornado-cudf.so' -print -quit)" ]]; then
        demo_die "this TornadoVM SDK has no cuDF shim (no libtornado-cudf.so).
  A release has shipped it since 8.1.0. For a source build:
  CUDF_HOME=${CUDF_HOME:-<unset>} RMM_HOME=${RMM_HOME:-<unset>}
  Both must be set when bin/compile runs; its cmake step produces nothing
  without them and still reports success."
    fi
fi
export TORNADOVM_HOME="${TORNADOVM_HOME:-$(ls -d "$TORNADOVM_SRC"/dist/*/*/ | head -1)}"
TORNADOVM_HOME="${TORNADOVM_HOME%/}"

# ---------------------------------------------------------------------------
demo_banner "4/7  Flink (the long one -- 20-40 minutes the first time)"
# ---------------------------------------------------------------------------
if [[ $SKIP_FLINK == 0 ]]; then
    ensure_repo "$FLINK_SRC" "$FLINK_REPO" "$FLINK_BRANCH" flink
    (cd "$FLINK_SRC" && mvn -q -T1C install -DskipTests -Dcheckstyle.skip -Dspotless.check.skip=true \
                            -Drat.skip=true -Dmaven.javadoc.skip=true -Denforcer.skip=true)
fi
[[ -d "$FLINK_HOME" ]] || demo_die "no Flink distribution at $FLINK_HOME"

if [[ $SKIP_PROVIDER == 0 ]]; then
# ---------------------------------------------------------------------------
demo_banner "5/7  the accelerator provider and the example jars"
# ---------------------------------------------------------------------------
# This script ships inside the provider repository, so the provider is already
# here -- it is the clone the person is standing in. Nothing is fetched or
# checked out for it: doing so would switch the branch under someone who is
# working on one, or fail outright on a dirty tree. It is only built.
echo "provider: $PROVIDER_SRC ($(git -C "$PROVIDER_SRC" rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'not a git checkout'))"
TVM_VERSION="$(sdk_maven_version "$TORNADOVM_HOME")" \
    || demo_die "cannot tell which TornadoVM this is: no version in $TORNADOVM_HOME/etc/tornado.release"
echo "building against TornadoVM $TVM_VERSION"
# clean, because Maven does not recompile for a changed dependency version, and
# classes left from another TornadoVM fail at run time: "has no writeReplace()".
(cd "$PROVIDER_SRC" && mvn -q -DskipTests -Dcheckstyle.skip -Dspotless.check.skip=true -Drat.skip=true \
                          -Dtornado.version="$TVM_VERSION" clean install)

# ---------------------------------------------------------------------------
demo_banner "6/7  deploying into the Flink distribution"
# ---------------------------------------------------------------------------
TORNADOVM_HOME="$TORNADOVM_HOME" FLINK_SRC="$FLINK_SRC" \
    PROVIDER_JAR="$(ls "$PROVIDER_SRC"/flink-jitsql-plugin/target/flink-jitsql-plugin-*.jar | grep -v sources | head -1)" \
    "$PROVIDER_SRC/flink-jitsql-plugin/scripts/gpu-cluster-setup.sh" "$FLINK_HOME"

# The demos want more than the default slot and a bigger off-heap budget:
# TornadoVM stages through java.lang.foreign, which counts against the JVM
# direct-memory limit Flink sizes from taskmanager.memory.task.off-heap.size.
python3 - "$FLINK_HOME/conf/config.yaml" <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
def setkey(s, key, val, indent):
    pat = re.compile(rf"^{indent}{re.escape(key)}:.*$", re.M)
    return pat.sub(f"{indent}{key}: {val}", s) if pat.search(s) else s
s = setkey(s, "numberOfTaskSlots", 4, "  ")
s = setkey(s, "size", "4g", "        ")   # taskmanager.memory.task.off-heap.size

# Hadoop's ShutdownHookManager runs after Flink has closed the job classloader
# and trips the leak check, so every Parquet demo ends in a stack trace that
# looks like a failure and is not -- the result and the region report are
# already printed by then. Off, because a demo that prints a scary-looking
# IllegalStateException on success is worse than the check is worth here.
if re.search(r"^classloader\.check-leaked-classloader:", s, re.M):
    s = re.sub(r"^classloader\.check-leaked-classloader:.*$",
               "classloader.check-leaked-classloader: false", s, flags=re.M)
else:
    s = s.rstrip() + "\n\nclassloader.check-leaked-classloader: false\n"
open(p, "w").write(s)
print("  config.yaml: 4 task slots, 4g task off-heap, leaked-classloader check off")
PY
fi

# ---------------------------------------------------------------------------
# Demo 3. Skippable with --skip-llm, because it is the one part with
# prerequisites outside these three repositories and a 1.44 GiB download.
# ---------------------------------------------------------------------------
if [[ $WITH_LLM == 1 ]]; then
    demo_banner "7/7  jitllm and llama.cpp"
    have_llm_pipeline || { no_llm_pipeline; echo "  Skipped."; WITH_LLM=0; }
fi
if [[ $WITH_LLM == 1 ]]; then
    : "${JITLLM_SRC:=$DEMO_ROOT/jitllm}"
    : "${LLAMACPP_SRC:=$DEMO_ROOT/llama.cpp}"
    : "${MODEL:=$JITLLM_SRC/Qwen3-0.6B-f16.gguf}"

    ensure_repo "$JITLLM_SRC"   "https://github.com/beehive-lab/jitllm.git"  main   jitllm
    ensure_repo "$LLAMACPP_SRC" "https://github.com/ggml-org/llama.cpp.git"         master llamacpp

    # The model is a 1.44 GiB download, so it belongs with the other data:
    # 2-generate-data.sh fetches it. Nothing here needs it.
    echo "  model: 2-generate-data.sh fetches it (1.44 GiB)"

    echo "  2-generate-data.sh fetches the model and finishes the setup from there"
fi

# ---------------------------------------------------------------------------
cat > "$DEMO_ROOT/env.sh" <<ENV
# Written by 1-fetch.sh on $(date -Is). Read by 3-env.sh.
export DEMO_ROOT="$DEMO_ROOT"
export TORNADOVM_SRC="$TORNADOVM_SRC"
export TORNADOVM_HOME="$TORNADOVM_HOME"
export TORNADO_VERSION="$(sdk_maven_version "$TORNADOVM_HOME")"
export FLINK_SRC="$FLINK_SRC"
export FLINK_HOME="$FLINK_HOME"
export PROVIDER_SRC="$PROVIDER_SRC"
export DATA_ROOT="$DATA_ROOT"
export RAPIDS_HOME="$RAPIDS_HOME"
export JAVA_HOME="$JAVA_HOME"
export CUDA_PATH="$CUDA_PATH"
${JITLLM_SRC:+export JITLLM_SRC="$JITLLM_SRC"}
${LLAMACPP_SRC:+export LLAMACPP_SRC="$LLAMACPP_SRC"}
${MODEL:+export MODEL="$MODEL"}
ENV
demo_banner "built"
echo "  env written to $DEMO_ROOT/env.sh"
echo "  next:  ./2-generate-data.sh   then   source ./3-env.sh"
