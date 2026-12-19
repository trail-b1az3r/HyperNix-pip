#!/usr/bin/env bash
# Build a llama.cpp that can load HyperNix sub-bit models.
#
#   ./build.sh                        clone, patch, build into ./llama.cpp
#   ./build.sh /path/to/llama.cpp     patch and build an existing checkout
#   ./build.sh --check /path          report what would change; touch nothing
#   ./build.sh --cuda [/path]         the same, with CUDA, set up for this GPU
#
# What comes out is a normal llama.cpp -- llama-cli, llama-server, the
# lot -- that additionally understands every HyperNix type (ids 200-211:
# the sub-bit tiers, INT1, HNX_1375BIT, and the INT8/INT4/INT3/INT2/FP2/
# FP8 codebooks) and runs Q8_K as a weight. LM Studio ships its own llama.cpp build, so
# pointing it at this one is a matter of replacing the runtime it
# loads; see README.md, which also says plainly where that is fragile.
#
# The GPU backends are the upstream ones, untouched: -DGGML_CUDA=ON and
# -DGGML_HIPBLAS=ON work exactly as they do upstream. The HyperNix types
# run on llama.cpp's CPU backend while the rest of the graph runs
# wherever you sent it. The CUDA kernels in ggml-hnx-cuda.cu build into
# the standalone library (cmake -DGGML_HNX_CUDA=ON in this folder) and
# are not wired into llama.cpp's CUDA backend. That is slower than a
# native kernel and still much faster than not loading at all.
set -euo pipefail

# Pinned rather than tracking master. A build that silently follows
# upstream is a build that breaks on a day you were not looking. Move it
# deliberately: bump this, run --check, fix what moved.
#
# Moved from b4585, which no longer compiles. Not because of anything
# here -- b4585's src/llama-mmap.h uses uint32_t without including
# <cstdint>, and got away with it only because older libstdc++ headers
# happened to pull <cstdint> in behind <vector> and <memory>. GCC 15 and
# 16 stopped doing that, so the pinned build failed on a current
# toolchain with "'uint32_t' does not name a type" and, once the
# compiler had guessed `int` for it, a pile of no-declaration-matches
# errors after it. Upstream fixed that file; the pin was nine months
# behind it.
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_REF="${LLAMA_REF:-b13132}"

# The same class of bug, defused rather than chased. Upstream still has
# hundreds of files that get their fixed-width integer types from
# somebody else's header, and the next compiler that tightens its
# transitive includes will break a different one. Forcing <cstdint>
# ahead of every translation unit costs nothing, edits no upstream
# source, and means a stale checkout -- or a LLAMA_REF you pinned
# yourself -- still builds.
#
# Overridable: HNX_FORCE_STDINT=0 turns it off if your compiler does not
# take -include (MSVC wants /FI).
if [ "${HNX_FORCE_STDINT:-1}" = "1" ]; then
  STDINT_CXX="-include cstdint"
  STDINT_C="-include stdint.h"
else
  STDINT_CXX=""
  STDINT_C=""
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK_ONLY=0

ARCHS_ONLY=""
CUDA_BUILD=0
while [ $# -gt 0 ]; do
  case "$1" in
    # The HyperNix architectures (hnx0xv2, hnx0xv3, hnx0xv3-2, hnx0xv3-3) without the
    # quant types: ggml is left exactly as upstream has it.
    --archs-only) ARCHS_ONLY="--archs-only"; shift ;;
    --check) CHECK_ONLY=1; shift ;;
    # CUDA, with the toolkit, GPU architecture and host compiler worked out
    # here (see cuda_setup below) rather than typed by hand.
    --cuda) CUDA_BUILD=1; shift ;;
    *) break ;;
  esac
done
TARGET="${1:-$HERE/llama.cpp}"
for arg in "${@:2}"; do
  case "$arg" in -DGGML_CUDA=ON|-DGGML_CUDA=on|-DGGML_CUDA=1) CUDA_BUILD=1 ;; esac
done

python_bin() {
  for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then echo "$candidate"; return; fi
  done
  echo "build.sh: need python3 to run the patcher" >&2
  exit 1
}
PY="$(python_bin)"

# An empty folder is what a clone of HyperNix-pip without --recursive leaves
# where the llama.cpp submodule goes: treat it as "no checkout yet".
if [ -d "$TARGET" ] && [ -z "$(ls -A "$TARGET" 2>/dev/null)" ]; then
  rmdir "$TARGET"
fi

if [ ! -d "$TARGET" ]; then
  if [ "$CHECK_ONLY" = "1" ]; then
    echo "build.sh: $TARGET does not exist (nothing to check)" >&2
    exit 1
  fi
  echo "==> cloning llama.cpp $LLAMA_REF"
  # Shallow, at the pinned tag: the full history is ~1 GB and nothing
  # here needs it.
  git clone --depth 1 --branch "$LLAMA_REF" "$LLAMA_REPO" "$TARGET"
elif [ -e "$TARGET/.git" ] && command -v git >/dev/null 2>&1; then
  # An existing checkout (a clone, or this repo's submodule, whose .git is a
  # file). The patches and the HyperNix graphs are written against
  # $LLAMA_REF; another release is how a build fails halfway through with
  # errors that say nothing about versions (a missing enum, a function that
  # takes one argument fewer, no llama-server at the end).
  pinned() { git -C "$TARGET" rev-parse -q --verify "refs/tags/$LLAMA_REF^{commit}" 2>/dev/null; }
  want="$(pinned || true)"
  if [ -z "$want" ]; then
    git -C "$TARGET" fetch -q --depth 1 origin "refs/tags/$LLAMA_REF:refs/tags/$LLAMA_REF" 2>/dev/null || true
    want="$(pinned || true)"
  fi
  head="$(git -C "$TARGET" rev-parse HEAD 2>/dev/null || echo unknown)"
  have="$(git -C "$TARGET" describe --tags --exact-match 2>/dev/null || git -C "$TARGET" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  if [ -z "$want" ]; then
    echo "==> using the checkout at $TARGET ($have); $LLAMA_REF could not be fetched to compare"
  elif [ "$head" != "$want" ]; then
    if [ "$TARGET" = "$HERE/llama.cpp" ] && [ "${HNX_KEEP_CHECKOUT:-0}" != "1" ] && [ "$CHECK_ONLY" != "1" ]; then
      # This script's own checkout (the submodule): move it to the pin.
      echo "==> $TARGET is at $have, not $LLAMA_REF: moving it to $LLAMA_REF"
      "$PY" "$HERE/tools/patch_llamacpp.py" "$TARGET" --revert >/dev/null
      if [ -n "$(git -C "$TARGET" status --porcelain --untracked-files=no)" ]; then
        echo "build.sh: $TARGET has changes of its own:" >&2
        git -C "$TARGET" status --short --untracked-files=no >&2
        echo "    commit or stash them, or set HNX_KEEP_CHECKOUT=1 to build what is there." >&2
        exit 1
      fi
      git -C "$TARGET" -c advice.detachedHead=false checkout -q "$want"
    else
      echo "==> using the checkout at $TARGET ($have); this script pins $LLAMA_REF."
      echo "    Another release may not build with the HyperNix patches. To move to the pin:"
      echo "      git -C $TARGET fetch --depth 1 origin tag $LLAMA_REF && git -C $TARGET checkout $LLAMA_REF"
      echo "    (or set LLAMA_REF=$have to pin what you have)"
    fi
  fi
fi

# A build folder made for another place (a checkout that was moved or copied)
# stops CMake dead ("CMakeCache.txt directory ... is different"). Build
# folders hold nothing but build output: start those over.
fresh_build_dir() {
  local dir="$1" src="$2" home
  [ -f "$dir/CMakeCache.txt" ] || return 0
  home="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$dir/CMakeCache.txt")"
  if [ -n "$home" ] && [ "$(cd "$home" 2>/dev/null && pwd -P)" != "$(cd "$src" && pwd -P)" ]; then
    echo "==> $dir was configured for $home: starting it over"
    rm -rf "$dir"
  fi
}

if [ "$CHECK_ONLY" = "1" ]; then
  echo "==> checking $TARGET"
  exec "$PY" "$HERE/tools/patch_llamacpp.py" "$TARGET" --check $ARCHS_ONLY
fi

echo "==> registering the HyperNix ${ARCHS_ONLY:+architectures}${ARCHS_ONLY:-types and architectures}"
"$PY" "$HERE/tools/patch_llamacpp.py" "$TARGET" $ARCHS_ONLY

echo "==> checking the decoder against hypernix.quant.subbit"
# Before building 200 MB of upstream, not after. If the C and the Python
# disagree the resulting binary loads models and produces nonsense, and
# finding that out from a chat transcript is much worse than finding it
# out here.
if [ -n "$ARCHS_ONLY" ]; then
  echo "    (--archs-only: no types were added, so there is no decoder to check)"
elif fresh_build_dir "$HERE/build-selftest" "$HERE" && "$PY" -c "import hypernix.quant.subbit" 2>/dev/null; then
  cmake -S "$HERE" -B "$HERE/build-selftest" -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$HERE/build-selftest" --target hnx_selftest -j"$(nproc 2>/dev/null || echo 4)" >/dev/null
  "$PY" "$HERE/tools/gen_vectors.py" "$HERE/build-selftest/vectors.bin"
  "$HERE/build-selftest/hnx_selftest" "$HERE/build-selftest/vectors.bin"
else
  echo "    hypernix is not importable; running the self-contained checks only."
  echo "    (pip install -e . to cross-check against the Python encoder)"
  cmake -S "$HERE" -B "$HERE/build-selftest" -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "$HERE/build-selftest" --target hnx_selftest -j"$(nproc 2>/dev/null || echo 4)" >/dev/null
  "$HERE/build-selftest/hnx_selftest"
fi

echo "==> building llama.cpp"
# GGML_NATIVE=OFF so the binary runs on any machine of the same
# architecture rather than only the one that built it -- these get
# copied onto other boxes, and an illegal-instruction crash on startup
# is a confusing way to learn about -march=native.
# C++17 for the whole tree, which is the standard upstream actually
# targets: ggml/CMakeLists.txt sets CMAKE_CXX_STANDARD 17, but only
# inside its own subdirectory, so tools/ and common/ get whatever the
# compiler defaults to. GCC 13 defaults to gnu++17 and is quiet; GCC 16
# defaults to a newer one, where a bitwise OR between two different
# enum types is deprecated (C++20, P1120R0) -- and tools/mtmd does
# exactly that in clip-graph.h, once per translation unit that includes
# it. The result is the same upstream warning twenty-five times in a
# build log, which is a good way to miss a real error in it.
#
# Setting the standard rather than passing -Wno-...: the warning is
# telling the truth, it is just telling it about code compiled to a
# standard nobody asked for. Nothing in llama.cpp requires C++20. A
# -DCMAKE_CXX_STANDARD=20 of your own still wins -- it lands after this
# on the command line, and CMake takes the last one.
#
# CUDA (--cuda, or -DGGML_CUDA=ON): without it llama-server ignores -ngl
# and runs every layer on the CPU while looking loaded, which is how
# `--backend hnx-cuda` once ran a 1.7B model at 12 tokens/s on a GTX 1080.
# Three things go wrong by hand, so they are worked out here:
#   * the GPU architecture: read from nvidia-smi (HNX_CUDA_ARCH=61 overrides);
#   * the toolkit: NVIDIA drops old GPUs from nvcc over time (CUDA 12 warns
#     that offline compilation before sm_75 "will be removed in a future
#     release"). The newest nvcc that still lists this GPU's architecture is
#     used -- CUDACXX, the one on PATH, then /opt/cuda*, /usr/local/cuda* --
#     so a newer toolkit that has dropped it falls back to an older one
#     installed beside it instead of failing;
#   * the host compiler: each nvcc accepts only gcc up to some version, and
#     a rolling distro's default gcc is usually newer. The newest g++ that
#     nvcc actually compiles a kernel with is used (HNX_CUDA_HOST_COMPILER
#     overrides).
# The deprecation warning itself is silenced: it is printed once per file,
# hundreds of times, and says nothing this script has not handled.
# Anything you pass yourself comes later on the command line and wins.
CUDA_ARGS=()
cuda_setup() {
  local arch="${HNX_CUDA_ARCH:-}" nvcc="" cxx="${HNX_CUDA_HOST_COMPILER:-}" c tmp
  if [ -z "$arch" ] && command -v nvidia-smi >/dev/null 2>&1; then
    arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .')"
  fi
  local candidates=()
  if [ -n "${CUDACXX:-}" ]; then
    candidates+=("$CUDACXX")
  else
    command -v nvcc >/dev/null 2>&1 && candidates+=("$(command -v nvcc)")
    while IFS= read -r c; do candidates+=("$c"); done < <(
      ls -d /opt/cuda*/bin/nvcc /usr/local/cuda*/bin/nvcc 2>/dev/null | sort -rV)
  fi
  for c in "${candidates[@]}"; do
    [ -x "$c" ] || continue
    if [ -z "$arch" ] || ! "$c" --list-gpu-arch >/dev/null 2>&1 \
       || "$c" --list-gpu-arch 2>/dev/null | grep -qx "compute_$arch"; then
      nvcc="$c"; break
    fi
    echo "    $c ($("$c" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')) can no longer build for sm_$arch; trying an older CUDA"
  done
  if [ -z "$nvcc" ]; then
    if [ ${#candidates[@]} -eq 0 ]; then
      echo "build.sh: --cuda needs the CUDA toolkit (nvcc); none found on PATH, in /opt/cuda* or /usr/local/cuda*" >&2
    else
      echo "build.sh: no CUDA toolkit here can build for this GPU (sm_$arch): ${candidates[*]}" >&2
      echo "    install an older CUDA (12.x still builds sm_50 to sm_72) beside the current one, under /opt/cuda-12.x," >&2
      echo "    and run this again; or set CUDACXX to its nvcc" >&2
    fi
    exit 1
  fi
  if [ -z "$cxx" ]; then
    tmp="$(mktemp -d)"
    printf '__global__ void k(int *p) { *p = 1; }\n' > "$tmp/probe.cu"
    for c in g++ g++-16 g++-15 g++-14 g++-13 g++-12 g++-11; do
      command -v "$c" >/dev/null 2>&1 || continue
      if "$nvcc" -ccbin "$(command -v "$c")" ${arch:+-arch=sm_$arch} -Wno-deprecated-gpu-targets \
           -c "$tmp/probe.cu" -o "$tmp/probe.o" >/dev/null 2>&1; then
        cxx="$(command -v "$c")"; break
      fi
    done
    rm -rf "$tmp"
    if [ -z "$cxx" ]; then
      echo "build.sh: $nvcc would not compile with any g++ here; install a gcc it supports" >&2
      echo "    (CUDA 12.9 takes up to gcc 14) or set HNX_CUDA_HOST_COMPILER" >&2
      exit 1
    fi
  fi
  echo "==> CUDA: $nvcc, ${arch:+sm_$arch, }host compiler $cxx"
  # The toolkit's libraries, found and linked from its own folder. Only one
  # CUDA is in ld.so.conf (usually the newest), so with an older toolkit
  # beside it ld could not find libcudart.so.12 for the programs linked
  # against libggml-cuda ("undefined reference to cudaLaunchKernel@libcudart.so.12")
  # and llama-server would not have found it at run time either. An rpath
  # fixes both: ld also searches it for a library's own dependencies.
  local root libdir
  root="$(cd "$(dirname "$nvcc")/.." && pwd)"
  libdir="$root/lib64"
  [ -d "$libdir" ] || libdir="$root/targets/$(uname -m)-linux/lib"
  CUDA_ARGS=(-DGGML_CUDA=ON "-DCMAKE_CUDA_COMPILER=$nvcc" "-DCUDAToolkit_ROOT=$root"
             "-DCMAKE_CUDA_HOST_COMPILER=$cxx" "-DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets"
             "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,$libdir" "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath,$libdir")
  [ -n "$arch" ] && CUDA_ARGS+=("-DCMAKE_CUDA_ARCHITECTURES=$arch")
  if [ "$nvcc" != "${candidates[0]}" ]; then
    # The system NCCL is built for the default CUDA, not this older one, and
    # only helps with several GPUs: leave it out rather than load two CUDAs.
    CUDA_ARGS+=(-DGGML_CUDA_NCCL=OFF)
  fi
  return 0
}
[ "$CUDA_BUILD" = "1" ] && cuda_setup

fresh_build_dir "$TARGET/build" "$TARGET"
cmake -S "$TARGET" -B "$TARGET/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DCMAKE_CXX_STANDARD=17 \
  -DCMAKE_CXX_STANDARD_REQUIRED=ON \
  -DCMAKE_CXX_FLAGS="$STDINT_CXX ${CMAKE_CXX_FLAGS:-}" \
  -DCMAKE_C_FLAGS="$STDINT_C ${CMAKE_C_FLAGS:-}" \
  ${CUDA_ARGS[@]+"${CUDA_ARGS[@]}"} \
  "${@:2}"
cmake --build "$TARGET/build" -j"$(nproc 2>/dev/null || echo 4)"

# Say where the build is, so a T1 server installed with pip -- which has
# no way to know where this checkout is -- serves models with this build
# rather than a stock llama.cpp it finds first. HNX_LLAMA_BUILD still
# overrides it.
mkdir -p "$HOME/.hypernix"
printf '%s\n' "$(cd "$TARGET/build" && pwd)" > "$HOME/.hypernix/llama-build"

cat <<DONE

==> done

  binaries   $TARGET/build/bin
  recorded   ~/.hypernix/llama-build (the T1 runner and \`hnx runtime\` use it)
  try it     $TARGET/build/bin/llama-cli -m YOUR-MODEL.gguf -p "hello"

  model-IQ0.5_XXXL.gguf used to be printed there literally, and people
  pasted it and got "No such file or directory" from a filename this
  script invented. Point it at a model you actually made:

    hnx quantize --tier IQ0.5_XXXL -i base.gguf -o small.gguf
    ls ~/.hypernix/models/*/*/*.gguf

A sub-bit model is a much worse model than the one it came from. Below
about 1.5 bits per weight it stops being a slightly degraded version of
itself and becomes a different, far weaker one. This makes such a file
load and run correctly; it cannot make it good.
DONE
