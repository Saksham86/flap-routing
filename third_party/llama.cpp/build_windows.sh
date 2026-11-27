#!/usr/bin/env bash
# Laptop (Windows, Git Bash) build of llama.cpp b12273 + QACR nested patch + qacr-bench, for the numerical checks
# (scripts/p4_verify_gguf.py) and the laptop Q8_0 outcome run (scripts/p5_score_llamacpp.py).
# Toolchain (git-ignored, in .deps/): llvm-mingw 20261104 (clang 23) + cmake 3.31.6 / ninja from the project venv.
# The Jetson builds the same sources with jetson/build_llama.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
TAG=b12273
SHA=33bafe7a2100e7c050b50dcbe6b6f8b1a6bc7f489794ed651d60e2b1a681a01e
TC="$(pwd)/.deps/tools/llvm-mingw-20261104-ucrt-x86_64/bin"
export PATH="$TC:$(pwd)/.venv/Scripts:$PATH"
mkdir -p .deps/dl .deps/src
TGZ=.deps/dl/llama.cpp-$TAG.tar.gz
[ -f "$TGZ" ] || curl -fsSL -o "$TGZ" "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz"
echo "$SHA *$TGZ" | sha256sum -c -
# pristine source: its converter (convert_hf_to_gguf.py, gguf-py) is used by scripts/p4_export_gguf.py
[ -d ".deps/src/llama.cpp-$TAG" ] || tar -xzf "$TGZ" -C .deps/src
SRC=.deps/src/llama.cpp-nested
if [ ! -f "$SRC/.qacr_patched" ]; then
  rm -rf "$SRC" .deps/src/_extract && mkdir -p .deps/src/_extract
  tar -xzf "$TGZ" -C .deps/src/_extract && mv ".deps/src/_extract/llama.cpp-$TAG" "$SRC" && rmdir .deps/src/_extract
  (cd "$SRC" && patch -p2 --forward < ../../../third_party/llama.cpp/qacr-nested.patch)
  touch "$SRC/.qacr_patched"
fi
rm -rf "$SRC/examples/qacr-bench" && cp -r third_party/llama.cpp/qacr-bench "$SRC/examples/"
cmake -S "$SRC" -B .deps/build/nested -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_C_FLAGS=-D_WIN32_WINNT=0x0A00 -DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00
cmake --build .deps/build/nested -j 8 --target qacr-bench llama-perplexity llama-quantize
