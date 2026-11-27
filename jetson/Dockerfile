# Measurement container for the Jetson Nano (JetPack 4 / Ubuntu 18.04 host is too old for current llama.cpp and
# Python 3.10). Only the userland is newer: the kernel, CPU, clocks and power monitor are the host's.
# CPU-only: no CUDA inside (the Nano's GPU is not used; see notes/jetson_plan.md).
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git curl ca-certificates patch \
        python3 python3-pip python3-yaml python3-numpy python3-pandas \
    && rm -rf /var/lib/apt/lists/*
# router-overhead probe: the same tokenizer library version as the laptop stack
RUN python3 -m pip install --no-cache-dir tokenizers==0.23.3
WORKDIR /work
