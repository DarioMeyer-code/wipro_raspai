# Ubuntu 24.04 (Python 3.12) with CUDA 12.5.1 incl. nvcc,
# matching the GPU requirements of the DFC 5.1.0 User Guide
FROM nvidia/cuda:12.5.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
        python3 python3-venv python3-dev python3-pip \
        graphviz libgraphviz-dev build-essential \
        cmake ninja-build git \
        libcudnn9-cuda-12=9.10.2.21-1 \
        libcudnn9-headers-cuda-12=9.10.2.21-1 \
        libcudnn9-dev-cuda-12=9.10.2.21-1 \
    && rm -rf /var/lib/apt/lists/*

# venv, because Ubuntu 24.04 does not allow a global pip install (PEP 668)
RUN python3 -m venv /opt/hailo
ENV PATH=/opt/hailo/bin:$PATH

# Install the Hailo DFC (the wheel must be next to the Dockerfile)
COPY hailo_dataflow_compiler-*.whl /tmp/
RUN pip install --upgrade pip \
    && pip install /tmp/hailo_dataflow_compiler-*.whl \
    && rm /tmp/*.whl

# Missing/incompatible dependencies of the DFC wheel
RUN pip install "setuptools<81" "typeguard<3"

# Pin the GPU, because the DFC's automatic GPU selection fails
ENV CUDA_VISIBLE_DEVICES=0

WORKDIR /work
CMD ["bash"]
