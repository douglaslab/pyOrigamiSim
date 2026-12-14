# Multi-stage CUDA 11.8 source build of patched HOOMD-blue 7.2.2 + pyOrigamiSim.
#
# Default CUDA_ARCH_LIST="75;80;86;89;90" covers Colab T4 (75), A100 (80),
# RTX 3090 (86), L4/RTX 4090 (89), and H100 (90). Override for faster single-GPU builds:
#   docker build --build-arg CUDA_ARCH_LIST="89;90" -t pyorigamisim:h722 .

FROM nvidia/cuda:11.8.0-devel-ubuntu22.04 AS builder

ARG HOOMD_TAG=v7.2.2
ARG CADNANO_COMMIT=a845d5aa544ffd21ab62fc10f38096fb8d4e0bc3
ARG CUDA_ARCH_LIST="75;80;86;89;90"
ARG HOOMD_SHORTREAL_SIZE=32
ARG BUILD_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive \
    MAMBA_ROOT_PREFIX=/opt/mamba \
    HOOMD_ENV=/opt/hoomd-env \
    PYTHONNOUSERSITE=1 \
    QT_QPA_PLATFORM=offscreen

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git libeigen3-dev \
    && rm -rf /var/lib/apt/lists/*

# Install micromamba and create isolated Python 3.12 environment (fresnel from conda-forge)
RUN curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
        | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba \
    && micromamba create --yes --prefix "${HOOMD_ENV}" \
        --channel conda-forge python=3.12.13 pip=26.1.2 fresnel=0.13.8 \
    && micromamba clean --all --yes

ENV PATH="${HOOMD_ENV}/bin:${PATH}"

WORKDIR /opt/origamisim
COPY requirements.txt /opt/origamisim/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade \
        pip==26.1.2 setuptools==83.0.0 wheel==0.47.0 \
    && python -m pip install --no-cache-dir \
        pybind11==3.0.3 ninja==1.13.0 pytest==9.1.1 gemmi==0.7.5 \
    && python -m pip install --no-cache-dir -r /opt/origamisim/requirements.txt \
    && python -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu

# Install pinned cadnano 2.5 parser
RUN git clone https://github.com/douglaslab/cadnano2.5.git /opt/cadnano-src \
    && git -C /opt/cadnano-src checkout "${CADNANO_COMMIT}" \
    && python -m pip install --no-cache-dir --no-deps /opt/cadnano-src \
    && rm -rf /opt/cadnano-src

# Clone HOOMD-blue v7.2.2, apply the three MD patches, and build MD-only CUDA kernels
COPY patches /opt/hoomd-patches
RUN git clone --branch "${HOOMD_TAG}" --depth 1 --recurse-submodules --shallow-submodules \
        https://github.com/glotzerlab/hoomd-blue.git /opt/hoomd-src \
    && git -C /opt/hoomd-src apply /opt/hoomd-patches/0001-*.patch \
    && git -C /opt/hoomd-src apply /opt/hoomd-patches/0002-*.patch \
    && git -C /opt/hoomd-src apply /opt/hoomd-patches/0003-*.patch \
    && cmake \
        -S /opt/hoomd-src \
        -B /opt/hoomd-build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
        -DCMAKE_MAKE_PROGRAM="${HOOMD_ENV}/bin/ninja" \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
        -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
        -DCMAKE_PREFIX_PATH="${HOOMD_ENV}" \
        -DCMAKE_INSTALL_PREFIX="${HOOMD_ENV}" \
        -DPython_EXECUTABLE="${HOOMD_ENV}/bin/python" \
        -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
        -DCUDA_ARCH_LIST="${CUDA_ARCH_LIST}" \
        -DHOOMD_LONGREAL_SIZE=64 \
        -DHOOMD_SHORTREAL_SIZE="${HOOMD_SHORTREAL_SIZE}" \
        -DENABLE_GPU=ON \
        -DHOOMD_GPU_PLATFORM=CUDA \
        -DENABLE_MPI=OFF \
        -DBUILD_MD=ON \
        -DBUILD_HPMC=OFF \
        -DBUILD_MPCD=OFF \
        -DBUILD_METAL=OFF \
        -DBUILD_TESTING=OFF \
    && cmake --build /opt/hoomd-build --parallel "${BUILD_JOBS}" \
    && cmake --install /opt/hoomd-build \
    && rm -rf /opt/hoomd-build /opt/hoomd-src /opt/hoomd-patches

# Copy pyOrigamiSim application and compile C99 extensions (liborigami + uc3b_fire)
COPY . /opt/origamisim
RUN make -C /opt/origamisim/liborigami --jobs "${BUILD_JOBS}" clean all \
    && gcc -O3 -ffast-math -pthread \
        /opt/origamisim/origamisimulations/fast/c99_fire/uc3b_fire.c \
        -o /opt/origamisim/origamisimulations/fast/c99_fire/uc3b_fire -lm

FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04

ARG CUDA_ARCH_LIST="75;80;86;89;90"
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libdbus-1-3 libegl1 libfontconfig1 libgl1 libglib2.0-0 libgomp1 libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/hoomd-env /opt/hoomd-env
COPY --from=builder /opt/origamisim /opt/origamisim

ENV PATH="/opt/hoomd-env/bin:${PATH}" \
    PYTHONPATH="/opt/origamisim" \
    PYTHONNOUSERSITE=1 \
    QT_QPA_PLATFORM=offscreen \
    ORIGAMISIM_CUDA_ARCH_LIST="${CUDA_ARCH_LIST}"

LABEL org.opencontainers.image.title="pyOrigamiSim" \
      org.opencontainers.image.description="UC3B DNA origami structure prediction on HOOMD-blue 7.2.2" \
      org.opencontainers.image.version="7.2.2" \
      io.douglaslab.cuda.arch-list="${CUDA_ARCH_LIST}"

WORKDIR /workspace
CMD ["/bin/bash"]
