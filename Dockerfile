# pyOrigamiSim with HOOMD-blue 7 (conda-forge GPU build)
#
#   docker build -t origamisim .
#   docker run -it --gpus all -v <DESIGN DIRECTORY>:/data origamisim:latest -i /data/<CADNANO FILE>
#
# The host NVIDIA driver must support CUDA >= 12.9.

FROM mambaorg/micromamba:2.0.5

USER root

# Git to fetch cadnano and libraries required by PyQt5 (cadnano) in headless mode
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    libgl1 \
    libegl1 \
    libglib2.0-0 \
    libxkbcommon0 \
    libfontconfig1 \
    libdbus-1-3 && \
    rm -rf /var/lib/apt/lists/*

# Install Cadnano2.5 (develop branch of the fork)
RUN git clone --branch develop https://github.com/turalaksel/cadnano2.5.git /cadnano2.5

USER $MAMBA_USER

# The build machine has no GPU. Tell the solver which CUDA version the runtime supports.
ENV CONDA_OVERRIDE_CUDA=12.9

COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml "hoomd=7.2.2=*gpu*" && \
    micromamba clean --all --yes

# Install pyOrigamiSim
COPY --chown=$MAMBA_USER:$MAMBA_USER . /pyOrigamiSim
RUN chmod +x /pyOrigamiSim/ctk_origamisim.py

ENV PYTHONPATH=/pyOrigamiSim:/cadnano2.5
ENV QT_QPA_PLATFORM=offscreen
WORKDIR /pyOrigamiSim

ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "python", "/pyOrigamiSim/ctk_origamisim.py"]
CMD ["--help"]
