# pyOrigamiSim
DNA origami simulator for 3D design

### CADNANO 2.5 
- Use the `develop` branch on fork https://github.com/turalaksel/cadnano2.5

### HOOMD-BLUE
- Requires HOOMD-blue 7 (tested with 7.2.2) and gsd 5. The custom HOOMD 2 fork is no longer needed.
- HOOMD-blue is distributed on conda-forge (not PyPI). Create the environment with micromamba (or conda):
```
micromamba create -f environment.yml                      # CPU (macOS, Linux)
micromamba create -f environment.yml "hoomd=7.2.2=*gpu*"  # NVIDIA GPU on Linux (driver supporting CUDA >= 12.9)
micromamba activate origamisim
```
- Add the cadnano2.5 fork to `PYTHONPATH` (e.g. `export PYTHONPATH=~/GitHub/cadnano2.5:~/GitHub/pyOrigamiSim`).
  Set `QT_QPA_PLATFORM=offscreen` on headless machines.
- Use `-cpu` to run on the CPU. Without a GPU-enabled HOOMD build, the simulation falls back to the CPU.

### DNA geometry (oxDNA2)
- By default the CG3B model uses oxDNA2's DNA geometry, measured in CG3B terms
  (`parameters/oxdna_geometry.yaml`): radius 0.850 nm, rise 0.347 nm, 10.31 bp/turn, minor-groove
  angle 140.8° and interhelix distance 2.07 nm. The original geometry was 1.0 nm, 0.30 nm,
  10.1 bp/turn, 120° and 2.12 nm. Every target derived from these constants follows them, and
  spring constants stay at k = 1000. These are the same parameters the origami-particle-builder
  simulation service runs.
- `-geometry original` restores the original geometry, and `-geometry FILE` reads another geometry
  YAML. `PYORIGAMISIM_GEOMETRY` sets the default from the environment.
- [parameters/README.md](parameters/README.md) defines each geometry parameter and how its value was
  obtained; [docs/oxdna_geometry.md](docs/oxdna_geometry.md) describes the measurement in full.

### VMD
- Realtime visualization through IMD (`-vmd`) was removed in HOOMD-blue 3 and is no longer supported.
  Open the `*_RB.gsd` and `*_CG3B.gsd` trajectories in VMD with the [gsd-vmd](https://github.com/mphoward/gsd-vmd) plugin (>= 0.6.0) or in OVITO (>= 3.15.2).

### OVITO
- OVITO >= 3.15.2 reads the GSD files written by HOOMD-blue 7.

#### OVITO Build instructions on Ubuntu 16.04
- Install the dependencies.<br>

```
sudo apt-get install build-essential git cmake-curses-gui qt5-default libboost-dev libqt5scintilla2-dev \
                     libavcodec-dev libavdevice-dev libavfilter-dev libavformat-dev libavresample-dev \
                     libavutil-dev libswscale-dev libnetcdf-dev libhdf5-dev libhdf5-serial-dev \
                     libbotan1.10-dev libmuparser-dev libqwt-qt5-dev python3-dev \
                     python3-sphinx python3-numpy python3-matplotlib python3-pyqt5 python3-sip \
                     libfftw3-dev xsltproc docbook-xml libqt5svg5 libqt5svg5-dev
```
- Make sure there is no other version of pyqt5 and sip installed via `pip3 install` on a local or global path. If there is any other pyqt5 or sip installed, remove them before proceeding. Current version of ovito requires `Qt5.5.1`, `PyQt5.5.1` and `sip4.17`.

- Create build directory and generate Makefile.<br>
 
```
cd ovito
mkdir build
cd build
cmake -DOVITO_BUILD_DOCUMENTATION=ON \
      -DCMAKE_BUILD_TYPE=Release ..
```
- Compile source.<br>
`make -j20`

- Add `build/bin` to `PATH`.

#### Docker instructions

- The image uses the conda-forge HOOMD-blue 7 GPU build. The host NVIDIA driver must support CUDA >= 12.9.
- `docker build -t origamisim .`
- `docker run -it --gpus all -v <DESIGN DIRECTORY>:/data origamisim:latest -i /data/<CADNANO FILE>`