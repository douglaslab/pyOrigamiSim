# pyOrigamiSim
DNA origami simulator for 3D design

### CADNANO 2.5 
- Use the `develop` branch on fork https://github.com/turalaksel/cadnano2.5

### HOOMD-BLUE
- Use the `master` branch on fork https://github.com/turalaksel/hoomd-blue

### VMD
- For realtime visualization of the simulation, VMD (http://www.ks.uiuc.edu/Research/vmd/) is required. Realtime visualization is enabled via `-vmd` argument on command line. `vmd` should be set on `PATH`. 

### OVITO
- Use the `master` branch on fork https://gitlab.com/turalaksel/ovito 

#### HOOMD Build instructions on Ubuntu 16.04
- Download toolkit 8.0 from this link: https://developer.nvidia.com/cuda-80-ga2-download-archive
- Install CUDA8.0 (`not CUDA9.0`). Set CUDA variables in bash config file (`e.g. .bashrc`). <br>
```
export CUDA_HOME=/usr/local/cuda-8.0
export PATH=/usr/local/cuda-8.0/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-8.0/lib64:$LD_LIBRARY_PATH
```
- Create a virtual environment with `python3.5`
- **e.g.** `mkvirtualenv --python=/usr/bin/python3 cn25-hoomd`
- `workon cn25-hoomd`
- Install required packages inside virtual environment (Do not install `sqlite3` or `mpich2`).
- `git clone https://github.com/turalaksel/hoomd-blue.git`
- `cd hoomd-blue`
- `mkdir build`
- `cd build`
- `cmake ../ -DCMAKE_CXX_FLAGS=-march=native -DCMAKE_C_FLAGS=-march=native -DENABLE_CUDA=ON`
- `make -j20`
- `make test` to check any errors.
- Add `build` to `PYTHONPATH`.

#### HOOMD Build instructions on MacOS Sierra
- Install `CUDA8.0` as described in [pdf](https://developer.nvidia.com/compute/cuda/8.0/Prod2/docs/sidebar/CUDA_Installation_Guide_Mac-pdf)
- Install `gfxCardStatus v2.3`. Check `Discrete Only`. In `Preferences`, check `Load gfxCardStatus at Startup`.
- Uncheck `Automatic Graphics Switching` in `Energy Saver` in `System Preferences`.
- Have eGPU installed using [automate-eGPU](https://github.com/goalque/automate-eGPU).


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

- `docker build -t origamisim .`
- `docker run -it --gpus all -v <DESIGN DIRECTORY>:/data origamisim:latest -i /data/<CADNANO FILE>`