# pyOrigamiSim
DNA origami simulator for 3D design

### CADNANO 2.5 
- Use the `develop` branch on fork https://github.com/turalaksel/cadnano2.5

<<<<<<< HEAD
### HOOMD Build instructions on Ubuntu 16.04
- Make sure CUDA8.0 is installed and CUDA variables are set in `bashrc`.
- Create a virtual environment with `python3`
- **e.g.** `mkvirtualenv --python=/usr/bin/python3 cn25-hoomd`
- `workon cn25-hoomd`  
- Install required packages inside virtual environment (Do not install `sqlite3` or `mpich2`).
- `export SOFTWARE_ROOT=/path/to/prefix`
- `git clone --recursive https://bitbucket.org/glotzer/hoomd-blue`
- `cd hoomd-blue`
- `mkdir build`
- `cd build`
- `cmake ../ -DCMAKE_INSTALL_PREFIX=${SOFTWARE_ROOT} -DCMAKE_CXX_FLAGS=-march=native -DCMAKE_C_FLAGS=-march=native -DENABLE_CUDA=ON`
- `make -j20`
- `make test` to check any errors.
- `make install`

### HOOMD Build instructions on MacOS Sierra
=======
### HOOMD-BLUE
- Use the `master` branch on fork https://github.com/turalaksel/hoomd-blue

### OVITO
- Use the `master` branch on fork https://gitlab.com/turalaksel/ovito 

#### HOOMD Build instructions on Ubuntu 16.04
- Make sure CUDA8.0 is installed and CUDA variables are set in `bashrc`.
- Create a virtual environment with `python3`
- **e.g.** `mkvirtualenv --python=/usr/bin/python3 cn25-hoomd`
- `workon cn25-hoomd`
- Install required packages inside virtual environment (Do not install `sqlite3` or `mpich2`).
- `export SOFTWARE_ROOT=/path/to/prefix`
- `git clone https://github.com/turalaksel/hoomd-blue.git`
- `cd hoomd-blue`
- `mkdir build`
- `cd build`
- `cmake ../ -DCMAKE_CXX_FLAGS=-march=native -DCMAKE_C_FLAGS=-march=native -DENABLE_CUDA=ON`
- `make -j20`
- `make test` to check any errors.
- Add `build` to `PYTHONPATH`.

#### HOOMD Build instructions on MacOS Sierra
>>>>>>> dev
- Install `CUDA8.0` as described in [pdf](https://developer.nvidia.com/compute/cuda/8.0/Prod2/docs/sidebar/CUDA_Installation_Guide_Mac-pdf)
- Install `gfxCardStatus v2.3`. Check `Discrete Only`. In `Preferences`, check `Load gfxCardStatus at Startup`.
- Uncheck `Automatic Graphics Switching` in `Energy Saver` in `System Preferences`.
- Have eGPU installed using [automate-eGPU](https://github.com/goalque/automate-eGPU).
<<<<<<< HEAD
=======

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
- Add `build\bin` to `PATH`.
 
>>>>>>> dev
