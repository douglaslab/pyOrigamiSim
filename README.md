# pyOrigamiSim
DNA origami simulator for 3D design

### CADNANO 2.5 
- Use the `develop` branch on fork https://github.com/turalaksel/cadnano2.5

### HOOMD-BLUE
- Use the `master` branch on fork https://github.com/turalaksel/hoomd-blue

#### HOOMD Build instructions on Ubuntu 16.04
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

#### HOOMD Build instructions on MacOS Sierra
- Install `CUDA8.0` as described in [pdf](https://developer.nvidia.com/compute/cuda/8.0/Prod2/docs/sidebar/CUDA_Installation_Guide_Mac-pdf)
- Install `gfxCardStatus v2.3`. Check `Discrete Only`. In `Preferences`, check `Load gfxCardStatus at Startup`.
- Uncheck `Automatic Graphics Switching` in `Energy Saver` in `System Preferences`.
- Have eGPU installed using [automate-eGPU](https://github.com/goalque/automate-eGPU).
