#!/bin/bash
# Entry point script for pyOrigamiSim Docker container

# Execute the Python script with all arguments passed to the container
exec /pyOrigamiSim/ctk_origamisim.py "$@"

