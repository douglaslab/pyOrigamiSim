"""
Modal script to run pyOrigamiSim Docker container on Modal platform.

This script loads the Docker image from a private registry and uses the entrypoint
for execution, following the pattern from Modal's Boltz-2 example.

Usage:
    # Set up Modal secrets for registry authentication:
    modal secret create docker-registry-secret \
        REGISTRY_USERNAME=your-username \
        REGISTRY_PASSWORD=your-password
    
    # Run simulation:
    modal run modal_run.py --input-file /path/to/Hinge_v5.0.json --cgljscale 1.1
    
    # Pass additional arguments:
    modal run modal_run.py --input-file /path/to/file.json --args "--maxhours 2.0 --verbose 1"
    
    # Or deploy as an app:
    modal deploy modal_run.py
"""

from pathlib import Path
from typing import Optional

import modal

# Configuration - update these with your private registry details
PRIVATE_REGISTRY = "docker.io"
DOCKER_USERNAME = "turalaksel"
IMAGE_NAME = "origamisim"
IMAGE_TAG = "modal"
FULL_IMAGE_NAME = f"{PRIVATE_REGISTRY}/{DOCKER_USERNAME}/{IMAGE_NAME}:{IMAGE_TAG}"

# Load Docker image from private registry
# Override ENTRYPOINT to avoid Modal conflicts
image = modal.Image.from_registry(
    FULL_IMAGE_NAME,
    secret=modal.Secret.from_name("docker-registry-secret"),
).dockerfile_commands("ENTRYPOINT []")  # Clear the ENTRYPOINT to avoid conflicts

# Create a Modal app
app = modal.App("pyorigamisim")

# Define a volume for persistent data storage
data_volume = modal.Volume.from_name("origami-data", create_if_missing=True)
data_dir = Path("/data")


@app.function(
    image=image,
    gpu="A10G",  # Use A10G GPU (adjust as needed: T4, A10G, A100, H100, etc.)
    volumes={str(data_dir): data_volume},
    timeout=3600,  # 1 hour timeout (adjust as needed)
)
def run_simulation(
    input_file_content: str,
    input_filename: str,
    args: str = "",
) -> dict:
    """
    Run the origami simulation using the Docker container's entrypoint.
    
    The entrypoint.sh script will be executed, which in turn runs ctk_origamisim.py
    with all the provided arguments.
    
    Args:
        input_file_content: Content of the cadnano JSON file as a string
        input_filename: Name of the input file
        args: Additional command-line arguments as a string (e.g., "--cgljscale 1.1 --maxhours 2.0")
    
    Returns:
        Dictionary with simulation status and results
    """
    import shlex
    import subprocess
    import sys

    # Write input file to the data directory
    input_path = data_dir / input_filename
    input_path.parent.mkdir(parents=True, exist_ok=True)
    input_path.write_text(input_file_content)
    
    print(f"🧬 Input file written to {input_path}")
    print(f"🧬 Running simulation with entrypoint.sh")

    # Parse additional arguments
    additional_args = shlex.split(args) if args else []

    # Build command: use entrypoint.sh via bash to ensure proper execution
    # This follows the pattern from the Boltz example but uses our entrypoint
    cmd = ["bash", "/entrypoint.sh", "-i", str(input_path)] + additional_args

    print(f"🧬 Command: {' '.join(cmd)}")
    print(f"🧬 Using entrypoint.sh as requested")

    # Execute the command using the entrypoint
    result = subprocess.run(
        cmd,
        check=False,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Simulation failed with exit code {result.returncode}")

    return {
        "status": "completed",
        "input_file": str(input_path),
        "exit_code": result.returncode,
    }


@app.local_entrypoint()
def main(
    input_file: str,
    args: str = "",
):
    """
    Local entrypoint - uploads files and runs simulation on Modal.
    
    The Docker image is loaded from a private registry, and the entrypoint.sh
    script is used for execution.
    
    Example:
        modal run modal_run.py --input-file /path/to/Hinge_v5.0.json --args "--cgljscale 1.1 --maxhours 2.0"
    
    Args:
        input_file: Path to the cadnano JSON file (local file path)
        args: Additional command-line arguments as a string
    """
    input_path = Path(input_file)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    if not input_path.is_file():
        raise ValueError(f"Input path is not a file: {input_file}")

    print(f"🧬 Reading input file: {input_file}")
    input_file_content = input_path.read_text()
    input_filename = input_path.name

    print(f"🧬 Starting simulation on Modal with image: {FULL_IMAGE_NAME}")
    result = run_simulation.remote(
        input_file_content=input_file_content,
        input_filename=input_filename,
        args=args,
    )

    print(f"🧬 Simulation completed: {result}")
