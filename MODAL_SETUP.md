# Modal Setup Guide

This guide explains how to run pyOrigamiSim on Modal using a Docker image from a private registry.

## Prerequisites

1. Install Modal CLI:
   ```bash
   pip install modal
   ```

2. Authenticate with Modal:
   ```bash
   modal token new
   ```

## Setup Steps

### 1. Configure Private Registry

Update the following variables in `modal_run.py`:
- `PRIVATE_REGISTRY`: Your private registry URL (e.g., `registry.gitlab.com`, `ghcr.io`, `your-registry.example.com`)
- `IMAGE_NAME`: Your Docker image name (e.g., `hoomd-cuda80`)
- `IMAGE_TAG`: Image tag (e.g., `latest`)

### 2. Create Modal Secret for Registry Authentication

Create a Modal secret containing your Docker registry credentials:

```bash
modal secret create docker-registry \
    DOCKER_USERNAME=your-username \
    DOCKER_PASSWORD=your-password \
    DOCKER_REGISTRY=registry.example.com
```

**Note:** The secret name `docker-registry` is used in the script. If you use a different name, update the `secret=modal.Secret.from_name("docker-registry")` line in `modal_run.py`.

### 3. Push Your Docker Image to Private Registry

First, build and tag your image:

```bash
docker build -t hoomd-cuda80 .
docker tag hoomd-cuda80 your-registry.example.com/hoomd-cuda80:latest
```

Then push to your registry:

```bash
docker login your-registry.example.com
docker push your-registry.example.com/hoomd-cuda80:latest
```

## Usage

### Run a Simulation

```bash
modal run modal_run.py \
    --input-file /path/to/Hinge_v5.1.json \
    --cgljscale 1.1 \
    --maxhours 2.0
```

### Upload Files to Modal Volume

If your input file is local, the script will automatically upload it to the Modal volume. The file will be accessible at `/data/<filename>` in the container.

### Deploy as an App

Deploy the function as a persistent app:

```bash
modal deploy modal_run.py
```

## Configuration

### GPU Selection

The script uses `modal.gpu.A10G()` by default. You can change this in `modal_run.py`:

- `modal.gpu.T4()` - T4 GPU
- `modal.gpu.A10G()` - A10G GPU (default)
- `modal.gpu.A100()` - A100 GPU

### Timeout

The default timeout is 3600 seconds (1 hour). Adjust the `timeout` parameter in the `@app.function` decorator if needed.

### Volume Mounting

The script mounts a Modal volume at `/data` in the container. This is where input files should be placed and where output files will be written.

## How It Works

1. **Image Loading**: Modal loads the Docker image from your private registry using the credentials from the secret.

2. **Entrypoint Execution**: The container's `ENTRYPOINT` (defined in Dockerfile as `/entrypoint.sh`) is used for execution.

3. **Argument Passing**: All arguments are passed to `entrypoint.sh`, which forwards them to `ctk_origamisim.py`.

4. **File Handling**: Local files are automatically uploaded to the Modal volume before execution.

## Troubleshooting

### Authentication Errors

If you see authentication errors:
- Verify your Docker registry credentials in the Modal secret
- Ensure the secret name matches what's in the script
- Check that `DOCKER_REGISTRY` in the secret matches your `PRIVATE_REGISTRY` in the script

### Image Not Found

- Verify the image exists in your private registry
- Check that `PRIVATE_REGISTRY`, `IMAGE_NAME`, and `IMAGE_TAG` are correct
- Ensure you have pull permissions for the image

### GPU Issues

- Verify GPU availability in your Modal account
- Check that the GPU type is available in your region
- Consider using `cpu=True` flag to run on CPU instead

