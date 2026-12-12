#!/bin/bash -l
# Package a prebuilt Linux x86_64 Google Colab / workstation release tarball
# (pyorigamisim-h722-colab-linux-x86_64.tar.gz) directly from a multi-arch
# HOOMD-blue 7.2.2 release Apptainer SIF built with CUDA_ARCH_LIST="75;80;86;89;90"
# (covering Colab T4/L4/A100, RTX 3090/4090, and H100).
#
# Run on a compute node (never on login nodes), for example:
#   srun --partition=zen4 --cpus-per-task=8 --mem=32G --time=00:30:00 \
#     --account=douglaslab --qos=douglaslab \
#     bash package_colab_release_asset.sh /path/to/release_multiarch.sif /path/to/out_dir
#
# The tarball extracts directly into /opt (/opt/hoomd-env + /opt/origamisim),
# matching the exact compiled prefix with zero RPATH relocation needed, and bundles
# any CUDA 11.8 runtime shared libraries required by _hoomd.so so it runs cleanly on
# Colab's CUDA 12.x NVIDIA driver without installing CUDA 11.8 system-wide.

set -euo pipefail
SIF=${1:?Usage: $0 <multiarch_h722_release.sif> <out_dir>}
OUT_DIR=${2:?Usage: $0 <multiarch_h722_release.sif> <out_dir>}
mkdir -p "$OUT_DIR"

STAGE=$(mktemp -d "${TMPDIR:-/tmp}/colab-bundle-XXXXXX")
trap 'rm -rf "$STAGE"' EXIT

echo "Exporting /opt/hoomd-env and /opt/origamisim from $SIF ..."
apptainer exec --containall --no-home --bind "$STAGE:/stage" "$SIF" bash -euo pipefail -c '
  cp -a /opt/hoomd-env /stage/hoomd-env
  cp -a /opt/origamisim /stage/origamisim

  # Copy required CUDA runtime shared libraries (e.g., libcudart.so.11.0) into /stage/hoomd-env/lib
  mkdir -p /stage/hoomd-env/lib
  for so in $(find /stage/hoomd-env/lib/python*/site-packages/hoomd -name "*.so" -type f); do
    ldd "$so" | awk "/\/usr\/local\/cuda/ {print \$3}" | while read -r dep; do
      if [[ -f "$dep" ]]; then
        cp -nL "$dep" /stage/hoomd-env/lib/
      fi
    done
  done

  # Trim caches and tests to keep release asset compact
  find /stage/hoomd-env /stage/origamisim -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
  rm -rf /stage/origamisim/.git /stage/hoomd-env/pkgs /stage/hoomd-env/conda-meta/*.json.bak 2>/dev/null || true
'

OUT_TAR="$OUT_DIR/pyorigamisim-h722-colab-linux-x86_64.tar.gz"
echo "Compressing $OUT_TAR ..."
tar -C "$STAGE" -cf - hoomd-env origamisim | gzip -6 > "$OUT_TAR"
sha256sum "$OUT_TAR" | tee "$OUT_TAR.sha256"
ls -lh "$OUT_TAR"
