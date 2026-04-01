#!/bin/bash
#SBATCH --job-name=dendrite
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=dendrite_%j.out
#SBATCH --error=dendrite_%j.err

# ============================================================
# Option 1: Use Apptainer container (recommended for CHTC)
# ============================================================
# First build the container (do this ONCE on a build node):
#   apptainer build dendrite.sif dendrite.def
#
# Then this script runs inside the container:

CONTAINER=dendrite.sif

if [ -f "$CONTAINER" ]; then
    echo "Running with Apptainer container"

    # Build inside container
    apptainer exec --nv $CONTAINER bash -c "
        mkdir -p build && cd build
        cmake ../deal2 \
            -DCMAKE_BUILD_TYPE=Release \
            -DCUDA_ARCH=80 \
            -DDEAL_II_DIR=/opt/dealii
        make -j4
    "

    # Run inside container (--nv exposes the GPU)
    apptainer exec --nv $CONTAINER ./build/dendrite 400 200

else
    echo "Container $CONTAINER not found."
    echo ""
    echo "To build the container, run on a build node:"
    echo "  apptainer build dendrite.sif dendrite.def"
    exit 1
fi

echo ""
echo "Done."
