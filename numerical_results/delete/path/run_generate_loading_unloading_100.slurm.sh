#!/bin/bash
#SBATCH -J t_dist_unld_100
#SBATCH -p a01
#SBATCH -N 1
#SBATCH -o stdout.t_dist_unld_100
#SBATCH -e stderr.t_dist_unld_100
#SBATCH --no-requeue
#SBATCH --gres=gpu:1 #根据需要设置，只使用CPU此行省略
#SBATCH --cpus-per-task=8

set -e

RESOLUTION=100
PATH_TYPE=loading_unloading
LOADING_MODE=displacement
BOUNDARY_ANSATZ=distance
DATA=data/${RESOLUTION}/${LOADING_MODE}_${PATH_TYPE}_plasticity.h5
WORKERS=${WORKERS:-8}
MODEL=transolver
OUTPUT_DIR=runs/${MODEL}_pino_material_nodes/${RESOLUTION}/${BOUNDARY_ANSATZ}_${PATH_TYPE}_plasticity

if [ ! -s "${DATA}" ]; then
    python generate_dataset.py \
        --nx "${RESOLUTION}" \
        --ny "${RESOLUTION}" \
        --path-type "${PATH_TYPE}" \
        --loading-mode "${LOADING_MODE}" \
        --output "${DATA}" \
        --workers "${WORKERS}"
else
    echo "Dataset exists, skip generation: ${DATA}"
fi

python train.py \
    --resolutions "${RESOLUTION}" \
    --data "${DATA}" \
    --model "${MODEL}" \
    --loading-mode auto \
    --boundary-ansatz "${BOUNDARY_ANSATZ}" \
    --output-dir "${OUTPUT_DIR}" \
    --evaluation-step 20
