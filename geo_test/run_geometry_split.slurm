#!/bin/bash
#SBATCH -J geo16_4
#SBATCH -p a01
#SBATCH -N 1
#SBATCH -o geo_test/stdout.geo16_4
#SBATCH -e geo_test/stderr.geo16_4
#SBATCH --no-requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8

set -e

PATH_TYPE=${PATH_TYPE:-cycling}
DATA=${DATA:-data/displacement_${PATH_TYPE}_plasticity.h5}

python geo_test/train_geometry_split.py \
    --data "${DATA}" \
    --model transolver \
    --loading-mode auto \
    --boundary-ansatz distance \
    --train-fraction 0.8
