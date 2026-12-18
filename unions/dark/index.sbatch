#!/bin/bash
#SBATCH -J ims-index -c 16 --mem=32G -t 1:00:00 -o /project/rrg-kyi/cdaley/unions/analyses/image-sims-dark/logs/%x-%j.out
module load apptainer; cd /project/rrg-kyi/cdaley/unions/analyses/image-sims-dark/index; export APPTAINERENV_OMP_NUM_THREADS=1 APPTAINERENV_OPENBLAS_NUM_THREADS=1
srun -n1 apptainer exec --bind /project,/scratch /scratch/cdaley/v2-1-0-edge/assets/shapepipe-develop-240b37e4.sif python index.py
