#!/bin/bash
#SBATCH -J ims-skills -c 4 --mem=32G -t 0:15:00 -o /project/rrg-kyi/cdaley/unions/analyses/image-sims-dark/logs/%x-%j.out
module load apptainer; cd /project/rrg-kyi/cdaley/unions/analyses/image-sims-dark/index
srun -n1 apptainer exec --bind /project,/scratch /project/rrg-kyi/cdaley/unions/containers/sp_validation-develop.sif python skills.py
apptainer exec --bind /project,/scratch /project/rrg-kyi/cdaley/unions/containers/sp_validation-develop.sif /project/rrg-kyi/cdaley/unions/data/image-sims/tools/swarp/bin/swarp -v
lfs quota -h -p $(stat -c %g /project/rrg-kyi 2>/dev/null) /project | head; df -h /project/rrg-kyi $SLURM_TMPDIR; which diskusage_report; diskusage_report | grep rrg
unshare -rn bash -c 'ip link; curl -sS -m 5 https://github.com | head -2; apptainer exec /project/rrg-kyi/cdaley/unions/containers/sp_validation-develop.sif echo container-ok'
