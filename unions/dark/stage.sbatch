#!/bin/bash
#SBATCH -J ims-stage -c 8 --mem=16G -t 4:00:00 -o /project/rrg-kyi/cdaley/unions/analyses/image-sims-dark/logs/%x-%j.out
cd /project/rrg-kyi/cdaley/unions/analyses/image-sims-dark/index; umask 027; python3 stage.py; du -sh ../inputs; find ../inputs ! -group rrg-kyi | wc -l
