#!/bin/bash
# Submit blocks: submit.sh WALLTIME BLOCK ...
# Per block a whole-node job and a retry that starts when it ends, however it ends, and exits at once if every tile is done.
# When every retry has ended, one job scores all finished tiles and writes a line in FAILED for each tile without a DONE.
set -euo pipefail
T=$1; shift; U=/project/rrg-kyi/cdaley/unions; R=$U/analyses/image-sims-dark; OUT=$U/data/image-sims/dark-rc2; D=$U/code/wt-imsim-dark/unions/dark
A=(rrg-kyi_cpu def-mjhudson_cpu def-waerbeke_cpu def-sfabbro_cpu); i=0; last=()
for b in "$@"; do
  a=${A[$((i++ % 4))]}; o="--parsable -A $a -N1 -n1 -c 192 --mem=740G -t $T --no-requeue -o $R/logs/%x-%j.out"
  j=$(sbatch $o -J ims-b$b --wrap "exec $D/block.sh $b"); k=$(sbatch $o -J ims-b$b-retry -d afterany:$j --wrap "exec $D/block.sh $b")
  last+=($k); echo "block $b $a job $j retry $k" | tee -a $R/SUBMITTED
done
d=$(IFS=:; echo "${last[*]}")
j=$(sbatch --parsable -A rrg-kyi_cpu -n1 -c 32 --mem=180G -t 2:00:00 -J ims-score -d afterany:$d -o $R/logs/%x-%j.out --wrap "exec $D/finish.sh 32"); echo "score job $j after $d" | tee -a $R/SUBMITTED
