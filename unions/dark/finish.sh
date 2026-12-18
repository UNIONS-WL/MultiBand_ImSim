#!/bin/bash
# Write FAILED (tiles of the submitted blocks without a DONE) and score every finished tile into SCORE.json and SCORE.txt.
#   finish.sh NPROC [score.py options]
set -euo pipefail
n=$1; shift; U=/project/rrg-kyi/cdaley/unions; C=$U/code; R=$U/analyses/image-sims-dark; OUT=${OUT:-$U/data/image-sims/dark-rc2}
umask 027; module load apptainer/1.4.5
python3 - $R $OUT <<'P'
import json, os, sys
R, out = sys.argv[1:]; s = {int(l.split()[1]) for l in open(R + "/SUBMITTED") if l.startswith("block ")} if os.path.exists(R + "/SUBMITTED") else set()
bad = [(t, b["block"]) for b in json.load(open(R + "/config/blocks.json")) if b["block"] in s for t in b["tiles"] if not os.path.exists(f"{out}/tiles/{t}.DONE")]
open(out + "/FAILED", "w").write("".join(f"{t} block {b}, see logs/ims-b{b}-*.out in {R}\n" for t, b in bad)); print(len(bad), "tiles failed")
P
APPTAINERENV_OMP_NUM_THREADS=1 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_PYTHONPATH=$C/wt-imsim-dark:$C/wt-sp-dark/src:$C/wt-spv-dark/src:$C/wt-csu-dark \
  apptainer exec --cleanenv --bind /project,/scratch $U/containers/sp_validation-develop.sif python $C/wt-imsim-dark/unions/dark/score.py $OUT $n $OUT/SCORE.json "$@" 2>&1 | tee $OUT/SCORE.txt
