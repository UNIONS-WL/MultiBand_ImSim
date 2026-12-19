#!/bin/bash
# Simulate one block of real tiles with known shear, run the release candidate on it, leave one tar per tile.
#   block.sh BLOCK [TILE ...]     default tiles: those of the block without a DONE yet
# Everything but the tars, the block's record and the log stays on node-local disk. The work runs in a network
# namespace that has only a loopback interface, so nothing in it can depend on the outside network.
set -euo pipefail
B=$1; shift
U=/project/rrg-kyi/cdaley/unions; export R=$U/analyses/image-sims-dark OUT=${OUT:-$U/data/image-sims/dark-rc2} B
export C=$U/code W=$SLURM_TMPDIR/ims-$B N=${SLURM_CPUS_PER_TASK:?}
umask 027; mkdir -p $OUT/tiles $OUT/blocks $W
free=$(lfs quota -p 6033482 /project | awk '$1 == "/project" {print int(($3 - $2) / 2^30)}')
echo "$(date -u +%FT%TZ) block $B on $(hostname), $N cores, /project free: $free TiB"
[ $free -ge 5 ] || { echo "under 5 TiB free on /project: stopping"; exit 0; }
todo="$*"; [ -n "$todo" ] || for t in $(python3 -c "import json; print(*json.load(open('$R/config/blocks.json'))[$B]['tiles'])"); do [ -e $OUT/tiles/$t.DONE ] || todo+=" $t"; done
[ -n "${todo// }" ] || { echo "every tile is done"; exit 0; }
export todo
module load apptainer/1.4.5
exec unshare -n -U --map-current-user --keep-caps bash -c '
set -euo pipefail
ip link set lo up; echo "interfaces: $(ip -br addr | tr "\n" " ") routes: [$(ip route)]"
export APPTAINERENV_OMP_NUM_THREADS=1 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1 APPTAINERENV_SLURM_JOB_ID=${SLURM_JOB_ID:-}
sim() { APPTAINERENV_PYTHONPATH=$C/wt-imsim-dark:$C/wt-sp-dark/src$1 apptainer exec --cleanenv --bind /project,/scratch,/localscratch --bind $SLURM_TMPDIR $W/image "${@:2}"; }
[ -d $W/image ] || APPTAINER_TMPDIR=$W APPTAINER_CACHEDIR=$W apptainer build --sandbox $W/image $C/../containers/sp_validation-develop.sif > /dev/null 2>&1
sim "" python $C/wt-imsim-dark/unions/dark/setup.py $B $W $todo
echo "$(date -u +%T) draw"; sim "" python -m unions.twin $W/twin.yaml -j $N --tiles $todo > $W/draw.log 2>&1 || { tail -40 $W/draw.log; exit 1; }
echo "$(date -u +%T) drawn"; du -sh $W/sims
export SP_PROFILE=fir SP_SNAKEMAKE_ENV=/scratch/cdaley/v2-1-0-edge/venv SP_ALLOC_SHARE=4
for a in 1p2z 1m2z 1z2p 1z2m; do
  ( rc=0; $C/wt-sp-dark/workflow/bin/sp run --in-allocation -c $W/$a.yaml > $W/$a.log 2>&1 || rc=$?; echo "$(date -u +%T) $a exit $rc"; [ $rc = 0 ] || tail -30 $W/$a.log ) &
  sleep 3
done; wait; df -h $SLURM_TMPDIR | tail -1
sim :$C/wt-spv-dark/src:$C/wt-csu-dark python $C/wt-imsim-dark/unions/dark/pack.py $B $W $OUT $N $todo
echo "$(date -u +%FT%TZ) block $B finished"'
