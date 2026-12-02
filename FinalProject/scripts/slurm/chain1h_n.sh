#!/bin/bash
# Login-node driver for 1 h interactive pieces (the interactive QOS allows 1 submitted job per user per partition):
#   setsid nohup ./chain1h_n.sh MODE PARTITION [FIRST_JOBID] (env N=50|100) > logs/chain-MODE-nN.log 2>&1 &
# Waits for the current piece to leave the queue, then submits the next, until the run's test pass has written
# inference/metrics.csv (cont100.sbatch), or after MAX pieces.
MODE=$1; PART=$2; JOB=${3:-}; MAX=${MAX:-6}
P=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src; cd "$P"
N=${N:-100}; case $MODE in ft) RUN=rw_hf_mixw_n${N}_c1e5 ;; only) RUN=rw_hf_only_n${N}_c1e5 ;; esac
DONE=/work/nvme/bhsv/sdeep/Runs/Domino/$RUN/inference/metrics.csv
n=0
while :; do
  if [ -n "$JOB" ]; then
    while squeue -h -j "$JOB" 2>/dev/null | grep -q .; do sleep 120; done
    echo "$(date '+%F %T') piece $JOB ended: $(sacct -X -n -j $JOB -o State,Elapsed | head -1)"
  fi
  [ -f "$DONE" ] && { echo "$(date '+%F %T') $RUN finished"; exit 0; }
  [ $n -ge $MAX ] && { echo "$(date '+%F %T') stopping after $MAX pieces"; exit 1; }
  JOB=$(sbatch --parsable -p "$PART" -t 1:00:00 -J rw-c$N-$MODE --export=ALL,MODE=$MODE,N=$N cont100.sbatch) || { sleep 300; JOB=; continue; }
  n=$((n+1)); echo "$(date '+%F %T') submitted piece $n: $JOB on $PART"
done
