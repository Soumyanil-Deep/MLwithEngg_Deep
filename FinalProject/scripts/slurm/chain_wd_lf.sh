#!/bin/bash
# Chain 1-h interactive pieces of wd_lf_mix_s42 until inference/metrics.csv exists (max 4 pieces).
cd /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
R=/work/nvme/bhsv/sdeep/Runs/Domino/wd_lf_mix_s42
for i in 1 2 3 4; do
  [ -f $R/inference/metrics.csv ] && { echo "$(date '+%F %T') finished"; exit 0; }
  j=$(sbatch --parsable -p gpuA100x4-interactive,gpuA40x4-interactive -t 1:00:00 wd_lf.sbatch)
  echo "$(date '+%F %T') piece $i: $j"
  while squeue -j $j -h 2>/dev/null | grep -q .; do sleep 30; done
  echo "$(date '+%F %T') piece $j ended: $(sacct -j $j -X -n -o State,Elapsed | head -1)"
done
[ -f $R/inference/metrics.csv ] && echo finished || echo "not finished after 4 pieces"
