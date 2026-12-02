#!/bin/bash
# Chain 1-h interactive pieces of the CHT correction model until inference/metrics.csv exists (max 4 pieces).
cd /projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src
R=/work/nvme/bhsv/sdeep/Runs/Domino/cht_lf_delta_n50_s42
for i in 1 2 3 4; do
  [ -f $R/inference/metrics.csv ] && { echo "$(date '+%F %T') finished"; exit 0; }
  j=$(sbatch --parsable -p gpuA100x4-interactive,gpuA40x4-interactive -J cht-lf-delta -t 1:00:00 --export=ALL,RUN=cht_lf_delta_n50_s42,EXPS="cht_lf_only.yaml cht_lf_n50.yaml cht_lf_delta.yaml",STATS=/work/nvme/bhsv/sdeep/CHT_DM/LF_delta_n50 cht_train.sbatch)
  echo "$(date '+%F %T') piece $i: $j"
  while squeue -j $j -h 2>/dev/null | grep -q .; do sleep 30; done
  echo "$(date '+%F %T') piece $j ended: $(sacct -j $j -X -n -o State,Elapsed | head -1)"
done
[ -f $R/inference/metrics.csv ] && echo finished || echo "not finished after 4 pieces"
