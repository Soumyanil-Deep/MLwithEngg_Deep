#!/bin/bash
# Point every hard-coded path in this repository at your own machine (run once after cloning).
#
#   scripts/set_paths.sh --fm /path/to/FluentModeling --data /path/to/work_dir --raw /path/to/raw_fluent_exports
#
#   --fm    clone of the DoMINO training framework (FluentModeling, commit 5ebc1ba; see README), which holds the
#           container physicsnemo_26.08.sif. Default on NCSA Delta: /projects/bhsv/PHYSICS_NEMO
#   --data  working folder for the Zarr stores, FPS banks and training runs (Runs/Domino/<run>).
#           Default on Delta: /work/nvme/bhsv/sdeep
#   --raw   folder holding the raw Fluent exports (VTU + parameter CSVs): CHT_dataset/, VTM_DATA/, Rounded_Wedge/,
#           wedge_duct/. Default on Delta: /projects/bhsv/sdeep
#
# The repository's own location is detected automatically. Afterwards also export BIND (the folders the container
# may see, comma-separated), and edit the #SBATCH -A / -p lines of scripts/slurm/*.sbatch for your cluster.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
OLD_CODE=/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject
OLD_FM=/projects/bhsv/PHYSICS_NEMO
OLD_DATA=/work/nvme/bhsv/sdeep
OLD_RAW=/projects/bhsv/sdeep
FM=$OLD_FM; DATA=$OLD_DATA; RAW=$OLD_RAW
while [ $# -gt 0 ]; do
  case $1 in
    --fm) FM=$2; shift 2;; --data) DATA=$2; shift 2;; --raw) RAW=$2; shift 2;;
    *) echo "unknown option $1"; exit 1;;
  esac
done
FILES=$(grep -rlE "$OLD_CODE|$OLD_FM|$OLD_DATA|$OLD_RAW" "$HERE" \
        --include='*.py' --include='*.sh' --include='*.sbatch' --include='*.yaml' | grep -v scripts/set_paths.sh || true)
[ -z "$FILES" ] && { echo "nothing to change"; exit 0; }
# placeholders first, so a new path that contains an old one is not rewritten twice
sed -i -e "s#$OLD_CODE#@@CODE@@#g" -e "s#$OLD_FM#@@FM@@#g" -e "s#$OLD_DATA#@@DATA@@#g" -e "s#$OLD_RAW#@@RAW@@#g" $FILES
sed -i -e "s#@@CODE@@#$HERE#g" -e "s#@@FM@@#$FM#g" -e "s#@@DATA@@#$DATA#g" -e "s#@@RAW@@#$RAW#g" $FILES
echo "updated $(echo "$FILES" | wc -l) files: code=$HERE fm=$FM data=$DATA raw=$RAW"
echo "now: export BIND=$HERE,$FM,$DATA,$RAW"
