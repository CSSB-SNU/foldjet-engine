#!/bin/bash
#SBATCH -A cssb -p h100 --qos=cssb_h100 --gres=gpu:h100:1 --cpus-per-task=16 --mem=96G --time=00:40:00
#SBATCH --job-name=E4ext-h100 --output=slurm-%x-%j.log
# E4 extension (Fig. 1c FP8 bars): Transition + TokenDiTProtenix, production gates, REP=1..3 (one job each).
HERE=${EXP_DIR:-$SLURM_SUBMIT_DIR}
. "$HERE/../paper_common/env_h100.sh"; . "$HERE/../paper_common/lib.sh"
python "$PAPER/E4_fp8/fp8_pair_ext.py" --gates shipped --out "$PAPER/E4_fp8/records/$CARD/fp8ext_shipped.r$REP.jsonl" $EXTRA
echo "end $(date +%T)"
