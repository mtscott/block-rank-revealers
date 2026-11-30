#!/bin/sh
# Run every stage of the experiment in order. Safe to rerun: finished work is skipped.
#
#   sh run_all.sh RUN_DIR [PRESET] [--device DEVICE]
#
# PRESET is "main" (the default), the experiment the paper reports, or "smoke", a small run
# that checks the installation. `--device` (auto, cpu, cuda:0, ...) applies to every stage
# that simulates circuits.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
usage="usage: sh run_all.sh RUN_DIR [PRESET] [--device DEVICE]"
run=${1:?"$usage"}
shift
preset=main
case ${1:-} in
    "" | --*) ;;
    *) preset=$1; shift ;;
esac
device=auto
while [ $# -gt 0 ]; do
    case $1 in
        --device) device=${2:?"$usage"}; shift 2 ;;
        --device=*) device=${1#--device=}; shift ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done

python "$here/design.py" "$run" --preset "$preset" --device "$device"   # pool, held-out set, orders
python "$here/datagen.py" "$run" --device "$device"                     # data-generating models, counts
python "$here/fit.py" "$run" --device "$device"                         # the fits, each scored as it finishes
python "$here/evaluate.py" "$run" --device "$device"                    # summary.csv, baselines.json
python "$here/pool_information.py" "$run" --device "$device"            # ranks of the Fisher blocks
python "$here/analyze.py" "$run"                                        # tables, quoted numbers, figure
