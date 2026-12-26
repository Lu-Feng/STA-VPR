#!/usr/bin/env bash
# Run STA-VPR and compare the F1-scores with Table IV of the paper.
#   run_demo.sh             Gardens Point (2), UA, Berlin A100, with both backbones
#   run_demo.sh all         also Nordland and synth-Nord (all 12 cells; hours)
#   run_demo.sh baseline    no alignment (DenseNet and VGGpool4 columns), four small datasets
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-small}"
data="${STAVPR_DATA:-/data}"
if [ ! -f "$data/GardensPoint/day_left/Image000.jpg" ]; then
    echo "[demo] no data in $data: run docker/fetch_data.sh first and mount it with -v <data>:/data"
    exit 2
fi
STAVPR_OUT="${STAVPR_OUT:-$(mktemp -d)}"
export STAVPR_OUT
results="$STAVPR_OUT/results_$mode.txt"
: > "$results"

datasets="gp-dldr gp-dlnr ua berlin"
variant=stavpr
case "$mode" in
    small) ;;
    all)
        datasets="$datasets nordland synth-nord"
        if [ ! -f "$data/Nordland3584/synth_Nord/Winter/3583.jpg" ]; then
            echo "[demo] making synth-Nord with the authors' synth_Nord.py"
            nordland="$(mktemp -d)"
            ln -s "$data/Nordland3584/Summer" "$data/Nordland3584/Winter" "$nordland/"
            cp "$data/Nordland3584/synth_Nord.py" "$nordland/"
            (cd "$nordland" && python3 synth_Nord.py)
            export STAVPR_SYNTH="$nordland/synth_Nord"
        fi ;;
    baseline) variant=noalign ;;
    *) echo "usage: run_demo.sh [small|all|baseline]"; exit 2 ;;
esac

for dataset in $datasets; do
    for model in densenet vgg; do
        python3 run_stavpr.py --dataset "$dataset" --model "$model" --variant "$variant" \
            | tee -a "$results"
    done
done
if [ "$mode" = all ]; then
    for model in densenet vgg; do
        python3 run_stavpr.py --dataset synth-nord --model "$model" --variant noalign | tee -a "$results"
    done
fi
python3 compare.py "$results"
