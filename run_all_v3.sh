#!/bin/bash
export PYTHONPATH=src
cd /userHome/userhome4/sehoon/CCIFPS

for CLASS in bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper; do
    echo "========================================"
    echo "  Running class: $CLASS"
    echo "========================================"
    python auto_ccifps.py \
        --class_name "$CLASS" \
        --dataset_path data \
        --budget 70000 \
        --seed 3 \
        --gpu_id 0 \
        --results_path results/auto_v3
    echo "Done: $CLASS"
done

echo "All 15 classes complete!"
