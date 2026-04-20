#!/bin/bash
# CCIFPS Golden Config — Timing Benchmark (15 MVTec classes, seed=0)
# Mirrors patchcore-inspection-main/measure_baseline_time.sh structure.
# Results saved to: CCIFPS/timing_results_ccifps.csv

set -e

export PYTHONNOUSERSITE=1
export PYTHONPATH=src

GPU_ID=0
SEED=0
DATASET_PATH="data"
RESULTS_PATH="results/ccifps_timing"

echo "========================================================"
echo "  CCIFPS Golden Config — Timing Benchmark (seed=${SEED})"
echo "  GPU: ${GPU_ID} | Results: ${RESULTS_PATH}"
echo "========================================================"

# Remove old CSV so we start fresh each run
rm -f timing_results_ccifps.csv

for CLASS in bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper; do

    # Golden Config per class (from run_experiment.sh)
    case "$CLASS" in
        bottle)     SAMPLER=greedy; LAYERS="-le layer2 -le layer3"; TAU=0.01; BUDGET=55000; MULTISCALE_KNN="1,3,5,9" ;;
        cable)      SAMPLER=greedy; LAYERS="-le layer2 -le layer3"; TAU=0.02; BUDGET=60000; MULTISCALE_KNN="1" ;;
        capsule)    SAMPLER=greedy; LAYERS="-le layer2 -le layer3"; TAU=0.03; BUDGET=50000; MULTISCALE_KNN="1" ;;
        carpet)     SAMPLER=d2;     LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.03; BUDGET=50000; MULTISCALE_KNN="1" ;;
        grid)       SAMPLER=d2;     LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.02; BUDGET=35000; MULTISCALE_KNN="1,3,5,9" ;;
        hazelnut)   SAMPLER=greedy; LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.02; BUDGET=55000; MULTISCALE_KNN="1" ;;
        leather)    SAMPLER=greedy; LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.02; BUDGET=50000; MULTISCALE_KNN="1" ;;
        metal_nut)  SAMPLER=greedy; LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.03; BUDGET=50000; MULTISCALE_KNN="1" ;;
        pill)       SAMPLER=greedy; LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.01; BUDGET=55000; MULTISCALE_KNN="1" ;;
        screw)      SAMPLER=d2;     LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.01; BUDGET=35000; MULTISCALE_KNN="1,3,5,9" ;;
        tile)       SAMPLER=greedy; LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.02; BUDGET=50000; MULTISCALE_KNN="1" ;;
        toothbrush) SAMPLER=d2;     LAYERS="-le layer2 -le layer3";            TAU=0.01; BUDGET=55000; MULTISCALE_KNN="1" ;;
        transistor) SAMPLER=greedy; LAYERS="-le layer2 -le layer3";            TAU=0.02; BUDGET=75000; MULTISCALE_KNN="1,3,5,9" ;;
        wood)       SAMPLER=greedy; LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.01; BUDGET=50000; MULTISCALE_KNN="1" ;;
        zipper)     SAMPLER=greedy; LAYERS="-le layer1 -le layer2 -le layer3"; TAU=0.01; BUDGET=50000; MULTISCALE_KNN="1" ;;
    esac

    LOG_NAME="Timing_CCIFPS_${CLASS}"
    echo "[${CLASS}] sampler=${SAMPLER} tau=${TAU} budget=${BUDGET} layers=${LAYERS}"

    python bin/run_patchcore.py \
        --gpu $GPU_ID --seed $SEED \
        --log_group "$LOG_NAME" \
        "$RESULTS_PATH" \
        patch_core \
        -b wideresnet50 \
        $LAYERS \
        $LAYERS \
        --pretrain_embed_dimension 1024 \
        --target_embed_dimension 1024 \
        --anomaly_scorer_num_nn 1 \
        --multiscale_knn $MULTISCALE_KNN \
        --patchsize 3 \
        --postprocess none \
        sampler \
        --sampling_type $SAMPLER \
        --tau $TAU \
        --max_memory_size $BUDGET \
        --use_hybrid \
        cc_ifps \
        dataset \
        --resize 256 --imagesize 224 \
        -d $CLASS \
        mvtec $DATASET_PATH

    echo "  ✓ Done"
done

echo ""
echo "========================================================"
echo "  ✅ CCIFPS Timing Complete!"
echo "  Results: $(pwd)/timing_results_ccifps.csv"
echo "========================================================"
