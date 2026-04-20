#!/bin/bash
cd /userHome/userhome4/sehoon/CCIFPS
source ~/miniconda3/etc/profile.d/conda.sh
conda activate patchcore
export PYTHONPATH=src
export PYTHONNOUSERSITE=1
GPU_ID=0

mkdir -p results/ccifps_timing_runs
echo "Class,Offline_s,Infer_ms,VRAM_MB,PixelAP,BankSize" > results/ccifps_timing.csv

PYTHON="/userHome/userhome4/sehoon/miniconda3/envs/patchcore/bin/python"

run_timed() {
    CLASS=$1; SAMPLER=$2; TAU=$3; LAYERS=$4; BUDGET=$5
    echo ""
    echo "=== $CLASS ($SAMPLER, τ=$TAU) ==="

    START_NS=$(date +%s%N)

    CUDA_VISIBLE_DEVICES=$GPU_ID "$PYTHON" bin/run_patchcore.py \
        --gpu $GPU_ID --seed 0 --log_group "Timing_CCIFPS_${CLASS}" \
        results/ccifps_timing_runs \
        patch_core -b wideresnet50 \
        $LAYERS $LAYERS \
        --pretrain_embed_dimension 1024 --target_embed_dimension 1024 \
        --anomaly_scorer_num_nn 1 --multiscale_knn 1 \
        --patchsize 3 --postprocess none \
        sampler --sampling_type $SAMPLER --tau $TAU \
        --max_memory_size $BUDGET --use_hybrid \
        cc_ifps \
        dataset --resize 256 --imagesize 224 \
        -d $CLASS mvtec data 2>&1 | tee /tmp/ccifps_log_${CLASS}.txt

    END_NS=$(date +%s%N)
    TOTAL_S=$(echo "scale=2; ($END_NS - $START_NS) / 1000000000" | bc)

    VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits --id=$GPU_ID | head -1)
    AP=$(grep "full_pixel_ap:" /tmp/ccifps_log_${CLASS}.txt | head -1 | awk '{print $NF}')
    OFFLINE=$(grep "\[TIMING\] Offline" /tmp/ccifps_log_${CLASS}.txt | head -1 | grep -oP '[\d.]+(?=s)' | head -1)
    INFER=$(grep "\[TIMING\] Inference" /tmp/ccifps_log_${CLASS}.txt | head -1 | grep -oP '[\d.]+(?= ms/img)' | head -1)
    BANK=$(grep "memory_bank_size:" /tmp/ccifps_log_${CLASS}.txt | head -1 | awk '{print $NF}' | cut -d. -f1)

    echo "$CLASS,${OFFLINE:-$TOTAL_S},${INFER:-0},$VRAM,${AP:-0},${BANK:-0}" >> results/ccifps_timing.csv
    echo "  → AP=${AP:-?}  Offline=${OFFLINE:-$TOTAL_S}s  Infer=${INFER:-?}ms/img  VRAM=${VRAM}MB  Bank=${BANK:-?}"
}

# Golden Config (논문 보고치 설정)
run_timed bottle     greedy 0.01 "-le layer2 -le layer3"              70000
run_timed cable      greedy 0.02 "-le layer2 -le layer3"              70000
run_timed capsule    greedy 0.03 "-le layer2 -le layer3"              70000
run_timed carpet     d2     0.03 "-le layer1 -le layer2 -le layer3"   70000
run_timed grid       d2     0.02 "-le layer1 -le layer2 -le layer3"   70000
run_timed hazelnut   greedy 0.02 "-le layer1 -le layer2 -le layer3"   70000
run_timed leather    greedy 0.02 "-le layer1 -le layer2 -le layer3"   70000
run_timed metal_nut  greedy 0.03 "-le layer1 -le layer2 -le layer3"   70000
run_timed pill       greedy 0.01 "-le layer1 -le layer2 -le layer3"   50000
run_timed screw      d2     0.01 "-le layer1 -le layer2 -le layer3"   70000
run_timed tile       greedy 0.02 "-le layer1 -le layer2 -le layer3"   70000
run_timed toothbrush d2     0.01 "-le layer2 -le layer3"              50000
run_timed transistor greedy 0.02 "-le layer2 -le layer3"              70000
run_timed wood       greedy 0.01 "-le layer1 -le layer2 -le layer3"   50000
run_timed zipper     greedy 0.01 "-le layer1 -le layer2 -le layer3"   70000

echo ""
echo "=== CCIFPS Timing Complete ==="
echo ""
cat results/ccifps_timing.csv
