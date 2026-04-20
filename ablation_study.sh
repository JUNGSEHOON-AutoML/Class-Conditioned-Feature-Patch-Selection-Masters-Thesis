#!/bin/bash
# =============================================================================
# Ablation Study Script — Reviewer 2, Concern 5 (R2-5) [FIXED]
#
# Configuration matrix:
#   A. Baseline PatchCore  : greedy_coreset (standard PatchCore, no τ-filter)
#   B. + Hybrid τ-filtering: cc_ifps --use_hybrid (τ-filter ON, single k-NN)
#   C. + Multi-scale k-NN  : greedy_coreset + multiscale_knn 1,3,9
#   D. Hybrid + Multi-scale: cc_ifps --use_hybrid + multiscale_knn 1,3,9
#   E. Full CCIFPS         : cc_ifps --use_hybrid + multiscale_knn 1,3,9 + density
#
# Key fix: Baseline uses 'greedy_coreset' sampler (= standard PatchCore),
#   NOT cc_ifps with τ=0.50 which breaks sequential filtering.
# =============================================================================
set -e
export PYTHONPATH=src
GPU_ID=0
RESULTS_DIR=results/ablation
mkdir -p "$RESULTS_DIR"

# Per-class Golden Config (τ and layers for CC-IFPS configs)
get_config() {
    CLASS=$1
    case "$CLASS" in
        bottle)   TAU=0.01; SMP=greedy; LAYERS="-le layer2 -le layer3" ;;
        capsule)  TAU=0.03; SMP=greedy; LAYERS="-le layer2 -le layer3" ;;
        carpet)   TAU=0.03; SMP=d2;     LAYERS="-le layer1 -le layer2 -le layer3" ;;
        grid)     TAU=0.02; SMP=d2;     LAYERS="-le layer1 -le layer2 -le layer3" ;;
        screw)    TAU=0.01; SMP=d2;     LAYERS="-le layer1 -le layer2 -le layer3" ;;
    esac
}

# ── Config A: Standard PatchCore baseline (greedy_coreset, no τ-filtering) ─
run_baseline() {
    CLASS=$1; get_config $CLASS
    LOG="Ablation_${CLASS}_A_baseline"
    echo ""; echo "=== $CLASS | A_baseline (greedy_coreset, no filter) ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID python bin/run_patchcore.py \
        --gpu $GPU_ID --seed 0 --log_group "$LOG" "$RESULTS_DIR" \
        patch_core -b wideresnet50 \
        $LAYERS $LAYERS \
        --pretrain_embed_dimension 1024 --target_embed_dimension 1024 \
        --anomaly_scorer_num_nn 1 --multiscale_knn 1 \
        --patchsize 3 --postprocess none \
        sampler greedy_coreset -p 0.01 \
        dataset --resize 256 --imagesize 224 -d $CLASS mvtec data
}

# ── Config B: + Hybrid τ-filtering only ────────────────────────────────────
run_hybrid() {
    CLASS=$1; get_config $CLASS
    LOG="Ablation_${CLASS}_B_hybrid"
    echo ""; echo "=== $CLASS | B_hybrid (cc_ifps + τ-filter, single k-NN) ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID python bin/run_patchcore.py \
        --gpu $GPU_ID --seed 0 --log_group "$LOG" "$RESULTS_DIR" \
        patch_core -b wideresnet50 \
        $LAYERS $LAYERS \
        --pretrain_embed_dimension 1024 --target_embed_dimension 1024 \
        --anomaly_scorer_num_nn 1 --multiscale_knn 1 \
        --patchsize 3 --postprocess none \
        sampler --sampling_type "$SMP" --tau "$TAU" \
            --max_memory_size 70000 --use_hybrid \
        cc_ifps \
        dataset --resize 256 --imagesize 224 -d $CLASS mvtec data
}

# ── Config C: + Multi-scale k-NN only (greedy_coreset + multi-knn) ─────────
run_multiscale() {
    CLASS=$1; get_config $CLASS
    LOG="Ablation_${CLASS}_C_multiscale"
    echo ""; echo "=== $CLASS | C_multiscale (greedy_coreset + multi-knn) ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID python bin/run_patchcore.py \
        --gpu $GPU_ID --seed 0 --log_group "$LOG" "$RESULTS_DIR" \
        patch_core -b wideresnet50 \
        $LAYERS $LAYERS \
        --pretrain_embed_dimension 1024 --target_embed_dimension 1024 \
        --anomaly_scorer_num_nn 1 --multiscale_knn 1,3,9 \
        --patchsize 3 --postprocess none \
        sampler greedy_coreset -p 0.01 \
        dataset --resize 256 --imagesize 224 -d $CLASS mvtec data
}

# ── Config D: Hybrid + Multi-scale (τ-filter + multi-knn) ──────────────────
run_hybrid_multi() {
    CLASS=$1; get_config $CLASS
    LOG="Ablation_${CLASS}_D_hybrid_multi"
    echo ""; echo "=== $CLASS | D_hybrid_multi (τ-filter + multi-knn) ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID python bin/run_patchcore.py \
        --gpu $GPU_ID --seed 0 --log_group "$LOG" "$RESULTS_DIR" \
        patch_core -b wideresnet50 \
        $LAYERS $LAYERS \
        --pretrain_embed_dimension 1024 --target_embed_dimension 1024 \
        --anomaly_scorer_num_nn 1 --multiscale_knn 1,3,9 \
        --patchsize 3 --postprocess none \
        sampler --sampling_type "$SMP" --tau "$TAU" \
            --max_memory_size 70000 --use_hybrid \
        cc_ifps \
        dataset --resize 256 --imagesize 224 -d $CLASS mvtec data
}

# ── Config E: Full CCIFPS (τ-filter + multi-knn + density) ─────────────────
run_full() {
    CLASS=$1; get_config $CLASS
    LOG="Ablation_${CLASS}_E_full_ccifps"
    echo ""; echo "=== $CLASS | E_full_ccifps (τ-filter + multi-knn + density) ==="
    CUDA_VISIBLE_DEVICES=$GPU_ID python bin/run_patchcore.py \
        --gpu $GPU_ID --seed 0 --log_group "$LOG" "$RESULTS_DIR" \
        patch_core -b wideresnet50 \
        $LAYERS $LAYERS \
        --pretrain_embed_dimension 1024 --target_embed_dimension 1024 \
        --anomaly_scorer_num_nn 1 --multiscale_knn 1,3,9 \
        --patchsize 3 --postprocess none \
        --use_density_weighted_scoring \
        sampler --sampling_type "$SMP" --tau "$TAU" \
            --max_memory_size 70000 --use_hybrid \
        cc_ifps \
        dataset --resize 256 --imagesize 224 -d $CLASS mvtec data
}

for CLASS in bottle capsule carpet grid screw; do
    echo ""
    echo "=========================================="
    echo " CLASS: $CLASS"
    echo "=========================================="
    run_baseline   $CLASS
    run_hybrid     $CLASS
    run_multiscale $CLASS
    run_hybrid_multi $CLASS
    run_full       $CLASS
done

echo ""
echo "All ablation experiments complete!"
echo "Results: $RESULTS_DIR"
echo ""
echo "Quick summary:"
python3 - << 'PYEOF'
import glob, csv, os

results_dir = "results/ablation/project"
configs = ["A_baseline", "B_hybrid", "C_multiscale", "D_hybrid_multi", "E_full_ccifps"]
classes = ["bottle", "capsule", "carpet", "grid", "screw"]

print(f"\n{'Class':10s}", end="")
for cfg in configs:
    print(f"  {cfg:18s}", end="")
print()
print("-" * 110)

means = {cfg: [] for cfg in configs}
for cls in classes:
    print(f"{cls:10s}", end="")
    for cfg in configs:
        pattern = f"{results_dir}/Ablation_{cls}_{cfg}_*/results.csv"
        files = sorted(glob.glob(pattern))
        if files:
            rows = list(csv.DictReader(open(files[-1])))
            ap = float(rows[-1].get("Full Pixel AP", 0)) if rows else 0
            means[cfg].append(ap)
            print(f"  {ap:18.4f}", end="")
        else:
            means[cfg].append(0)
            print(f"  {'N/A':18s}", end="")
    print()

print("-" * 110)
print(f"{'Mean':10s}", end="")
for cfg in configs:
    m = sum(means[cfg]) / max(len(means[cfg]), 1)
    print(f"  {m:18.4f}", end="")
print()
PYEOF
