#!/usr/bin/env python3
"""
auto_ccifps.py — Automated CC-IFPS Pipeline
============================================
Automatically determines the optimal τ and sampler for a given MVTec AD class
without a full grid search (1,620 runs → ~8 runs).

Algorithm
---------
1. Extract WideResNet50 features for the target class (training split).
2. Estimate τ_auto via knee-point detection in the 1-NN distance distribution.
3. Build memory banks for 10 candidate configurations:
       {0.01, 0.02, τ_auto, τ_auto+0.005, 0.035} × {greedy, d2}
4. Score each bank with MBQS; select diverse top-3 (best greedy + best d2 + next best).
5. Run full PatchCore inference (Pixel AP) on those 3 configurations.
6. Select and report the winner.

Usage
-----
    cd /userHome/userhome4/sehoon/CCIFPS
    export PYTHONPATH=src
    python auto_ccifps.py --class_name capsule --dataset_path data

Optional flags
--------------
    --gpu_id        GPU index (default: 0)
    --results_path  Where to write per-config result CSVs (default: results/auto)
    --budget        Memory budget B (default: 70000)
    --layers        Feature layers: 'L2-3' or 'L1-2-3' (default: L1-2-3)
    --seed          Random seed (default: 1)
    --dry_run       Only run steps 1-4 (no actual inference, just MBQS ranking)
"""

import argparse
import gc
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("auto_ccifps")


# ── helpers ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Automated CC-IFPS Pipeline")
    p.add_argument("--class_name", required=True, help="MVTec AD class name")
    p.add_argument("--dataset_path", default="data", help="Path to MVTec AD root")
    p.add_argument("--results_path", default="results/auto", help="Output directory")
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--budget", type=int, default=70000, help="Memory budget B")
    p.add_argument(
        "--layers",
        default="auto",
        choices=["L2-3", "L1-2-3", "auto"],
        help="Feature layers to extract. 'auto' uses class-based lookup table (default).",
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="Only run MBQS ranking; skip actual inference",
    )
    return p.parse_args()


# ── Class-based layer selection table ─────────────────────────────────────────
# Based on Golden Config experiments:
#   L2-3  → better for classes with strong global structure (object anomalies)
#   L1-2-3 → better for texture-rich or fine-grained classes
LAYER_PER_CLASS = {
    'bottle':      'L2-3',
    'cable':       'L2-3',
    'capsule':     'L2-3',
    'toothbrush':  'L2-3',
    'transistor':  'L2-3',
    # All others → L1-2-3 (default)
}


def resolve_layers(class_name: str, layers_arg: str) -> str:
    """Resolve the actual layer string from --layers arg and class name."""
    if layers_arg == "auto":
        resolved = LAYER_PER_CLASS.get(class_name, "L1-2-3")
        LOGGER.info(f"[layers] auto-selected: {resolved} for class '{class_name}'")
        return resolved
    return layers_arg


def layers_to_args(layers: str):
    """Convert 'L1-2-3' → list of layer names used by run_patchcore.py."""
    mapping = {
        "L2-3":   ["layer2", "layer3"],
        "L1-2-3": ["layer1", "layer2", "layer3"],
    }
    return mapping[layers]


def extract_features(class_name: str, dataset_path: str, layers: list, device: torch.device):
    """
    Extract WideResNet50 features for the training split of `class_name`.

    Returns (features_np [N x D], feats_tensor [N x D]).
    """
    LOGGER.info(f"Extracting features for '{class_name}' …")

    # Lazy import to keep startup fast
    sys.path.insert(0, "src")
    import patchcore.backbones as backbones
    import patchcore.common as common
    import patchcore.patchcore as pc_module
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    backbone = backbones.load("wideresnet50")
    backbone.name = "wideresnet50"
    backbone = backbone.to(device)
    backbone.eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dir = os.path.join(dataset_path, class_name, "train")
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    dataset = datasets.ImageFolder(train_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4)

    feature_dims = []
    for layer in layers:
        # dummy forward to get feature dims
        dummy = torch.zeros(1, 3, 224, 224).to(device)
        with torch.no_grad():
            feat_agg = common.NetworkFeatureAggregator(backbone, layers, device)
            out = feat_agg(dummy)
            feature_dims = [out[l].shape[1] for l in layers]
            break

    # Build a minimal PatchCore just for embedding
    model = pc_module.PatchCore(device)
    # Match run_experiment.sh: 1024D pretrain and 1024D target
    pretrain_dim = 1024
    target_dim = 1024
    model.load(
        backbone=backbone,
        layers_to_extract_from=layers,
        device=device,
        input_shape=(3, 224, 224),
        pretrain_embed_dimension=pretrain_dim,
        target_embed_dimension=target_dim,
        patchsize=3,
        patchstride=1,
    )

    all_features = []
    with torch.no_grad():
        for imgs, _ in loader:
            feats = model._embed(imgs.to(device))
            all_features.append(np.array(feats))

    features_np = np.concatenate(all_features, axis=0)
    LOGGER.info(f"Extracted {len(features_np)} patches ({features_np.shape[1]}D)")

    # Clean up GPU memory before returning
    del model
    del backbone
    del loader
    torch.cuda.empty_cache()
    gc.collect()

    return features_np


def build_memory_and_mbqs(
    features_np: np.ndarray,
    tau: float,
    sampling_type: str,
    budget: int,
    device: torch.device,
    class_name: str,
):
    """Build a memory bank with given τ and sampler, return (bank_np, mbqs)."""
    sys.path.insert(0, "src")
    import patchcore.sampler as sampler_mod

    sampler = sampler_mod.ClassConditionedIrredundantSampler(
        device=device,
        tau=tau,
        max_memory_size=budget,
        use_d2_seeding=(sampling_type == "d2"),
        use_hybrid=True,
        sampling_type=sampling_type,
        class_name=class_name,
    )

    features_t = torch.from_numpy(features_np).float()
    bank_np, _ = sampler.run(features_np)
    bank_t = torch.from_numpy(bank_np).float()
    full_t = features_t

    mbqs = sampler.evaluate_memory_quality(memory=bank_t, full_features=full_t)
    
    del bank_t
    del full_t
    del sampler
    torch.cuda.empty_cache()

    return bank_np, mbqs


def run_inference_subprocess(
    class_name: str,
    dataset_path: str,
    results_path: str,
    tau: float,
    sampling_type: str,
    budget: int,
    layers: str,
    seed: int,
    gpu_id: int,
    run_label: str,
) -> float:
    """
    Run full PatchCore inference for a single configuration via subprocess.
    Returns the Full Pixel AP value, or 0.0 on failure.
    """
    log_name = f"Auto_{class_name}_Seed{seed}_{sampling_type}_tau{tau:.3f}_{layers}_mem{budget//1000}k_{run_label}"
    result_dir = os.path.join(results_path, log_name)
    result_csv = os.path.join(result_dir, "results.csv")

    if os.path.exists(results_path):
        ap = _parse_ap_from_csv(results_path, log_name)
        if ap > 0:
            LOGGER.info(f"Reusing existing result for: {log_name}")
            return ap

    # run_patchcore.py uses Click command chaining:
    # results_path [global opts] sampler NAME [sampler opts] patch_core [pc opts] dataset NAME data_path -d class
    layer_names = layers_to_args(layers)
    le_args = " ".join(f"-le {l}" for l in layer_names)
    # pretrain_embed_dimension must match the number of layers × per-layer dim after mean-pool
    # For wideresnet50: layer1=256, layer2=512, layer3=1024, concat via mean→1024
    # The code uses preprocessing="mean" which reduces each to pretrain_embed_dimension/N_layers
    # Use the default (1024) which works for L2-3; for L1-2-3 set 1024 (mean across 3)
    pretrain_dim = 1024

    cmd = (
        f"CUDA_VISIBLE_DEVICES={gpu_id} "
        f"PYTHONPATH=src "
        f"python bin/run_patchcore.py "
        f"--gpu {gpu_id} --seed {seed} "
        f"--log_group {log_name} "
        f"{results_path} "
        f"patch_core "
        f"-b wideresnet50 "
        f"{le_args} {le_args} "
        f"--pretrain_embed_dimension 1024 "
        f"--target_embed_dimension 1024 "
        f"--anomaly_scorer_num_nn 1 "
        f"--multiscale_knn 1 "
        f"--patchsize 3 "
        f"--postprocess none "
        f"sampler "
        f"--sampling_type {sampling_type} "
        f"--tau {tau:.4f} "
        f"--max_memory_size {budget} "
        f"--use_hybrid "
        f"cc_ifps "
        f"dataset "
        f"--resize 256 --imagesize 224 "
        f"-d {class_name} "
        f"mvtec {dataset_path}"
    )

    LOGGER.info(f"Running: {cmd}")
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    elapsed = time.time() - t0

    if result.returncode != 0:
        LOGGER.error(f"Subprocess failed (returncode={result.returncode}):\n{result.stderr[-2000:]}")
        return 0.0

    ap = _parse_ap_from_csv(results_path, log_name) if os.path.exists(results_path) else 0.0
    LOGGER.info(f"Config {run_label}: Pixel AP={ap:.4f} ({elapsed:.0f}s)")
    return ap


def _parse_ap_from_csv(results_path: str, log_name: str) -> float:
    """Find and parse the Full Pixel AP from any results.csv in the results_path tree matching log_name."""
    try:
        import glob
        import pandas as pd
        # Robust search: find results.csv inside any subdirectory named {log_name}
        pattern = os.path.join(results_path, "**", log_name, "**", "results.csv")
        csv_files = glob.glob(pattern, recursive=True)
        if not csv_files:
            return 0.0
        
        # Take the most recent one if multiple (lexicographical sort usually handles timestamps in filenames)
        csv_path = sorted(csv_files)[-1]
        df = pd.read_csv(csv_path)
        if "Full Pixel AP" in df.columns:
            return float(df["Full Pixel AP"].iloc[0])
    except Exception as e:
        LOGGER.warning(f"Could not parse AP for {log_name} in {results_path}: {e}")
    return 0.0


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    LOGGER.info(f"Device: {device}")
    LOGGER.info(f"Class: {args.class_name}  Budget: {args.budget}  Layers: {args.layers}")

    t_start = time.time()

    # ── Step 1: Extract features ─────────────────────────────────────────────
    actual_layers = resolve_layers(args.class_name, args.layers)
    layers = layers_to_args(actual_layers)
    LOGGER.info(f"Using layers: {actual_layers} → {layers}")
    try:
        features_np = extract_features(args.class_name, args.dataset_path, layers, device)
    except Exception as e:
        LOGGER.error(f"Feature extraction failed: {e}")
        sys.exit(1)

    # ── Step 2: Estimate τ_auto ───────────────────────────────────────────────
    sys.path.insert(0, "src")
    import patchcore.sampler as sampler_mod

    dummy_sampler = sampler_mod.ClassConditionedIrredundantSampler(
        device=device,
        tau=0.02,
        max_memory_size=args.budget,
        use_hybrid=True,
        class_name=args.class_name,
    )
    features_t = torch.from_numpy(features_np).float().to(device)
    tau_auto = dummy_sampler.estimate_tau_auto(features_t)
    LOGGER.info(f"τ_auto = {tau_auto:.4f}")

    # Step 2.1: Immediate cleanup of τ_auto estimation objects
    del dummy_sampler
    del features_t
    torch.cuda.empty_cache()
    gc.collect()

    # ── Step 3: Build candidate memory banks ─────────────────────────────────
    # Always include τ=0.01, 0.02, 0.03 (Golden Config hot-spots).
    # τ_auto and τ_auto+0.005 provide adaptive neighborhood coverage.
    # → 5 τ values × 2 samplers = max 10 configurations.
    tau_candidates = sorted(set([
        0.010,                                         # Golden Config 빈출 값
        0.020,                                         # Golden Config 빈출 값
        0.030,                                         # Golden Config 빈출 값 (5개 클래스)
        round(tau_auto, 4),                            # percentile 기반 추정값
        round(min(0.040, tau_auto + 0.005), 4),       # τ_auto 바로 위
    ]))
    LOGGER.info(f"τ candidates ({len(tau_candidates)}): {tau_candidates}")
    samplers = ["greedy", "d2"]
    configs = [(tau, stype) for tau in tau_candidates for stype in samplers]
    LOGGER.info(f"Testing {len(configs)} configurations: {configs}")

    mbqs_results = []
    for tau, stype in configs:
        LOGGER.info(f"  Building bank: τ={tau:.4f} sampler={stype}")
        bank_np, mbqs = build_memory_and_mbqs(
            features_np, tau, stype, args.budget, device, args.class_name
        )
        mbqs_results.append({
            "tau": tau,
            "sampling_type": stype,
            "bank_size": len(bank_np),
            "mbqs": mbqs,
        })
        LOGGER.info(f"  → bank_size={len(bank_np)}, MBQS={mbqs:.4f}")

        # Clean up per-config tensors
        del bank_np
        torch.cuda.empty_cache()

    # Filter out banks that are too small for reliable kNN scoring
    # (< 10% of budget → MBQS rewards coverage=1.0 on tiny banks unfairly)
    min_bank_size = max(1000, int(args.budget * 0.10))
    valid_results = [r for r in mbqs_results if r["bank_size"] >= min_bank_size]
    excluded = [r for r in mbqs_results if r["bank_size"] < min_bank_size]
    if excluded:
        LOGGER.info(
            f"[bank_filter] Excluded {len(excluded)} configs with bank_size < {min_bank_size}: "
            + ", ".join(f"τ={r['tau']:.3f}/{r['sampling_type']}(n={r['bank_size']})" for r in excluded)
        )
    # Fall back to all results if every config is too small
    if not valid_results:
        LOGGER.warning("[bank_filter] All configs below min_bank_size – using all.")
        valid_results = mbqs_results

    # Sort by MBQS descending
    valid_results.sort(key=lambda x: x["mbqs"], reverse=True)
    # Keep full list for JSON logging; use valid_results for inference selection
    mbqs_results.sort(key=lambda x: x["mbqs"], reverse=True)
    LOGGER.info("\n── MBQS Ranking ──────────────────────────────────────────")
    for rank, r in enumerate(mbqs_results, 1):
        flag = " [filtered]" if r["bank_size"] < min_bank_size else ""
        LOGGER.info(
            f"  #{rank}: τ={r['tau']:.4f} {r['sampling_type']:6s} "
            f"bank={r['bank_size']:6d} MBQS={r['mbqs']:.4f}{flag}"
        )
    LOGGER.info("─────────────────────────────────────────────────────────")

    if args.dry_run:
        LOGGER.info("[dry_run] Skipping actual inference. Done.")
        _print_summary(args, tau_auto, mbqs_results, None, time.time() - t_start)
        return

    # ── Step 4: Run inference on diverse top-5 configs ────────────────────────
    # Selection Strategy:
    # 1. Best greedy     (MBQS rank-1 greedy)
    # 2. 2nd-best greedy (MBQS rank-2 greedy)
    # 3. Best d2         (MBQS rank-1 d2)
    # 4. 2nd-best d2     (MBQS rank-2 d2)
    # 5. Next best overall not already selected
    selected_configs = []

    # greedy top-2
    greedy_candidates = [r for r in valid_results if r["sampling_type"] == "greedy"]
    for r in greedy_candidates[:2]:
        selected_configs.append(r)

    # d2 top-2
    d2_candidates = [r for r in valid_results if r["sampling_type"] == "d2"]
    for r in d2_candidates[:2]:
        selected_configs.append(r)

    # 5th: next best overall not already in list
    for r in valid_results:
        if r not in selected_configs:
            selected_configs.append(r)
            break

    # Deduplicate (preserve order) and limit to 5
    seen = set()
    unique_configs = []
    for r in selected_configs:
        key = (r["tau"], r["sampling_type"])
        if key not in seen:
            seen.add(key)
            unique_configs.append(r)
    inference_configs = unique_configs[:5]

    
    # ── Step 4.1: Final GPU Clean-up before subprocesses ─────────────────────
    # Subprocesses are independent; features_np is no longer needed.
    # Note: features_t was already deleted in Step 2.1 after tau estimation.
    del features_np
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Diagnostic: log actual GPU memory state before launching subprocesses
    import subprocess as _sp
    _gpu_check = _sp.run(
        ['nvidia-smi', '--query-gpu=memory.used,memory.free,memory.total',
         '--format=csv,noheader'],
        capture_output=True, text=True
    )
    LOGGER.info(f"[GPU] Before inference subprocesses: {_gpu_check.stdout.strip()}")

    os.makedirs(args.results_path, exist_ok=True)
    ap_results = []

    for rank, r in enumerate(inference_configs, 1):
        LOGGER.info(f"\nRunning inference for rank-{rank} config: τ={r['tau']:.4f} {r['sampling_type']} (MBQS={r['mbqs']:.4f})")
        ap = run_inference_subprocess(
            class_name=args.class_name,
            dataset_path=args.dataset_path,
            results_path=args.results_path,
            tau=r["tau"],
            sampling_type=r["sampling_type"],
            budget=args.budget,
            layers=actual_layers,
            seed=args.seed,
            gpu_id=args.gpu_id,
            run_label=f"rank{rank}",
        )
        ap_results.append({**r, "pixel_ap": ap})

    ap_results.sort(key=lambda x: x["pixel_ap"], reverse=True)
    best = ap_results[0]

    _print_summary(args, tau_auto, mbqs_results, best, time.time() - t_start, actual_layers)

    # Save result JSON
    out_json = os.path.join(args.results_path, f"auto_{args.class_name}.json")
    with open(out_json, "w") as f:
        json.dump({
            "class": args.class_name,
            "tau_auto": tau_auto,
            "all_mbqs": mbqs_results,
            "top3_ap": ap_results,
            "best": best,
        }, f, indent=2)
    LOGGER.info(f"Results saved to {out_json}")


def _print_summary(args, tau_auto, mbqs_results, best, elapsed, layers_used="?"):
    print("\n" + "=" * 65)
    print(f"  AUTO CC-IFPS RESULT  |  class: {args.class_name}")
    print("=" * 65)
    print(f"  τ_auto estimated   : {tau_auto:.4f}")
    print(f"  Budget             : {args.budget:,}")
    print(f"  Layers             : {layers_used}")
    print(f"  τ candidates tested: {[r['tau'] for r in mbqs_results]}")
    if best:
        print(f"\n  ★ Best configuration:")
        print(f"    τ            = {best['tau']:.4f}")
        print(f"    sampler      = {best['sampling_type']}")
        print(f"    bank size    = {best['bank_size']:,}")
        print(f"    MBQS         = {best['mbqs']:.4f}")
        print(f"    Pixel AP     = {best['pixel_ap']:.4f}")
    else:
        top1 = mbqs_results[0]
        print(f"\n  ★ Top MBQS config (dry_run, no AP measured):")
        print(f"    τ            = {top1['tau']:.4f}")
        print(f"    sampler      = {top1['sampling_type']}")
        print(f"    bank size    = {top1['bank_size']:,}")
        print(f"    MBQS         = {top1['mbqs']:.4f}")
    print(f"\n  Total elapsed: {elapsed:.0f}s")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
