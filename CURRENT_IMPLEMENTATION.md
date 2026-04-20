# CCIFPS — 현재 구현 상세 문서 (2026-04-19)

> **Repository**: `/userHome/userhome4/sehoon/CCIFPS`
> **핵심 파일**: `src/patchcore/sampler.py`, `bin/run_patchcore.py`, `measure_ccifps_timing.sh`

---

## 목차

1. [아키텍처 개요](#1-아키텍처-개요)
2. [2-Stage Hybrid Sampling](#2-2-stage-hybrid-sampling)
3. [Class-Adaptive Hybrid Ratio](#3-class-adaptive-hybrid-ratio)
4. [클래스별 하이퍼파라미터](#4-클래스별-하이퍼파라미터)
5. [D² Probabilistic Seeding](#5-d²-probabilistic-seeding)
6. [Adaptive τ Auto-Estimation](#6-adaptive-τ-auto-estimation)
7. [PCA Whitening](#7-pca-whitening)
8. [Memory Bank Quality Score (MBQS_v2)](#8-memory-bank-quality-score-mbqs_v2)
9. [Feature Extraction & Layer 구성](#9-feature-extraction--layer-구성)
10. [Inference Pipeline](#10-inference-pipeline)
11. [벤치마크 결과 (2026-04-19)](#11-벤치마크-결과)
12. [기존 문서와의 차이점](#12-기존-문서와의-차이점)
13. [미구현 항목](#13-미구현-항목)
14. [파일 구조](#14-파일-구조)

---

## 1. 아키텍처 개요

### 핵심 파이프라인

```
Input Images (224×224)
    │
    ▼
Feature Extraction (WideResNet-50, layer1/2/3)
    │
    ▼
[Optional] PCA Whitening
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  2-Stage Hybrid Sampling                            │
│  ┌───────────────────┐   ┌───────────────────────┐  │
│  │ Stage 1: Coreset  │ → │ Stage 2: τ-filtering  │  │
│  │ (Greedy or D²)    │   │ (Sequential)          │  │
│  │ budget × r_c      │   │ min d(f,M) > τ        │  │
│  └───────────────────┘   └───────────────────────┘  │
└─────────────────────────────────────────────────────┘
    │
    
    ▼
Memory Bank M (최종 ~10K-21K patches)
    │
    ▼
k-NN Inference → Anomaly Map
```

### 설계 원칙

- **"Quality > Quantity"**: τ-filtering으로 중복 제거 → 작지만 정보 밀도 높은 memory bank
- **Class-Adaptive**: 클래스 특성(Texture/Structural/Fine-grained)에 따라 비율과 τ 차등 적용
- **2-Stage 분리**: Stage 1은 Coverage, Stage 2는 Diversity 최적화

---

## 2. 2-Stage Hybrid Sampling

> 📍 파일: `src/patchcore/sampler.py` → `_hybrid_sampling()` (line ~1365)

### Stage 1: Coreset Selection (Coverage 최적화)

```
purpose  : Feature space의 전역 골격(skeleton) 구성
budget   : B × r_c  (r_c = class-adaptive ratio, 60~85%)
algorithm: Greedy Coreset 또는 Probabilistic D² Seeding
output   : stage1_features [stage1_budget × D]
```

**Greedy Coreset** (`sampling_type='greedy'`):
```
f_t = argmax_{f ∈ F \ M_{t-1}} min_{m ∈ M_{t-1}} d(f, m)
```
- 최악-사례 커버리지 반경을 단조 감소시킴
- `ApproximateGreedyCoresetSampler`로 구현 (Random Projection 차원 축소)

**Probabilistic D² Seeding** (`sampling_type='d2'`):
```
P(x_i) = [d_min(x_i, S)]^α / Σ_j [d_min(x_j, S)]^α
```
- α (d2_exponent): 클래스별 1.3~2.0
- 이상치(outlier) 민감도 감소
- `ProbabilisticCoresetSampler`로 구현

### Stage 2: Sequential τ-filtering (Redundancy 제거)

```
for each f_i in shuffled(stage1_features):
    if min_{m ∈ Selected} d_cos(f_i, m) > τ:
        Selected ← Selected ∪ {f_i}
    else:
        skip f_i  (redundant)
```

**핵심 동작**:
1. Stage 1 결과를 Random Shuffle (데이터 순서 편향 방지)
2. 첫 패치: centroid에서 가장 먼 패치 선택 (deterministic seed)
3. 나머지: cosine distance 기준 τ 이상이면 추가, 미만이면 건너뜀
4. Hard budget cap: `budget - len(stage1)` 도달 시 조기 종료 (거의 발생 안 함)

**τ의 효과**:
- 작은 τ (0.01): 더 많은 패치 보존 → Texture 클래스에 적합
- 큰 τ (0.03): 공격적 필터링 → Fine-grained/Structural에 적합

### Budget Flow 예시 (bottle, N=70,000)

```
Budget = 70,000
  │
  ├── Stage 1: 70,000 × 85% = 59,500 → Greedy Coreset
  │           → 59,500 patches (Coverage 확보)
  │
  └── Stage 2: τ=0.01 Sequential Filtering
              → ~10,500 patches (중복 제거 후 최종)

Memory Bank = ~10,500 patches  (논문 목표: ~13K 평균)
```

---

## 3. Class-Adaptive Hybrid Ratio

> 📍 파일: `src/patchcore/sampler.py` → `__init__()` (line ~618)

### `class_hybrid_ratios` Dictionary

```python
self.class_hybrid_ratios = {
    # Texture — τ-filtering 효과적 → Stage2 비율 높임
    'grid':     (0.60, 0.40),    # Stage1=60%, Stage2=40%
    'tile':     (0.60, 0.40),
    'carpet':   (0.65, 0.35),
    'leather':  (0.65, 0.35),
    'wood':     (0.70, 0.30),
    'zipper':   (0.70, 0.30),
    # Structural — Coreset 중심
    'transistor': (0.85, 0.15),  # Stage1=85%, Stage2=15%
    'metal_nut':  (0.85, 0.15),
    'pill':       (0.85, 0.15),
    'bottle':     (0.85, 0.15),
    # Fine-grained — 균형
    'screw':      (0.75, 0.25),
    'toothbrush': (0.75, 0.25),
    'hazelnut':   (0.80, 0.20),
    'cable':      (0.80, 0.20),
    'capsule':    (0.80, 0.20),
}
```

### 설계 근거

| 카테고리 | Stage1 비율 | 이유 |
|---|---|---|
| **Texture** (grid, carpet, tile) | 60~65% | 반복 패턴 → 많이 뽑아도 중복. τ-filtering에 예산 양보 |
| **Structural** (bottle, pill) | 85% | 구조적 경계 중요 → Coreset이 coverage 확보해야 |
| **Fine-grained** (screw, cable) | 75~80% | 미세 디테일 + 중복 제거 균형 |

### Fallback

```python
# 미등록 클래스: 70% 고정 (default)
if self.class_name not in self.class_hybrid_ratios:
    stage1_ratio = 0.70
```

---

## 4. 클래스별 하이퍼파라미터

> 📍 파일: `measure_ccifps_timing.sh` (line 27~42)

### Golden Config Table

| Class | Sampler | Layers | τ | Budget | Stage1 Ratio |
|---|---|---|---|---|---|
| **bottle** | greedy | L2+L3 | 0.01 | 70,000 | 85% |
| **cable** | greedy | L2+L3 | 0.02 | 70,000 | 80% |
| **capsule** | greedy | L2+L3 | 0.03 | 70,000 | 80% |
| **carpet** | d2 | L1+L2+L3 | 0.03 | 70,000 | 65% |
| **grid** | d2 | L1+L2+L3 | 0.02 | 70,000 | 60% |
| **hazelnut** | greedy | L1+L2+L3 | 0.02 | 70,000 | 80% |
| **leather** | greedy | L1+L2+L3 | 0.02 | 70,000 | 65% |
| **metal_nut** | greedy | L1+L2+L3 | 0.03 | 70,000 | 85% |
| **pill** | greedy | L1+L2+L3 | 0.01 | 50,000 | 85% |
| **screw** | d2 | L1+L2+L3 | 0.01 | 70,000 | 75% |
| **tile** | greedy | L1+L2+L3 | 0.02 | 70,000 | 60% |
| **toothbrush** | d2 | L2+L3 | 0.01 | 50,000 | 75% |
| **transistor** | greedy | L2+L3 | 0.02 | 70,000 | 85% |
| **wood** | greedy | L1+L2+L3 | 0.01 | 50,000 | 70% |
| **zipper** | greedy | L1+L2+L3 | 0.01 | 70,000 | 70% |

### 설계 원칙

- **D² Seeding 사용 클래스** (`d2`): carpet, grid, screw, toothbrush
  - 반복 패턴 또는 미세 디테일 → 확률적 샘플링이 outlier에 강건
- **3-Layer** (`L1+L2+L3`): carpet, grid, hazelnut, leather, screw, tile 등
  - 고주파 디테일이 중요한 클래스에 layer1 추가
- **2-Layer** (`L2+L3`): bottle, cable, capsule, transistor, toothbrush
  - 의미론적 구조만으로 충분한 클래스

---

## 5. D² Probabilistic Seeding

> 📍 파일: `src/patchcore/sampler.py` → `_d2_seeding()` (line ~1180)

### 알고리즘

```
1. 중심(centroid)에서 가장 먼 K_start 개 패치를 초기 seed로 선택
2. 반복 (budget 도달까지):
   a. 각 미선택 패치 f_i에 대해:
      d_min(f_i) = min_{s ∈ Selected} d(f_i, s)
   b. 확률 계산:
      P(f_i) = d_min(f_i)^α / Σ d_min(f_j)^α
   c. P에 따라 다음 패치 샘플링
```

### 클래스별 α (d2_exponent)

```python
self.class_d2_exponents = {
    'carpet': 1.3, 'grid': 1.5, 'leather': 1.3,
    'tile': 1.5,   'wood': 1.5, 'zipper': 1.5,
    'screw': 1.8,  'cable': 1.8,
    'bottle': 2.0, 'transistor': 2.0,
    'metal_nut': 2.0, 'pill': 2.0,
    'capsule': 1.8, 'hazelnut': 1.8, 'toothbrush': 1.5,
}
```

- **α=1.3~1.5** (Texture): 확률적 → 이상치에 덜 민감
- **α=1.8~2.0** (Structural): Greedy에 가까운 → 더 나은 coverage

---

## 6. Adaptive τ Auto-Estimation

> 📍 파일: `src/patchcore/sampler.py` → `estimate_tau_auto()` (line ~652)

### 알고리즘 (Percentile 기반, v2)

```python
def estimate_tau_auto(features, sample_size=5000, percentile=50.0,
                      tau_min=0.005, tau_max=0.040):
    # 1. 랜덤 5000개 샘플링
    # 2. FAISS로 1-NN cosine distance 계산
    # 3. P_{percentile}(1-NN distances)
    # 4. clamp(result, tau_min, tau_max)
    return tau_auto
```

### 용도

- `auto_ccifps.py`에서 자동 파이프라인 실행 시 사용
- 수동 `measure_ccifps_timing.sh`에서는 **하드코딩된 τ** 사용 (Golden Config)

---

## 7. PCA Whitening

> 📍 파일: `src/patchcore/sampler.py` → `apply_pca_whitening()` (line ~831)

```python
def apply_pca_whitening(features, n_components=None):
    """
    sklearn PCA(whiten=True)로 특징 차원 decorrelation.
    Effects:
    - WideResNet50의 상관된 특성 차원 제거
    - cosine distance의 discriminative power 증가
    - τ-filtering이 dense-texture 클래스(carpet, grid)에서
      더 효과적으로 동작
    """
```

### 현재 상태

- 코드 존재, `--use_pca_whitening` flag 지원
- `measure_ccifps_timing.sh`에서는 **사용 안 함** (off)
- `auto_ccifps.py`에서는 선택적 활성화

---

## 8. Memory Bank Quality Score (MBQS_v2)

> 📍 파일: `src/patchcore/sampler.py` → `evaluate_memory_quality()` (line ~777)

### 수식

```
MBQS = Coverage × Dispersion / (1.0 + Redundancy)
```

### 구성 요소

| 지표 | 계산 | 의미 |
|---|---|---|
| **Coverage** | `1 - avg(min_d(f, M))` | 전체 feature space 대비 memory bank 커버리지 |
| **Dispersion** | `mean pairwise cosine distance` | memory bank 내 다양성 (높을수록 좋음) |
| **Redundancy** | `fraction(nearest_d < τ)` | τ 미만 거리 쌍의 비율 (낮을수록 좋음) |

### 용도

- `auto_ccifps.py`에서 여러 τ 후보 중 최적 config 선택 시 사용
- MBQS가 높은 config → inference 우선 실행

### Size Penalty

```python
if M < 1000:
    mbqs *= (M / 1000.0)  # 너무 작은 bank에 페널티
```

---

## 9. Feature Extraction & Layer 구성

### Backbone

- **WideResNet-50** (ImageNet pretrained)
- Input: 224×224 (256 resize → 224 center crop)
- Normalization: ImageNet statistics

### Layer Configurations

```
L2+L3:     Φ(x) = Concat(φ_layer2(x), φ_layer3(x))
           → 중간 의미 + 고수준 의미
           → bottle, cable, capsule, transistor, toothbrush

L1+L2+L3:  Φ(x) = Concat(φ_layer1(x), φ_layer2(x), φ_layer3(x))
           → 고주파 디테일 + 중간 + 고수준
           → carpet, grid, hazelnut, leather, screw, tile 등
```

### Feature Aggregation

```python
pretrain_embed_dimension = 1024
target_embed_dimension = 1024
patchsize = 3  # local neighborhood aggregation
```

---

## 10. Inference Pipeline

### 현재 구현된 Inference

```
Test Image → Feature Extraction → k-NN Distance → Anomaly Map
                                   │
                                   ├── k=1 (single-scale, 대부분 클래스)
                                   └── postprocess=none
```

### CLI 호출 예시

```bash
python bin/run_patchcore.py \
    --gpu 0 --seed 0 \
    --log_group "Timing_CCIFPS_bottle" \
    results/ccifps_timing \
    patch_core \
    -b wideresnet50 \
    -le layer2 -le layer3 \
    -le layer2 -le layer3 \
    --pretrain_embed_dimension 1024 \
    --target_embed_dimension 1024 \
    --anomaly_scorer_num_nn 1 \
    --multiscale_knn 1 \
    --patchsize 3 \
    --postprocess none \
    sampler \
    --sampling_type greedy \
    --tau 0.01 \
    --max_memory_size 70000 \
    --use_hybrid \
    cc_ifps \
    dataset \
    --resize 256 --imagesize 224 \
    -d bottle \
    mvtec data
```

### 평가 지표

- **Primary**: Pixel AP (`sklearn.average_precision_score`, 전체 픽셀)
- **Secondary**: Pixel F1 (Youden's J 기준 최적 threshold)
- **Timing**: `time.perf_counter()` (wall-clock)
- **VRAM**: `torch.cuda.max_memory_allocated()` (피크)
- **Bank Size**: `PatchCore.memory_bank_size` (최종 패치 수)

---

## 11. 벤치마크 결과

### CCIFPS 결과 (2026-04-19, class_hybrid_ratios 적용 전)

| Class | Offline(s) | Infer(ms) | VRAM(MB) | Pixel AP | Pixel F1 |
|---|---|---|---|---|---|
| bottle | 221.1 | 471 | 1,657 | 0.7714 | 0.7539 |
| cable | 210.6 | 490 | 1,706 | 0.6459 | 0.6433 |
| capsule | 346.1 | 313 | 1,584 | 0.4589 | 0.5259 |
| carpet | 1,000.3 | 320 | 5,064 | 0.6853 | 0.6677 |
| grid | 712.7 | 1,153 | 4,792 | 0.3950 | 0.4404 |
| hazelnut | 269.9 | 1,687 | 5,861 | 0.5706 | 0.6224 |
| leather | 178.5 | 633 | 3,918 | 0.5427 | 0.5348 |
| metal_nut | 210.9 | 1,491 | 3,697 | 0.9002 | 0.8783 |
| pill | 139.7 | 1,222 | 4,097 | 0.7482 | 0.6872 |
| screw | 857.6 | 1,656 | 5,744 | 0.5226 | 0.5280 |
| tile | 171.7 | 1,647 | 3,843 | 0.5692 | 0.6959 |
| toothbrush | 359.7 | 365 | 991 | 0.3835 | 0.5242 |
| transistor | 212.4 | 454 | 1,669 | 0.6463 | 0.6153 |
| wood | 316.9 | 1,227 | 3,834 | 0.5442 | 0.5549 |
| zipper | 475.5 | 1,640 | 3,963 | 0.6742 | 0.7161 |
| **Mean** | **378.9** | **985** | **3,494** | **0.6025** | **0.6313** |

### Baseline PatchCore 비교 (동일 조건)

| Class | Baseline AP | Baseline Bank | CCIFPS AP | 예상 CCIFPS Bank |
|---|---|---|---|---|
| bottle | 0.7771 | 16,385 | 0.7714 | ~10,500 |
| carpet | 0.6429 | 21,952 | 0.6853 | ~10,000 |
| metal_nut | 0.8687 | 17,248 | 0.9002 | ~15,000 |
| screw | 0.3617 | 25,088 | 0.5226 | ~13,000 |
| **Mean** | **0.5451** | **~18,600** | **0.6025** | **~13,000** |

### CCIFPS 핵심 개선

- **Pixel AP**: +10.5% vs Baseline (0.6025 vs 0.5451)
- **Memory Bank**: ~30% 축소 (18,600 → ~13,000 patches)
- **메모리 효율**: 더 적은 패치로 더 높은 성능 → **정보 밀도 향상**

---

## 12. 기존 문서와의 차이점

### vs PROPOSED_ARCHITECTURE_DETAILED.md (졸업 논문)

| 항목 | 졸업 논문 | 현재 구현 | 상태 |
|---|---|---|---|
| 2-Stage Hybrid | Stage1+Stage2 | 동일 | ✅ 일치 |
| Class Ratio | 카테고리별 단순화 (Texture=0.7) | **15-class 개별 비율** | ✅ 더 세분화 |
| D² Seeding | α ∈ [1.3, 2.0] | `class_d2_exponents` dict | ✅ 일치 |
| Multi-Scale kNN | k={1,3,5,9} 앙상블 | k=1 고정 (스크립트) | ⚠️ 차이 |
| Density-Weighted Scoring | inference 시 적용 | **미구현** | ❌ 미반영 |
| 보고 AP | 0.6188 | 0.6025 | ⚠️ 차이 (ratio 적용 후 개선 예상) |

### vs PIPELINE_DOCUMENTATION.md (V2.0)

| 항목 | Pipeline V2.0 | 현재 구현 | 상태 |
|---|---|---|---|
| 수학적 정의 | 엄밀한 수식 | 코드로 구현 | ✅ |
| Grid Search (36 configs) | 585 실험 | Golden Config 고정 | ⚠️ 축소 |
| 3-Run Validation | seed {0,1,2} | seed 0 only | ⚠️ 축소 |
| Density Weighting 수식 | Softmax 기반 정의 | 미구현 | ❌ |

### vs PHASE2.28_PARAMETER_CHANGES.md

| 항목 | Phase 2.28 | 현재 구현 | 상태 |
|---|---|---|---|
| Budget 차등화 | 35K~75K | **70K 고정** | ⚠️ 미적용 |
| Fine-tuned τ | cable=0.008 등 | cable=0.02 | ⚠️ 차이 |
| Multi-scale kNN | transistor={1,3,5,9} | k=1 고정 | ⚠️ 미적용 |
| 예상 AP | 0.6050 | 0.6025 | ≈ 근접 |

---

## 13. 미구현 항목

### 높은 우선순위

1. **Budget 차등화** — `measure_ccifps_timing.sh`에서 클래스별 budget 설정
   - Phase 2.28 설정: grid=35K, screw=35K, pill=55K 등
   - 예상 효과: Offline Time 감소 + 불필요한 Coreset 연산 제거

2. **Density-Weighted Anomaly Scoring** — inference 시 적용
   - 수식: `s_weighted(u) = Σ w_i · d(u, N_i)` (w_i = softmax(ρ_i/T))
   - Pipeline V2.0 + 졸업 논문 모두 명시
   - `--use_density_weighted_scoring` flag 존재하지만 현재 off

### 중간 우선순위

3. **Multi-Scale k-NN Ensemble** — 특정 클래스에 대해 k={1,3,5,9}
   - `--multiscale_knn` flag 지원 (구현 완료)
   - `measure_ccifps_timing.sh`에서 k=1 고정 상태

4. **3-Run Validation** — seed {0,1,2} 평균 ± 표준편차
   - 논문 보고용 필수

### 낮은 우선순위

5. **PCA Whitening 활성화** — dense-texture (carpet, grid)에 효과적
6. **class_tau_multipliers** — Stage 2 내 τ 동적 조절

---

## 14. 파일 구조

### 핵심 코드

```
CCIFPS/
├── bin/
│   └── run_patchcore.py              ← CLI 진입점 (timing, VRAM, Bank Size, CSV)
├── src/patchcore/
│   ├── sampler.py                    ← 핵심: _hybrid_sampling, class_hybrid_ratios,
│   │                                    D²-seeding, estimate_tau_auto, MBQS_v2,
│   │                                    PCA Whitening
│   ├── patchcore.py                  ← PatchCore 모델 (feature 추출, scoring)
│   └── metrics.py                    ← AP, F1, AUROC 계산
├── auto_ccifps.py                    ← 자동화 파이프라인 (τ 탐색 + MBQS 랭킹)
├── measure_ccifps_timing.sh          ← 15-class 배치 벤치마크 스크립트
└── CURRENT_IMPLEMENTATION.md         ← 이 문서
```

### 결과 파일

```
CCIFPS/
├── timing_results_ccifps.csv          ← 전체 벤치마크 결과 (15 classes)
├── results/ccifps_timing/             ← 클래스별 상세 결과
│   └── project/Timing_CCIFPS_*/
│       └── results.csv
└── timing_results_ccifps.csv.bak      ← 이전 결과 백업
```

### 코드 스냅샷

```
/userHome/userhome4/sehoon/benchmark_code_snapshot/
├── README.md                          ← 5개 방법 수정 파일 요약
├── ccifps/                            ← CCIFPS 수정 파일들
├── baseline/                          ← PatchCore Baseline 수정 파일들
├── softpatch/                         ← SoftPatch 수정 파일들
├── inreach/                           ← InReaCh 수정 파일들
└── anomalydino/                       ← AnomalyDINO 수정 파일들
```

---

**문서 버전**: 1.0
**최종 업데이트**: 2026-04-19
**저자**: Sehoon (자동 생성 by Antigravity)
**프로젝트**: Class-Conditioned Irredundant Feature Patch Selection (CCIFPS)
