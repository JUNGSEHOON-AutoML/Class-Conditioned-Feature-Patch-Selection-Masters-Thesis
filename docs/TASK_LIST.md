문제점: k-means++ 논문의 정체성이 약해진 이유
Arthur & Vassilvitskii 2007 원본 논문의 핵심은 "D² 가중 확률 샘플링" 입니다:
원본 k-means++:
  P(x를 center로 선택) = D(x)² / Σ D(x')²
  → 확률적이지만 먼 점이 선택될 가능성이 높음
현재 세훈님 코드:
python# sampler.py:1557 (_d2_seeding)
sampled_idx = torch.argmax(d2_weights).item()  ← 확률 샘플링이 아닌 결정적 argmax
주석에도 솔직하게 적혀 있습니다: "Deterministic selection: always pick the patch with maximum D². This reduces variance and improves reproducibility"
즉 재현성을 위해 k-means++의 확률성을 포기한 상태입니다. 이는 Greedy Coreset과 본질적으로 동일해집니다.

개선 방향: 3단계 통합 전략
전략 1: Class-Conditioned k-means++ Seeding (가장 권장)
현재 _d2_seeding을 수정해서 클래스별로 확률성을 조절합니다.
pythondef _d2_seeding_kmeanspp(self, features, budget, class_name=None):
    """
    True k-means++ with class-conditional randomness.
    
    - Texture (carpet, grid, tile): 확률 샘플링 강하게 (exp=2.0, 완전 랜덤)
    - Structural (bottle, cable): 중간 (exp=1.7, 하이브리드)
    - Fine-grained (screw, capsule): argmax (결정적, 노이즈 회피)
    """
    # ... normalize + first_idx selection (기존과 동일) ...
    
    # Class-conditional 확률성 스케줄링
    class_randomness = {
        'carpet': 1.0, 'grid': 1.0, 'tile': 1.0,      # 완전 확률
        'leather': 0.7, 'wood': 0.7,                  # 강한 확률
        'bottle': 0.5, 'cable': 0.5, 'zipper': 0.5,   # 중간
        'capsule': 0.2, 'screw': 0.1, 'hazelnut': 0.1 # argmax 경향
    }
    randomness = class_randomness.get(class_name, 0.5)
    
    for _ in range(budget - 1):
        # ... min_distances, d2_weights 계산 (기존과 동일) ...
        
        if np.random.rand() < randomness:
            # 확률 샘플링 (진짜 k-means++)
            probs = d2_weights / d2_weights.sum()
            sampled_idx = torch.multinomial(probs, 1).item()
        else:
            # argmax (결정적)
            sampled_idx = torch.argmax(d2_weights).item()
근거: 텍스처 클래스는 패치 분포가 고르므로 확률성이 다양성 향상에 도움. 객체 클래스는 노이즈 패치가 있어서 argmax가 더 안전.

전략 2: 2단계 구조를 "k-means++ seeding + Lloyd 수렴"으로 재구성
현재 Hybrid는 Coreset → τ-filter인데, 이를 원본 k-means++의 2-phase로 바꿉니다:
Phase 1 (Seeding): k-means++ D² 샘플링으로 k개 centroid 선정
                   (k = budget × 0.3)
Phase 2 (Lloyd):   각 centroid에 가까운 점들을 그룹화하고,
                   각 그룹에서 τ-비중복 조건을 만족하는 대표 선택
이렇게 하면 클래스 조건부 필터링이 k-means의 클러스터 구조 위에 올라가므로 이론적 연결성이 명확해집니다.
pythondef _kmeanspp_conditioned_filtering(self, features, budget, tau, class_name):
    # Phase 1: k-means++ seeding (k = budget // 3)
    k = budget // 3
    centroids_idx = self._d2_seeding_kmeanspp(features, k, class_name)
    
    # Phase 2: 각 centroid에 할당된 점들을 Voronoi로 분할
    features_norm = F.normalize(features, p=2, dim=1)
    centroids_norm = features_norm[centroids_idx]
    
    # 각 patch를 가장 가까운 centroid에 배정
    cos_sim = torch.mm(features_norm, centroids_norm.T)
    cluster_assignment = torch.argmax(cos_sim, dim=1)  # [N]
    
    # Phase 3: 각 cluster 내에서 τ-비중복 필터링
    selected = []
    for c in range(k):
        cluster_mask = cluster_assignment == c
        cluster_features = features_norm[cluster_mask]
        
        # 이 클러스터 내에서 Algorithm 1 적용
        cluster_selected = self._irredundant_filtering_sequential(cluster_features)
        selected.extend(cluster_selected)
    
    return selected
수학적 의미: k-means++의 O(log k) 근사 보장 + Algorithm 1의 τ-분리 보장 = 클러스터 구조 위에 정의된 최소 거리 메모리 뱅크

전략 3: "Class-Adaptive Softmax Temperature"로 k-means++ 확률 제어
원본 k-means++의 P(i) ∝ D²(i)를 **온도(temperature)**로 일반화:
P(i) ∝ exp(β · log(D(i) + ε))
     = D(i)^β

β가 클래스별로 다르면:
  β → 0   : 거의 uniform (완전 랜덤)
  β = 2   : 원본 k-means++
  β → ∞   : argmax (현재 구현)
이는 이미 class_d2_exponents에서 부분 구현되어 있습니다:
pythonself.class_d2_exponents = {
    'grid': 1.6,      # 약한 D² → 확률성 증가
    'carpet': 1.7,
    'screw': 1.4,     # 약한 D² → outlier에 덜 민감
    'leather': 1.5,
    'transistor': 2.0, 'metal_nut': 2.0, 'pill': 2.0, 'bottle': 2.0
}
개선안: _d2_seeding에서도 이 exponent를 사용하고, argmax를 확률 샘플링으로 전환합니다.

가장 실용적인 통합 방안
3가지 중 전략 1을 먼저 적용하시길 권합니다. 이유:

코드 변경 최소: _d2_seeding 함수만 수정
기존 실험과 호환: 기존 하이퍼파라미터 유지
논문 차별화: "Class-Conditional Randomness Scheduling"이라는 새로운 기여점 추가 가능


sampler.py의 _d2_seeding 함수를 k-means++ 통합 버전으로 수정해줘.

현재 문제:
- line 1557: torch.argmax(d2_weights) - 결정적 argmax는 k-means++의 
  확률성을 잃음. Greedy Coreset과 본질적으로 동일해짐.

수정 요구사항:
1. class_name 파라미터를 받도록 함수 시그니처 확장
2. class_randomness 딕셔너리 추가:
   - texture (carpet, grid, tile): 1.0 (완전 확률)
   - structural (bottle, cable, zipper): 0.5
   - fine-grained (screw, capsule, hazelnut): 0.1
3. argmax를 확률 샘플링과 혼합:
   if np.random.rand() < randomness:
       probs = d2_weights / d2_weights.sum()
       sampled_idx = torch.multinomial(probs, 1).item()
   else:
       sampled_idx = torch.argmax(d2_weights).item()
4. class_d2_exponents를 활용하여 D^β_c 가중치 적용
5. 기존 함수와의 하위 호환성 유지 (class_name=None이면 기존 동작)

_hybrid_sampling에서도 이 새 시그니처에 맞게 호출부 수정.

수정 후 capsule과 carpet에서 AP 비교를 위한 ablation 실험 명령을 
주석으로 함수 docstring에 추가해줘.