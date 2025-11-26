# RaBitQ/Extended RaBitQ - Random Orthogonal Matrix Rotation 비용 분석

## 1. 개요

RaBitQ와 Extended RaBitQ는 벡터를 quantization하기 전에 **랜덤 직교 행렬(Random Orthogonal Matrix)**로 rotation을 적용합니다. 이 문서에서는 rotation 연산의 비용을 상세히 분석합니다.

## 2. Rotation이 필요한 이유

### 2.1 이론적 배경
- RaBitQ는 벡터를 {-1, +1}^D로 quantize하여 **부호(sign)**만 저장
- 원본 벡터의 각 차원이 **불균일한 분포**를 가질 경우, quantization 오차가 커짐
- **랜덤 직교 변환**을 적용하면:
  1. 벡터의 에너지가 모든 차원에 균등하게 분산됨
  2. Johnson-Lindenstrauss lemma에 의해 거리 보존 성질이 개선됨
  3. Quantization 후에도 내적/거리 추정의 정확도가 향상됨

### 2.2 구현 위치
- **파일**: `inc/index/Rotator.hpp`
- **클래스**: `Rotator`

## 3. 비용 분석

### 3.1 Rotation Matrix 생성 비용 (인덱싱 시점, 1회)

```cpp
explicit Rotator(uint32_t dim) : D(rd_up_to_multiple_of(dim, 64)) {
    FloatRowMat RAND(FloatRowMat::Random(D, D));      // Step 1
    Eigen::HouseholderQR<FloatRowMat> qr(RAND);       // Step 2
    FloatRowMat Q = qr.householderQ();                // Step 3
    this->P = Q.transpose();                          // Step 4
}
```

| 단계 | 연산 | 시간 복잡도 | 설명 |
|------|------|-------------|------|
| Step 1 | Random Matrix 생성 | O(D²) | D×D 랜덤 행렬 생성 |
| Step 2 | Householder QR 분해 | **O(D³)** | 가장 비싼 연산 |
| Step 3 | Q 행렬 추출 | O(D²) | QR에서 직교 행렬 Q 추출 |
| Step 4 | Transpose | O(1) | Eigen은 lazy evaluation |

**총 생성 복잡도**: **O(D³)**

#### 구체적 수치 예시 (D = 패딩된 차원)

| 원본 차원 | 패딩 차원 (D) | 행렬 크기 | QR 분해 FLOPs |
|-----------|---------------|-----------|---------------|
| 128 | 128 | 16,384 | ~4.2M |
| 768 | 768 | 589,824 | ~900M |
| 1536 | 1536 | 2,359,296 | ~7.2B |

> **Note**: 차원이 64의 배수가 아니면 가장 가까운 64의 배수로 패딩됨

### 3.2 벡터 Rotation 비용 (데이터/쿼리)

```cpp
void rotate(const FloatRowMat& A, FloatRowMat& RAND_A) const {
    RAND_A = A * P;  // Matrix multiplication
}
```

| 연산 | 시간 복잡도 | 설명 |
|------|-------------|------|
| 단일 벡터 (1×D) × (D×D) | **O(D²)** | Dense matrix-vector multiplication |
| N개 벡터 (N×D) × (D×D) | **O(N·D²)** | Batch matrix multiplication |

#### 구체적 수치 예시

| 차원 (D) | 단일 벡터 FLOPs | 1M 벡터 FLOPs | 메모리 대역폭 |
|----------|-----------------|---------------|---------------|
| 128 | 32,768 | 32.8B | ~256KB/vec |
| 768 | 1,179,648 | 1.18T | ~9MB/vec |
| 1536 | 4,718,592 | 4.72T | ~36MB/vec |

### 3.3 메모리 오버헤드

#### Rotation Matrix 저장
| 차원 (D) | 행렬 크기 (bytes) | 설명 |
|----------|-------------------|------|
| 128 | 64 KB | D × D × 4 bytes |
| 768 | 2.25 MB | |
| 1536 | 9 MB | |

#### 임시 메모리 (Rotation 수행 시)
- 입력 행렬: N × D × 4 bytes
- 출력 행렬: N × D × 4 bytes
- **총**: 2 × N × D × 4 bytes

## 4. 인덱싱 vs 쿼리 시점 비용

### 4.1 인덱싱 시점 (Offline, 1회)

```
IVF::construct()
  └─ DataQuantizer::data_transformation()
      ├─ rotator.rotate(X_pad, XP)     // 전체 데이터 rotation: O(N·D²)
      └─ rotator.rotate(C_pad, CP)     // 중심점 rotation: O(K·D²)
```

| 항목 | 복잡도 | 비고 |
|------|--------|------|
| Rotation Matrix 생성 | O(D³) | 1회 |
| 데이터 Rotation | O(N·D²) | N = 데이터 개수 |
| 중심점 Rotation | O(K·D²) | K = 클러스터 수 |
| **총 인덱싱 비용** | O(D³ + N·D²) | ≈ O(N·D²) when N >> D |

### 4.2 쿼리 시점 (Online, 매 쿼리)

```cpp
// test_search.cpp:90-92
rp.rotate(padded_query, rotated_query);
float rotate_time = stopw.getElapsedTimeMicro();
```

| 항목 | 복잡도 | 비고 |
|------|--------|------|
| 단일 쿼리 Rotation | O(D²) | 매 쿼리마다 필요 |
| Q개 쿼리 배치 | O(Q·D²) | 배치 처리 가능 |

#### 실제 측정 방식
코드에서 rotation 시간을 별도로 측정하여 QPS 계산에 포함:
```cpp
float qps = NQ / ((total_time + rotate_time) / 1e6);
```

## 5. 상대적 비용 분석

### 5.1 전체 쿼리 시간 대비 Rotation 비중

일반적인 ANNS 쿼리 파이프라인:
1. **Query Rotation**: O(D²)
2. **Centroid Distance Calculation**: O(K·D) (K = nprobe 후보)
3. **Cluster Search (RaBitQ scan)**: O(nprobe · cluster_size · D/64)

| 단계 | D=128 | D=768 | D=1536 |
|------|-------|-------|--------|
| Query Rotation | ~16K FLOPs | ~590K FLOPs | ~2.4M FLOPs |
| Centroid (K=100) | ~13K FLOPs | ~77K FLOPs | ~154K FLOPs |
| Cluster Scan (10K vecs) | ~20K ops | ~120K ops | ~240K ops |

> **결론**: 고차원(D > 512)에서는 **rotation이 쿼리 시간의 상당 부분**을 차지할 수 있음

### 5.2 최적화 가능성

#### 현재 구현의 특징
- Dense matrix multiplication 사용 (Eigen BLAS)
- 패딩으로 64의 배수 차원 → SIMD 최적화 가능

#### 잠재적 최적화 방안
1. **Structured Random Matrix**: O(D log D) 가능
   - Fast Hadamard Transform (FHT) + Diagonal scaling
   - 예: FALCONN, ScaNN에서 사용

2. **Approximate Rotation**:
   - Sparse random projection
   - Random feature hashing

3. **GPU 가속**:
   - cuBLAS로 배치 행렬 곱셈

## 6. 요약

| 항목 | 복잡도 | 실행 시점 | 비고 |
|------|--------|-----------|------|
| Rotation Matrix 생성 | O(D³) | 인덱싱 (1회) | Householder QR |
| 데이터 Rotation | O(N·D²) | 인덱싱 (1회) | N = 데이터 수 |
| 쿼리 Rotation | O(D²) | 검색 (매번) | **주요 온라인 비용** |
| 메모리 (행렬) | O(D²) | 상시 | D×D×4 bytes |

### 핵심 포인트
1. **인덱싱 시점**: Rotation은 전체 인덱싱 시간의 일부이며, 1회만 수행
2. **쿼리 시점**: 고차원에서 rotation이 무시할 수 없는 비용
3. **Trade-off**: Rotation 없이는 quantization 품질이 크게 저하됨
4. **최적화 여지**: Structured random matrix로 O(D²) → O(D log D) 가능
