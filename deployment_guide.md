# CliqueAI 다양성 마이너 배포 가이드

## 🎯 목표
- 기존 마이너와 완전히 다른 알고리즘 사용
- 최대 다양성 점수 획득
- 동일 코드 페널티 회피

## 🛠️ 설치

```bash
cd yujin

# 기본 의존성
pip install -r requirements.txt

# 고성능 솔버 (기존)
pip install -r requirements_solver.txt

# 새로운 다양성 마이너들
pip install -r requirements_diverse_miners.txt
```

## 🚀 마이너 실행 명령어

### 마이너 2번: 메타휴리스틱 (유전 알고리즘)
```bash
python -m CliqueAI.miner_metaheuristic \
    --wallet.name <your-coldkey> \
    --wallet.hotkey <your-hotkey-2> \
    --subtensor.network finney \
    --netuid 83 \
    --logging.info \
    --axon.ip <your-ip> \
    --axon.port <port-2>
```

### 마이너 3번: 확률적 (몬테카를로)
```bash
python -m CliqueAI.miner_probabilistic \
    --wallet.name <your-coldkey> \
    --wallet.hotkey <your-hotkey-3> \
    --subtensor.network finney \
    --netuid 83 \
    --logging.info \
    --axon.ip <your-ip> \
    --axon.port <port-3>
```

### 마이너 4번: 네트워크 분석 (게임이론)
```bash
python -m CliqueAI.miner_network_analysis \
    --wallet.name <your-coldkey> \
    --wallet.hotkey <your-hotkey-4> \
    --subtensor.network finney \
    --netuid 83 \
    --logging.info \
    --axon.ip <your-ip> \
    --axon.port <port-4>
```

## 🧪 테스트

```bash
# 모든 마이너 알고리즘 테스트
python test_diverse_miners.py
```

## 📊 알고리즘 다양성 검증

각 마이너는 **완전히 다른 접근법**을 사용합니다:

| 마이너 | 기본 알고리즘 | 핵심 전략 | 다양성 점수 |
|-------|-------------|----------|-----------|
| 기존 | Bron-Kerbosch | 정확한 탐색 | ⭐⭐⭐ |
| 메타휴리스틱 | 유전/시뮬어닐링 | 진화적 최적화 | ⭐⭐⭐⭐⭐ |
| 확률적 | 몬테카를로 | 통계적 샘플링 | ⭐⭐⭐⭐⭐ |
| 네트워크 분석 | 중심성/게임이론 | 구조적 분석 | ⭐⭐⭐⭐⭐ |

## 🎉 예상 결과

- **유사성 페널티 완전 회피** ✅
- **다양성 점수 최대화** ✅  
- **각기 다른 최적해 발견** ✅
- **네트워크 전체 성능 향상** ✅

## 🔧 문제 해결

### 1. ImportError가 발생하는 경우
```bash
pip install numpy scipy scikit-learn numba
```

### 2. 성능이 느린 경우
- Numba 컴파일이 처음에 시간이 걸림 (정상)
- 두 번째 실행부터 빨라짐

### 3. 메모리 부족
```python
# 타임아웃을 줄여서 메모리 사용량 감소
timeout = 20.0  # 기본값: 30.0
```

## 📈 모니터링

각 마이너는 상세한 로그를 제공합니다:
- 사용된 알고리즘 종류
- 성능 통계
- 다양성 메트릭
- 솔루션 품질 지표

## 🏆 성공 지표

다음이 표시되면 성공:
```
✅ Metaheuristic solver (genetic_algorithm) found clique of size X
✅ Probabilistic solver (monte_carlo_sampling) found clique of size Y  
✅ Network analysis solver (centrality_analysis) found clique of size Z
```

각각 다른 알고리즘명이 표시되어야 합니다!
