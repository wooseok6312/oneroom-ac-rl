# 자취방 원룸 전기세 누진세 방어형 스마트 에어컨 제어 (PPO)

서강대학교 강화학습 프로젝트 제출용 리포지토리입니다.  
실외 온도 변화, 단열 열손실, 주택용 전력 누진세(3단계 계단식 요금제) 환경에서 **실내 쾌적도(25°C) 유지와 월간 전기요금 절감을 동시에 달성**하는 강화학습 에이전트(PPO)를 구현했습니다.

## 1. 디렉토리 구조
```text
├── env_ac.py          # Gymnasium 기반 커스텀 원룸 열역학·누진세 환경
├── train_ppo.py       # PPO 학습 스크립트 (다중 시드, Entropy/KL/Clip/Value Loss 로깅)
├── evaluate.py        # Random Policy, Rule-based 비교 및 95% Bootstrap 신뢰구간 산출
├── requirements.txt   # 실행 의존성 패키지
└── models/            # 학습된 모델 가중치 (.pt) 다운로드 링크 안내
```

## 2. 실행 방법 (How to Run)
```bash
# 1. 패키지 설치
pip install -r requirements.txt

# 2. 개선된 보상 함수(Potential-based Shaping)로 5개 시드 PPO 학습
python train_ppo.py --mode shaped --seeds 5 --episodes 150

# 3. Specification Gaming 비교 실험 (Naive 보상 함수)
python train_ppo.py --mode naive --seeds 5 --episodes 150

# 4. Random Policy 및 Rule-based(Bang-Bang) 베이스라인 평가 및 95% CI 계산
python evaluate.py
```

## 3. 학습된 모델 (Pre-trained Weights)
- 학습 완료된 모델 파일(`ppo_ac_shaped_seed0.pt` ~ `seed4.pt`)은 본 리포지토리의 `releases/` 또는 아래 링크에서 확인할 수 있습니다.
  - Model Link: `https://github.com/<wooseok6312>/oneroom-ac-rl/releases/tag/v1.0`
