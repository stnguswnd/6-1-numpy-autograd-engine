# 초기화·학습 실험 리포트

2026-12-29에 같은 seed 42와 같은 XOR 입력으로 세 초기화를 직접 비교했습니다. 구조는 2→16→1, 활성화는 ReLU, 옵티마이저는 Adam(lr=0.03), 학습 횟수는 100회입니다.

| 초기화 | 100회 손실 | 정확도 | 최초 전부 정답 |
|---|---:|---:|---:|
| Zero | 0.6931471806 | 50% | 미도달 |
| Random | 0.0775320150 | 100% | 11회 |
| He | 0.0084123842 | 100% | 8회 |

![이번 실행으로 만든 비교 곡선](reports/evaluation/init_loss.svg)

Zero는 모든 은닉 기울기가 0이고, 0회에서 50회까지 손실 차이도 0입니다. He와 Random은 뉴런의 시작점을 서로 다르게 만들어 학습했습니다. He는 입력 개수와 ReLU에 맞춰 신호 크기도 조절합니다. 작은 XOR 한 문제의 결과를 모든 신경망으로 일반화하지 않습니다.

추가로 MNIST 공식 학습 60,000장과 시험 10,000장을 실행했습니다. 1 epoch 정확도는 **94.55%**, 학습 평균 손실은 **0.3558183390**입니다. MNIST 자체의 95% 기준에는 미달하지만 XOR의 손실<0.1 또는 정확도≥95% 선택 조건은 충족합니다. 첫 epoch 80%라는 저장소의 추가 기준도 충족합니다.

- [초기화 비교 코드](compare_init.py#L40) · [실제 결과](reports/evaluation/initialization.json)
- [XOR 학습 코드](train_xor.py#L16) · [He 결과](reports/evaluation/xor_he.json) · [Zero 결과](reports/evaluation/xor_zero.json)
- [MNIST 실제 데이터·측정값](reports/evaluation/mnist.json)
- [모든 실행 명령과 종료코드](reports/evaluation/execution.json)
- [문항별 상세 설명](평가항목.md)
