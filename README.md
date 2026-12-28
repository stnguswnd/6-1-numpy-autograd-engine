# NumPy로 구현한 자동미분과 신경망

Python 3.13 / NumPy 2.2.6으로 동적 계산 그래프, 역전파, 신경망 레이어와 옵티마이저를 구현합니다. 계산과 학습에 NumPy 및 표준 라이브러리만 사용합니다.

## 처음 실행

원격 저장소는 아직 설정하지 않았습니다. 로컬 저장소를 `git clone <이 저장소 경로> numpy-engine`으로 복제한 뒤 복제한 폴더에서 실행합니다.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe gradient_check.py
.venv/Scripts/python.exe train_xor.py --init he --epochs 100 --seed 42
.venv/Scripts/python.exe compare_init.py --epochs 100 --seed 42
.venv/Scripts/python.exe train_mnist.py --download --epochs 1 --seed 42
```

Linux/macOS는 위 `.venv/Scripts/python.exe`를 `.venv/bin/python`으로 바꿉니다. 실행 기준 경로는 항상 저장소 루트입니다. 원본 IDX는 Git에서 제외되므로 MNIST 명령의 `--download` 또는 문서화된 로컬 데이터 입력이 필요합니다.

## 구조와 사용

`core`는 Tensor와 계산 그래프를 관리합니다. `nn`은 이를 조합해 레이어와 손실을 만들고, `optim`은 leaf 파라미터를 그래프 밖에서 갱신합니다. 공유 노드는 위상 정렬에서 한 번 방문하지만 각 간선의 미분 기여는 모두 더합니다. 역전파 시작 시 중간 노드의 grad를 초기화하며 leaf에는 누적합니다. 새 미니배치 전에 `optimizer.zero_grad()`를 호출하세요.

```python
from core.tensor import Tensor
from nn.layers import Linear, ReLU, Sequential
from nn.losses import BCEWithLogits
from optim.adam import Adam

x = Tensor(3.0, requires_grad=True)
y = x * x + x
y.backward()
print(x.grad)  # 7.0

model = Sequential(Linear(2, 16, seed=42), ReLU(), Linear(16, 1, seed=43))
optimizer = Adam(model.parameters(), lr=0.03)
inputs = Tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
targets = Tensor([[0.], [1.], [1.], [0.]])
optimizer.zero_grad()
loss = BCEWithLogits()(model(inputs), targets)
loss.backward()
optimizer.step()
```

연쇄 법칙은 출력에서 받은 기울기에 각 연산의 국소 미분을 곱하는 과정입니다. 브로드캐스트된 축에는 기여가 여러 번 생기므로 원래 shape로 합산합니다. Softmax는 확률 사이의 결합까지 포함한 벡터-야코비안 곱을 사용합니다. BCE와 CE는 logits를 직접 받아 log-sum-exp 계열 안정식을 사용합니다.

## 검증과 결과

| 필수 조건 | 재현 명령 | 증빙 |
|---|---|---|
| 연산/4개 레이어/2개 손실/MLP 상대 오차 <1e-7 | `python gradient_check.py` | [수치 검증](reports/verification.log) |
| 공유 노드, broadcasting, Adam 2 step, IDX 오류 입력 | `python -m unittest discover -s tests -v` | tests/ |
| He XOR 100회 이내 기준 통과 | `python train_xor.py --init he --epochs 100 --seed 42` | reports/ |
| Zero 50회 손실 변화 ≤1e-10, 세 초기화 비교 | `python compare_init.py --epochs 100 --seed 42` | [실험](reports/experiment.md), [CSV](reports/loss.csv), [곡선](figures/init_loss.svg) |
| 공식 MNIST 60,000 Train / 10,000 Test 1 epoch | `python train_mnist.py --download --epochs 1 --seed 42` | [MNIST](reports/mnist.md) |

단위 테스트 [42개](reports/unittest.log)를 통과했습니다. float64 중앙차분 ε=1e-5로 63개 입력·파라미터의 714개 좌표를 비교해 최대 상대오차 6.2011e-11을 얻었습니다. [좌표별 원자료](reports/verification.json)에서 재계산할 수 있습니다.

시드 42에서 He는 8회, Random은 11회에 처음 기준을 충족했습니다. 100회 BCE는 각각 0.008412와 0.077532이고 정확도는 모두 100%였습니다. Zero는 50회까지 손실 변화 0, 은닉 기울기 0으로 멈췄습니다. [폭 8 비교](reports/width8/xor_he.json)는 `python train_xor.py --width 8 --out-dir reports/width8`로 재현합니다.

공식 MNIST 60,000장을 1 epoch 학습한 후 Test 9,455/10,000장(94.55%)을 맞혔습니다. 다운로드 대신 [원본 URL과 해시](reports/mnist.json)에 맞는 gzip 네 파일을 data/raw에 놓고 --download를 생략할 수 있습니다. 새 clone에서는 위 테스트와 미분 검사 후 `python train_mnist.py --download --limit-train 256 --limit-test 128 --out-dir local/smoke`로 경로만 빠르게 점검할 수 있습니다.

## 해석과 한계

Zero 초기화는 은닉 출력과 ReLU 미분이 0이고, XOR의 균형 라벨 때문에 출력 편향도 정지합니다. Random은 표준편차 1로 입력 폭이 넓어지면 분산이 커질 수 있습니다. He는 ReLU의 활성값 손실을 고려해 분산을 2/in으로 정합니다. XOR의 작은 신경망에서 관찰한 결과가 모든 깊이의 망에서 기울기 소실·폭주를 입증하는 것은 아닙니다. Xavier는 입출력 폭을 모두 반영합니다.

GPU, 합성곱, 체크포인트, 고차 미분은 지원하지 않습니다. Dropout/L2 및 추가 활성함수는 선택 확장으로 현재 제출 범위에 포함하지 않습니다. 원격 push와 외부 제출은 수행하지 않습니다. 개인 평가 연습 답안은 `local/EVALUATION.md`에 있으며 Git에서 제외합니다.
