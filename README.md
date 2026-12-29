# AI의 속 엔진(두뇌)을 내 손으로 직접 만들어보기

[평가항목별 상세 답변과 코드 연결](평가항목.md) · [검증 리포트](verification_report.md) · [실험 리포트](experiment_report.md)

NumPy로 신경망의 예측부터 기울기 계산, 가중치 갱신까지 직접 구현했습니다. 학습이 멈춘 원인을 찾기 위해 미분 계산과 가중치 초기화를 따로 검증했습니다.

**핵심 결과**　기울기 최대 상대 오차 6.20×10⁻¹¹ · XOR 8회 만에 전부 정답 · MNIST 정확도 94.55%

[구현 과정](#구현-과정) · [실행 방법](#실행-방법) · [실험 결과](#검증과-실험-결과) · [자주 묻는 질문](#자주-묻는-질문)

## 프로젝트 개요

> **미션 소개 원문**
> 미션의 학습 흐름은 「구현 → 검증 → 실험」의 3단계로 진행된다.

신경망은 예측이 틀린 정도를 **손실**로 나타냅니다. 각 가중치를 조금 바꿀 때 손실이 얼마나 변하는지 계산하면, 어느 방향으로 가중치를 조정해야 할지 알 수 있습니다. 이 변화율이 **기울기**입니다.

## 구현 과정

### XOR의 오답 하나가 바뀌기까지

[XOR 실험](compare_init.py)의 정답은 두 숫자가 같으면 0, 다르면 1입니다. 네 점을 직선 하나로 구분할 수 없어 중간층에 뉴런 16개를 넣고, 음수를 0으로 바꾸는 ReLU를 적용했습니다.

입력 `(1, 1)`의 정답은 **0**입니다. He 초기화로 시작한 모델의 예측을 따라가 보겠습니다.

| 학습 횟수 | 1일 확률 | 50% 기준 판정 |
|---|---:|---|
| 시작 전 | 71.10% | 1 · 오답 |
| 8회 | 45.53% | 0 · 정답 |
| 100회 | 0.78% | 0 · 정답 |

1. **순전파**에서 처음 정답에 준 확률은 28.90%입니다. 음의 자연로그를 취하면 손실은 약 1.24입니다. 네 입력의 손실을 평균한 값이 이진 교차 엔트로피(BCE)입니다.
2. **역전파**에서 `backward()`는 `Tensor`에 기록된 계산을 거꾸로 따라갑니다. 각 단계의 미분값을 곱해 각 가중치에 대한 손실의 기울기를 구합니다. 이 원리가 연쇄 법칙입니다.
3. **갱신** 단계에서 Adam은 지금까지의 기울기를 이용해 가중치마다 조정할 크기를 정합니다. 이 과정을 반복하면 같은 입력에 대한 예측도 달라집니다.

## 모듈 구조

| 모듈 | 역할 |
|---|---|
| [Tensor](core/tensor.py) · [AutoGrad](core/autograd.py) | 연산의 입력과 미분 함수를 저장하고 계산 순서를 거슬러 기울기를 전달합니다. |
| [레이어](nn/layers.py) · [손실](nn/losses.py) | Linear, ReLU, Sigmoid, Softmax를 조합합니다. 이진 분류에는 BCEWithLogits, 다중 분류에는 CrossEntropy를 씁니다. |
| [초기화](nn/init.py) | 편향은 0으로 두고 가중치의 시작값을 정합니다. |
| [SGD](optim/sgd.py) · [Adam](optim/adam.py) | SGD는 기울기에 학습률을 곱해 뺍니다. Adam은 기울기와 그 제곱의 이동평균도 활용합니다. |
| [MNIST](data/mnist.py) | 압축된 IDX에서 픽셀과 정답을 읽습니다. 28×28 이미지를 784개 값으로 펼쳐 255로 나누고 학습용만 섞습니다. |

### 역전파에서 주의할 점

- **공유된 값**은 경로마다 돌아온 기울기를 모두 더한 뒤 한 번만 역전파합니다. 편향 하나를 네 입력에 더하는 브로드캐스팅에서도 기울기 네 개를 합칩니다.
- **Softmax**에서는 점수 하나만 바꿔도 다른 확률까지 변합니다. 두 손실 함수는 큰 지수 계산에서 생기는 수치 오류를 줄이기 위해 확률로 바꾸기 전의 점수를 받습니다.
- **기울기 누적**은 중간 계산과 가중치에서 다르게 동작합니다. 중간값의 기울기는 매번 지우지만 가중치에는 누적되므로 새 묶음을 학습하기 전에 `optimizer.zero_grad()`를 호출합니다.

## 검증과 실험 결과

### 미분 계산은 얼마나 정확할까?

[기울기 검증](gradient_check.py)에서는 입력을 앞뒤로 조금씩 바꿔 얻은 변화율과 역전파 결과를 비교했습니다. 연산, 레이어, 손실 함수, 다층 신경망을 합쳐 63개 입력·파라미터의 **714개 좌표**를 검사했습니다.

| 레이어 | 최대 상대 오차 |
|---|---:|
| Linear | 1.3351e−11 |
| ReLU | 7.3024e−12 |
| Sigmoid | 3.1009e−11 |
| Softmax | 6.2011e−11 |

네 레이어 모두 원문의 두 표현 중 더 엄격한 **10⁻⁷ 미만**을 충족했습니다. 공유 노드, 브로드캐스팅, Adam의 두 차례 갱신, 잘못된 IDX 입력 등을 다룬 단위 테스트 [45개](reports/unittest.log)도 통과했습니다.

- [수치 검증](reports/verification.log)에서 float64와 ε=1e−5로 `n = (f(x+ε)−f(x−ε))/(2ε)`를 구했습니다.
- [좌표별 원자료](reports/verification.json)에서 역전파 값 a와 수치값 n의 상대 오차는 `‖a−n‖₂/max(1e−12, ‖a‖₂+‖n‖₂)`입니다.

### XOR 초기화 비교

시드 42와 Adam 학습률 0.03을 고정하고 네 점을 한꺼번에 학습했습니다. **100회 이내**에 정확도 95% 이상 또는 BCE 0.1 미만을 달성해야 합니다. 네 점으로 정확도 95%를 넘으려면 모두 맞혀야 합니다.

| 초기화 | 처음 4개 정답 | 처음 BCE < 0.1 |
|---|---:|---:|
| Zero | 미도달 | 미도달 |
| Random | 11회 | 93회 |
| He | 8회 | 60회 |

| 평균 손실 | 5회 | 50회 | 100회 |
|---|---:|---:|---:|
| Zero | 0.693147 | 0.693147 | 0.693147 |
| Random | 0.724842 | 0.366841 | 0.077532 |
| He | 0.679357 | 0.179457 | 0.008412 |

![XOR 100회 학습 중 세 초기화의 평균 이진 교차 엔트로피](figures/init_loss.svg)

He와 Random은 전부 맞힌 뒤에도 정답에 부여하는 확률이 높아져 손실이 줄었습니다. Zero는 50회까지 중간층 기울기와 손실 변화가 모두 0이었습니다. 손실 변화 기준은 10⁻¹⁰ 이하입니다.

[실행 기록](reports/xor_he.json) · [실험](reports/experiment.md) · [CSV](reports/loss.csv) · [곡선](figures/init_loss.svg)

### MNIST 분류

[MNIST 실험](train_mnist.py)에서는 손글씨 숫자 60,000장을 한 번 학습하고 시험 이미지 10,000장 중 **9,455장**을 맞혔습니다. 선택 성능 기준인 첫 학습 80%를 넘었습니다.

[MNIST](reports/mnist.md) 모델은 784개 입력을 중간층 128개와 출력 10개로 연결했습니다. He 초기화와 Adam 학습률 0.001을 사용했고 한 번에 128장씩 처리했습니다.

## 해석과 한계

깊은 신경망에서 기울기는 여러 층의 미분값을 거듭 곱해 전달됩니다. 한 경로에서 매번 0.5를 곱하면 열 층을 거친 뒤 처음의 약 0.001배만 남습니다(기울기 소실). 매번 2를 곱하면 1,024배로 커집니다(기울기 폭주). 초기화할 때 입력 수에 맞춰 가중치의 분산을 조절하는 이유입니다.

| 초기화 | 가중치 설정 |
|---|---|
| Zero | 모두 0 |
| Random | 표준편차 1 |
| He | ReLU를 고려한 표준편차 √(2/in) |
| Xavier | 입력과 출력 수를 반영한 표준편차 √(2/(in+out)) |

무작위 가중치는 평균 0인 정규분포에서 뽑습니다. `in`과 `out`은 각각 한 층의 입력 수와 출력 수입니다. XOR 실험은 작은 모델 하나의 결과라 깊은 모델에서도 같은 순서로 학습된다고 단정하기 어렵습니다.

GPU, 합성곱, 체크포인트, 고차 미분, Dropout, L2 규제는 지원하지 않습니다.

## 설치 방법

계산과 학습에는 NumPy와 Python 표준 라이브러리만 사용합니다. Python 3.10 이상을 권장하며 Windows의 Python 3.13.5와 NumPy 2.2.6에서 검증했습니다.

로컬 저장소를 `git clone <이 저장소 경로> numpy-engine`으로 복제한 뒤 복제한 폴더에서 실행합니다.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## 실행 방법

처음 네 명령은 별도 데이터가 필요 없습니다. 마지막 명령은 공식 MNIST gzip 4개를 `data/raw/`에 내려받습니다. 이미 있으면 해당 파일을 사용합니다.

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe gradient_check.py
.venv/Scripts/python.exe train_xor.py --init he --epochs 100 --seed 42
.venv/Scripts/python.exe compare_init.py --epochs 100 --seed 42
.venv/Scripts/python.exe train_mnist.py --download --epochs 1 --seed 42
```

Linux/macOS는 위 `.venv/Scripts/python.exe`를 `.venv/bin/python`으로 바꿉니다. 실행 기준 경로는 항상 저장소 루트입니다. 원본 IDX는 Git에서 제외되므로 MNIST 명령의 `--download` 또는 문서화된 로컬 데이터 입력이 필요합니다.

### 데이터와 추가 실험

- [원본 URL과 해시](reports/mnist.json)에 맞는 gzip 네 파일을 `data/raw/`에 두면 `--download`를 생략할 수 있습니다.
- 일부 데이터로 경로만 확인하려면 `python train_mnist.py --download --limit-train 256 --limit-test 128 --out-dir local/smoke`를 실행합니다.
- [폭 8 비교](reports/width8/xor_he.json)는 `python train_xor.py --width 8 --out-dir reports/width8`로 재현합니다.

## 사용 예시

먼저 간단한 식을 미분하고 같은 방식으로 XOR 모델의 가중치를 한 번 갱신합니다.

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

## 자주 묻는 질문

### 예시 코드에서 `x = 3`일 때 기울기가 왜 7인가요?

`x × x + x`의 곱셈에서 왼쪽과 오른쪽 입력이 모두 같은 `x`입니다. 각각 상대편 값인 3만큼 기여하고 마지막 덧셈에서 1이 더해집니다. 합계는 3 + 3 + 1 = 7입니다. 같은 입력으로 돌아오는 기울기를 덮어쓰면 이 답을 얻을 수 없습니다.

### 미분 검증을 통과했는데 왜 Zero는 학습하지 못했나요?

가중치가 모두 0이면 중간층 출력도 0이고, 이 구현은 ReLU의 0에서 기울기를 0으로 둡니다. 마지막 층의 편향은 움직일 수도 있지만 XOR에는 정답 0과 1이 두 개씩이라 오차가 서로 상쇄됩니다. 계산을 올바르게 해도 이 출발점에서는 갱신할 값이 없습니다.

### 8회에 이미 다 맞혔는데 손실은 왜 60회에야 0.1 아래로 내려갔나요?

8회째에 `(0, 1)`의 예측 확률은 약 50.009%였습니다. 정답을 간신히 맞혀도 정확도에는 1점으로 잡히지만 손실은 정답에 준 확률까지 반영합니다. 60회째 이 확률은 약 93.78%로 높아졌고 네 입력의 평균 손실은 0.09777이 됐습니다.

### 작은 XOR 실험 뒤에 손글씨 분류까지 한 이유는 무엇인가요?

XOR은 네 점으로 학습과 확인을 모두 합니다. MNIST는 학습에 사용하지 않은 숫자 이미지를 열 종류로 구분하므로 여러 묶음으로 학습하는 과정과 다중 분류 계산까지 함께 확인할 수 있습니다. 첫 학습 결과 94.55%는 이 데이터와 설정에서 측정한 값입니다.

## 미션 원문

<details>
<summary><strong>미션 소개</strong> · 과제 원문</summary>

딥러닝 모델의 학습 실패 원인은 대부분 보이지 않는 수학적 오류나 초기 설정의 미세한 차이에서 기인한다. 이 미션은 NumPy를 활용해 자동 미분(AutoGrad) 엔진을 구현하는 것에서 나아가, 기울기 검증(Gradient Checking)과 가중치 초기화(Initialization) 실험을 통해 견고한 학습 엔진을 구축하는 미션이다. 학습자는 역전파 수식을 코드로 구현하는 것에 그치지 않고, 수치 미분과의 비교를 통해 구현의 정확성을 증명해야 하며, 초기화 전략이 학습 수렴에 미치는 영향을 실험을 통해 파악한다. 이 과정을 통해 딥러닝 프레임워크의 내부 동작을 깊이 이해하고, 학습 실패 시 원인을 진단할 수 있는 역량을 갖추게 된다.

미션의 학습 흐름은 「구현 → 검증 → 실험」의 3단계로 진행된다. 먼저 Tensor와 AutoGrad 엔진을 구현한 뒤, Gradient Checking으로 역전파 로직의 무결성을 진단하고, 초기화 실험으로 학습 실패 원인을 재현-분석한다. 이 서사를 통해 학습자는 ‘왜 이 순서로 해야 하는지’를 체감하게 된다

</details>

<details>
<summary><strong>최종 결과물</strong> · 과제 원문</summary>

다음 내용이 모두 포함된 GitHub 레포지토리(Repository) URL을 제출한다.

- 미니 딥러닝 프레임워크 소스 코드 (tensor, autograd, layer, optimizer 모듈)
- 검증 리포트(Verification Report) : 수치 미분과 역전파 결과의 오차를 검증한 스크립트 실행 로그
- 실험 리포트(Experiment Report) : 초기화 방법(Zero vs Random vs He)에 따른 Loss 감소 비교 그래프 및 분석
- README.md : 프레임워크 구조 설명, 설치 및 실행 방법, 모듈별 사용 예시 포함
- 학습 검증 스크립트 : XOR 문제 해결 및 MNIST 분류 수행 코드

**미션 완료 자가 체크리스트**

- gradient_check.py 실행 시 모든 레이어의 오차가 1e-7 이하인가?
- Zero Init으로 학습 실패를 재현할 수 있는가?
- He Init으로 XOR 문제가 정상 동작하는가? (Loss < 0.1 또는 정확도 95% 이상)
- 초기화 비교 그래프가 figures/ 폴더에 있는가?
- README.md 에 설치 및 실행 방법이 명시되어 있는가?
- MNIST 분류 시 1 Epoch에서 정확도 80% 이상인가?

</details>

<details>
<summary><strong>과제 목표</strong> · 과제 원문</summary>

이 과제를 마친 후, 학습자는 아래를 스스로 설명할 수 있어야 한다.

- 계산 그래프(Computational Graph)의 동적 생성 및 순전파/역전파(Backpropagation) 원리를 설명할 수 있다.
- 수치 미분(Numerical Differentiation)을 활용하여 역전파 로직의 무결성을 검증하는 원리를 이해한다.
- 가중치 초기화(Initialization)가 기울기 소실(Vanishing Gradient) 및 폭주(Exploding Gradient)에 미치는 영향을 설명할 수 있다.
- 연쇄 법칙(Chain Rule)이 코드 레벨에서 어떻게 구현되는지 이해한다.
- 텐서의 브로드캐스팅(Broadcasting)이 기울기 계산에 미치는 영향을 설명할 수 있다

</details>

## 2026-12-29 재실행

Python 3.10.12 / NumPy 2.2.6에서 45개 테스트, 63개 기울기 검사, XOR 세 초기화 및 MNIST 전체 분할을 재실행했습니다. [실행 기록](reports/evaluation/execution.json)을 참고하세요. 시스템에 ensurepip가 없으면 `uv venv .venv --python python3`와 `uv pip install --python .venv/bin/python -r requirements.txt`로 격리 환경을 준비할 수 있습니다.
