# 기울기 검증 리포트

2026-12-29, Python 3.10.12 / NumPy 2.2.6 / float64 / seed 42로 직접 실행했습니다.

```bash
.venv/bin/python gradient_check.py --output reports/evaluation/verification.log
.venv/bin/python -m unittest discover -s tests -v
```

63개 입력·파라미터 검사, 714개 숫자 좌표가 모두 통과했습니다. 최대 상대 오차는 **6.201077627399e-11**, 기준은 **1e-7 미만**입니다. 단위 테스트는 **45/45 통과**했습니다.

검증은 ε=1e-5로 앞뒤 값을 바꾸어 구한 중앙차분과 역전파를 비교합니다. 두 벡터의 차이 크기를 두 벡터 크기의 합으로 나누며, 분모가 0에 너무 가까워지면 1e-12로 제한합니다. 수치 미분은 근사이므로 부동소수점 오차와 ReLU의 미분 불가능한 점을 고려해야 합니다.

- [검증 구현](gradient_check.py#L33)
- [전체 실행 로그](reports/evaluation/verification.log)
- [좌표별 실제 값](reports/evaluation/verification.json)
- [단위 테스트 로그](reports/evaluation/tests.log)
- [비전공자용 문항별 설명](평가항목.md)

이 결과는 고정된 검증 입력에서의 구현 확인이며 모든 입력에 대한 수학적 증명은 아닙니다.
