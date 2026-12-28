"""Exhaustive float64 central differences; no framework or reference autodiff."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from typing import Callable

import numpy as np

from core.tensor import Tensor
from nn.layers import Linear, ReLU, Sigmoid, Softmax
from nn.losses import BCEWithLogits, CrossEntropy


@dataclass
class Case:
    name: str
    fn: Callable
    values: list[np.ndarray]
    names: list[str]


def relative_error(analytical, numerical):
    a, n = np.asarray(analytical), np.asarray(numerical)
    denominator = max(1e-12, float(np.linalg.norm(a)) + float(np.linalg.norm(n)))
    return float(np.linalg.norm(a - n)) / denominator


def check_case(case: Case, epsilon=1e-5, tolerance=1e-7):
    """Rebuild the entire graph for *every* plus/minus evaluation and restore inputs."""
    originals = [np.array(v, dtype=np.float64, copy=True) for v in case.values]
    tensors = [Tensor(v.copy(), requires_grad=True) for v in originals]
    output = case.fn(*tensors)
    seed = np.linspace(-0.73, 1.19, output.data.size).reshape(output.shape)
    if output.data.size == 1:
        seed = np.ones(output.shape, dtype=np.float64)
    output.backward(seed)
    analytical = [np.asarray(t.grad).copy() for t in tensors]
    records = []
    for arg, (base, a) in enumerate(zip(originals, analytical)):
        numerical = np.zeros_like(base)
        work = [v.copy() for v in originals]
        for index in np.ndindex(base.shape):
            original = float(work[arg][index])
            try:
                work[arg][index] = original + epsilon
                plus = case.fn(*[Tensor(v.copy()) for v in work])
                fp = float(np.sum(plus.data * seed))
                work[arg][index] = original - epsilon
                minus = case.fn(*[Tensor(v.copy()) for v in work])
                fm = float(np.sum(minus.data * seed))
                numerical[index] = (fp - fm) / (2 * epsilon)
            finally:
                work[arg][index] = original
        if not all(np.array_equal(v, w) for v, w in zip(work, originals)):
            raise AssertionError("Perturbed input was not restored")
        rel = relative_error(a, numerical)
        absolute = np.abs(a - numerical)
        max_index = np.unravel_index(np.argmax(absolute), absolute.shape)
        finite = bool(np.isfinite(a).all() and np.isfinite(numerical).all())
        passed = finite and rel < tolerance
        records.append({
            "case": case.name, "input": case.names[arg], "shape": list(base.shape),
            "coordinates": int(base.size), "relative_error": rel,
            "max_absolute_error": float(np.max(absolute)),
            "worst_coordinate": [int(i) for i in max_index],
            "analytical": a.tolist(), "numerical": numerical.tolist(),
            "status": "PASS" if passed else "FAIL",
            # Retain every coordinate on failure, including cancellation-sensitive zeros.
            "failure_coordinates": [] if passed else [
                {"index": list(index), "analytical": float(a[index]),
                 "numerical": float(numerical[index]), "absolute_error": float(absolute[index])}
                for index in np.ndindex(base.shape)
            ],
        })
    return records


def build_cases():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 4))
    y = rng.normal(size=(3, 4)) + 2.5
    b = np.array([0.3, -0.7, 0.8, 1.2])
    cases = []

    def add(name, fn, *values, names=None):
        cases.append(Case(name, fn, [np.asarray(v, dtype=np.float64) for v in values],
                          names or [f"input_{i}" for i in range(len(values))]))

    for name, fn in [
        ("add", lambda a, z: a + z), ("subtract", lambda a, z: a - z),
        ("multiply", lambda a, z: a * z), ("divide", lambda a, z: a / z),
    ]:
        add(name, fn, x, y)
    add("reverse_add", lambda a: 2.7 + a, x)
    add("reverse_subtract", lambda a: 2.7 - a, x)
    add("reverse_multiply", lambda a: 2.7 * a, x)
    add("reverse_divide", lambda a: 2.7 / a, y)
    add("negation", lambda a: -a, x)
    add("broadcast_bias_3x4_plus_4", lambda a, z: a + z, x, b, names=["X", "b"])
    add("broadcast_leading_and_singleton", lambda a, z: a * z,
        rng.normal(size=(2, 3, 4)), rng.normal(size=(1, 4)))
    add("broadcast_scalar", lambda a, z: a / z, x, np.array(2.1))
    add("sum_all", lambda a: a.sum(), x)
    add("sum_axis", lambda a: a.sum(axis=0), x)
    add("sum_tuple_keepdims", lambda a: a.sum(axis=(0, 2), keepdims=True), rng.normal(size=(2, 3, 4)))
    add("mean_all", lambda a: a.mean(), x)
    add("mean_negative_axis", lambda a: a.mean(axis=-1), x)
    add("mean_tuple", lambda a: a.mean(axis=(0, 2)), rng.normal(size=(2, 3, 4)))
    add("reshape", lambda a: a.reshape((2, 6)), x)
    add("transpose", lambda a: a.transpose((2, 0, 1)), rng.normal(size=(2, 3, 4)))
    add("transpose_default", lambda a: a.transpose(), x)
    add("duplicate_edges_xx_plus_x", lambda a: a * a + a, np.array(3.0))
    add("shared_intermediate", lambda a: (a * a) + (a * a), x)
    def shared_node(a):
        u = a * a
        return u + u
    add("shared_node", shared_node, x)
    shapes = [((4,), (4,)), ((4,), (4, 3)), ((3, 4), (4,)),
              ((2, 4), (4, 3)), ((2, 3, 4), (4, 2)),
              ((2, 1, 3, 4), (1, 5, 4, 2)), ((4,), (2, 4, 3)),
              ((2, 3, 4), (4,))]
    for i, (left, right) in enumerate(shapes):
        add(f"matmul_{i}_{left}_{right}", lambda a, z: a @ z,
            rng.normal(size=left), rng.normal(size=right), names=["A", "B"])
    add("reverse_matmul", lambda a: np.array([[1.0, 2.0], [-0.4, 0.8]]) @ a,
        rng.normal(size=(2, 3)))
    def linear(a, w, bias):
        layer = Linear(4, 3)
        layer.W, layer.b = w, bias
        return layer(a)
    add("Linear", linear, x, rng.normal(size=(4, 3)), np.array([0.2, -0.4, 0.6]),
        names=["X", "W", "b"])
    add("ReLU", lambda a: ReLU()(a), np.array([[-2., -.4, .6], [1.4, -.8, 2.1]]))
    add("Sigmoid", lambda a: Sigmoid()(a), x)
    add("Softmax", lambda a: Softmax()(a), x)
    target = np.array([[0.], [1.], [1.], [0.]])
    add("BCEWithLogits", lambda a: BCEWithLogits()(a, target),
        np.array([[-1.3], [.6], [2.1], [-.4]]), names=["logits"])
    add("CrossEntropy", lambda a: CrossEntropy()(a, np.array([0, 2, 1])),
        rng.normal(size=(3, 4)), names=["logits"])
    def mlp(a, w1, b1, w2, b2):
        one, two = Linear(2, 3), Linear(3, 2)
        one.W, one.b, two.W, two.b = w1, b1, w2, b2
        return CrossEntropy()(two(ReLU()(one(a))), np.array([0, 1]))
    add("MLP_Linear_ReLU_Linear_CE", mlp,
        np.array([[.3, -.5], [.8, .4]]), np.array([[.2, -.6, .7], [.5, .8, -.2]]),
        np.array([.7, -.9, .8]), np.array([[.2, -.4], [.3, .6], [-.7, .8]]),
        np.array([.1, -.2]), names=["X", "W1", "b1", "W2", "b2"])
    add("shared_weight", lambda a, w: (a @ w) + ((a * 1.3) @ w),
        x, rng.normal(size=(4, 2)), names=["X", "W"])
    return cases


def run_checks(epsilon=1e-5, tolerance=1e-7):
    records = []
    for case in build_cases():
        records.extend(check_case(case, epsilon, tolerance))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/verification.log")
    args = parser.parse_args()
    records = run_checks()
    passed = all(r["status"] == "PASS" for r in records)
    lines = ["NumPy AutoGrad 전 좌표 중앙차분 검증", f"UTC={datetime.now(timezone.utc).isoformat()}",
             f"Python={platform.python_version()} NumPy={np.__version__} seed=42 float64",
             "입력: 합성 고정 fixture (학습/실데이터 성적과 독립)",
             "epsilon=1e-5; relative = ||a-n||2 / max(1e-12, ||a||2+||n||2); PASS < 1e-7",
             "벡터 출력: linspace(-0.73,1.19,size)의 비균일 외부 기울기와 내적",
             "모든 +epsilon/-epsilon에서 새 그래프 생성; 각 좌표 원본 복원"]
    for r in records:
        lines.append(f"{r['status']} {r['case']}/{r['input']} coordinates={r['coordinates']} "
                     f"relative={r['relative_error']:.12e} max_abs={r['max_absolute_error']:.12e} "
                     f"worst_coordinate={r['worst_coordinate']}")
        lines.append("  analytical=" + json.dumps(r["analytical"]))
        lines.append("  numerical=" + json.dumps(r["numerical"]))
        if r["failure_coordinates"]:
            lines.append("  FAIL_COORDINATES=" + json.dumps(r["failure_coordinates"]))
    summary = (f"{'PASS' if passed else 'FAIL'} {sum(r['status']=='PASS' for r in records)}/{len(records)} "
               f"input/parameter checks; {sum(r['coordinates'] for r in records)} coordinates; "
               f"maximum_relative_error={max(r['relative_error'] for r in records):.12e}")
    lines.append(summary)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(summary)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
