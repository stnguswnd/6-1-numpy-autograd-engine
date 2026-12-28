"""Train 784->128->10 on the original MNIST split using NumPy only."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import numpy as np
from core.autograd import no_grad
from core.tensor import Tensor
from data.mnist import batches, load_mnist, source_manifest
from nn.layers import Linear, ReLU, Sequential
from nn.losses import CrossEntropy
from optim.adam import Adam


def first_epoch_goal(epochs, full_split):
    """Additional training must never replace the one-epoch benchmark."""
    return epochs[0]["test_accuracy"] >= 0.8 if full_split else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit-train", type=int, default=0, help="Smoke test only; 0 means all 60000")
    parser.add_argument("--limit-test", type=int, default=0, help="Smoke test only; 0 means all 10000")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.limit_train < 0 or args.limit_test < 0:
        parser.error("epochs and batch-size must be positive; limits nonnegative")
    started, started_utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    x_train, y_train, x_test, y_test = load_mnist(args.data_dir, args.download)
    if args.limit_train:
        x_train, y_train = x_train[:args.limit_train], y_train[:args.limit_train]
    if args.limit_test:
        x_test, y_test = x_test[:args.limit_test], y_test[:args.limit_test]
    rng = np.random.default_rng(args.seed)
    model = Sequential(Linear(784, 128, init="he", rng=rng), ReLU(), Linear(128, 10, init="he", rng=rng))
    optimizer = Adam(model.parameters(), lr=0.001)
    criterion, epochs = CrossEntropy(), []
    for epoch in range(1, args.epochs + 1):
        loss_total = 0.0
        seen = 0
        for step, (x, y) in enumerate(batches(x_train, y_train, args.batch_size, shuffle=True, rng=rng), 1):
            optimizer.zero_grad()
            loss = criterion(model(Tensor(x)), y)
            loss.backward()
            optimizer.step()
            loss_total += float(loss.data) * len(y)
            seen += len(y)
            if step % 100 == 0:
                print(f"epoch={epoch} samples={seen}/{len(y_train)} mean_loss={loss_total / seen:.6f}", flush=True)
        correct = 0
        with no_grad():
            for x, y in batches(x_test, y_test, args.batch_size, shuffle=False):
                correct += int(np.count_nonzero(model(Tensor(x)).data.argmax(axis=1) == y))
        record = {"epoch": epoch, "train_samples": seen, "train_loss": loss_total / seen,
                  "test_correct": correct, "test_samples": len(y_test), "test_accuracy": correct / len(y_test)}
        epochs.append(record)
        print(json.dumps(record), flush=True)
    full_split = len(y_train) == 60000 and len(y_test) == 10000
    result = {"timestamp_utc": started_utc, "elapsed_seconds": time.perf_counter() - started,
              "python": platform.python_version(), "numpy": np.__version__, "seed": args.seed,
              "architecture": [784, 128, 10], "initialization": "he", "optimizer": "Adam", "lr": 0.001,
              "batch_size": args.batch_size, "epochs": epochs, "official_full_split": full_split,
              "test_goal": 0.8, "goal_pass": first_epoch_goal(epochs, full_split),
              "sources": source_manifest(args.data_dir), "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "mnist.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    last = epochs[-1]
    lines = ["# MNIST 실데이터 실험", "", f"시작 UTC: {started_utc}; 소요 {result['elapsed_seconds']:.2f}초.",
             f"Python {result['python']}, NumPy {result['numpy']}, seed={args.seed}.",
             f"784→128→10, ReLU, He, Adam 0.001, batch={args.batch_size}, epochs={args.epochs}.",
             "IDX gzip 원본을 직접 다운로드/파싱하고 magic, 바이트 수, 28×28 크기, 공식 분할, 라벨 범위를 검사했다.",
             "픽셀을 255로 나누고 Train만 셔플한다. Test는 튜닝에 사용하지 않고 갱신 완료 후 평가한다.", "",
             f"- 학습 표본: {last['train_samples']}; 최종 epoch 평균 학습 손실: {last['train_loss']:.8f}.",
             f"- 최종 Test {last['test_correct']}/{last['test_samples']} = {last['test_accuracy']:.4%}.",
             f"- 공식 전체 분할 실행 {full_split}. 첫 epoch Test {epochs[0]['test_accuracy']:.4%}, "
             f"정확도 ≥80% 목표 판정 {result['goal_pass']}.",
             "- 제한 표본 실행은 smoke test이며 전체 Test 성적으로 인정하지 않는다.", "",
             "파일별 URL, SHA-256, 바이트 수, 전체 실행 인자는 [mnist.json](mnist.json)에 기록한다.", ""]
    (args.out_dir / "mnist.md").write_text("\n".join(lines), encoding="utf-8")
    if full_split and not result["goal_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
