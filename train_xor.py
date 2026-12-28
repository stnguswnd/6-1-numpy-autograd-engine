"""Train the fixed four-point XOR dataset with the NumPy engine."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np
from core.tensor import Tensor
from nn.layers import Linear, ReLU, Sequential
from nn.losses import BCEWithLogits
from optim.adam import Adam


def run_xor(init="he", epochs=100, seed=42, width=16, lr=0.03):
    if epochs < 0 or width < 1 or lr <= 0:
        raise ValueError("epochs >= 0, width >= 1 and lr > 0 are required")
    rng = np.random.default_rng(seed)
    first = Linear(2, width, init=init, rng=rng)
    last = Linear(width, 1, init=init, rng=rng)
    model = Sequential(first, ReLU(), last)
    optimizer = Adam(model.parameters(), lr=lr)
    x = Tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = np.array([[0.], [1.], [1.], [0.]])
    criterion = BCEWithLogits()
    rows = []
    for epoch in range(epochs + 1):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        probability = np.exp(-np.logaddexp(0.0, -logits.data)).ravel()
        params = list(first.parameters())
        row = {"epoch": epoch, "loss": float(loss.data),
               "accuracy": float(np.mean((probability >= 0.5) == y.ravel())),
               "hidden_gradient_norm": float(np.sqrt(sum(np.sum(p.grad ** 2) for p in params))),
               "hidden_unit_spread": float(np.max(np.ptp(params[0].data, axis=1))),
               "output_bias": float(list(last.parameters())[1].data[0])}
        row.update(dict(zip(("p00", "p01", "p10", "p11"), map(float, probability))))
        rows.append(row)
        if epoch < epochs:
            optimizer.step()
    first_pass = next((r["epoch"] for r in rows if r["loss"] < 0.1 or r["accuracy"] >= 0.95), None)
    return rows, {"init": init, "seed": seed, "epochs": epochs, "width": width,
                  "lr": lr, "first_pass_epoch": first_pass,
                  "passed": first_pass is not None and first_pass <= 100,
                  "final": rows[-1], "samples": 4, "source": "exact XOR truth table",
                  "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "python": platform.python_version(), "numpy": np.__version__}


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", choices=("zero", "random", "he", "xavier"), default="he")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    rows, result = run_xor(args.init, args.epochs, args.seed, args.width, args.lr)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.out_dir / f"xor_{args.init}.csv", rows)
    (args.out_dir / f"xor_{args.init}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if args.init == "he" and args.epochs >= 100 and not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
