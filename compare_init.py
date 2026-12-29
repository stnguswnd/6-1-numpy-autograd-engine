"""Compare Zero, Random and He under identical XOR training settings."""
import argparse
import json
from pathlib import Path
from os.path import relpath

from train_xor import run_xor, save_csv


def loss_svg(series, path):
    width, height = 900, 540
    left, top, plot_width, plot_height = 85, 60, 750, 390
    xmax = max(row["epoch"] for rows in series.values() for row in rows) or 1
    ymax = max(row["loss"] for rows in series.values() for row in rows) * 1.08 or 1
    colors = {"zero": "#777777", "random": "#ce4b20", "he": "#1679af"}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" font-size="15" fill="#222">',
             '<text x="450" y="30" text-anchor="middle" font-size="22">XOR initialization comparison</text>']
    for i in range(6):
        y = top + plot_height * (1 - i / 5)
        parts.extend([f'<line x1="{left}" y1="{y}" x2="{left + plot_width}" y2="{y}" stroke="#e5e5e5"/>',
                      f'<text x="{left - 12}" y="{y + 5}" text-anchor="end">{ymax * i / 5:.3f}</text>'])
        x = left + plot_width * i / 5
        parts.append(f'<text x="{x}" y="{top + plot_height + 25}" text-anchor="middle">{xmax * i / 5:g}</text>')
    parts.extend([f'<path d="M{left},{top} V{top + plot_height} H{left + plot_width}" fill="none" stroke="#333"/>',
                  '<text x="450" y="514" text-anchor="middle">Epoch (completed updates)</text>',
                  '<text transform="translate(23,255) rotate(-90)" text-anchor="middle">Mean binary cross entropy</text>'])
    for index, (name, rows) in enumerate(series.items()):
        points = " ".join(f'{left + r["epoch"] / xmax * plot_width:.3f},{top + plot_height * (1 - r["loss"] / ymax):.3f}' for r in rows)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{colors[name]}" stroke-width="2.5"/>')
        lx = 510 + index * 110
        parts.extend([f'<line x1="{lx}" y1="75" x2="{lx + 20}" y2="75" stroke="{colors[name]}" stroke-width="3"/>',
                      f'<text x="{lx + 26}" y="80">{name.title()}</text>'])
    parts.append('</g></svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--figure", type=Path, default=Path("figures/init_loss.svg"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results, series, combined = {}, {}, []
    for init in ("zero", "random", "he"):
        rows, result = run_xor(init, args.epochs, args.seed)
        series[init], results[init] = rows, result
        combined.extend({"init": init, **row} for row in rows)
    save_csv(args.out_dir / "loss.csv", combined)
    loss_svg(series, args.figure)
    zero_delta = abs(series["zero"][50]["loss"] - series["zero"][0]["loss"]) if args.epochs >= 50 else None
    results["zero_delta_0_50"] = zero_delta
    results["zero_plateau_pass"] = zero_delta <= 1e-10 if zero_delta is not None else None
    (args.out_dir / "initialization.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    lines = ["# XOR 초기화 비교 실험", "", f"실행 시각 UTC: {results['he']['timestamp_utc']}",
             f"Python {results['he']['python']}, NumPy {results['he']['numpy']}, seed={args.seed}, epochs={args.epochs}.",
             "입력은 XOR 진리표 4점이며 합성 단위 시험과 구분한 전수 학습 실험이다.",
             "세 조건 모두 2→16→1, ReLU, Adam lr=0.03, 같은 시드와 입력 순서. 0회 및 각 갱신 직후 같은 손실/정확도 기준이다.", "",
             "| 초기화 | epoch | BCE | 정확도 | 은닉층 grad norm |", "|---|---:|---:|---:|---:|"]
    for name, rows in series.items():
        for epoch in (0, 5, 50, 100):
            if epoch <= args.epochs:
                row = rows[epoch]
                lines.append(f'| {name} | {epoch} | {row["loss"]:.12f} | {row["accuracy"]:.2%} | {row["hidden_gradient_norm"]:.12g} |')
    lines.append("")
    for name in series:
        lines.append(f"- {name} 최초 도달 epoch={results[name]['first_pass_epoch']}, 100회 이내 BCE <0.1 또는 정확도 ≥95% 판정={results[name]['passed']}.")
    lines.extend([f"- Zero 0→50 절대 손실 변화={zero_delta}; ≤1e-10 판정={results['zero_plateau_pass']}.",
                  "- Zero에서는 모든 은닉 출력과 은닉 가중치 기울기가 0이다. 균형 라벨이 출력 편향 기울기도 상쇄하여 뉴런 대칭이 유지된다.",
                  "- Random과 He의 기울기 크기와 수렴 차이는 위 표와 전체 CSV의 관측치다. 깊은 네트워크의 기울기 폭주/소실까지 입증하는 실험은 아니다.",
                  f"- 설정 변경 없이 지정한 조건으로 수행했다. 모든 epoch와 확률은 [loss.csv](loss.csv), 그림은 [init_loss.svg]({relpath(args.figure, args.out_dir)}).", ""])
    (args.out_dir / "experiment.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({name: {"first_pass_epoch": results[name]["first_pass_epoch"], "final_loss": series[name][-1]["loss"]} for name in series}, indent=2))
    print(f"Zero plateau: {results['zero_plateau_pass']}; delta={zero_delta}")
    if results["zero_plateau_pass"] is False or (args.epochs >= 100 and not results["he"]["passed"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
