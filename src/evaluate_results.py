import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def read_scores(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return np.asarray(data["z_score"], dtype=float)


def summarize(wm_scores, unwm_scores, threshold):
    y_true = np.concatenate([np.ones_like(wm_scores), np.zeros_like(unwm_scores)])
    scores = np.concatenate([wm_scores, unwm_scores])
    y_pred = (scores > threshold).astype(int)
    return {
        "n_watermarked": int(len(wm_scores)),
        "n_unwatermarked": int(len(unwm_scores)),
        "threshold": float(threshold),
        "wm_mean": float(np.mean(wm_scores)) if len(wm_scores) else None,
        "wm_median": float(np.median(wm_scores)) if len(wm_scores) else None,
        "wm_std": float(np.std(wm_scores)) if len(wm_scores) else None,
        "unwm_mean": float(np.mean(unwm_scores)) if len(unwm_scores) else None,
        "unwm_median": float(np.median(unwm_scores)) if len(unwm_scores) else None,
        "unwm_std": float(np.std(unwm_scores)) if len(unwm_scores) else None,
        "tpr": float(np.mean(wm_scores > threshold)) if len(wm_scores) else None,
        "fpr": float(np.mean(unwm_scores > threshold)) if len(unwm_scores) else None,
        "f1": float(f1_score(y_true, y_pred)) if len(np.unique(y_true)) == 2 else None,
        "auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
    }


def plot_distribution(wm_scores, unwm_scores, threshold, out_path, title):
    plt.figure(figsize=(8, 5))
    bins = np.linspace(
        min(float(np.min(wm_scores)), float(np.min(unwm_scores))) - 1,
        max(float(np.max(wm_scores)), float(np.max(unwm_scores))) + 1,
        24,
    )
    plt.hist(unwm_scores, bins=bins, alpha=0.65, label="unwatermarked")
    plt.hist(wm_scores, bins=bins, alpha=0.65, label="watermarked")
    plt.axvline(threshold, color="black", linestyle="--", linewidth=1.2, label=f"threshold={threshold}")
    plt.xlabel("z-score")
    plt.ylabel("count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watermarked_z", required=True)
    parser.add_argument("--unwatermarked_z", required=True)
    parser.add_argument("--threshold", type=float, default=6.0)
    parser.add_argument("--label", default="experiment")
    parser.add_argument("--output_dir", default="./results")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wm_scores = read_scores(args.watermarked_z)
    unwm_scores = read_scores(args.unwatermarked_z)
    summary = summarize(wm_scores, unwm_scores, args.threshold)
    summary["label"] = args.label
    summary["watermarked_z_file"] = args.watermarked_z
    summary["unwatermarked_z_file"] = args.unwatermarked_z

    json_path = output_dir / f"{args.label}_summary.json"
    csv_path = output_dir / f"{args.label}_summary.csv"
    png_path = output_dir / f"{args.label}_z_distribution.png"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    plot_distribution(wm_scores, unwm_scores, args.threshold, png_path, args.label)
    print(json.dumps(summary, indent=2))
    print(f"saved: {json_path}")
    print(f"saved: {csv_path}")
    print(f"saved: {png_path}")


if __name__ == "__main__":
    main()
