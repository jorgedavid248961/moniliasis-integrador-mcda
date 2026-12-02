"""Resume las métricas de varias corridas por banda (media, desviación e IC 95 % entre semillas).

Ejemplo:
    python src/dl/compare_bands.py --metrics-dir results/metrics
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from scipy import stats


def parse_args():
    p = argparse.ArgumentParser(description="Comparación de bandas espectrales")
    p.add_argument("--metrics-dir", default="results/metrics")
    p.add_argument("--out", default="results/comparacion_bandas.csv")
    return p.parse_args()


def ci95(x):
    x = pd.Series(x).dropna()
    if len(x) < 2:
        return float("nan"), float("nan")
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return x.mean() - half, x.mean() + half


def main():
    args = parse_args()
    rows, class_rows = [], []
    for f in sorted(Path(args.metrics_dir).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append({k: r[k] for k in ("band", "seed", "precision", "recall", "mAP50", "mAP50_95")})
        for cls, v in r["per_class"].items():
            class_rows.append({"band": r["band"], "seed": r["seed"], "clase": cls, **v})

    df = pd.DataFrame(rows)
    summary = []
    for band, g in df.groupby("band"):
        lo, hi = ci95(g["mAP50_95"])
        summary.append({
            "band": band,
            "n_semillas": len(g),
            "mAP50_media": g["mAP50"].mean(),
            "mAP50_95_media": g["mAP50_95"].mean(),
            "mAP50_95_de": g["mAP50_95"].std(ddof=1),
            "mAP50_95_IC95_inf": lo,
            "mAP50_95_IC95_sup": hi,
            "recall_media": g["recall"].mean(),
        })
    summary = pd.DataFrame(summary)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)
    pd.DataFrame(class_rows).groupby(["band", "clase"]).mean(numeric_only=True).drop(columns="seed") \
        .to_csv(out.with_name("comparacion_por_clase.csv"))
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
