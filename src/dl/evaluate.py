"""Evalúa un modelo entrenado sobre el conjunto de prueba y guarda las métricas en JSON.

Ejemplo:
    python src/dl/evaluate.py --weights runs/RE_s0/weights/best.pt \
        --data configs/data_re.yaml --band RE --seed 0
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Evaluación en el conjunto de prueba")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--band", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", default="results/metrics")
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    m = model.val(data=args.data, split=args.split, plots=True,
                  project="results/val", name=f"{args.band}_s{args.seed}", exist_ok=True)

    names = model.names
    per_class = {}
    for i, cls_idx in enumerate(m.box.ap_class_index):
        per_class[names[int(cls_idx)]] = {
            "precision": float(m.box.p[i]),
            "recall": float(m.box.r[i]),
            "AP50": float(m.box.ap50[i]),
            "AP50_95": float(m.box.ap[i]),
        }

    record = {
        "band": args.band,
        "seed": args.seed,
        "split": args.split,
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "mAP50": float(m.box.map50),
        "mAP50_95": float(m.box.map),
        "per_class": per_class,
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.band}_s{args.seed}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Métricas guardadas en {path}")


if __name__ == "__main__":
    main()
