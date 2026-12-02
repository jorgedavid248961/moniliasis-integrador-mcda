"""Entrena un detector YOLO para una banda espectral y una semilla.

Ejemplo:
    python src/dl/train.py --data configs/data_re.yaml --band RE --seed 0
"""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Entrenamiento YOLO por banda espectral")
    p.add_argument("--data", required=True, help="YAML de datos YOLO (ver configs/)")
    p.add_argument("--band", required=True, help="Etiqueta de la banda: RE, RGN o RGB")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default="configs/train_default.yaml")
    p.add_argument("--project", default="runs")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model = YOLO(cfg.pop("model"))
    model.train(
        data=args.data,
        seed=args.seed,
        deterministic=True,
        project=args.project,
        name=f"{args.band}_s{args.seed}",
        exist_ok=True,
        **cfg,
    )


if __name__ == "__main__":
    main()
