"""Prototipo de inferencia por lotes: detecta mazorcas y su estado en una carpeta de imágenes.

Salidas:
    results/predictions/<nombre>/            imágenes anotadas
    results/predictions/<nombre>.csv         una fila por detección

Ejemplo:
    python src/dl/predict.py --weights runs/RE_s0/weights/best.pt --source ruta/a/imagenes
"""
import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Inferencia por lotes")
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="Imagen o carpeta de imágenes")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--name", default="lote")
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    results = model.predict(source=args.source, conf=args.conf, save=True,
                            project="results/predictions", name=args.name,
                            exist_ok=True, stream=True)
    rows = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            rows.append({
                "imagen": Path(r.path).name,
                "clase": model.names[int(box.cls)],
                "confianza": round(float(box.conf), 4),
                "x1": round(x1, 1), "y1": round(y1, 1),
                "x2": round(x2, 1), "y2": round(y2, 1),
            })
    out = Path("results/predictions") / f"{args.name}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} detecciones guardadas en {out}")


if __name__ == "__main__":
    main()
