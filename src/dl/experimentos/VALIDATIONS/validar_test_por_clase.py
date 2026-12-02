"""Test por clase (P, R, F1, mAP50, mAP50-95) de los best.pt de trial_20 en RE, RGN y RGB.

Basado en scripts_runs/VALIDATIONS/<script original de band_test_metrics.json>, con los mismos
argumentos de model.val. NO sobrescribe nada existente: escribe en VALIDATIONS/por_clase_v3/.

Uso (desde scripts_runs/VALIDATIONS/):
    python validar_test_por_clase.py            # las tres bandas
    python validar_test_por_clase.py RE RGN     # solo algunas
    python validar_test_por_clase.py --split val  # tarea H2 (validación por clase)
"""
import argparse
import csv
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
VALIDATIONS_DIR = Path(__file__).resolve().parent
OUT_DIR = VALIDATIONS_DIR / "por_clase_v3"
CLASES = ["Sana", "Latente", "Manchas", "Esporulacion"]


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def count_labels(band: str, split: str) -> tuple[dict[int, tuple[int, int]], int]:
    dataset_dir = ROOT / "datasets" / f"yolo_{band}"
    dataset_split = "valid" if split == "val" else split
    labels_dir = dataset_dir / "labels" / dataset_split
    images_dir = dataset_dir / "images" / dataset_split
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Directorio de labels no encontrado: {labels_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Directorio de imágenes no encontrado: {images_dir}")

    counts = {class_id: [0, 0] for class_id in range(len(CLASES))}
    for label_path in labels_dir.glob("*.txt"):
        image_classes = set()
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if not fields:
                continue
            class_id = int(fields[0])
            if class_id not in counts:
                raise ValueError(f"Clase fuera de rango en {label_path}: {class_id}")
            counts[class_id][1] += 1
            image_classes.add(class_id)
        for class_id in image_classes:
            counts[class_id][0] += 1

    image_count = sum(path.is_file() for path in images_dir.iterdir())
    return {class_id: tuple(values) for class_id, values in counts.items()}, image_count


def metric(value: float) -> str:
    return f"{value:.5f}"


def validate_band(band: str, split: str) -> list[dict]:
    model_path = ROOT / "scripts_runs" / band / "runs/detect/YOLO_Training/trial_20/weights/best.pt"
    data_path = ROOT / f"datasets/yolo_{band}/data.yaml"
    for p in (model_path, data_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    model = YOLO(str(model_path))
    m = model.val(
        data=str(data_path),
        split=split,
        workers=0,
        project=str(OUT_DIR),
        name=f"{band}_{split}",
        exist_ok=False,  # falla si ya existe: no pisa resultados anteriores
    )
    b = m.box
    label_counts, image_count = count_labels(band, split)
    filas = []
    # ap_class_index maps metric rows to class IDs; absent classes have no AP row.
    presentes = {int(c): i for i, c in enumerate(b.ap_class_index)}
    for c, nombre in enumerate(CLASES):
        assert str(model.names[c]) == nombre, f"orden de clases distinto: {model.names}"
        imagenes, instancias = label_counts[c]
        if c not in presentes:
            filas.append(dict(modalidad=band, split=split, clase=nombre,
                              imagenes=imagenes, instancias=instancias,
                              P="", R="", F1="", mAP50="", mAP50_95=""))
            continue
        i = presentes[c]
        p, r = float(b.p[i]), float(b.r[i])
        filas.append(dict(
            modalidad=band, split=split, clase=nombre,
            imagenes=imagenes, instancias=instancias,
            P=metric(p), R=metric(r), F1=metric(f1(p, r)),
            mAP50=metric(float(b.ap50[i])), mAP50_95=metric(float(b.ap[i])),
        ))
    filas.append(dict(
        modalidad=band, split=split, clase="Global",
        imagenes=image_count, instancias=sum(value[1] for value in label_counts.values()),
        P=metric(float(b.mp)), R=metric(float(b.mr)),
        F1=metric(f1(float(b.mp), float(b.mr))),
        mAP50=metric(float(b.map50)), mAP50_95=metric(float(b.map)),
    ))
    return filas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bands", nargs="*")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()
    bands = args.bands or ["RE", "RGN", "RGB"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    todas = []
    for band in bands:
        todas += validate_band(band, args.split)

    csv_path = OUT_DIR / f"metricas_por_clase_{args.split}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(todas[0].keys()))
        w.writeheader()
        w.writerows(todas)
    (OUT_DIR / f"metricas_por_clase_{args.split}.json").write_text(
        json.dumps(todas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nGuardado: {csv_path}")
    print("Control (mAP50-95 global en test): RE 0.81792 | RGN 0.89956 | RGB 0.93237")
    for f in todas:
        print(f"{f['modalidad']:4} {f['clase']:13} P={f['P']} R={f['R']} F1={f['F1']} "
              f"mAP50={f['mAP50']} mAP50-95={f['mAP50_95']}")


if __name__ == "__main__":
    main()
