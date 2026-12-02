import argparse
import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
VALIDATIONS_DIR = Path(__file__).resolve().parent


def validate_band(band: str) -> dict:
    model_path = (
        ROOT
        / "scripts_runs"
        / band
        / "runs/detect/YOLO_Training/trial_20/weights/best.pt"
    )
    data_path = ROOT / f"datasets/yolo_{band}/data.yaml"
    output_dir = VALIDATIONS_DIR / f"{band}_V"

    if not model_path.is_file():
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset no encontrado: {data_path}")

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        split="test",
        workers=0,
        project=str(VALIDATIONS_DIR),
        name=output_dir.name,
        exist_ok=True,
    )

    class_map50_95 = {
        str(model.names[index]): float(value)
        for index, value in enumerate(metrics.box.maps)
    }
    results = {
        "model": str(model_path),
        "data": str(data_path),
        "split": "test",
        "metrics": {
            key: float(value) for key, value in metrics.results_dict.items()
        },
        "class_mAP50_95": class_map50_95,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "metrics.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"\n{band}: metricas guardadas en {results_path}")
    print(json.dumps(results["metrics"], indent=2, ensure_ascii=False))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validar los modelos RGN, RE y RGB sobre su conjunto test."
    )
    parser.add_argument(
        "bands",
        nargs="*",
    )
    args = parser.parse_args()
    bands = args.bands or ["RGN", "RE", "RGB"]
    invalid_bands = sorted(set(bands) - {"RGN", "RE", "RGB"})
    if invalid_bands:
        parser.error(
            f"bandas invalidas: {', '.join(invalid_bands)} "
            "(use RGN, RE o RGB)"
        )

    results = {band: validate_band(band) for band in bands}
    comparison_path = VALIDATIONS_DIR / "band_test_metrics.json"
    comparison_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nResumen comparativo guardado en: {comparison_path}")


if __name__ == "__main__":
    main()
