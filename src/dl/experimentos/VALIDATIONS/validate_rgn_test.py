import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    ROOT
    / "scripts_runs/RGN/runs/detect/YOLO_Training/trial_20/weights/best.pt"
)
DATA_PATH = ROOT / "datasets/yolo_RGN/data.yaml"
OUTPUT_DIR = Path(__file__).resolve().parent / "RGN_V"


def main() -> None:
    model = YOLO(str(MODEL_PATH))
    metrics = model.val(
        data=str(DATA_PATH),
        split="test",
        workers=0,
        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,
        exist_ok=True,
    )

    class_map50_95 = {
        str(model.names[index]): float(value)
        for index, value in enumerate(metrics.box.maps)
    }
    results = {
        "model": str(MODEL_PATH),
        "data": str(DATA_PATH),
        "split": "test",
        "metrics": {
            key: float(value) for key, value in metrics.results_dict.items()
        },
        "class_mAP50_95": class_map50_95,
    }
    results_path = OUTPUT_DIR / "metrics.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"\nMétricas guardadas en: {results_path}")
    print(json.dumps(results["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
