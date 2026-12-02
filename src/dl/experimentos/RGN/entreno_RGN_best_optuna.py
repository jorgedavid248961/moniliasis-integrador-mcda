import argparse
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils import YAML


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATA_YAML = PROJECT_ROOT / "datasets" / "yolo_RGN" / "data.yaml"
TRIALS_DIR = PROJECT_ROOT / "scripts_runs" / "RE" / "runs" / "detect" / "YOLO_Optuna"
OUTPUT_PROJECT = SCRIPT_DIR / "runs" / "detect" / "YOLO_Training"
EPOCHS = 150


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repite el entrenamiento de un trial de Optuna durante 150 épocas."
    )
    parser.add_argument(
        "--trial",
        type=int,
        choices=range(30),
        required=True,
        help="Número del trial que se va a repetir (0-29).",
    )
    args = parser.parse_args()

    if not DATA_YAML.is_file():
        parser.error(f"No existe la configuración del dataset RGN: {DATA_YAML}")

    trial_name = f"trial_{args.trial}"
    trial_config = TRIALS_DIR / trial_name / "args.yaml"
    output_dir = OUTPUT_PROJECT / trial_name

    if not trial_config.is_file():
        parser.error(f"No existe la configuración del entrenamiento: {trial_config}")
    if output_dir.exists():
        parser.error(f"El directorio de salida ya existe y no se sobrescribirá: {output_dir}")

    print("¿PyTorch detecta alguna GPU?:", torch.cuda.is_available())
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"Cantidad de GPUs detectadas: {num_gpus}")
        for i in range(num_gpus):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("ADVERTENCIA: PyTorch no detecta la GPU. Se usará la CPU.")

    trial_args = YAML.load(trial_config)
    model = YOLO(trial_args["model"])
    model.train(
        cfg=str(trial_config),
        data=str(DATA_YAML),
        epochs=EPOCHS,
        project=str(OUTPUT_PROJECT),
        name=trial_name,
        exist_ok=False,
        save_dir=None,
    )


if __name__ == "__main__":
    main()
