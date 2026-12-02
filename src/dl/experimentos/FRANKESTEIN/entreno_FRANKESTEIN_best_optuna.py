import argparse
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data import YOLODataset
from ultralytics.data.utils import get_split_fraction
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import YAML, colorstr
from ultralytics.utils.torch_utils import unwrap_model


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATA_YAML = PROJECT_ROOT / "datasets" / "YOLO_FRANKESTEIN" / "data.yaml"
TRIALS_DIR = PROJECT_ROOT / "scripts_runs" / "RE" / "runs" / "detect" / "YOLO_Optuna"
OUTPUT_PROJECT = SCRIPT_DIR / "runs" / "detect" / "YOLO_Training"
EPOCHS = 150
SOURCE_DATASETS = {"yolo_RGB", "yolo_RGN", "yolo_RE"}


def _map_to_five_channels(image_bgr: np.ndarray, dataset_name: str) -> np.ndarray:
    """Map each camera's JPEG planes into the fixed [R, G, B, RE, NIR] order."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            f"Se esperaba una imagen BGR de tres planos para {dataset_name}; "
            f"forma recibida: {image_bgr.shape}."
        )

    red = image_bgr[..., 2]
    green = image_bgr[..., 1]
    source_third = image_bgr[..., 0]
    image = np.zeros((*image_bgr.shape[:2], 5), dtype=image_bgr.dtype)

    if dataset_name == "yolo_RGB":
        image[..., 0] = red
        image[..., 1] = green
        image[..., 2] = source_third
    elif dataset_name == "yolo_RGN":
        image[..., 0] = red
        image[..., 1] = green
        image[..., 4] = source_third
    elif dataset_name == "yolo_RE":
        image[..., 3] = red
    else:
        raise ValueError(f"Dataset de origen no reconocido: {dataset_name}.")

    return image


class FrankensteinDataset(YOLODataset):
    def _load_or_scan_cache(self, _cache_path: Path, cache_hash: str) -> tuple[dict, bool]:
        splits = {Path(image_path).parent.name for image_path in self.im_files}
        if len(splits) != 1:
            raise ValueError(f"Un dataset combinado no puede mezclar splits: {sorted(splits)}.")
        split = splits.pop()
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"Split inesperado en el dataset combinado: {split}.")
        combined_cache = DATA_YAML.parent / f"{split}.cache"
        return super()._load_or_scan_cache(combined_cache, cache_hash)

    def load_image(
        self, i: int, rect_mode: bool = True, resize_short: bool = False
    ) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
        image_bgr, original_shape, resized_shape = super().load_image(
            i, rect_mode=rect_mode, resize_short=resize_short
        )
        image_path = Path(self.im_files[i])
        modalities = SOURCE_DATASETS.intersection(image_path.parts)
        if len(modalities) != 1:
            raise ValueError(f"No se pudo determinar el dataset de origen: {image_path}")
        image = _map_to_five_channels(image_bgr, modalities.pop())
        return image, original_shape, resized_shape


class FrankensteinDetectionTrainer(DetectionTrainer):
    def build_dataset(self, img_path: str | list[str], mode: str = "train", batch: int | None = None):
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        fraction = (
            1.0
            if self.data.get("complete")
            else get_split_fraction(
                self.args.fraction,
                "train" if mode == "train" else self.args.split,
            )
        )
        return FrankensteinDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=self.args.rect or mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=stride,
            pad=0.0 if mode == "train" else 0.5,
            prefix=colorstr(f"{mode}: "),
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=fraction,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena el modelo de cinco canales con los hiperparametros de un trial RE."
    )
    parser.add_argument(
        "--trial",
        type=int,
        choices=range(30),
        required=True,
        help="Trial RE que se usara como configuracion inicial (0-29).",
    )
    args = parser.parse_args()

    if not DATA_YAML.is_file():
        parser.error(f"No existe la configuracion del dataset: {DATA_YAML}")

    trial_name = f"trial_{args.trial}"
    trial_config = TRIALS_DIR / trial_name / "args.yaml"
    output_dir = OUTPUT_PROJECT / trial_name
    if not trial_config.is_file():
        parser.error(f"No existe la configuracion del trial: {trial_config}")
    if output_dir.exists():
        parser.error(f"El directorio de salida ya existe y no se sobrescribira: {output_dir}")

    print("¿PyTorch detecta alguna GPU?:", torch.cuda.is_available())
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
    else:
        print("ADVERTENCIA: PyTorch no detecta la GPU. Se usara la CPU.")

    trial_args = YAML.load(trial_config)
    model = YOLO(trial_args["model"])
    model.train(
        cfg=str(trial_config),
        data=str(DATA_YAML),
        trainer=FrankensteinDetectionTrainer,
        epochs=EPOCHS,
        project=str(OUTPUT_PROJECT),
        name=trial_name,
        exist_ok=False,
        save_dir=None,
        cache=False,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
    )


if __name__ == "__main__":
    main()
