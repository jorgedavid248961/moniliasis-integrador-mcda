import hashlib
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SOURCE_DIR = PROJECT_ROOT / "datasets" / "Datasets_original" / "RGB" / "CocoaMoniliaDataSet"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "yolo_RGB"
REFERENCE_DATASETS = ("yolo_RE", "yolo_RGN")

CATEGORIES = ("h0", "m1", "m2", "m3")
CLASS_NAMES = ("Sana", "Latente", "Manchas", "Esporulacion")
CLASS_IDS = {"h0": 0, "m1": 1, "m2": 2, "m3": 3}
SOURCE_CLASS_IDS = set(range(5))
IGNORED_CLASS_IDS = {4}
SPLITS = ("train", "valid", "test")
SPLIT_WEIGHTS = {"train": 70, "valid": 15, "test": 15}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SEED = 0


@dataclass(frozen=True)
class Sample:
    category: str
    image_path: Path
    label_path: Path
    output_stem: str
    image_hash: str
    label_lines: tuple[str, ...]
    ignored_boxes: int


def _read_label(path: Path) -> tuple[tuple[str, ...], int]:
    retained_lines = []
    ignored_boxes = 0
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        columns = line.split()
        if len(columns) != 5:
            raise ValueError(f"{path}:{line_number}: se esperaban 5 columnas YOLO.")
        try:
            class_id = int(columns[0])
            coordinates = tuple(float(value) for value in columns[1:])
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: etiqueta YOLO no numérica.") from error
        if class_id not in SOURCE_CLASS_IDS:
            raise ValueError(f"{path}:{line_number}: ID de clase inesperado: {class_id}.")
        if (
            any(not 0 <= value <= 1 for value in coordinates)
            or coordinates[2] <= 0
            or coordinates[3] <= 0
        ):
            raise ValueError(f"{path}:{line_number}: coordenadas fuera del rango YOLO.")
        if class_id in IGNORED_CLASS_IDS:
            ignored_boxes += 1
        else:
            retained_lines.append(line)
    return tuple(retained_lines), ignored_boxes


def _collect_samples() -> list[Sample]:
    samples_without_names = []
    for category in CATEGORIES:
        image_dir = SOURCE_DIR / "cocoapods_images" / category
        label_dir = SOURCE_DIR / "YOLO_annotations" / category
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Falta la carpeta de imágenes o etiquetas de {category}.")

        images = sorted(
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        labels = sorted(
            path
            for path in label_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".txt"
        )
        images_by_stem = {path.stem: path for path in images}
        labels_by_stem = {path.stem: path for path in labels}
        if len(images_by_stem) != len(images) or len(labels_by_stem) != len(labels):
            raise ValueError(f"Hay nombres base duplicados dentro de la categoría {category}.")
        if images_by_stem.keys() != labels_by_stem.keys():
            missing = sorted(images_by_stem.keys() - labels_by_stem.keys())
            orphaned = sorted(labels_by_stem.keys() - images_by_stem.keys())
            raise ValueError(
                f"Imágenes y etiquetas desasociadas en {category}: "
                f"sin etiqueta={missing[:5]}, sin imagen={orphaned[:5]}."
            )

        for stem, image_path in sorted(images_by_stem.items()):
            label_path = labels_by_stem[stem]
            label_lines, ignored_boxes = _read_label(label_path)
            image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            samples_without_names.append(
                (category, image_path, label_path, image_hash, label_lines, ignored_boxes)
            )

    stem_counts = Counter(sample[1].stem for sample in samples_without_names)
    samples = []
    for category, image_path, label_path, image_hash, label_lines, ignored_boxes in samples_without_names:
        output_stem = image_path.stem
        if stem_counts[output_stem] > 1:
            output_stem = f"{category}__{output_stem}"
        samples.append(
            Sample(
                category=category,
                image_path=image_path,
                label_path=label_path,
                output_stem=output_stem,
                image_hash=image_hash,
                label_lines=label_lines,
                ignored_boxes=ignored_boxes,
            )
        )

    output_stems = [sample.output_stem for sample in samples]
    if len(set(output_stems)) != len(output_stems):
        raise ValueError("Hay colisiones de nombres que no se pueden resolver de forma segura.")
    if not samples:
        raise ValueError(f"No se encontraron imágenes en {SOURCE_DIR}.")
    return samples


def _class_split_targets(samples: list[Sample]) -> dict[str, dict[str, int]]:
    targets = {}
    for category in CATEGORIES:
        count = sum(sample.category == category for sample in samples)
        train_count = round(count * 0.70)
        valid_count = round(count * 0.15)
        targets[category] = {
            "train": train_count,
            "valid": valid_count,
            "test": count - train_count - valid_count,
        }
    return targets


def _split_samples(samples: list[Sample]) -> dict[str, list[Sample]]:
    targets = _class_split_targets(samples)
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.image_hash].append(sample)

    split_samples = {split: [] for split in SPLITS}
    assigned_by_category = {category: Counter() for category in CATEGORIES}
    split_totals = Counter()
    duplicate_groups = [group for group in groups.values() if len(group) > 1]
    rng = random.Random(SEED)
    rng.shuffle(duplicate_groups)

    global_targets = {
        split: sum(targets[category][split] for category in CATEGORIES)
        for split in SPLITS
    }
    for group in duplicate_groups:
        group_counts = Counter(sample.category for sample in group)
        possible_splits = [
            split
            for split in SPLITS
            if split_totals[split] + len(group) <= global_targets[split]
            and all(
                assigned_by_category[category][split] + group_counts[category]
                <= targets[category][split]
                for category in CATEGORIES
            )
        ]
        if not possible_splits:
            raise ValueError(
                "No se puede asignar un grupo de imágenes duplicadas sin alterar "
                "las cuotas estratificadas."
            )
        split = rng.choices(
            possible_splits,
            weights=[SPLIT_WEIGHTS[candidate] for candidate in possible_splits],
            k=1,
        )[0]
        split_samples[split].extend(group)
        split_totals[split] += len(group)
        for category, count in group_counts.items():
            assigned_by_category[category][split] += count

    for category in CATEGORIES:
        ungrouped = [
            group[0]
            for group in groups.values()
            if len(group) == 1 and group[0].category == category
        ]
        remaining_targets = {
            split: targets[category][split] - assigned_by_category[category][split]
            for split in SPLITS
        }
        if any(count < 0 for count in remaining_targets.values()):
            raise ValueError(f"Las copias de imágenes exceden la cuota de {category}.")
        rng.shuffle(ungrouped)
        offset = 0
        for split in SPLITS:
            count = remaining_targets[split]
            split_samples[split].extend(ungrouped[offset : offset + count])
            offset += count
            split_totals[split] += count
        if offset != len(ungrouped):
            raise ValueError(f"No se pudieron asignar todas las imágenes de {category}.")

    assigned_hashes = {
        split: {sample.image_hash for sample in split_samples[split]} for split in SPLITS
    }
    if any(
        assigned_hashes[left] & assigned_hashes[right]
        for index, left in enumerate(SPLITS)
        for right in SPLITS[index + 1 :]
    ):
        raise ValueError("Una misma imagen aparece en más de un subconjunto.")
    return split_samples


def _validate_staged_dataset(stage: Path, split_samples: dict[str, list[Sample]]) -> None:
    for split in SPLITS:
        image_dir = stage / "images" / split
        label_dir = stage / "labels" / split
        images = {
            path.stem
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        }
        labels = {path.stem for path in label_dir.glob("*.txt") if path.is_file()}
        expected = {sample.output_stem for sample in split_samples[split]}
        if images != expected or labels != expected:
            raise ValueError(
                f"Integridad fallida en {split}: "
                f"imágenes={len(images)}, etiquetas={len(labels)}, esperadas={len(expected)}."
            )

        for sample in split_samples[split]:
            output_image = image_dir / f"{sample.output_stem}{sample.image_path.suffix.lower()}"
            output_label = label_dir / f"{sample.output_stem}.txt"
            if not output_image.is_file() or not output_label.is_file():
                raise ValueError(f"Falta el par de archivos para {sample.output_stem}.")
            output_ids = {
                int(line.split()[0])
                for line in output_label.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            if not output_ids <= set(range(len(CLASS_NAMES))):
                raise ValueError(f"ID de clase no compatible con RE/RGN: {output_label}.")


def _write_data_yaml(path: Path) -> None:
    lines = [
        f"path: {OUTPUT_DIR}",
        "train: images/train",
        "val: images/valid",
        "test: images/test",
        "",
        "names:",
    ]
    lines.extend(
        f"  {CLASS_IDS[category]}: {name}"
        for category, name in zip(CATEGORIES, CLASS_NAMES)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _audit_reference_dataset(dataset_name: str) -> None:
    root = PROJECT_ROOT / "datasets" / dataset_name
    split_roots = {}
    split_counts = {}
    image_counts = {}
    augmented_counts = {}
    for split in SPLITS:
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Falta un subconjunto de {dataset_name}: {split}.")
        image_paths = [
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
        images = {path.stem for path in image_paths}
        labels = {path.stem for path in label_dir.glob("*.txt") if path.is_file()}
        if images != labels:
            raise ValueError(
                f"{dataset_name}/{split} tiene asociaciones incompletas: "
                f"{len(images - labels)} imágenes sin etiqueta y "
                f"{len(labels - images)} etiquetas huérfanas."
            )
        split_roots[split] = {
            re.sub(r"_aug_\d+$", "", stem) for stem in images
        }
        split_counts[split] = len(split_roots[split])
        image_counts[split] = len(image_paths)
        augmented_counts[split] = sum(
            bool(re.search(r"_aug_\d+$", path.stem)) for path in image_paths
        )

    denominator = sum(split_counts.values())
    percentages = {
        split: 100 * split_counts[split] / denominator for split in SPLITS
    }
    image_denominator = sum(image_counts.values())
    image_percentages = {
        split: 100 * image_counts[split] / image_denominator for split in SPLITS
    }
    overlaps = {
        f"{left}-{right}": len(split_roots[left] & split_roots[right])
        for index, left in enumerate(SPLITS)
        for right in SPLITS[index + 1 :]
    }
    print(
        f"Referencia {dataset_name} (archivos): "
        + ", ".join(
            f"{split}={image_counts[split]} ({image_percentages[split]:.2f}%, "
            f"{augmented_counts[split]} aumentadas)"
            for split in SPLITS
        )
    )
    print(
        f"  raíces originales (sin copias _aug_N): "
        + ", ".join(
            f"{split}={split_counts[split]} ({percentages[split]:.2f}%)"
            for split in SPLITS
        )
    )
    nonzero_overlaps = {pair: count for pair, count in overlaps.items() if count}
    if nonzero_overlaps:
        print(
            f"  ADVERTENCIA: raíces de imagen repetidas entre subconjuntos: "
            f"{nonzero_overlaps}"
        )


def _print_summary(split_samples: dict[str, list[Sample]]) -> None:
    total = sum(len(split_samples[split]) for split in SPLITS)
    ignored_boxes = sum(
        sample.ignored_boxes for samples in split_samples.values() for sample in samples
    )
    empty_labels = sum(
        not sample.label_lines for samples in split_samples.values() for sample in samples
    )
    print(f"\nDataset generado: {OUTPUT_DIR}")
    print(f"Total de imágenes: {total}; total de etiquetas: {total}")
    print(f"Cajas m4 excluidas: {ignored_boxes}; etiquetas vacías resultantes: {empty_labels}")
    for split in SPLITS:
        count = len(split_samples[split])
        print(f"{split}: imágenes={count}, etiquetas={count} ({100 * count / total:.2f}%)")
        by_category = Counter(sample.category for sample in split_samples[split])
        print("  por categoría de origen:", dict(sorted(by_category.items())))


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"El destino ya existe y no se sobrescribirá: {OUTPUT_DIR}"
        )
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"No existe el dataset RGB original: {SOURCE_DIR}")

    samples = _collect_samples()
    split_samples = _split_samples(samples)
    _audit_reference_dataset(REFERENCE_DATASETS[0])
    _audit_reference_dataset(REFERENCE_DATASETS[1])

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{OUTPUT_DIR.name}.", dir=OUTPUT_DIR.parent
    ) as temporary_directory:
        stage = Path(temporary_directory) / "dataset"
        for split in SPLITS:
            (stage / "images" / split).mkdir(parents=True)
            (stage / "labels" / split).mkdir(parents=True)

        for split, split_records in split_samples.items():
            for sample in split_records:
                image_destination = (
                    stage
                    / "images"
                    / split
                    / f"{sample.output_stem}{sample.image_path.suffix.lower()}"
                )
                label_destination = stage / "labels" / split / f"{sample.output_stem}.txt"
                shutil.copy2(sample.image_path, image_destination)
                label_destination.write_text(
                    "".join(f"{line}\n" for line in sample.label_lines),
                    encoding="utf-8",
                )

        _write_data_yaml(stage / "data.yaml")
        _validate_staged_dataset(stage, split_samples)
        if OUTPUT_DIR.exists():
            raise FileExistsError(
                f"El destino apareció durante la preparación y no se sobrescribirá: {OUTPUT_DIR}"
            )
        (stage).rename(OUTPUT_DIR)

    _print_summary(split_samples)


if __name__ == "__main__":
    main()
