#!/usr/bin/env python3
"""Prepara el dataset híbrido de 4 clases para Alerta Peatonal (Fase 3).

Combina:
1. Subconjunto público curado (COCO 2017 / YOLO remapeado) para peatón, vehículo y poste_columna.
2. Videos/fotos propios grabados a altura de pecho (~1.3 m), extrayendo frames espaciados
   (>= 2.0 s) y filtrando desenfoque por varianza del Laplaciano.
3. Split 70% train / 15% val / 15% test agrupado por recorrido/calle (cero fuga de datos).
4. Selección de 200 imágenes representativas de train para calibración PTQ INT8.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

TARGET_CLASSES: Dict[int, str] = {
    0: "obstaculo_aereo",
    1: "poste_columna",
    2: "vehiculo",
    3: "peaton",
}

# Mapeo COCO80 -> 4 clases peatonales
COCO_TO_PEDESTRIAN: Dict[int, int] = {
    0: 3,   # person -> peaton
    2: 2,   # car -> vehiculo
    3: 2,   # motorcycle -> vehiculo
    5: 2,   # bus -> vehiculo
    7: 2,   # truck -> vehiculo
    9: 1,   # traffic light -> poste_columna
    10: 1,  # fire hydrant -> poste_columna
    11: 1,  # stop sign -> poste_columna
    12: 1,  # parking meter -> poste_columna
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class DatasetItem:
    """Elemento de imagen + etiqueta asociada a un grupo/recorrido."""

    image_path: Path
    label_path: Optional[Path]
    group_id: str


def laplacian_variance(gray_or_bgr_image) -> float:
    """Calcula la varianza del Laplaciano para medir nitidez sin dependencias externas pesadas."""
    import cv2  # noqa: WPS433

    if gray_or_bgr_image.ndim == 3:
        gray = cv2.cvtColor(gray_or_bgr_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_or_bgr_image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_frames_from_videos(
    videos_dir: Path,
    out_images_dir: Path,
    min_interval_sec: float = 2.0,
    blur_threshold: float = 80.0,
) -> List[DatasetItem]:
    """Extrae fotogramas espaciados >= min_interval_sec y descarta frames borrosos."""
    import cv2  # noqa: WPS433

    out_images_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[DatasetItem] = []

    video_exts = {".mp4", ".mov", ".mkv", ".avi"}
    videos = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in video_exts)
    for video_path in videos:
        group_id = f"walk_{video_path.stem}"
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[WARN] No se pudo abrir video: {video_path}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_step = max(1, int(round(fps * min_interval_sec)))
        frame_idx = 0
        saved = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % frame_step == 0:
                    sharpness = laplacian_variance(frame)
                    if sharpness >= blur_threshold:
                        out_name = f"{group_id}_f{frame_idx:06d}.jpg"
                        out_path = out_images_dir / out_name
                        cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        extracted.append(DatasetItem(image_path=out_path, label_path=None, group_id=group_id))
                        saved += 1
                frame_idx += 1
        finally:
            cap.release()

        print(f"[VIDEO] {video_path.name}: {saved} frames nítidos extraídos (grupo={group_id})")

    return extracted


def remap_yolo_label_file(
    src_label: Path,
    dst_label: Path,
    class_map: Dict[int, int],
) -> int:
    """Remapea un archivo de etiquetas YOLO según class_map. Devuelve cantidad de cajas válidas."""
    if not src_label.exists():
        dst_label.write_text("", encoding="utf-8")
        return 0

    lines_out: List[str] = []
    for raw_line in src_label.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        src_cls = int(float(parts[0]))
        if src_cls not in class_map:
            continue
        new_cls = class_map[src_cls]
        lines_out.append(" ".join([str(new_cls), *parts[1:5]]))

    dst_label.write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")
    return len(lines_out)


def collect_labeled_items(
    images_dir: Path,
    labels_dir: Optional[Path] = None,
    default_group_prefix: str = "public",
) -> List[DatasetItem]:
    """Recolecta imágenes y deduce group_id por prefijo de recorrido/subcarpeta para evitar fuga."""
    items: List[DatasetItem] = []
    if not images_dir.exists():
        return items

    for img_path in sorted(images_dir.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = img_path.relative_to(images_dir)
        if len(rel.parts) > 1:
            group_id = f"{default_group_prefix}_{rel.parts[0]}"
        else:
            # Agrupar por prefijo antes del último '_' si existe (ej. calleA_001.jpg -> calleA)
            stem_parts = img_path.stem.rsplit("_", 1)
            prefix = stem_parts[0] if len(stem_parts) == 2 else img_path.stem
            group_id = f"{default_group_prefix}_{prefix}"

        lbl_path: Optional[Path] = None
        if labels_dir is not None:
            candidate = (labels_dir / rel).with_suffix(".txt")
            if candidate.exists():
                lbl_path = candidate
        items.append(DatasetItem(image_path=img_path, label_path=lbl_path, group_id=group_id))
    return items


def group_split_items(
    items: Sequence[DatasetItem],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[DatasetItem]]:
    """Divide elementos en train/val/test garantizando cero data leakage entre grupos."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Ratios inválidos: train_ratio + val_ratio debe ser < 1.0")

    grouped: Dict[str, List[DatasetItem]] = defaultdict(list)
    for item in items:
        grouped[item.group_id].append(item)

    groups = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)

    total = len(items)
    target_train = int(round(total * train_ratio))
    target_val = int(round(total * val_ratio))

    splits: Dict[str, List[DatasetItem]] = {"train": [], "val": [], "test": []}
    for g in groups:
        g_items = grouped[g]
        if len(splits["train"]) < target_train:
            splits["train"].extend(g_items)
        elif len(splits["val"]) < target_val:
            splits["val"].extend(g_items)
        else:
            splits["test"].extend(g_items)

    return splits


def prelabel_with_yolo(
    items: Iterable[DatasetItem],
    out_labels_dir: Path,
    weights: str = "yolo11n.pt",
    conf: float = 0.30,
) -> None:
    """Pre-etiqueta frames propios con modelo base COCO para auditoría humana en CVAT/Roboflow."""
    from ultralytics import YOLO  # noqa: WPS433

    out_labels_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)
    for item in items:
        results = model.predict(source=str(item.image_path), imgsz=640, conf=conf, verbose=False)
        lines: List[str] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            cls_list = boxes.cls.tolist()
            xywhn_list = boxes.xywhn.tolist()
            for cls_f, (cx, cy, w, h) in zip(cls_list, xywhn_list):
                src_cls = int(cls_f)
                if src_cls in COCO_TO_PEDESTRIAN:
                    dst_cls = COCO_TO_PEDESTRIAN[src_cls]
                    lines.append(f"{dst_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        lbl_file = out_labels_dir / f"{item.image_path.stem}.txt"
        lbl_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_dataset_structure(
    splits: Dict[str, List[DatasetItem]],
    output_dir: Path,
    calib_count: int = 200,
    seed: int = 42,
    remap_coco_labels: bool = False,
) -> Path:
    """Copia imágenes/etiquetas a estructura YOLO, crea subconjunto de calibración y data.yaml."""
    for split_name, split_items in splits.items():
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for item in split_items:
            uid = hashlib.md5(str(item.image_path).encode("utf-8")).hexdigest()[:6]
            dst_stem = f"{item.image_path.stem}_{uid}"
            dst_img = img_out / f"{dst_stem}{item.image_path.suffix.lower()}"
            dst_lbl = lbl_out / f"{dst_stem}.txt"

            shutil.copy2(item.image_path, dst_img)
            if item.label_path is not None and item.label_path.exists():
                if remap_coco_labels:
                    remap_yolo_label_file(item.label_path, dst_lbl, COCO_TO_PEDESTRIAN)
                else:
                    shutil.copy2(item.label_path, dst_lbl)
            else:
                dst_lbl.write_text("", encoding="utf-8")

    # Subconjunto de calibración INT8 (200 imágenes representativas de train)
    train_imgs = sorted((output_dir / "images" / "train").glob("*"))
    calib_dir = output_dir / "images" / "calib"
    calib_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    calib_sample = rng.sample(train_imgs, min(calib_count, len(train_imgs)))
    for p in calib_sample:
        shutil.copy2(p, calib_dir / p.name)

    data_yaml = output_dir / "data.yaml"
    yaml_content = "\n".join([
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "nc: 4",
        "names:",
        *(f"  {cid}: {cname}" for cid, cname in TARGET_CLASSES.items()),
        "",
    ])
    data_yaml.write_text(yaml_content, encoding="utf-8")
    return data_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preparar dataset híbrido Alerta Peatonal (Fase 3)")
    parser.add_argument("--public-images", type=Path, default=None, help="Carpeta con imágenes públicas")
    parser.add_argument("--public-labels", type=Path, default=None, help="Carpeta con etiquetas públicas")
    parser.add_argument("--remap-public-coco", action="store_true", help="Remapear IDs COCO80 a 4 clases")
    parser.add_argument("--local-images", type=Path, default=None, help="Carpeta con imágenes propias ya auditadas")
    parser.add_argument("--local-labels", type=Path, default=None, help="Carpeta con etiquetas propias")
    parser.add_argument("--local-videos", type=Path, default=None, help="Carpeta con videos a altura de pecho")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directorio destino del dataset YOLO")
    parser.add_argument("--min-interval-sec", type=float, default=2.0, help="Segundos mínimos entre frames")
    parser.add_argument("--blur-threshold", type=float, default=80.0, help="Umbral mínimo varianza Laplaciana")
    parser.add_argument("--calib-count", type=int, default=200, help="Imágenes para calibración INT8")
    parser.add_argument("--prelabel", action="store_true", help="Pre-etiquetar frames extraídos con YOLO11n")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_items: List[DatasetItem] = []

    if args.public_images is not None:
        pub_items = collect_labeled_items(args.public_images, args.public_labels, "public")
        print(f"[PUBLIC] Recolectadas {len(pub_items)} imágenes públicas")
        all_items.extend(pub_items)

    if args.local_images is not None:
        loc_items = collect_labeled_items(args.local_images, args.local_labels, "local")
        print(f"[LOCAL] Recolectadas {len(loc_items)} imágenes locales")
        all_items.extend(loc_items)

    if args.local_videos is not None:
        extracted_dir = args.output_dir / "_raw_extracted"
        vid_items = extract_frames_from_videos(
            args.local_videos,
            extracted_dir / "images",
            min_interval_sec=args.min_interval_sec,
            blur_threshold=args.blur_threshold,
        )
        if args.prelabel and vid_items:
            prelabel_with_yolo(vid_items, extracted_dir / "labels")
            vid_items = [
                DatasetItem(
                    image_path=it.image_path,
                    label_path=(extracted_dir / "labels" / f"{it.image_path.stem}.txt"),
                    group_id=it.group_id,
                )
                for it in vid_items
            ]
        all_items.extend(vid_items)

    if not all_items:
        raise SystemExit("No se encontraron imágenes ni videos de entrada.")

    splits = group_split_items(all_items, seed=args.seed)
    data_yaml = write_dataset_structure(
        splits=splits,
        output_dir=args.output_dir,
        calib_count=args.calib_count,
        seed=args.seed,
        remap_coco_labels=args.remap_public_coco,
    )
    print(
        f"[OK] Dataset listo en {args.output_dir} | "
        f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}, "
        f"yaml={data_yaml}"
    )


if __name__ == "__main__":
    main()
