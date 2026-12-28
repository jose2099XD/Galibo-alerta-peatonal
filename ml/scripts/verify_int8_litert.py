#!/usr/bin/env python3
"""Valida Gate 3 (FP32 vs INT8, Recall obstaculo_aereo, tamaño) y genera model_contract.json."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_CLASSES_CONTRACT: Dict[str, Dict[str, Any]] = {
    "0": {"name": "obstaculo_aereo", "metric": "MAX_DIM_UPPER_ROI", "warn": 0.16, "danger": 0.28},
    "1": {"name": "poste_columna", "metric": "HEIGHT", "warn": 0.42, "danger": 0.68},
    "2": {"name": "vehiculo", "metric": "SQRT_AREA", "warn": 0.38, "danger": 0.58},
    "3": {"name": "peaton", "metric": "HEIGHT", "warn": 0.42, "danger": 0.68},
}


@dataclass(frozen=True)
class Gate3Report:
    fp32_map50: float
    int8_map50: float
    map50_drop: float
    aerial_recall: float
    tflite_size_mb: float
    latency_ms: float
    passed: bool
    reasons: List[str]


def inspect_tflite_and_build_contract(
    tflite_path: Path,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    max_detections: int = 20,
) -> Tuple[Dict[str, Any], float]:
    """Inspecciona tensores reales del .tflite con LiteRT/TFLite y construye model_contract.json."""
    import numpy as np  # noqa: WPS433

    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
    except ImportError:
        import tensorflow as tf  # type: ignore

        Interpreter = tf.lite.Interpreter

    interpreter = Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    in_shape = [int(x) for x in in_details["shape"]]
    out_shape = [int(x) for x in out_details["shape"]]
    in_dtype = np.dtype(in_details["dtype"]).name.upper()
    input_size = in_shape[1] if len(in_shape) >= 3 else 320

    if len(out_shape) == 3 and out_shape[2] == 6:
        output_layout = "E2E_XYXY_SCORE_CLASS"
    else:
        output_layout = "CHANNELS_FIRST_ANCHORS"

    input_norm = [0.0, 1.0] if in_dtype == "FLOAT32" else [0.0, 255.0]

    dummy = np.zeros(in_shape, dtype=in_details["dtype"])
    t0 = time.perf_counter()
    interpreter.set_tensor(in_details["index"], dummy)
    interpreter.invoke()
    _ = interpreter.get_tensor(out_details["index"])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    contract = {
        "version": 1,
        "input_size": input_size,
        "input_dtype": in_dtype,
        "input_norm": input_norm,
        "output_layout": output_layout,
        "output_shape": out_shape,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "max_detections": max_detections,
        "classes": DEFAULT_CLASSES_CONTRACT,
    }
    return contract, latency_ms


def evaluate_gate3(
    fp32_map50: float,
    int8_map50: float,
    aerial_recall: float,
    tflite_size_mb: float,
    latency_ms: float,
    max_drop: float = 0.03,
    min_aerial_recall: float = 0.80,
    max_size_mb: float = 3.5,
) -> Gate3Report:
    """Evalúa los criterios cuantitativos obligatorios de Gate 3."""
    drop = fp32_map50 - int8_map50
    reasons: List[str] = []
    if drop >= max_drop:
        reasons.append(f"Caída mAP@0.5 FP32->INT8 demasiado alta: {drop:.4f} >= {max_drop:.4f}")
    if aerial_recall < min_aerial_recall:
        reasons.append(f"Recall obstaculo_aereo insuficiente: {aerial_recall:.4f} < {min_aerial_recall:.4f}")
    if tflite_size_mb > max_size_mb:
        reasons.append(f"Tamaño .tflite excede límite: {tflite_size_mb:.2f} MB > {max_size_mb:.2f} MB")

    return Gate3Report(
        fp32_map50=fp32_map50,
        int8_map50=int8_map50,
        map50_drop=drop,
        aerial_recall=aerial_recall,
        tflite_size_mb=tflite_size_mb,
        latency_ms=latency_ms,
        passed=len(reasons) == 0,
        reasons=reasons,
    )


def run_yolo_test_eval(model_path: Path, data_yaml: Path, imgsz: int = 320) -> Tuple[float, float]:
    """Ejecuta validación en el split test de Ultralytics y devuelve (mAP@0.5, Recall clase 0)."""
    from ultralytics import YOLO  # noqa: WPS433

    model = YOLO(str(model_path))
    metrics = model.val(data=str(data_yaml), split="test", imgsz=imgsz, verbose=False)
    map50 = float(metrics.box.map50)
    # Recall por clase: índice 0 = obstaculo_aereo
    r_per_class = getattr(metrics.box, "r", None)
    aerial_recall = float(r_per_class[0]) if r_per_class is not None and len(r_per_class) > 0 else 0.0
    return map50, aerial_recall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verificar modelo INT8 y generar model_contract.json")
    parser.add_argument("--tflite", type=Path, required=True, help="Ruta a detector_320_int8.tflite")
    parser.add_argument("--fp32-pt", type=Path, default=None, help="Ruta al checkpoint FP32 (.pt)")
    parser.add_argument("--data-yaml", type=Path, default=None, help="Ruta a data.yaml con split test")
    parser.add_argument("--contract-out", type=Path, required=True, help="Salida model_contract.json")
    parser.add_argument("--skip-eval", action="store_true", help="Solo inspeccionar tensores y generar contrato")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.tflite.exists():
        raise SystemExit(f"No existe el modelo: {args.tflite}")

    size_mb = args.tflite.stat().st_size / (1024.0 * 1024.0)
    contract, latency_ms = inspect_tflite_and_build_contract(args.tflite)

    args.contract_out.parent.mkdir(parents=True, exist_ok=True)
    args.contract_out.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[CONTRATO] Escrito en {args.contract_out} | shape={contract['output_shape']} | layout={contract['output_layout']}")

    if args.skip_eval:
        print(f"[INFO] Tamaño={size_mb:.2f} MB | Inferencia CPU dummy={latency_ms:.2f} ms")
        return

    if args.fp32_pt is None or args.data_yaml is None:
        raise SystemExit("Debes especificar --fp32-pt y --data-yaml (o usar --skip-eval).")

    fp32_map50, _ = run_yolo_test_eval(args.fp32_pt, args.data_yaml, imgsz=contract["input_size"])
    int8_map50, aerial_recall = run_yolo_test_eval(args.tflite, args.data_yaml, imgsz=contract["input_size"])

    report = evaluate_gate3(fp32_map50, int8_map50, aerial_recall, size_mb, latency_ms)
    print(
        f"[GATE 3] FP32 mAP50={report.fp32_map50:.4f} | INT8 mAP50={report.int8_map50:.4f} | "
        f"Drop={report.map50_drop:.4f} | Recall(obstaculo_aereo)={report.aerial_recall:.4f} | "
        f"Size={report.tflite_size_mb:.2f} MB"
    )
    if not report.passed:
        for reason in report.reasons:
            print(f"  [FAIL] {reason}")
        raise SystemExit(1)
    print("[GATE 3 PASSED]")


if __name__ == "__main__":
    main()
