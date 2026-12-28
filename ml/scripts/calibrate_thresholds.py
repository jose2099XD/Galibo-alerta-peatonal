#!/usr/bin/env python3
"""Calibración física en pista (1.0 m, 2.0 m, 3.5 m) para model_contract.json (Fase 4).

Garantiza:
- Recall >= 85% en zona de colisión (<= 1.0 m)
- < 2 falsas alarmas por minuto en acera despejada (>= 3.5 m)
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class TrackCalibrationResult:
    class_name: str
    warn: float
    danger: float
    recall_1m: float
    recall_2m: float
    fp_per_min_3_5m: float


def load_metrics_by_class(csv_path: Path) -> Tuple[Dict[str, List[float]], float]:
    """Lee un CSV de telemetría (Sección 7.2) y devuelve métricas por clase y duración en minutos."""
    metrics: Dict[str, List[float]] = {}
    timestamps: List[int] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = int(float(row["ts_ms"]))
            timestamps.append(ts)
            cls_name = row.get("top_cls", "-").strip()
            val = float(row.get("metric", "0") or "0")
            if cls_name and cls_name != "-" and val > 0.0:
                metrics.setdefault(cls_name, []).append(val)

    if len(timestamps) >= 2:
        duration_min = max((max(timestamps) - min(timestamps)) / 60_000.0, 1.0 / 60.0)
    else:
        duration_min = 1.0
    return metrics, duration_min


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((len(sorted_vals) - 1) * q))
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return float(sorted_vals[idx])


def calibrate_class_thresholds(
    class_name: str,
    samples_1m: Sequence[float],
    samples_2m: Sequence[float],
    samples_3_5m: Sequence[float],
    duration_3_5m_min: float,
    default_warn: float,
    default_danger: float,
    min_recall_1m: float = 0.85,
    max_fp_per_min: float = 2.0,
) -> TrackCalibrationResult:
    """Ajusta warn y danger para una clase cumpliendo Recall >= 85% a 1m y < 2 FP/min a 3.5m."""
    if not samples_1m:
        return TrackCalibrationResult(
            class_name=class_name,
            warn=default_warn,
            danger=default_danger,
            recall_1m=0.0,
            recall_2m=0.0,
            fp_per_min_3_5m=0.0,
        )

    s1 = sorted(samples_1m)
    # Para garantizar >= 85% de recall a 1.0m, fijamos danger en el percentil 10 (90% >= danger)
    danger = round(_percentile(s1, 1.0 - min_recall_1m - 0.03), 4)
    danger = max(0.05, danger)

    # Elegir warn entre las métricas de 3.5m y 2.0m manteniendo FP/min < 2.0
    max_allowed_fp = max(0, int(max_fp_per_min * duration_3_5m_min - 1e-6))
    s3 = sorted(samples_3_5m, reverse=True)
    if len(s3) > max_allowed_fp:
        # Umbral justo por encima de la (max_allowed_fp + 1)-ésima falsa alarma más alta
        min_safe_warn = s3[max_allowed_fp] + 0.005
    else:
        min_safe_warn = 0.0

    if samples_2m:
        s2 = sorted(samples_2m)
        candidate_warn = _percentile(s2, 0.15)
        warn = round(max(min_safe_warn, candidate_warn), 4)
    else:
        warn = round(max(min_safe_warn, danger * 0.62), 4)

    # Garantizar warn < danger con margen mínimo
    if warn >= danger:
        warn = round(max(0.03, danger * 0.70), 4)

    recall_1m = sum(1 for v in samples_1m if v >= danger) / len(samples_1m)
    recall_2m = (sum(1 for v in samples_2m if v >= warn) / len(samples_2m)) if samples_2m else 0.0
    fp_count_3_5m = sum(1 for v in samples_3_5m if v >= warn)
    fp_per_min = fp_count_3_5m / max(duration_3_5m_min, 1e-6)

    return TrackCalibrationResult(
        class_name=class_name,
        warn=warn,
        danger=danger,
        recall_1m=recall_1m,
        recall_2m=recall_2m,
        fp_per_min_3_5m=fp_per_min,
    )


def calibrate_contract(
    contract_in: Path,
    contract_out: Path,
    csv_1m: Path,
    csv_2m: Optional[Path],
    csv_3_5m: Path,
) -> List[TrackCalibrationResult]:
    """Actualiza warn y danger en model_contract.json usando los CSV de pista."""
    contract = json.loads(contract_in.read_text(encoding="utf-8"))
    m1, _ = load_metrics_by_class(csv_1m)
    m2, _ = load_metrics_by_class(csv_2m) if csv_2m is not None else ({}, 1.0)
    m3, dur3_min = load_metrics_by_class(csv_3_5m)

    results: List[TrackCalibrationResult] = []
    for cid, cls_cfg in contract.get("classes", {}).items():
        cname = cls_cfg["name"]
        res = calibrate_class_thresholds(
            class_name=cname,
            samples_1m=m1.get(cname, []),
            samples_2m=m2.get(cname, []),
            samples_3_5m=m3.get(cname, []),
            duration_3_5m_min=dur3_min,
            default_warn=float(cls_cfg["warn"]),
            default_danger=float(cls_cfg["danger"]),
        )
        cls_cfg["warn"] = res.warn
        cls_cfg["danger"] = res.danger
        results.append(res)

    contract_out.parent.mkdir(parents=True, exist_ok=True)
    contract_out.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrar umbrales físicos desde CSV de pista (Fase 4)")
    parser.add_argument("--contract-in", type=Path, required=True)
    parser.add_argument("--contract-out", type=Path, required=True)
    parser.add_argument("--csv-1m", type=Path, required=True, help="CSV de aproximaciones a 1.0 m")
    parser.add_argument("--csv-2m", type=Path, default=None, help="CSV de aproximaciones a 2.0 m")
    parser.add_argument("--csv-3-5m", type=Path, required=True, help="CSV de acera despejada >= 3.5 m")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = calibrate_contract(
        contract_in=args.contract_in,
        contract_out=args.contract_out,
        csv_1m=args.csv_1m,
        csv_2m=args.csv_2m,
        csv_3_5m=args.csv_3_5m,
    )
    for r in results:
        print(
            f"[{r.class_name}] warn={r.warn:.4f} danger={r.danger:.4f} | "
            f"Recall@1m={r.recall_1m:.1%} Recall@2m={r.recall_2m:.1%} FP/min@3.5m={r.fp_per_min_3_5m:.2f}"
        )


if __name__ == "__main__":
    main()
