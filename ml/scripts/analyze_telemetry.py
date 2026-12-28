#!/usr/bin/env python3
"""Analiza los CSV de telemetría (Sección 7.2) y genera métricas/gráficas de Fase 5."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class TelemetrySummary:
    sample_count: int
    duration_min: float
    pss_avg_mb: float
    pss_peak_mb: float
    pss_slope_mb_per_min: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    infer_p50_ms: float
    infer_p95_ms: float
    batt_max_c: float
    ambient_c: float
    delta_temp_c: float
    batt_drain_pct_per_hour: Optional[float]
    survival_rows: int
    passed_4gb_criteria: bool
    failures: List[str]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((len(sorted_vals) - 1) * q))
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return float(sorted_vals[idx])


def _linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return (num / den) if den > 1e-9 else 0.0


def analyze_csv_files(csv_paths: Sequence[Path], p95_limit_ms: float = 280.0) -> Tuple[TelemetrySummary, dict]:
    """Procesa uno o varios CSV de sesión y evalúa la matriz de aceptación (Sección 7.3)."""
    t_mins: List[float] = []
    pss_vals: List[float] = []
    e2e_vals: List[float] = []
    infer_vals: List[float] = []
    batt_c_vals: List[float] = []
    ambient_vals: List[float] = []
    batt_pcts: List[int] = []
    survival_rows = 0

    t0_ms: Optional[int] = None
    for path in csv_paths:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = int(float(row["ts_ms"]))
                if t0_ms is None:
                    t0_ms = ts
                t_mins.append((ts - t0_ms) / 60_000.0)
                pss_vals.append(float(row["pss_mb"]))
                e2e_vals.append(float(row["e2e_ms"]))
                infer_vals.append(float(row["infer_ms"]))
                batt_c_vals.append(float(row["batt_c"]))
                ambient_vals.append(float(row["ambient_c"]))
                pct = int(float(row["batt_pct"]))
                if 0 <= pct <= 100:
                    batt_pcts.append(pct)
                if row.get("state") == "ACTIVE_SURVIVAL":
                    survival_rows += 1

    if not pss_vals:
        raise ValueError("Los archivos CSV no contienen filas de telemetría.")

    duration_min = max(t_mins[-1] - t_mins[0], 1.0 / 60.0)
    pss_avg = sum(pss_vals) / len(pss_vals)
    pss_peak = max(pss_vals)
    pss_slope = _linear_slope(t_mins, pss_vals)

    e2e_sorted = sorted(e2e_vals)
    infer_sorted = sorted(infer_vals)
    e2e_p50 = _percentile(e2e_sorted, 0.50)
    e2e_p95 = _percentile(e2e_sorted, 0.95)
    infer_p50 = _percentile(infer_sorted, 0.50)
    infer_p95 = _percentile(infer_sorted, 0.95)

    batt_max = max(batt_c_vals)
    ambient_avg = sum(ambient_vals) / len(ambient_vals)
    delta_t = batt_c_vals[-1] - ambient_avg

    drain_pct_h: Optional[float] = None
    if len(batt_pcts) >= 2 and duration_min >= 0.5:
        drain_pct_h = ((batt_pcts[0] - batt_pcts[-1]) / duration_min) * 60.0

    failures: List[str] = []
    if pss_avg > 160.0:
        failures.append(f"PSS promedio {pss_avg:.1f} MB > 160.0 MB")
    if pss_peak >= 180.0:
        failures.append(f"PSS pico {pss_peak:.1f} MB >= 180.0 MB")
    if pss_slope > 0.5:
        failures.append(f"Pendiente PSS {pss_slope:.2f} MB/min > 0.5 MB/min")
    if e2e_p95 >= p95_limit_ms:
        failures.append(f"Latencia e2e p95 {e2e_p95:.1f} ms >= {p95_limit_ms:.1f} ms")
    if batt_max > 42.0:
        failures.append(f"Temperatura batería {batt_max:.1f} °C > 42.0 °C")
    if drain_pct_h is not None and drain_pct_h > 12.0:
        failures.append(f"Consumo batería {drain_pct_h:.1f} %/h > 12.0 %/h")

    summary = TelemetrySummary(
        sample_count=len(pss_vals),
        duration_min=round(duration_min, 2),
        pss_avg_mb=round(pss_avg, 2),
        pss_peak_mb=round(pss_peak, 2),
        pss_slope_mb_per_min=round(pss_slope, 4),
        e2e_p50_ms=round(e2e_p50, 2),
        e2e_p95_ms=round(e2e_p95, 2),
        infer_p50_ms=round(infer_p50, 2),
        infer_p95_ms=round(infer_p95, 2),
        batt_max_c=round(batt_max, 2),
        ambient_c=round(ambient_avg, 2),
        delta_temp_c=round(delta_t, 2),
        batt_drain_pct_per_hour=round(drain_pct_h, 2) if drain_pct_h is not None else None,
        survival_rows=survival_rows,
        passed_4gb_criteria=len(failures) == 0,
        failures=failures,
    )
    series = {
        "t_mins": t_mins,
        "pss_vals": pss_vals,
        "e2e_vals": e2e_vals,
        "batt_c_vals": batt_c_vals,
    }
    return summary, series


def generate_charts(series: dict, summary: TelemetrySummary, out_dir: Path) -> List[Path]:
    """Genera gráficas PNG si matplotlib está disponible."""
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        print("[INFO] matplotlib no instalado; se omiten PNGs (summary.json generado).")
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    # 1. Estabilidad de RAM (PSS MB vs tiempo)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(series["t_mins"], series["pss_vals"], label="Total PSS (MB)")
    ax.axhline(160.0, color="orange", linestyle="--", label="Meta 160 MB")
    ax.axhline(180.0, color="red", linestyle=":", label="Límite 180 MB")
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel("PSS (MB)")
    ax.set_title("Estabilidad de Memoria RAM en 4 GB")
    ax.legend()
    ram_png = out_dir / "ram_stability.png"
    fig.savefig(ram_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(ram_png)

    # 2. Distribución de latencia e2e_ms
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(series["e2e_vals"], bins=30, color="#1976D2", alpha=0.85)
    ax.axvline(summary.e2e_p50_ms, color="green", linestyle="--", label=f"p50={summary.e2e_p50_ms:.1f}ms")
    ax.axvline(summary.e2e_p95_ms, color="red", linestyle="--", label=f"p95={summary.e2e_p95_ms:.1f}ms")
    ax.set_xlabel("Latencia e2e (ms)")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución de Latencia Extremo a Extremo")
    ax.legend()
    lat_png = out_dir / "latency_distribution.png"
    fig.savefig(lat_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(lat_png)

    # 3. Curva térmica
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(series["t_mins"], series["batt_c_vals"], color="#E65100", label="Temp Batería (°C)")
    ax.axhline(40.0, color="orange", linestyle="--", label="SURVIVAL (40 °C)")
    ax.axhline(42.0, color="red", linestyle=":", label="Tope 42 °C")
    ax.set_xlabel("Tiempo (min)")
    ax.set_ylabel("Temperatura (°C)")
    ax.set_title("Curva Térmica")
    ax.legend()
    therm_png = out_dir / "thermal_curve.png"
    fig.savefig(therm_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(therm_png)

    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analizar telemetría CSV de Alerta Peatonal (Fase 5)")
    parser.add_argument("csv_files", nargs="+", type=Path, help="Archivos telemetry_session.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("ml/reports"), help="Directorio de salida")
    parser.add_argument("--p95-limit-ms", type=float, default=280.0, help="220 (Baja-A) o 280 (Baja-B)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary, series = analyze_csv_files(args.csv_files, p95_limit_ms=args.p95_limit_ms)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(asdict(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    charts = generate_charts(series, summary, args.out_dir)
    print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))
    print(f"[OK] Resumen en {summary_path} | Gráficas generadas: {len(charts)}")
    if not summary.passed_4gb_criteria:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
