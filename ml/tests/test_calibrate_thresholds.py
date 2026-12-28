import json
import sys
import tempfile
import unittest
from pathlib import Path

ML_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(ML_SCRIPTS))

from calibrate_thresholds import calibrate_contract  # noqa: E402


def _write_csv(path: Path, rows: list[tuple[int, str, float]]) -> None:
    header = (
        "ts_ms,device,total_ram_mb,avail_ram_mb,pss_mb,ambient_c,state,threads,fps,"
        "infer_ms,e2e_ms,batt_c,thermal_status,batt_pct,top_cls,metric,sector,zone,alert\n"
    )
    lines = [header]
    for ts, cls_name, metric in rows:
        lines.append(
            f"{ts},TestPhone,3700,800,140.0,25.0,ACTIVE_BALANCED,4,5.0,80.0,110.0,32.0,NONE,90,"
            f"{cls_name},{metric:.4f},CENTER,SAFE,false\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


class TestCalibrateThresholds(unittest.TestCase):
    def test_calibrates_contract_meeting_recall_and_fp_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract_in = Path(__file__).resolve().parents[2] / "contracts" / "model_contract.json"
            contract_out = root / "calibrated_contract.json"

            # 15 muestras a 1.0 m, 15 a 2.0 m, y 2 minutos a 3.5 m con métricas bajas
            rows_1m = [(1000 + i * 200, "peaton", 0.65 + (i % 5) * 0.03) for i in range(15)]
            rows_2m = [(2000 + i * 200, "peaton", 0.40 + (i % 4) * 0.02) for i in range(15)]
            rows_3_5m = [(i * 10_000, "peaton", 0.18 + (i % 3) * 0.02) for i in range(13)]  # 120s = 2 min

            c1 = root / "1m.csv"
            c2 = root / "2m.csv"
            c3 = root / "3_5m.csv"
            _write_csv(c1, rows_1m)
            _write_csv(c2, rows_2m)
            _write_csv(c3, rows_3_5m)

            results = calibrate_contract(contract_in, contract_out, c1, c2, c3)
            self.assertTrue(contract_out.exists())
            peaton_res = next(r for r in results if r.class_name == "peaton")
            self.assertGreaterEqual(peaton_res.recall_1m, 0.85)
            self.assertLess(peaton_res.fp_per_min_3_5m, 2.0)

            updated = json.loads(contract_out.read_text(encoding="utf-8"))
            self.assertEqual(updated["classes"]["3"]["warn"], peaton_res.warn)
            self.assertEqual(updated["classes"]["3"]["danger"], peaton_res.danger)


if __name__ == "__main__":
    unittest.main()
