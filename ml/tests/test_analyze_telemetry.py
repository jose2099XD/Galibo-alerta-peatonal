import sys
import tempfile
import unittest
from pathlib import Path

ML_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(ML_SCRIPTS))

from analyze_telemetry import analyze_csv_files  # noqa: E402


class TestAnalyzeTelemetry(unittest.TestCase):
    def test_analyze_passing_and_failing_telemetry(self):
        header = (
            "ts_ms,device,total_ram_mb,avail_ram_mb,pss_mb,ambient_c,state,threads,fps,"
            "infer_ms,e2e_ms,batt_c,thermal_status,batt_pct,top_cls,metric,sector,zone,alert\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            ok_csv = Path(tmp) / "ok.csv"
            rows = [header]
            for i in range(20):
                ts = i * 60_000  # 19 minutos
                rows.append(
                    f"{ts},MotoG,3700,650,145.0,26.0,ACTIVE_BALANCED,4,5.2,95.0,130.0,"
                    f"{34.0 + i * 0.2:.1f},NONE,{95 - (i // 7)},peaton,0.4500,CENTER,WARN,true\n"
                )
            ok_csv.write_text("".join(rows), encoding="utf-8")

            summary, _ = analyze_csv_files([ok_csv], p95_limit_ms=220.0)
            self.assertTrue(summary.passed_4gb_criteria)
            self.assertEqual(summary.pss_avg_mb, 145.0)
            self.assertLess(summary.e2e_p95_ms, 220.0)
            self.assertLessEqual(summary.batt_max_c, 42.0)

            bad_csv = Path(tmp) / "bad.csv"
            bad_rows = [header]
            for i in range(10):
                ts = i * 60_000
                bad_rows.append(
                    f"{ts},MotoG,3700,320,{170.0 + i * 2:.1f},26.0,ACTIVE_SURVIVAL,2,2.8,240.0,310.0,"
                    f"43.5,SEVERE,90,-,0.0000,-,SAFE,false\n"
                )
            bad_csv.write_text("".join(bad_rows), encoding="utf-8")
            bad_summary, _ = analyze_csv_files([bad_csv], p95_limit_ms=280.0)
            self.assertFalse(bad_summary.passed_4gb_criteria)
            self.assertGreaterEqual(len(bad_summary.failures), 4)


if __name__ == "__main__":
    unittest.main()
