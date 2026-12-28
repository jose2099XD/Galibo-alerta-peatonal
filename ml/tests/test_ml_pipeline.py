import json
import sys
import tempfile
import unittest
from pathlib import Path

ML_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(ML_SCRIPTS))

from prepare_hybrid_dataset import (  # noqa: E402
    COCO_TO_PEDESTRIAN,
    DatasetItem,
    group_split_items,
    remap_yolo_label_file,
    write_dataset_structure,
)
from verify_int8_litert import evaluate_gate3  # noqa: E402


class TestMlPipeline(unittest.TestCase):
    def test_remap_coco_to_pedestrian_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.txt"
            dst = Path(tmp) / "dst.txt"
            src.write_text(
                "0 0.5 0.5 0.2 0.4\n"
                "2 0.3 0.6 0.4 0.3\n"
                "9 0.7 0.2 0.1 0.2\n"
                "16 0.1 0.1 0.1 0.1\n",  # dog -> debe filtrarse
                encoding="utf-8",
            )
            count = remap_yolo_label_file(src, dst, COCO_TO_PEDESTRIAN)
            self.assertEqual(count, 3)
            lines = dst.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual([line.split()[0] for line in lines], ["3", "2", "1"])

    def test_group_split_has_zero_data_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = []
            for g in range(10):
                for idx in range(5):
                    img = root / f"walk{g}_{idx}.jpg"
                    img.write_bytes(b"fake")
                    items.append(DatasetItem(image_path=img, label_path=None, group_id=f"walk{g}"))

            splits = group_split_items(items, train_ratio=0.70, val_ratio=0.15, seed=42)
            train_groups = {it.group_id for it in splits["train"]}
            val_groups = {it.group_id for it in splits["val"]}
            test_groups = {it.group_id for it in splits["test"]}

            self.assertTrue(train_groups.isdisjoint(val_groups))
            self.assertTrue(train_groups.isdisjoint(test_groups))
            self.assertTrue(val_groups.isdisjoint(test_groups))
            self.assertEqual(
                len(splits["train"]) + len(splits["val"]) + len(splits["test"]),
                len(items),
            )

    def test_write_dataset_structure_and_calib_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            src_dir.mkdir()
            items = []
            for g in range(6):
                img = src_dir / f"calle{g}_01.jpg"
                lbl = src_dir / f"calle{g}_01.txt"
                img.write_bytes(b"img")
                lbl.write_text("0 0.5 0.2 0.2 0.2\n", encoding="utf-8")
                items.append(DatasetItem(image_path=img, label_path=lbl, group_id=f"calle{g}"))

            splits = group_split_items(items, seed=7)
            out_dir = root / "dataset"
            yaml_path = write_dataset_structure(splits, out_dir, calib_count=2, seed=7)

            self.assertTrue(yaml_path.exists())
            yaml_text = yaml_path.read_text(encoding="utf-8")
            self.assertIn("nc: 4", yaml_text)
            self.assertIn("0: obstaculo_aereo", yaml_text)
            self.assertEqual(len(list((out_dir / "images" / "calib").glob("*"))), 2)

    def test_evaluate_gate3_criteria(self):
        ok = evaluate_gate3(
            fp32_map50=0.82,
            int8_map50=0.80,
            aerial_recall=0.84,
            tflite_size_mb=3.1,
            latency_ms=45.0,
        )
        self.assertTrue(ok.passed)
        self.assertEqual(ok.reasons, [])

        bad = evaluate_gate3(
            fp32_map50=0.82,
            int8_map50=0.77,   # drop 0.05 >= 0.03
            aerial_recall=0.75, # < 0.80
            tflite_size_mb=4.2, # > 3.5
            latency_ms=45.0,
        )
        self.assertFalse(bad.passed)
        self.assertEqual(len(bad.reasons), 3)

    def test_colab_notebook_is_valid_json_with_flipud_disabled(self):
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "train_and_export_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        all_source = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("flipud=0.0", all_source)


if __name__ == "__main__":
    unittest.main()
