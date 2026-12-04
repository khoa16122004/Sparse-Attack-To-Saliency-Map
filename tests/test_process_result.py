import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import process_result
from test_latex_tables import faith_record


def write_run(root, seed, count, insertion, success, *, weight=None):
    approach = "ours" if weight is None else str(weight)
    run = root / approach / str(seed) / "resnet18" / "strategy-uniform"
    for index in range(count):
        sample = run / "class" / f"image{index}"
        sample.mkdir(parents=True)
        record = faith_record(seed, sample.name, weight, insertion)
        result = {
            "schema_version": 1, "status": "ok", "context": record["context"],
            "attack": {"success": success, "spearman": 0.2, "spearman_error": None},
            "faithfulness": {
                key: record[key] for key in ("target_class", "protocol", "maps")
            } | {"clean_image_sha256": sample.name},
            "localization": {
                "clean_iou": 0.4, "perturbation_iou": insertion,
                "source_sha256": sample.name, "gt_mask_sha256": sample.name,
                "protocol": {"top_k_percent": 80, "gt": "sam3_pseudo_gt"},
            },
        }
        (sample / "evaluation.json").write_text(json.dumps(result), encoding="utf-8")
    return run


class ProcessResultTests(unittest.TestCase):
    def test_debug_reports_path_before_a_failed_read(self):
        path = Path("blocked") / "evaluation.json"
        output = StringIO()
        with redirect_stdout(output), patch.object(
            process_result, "load_record", side_effect=OSError("read failed"),
        ):
            with self.assertRaisesRegex(OSError, "read failed"):
                process_result.aggregate([path], debug_files=True)
        self.assertIn(f"[READ] {path}", output.getvalue())
        self.assertNotIn("[LOADED]", output.getvalue())

    def test_debug_reports_successful_load(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_run(root, 1, 1, 0.4, True)
            path = next(root.rglob("evaluation.json"))
            output = StringIO()
            with redirect_stdout(output):
                process_result.main(["--input-dirs", str(root), "--output-dir", str(root / "output"),
                                     "--debug-files"])
            self.assertIn(f"[READ] {path.resolve()}", output.getvalue())
            self.assertIn(f"[LOADED] {path.resolve()}", output.getvalue())

    def test_threshold_seed_statistics_and_cnn_latex(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_run(root, 1, 91, 0.4, True)
            write_run(root, 2, 92, 0.8, False)
            write_run(root, 3, 90, 0.6, True)
            output = root / "tables"
            process_result.main(["--input-dirs", str(root), "--output-dir", str(output)])
            folder = next(output.iterdir())
            attack = json.loads((folder / "attack_statistics.json").read_text())
            quality = json.loads((folder / "faithfulness_statistics.json").read_text())
            self.assertEqual(attack["skipped_runs"][0]["n_samples"], 90)
            ours = next(cell for cell in attack["cells"] if cell["approach"] == "nsgaii")
            self.assertEqual(ours["metrics"]["asr"]["n_seeds"], 2)
            self.assertAlmostEqual(ours["metrics"]["asr"]["mean"], 0.5)
            self.assertAlmostEqual(ours["metrics"]["asr"]["std"], 2 ** -0.5)
            ours = next(cell for cell in quality["cells"] if cell["approach"] == "nsgaii")
            self.assertAlmostEqual(ours["metrics"]["ins_auc"]["mean"], 0.6)
            self.assertAlmostEqual(ours["metrics"]["iou"]["mean"], 0.6)
            for name in ("performance.tex", "saliency_quality.tex"):
                latex = (folder / name).read_text()
                self.assertIn("CNN models", latex)
                self.assertNotIn("ViT models", latex)
                self.assertIn(r"\end{table*}", latex)
                self.assertIn(r"_{", latex)
            self.assertIn("IoU", (folder / "saliency_quality.tex").read_text())

    def test_duplicate_run_directories_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_run(root / "a", 1, 1, 0.4, True)
            write_run(root / "b", 1, 1, 0.4, True)
            with self.assertRaisesRegex(ValueError, "Multiple run directories"):
                process_result.aggregate(sorted(root.rglob("evaluation.json")))

    def test_only_insufficient_runs_produce_blank_tables(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_run(root, 1, 90, 0.4, True)
            process_result.main(["--input-dirs", str(root), "--output-dir", str(root / "output")])
            folder = next((root / "output").iterdir())
            report = json.loads((folder / "faithfulness_statistics.json").read_text())
            self.assertEqual(report["cells"], [])
            self.assertIn("& -- & --", (folder / "saliency_quality.tex").read_text())


if __name__ == "__main__":
    unittest.main()
