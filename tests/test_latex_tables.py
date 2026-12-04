import copy
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace
from unittest.mock import patch

from evaluate_latex_generate import generate_tables as tables


def attack_run(seed, weight=None, **changes):
    values = dict(
        run_dir=Path(f"seed_{seed}_weight_{weight}"),
        model="resnet18", explain_method="simple_gradient",
        strategy="uniform", eps=20, loss_type="margin_loss", seed=str(seed),
        algorithm="nsgaii" if weight is None else "weighted_sum_ga",
        w_m=weight, w_s=None if weight is None else 1 - weight,
        asr=0.8, spearman=0.2, num_samples_ok=10,
    )
    values.update(changes)
    return SimpleNamespace(**values)


def faith_record(seed, sample, weight, insertion):
    approach = "ours" if weight is None else str(weight)
    score = {
        "fractions": [0.0, 1.0], "ins_curve": [insertion, insertion],
        "del_curve": [0.2, 0.2], "ins_auc": insertion, "del_auc": 0.2,
        "imd": insertion - 0.2,
    }
    return {
        "schema_version": 1, "status": "ok",
        "sample_dir": str(Path(str(seed)) / approach / "class" / sample),
        "context": {
            "model": "resnet18", "explain_method": "simple_gradient",
            "eps": 20, "loss_type": "margin_loss", "seed": str(seed),
            "algorithm": "nsgaii" if weight is None else "weighted_sum_ga",
            "strategy": "uniform", "w_m": weight,
            "w_s": None if weight is None else 1 - weight,
        },
        "protocol": {"curve_values": "raw_softmax_probability", "evaluation_image": "clean"},
        "target_class": 0,
        "maps": {"clean": copy.deepcopy(score), "perturbation": score},
    }


class SeedStatisticsTests(unittest.TestCase):
    def test_attack_h_score_is_calculated_per_seed(self):
        groups = tables.attack_groups([
            attack_run(1, asr=0.2, spearman=0.1),
            attack_run(2, asr=0.9, spearman=0.7),
        ])
        cells = next(iter(groups.values()))
        stat = tables.summarize_cells(cells, tables.METRICS["attack"])[
            ("resnet18", "simple_gradient", "nsgaii")
        ]["h_score"]
        values = [tables.run_score._h_score(0.2, 0.1), tables.run_score._h_score(0.9, 0.7)]
        self.assertAlmostEqual(stat["mean"], mean(values))
        self.assertAlmostEqual(stat["std"], stdev(values))
        self.assertNotAlmostEqual(stat["mean"], tables.run_score._h_score(0.55, 0.4))

    def test_faithfulness_equal_seed_weight_and_clean_deduplication(self):
        records = []
        for weight in (0.0, 0.5, 1.0, None):
            records.extend([
                faith_record(1, "a", weight, 0.2),
                faith_record(2, "a", weight, 0.8),
                faith_record(2, "b", weight, 1.0),
            ])
        cells = next(iter(tables.faithfulness_groups(records).values()))
        self.assertEqual(len(cells), 5)
        stats = tables.summarize_cells(cells, tables.METRICS["faithfulness"])
        stat = stats[("resnet18", "simple_gradient", "clean")]["ins_auc"]
        self.assertAlmostEqual(stat["mean"], 0.55)
        self.assertAlmostEqual(stat["std"], stdev([0.2, 0.9]))
        self.assertEqual(stat["n_seeds"], 2)
        self.assertEqual(len(cells[("resnet18", "simple_gradient", "clean")]["2"]["sample_ids"]), 2)

    def test_configurations_are_not_mixed(self):
        runs = [
            attack_run(1),
            attack_run(2, strategy="saliency_guided"),
            attack_run(3, eps=50),
            attack_run(4, loss_type="negative_cross_entropy_saliency"),
        ]
        self.assertEqual(len(tables.attack_groups(runs)), 4)
        records = [faith_record(1, "a", None, 0.5), faith_record(2, "a", None, 0.5)]
        records[1]["perturbation_metadata"] = {"grid_size": 7}
        self.assertEqual(len(tables.faithfulness_groups(records)), 2)

    def test_duplicate_and_invalid_values_are_rejected(self):
        for runs in (
            [attack_run(1), attack_run(1)],
            [attack_run(1), attack_run(1, run_dir=Path("other"))],
            [attack_run("default")],
            [attack_run(1, spearman=float("nan"))],
        ):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                tables.attack_groups(runs)

    def test_single_seed_sd_is_undefined(self):
        cells = next(iter(tables.attack_groups([attack_run(1)]).values()))
        latex, report = tables.render_table("attack", cells)
        self.assertIn(r"0.8000 \pm --", latex)
        self.assertIsNone(report["cells"][0]["metrics"]["asr"]["std"])
        self.assertNotIn(r"\textcolor{blue}{\mathbf", latex)

    def test_duplicate_first_keeps_metrics_and_logs_paths(self):
        first = attack_run(1, run_dir=Path("preferred"), asr=0.3)
        repeated = attack_run(1, run_dir=Path("rerun"), asr=0.9)
        skipped = []
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            groups = tables.attack_groups(
                [first, repeated, first, attack_run(2), attack_run(1, eps=50)],
                duplicate_runs="first", skipped_runs=skipped,
            )
        cells = groups[tables.config_key({
            "strategy": "uniform", "eps": 20, "loss_type": "margin_loss",
        })]
        entries = cells[("resnet18", "simple_gradient", "nsgaii")]
        self.assertEqual(entries["1"]["metrics"]["asr"], 0.3)
        self.assertEqual(len(entries), 2)
        self.assertEqual(len(groups), 2)
        self.assertEqual(len(skipped), 2)
        self.assertEqual(skipped[0]["kept_run_dir"], str(first.run_dir.resolve()))
        self.assertEqual(skipped[0]["skipped_run_dir"], str(repeated.run_dir.resolve()))
        self.assertIn("[WARN]", stderr.getvalue())
        self.assertIn(str(first.run_dir.resolve()), stderr.getvalue())
        self.assertIn(str(repeated.run_dir.resolve()), stderr.getvalue())

    def test_duplicate_error_identifies_both_paths(self):
        first = attack_run(1, run_dir=Path("preferred"))
        repeated = attack_run(1, run_dir=Path("rerun"))
        with self.assertRaises(ValueError) as caught:
            tables.attack_groups([first, repeated])
        self.assertIn(str(first.run_dir.resolve()), str(caught.exception))
        self.assertIn(str(repeated.run_dir.resolve()), str(caught.exception))


class AttentionGradTableTests(unittest.TestCase):
    def test_attention_grad_is_included_in_attack_and_faithfulness_tables(self):
        for kind in ("attack", "faithfulness"):
            for model in tables.MODELS[kind][1]:
                with self.subTest(kind=kind, model=model):
                    if kind == "attack":
                        runs = [
                            attack_run(
                                seed, weight, model=model,
                                explain_method="attention_grad",
                            )
                            for seed in (1, 2)
                            for weight in (0.0, 0.5, 1.0, None)
                        ]
                        groups = tables.attack_groups(runs)
                    else:
                        records = [
                            faith_record(seed, "a", weight, 0.7)
                            for seed in (1, 2)
                            for weight in (0.0, 0.5, 1.0, None)
                        ]
                        for record in records:
                            record["context"].update(
                                model=model, explain_method="attention_grad",
                            )
                        groups = tables.faithfulness_groups(records)
                    cells = next(iter(groups.values()))
                    latex, report = tables.render_table(kind, cells, use_ttest=False)
                    self.assertIn("Attention Grad", latex)
                    self.assertNotIn("Attention Rollout", latex)
                    self.assertFalse(report["excluded_cells"])
                    approaches = set(tables.APPROACHES)
                    if kind == "faithfulness":
                        approaches.add("clean")
                    self.assertEqual(
                        {(cell["model"], cell["explain_method"], cell["approach"])
                         for cell in report["cells"]},
                        {(model, "attention_grad", approach) for approach in approaches},
                    )
                    self.assertTrue(all(
                        stat["n_seeds"] == 2
                        for cell in report["cells"]
                        for stat in cell["metrics"].values()
                    ))
                    for approach in approaches:
                        self.assertNotIn(
                            [model, "attention_grad", approach], report["missing_cells"],
                        )
                    block = latex.split("{Attention Grad}", 1)[1].split(r"\midrule", 1)[0]
                    expected = "0.8000" if kind == "attack" else "0.7000"
                    self.assertIn(expected, block)


class CombinedLocalizationTests(unittest.TestCase):
    def localization(self, record, value=0.6):
        return {
            "sample_dir": record["sample_dir"], "context": copy.deepcopy(record["context"]),
            "clean_iou": 0.4, "perturbation_iou": value,
            "protocol": {"top_k_percent": 80},
            "clean_rgb_sha256": "rgb", "gt_mask_sha256": "mask",
            "clean_binary_sha256": "binary",
        }

    def test_join_and_seed_statistics_include_iou(self):
        records = [faith_record(seed, "a", None, 0.7) for seed in (1, 2)]
        localization = [self.localization(records[0], 0.5), self.localization(records[1], 0.9)]
        joined = tables.attach_localization(records, localization)
        cells = next(iter(tables.faithfulness_groups(joined, include_iou=True).values()))
        stats = tables.summarize_cells(cells, (*tables.METRICS["faithfulness"], "iou"))
        ours = stats[("resnet18", "simple_gradient", "nsgaii")]["iou"]
        self.assertAlmostEqual(ours["mean"], 0.7)
        self.assertAlmostEqual(ours["std"], stdev([0.5, 0.9]))
        self.assertNotIn("iou", records[0]["maps"]["clean"])

    def test_combined_cli_shows_progress_and_writes_iou(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            record = faith_record(1, "a", None, 0.7)
            (root / "faithfulness.json").write_text(json.dumps(record), encoding="utf-8")
            localization = root / "localization.json"
            localization.write_text(json.dumps({
                "schema_version": 1, "records": [self.localization(record)],
            }), encoding="utf-8")
            progress = io.StringIO()
            with redirect_stderr(progress):
                tables.main([
                    "--faithfulness-input-dirs", str(root),
                    "--localization-records", str(localization),
                    "--output-dir", str(root / "output"), "--no-ttest",
                ])
            for stage in (
                "Scan", "Read faithfulness JSON", "Read localization JSON",
                "Index localization", "Join IoU", "Validate faithfulness",
                "Aggregate metrics", "Write tables",
            ):
                self.assertIn(stage, progress.getvalue())
            output = next((root / "output").iterdir())
            report = json.loads((output / "statistics.json").read_text(encoding="utf-8"))
            ours = next(cell for cell in report["cells"] if cell["approach"] == "nsgaii")
            self.assertAlmostEqual(ours["metrics"]["iou"]["mean"], 0.6)
            self.assertIn(r"IoU $\uparrow$", (output / "table.tex").read_text(encoding="utf-8"))

    def test_four_column_latex_structure(self):
        latex, _ = tables.render_table("faithfulness", {}, include_iou=True, use_ttest=False)
        self.assertEqual(latex.count(r"\begin{tabular}{ll|cccc|cccc|cccc}"), 2)
        self.assertEqual(latex.count(r"IoU $\uparrow$"), 6)
        for span in ("{3-6}", "{7-10}", "{11-14}"):
            self.assertEqual(latex.count(span), 2)
        rows = [line for line in latex.splitlines() if line.startswith("& Clean")]
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(line.count("&") == 13 for line in rows))
        old, _ = tables.render_table("faithfulness", {}, use_ttest=False)
        self.assertNotIn("IoU", old)
        self.assertIn(r"\begin{tabular}{ll|ccc|ccc|ccc}", old)

    def test_subscript_sd_three_decimals_without_ttest_coloring(self):
        cells = {
            ("vgg16", "simple_gradient", "clean"): {
                "1": {"metrics": {
                    "ins_auc": 0.123456, "del_auc": 0.234567,
                    "imd": 0.345678, "iou": 0.456789,
                }, "sample_ids": [("n001", "a")]},
                "2": {"metrics": {
                    "ins_auc": 0.123456, "del_auc": 0.234567,
                    "imd": 0.345678, "iou": 0.456789,
                }, "sample_ids": [("n001", "a")]},
            },
        }
        latex, report = tables.render_table(
            "faithfulness", cells, include_iou=True, use_ttest=False,
            precision=3, sd_format="subscript",
        )
        self.assertIn(r"$\mathbf{0.123_{0.000}}$", latex)
        self.assertIn(r"$\mathbf{0.457_{0.000}}$", latex)
        self.assertIn("lower-right subscript", latex)
        self.assertNotIn(r"\pm", latex)
        self.assertNotIn(r"\textcolor{blue}", latex)
        self.assertNotIn("t-tests", latex)
        self.assertFalse(report["ttest"]["enabled"])
        del cells[("vgg16", "simple_gradient", "clean")]["2"]
        latex, _ = tables.render_table(
            "faithfulness", cells, include_iou=True, use_ttest=False,
            precision=3, sd_format="subscript",
        )
        self.assertIn(r"$\mathbf{0.123_{--}}$", latex)

    def test_join_rejects_missing_extra_duplicate_context_and_invalid_values(self):
        record = faith_record(1, "a", None, 0.7)
        localization = self.localization(record)
        wrong_context = copy.deepcopy(localization)
        wrong_context["context"]["seed"] = "2"
        invalid = copy.deepcopy(localization)
        invalid["perturbation_iou"] = float("nan")
        for records, local in (
            ([record], []), ([], [localization]),
            ([record], [localization, localization]),
            ([record], [wrong_context]), ([record], [invalid]),
        ):
            with self.subTest(local=local), self.assertRaises(ValueError):
                tables.attach_localization(records, local)

    def test_differing_clean_iou_keeps_first_and_warns(self):
        records = [faith_record(1, "a", weight, 0.7) for weight in (0.0, None)]
        localization = [self.localization(record) for record in records]
        localization[1]["clean_iou"] = 0.9
        joined = tables.attach_localization(records, localization)
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            cells = next(iter(tables.faithfulness_groups(joined, include_iou=True).values()))
        stats = tables.summarize_cells(cells, ("iou",))
        self.assertAlmostEqual(
            stats[("resnet18", "simple_gradient", "clean")]["iou"]["mean"], 0.4,
        )
        self.assertIn("clean IoU differed for 1 duplicated clean", stderr.getvalue())
        self.assertIn("0.500000", stderr.getvalue())

    def test_clean_iou_present_on_one_side_only_is_rejected(self):
        records = [faith_record(1, "a", weight, 0.7) for weight in (0.0, None)]
        joined = tables.attach_localization(
            copy.deepcopy(records), [self.localization(record) for record in records],
        )
        joined[1]["maps"]["clean"].pop("iou")
        with self.assertRaisesRegex(ValueError, "Inconsistent clean IoU"):
            tables.faithfulness_groups(joined, include_iou=True)


class PairedTests(unittest.TestCase):
    def cells(self, last_baseline_better=False):
        runs = []
        for seed in range(1, 6):
            for weight in (0.0, 0.5, 1.0, None):
                value = 0.9 if weight is None else 0.4
                if last_baseline_better and weight == 1.0:
                    value = 0.99
                runs.append(attack_run(seed, weight, asr=value, spearman=1 - value))
        return next(iter(tables.attack_groups(runs).values()))

    def test_significance_requires_all_three_and_improvement(self):
        latex, report = tables.render_table("attack", self.cells())
        self.assertIn(r"\textcolor{blue}{\mathbf{0.9000", latex)
        tests = [test for test in report["ttest"]["comparisons"] if test["n_pairs"] == 5]
        self.assertEqual(len(tests), 9)
        self.assertTrue(all(test["p_value"] == 0 for test in tests))
        latex, _ = tables.render_table("attack", self.cells(last_baseline_better=True))
        self.assertNotIn(r"\textcolor{blue}{\mathbf", latex)

    def test_pairing_uses_seed_identity_not_insertion_order(self):
        from scipy.stats import ttest_rel
        ours = {
            str(seed): {"metrics": {"asr": value}, "sample_ids": None}
            for seed, value in [(1, 0.5), (2, 0.7), (3, 0.9)]
        }
        baseline = {
            str(seed): {"metrics": {"asr": value}, "sample_ids": None}
            for seed, value in [(3, 0.4), (1, 0.3), (2, 0.6)]
        }
        result = tables.paired_comparison(ours, baseline, "asr", True, ttest_rel)
        expected = ttest_rel([0.5, 0.7, 0.9], [0.3, 0.6, 0.4]).pvalue
        self.assertAlmostEqual(result["p_value"], expected)
        baseline["2"]["sample_ids"] = [["class", "other"]]
        result = tables.paired_comparison(ours, baseline, "asr", True, ttest_rel)
        self.assertEqual(result["status"], "unmatched_samples")
        self.assertIsNone(result["p_value"])

    def test_disabled_tests_remove_color_and_caption_claim(self):
        latex, report = tables.render_table("attack", self.cells(), use_ttest=False)
        self.assertNotIn(r"\textcolor{blue}", latex)
        self.assertNotIn("t-tests", latex)
        self.assertEqual(report["ttest"]["comparisons"], [])
        self.assertIn(r"\mathbf{0.9000", latex)

    def test_bonferroni_threshold(self):
        cells = self.cells()
        for seed, value in zip(range(1, 6), [0.01, 0.02, 0.03, 0.04, 0.13]):
            cells[("resnet18", "simple_gradient", "nsgaii")][str(seed)]["metrics"]["asr"] = 0.4 + value
        _, report = tables.render_table("attack", cells, correction="bonferroni")
        tests = [
            test for test in report["ttest"]["comparisons"]
            if test["n_pairs"] == 5 and test["metric"] == "asr"
        ]
        from scipy.stats import ttest_rel
        expected = float(ttest_rel([0.01, 0.02, 0.03, 0.04, 0.13], [0] * 5).pvalue)
        self.assertTrue(all(math.isclose(test["p_value"], expected) for test in tests))
        latex, _ = tables.render_table("attack", cells, correction="bonferroni")
        self.assertIn("Bonferroni corrected", latex)


class TemplateTests(unittest.TestCase):
    def test_cli_duplicate_policy_preserves_input_order_and_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = attack_run(1, run_dir=root / "preferred", model="resnet18", asr=0.3)
            repeated = attack_run(1, run_dir=root / "rerun", model="resnet18", asr=0.9)
            for source, loader in (
                ("--attack-input-dirs", "_load_all_runs"),
                ("--all-runs-json", "_load_runs_from_json"),
            ):
                with self.subTest(source=source), patch.object(
                    tables.run_score, loader, side_effect=[[first], [repeated]],
                ) as load, redirect_stderr(io.StringIO()):
                    output = root / loader
                    tables.main([
                        source, str(root / "a"), str(root / "b"),
                        "--duplicate-runs", "first", "--no-ttest",
                        "--output-dir", str(output),
                    ])
                    self.assertEqual(
                        [call.args[0] for call in load.call_args_list],
                        [(root / "a").resolve(), (root / "b").resolve()],
                    )
                    report_path = next(output.glob("*/statistics.json"))
                    report = json.loads(report_path.read_text())
                    self.assertEqual(report["cells"][0]["metrics"]["asr"]["mean"], 0.3)
                    self.assertEqual(report["cells"][0]["metrics"]["asr"]["n_seeds"], 1)
                    audit = report["duplicate_runs"]
                    self.assertEqual(audit["policy"], "first")
                    self.assertEqual(len(audit["skipped"]), 1)
                    self.assertEqual(audit["skipped"][0]["kept_run_dir"], str(first.run_dir.resolve()))

    def test_cli_rejects_attack_duplicate_policy_for_faithfulness(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            tables.main(["--faithfulness-input-dirs", ".", "--duplicate-runs", "first"])
        self.assertEqual(caught.exception.code, 2)

    def test_structure_and_fixed_models(self):
        for kind in ("attack", "faithfulness"):
            with self.subTest(kind=kind):
                latex, report = tables.render_table(kind, {}, use_ttest=False)
                self.assertEqual(latex.count(r"\begin{tabular}"), 2)
                expected_rows = 32 if kind == "attack" else 40
                rows = [line for line in latex.splitlines() if line.startswith("& ") and "--" in line]
                self.assertEqual(len(rows), expected_rows)
                self.assertTrue(all(line.count("&") == 10 for line in rows))
                self.assertEqual(len(report["missing_cells"]), expected_rows * 3)
                headings = [
                    "ResNet-18", "VGG-16", "DenseNet-121",
                    "ViT-B-32", "ViT-B-16", "Swin-V2",
                ]
                positions = [latex.index("{" + heading + "}") for heading in headings]
                self.assertEqual(positions, sorted(positions))
                self.assertNotIn("ResNet-50", latex)
                self.assertNotIn("EfficientNet", latex)
                self.assertNotIn("five independent random seeds", latex)

    def test_all_six_models_populate_their_labeled_columns(self):
        families = (
            ("resnet18", "vgg16", "densenet121"),
            ("vit_b_32", "vit_b_16", "swin_v2_t"),
        )
        self.assertEqual(tables.MODELS["attack"], tables.MODELS["faithfulness"])
        runs = []
        records = []
        for family, models in enumerate(families):
            method = "simple_gradient" if family == 0 else "raw_attention"
            for index, model in enumerate(models):
                value = (index + 1) / 10
                runs.append(attack_run(
                    1, model=model, explain_method=method,
                    run_dir=Path(model), asr=value,
                ))
                record = faith_record(1, model, None, value)
                record["context"].update(model=model, explain_method=method)
                records.append(record)
        for kind, groups, include_iou in (
            ("attack", tables.attack_groups(runs), False),
            ("faithfulness", tables.faithfulness_groups(records), False),
        ):
            with self.subTest(kind=kind):
                cells = next(iter(groups.values()))
                latex, report = tables.render_table(
                    kind, cells, use_ttest=False, include_iou=include_iou,
                )
                self.assertEqual(report["excluded_cells"], [])
                self.assertEqual(
                    {cell["model"] for cell in report["cells"]},
                    set(tables.run_score.STANDARD_MODELS),
                )
                rows = [line for line in latex.splitlines() if line.startswith(r"& \textbf{Ours}")]
                self.assertEqual(len(rows), 8)
                for family in range(2):
                    columns = rows[family * 4].split("&")[2:]
                    for index in range(3):
                        self.assertIn(f"{(index + 1) / 10:.4f}", columns[index * 3])

    def test_model_aliases_and_legacy_models_are_not_relabelled(self):
        for alias, canonical in (
            ("ResNet-18", "resnet18"), ("vgg_16", "vgg16"),
            ("DenseNet-121", "densenet121"), ("ViT-B-32", "vit_b_32"),
            ("ViT-B-16", "vit_b_16"), ("swin_v2_t", "swin_v2"),
        ):
            with self.subTest(alias=alias):
                self.assertEqual(tables.canonical_model(alias), canonical)
        self.assertEqual(tables.canonical_model("resnet50"), "resnet50")
        self.assertEqual(tables.canonical_model("efficientnet_b0"), "efficientnet_b0")
        self.assertEqual(
            tables.run_score._sort_model_keys(list(reversed(tables.run_score.STANDARD_MODELS))),
            list(tables.run_score.STANDARD_MODELS),
        )
        self.assertEqual(tables.run_score._format_model_latex_name("swin_v2_t"), "Swin-V2")
        self.assertEqual(tables.run_score._format_model_latex_name("vit_b_16"), "ViT-B-16")

    def test_cli_writes_both_outputs_and_does_not_change_template(self):
        template = tables.TEMPLATE_DIR / "faithfulness.text"
        original = template.read_bytes()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for seed in (1, 2):
                path = root / str(seed) / "faithfulness.json"
                path.parent.mkdir()
                path.write_text(json.dumps(faith_record(seed, "a", None, 0.5)))
            tables.main([
                "--faithfulness-input-dirs", str(root),
                "--output-dir", str(root / "output"), "--no-ttest",
            ])
            outputs = list((root / "output").iterdir())
            self.assertEqual(len(outputs), 1)
            self.assertTrue((outputs[0] / "table.tex").is_file())
            report = json.loads((outputs[0] / "statistics.json").read_text())
            self.assertEqual(report["configuration"]["eps"], 20)
            self.assertEqual(report["cells"][0]["metrics"]["imd"]["n_seeds"], 2)
        self.assertEqual(template.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
