"""CSV and Markdown report generation."""

from __future__ import annotations

import csv

import pytest

from xai_imgcls.reporting import build_report, metrics_table, per_class_table, write_csv


def test_metrics_table_has_one_row_per_model(results):
    rows = metrics_table(results)
    assert len(rows) == 1
    assert rows[0]["model"] == "Oracle"
    assert rows[0]["accuracy"] == pytest.approx(1.0)


def test_per_class_table_has_one_row_per_class(results, class_names):
    rows = per_class_table(results)
    assert len(rows) == len(class_names)
    assert {r["class"] for r in rows} == set(class_names)


def test_csv_round_trip(results, tmp_path):
    path = write_csv(metrics_table(results), tmp_path / "m.csv")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["model"] == "Oracle"


def test_empty_csv_is_refused(tmp_path):
    with pytest.raises(ValueError, match="empty CSV"):
        write_csv([], tmp_path / "x.csv")


def test_report_includes_the_measured_numbers(results):
    report = build_report(results, environment={"device": "cpu", "seed": 42})
    assert "# Evaluation report" in report
    assert "Oracle" in report
    assert "Headline metrics" in report
    assert "Per-class metrics" in report
    assert "cpu" in report


def test_report_includes_faithfulness_when_supplied(results):
    faithfulness = {
        "Oracle": {
            "gradcam": {
                "display_name": "Grad-CAM",
                "deletion_auc": 0.3,
                "insertion_auc": 0.7,
                "deletion_auc_std": 0.01,
                "insertion_auc_std": 0.02,
                "num_images": 10,
            }
        }
    }
    report = build_report(results, faithfulness=faithfulness)
    assert "Explanation faithfulness" in report
    assert "Grad-CAM" in report


def test_report_includes_timings_when_supplied(results):
    timings = {"Oracle": {"gradcam": {"mean_seconds": 0.01, "median_seconds": 0.01, "max_seconds": 0.02, "runs": 6}}}
    report = build_report(results, timings=timings)
    assert "Explanation generation time" in report
