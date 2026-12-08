"""CLI argument handling and the commands that need no dataset."""

from __future__ import annotations

import pytest

from xai_imgcls.cli import build_parser, main


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "COMMAND" in capsys.readouterr().out


def test_no_command_prints_usage(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().out.lower()


def test_version(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip()


def test_list_models(capsys):
    assert main(["list-models"]) == 0
    out = capsys.readouterr().out
    assert "simple_cnn" in out and "complex_cnn" in out


def test_list_methods(capsys):
    assert main(["list-methods"]) == 0
    out = capsys.readouterr().out
    for method in ("gradcam", "gradcam_pp", "integrated_gradients", "lime", "shap", "rise"):
        assert method in out


def test_info_reports_paths(tmp_path, capsys):
    assert main(["info", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path) in out
    assert "not trained" in out


def test_bad_override_is_reported_without_a_traceback(tmp_path, capsys):
    assert main(["info", "--root", str(tmp_path), "--set", "training.nope=1"]) == 1
    assert "error:" in capsys.readouterr().err


def test_unknown_model_is_reported(tmp_path, capsys):
    assert main(["evaluate", "--root", str(tmp_path), "--models", "resnet"]) == 1
    assert "unknown model" in capsys.readouterr().err


def test_unknown_method_is_reported(tmp_path, capsys):
    assert main(["compare", "--root", str(tmp_path), "--methods", "magic"]) == 1
    assert "unknown method" in capsys.readouterr().err


def test_missing_checkpoint_is_reported(tmp_path, capsys):
    status = main(["evaluate", "--root", str(tmp_path), "--models", "simple_cnn"])
    assert status == 1
    assert "error:" in capsys.readouterr().err


def test_every_subcommand_is_registered():
    parser = build_parser()
    actions = [a for a in parser._subparsers._group_actions if hasattr(a, "choices")]
    registered = set(actions[0].choices)
    expected = {
        "prepare-data", "train", "evaluate", "explain", "compare", "faithfulness",
        "activation-max", "report", "all", "app", "list-models", "list-methods", "info",
    }
    assert expected <= registered


def test_report_without_metrics_is_reported(tmp_path, capsys):
    assert main(["report", "--root", str(tmp_path)]) == 1
    assert "xai evaluate" in capsys.readouterr().err


def test_explain_rejects_a_missing_image(tmp_path, capsys):
    status = main(
        ["explain", "--root", str(tmp_path), "--model", "simple_cnn", "--image", str(tmp_path / "no.png")]
    )
    assert status == 1
    assert "error:" in capsys.readouterr().err
