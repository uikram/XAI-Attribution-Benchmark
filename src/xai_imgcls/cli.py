"""Command-line interface.

Every workflow in the project is reachable from here:

    xai prepare-data        download and verify the CIFAR-10 cache
    xai train               train the configured models
    xai evaluate            metrics, curves and figures on the held-out split
    xai explain             explain one image with one or more methods
    xai compare             explanation figures over selected test instances
    xai faithfulness        score explanation quality by deletion/insertion
    xai activation-max      synthesise class prototypes
    xai report              rebuild the Markdown report from saved results
    xai app                 launch the web interface
    xai list-models / list-methods / info
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

LOGGER = logging.getLogger("xai_imgcls")


def _add_common(parser: argparse.ArgumentParser) -> None:
    """Add the arguments every subcommand shares."""
    # Also accepted after the subcommand, because "xai train --log-level DEBUG"
    # is the order people reach for.
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging verbosity",
    )
    parser.add_argument("--config", type=Path, default=None, help="YAML configuration file")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        metavar="KEY=VALUE",
        help="override a configuration value, e.g. --set training.epochs=5 (repeatable)",
    )
    parser.add_argument(
        "--root", type=Path, default=None, help="project root (defaults to the repository root)"
    )
    parser.add_argument(
        "--outputs", type=Path, default=None, help="directory for figures (default <root>/outputs)"
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=None,
        help="directory for checkpoints and metrics (default <root>/artifacts)",
    )
    parser.add_argument(
        "--data", type=Path, default=None, help="dataset cache directory (default <root>/data)"
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the full argument parser."""
    parser = argparse.ArgumentParser(
        prog="xai",
        description="Explainable AI for CNN-based image classification on a CIFAR-10 subset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--log-level",
        dest="global_log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging verbosity",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    prepare = subparsers.add_parser("prepare-data", help="download and verify the dataset cache")
    _add_common(prepare)

    train = subparsers.add_parser("train", help="train the configured models")
    _add_common(train)
    train.add_argument("--models", nargs="+", default=None, help="model names to train")
    train.add_argument("--epochs", type=int, default=None, help="override the epoch count")
    train.add_argument("--no-figures", action="store_true", help="skip the training-curve figure")

    evaluate = subparsers.add_parser("evaluate", help="evaluate models and write figures")
    _add_common(evaluate)
    evaluate.add_argument("--models", nargs="+", default=None, help="model names to evaluate")
    evaluate.add_argument(
        "--split", default="test", choices=["train", "val", "test"], help="split to evaluate"
    )
    evaluate.add_argument("--no-figures", action="store_true", help="write metrics only")

    explain = subparsers.add_parser("explain", help="explain a single image")
    _add_common(explain)
    explain.add_argument("--image", type=Path, required=True, help="image file to explain")
    explain.add_argument("--model", required=True, help="model name to use")
    explain.add_argument("--methods", nargs="+", default=None, help="explainability methods")
    explain.add_argument(
        "--target",
        type=int,
        default=None,
        help="class index to explain (default: the predicted class)",
    )
    explain.add_argument("--out", type=Path, default=None, help="output figure path")

    compare = subparsers.add_parser(
        "compare", help="explanation figures over selected test instances"
    )
    _add_common(compare)
    compare.add_argument("--models", nargs="+", default=None, help="model names to compare")
    compare.add_argument("--methods", nargs="+", default=None, help="explainability methods")
    compare.add_argument(
        "--split", default="test", choices=["train", "val", "test"], help="split to draw from"
    )

    faithfulness = subparsers.add_parser(
        "faithfulness", help="score explanation quality by deletion and insertion"
    )
    _add_common(faithfulness)
    faithfulness.add_argument("--models", nargs="+", default=None, help="model names to score")
    faithfulness.add_argument("--methods", nargs="+", default=None, help="methods to score")
    faithfulness.add_argument("--samples", type=int, default=None, help="images to average over")

    actmax = subparsers.add_parser("activation-max", help="synthesise class prototypes")
    _add_common(actmax)
    actmax.add_argument("--models", nargs="+", default=None, help="model names to visualise")
    actmax.add_argument("--iterations", type=int, default=None, help="gradient-ascent steps")

    report = subparsers.add_parser("report", help="rebuild the Markdown report from saved results")
    _add_common(report)

    pipeline = subparsers.add_parser(
        "all", help="run train, evaluate, compare, faithfulness and activation-max in order"
    )
    _add_common(pipeline)
    pipeline.add_argument("--models", nargs="+", default=None, help="model names to run")

    app = subparsers.add_parser("app", help="launch the web interface")
    _add_common(app)
    app.add_argument("--host", default="127.0.0.1", help="interface to bind")
    app.add_argument("--port", type=int, default=7860, help="port to bind")
    app.add_argument("--share", action="store_true", help="create a public Gradio share link")

    subparsers.add_parser("list-models", help="list registered model architectures")
    subparsers.add_parser("list-methods", help="list registered explainability methods")
    info = subparsers.add_parser("info", help="show resolved paths, device and configuration")
    _add_common(info)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        A process exit status: 0 on success, 1 on a handled error, 2 on bad usage.

    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # A value after the subcommand wins over one before it.
    level = getattr(args, "log_level", None) or args.global_log_level
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.version:
        from . import __version__

        print(__version__)
        return 0
    if args.command is None:
        parser.print_help()
        return 2

    # Imported lazily so that `xai --help` and `xai list-methods` stay fast and
    # do not require torch to be importable.
    from . import commands

    handlers = {
        "prepare-data": commands.cmd_prepare_data,
        "train": commands.cmd_train,
        "evaluate": commands.cmd_evaluate,
        "explain": commands.cmd_explain,
        "compare": commands.cmd_compare,
        "faithfulness": commands.cmd_faithfulness,
        "activation-max": commands.cmd_activation_max,
        "report": commands.cmd_report,
        "all": commands.cmd_all,
        "app": commands.cmd_app,
        "list-models": commands.cmd_list_models,
        "list-methods": commands.cmd_list_methods,
        "info": commands.cmd_info,
    }
    handler = handlers[args.command]

    try:
        return handler(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except commands.UserFacingError as exc:
        # A problem the user can act on: report it plainly, with no traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
