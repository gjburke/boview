"""Boilerplate for cli usage of tool functions"""

import argparse
import sys
from pathlib import Path

from .dataset import convert_depths
from .eval import eval_pipeline
from .tuning import tune_model


def run_convert(args):
    convert_depths(
        depth_folder=args.depth_folder,
        output_folder=args.output_folder,
        camera_height=args.camera_height,
    )


def run_tune(args):
    tune_model(
        base_model=args.base_model,
        dataset_yaml=args.dataset_yaml,
        args_yaml=args.args_yaml,
    )


def run_eval(args):
    eval_pipeline(
        color_folder=args.color_folder,
        depth_folder=args.depth_folder,
        camera_height=args.camera_height,
        label_folder=args.label_folder,
        output_csv=args.output_csv,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="BoView Tools")
    commands = parser.add_subparsers(dest="command", required=True)

    convert = commands.add_parser(
        "convert", help="Convert folder of depth images to nomralized height"
    )
    convert.add_argument("--depth-folder", type=Path, required=True)
    convert.add_argument("--output-folder", type=Path, required=True)
    convert.add_argument("--camera-height", type=int, required=True)
    convert.set_defaults(handler=run_convert)

    tune = commands.add_parser(
        "tune", help="Tune a base model using a given dataset and configuration"
    )
    tune.add_argument("--base-model", type=Path, required=True)
    tune.add_argument("--dataset-yaml", type=Path, required=True)
    tune.add_argument("--args-yaml", type=Path, default=None)
    tune.set_defaults(handler=run_tune)

    evaluate = commands.add_parser(
        "eval", help="Eval the pipeline over color and depth images"
    )
    evaluate.add_argument("--color-folder", type=Path, required=True)
    evaluate.add_argument("--depth-folder", type=Path, required=True)
    evaluate.add_argument("--camera-height", type=float, required=True)
    evaluate.add_argument("--label-folder", type=Path, default=None)
    evaluate.add_argument("--output-csv", type=Path, default=None)
    evaluate.set_defaults(handler=run_eval)

    args = parser.parse_args(argv)

    try:
        args.handler(args)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
