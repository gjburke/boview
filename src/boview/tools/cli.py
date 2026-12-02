"""Boilerplate for cli usage of tool functions"""

import argparse
import sys
from pathlib import Path

from .dataset import convert_depths
from .tuning import tune_model


def run_convert(args):
    convert_depths(
        args.depth_folder,
        args.output_folder,
        args.camera_height,
    )


def run_tune(args):
    tune_model(args.base_model, args.dataset_yaml, args.args_yaml)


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

    args = parser.parse_args(argv)

    try:
        args.handler(args)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
