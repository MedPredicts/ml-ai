import argparse
import sys
from pathlib import Path

from . import data, experiment, export


def main(argv=None):
    parser = argparse.ArgumentParser(prog="medpredict")
    parser.add_argument("command", choices=["download", "train", "evaluate", "export"])
    parser.add_argument("module", nargs="?", choices=["m1", "m2"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for artifacts/ and reports/")
    parser.add_argument("--reproduce", action="store_true", help="compare with the saved test report")
    args = parser.parse_args(argv)
    if args.command == "download":
        return data.download(args.data_dir)
    if args.module is None:
        parser.error("choose m1 or m2")
    config = Path("configs") / f"{args.module}.json"
    try:
        if args.command == "train":
            experiment.train(config, args.data_dir, args.out)
        elif args.command == "evaluate":
            experiment.evaluate(config, args.data_dir, args.out, args.reproduce)
        elif args.module == "m2":
            export.export_m2(config, args.out)
        else:
            parser.error("only m2 has an export; M1 is planned for Weeks 7-8")
    except experiment.LockError as error:
        sys.exit(f"Stopped: {error}")


if __name__ == "__main__":
    main()
