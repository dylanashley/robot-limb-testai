"""python -m limb_control [--limb NAME] [--fake]"""

import argparse
import logging
import sys

from . import config


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m limb_control", description="v4 limb control GUI")
    parser.add_argument("--limb", help=f"limb folder in {config.LIMBS_DIR} (default: first one)")
    parser.add_argument("--fake", action="store_true", help="start with the simulated limb instead of hardware")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    if args.limb and args.limb not in config.list_limbs():
        print(f"unknown limb '{args.limb}'; available: {', '.join(config.list_limbs()) or 'none'}")
        return 2
    from .gui import run

    return run(args.limb, args.fake)


if __name__ == "__main__":
    sys.exit(main())
