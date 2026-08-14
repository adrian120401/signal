from __future__ import annotations

import argparse
import json

from scripts.training_utils import train


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", choices=("static", "dynamic"), default="dynamic")
    args = parser.parse_args()
    print(json.dumps(train(args.type), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
