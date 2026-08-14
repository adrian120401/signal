from __future__ import annotations

import json

from scripts.training_utils import train


def main() -> int:
    print(json.dumps(train("dynamic"), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
