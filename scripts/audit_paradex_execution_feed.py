"""Report observed feed cadence and same-sequence delta/snapshot agreement."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.market_data.execution_study import audit_execution_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = json.dumps(audit_execution_study(args.capture), indent=2)
    if args.output:
        with args.output.open('x') as stream:
            stream.write(result + '\n')
    print(result)


if __name__ == '__main__':
    main()
