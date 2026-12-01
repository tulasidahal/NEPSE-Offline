#!/usr/bin/env python3
"""Compare a completed local run with the archived paper results."""
import argparse
from pathlib import Path
import json
import sys
from nepse_repro.verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path(__file__).resolve().parent/'runs/reproduction')
    parser.add_argument('--strict', action='store_true', help='Default: compare stored numbers without rounding tolerance.')
    parser.add_argument('--float-atol', type=float, default=0.0, help='Explicit exploratory tolerance; counts always exact.')
    args = parser.parse_args()
    if args.float_atol < 0 or (args.strict and args.float_atol):
        parser.error('Invalid tolerance')
    status = args.run_dir/'status.json'
    if not status.exists():
        parser.error('No local reproduction run; execute reproduce.py first')
    state = json.loads(status.read_text(encoding='utf-8'))
    if state['status'] not in {'MATCH','NOT_VERIFIED'}:
        parser.error(f"Run did not complete: {state['status']}")
    result = verify(args.run_dir, state['stages'], args.float_atol)
    print(json.dumps(result, indent=2))
    return 0 if result['status']=='MATCH' else 1


if __name__ == '__main__':
    sys.exit(main())
