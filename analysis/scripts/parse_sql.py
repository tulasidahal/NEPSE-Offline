"""Convert a plain SQL dump to a local pickle (trusted local output only)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nepse_repro.inputs import sql_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--table')
    args = parser.parse_args()
    frame = sql_table(args.input, args.table)
    frame.to_pickle(args.output)
    print(f'Parsed {len(frame):,} rows')


if __name__ == '__main__':
    main()
