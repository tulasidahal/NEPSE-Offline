"""Create a checksum list for author-approved data before publishing it on Drive."""
import argparse
from pathlib import Path
from nepse_repro.inputs import data_files, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent/'data')
    args = parser.parse_args()
    root = args.data.resolve()
    paths = [p for p in data_files(root) if p.name not in {'README.md','SHA256SUMS'}]
    if not paths:
        parser.error('No input files found')
    lines = []
    for path in paths:
        print(f'Hashing {path.relative_to(root)}', flush=True)
        lines.append(f'{sha256(path)}  {path.relative_to(root).as_posix()}')
    (root/'SHA256SUMS').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'Wrote SHA256SUMS for {len(paths)} files')


if __name__ == '__main__':
    main()
