#!/usr/bin/env python3
"""Run the original NEPSE experiments against a local copy of the source data."""
import argparse
import json
import importlib.metadata
import importlib.util
import platform
import os
from pathlib import Path
import shutil
import subprocess
import sys

from nepse_repro.inputs import (EXPECTED_BARS, EXPECTED_FUND, EXPECTED_TRADES, data_files,
    check_author_manifest, extract_floorsheet, find_dump, load_fundamentals, load_ohlcv, sha256)
from nepse_repro.verify import verify

ROOT = Path(__file__).resolve().parent
CORE = ROOT / 'analysis/scripts'
SURV = ROOT / 'analysis/surveillance/scripts'
EFF = ROOT / 'analysis/efficiency/scripts/bench_efficiency.py'
MODELS = ROOT / 'model_comparison/run_models.py'
STAGES = ['forecast', 'surveillance', 'efficiency', 'models']


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


class Runner:
    def __init__(self, run, threads):
        self.run = run
        self.work = run / 'work'
        self.work.mkdir(parents=True)
        self.logs = run / 'logs'
        self.logs.mkdir()
        self.env = dict(os.environ, NEPSE_WORK=self.work.as_posix(), OMP_NUM_THREADS=str(threads),
                        OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONUTF8='1')
        self.threads = threads
        self.commands = []

    def call(self, script, *args, capture_json=None, label=None):
        name = label or script.stem
        cmd = [sys.executable, '-u', script.as_posix(), *[x.as_posix() if isinstance(x, Path) else str(x) for x in args]]
        self.commands.append(cmd[1:])
        write_json(self.run/'commands.json', self.commands)
        print(f'\n== {name} ==', flush=True)
        lines = []
        with (self.logs/f'{name}.txt').open('w', encoding='utf-8') as log:
            process = subprocess.Popen(cmd, cwd=ROOT, env=self.env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                if capture_json:
                    lines.append(line)
            code = process.wait()
        if code:
            raise RuntimeError(f'{name} exited {code}; see {self.logs/name}.txt')
        if capture_json:
            # Each of the captured scripts ends with one JSON object, optionally pretty printed.
            text = ''.join(lines).strip()
            decoder = json.JSONDecoder()
            result = None
            for pos, char in enumerate(text):
                if char != '{':
                    continue
                try:
                    value, end = decoder.raw_decode(text[pos:])
                except json.JSONDecodeError:
                    continue
                if not text[pos+end:].strip():
                    result = value
                    break
            if result is None:
                raise RuntimeError(f'{name} did not emit a final JSON result')
            write_json(capture_json, result)

    def forecast(self, csv_dir):
        self.call(CORE/'fs_agg.py', csv_dir)
        import pandas as pd
        rows = sum(int(pd.read_pickle(p)['rows']) for p in (self.work/'fsagg').glob('*_qc.pkl'))
        if rows != EXPECTED_TRADES:
            raise ValueError(f'Floorsheet rows {rows:,}; expected {EXPECTED_TRADES:,}')
        for name in ['broker_feats', 'reconcile', 'ca_infer2', 'ca_confirm', 'recon2', 'build_panel', 'make_features', 'panel_stats',
                     'run_exp', 'run_live', 'evaluate', 'run_conformal', 'fig']:
            self.call(CORE/f'{name}.py')

    def surveillance(self, csv_dir):
        out = self.run/'surveillance'
        out.mkdir(exist_ok=True)
        store = out/'store'
        self.call(SURV/'build_store.py', csv_dir, store, capture_json=out/'results_store.json')
        self.call(SURV/'verify_store.py', SURV, store, csv_dir, capture_json=out/'verify_store.json')
        self.call(SURV/'bench_query.py', SURV, store, csv_dir, capture_json=out/'results_query.json')
        self.call(SURV/'build_features.py', SURV, store, out/'features.pkl', capture_json=out/'results_features.json')
        self.call(SURV/'sketch_eval.py', SURV, store, capture_json=out/'results_sketch.json')
        self.call(SURV/'detect_eval.py', SURV, store, out/'results_detect.json')
        self.call(SURV/'forensics_sim.py', SURV, store, out/'results_forensics_sim.json')

    def efficiency(self, csv_dir):
        subset = self.run/'benchmark_csv'
        subset.mkdir()
        names = ['floorsheet_part30_2024-01-18_to_2024-02-07.csv','floorsheet_part31_2024-02-08_to_2024-03-18.csv',
                 'floorsheet_part32_2024-03-19_to_2024-05-08.csv','floorsheet_part33_2024-05-09_to_2024-06-16.csv']
        for name in names:
            source = csv_dir/name
            if not source.exists():
                raise FileNotFoundError(f'Original benchmark subset file missing: {name}')
            target = subset/name
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        self.call(SURV/'bench_duckdb.py', subset, self.run/'duckdb', '--threads', self.threads, '--month', '2024-01')
        self.call(EFF, subset, self.run/'efficiency', '--threads', self.threads, '--last', 10)

    def models(self):
        out = self.run/'models'
        common = ['--work', self.work, '--out', out]
        jobs = [
            ('tabular_baselines', ['--models','persistence,hgb,mlp']),
            ('boosting', ['--models','xgboost,lightgbm,catboost']),
            ('sequence_initial', ['--models','lstm,gru','--targets','dir1,price1','--device','cpu','--epochs',5,'--max_train',200000]),
            ('cnn', ['--models','cnn','--targets','dir1,price1,limup,dir20','--device','cpu','--epochs',5,'--max_train',200000]),
            ('sequence_remaining', ['--models','lstm,gru','--targets','limup,dir20','--device','cpu','--epochs',5,'--max_train',200000]),
            ('tcn', ['--models','tcn','--targets','dir1,price1,limup,dir20','--device','cpu','--epochs',5,'--max_train',200000]),
        ]
        for label, flags in jobs:
            self.call(MODELS, *common, *flags, '--no_summary', label=label)
        self.call(MODELS, *common, '--summary_only', label='model_summary')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--run-dir', type=Path, default=ROOT/'runs/reproduction')
    parser.add_argument('--stage', action='append', choices=STAGES+['forensics-real'], help='Repeat to select stages; default runs all four main stages.')
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--ohlcv', help='Explicit path to original vendor OHLCV SQL/CSV')
    parser.add_argument('--fundamentals', help='Explicit path to original fundamental SQL/CSV')
    parser.add_argument('--ohlcv-table')
    parser.add_argument('--fundamentals-table')
    parser.add_argument('--fundamental-mode', choices=['original', 'estimated-release'], default='original',
                        help='Estimated-release accepts long-format SQL; not exact paper reproduction.')
    parser.add_argument('--original-exports', type=Path, help='Original uncleaned export files for real forensics')
    parser.add_argument('--check-data', action='store_true', help='Validate/extract inputs only, without experiments')
    args = parser.parse_args()
    root, run = args.data.resolve(), args.run_dir.resolve()
    if args.threads < 1:
        parser.error('--threads must be positive')
    if not root.is_dir():
        parser.error(f'Data directory not found: {root}')
    if run.is_relative_to(root) or root.is_relative_to(run):
        parser.error('Input and output directories must be separate')
    if run.exists():
        parser.error(f'Run directory already exists: {run}; choose a new --run-dir (no stale results are reused)')
    stages = list(dict.fromkeys(args.stage or STAGES))
    # Model comparison shares the newly generated panel and features.
    if 'models' in stages and 'forecast' not in stages:
        stages.insert(0, 'forecast')
    needs_bars = 'forecast' in stages
    try:
        # Fail early for missing dumps before expanding GB of archives.
        ohlcv = find_dump(root, 'ohlcv', args.ohlcv) if needs_bars else None
        fund = find_dump(root, 'fundamentals', args.fundamentals) if needs_bars else None
        if 'forensics-real' in stages and not args.original_exports:
            raise ValueError('Real forensics requires --original-exports DIR (original, potentially damaged files).')
        if not args.check_data:
            required = {'numpy','pandas','sklearn'} if set(stages) & {'forecast','surveillance','models'} else set()
            if 'forecast' in stages:
                required.add('matplotlib')
            if 'efficiency' in stages:
                required.add('duckdb')
            if 'models' in stages:
                required.update({'torch','xgboost','lightgbm','catboost'})
            missing = sorted(m for m in required if importlib.util.find_spec(m) is None)
            if missing:
                raise ValueError(f'Missing packages: {missing}. Install requirements.txt first.')
        runner = Runner(run, args.threads)
        versions = {}
        for name in ('numpy','pandas','scikit-learn','matplotlib','duckdb','torch','xgboost','lightgbm','catboost'):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        write_json(run/'environment.json', {'python':sys.version,'platform':platform.platform(),'threads':args.threads,'packages':versions})
        write_json(run/'status.json', {'status':'STARTED','stages':stages})
        manifest = {'author_manifest_checked': check_author_manifest(root), 'stages':stages, 'inputs':{}}
        if not manifest['author_manifest_checked']:
            print('No author SHA256SUMS supplied; original vintage is not independently authenticated.')
        if needs_bars:
            bars = load_ohlcv(ohlcv, args.ohlcv_table)
            manifest['fundamental_mode'] = args.fundamental_mode
            if args.fundamental_mode == 'estimated-release':
                from nepse_repro.inputs import read_dump
                from nepse_repro.fundamentals import pivot_metrics
                fundamentals, details = pivot_metrics(read_dump(fund, args.fundamentals_table))
                write_json(run/'fundamental_conversion.json', details)
                print('Estimated-release fundamentals:', json.dumps(details), flush=True)
                print('Alternative input/methodology: not exact reproduction of the original paper.', flush=True)
            else:
                fundamentals = load_fundamentals(fund, args.fundamentals_table)
            if len(bars) != EXPECTED_BARS or (args.fundamental_mode == 'original' and len(fundamentals) != EXPECTED_FUND):
                raise ValueError(f'Input vintage differs: vendor bars {len(bars):,} (expected {EXPECTED_BARS:,}); '
                                 f'fundamental rows {len(fundamentals):,} (expected {EXPECTED_FUND:,}). Use the original snapshots.')
            for name, frame, path in [('ohlcv', bars, ohlcv), ('fund_raw', fundamentals, fund)]:
                frame.to_pickle(runner.work/f'{name}.pkl')
                manifest['inputs'][name] = {'file':path.name,'rows':len(frame),'sha256':sha256(path)}
            del bars, fundamentals
        csv_dir = run/'csv'
        if set(stages) & set(STAGES):
            manifest['floorsheet_parts'] = extract_floorsheet(root, csv_dir)
            # Count records without loading 95.7M trades into memory. Canonical CSVs have one record per line.
            rows = 0
            for part in csv_dir.glob('*.csv'):
                with part.open('rb') as stream:
                    rows += sum(1 for _ in stream)-1
            manifest['floorsheet_rows'] = rows
            if rows != EXPECTED_TRADES:
                raise ValueError(f'Floorsheet vintage differs: {rows:,} rows vs {EXPECTED_TRADES:,} expected')
        write_json(run/'input_manifest.json', manifest)
        if args.check_data:
            write_json(run/'status.json', {'status':'INPUTS_CHECKED','stages':stages})
            print('Input structure and required record counts checked. No experiment was run.')
            return 0
        if 'forecast' in stages:
            runner.forecast(csv_dir)
        if 'surveillance' in stages:
            runner.surveillance(csv_dir)
        if 'efficiency' in stages:
            runner.efficiency(csv_dir)
        if 'models' in stages:
            runner.models()
        if 'forensics-real' in stages:
            out = run/'surveillance/results_forensics_real.json'
            out.parent.mkdir(exist_ok=True)
            exports = [p for p in data_files(args.original_exports.resolve()) if p.suffix.lower() in {'.zip','.csv'}]
            if not exports:
                raise ValueError('No original exports found')
            runner.call(SURV/'forensics.py', out, *exports)
        report = verify(run, stages)
        write_json(run/'verification.json', report)
        write_json(run/'status.json', {'status':report['status'],'stages':stages})
        for name, result in report['checks'].items():
            print(result['status'], name, f"({len(result['differences'])} differences)")
        return 0 if report['status']=='MATCH' else 1
    except (Exception, KeyboardInterrupt) as exc:
        if run.exists():
            write_json(run/'status.json', {'status':'FAILED','stages':stages,'error':str(exc)})
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
