"""Synthetic regression checks for the alternative long-format input."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd
from nepse_repro.fundamentals import pivot_metrics
from nepse_repro.inputs import load_fundamentals
from nepse_repro.verify import verify

ROOT = Path(__file__).resolve().parents[1]


class FundamentalTests(unittest.TestCase):
    def frame(self):
        rows = [('Earnings per Share (EPS Annualized - Rs.)', '24.87'),
                ('EPS - TTM', '999'), ('Return on Equity (ROE %)', '22.33'),
                ('Debt-Equity (times)', '2.0'), ('Debt-Equity (times)', '3.0')]
        return pd.DataFrame([dict(symbol='TEST', fiscal_year='2079/2080', quarter='1',
                                  date='2022-11-15', date_basis='supplied_estimate', metric=m, value_1=v)
                             for m,v in rows])

    def test_pivot_and_missing_values(self):
        frame, report = pivot_metrics(self.frame())
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.eps.iloc[0], 24.87)
        self.assertEqual(frame.roe.iloc[0], 22.33)
        self.assertTrue(pd.isna(frame.debt_to_equity.iloc[0]))
        self.assertTrue(pd.isna(frame.revenue_growth.iloc[0]))
        self.assertTrue(pd.isna(frame.sector_id.iloc[0]))
        self.assertEqual(report['conflicting_selected_metrics']['debt_to_equity'], 1)

    def test_original_loader_rejects_long_format(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'fundamentals.csv'
            self.frame().to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'estimated-release'):
                load_fundamentals(path)

    def test_release_join_and_nominal_proxy(self):
        with tempfile.TemporaryDirectory() as d:
            frame, _ = pivot_metrics(self.frame())
            frame.to_pickle(Path(d)/'fund_raw.pkl')
            script = """
import pandas as pd
from features import fund_feats
p = pd.DataFrame({'symbol':['TEST']*3,'date':pd.to_datetime(['2022-11-14','2022-11-15','2022-11-16']), 'close':[100.]*3,'F':[1.]*3})
pit = fund_feats(p,'pit')
assert pd.isna(pit.f_eps.iloc[0])
assert pit.f_eps.iloc[1] == 24.87
assert pit.f_days_since_fund.iloc[1] == 0
assert fund_feats(p,'nominal_live').f_eps.iloc[1] == 24.87
assert fund_feats(p,'nominal').f_eps.iloc[0] == 24.87
"""
            proc = subprocess.run([sys.executable,'-c',script], cwd=ROOT/'analysis/scripts',
                                  env=dict(os.environ, NEPSE_WORK=d), capture_output=True, text=True)
            self.assertEqual(proc.returncode,0,proc.stderr)

    def test_alternative_cannot_claim_exact_match(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            (path/'input_manifest.json').write_text(json.dumps({'fundamental_mode':'estimated-release'}))
            report=verify(path,['forecast'])
            self.assertEqual(report['status'],'NOT_VERIFIED')
            self.assertEqual(report['checks']['fundamental_protocol']['status'],'DIFFER')
