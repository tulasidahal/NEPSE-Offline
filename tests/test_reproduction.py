"""Small synthetic correctness fixtures; never used as paper measurements."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from nepse_repro.inputs import (extract_floorsheet, load_ohlcv, load_fundamentals,
    mysql_rows, sql_table, sha256, check_author_manifest, find_dump, dates)
from nepse_repro.verify import compare, verify_json

ROOT = Path(__file__).resolve().parents[1]
HEADER = 'trade_date,trade_time,sn,symbol,buyer,seller,quantity,rate,amount\n'
PART1 = 'floorsheet_part01_2024-01-01_to_2024-01-01.csv'
PART2 = 'floorsheet_part02_2024-01-02_to_2024-01-02.csv'
CSV1 = HEADER + '2024-01-01,11:00:00,2024010100000001,TEST,1,2,10,100,1000\n2024-01-01,12:00:00,2024010100000002,TEST,2,2,20,110,2200\n'
CSV2 = HEADER + '2024-01-02,11:00:00,2024010200000001,TEST,2,1,5,105,525\n'


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root/'data'
        self.data.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def archives(self):
        for suffix, name, content in [('06_of_08_part_A',PART1,CSV1),('06_of_08_part_B (1)',PART2,CSV2)]:
            with zipfile.ZipFile(self.data/f'floorsheet_complete_verified_bundle_{suffix}.zip','w') as archive:
                archive.writestr('cleaned_csv_parts/'+name, content)
                archive.writestr('excel_safe/'+name, 'ignored')

    def test_split_archives_and_roundtrip(self):
        import pandas as pd
        self.archives()
        output = self.root/'csv'
        records = extract_floorsheet(self.data, output, expected_parts=2)
        self.assertEqual(len(records),2)
        self.assertEqual((output/PART1).read_text(),CSV1)
        work = self.root/'work'
        env = dict(os.environ, NEPSE_WORK=str(work))
        subprocess.run([sys.executable,str(ROOT/'analysis/scripts/fs_agg.py'),str(output)],env=env,check=True,capture_output=True)
        daily = pd.read_pickle(work/'fs_daily.pkl')
        self.assertEqual(daily.n.sum(),3)
        self.assertEqual(list(daily['first']),[100,105])
        self.assertEqual(list(daily['last']),[110,105])
        self.assertEqual(daily.selfq.sum(),20)
        subprocess.run([sys.executable,str(ROOT/'analysis/scripts/broker_feats.py')],env=env,check=True,capture_output=True)
        features = pd.read_pickle(work/'broker_feats.pkl')
        self.assertEqual(len(features),2)
        surv = ROOT/'analysis/surveillance/scripts'
        store = self.root/'store'
        subprocess.run([sys.executable,str(surv/'build_store.py'),str(output),str(store)],check=True,capture_output=True)
        result = subprocess.check_output([sys.executable,str(surv/'verify_store.py'),str(surv),str(store),str(output)],text=True)
        report = json.loads(result)
        self.assertEqual(report['verified_rows'],3)
        self.assertEqual(report['mismatched_groups'],0)

    def test_missing_and_conflicting_parts(self):
        self.archives()
        with self.assertRaisesRegex(ValueError,'missing'):
            extract_floorsheet(self.data,self.root/'missing',expected_parts=3)
        (self.data/PART1).write_text(CSV1.replace('2200','2201'))
        with self.assertRaisesRegex(ValueError,'Conflicting'):
            extract_floorsheet(self.data,self.root/'conflict',expected_parts=2)

    def test_sql_formats_and_epoch(self):
        p = self.data/'livedata_daywiseadjusted.sql'
        p.write_text("CREATE TABLE `bars` (\n `symbol` varchar(30),\n `date` varchar(20),\n `open` double,\n `high` double,\n `low` double,\n `close` double,\n `volume` double\n);\n"
                     "INSERT INTO `bars` VALUES ('NEPSE','1704067200',100,110,90,105,1000),('TEST','1704067200',10,11,9,10,20);\n",encoding='utf-8')
        self.assertEqual(find_dump(self.data,'ohlcv'),p)
        bars = load_ohlcv(p)
        self.assertEqual(len(bars),2)
        self.assertEqual(str(bars.dt.iloc[0].date()),'2024-01-01')
        self.assertEqual(bars.close.iloc[0],105)
        self.assertEqual(list(mysql_rows("('a,b','it''s',NULL,'NULL','x\\'y');")),[['a,b',"it's",None,'NULL',"x'y"]])
        q = self.data/'fundamentals.sql'
        q.write_text("INSERT INTO `fund` (`symbol`,`date`,`eps`,`roe`,`debt_to_equity`,`revenue_growth`,`pe_ratio`,`pb_ratio`,`sector_id`) VALUES\n('TEST','2023-10-01',2,3,4,5,6,7,1);\n",encoding='utf-8')
        fund = load_fundamentals(q)
        self.assertEqual(len(fund),1)
        self.assertEqual(str(fund.date.iloc[0].date()),'2023-10-01')
        self.assertEqual(len(sql_table(q, 'fund')),1)

    def test_mixed_dates_in_same_column(self):
        import pandas as pd
        values = pd.Series(['1705190400', '2024-01-15', '1705363200000',
                            ' 1705449600.0 ', '2024-01-18 00:00:00',
                            '2024-01-19T00:00:00+05:45'], index=[9, 2, 4, 7, 8, 1])
        expected = pd.Series(pd.date_range('2024-01-14', periods=6), index=values.index)
        pd.testing.assert_series_equal(
            dates(values),
            expected.astype("datetime64[ns]")
        )
        with self.assertRaisesRegex(ValueError, 'row 1'):
            dates(pd.Series(['1705190400', 'not-a-date']))
        with self.assertRaisesRegex(ValueError, 'missing dates'):
            dates(pd.Series(['1705190400', None]))

    def test_legacy_epoch_dates(self):
        import pandas as pd
        values = pd.Series(['869356800', '869443200', '869529600',
                            '869616000', '869702400', '869356800000',
                            '869356800.0', '999993600', '1000080000',
                            '19970720', '2024-01-14', '1705190400000'])
        expected = ['1997-07-20', '1997-07-21', '1997-07-22',
                    '1997-07-23', '1997-07-24', '1997-07-20',
                    '1997-07-20', '2001-09-09', '2001-09-10',
                    '1997-07-20', '2024-01-14', '2024-01-14']
        self.assertEqual(dates(values).dt.strftime('%Y-%m-%d').tolist(), expected)
        with self.assertRaisesRegex(ValueError, 'Invalid or missing dates'):
            dates(pd.Series(['869356800', '12345', 'not-a-date']))

    def test_legacy_epoch_sql_dump(self):
        p = self.data/'adjusted_ohlcv.sql'
        p.write_text("INSERT INTO `bars` (`symbol`,`date`,`open`,`high`,`low`,`close`,`volume`) VALUES "
                     "('NEPSE','869356800',100,110,90,105,1000),"
                     "('NEPSE','869443200000',100,110,90,105,1000),"
                     "('NEPSE','1705190400',100,110,90,105,1000);", encoding='utf-8')
        self.assertEqual(load_ohlcv(p).dt.dt.strftime('%Y-%m-%d').tolist(),
                         ['1997-07-20', '1997-07-21', '2024-01-14'])

    def test_mixed_sql_dump_dates(self):
        p = self.data/'adjusted_ohlcv.sql'
        p.write_text("INSERT INTO `bars` (`symbol`,`date`,`open`,`high`,`low`,`close`,`volume`) VALUES "
                     "('NEPSE','1705190400',100,110,90,105,1000),"
                     "('NEPSE','2024-01-15',100,110,90,105,1000),"
                     "('NEPSE','1705363200000',100,110,90,105,1000);", encoding='utf-8')
        self.assertEqual(load_ohlcv(p).dt.dt.strftime('%Y-%m-%d').tolist(),
                         ['2024-01-14', '2024-01-15', '2024-01-16'])
        q = self.data/'fundamentals.sql'
        q.write_text("INSERT INTO `fund` (`symbol`,`date`,`eps`,`roe`,`debt_to_equity`,`revenue_growth`,`pe_ratio`,`pb_ratio`,`sector_id`) VALUES "
                     "('TEST','1705190400',2,3,4,5,6,7,1),"
                     "('TEST','2024-01-15',2,3,4,5,6,7,1);", encoding='utf-8')
        self.assertEqual(load_fundamentals(q).date.dt.strftime('%Y-%m-%d').tolist(),
                         ['2024-01-14', '2024-01-15'])

    def test_checksum(self):
        p = self.data/'file.csv'
        p.write_text('original')
        self.assertFalse(check_author_manifest(self.data))
        (self.data/'SHA256SUMS').write_text(f'{sha256(p)}  file.csv\n')
        self.assertTrue(check_author_manifest(self.data))
        p.write_text('changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            check_author_manifest(self.data)

    def test_verification_detects_missing_or_changed_values(self):
        reference = self.root/'reference.json'
        observed = self.root/'observed.json'
        reference.write_text('{"n": 10, "auc": 0.6}')
        self.assertEqual(verify_json(reference,observed)['status'],'MISSING')
        observed.write_text('{"n": 10, "auc": 0.6}')
        self.assertEqual(verify_json(reference,observed)['status'],'MATCH')
        observed.write_text('{"n": 11, "auc": 0.6}')
        self.assertEqual(verify_json(reference,observed,0.01)['status'],'DIFFER')
        issues = []
        compare({'valid':True},{'valid':1},'gate',issues)
        self.assertTrue(issues)

    def test_empty_data_fails_without_claiming_reproduction(self):
        run = self.root/'run'
        p = subprocess.run([sys.executable,str(ROOT/'reproduce.py'),'--data',str(self.data),'--run-dir',str(run)],capture_output=True,text=True)
        self.assertNotEqual(p.returncode,0)
        self.assertIn('Expected one ohlcv dump',p.stderr)
        self.assertFalse((run/'verification.json').exists())


if __name__ == '__main__':
    unittest.main()
