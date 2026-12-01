"""Synthetic fixtures using the user's actual nine-column header."""
import csv
import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from nepse_repro.inputs import extract_floorsheet, HEADER

ACTUAL = ['trade_date','sn','symbol','buyer','seller','quantity','rate','amount','trade_time']
ROWS = [['2024-01-02','2024010200000001','TEST','01','02','10','100.00','1000.00','11:01:02'],
        ['2024-01-01','2024010100000002','TEST','02','01','20','110.50','2210.00','']]

class FloorsheetHeaderTests(unittest.TestCase):
    def fixture(self, root, header, rows):
        import io
        buf = io.StringIO(newline='')
        writer = csv.writer(buf, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)
        data = buf.getvalue().encode()
        path = root/'floorsheet_bundle.zip'
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('cleaned_csv_parts/floorsheet_cleaned_part_001.csv',data)
        return path, data

    def test_actual_order_preserves_values_and_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'data'; root.mkdir(); out = Path(tmp)/'out'
            path, raw = self.fixture(root, ACTUAL, ROWS)
            original = path.read_bytes()
            record, = extract_floorsheet(root,out,1)
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(record['file'],'floorsheet_part01_2024-01-01_to_2024-01-02.csv')
            self.assertEqual(record['source_sha256'],hashlib.sha256(raw).hexdigest())
            self.assertTrue(record['column_order_normalized'])
            with (out/record['file']).open(newline='') as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames,HEADER)
                self.assertEqual(list(reader),[dict(zip(ACTUAL,r)) for r in ROWS])

    def test_duplicate_or_missing_field_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'data'; root.mkdir()
            self.fixture(root, ACTUAL[:-1]+['amount'], ROWS)
            with self.assertRaisesRegex(ValueError,'exactly the nine'):
                extract_floorsheet(root,Path(tmp)/'out',1)

    def test_bad_row_width_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'data'; root.mkdir()
            self.fixture(root, ACTUAL, [ROWS[0][:-1]])
            with self.assertRaisesRegex(ValueError,'invalid CSV record'):
                extract_floorsheet(root,Path(tmp)/'out',1)
