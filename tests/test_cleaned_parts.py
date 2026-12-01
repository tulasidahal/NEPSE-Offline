import tempfile
import unittest
import zipfile
from pathlib import Path
from nepse_repro.inputs import extract_floorsheet

HEADER = 'trade_date,trade_time,sn,symbol,buyer,seller,quantity,rate,amount\n'
class CleanedParts(unittest.TestCase):
    def test_eight_archives_and_61_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'data'; root.mkdir()
            out = Path(tmp)/'out'
            for bundle in range(1,9):
                with zipfile.ZipFile(root/f'floorsheet_complete_verified_bundle_{bundle:02d}_of_08.zip','w') as z:
                    for n in range((bundle-1)*8+1,min(bundle*8,61)+1):
                        content = HEADER + f'2024-01-02,11:00:00,{n},TEST,1,2,10,100,1000\n2024-01-01,12:00:00,{n+100},TEST,1,2,10,100,1000\n'
                        z.writestr(f'cleaned_csv_parts/floorsheet_cleaned_part_{n:03d}.csv',content)
                    z.writestr('MANIFEST_THIS_BUNDLE.csv','ignored')
            result = extract_floorsheet(root,out)
            self.assertEqual(len(result),61)
            self.assertEqual(result[0]['file'],'floorsheet_part01_2024-01-01_to_2024-01-02.csv')
            self.assertEqual(result[-1]['file'],'floorsheet_part61_2024-01-01_to_2024-01-02.csv')
            self.assertTrue((out/result[0]['file']).read_text().splitlines()[1].startswith('2024-01-02'))
    def test_duplicate_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'data';root.mkdir()
            data = HEADER+'2024-01-01,11:00:00,1,TEST,1,2,10,100,1000\n'
            (root/'floorsheet_cleaned_part_001.csv').write_text(data)
            (root/'floorsheet_part01_2024-01-01_to_2024-01-01.csv').write_text(data)
            self.assertEqual(len(extract_floorsheet(root,Path(tmp)/'out',1)),1)
            (root/'floorsheet_cleaned_part_001.csv').write_text(data.replace('1000','1001'))
            with self.assertRaisesRegex(ValueError,'Conflicting'):
                extract_floorsheet(root,Path(tmp)/'bad',1)
