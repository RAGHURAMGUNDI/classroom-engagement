import unittest
from analyse import analyse

def fixture():
    rows, phases = [], []
    for m in range(60):
        board = m % 12 < 6
        rows.append({"minute":m,"insufficient":0,"head_up_pct":40 if board else 60,
                     "head_up_pct_valid_lower_bound":8})
        phases.append({"minute":m,"phase":"board" if board else "discussion"})
    return rows, phases

class Tests(unittest.TestCase):
    def test_known_delta(self):
        r,p=fixture()
        self.assertEqual(analyse(r,p),[{"from":"board","to":"discussion","n_transitions":5,
            "mean_delta_pp":20.0,"median_delta_pp":20.0}])
    def test_missing_contributors(self):
        r,p=fixture()
        r[5]["head_up_pct_valid_lower_bound"]=1
        self.assertEqual(analyse(r,p),[])
    def test_gap(self):
        r,p=fixture()
        del r[5]
        self.assertEqual(analyse(r,p),[])
    def test_missing_certificate(self):
        r,p=fixture()
        for row in r: del row["head_up_pct_valid_lower_bound"]
        self.assertEqual(analyse(r,p),[])
    def test_duplicate(self):
        r,p=fixture()
        with self.assertRaises(ValueError): analyse(r+[r[0]],p)

if __name__=="__main__": unittest.main()
