"""CPU-only release tests, including exclusions, paired changes and endpoint equivalence."""
import csv
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/maniskill_15s/standardized'))
import analysis
from design_spec import PUBLISHED, SEEDS, SOURCES, TICKS, condition, conditions, visible


class StandardizedResults(unittest.TestCase):
    def test_clock(self):
        self.assertEqual(visible(0), ())
        self.assertEqual(visible(20), TICKS)
        self.assertEqual(condition('clock',20),'original')
        self.assertEqual(visible(2),visible(3))
        self.assertEqual(len(set(visible(k) for k in range(21))),13)
        self.assertEqual(len(conditions()),73)
        for k in range(21):
            self.assertEqual(visible(k),tuple(t for t in TICKS if t<15*k))
        for k in (-1,21):
            with self.assertRaises(ValueError):
                visible(k)

    def test_release(self):
        meta, data, common = analysis.load(PUBLISHED)
        rows, comparisons = analysis.analyse(PUBLISHED)
        for table, name in [(rows,'metrics.csv'),(comparisons,'full_minus_approach.csv')]:
            with (PUBLISHED/name).open() as f:
                saved = list(csv.DictReader(f))
            self.assertEqual(len(saved),len(table))
            for a,b in zip(table,saved):
                for key,value in a.items():
                    if isinstance(value,float):
                        self.assertAlmostEqual(value,float(b[key]),places=6)
                    else:
                        self.assertEqual(str(value),b[key])
        self.assertEqual(int(common['id'].sum()),12)
        self.assertEqual(int(common['q4'].sum()),11)
        for row in rows:
            seeds = (11,) if row['panel']=='matched_11' else SEEDS
            split = row['region']
            mask = common[split] if row['sample']=='aligned' else np.ones(12,bool)
            self.assertEqual(row['trials'],20*int(mask.sum())*len(seeds))
            values = [data[row['student'],s,split,row['condition']][1,mask].mean() for s in seeds]
            self.assertAlmostEqual(row['finish_pct'],float(np.mean(values)),places=6)
            if row['k']==0:
                self.assertTrue(all(row[key]==0 for key in analysis.GAINS))
        if meta['stage']=='complete':
            self.assertEqual(len(meta['model_sha256']),9)
        else:
            self.assertEqual({r['student'] for r in rows if r['panel']=='state_three_seeds'},{SOURCES[0]})

    def test_preserved_reference(self):
        # Independent check of the earlier, nudge-trained experiment.
        folder = ROOT/'results/maniskill-run-b'
        with (folder/'metrics.csv').open() as f:
            rows = [r for r in csv.DictReader(f) if r['scheme']=='clock' and r['sample']=='all']
        self.assertEqual(len(rows),126)
        for r in rows:
            self.assertEqual(r['condition'],condition('clock',int(r['k'])))
        end = [r for r in rows if r['k']=='20']
        self.assertEqual(sum(int(r['reaches']) for r in end),24)
        self.assertEqual(sum(int(r['finishes']) for r in end),0)


if __name__ == '__main__':
    unittest.main()
