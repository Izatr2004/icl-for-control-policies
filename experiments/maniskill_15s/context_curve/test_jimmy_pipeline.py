"""CPU tests for the one-command Run B handoff."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import approach_state_report as figures
import jimmy_15s_teacher as teacher
import run_jimmy as jobs
from fair_train import check_provenance


class PipelineTests(unittest.TestCase):
    def test_reject_any_other_frozen_teacher(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(teacher, "OUT", Path(tmp)):
            dest = Path(tmp) / jobs.STATE / "teacher.json"
            dest.parent.mkdir()
            record = dict(source=jobs.STATE, teacher_episode_seconds=15, sha256="wrong",
                          selected_checkpoint="ckpt_631.pt")
            dest.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                teacher.pinned()
            record["sha256"] = teacher.SHARED_SHA256
            dest.write_text(json.dumps(record))
            ck = dict(source=jobs.STATE, seed=11, teacher_sha256=record["sha256"])
            check_provenance(ck, jobs.STATE, 11)
            for key in ck:
                with self.assertRaises(ValueError):
                    check_provenance(ck | {key: None}, jobs.STATE, 11)

    def test_stale_marker_cannot_publish(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(figures.report, "ROOT", Path(tmp)), \
                patch.object(figures, "OUT", Path(tmp)), patch.object(figures, "pinned"):
            done = Path(tmp) / "done"
            done.mkdir()
            for src, seed, split in jobs.PANELS:
                (done / f"eval-{src}-{seed}-{split}").touch()
            with self.assertRaisesRegex(RuntimeError, "complete continuous trials"):
                figures.produce(jobs.STATE, require_matched=True)

    def test_paired_gains_drop_a_missed_target_from_both_sides(self):
        keys = figures.report.conditions(False)
        arr = np.zeros((len(keys), 3, 3, 4))
        arr[keys.index("prefix-20"), :, :, :2] = np.array([25, 50, -2.5])[None, :, None]
        arr[keys.index("prefix-20"), :, :, 2:] = np.nan
        arr[keys.index("zero"), :, :, 2:] = 100
        fixture = dict(keys=keys, outcomes=arr, seeds=list(jobs.SEEDS),
                       aligned=np.array([True, True, False, False]), goal_index=np.array([0, 0, 1, 1]))
        paired = {f"sample_{split}_{k}": v for split in jobs.SPLITS for k, v in fixture.items()}
        rows = figures.gains(paired, ("sample",))
        self.assertEqual(len(rows), 84)
        for row in rows:
            self.assertEqual(row["trials"], 6)
            effect = row["scheme"] == "prefix" and row["fraction"] == 20
            self.assertEqual(row["finish_gain_pp"], 25 if effect else 0)
            self.assertEqual(row["reach_gain_pp"], 50 if effect else 0)
            self.assertEqual(row["distance_gain_cm"], 2.5 if effect else 0)

    def test_new_seeds_and_frozen_arms(self):
        stages = []
        with patch.multiple(jobs, prepare=lambda: None, devices=lambda n: ["0", "1", "2"],
                            batch=lambda gpus, work: stages.append(work), check_students=lambda: None,
                            check_nudges=lambda: None, check_continuous=lambda full: None, check_support=lambda: None), \
                patch.object(jobs.cluster, "run") as report, patch.object(jobs.cluster, "pending", return_value=1), \
                patch.object(jobs.cluster, "checkpoint") as checkpoint:
            checkpoint.return_value.is_file.return_value = False
            jobs.run(jobs.argparse.Namespace(prepare_only=False, report_only=False, gpus=3))
            self.assertEqual(stages[1], [("fair_train", jobs.STATE, s) for s in (11, 29, 47)])
            self.assertEqual(len(stages[2]), 3)
            self.assertTrue(all(job[1] == jobs.STATE for stage in stages[:3] for job in stage))
            self.assertEqual({job[1] for job in stages[3]}, {jobs.STATE, "camera", "script"})
            self.assertEqual(len(stages[3]), 18)
            report.assert_called_with("approach_state_report", jobs.STATE, "--require-matched")


if __name__ == "__main__":
    unittest.main()
