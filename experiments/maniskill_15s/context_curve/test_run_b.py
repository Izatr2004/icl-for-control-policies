"""CPU-only regression checks for Run B routing, checkpoints and restart behavior."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import fair_run
import jimmy_15s_teacher as original
import reproduce_jimmy as replica
import schedule
from fair_design import JIMMY_15S, REPLICA, SEEDS, all_groups, queries
from protocol import JIMMY


class RunBTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.input = self.temp/"input"
        self.input.mkdir()
        self.pin = self.temp/"teacher.json"
        self.request = self.temp/"request.json"
        self.request.touch()
        for patcher in (patch.multiple(original, INPUT=self.input, PIN=self.pin, RUN_B=self.temp,
                                        REJECTED=self.temp/"rejected.json"),
                        patch.multiple(fair_run, REQUEST=self.request, REPRODUCE_REQUEST=self.request,
                                       PIN=self.pin)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_priority(self):
        def plan():
            jobs = fair_run.plan()
            keys = set()
            for key, _, dependencies, cmd in jobs:
                self.assertNotIn(key, keys)
                self.assertTrue(set(dependencies).issubset(keys))
                self.assertTrue(Path(__file__).with_name(cmd[0]+".py").exists())
                keys.add(key)
            return keys
        local = plan()
        self.assertIn("reproduce-train", local)
        self.assertIn("report-"+REPLICA,local)
        self.assertNotIn("report-"+JIMMY_15S,local)
        with zipfile.ZipFile(self.input/"teacher.pt", "w") as z:
            z.writestr("archive/test", "placeholder")
        waiting = plan()
        self.assertIn("pin-"+JIMMY_15S,waiting)
        self.assertIn("reproduce-train",waiting)
        self.pin.touch()
        preferred = plan()
        self.assertIn("report-"+JIMMY_15S, preferred)
        self.assertFalse(any(k.startswith("reproduce") or REPLICA in k for k in preferred))
        for seed in SEEDS:
            self.assertIn(f"train-{JIMMY_15S}-{seed}", preferred)
            self.assertIn(f"train-{REPLICA}-{seed}", local)
        for group in all_groups():
            self.assertEqual(len({queries(src, group) for src in ("jimmy", JIMMY_15S, REPLICA)}), 3)

    def test_shared_admission(self):
        status = self.temp / "primary.json"
        message = dict(time=time.time(), mode="normal", running={}, gpu_admission_limit=5,
                       ready_gpu_jobs=["reproduce-preflight"])
        status.write_text(json.dumps(message))
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.temp)
        Path(".local").mkdir()
        with patch.object(schedule, "nvidia") as cards, patch.object(schedule, "nvidia_rows") as apps:
            apps.return_value = []
            cards.return_value = [("GPU-1", 0, 0), ("GPU-2", 0, 99), ("GPU-3", 1024, 0)]
            self.assertEqual(schedule.gpu_claim(set(), 5, status), ("", None))
            cards.return_value.append(("GPU-4", 0, 0))
            apps.return_value = [("GPU-4", "123")]
            self.assertEqual(schedule.gpu_claim(set(), 5, status), ("", None))
            apps.return_value = None
            self.assertEqual(schedule.gpu_claim(set(), 5), ("", None))
            apps.return_value = []
            uid, spare = schedule.gpu_claim(set(), 5, status)
            self.assertEqual(uid, "GPU-1")
            with spare:
                self.assertEqual(schedule.gpu_claim(set(), 5, status), ("", None))
                uid, teacher = schedule.gpu_claim(set(), 5)
                with teacher:
                    self.assertEqual(uid, "GPU-4")
                    cards.return_value.append(("GPU-5", 0, 0))
                    self.assertEqual(schedule.gpu_claim(set(), 2), ("", None))
                    message["ready_gpu_jobs"] = []
                    status.write_text(json.dumps(message))
                    uid, additional = schedule.gpu_claim(set(), 5, status)
                    with additional:
                        self.assertEqual(uid,"GPU-5")
            message.update(time=time.time()-120, ready_gpu_jobs=["reproduce-train"])
            status.write_text(json.dumps(message))
            self.assertEqual(schedule.priority_demand(status),0)

    def test_zip_selection(self):
        path = self.input/"whole_kaggle_export.zip"
        with zipfile.ZipFile(path, "w") as z:
            for session, chosen in (("constant","ckpt_651.pt"),("anneal","ckpt_631.pt")):
                z.writestr(f"{session}/eval/selection.json", json.dumps({"selected":chosen}))
                z.writestr(f"{session}/teacher.pt",session.encode())
        self.assertEqual(original.extract_checkpoint(path),(b"anneal","anneal/teacher.pt"))

    @unittest.skipUnless(JIMMY.is_file(), "Requires archived 5 s PPO")
    def test_old_policy_rejected(self):
        (self.input/"teacher.pt").write_bytes(JIMMY.read_bytes())
        with self.assertRaises(SystemExit) as ex:
            original.freeze()
        self.assertEqual(ex.exception.code,75)
        self.assertIn("five-second",json.loads(original.REJECTED.read_text())["error"])
        self.assertFalse(self.pin.exists())
        self.assertIsNone(original.incoming())

    def test_resume_keeps_annealing(self):
        class Captured(Exception):
            pass
        def capture(wrapper, path, *args):
            text = path.read_text()
            compile(text,str(path),"exec")
            self.assertIn("range(631, args.num_iterations + 1)",text)
            self.assertIn("global_step = 630 * args.batch_size",text)
            self.assertIn("frac = 1.0 - (iteration - 1.0) / args.num_iterations",text)
            self.assertIn("--total_timesteps=100000000", args)
            self.assertIn("--anneal_lr",args)
            self.assertIn("--checkpoint=ckpt_631.pt",args)
            raise Captured()
        (self.temp/"ppo.py").write_bytes((replica.MS/replica.PPO_PATH).read_bytes())
        with patch.object(replica,"ROOT",self.temp), patch.object(replica,"run",capture), \
                patch.object(replica,"latest",return_value=(631,Path("ckpt_631.pt"))):
            with self.assertRaises(Captured):
                replica.train()

if __name__ == "__main__":
    unittest.main()

