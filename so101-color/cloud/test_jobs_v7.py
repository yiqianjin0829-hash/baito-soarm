"""Exercise the exact cloud bootstrap with local stand-ins for pip and training."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from hashlib import sha256

from cloud.jobs_v7 import HERE, check_budget, job_args


class TestJob(unittest.TestCase):
    def test_cloud_arguments(self):
        self.check_cloud_arguments("v7")

    def test_v8_cloud_arguments(self):
        self.check_cloud_arguments("v8")

    def check_cloud_arguments(self, stage):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = f"red_blue_{stage}_mix/meta/v7_cuts.csv"
            files = {"train_v5_fixed.sh": (HERE.parent/"train_v5_fixed.sh").read_bytes(), data: b"data"}
            manifest = "".join(f"{sha256(v).hexdigest()}  {k}\n" for k, v in files.items())
            version = sha256(manifest.encode()).hexdigest()[:16]
            src = root/"store/inputs"/version
            for name, content in files.items():
                (src/name).parent.mkdir(parents=True, exist_ok=True)
                (src/name).write_bytes(content)
            (src/"manifest.sha256").write_text(manifest)
            for binary in ("apt-get", "python"):
                exe = root/binary
                exe.write_text('#!/bin/bash\nif [[ "$1" == -u ]]; then echo "$*" >> "$HOME/args"; fi\n')
                exe.chmod(0o755)
            opts = job_args("test", "test/bucket", version, stage)
            self.assertEqual(opts["labels"]["experiment"], f"so101-{stage}-position-20k")
            self.assertEqual((opts["timeout"], opts["attempts"]), ("84m", 1))
            cmd = opts["command"]
            cmd[2] = cmd[2].replace("/tmp/v7", tmp+"/work").replace("/store", tmp+"/store")
            env = dict(os.environ, HOME=tmp, PATH=tmp+":"+os.environ["PATH"], **opts["env"])
            subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
            smoke, train = (root/"args").read_text().splitlines()
            self.assertIn("--steps=2 ", smoke)
            self.assertIn("--save_checkpoint=false ", smoke)
            self.assertIn("--steps=20000 ", train)
            self.assertIn("--save_checkpoint=true ", train)
            for row in (smoke, train):
                self.assertIn(f"--dataset.repo_id=local/red_blue_{stage}_mix ", row)
                self.assertIn(f"--job_name=smolvla_red_blue_{stage}_position", row)
                self.assertIn("--save_freq=5000 ", row)
                self.assertIn("--batch_size=8 ", row)
            self.assertEqual((src/"train_v5_fixed.sh").read_bytes(), files["train_v5_fixed.sh"])

    def test_price_and_duplicates(self):
        api = Mock()
        gpu = SimpleNamespace(name="a100-large", unit_label="minute", unit_cost_micro_usd=41667)
        api.list_jobs_hardware.return_value = [gpu]
        api.list_jobs.return_value = []
        self.assertAlmostEqual(check_budget(api, "test"), 3.500028)
        gpu.unit_cost_micro_usd = 45000
        with self.assertRaises(SystemExit):
            check_budget(api, "test")
        gpu.unit_cost_micro_usd = 41667
        api.list_jobs.side_effect = [[], ["previous"]]
        with self.assertRaises(SystemExit):
            check_budget(api, "test")
