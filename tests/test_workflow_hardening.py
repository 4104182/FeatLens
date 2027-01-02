"""Guard tests ensuring GitHub Actions workflows enforce least-privilege and timeouts."""

from __future__ import annotations

import pathlib
import unittest

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


class TestWorkflowHardening(unittest.TestCase):
    def test_workflows_have_permissions_timeouts_and_no_persisted_credentials(self) -> None:
        workflows = sorted(WORKFLOWS_DIR.glob("*.yml"))
        self.assertGreater(len(workflows), 0)

        missing_permissions: list[str] = []
        missing_timeouts: list[str] = []
        persisted_checkouts: list[str] = []

        for wf in workflows:
            data = yaml.safe_load(wf.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, f"{wf.name} did not parse as a mapping")
            if "permissions" not in data:
                missing_permissions.append(wf.name)

            jobs = data.get("jobs", {})
            self.assertIsInstance(jobs, dict)
            for job_id, job in jobs.items():
                timeout = job.get("timeout-minutes")
                if not isinstance(timeout, (int, float)) or timeout <= 0:
                    missing_timeouts.append(f"{wf.name}:{job_id}")
                for step in job.get("steps", []):
                    uses = str(step.get("uses", ""))
                    if uses.startswith("actions/checkout@"):
                        with_cfg = step.get("with") or {}
                        if with_cfg.get("persist-credentials") is not False:
                            persisted_checkouts.append(f"{wf.name}:{job_id}")

        self.assertEqual(missing_permissions, [], f"missing top-level permissions: {missing_permissions}")
        self.assertEqual(missing_timeouts, [], f"jobs missing timeout-minutes: {missing_timeouts}")
        self.assertEqual(persisted_checkouts, [], f"checkouts missing persist-credentials: false: {persisted_checkouts}")


if __name__ == "__main__":
    unittest.main()
