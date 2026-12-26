import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from server import jobs, storage
from server.jobs import queue
from worker import mock_worker


class ReclaimedDeliveryTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "LYRE_PROJECTS_DIR": str(root / "projects"),
                    "LYRE_DB_PATH": str(root / "jobs.db"),
                    "LYRE_OUTPUT_DIR": str(root / "output"),
                    "LYRE_WORKER": "mock",
                },
            )
        )
        self.enterContext(patch.object(queue, "free_disk_bytes", return_value=10**12))
        jobs.init_db()
        self.project = storage.create_project("Restart", query="synthetic music")["id"]
        self.job = jobs.enqueue_job(self.project, {"action": "generate", "seed": 42})["id"]

    def sql(self, query, params=()):
        with closing(jobs._connect()) as db:
            db.execute(query, params)
            db.commit()

    def prepare(self, remote, publish):
        claim = jobs.claim_next_queued_job()
        if remote:
            jobs.record_remote_handle(self.job, claim["attempt_token"], "fictional-job")
        else:
            for _ in range(jobs.MAX_ATTEMPTS - 1):
                self.assertEqual(jobs.reclaim_stale_jobs(stale_after=-1), [self.job])
                claim = jobs.claim_next_queued_job()
            self.assertEqual(claim["attempt"], jobs.MAX_ATTEMPTS)
        if not publish:
            return None
        self.sql("""CREATE TRIGGER delay_completion BEFORE UPDATE OF status ON jobs
                    WHEN NEW.status='done'
                    BEGIN SELECT RAISE(ABORT,'fixture: lost completion'); END""")
        jobs.run_claimed_job(claim)
        (take,) = storage.list_takes(self.project)
        self.assertEqual(take["job_id"], self.job)
        self.assertIsNone(storage.load_project(self.project)["active_take_id"])
        self.assertEqual(jobs.get_job(self.job)["status"], "running")
        self.sql("DROP TRIGGER delay_completion")
        return take["id"]

    def recover(self):
        self.enterContext(
            patch.object(mock_worker, "run_job", side_effect=AssertionError("rendered twice"))
        )
        jobs.init_db()
        self.assertEqual(jobs.reclaim_stale_jobs(stale_after=-1), [self.job])
        self.assertFalse(jobs.process_one_queued_job())
        return jobs.read_job(self.job)

    def kept(self, remote):
        take_id = self.prepare(remote, publish=True)
        before = storage.take_audio_path(self.project, take_id).read_bytes()
        result = self.recover()
        self.assertEqual((result["status"], result["take_id"]), ("done", take_id))
        with closing(jobs._connect()) as db:
            backend = db.execute(
                "SELECT render_backend FROM jobs WHERE id=?", (self.job,)
            ).fetchone()[0]
        self.assertEqual(backend, "mock")
        self.assertEqual(storage.load_project(self.project)["active_take_id"], take_id)
        self.assertEqual(
            storage.build_export_manifest(self.project, include_stems=False)["take"]["id"], take_id
        )
        self.assertEqual([t["id"] for t in storage.list_takes(self.project)], [take_id])
        self.assertEqual(storage.take_audio_path(self.project, take_id).read_bytes(), before)

    def test_saved_take_on_last_attempt(self):
        self.kept(remote=False)

    def test_saved_take_has_known_outcome_even_with_remote_handle(self):
        self.kept(remote=True)

    def test_missing_remote_result_is_not_resubmitted(self):
        self.prepare(remote=True, publish=False)
        job = self.recover()
        self.assertEqual(job["status"], "error")
        self.assertIn("may repeat paid compute", job["error"])

    def test_missing_local_result_does_not_bypass_attempt_limit(self):
        self.prepare(remote=False, publish=False)
        job = self.recover()
        self.assertEqual(job["status"], "error")
        self.assertIn("heartbeat lost", job["error"])

    def test_missing_artifact_does_not_confirm_remote_success(self):
        take_id = self.prepare(remote=True, publish=True)
        take_dir = storage.take_audio_path(self.project, take_id).parent
        for name in ("mix.wav", "mix.mp3"):
            (take_dir / name).unlink(missing_ok=True)
        self.assertEqual(self.recover()["status"], "error")
        self.assertIsNone(storage.load_project(self.project)["active_take_id"])

    def test_completion_write_can_wait_another_poll_without_requeue(self):
        take = self.prepare(remote=False, publish=True)
        self.sql("""CREATE TRIGGER still_busy BEFORE UPDATE OF status ON jobs
                    WHEN NEW.status='done'
                    BEGIN SELECT RAISE(ABORT,'completion still unavailable'); END""")
        self.assertEqual(jobs.reclaim_stale_jobs(stale_after=-1), [])
        self.assertFalse(jobs.process_one_queued_job())
        self.assertEqual(jobs.read_job(self.job)["status"], "running")
        self.sql("DROP TRIGGER still_busy")
        self.assertEqual(self.recover()["take_id"], take)

    def test_unreadable_take_does_not_stop_other_queue_work(self):
        take = self.prepare(remote=True, publish=True)
        with patch.object(
            storage, "get_take", side_effect=PermissionError("temporarily unreadable")
        ):
            self.assertEqual(jobs.reclaim_stale_jobs(stale_after=-1), [])
        self.assertEqual(jobs.get_job(self.job)["status"], "running")
        self.assertEqual(self.recover()["take_id"], take)

    def test_truncated_take_does_not_leave_the_job_running(self):
        self.prepare(remote=True, publish=False)
        _, damaged = storage.allocate_take_dir(self.project)
        (damaged / "meta.json").write_text('{"id":', encoding="utf-8")
        self.assertEqual(self.recover()["status"], "error")

    def test_cancelled_attempt_is_not_revived(self):
        self.prepare(remote=True, publish=False)
        jobs.cancel_job(self.job)
        self.assertEqual(self.recover()["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
