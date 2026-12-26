import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from server import jobs, storage
from server.jobs import queue


class SubmissionReplayTest(unittest.TestCase):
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
        self.project = storage.create_project("Two drafts")["id"]
        self.body = {"action": "generate", "seed": 11, "submission_id": "verse-one"}

    def plan(self, lyrics, *, instrumental=False):
        saved = storage.load_plan(self.project)
        storage.save_plan(
            self.project,
            {**saved, "lyrics": lyrics, "instrumental": instrumental, "duration_sec": 10},
        )

    def submit(self, **overrides):
        return jobs.enqueue_job(self.project, {**self.body, **overrides})

    def render(self, lyrics, **overrides):
        self.plan(lyrics)
        job = self.submit(**overrides)
        self.assertTrue(jobs.process_one_queued_job())
        done = jobs.get_job(job["id"])
        self.assertEqual(done["status"], "done", done["error"])
        return done

    def test_restart_returns_original_delivery_despite_unrenderable_new_draft(self):
        first = self.render("First take lyric")
        second = self.render("Second take lyric", submission_id="verse-two", seed=22)
        storage.set_active_take(self.project, second["take_id"])
        self.plan("Third unfinished draft", instrumental=True)
        program = (
            "import json, sys; from server import jobs; jobs.init_db(); "
            "print(json.dumps(jobs.enqueue_job(sys.argv[1], json.loads(sys.argv[2]))))"
        )
        restarted = json.loads(
            subprocess.check_output(
                [sys.executable, "-c", program, self.project, json.dumps(self.body)], text=True
            )
        )
        self.assertEqual(restarted, first)
        self.assertEqual(jobs.queue_counts(), {"queued": 0, "running": 0})
        for named, expected, lyrics in [
            (first["take_id"], first, "First take lyric"),
            (None, second, "Second take lyric"),
        ]:
            with zipfile.ZipFile(
                BytesIO(storage.build_export_zip(self.project, False, named))
            ) as bundle:
                manifest = json.loads(bundle.read("manifest.json"))
                self.assertEqual(manifest["take"]["id"], expected["take_id"])
                self.assertEqual(manifest["take"]["actual"]["lyrics"], lyrics)
                self.assertEqual(
                    json.loads(bundle.read("plan.json"))["lyrics"], "Third unfinished draft"
                )
                self.assertEqual(
                    bundle.read("mix.wav"),
                    storage.take_audio_path(self.project, expected["take_id"]).read_bytes(),
                )
                self.assertNotIn("lyrics.lrc", bundle.namelist())

    def test_conflicting_seed_is_still_a_conflict_with_no_free_space(self):
        self.submit()
        with patch.object(queue, "free_disk_bytes", return_value=0):
            with self.assertRaises(jobs.SubmissionConflict):
                self.submit(seed=12)
            with self.assertRaisesRegex(jobs.JobError, "free"):
                self.submit(submission_id="new")
        self.assertEqual(jobs.queue_counts()["queued"], 1)

    def test_pending_deletion_is_not_a_successful_replay(self):
        self.submit()
        jobs.begin_project_deletion(self.project)
        with self.assertRaisesRegex(jobs.JobError, "being deleted"):
            self.submit()

    def test_same_key_in_another_project_remains_independent(self):
        first = self.submit()
        self.project = storage.create_project("Another")["id"]
        other = self.submit()
        self.assertNotEqual(first["id"], other["id"])

    def test_training_replay_keeps_existing_trimmed_name_semantics(self):
        sources = []
        for _ in range(jobs.MIN_LORA_SOURCE_TAKES):
            take, directory = storage.allocate_take_dir(self.project)
            with wave.open(str(directory / "mix.wav"), "wb") as audio:
                audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x00\x00")
            sources.append(take)
        request = {
            "action": "train_lora",
            "source_take_ids": sources,
            "name": "  choir  ",
            "submission_id": "training",
        }
        first = jobs.enqueue_job(self.project, dict(request))
        self.assertEqual(jobs.read_job(first["id"])["payload"]["name"], "choir")
        again = jobs.enqueue_job(self.project, {**request, "name": "choir"})
        self.assertEqual(again, first)
        self.assertEqual(first["status"], "queued")

    def test_competing_first_submissions_return_the_same_job(self):
        barrier = threading.Barrier(2)
        resolve = queue._resolve_creation

        def simultaneous(*args):
            barrier.wait(timeout=5)
            return resolve(*args)

        with (
            patch.object(queue, "_resolve_creation", side_effect=simultaneous),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            pending = [pool.submit(self.submit) for _ in range(2)]
            results = [future.result()["id"] for future in pending]
        self.assertEqual(results[0], results[1])
        self.assertEqual(jobs.queue_counts()["queued"], 1)


if __name__ == "__main__":
    unittest.main()
