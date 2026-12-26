import io
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from server import backup


class BackupWriterCheckTests(unittest.TestCase):
    def check(self, setup, expected_code, message):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            projects = root / "projects"
            projects.mkdir()
            source = projects / "lyre.db"
            destination = root / "archive"
            with closing(sqlite3.connect(source)) as conn:
                conn.executescript(setup)
                conn.commit()
            with (
                patch.dict(
                    os.environ, {"LYRE_PROJECTS_DIR": str(projects), "LYRE_DB_PATH": str(source)}
                ),
                patch.object(
                    backup.socket, "create_connection", side_effect=ConnectionRefusedError
                ),
                redirect_stdout(io.StringIO()) as output,
                redirect_stderr(io.StringIO()) as error,
            ):
                code = backup.main(["backup", str(destination)])
            self.assertEqual(code, expected_code)
            self.assertIn(message, output.getvalue() + error.getvalue())
            if expected_code:
                self.assertFalse(destination.exists())
            else:
                self.assertTrue((destination / "backup.json").is_file())

    def test_running_job_without_a_lease_table(self):
        self.check(
            "CREATE TABLE jobs(status TEXT); INSERT INTO jobs VALUES('running');",
            1,
            "job(s) are marked running",
        )

    def test_active_lease_without_a_jobs_table(self):
        now = datetime.now(UTC).isoformat()
        self.check(
            "CREATE TABLE worker_lease(id INTEGER, heartbeat_at TEXT); "
            f"INSERT INTO worker_lease VALUES(1, '{now}');",
            1,
            "a worker is running",
        )

    def test_unreadable_job_status_is_not_evidence_of_stopped_writers(self):
        self.check("CREATE TABLE jobs(legacy_state TEXT);", 1, "cannot verify")

    def test_empty_legacy_database_is_still_backed_up(self):
        self.check("CREATE TABLE old_metadata(value TEXT);", 0, "backed up")

    def test_completed_legacy_job_is_still_backed_up(self):
        self.check(
            "CREATE TABLE jobs(status TEXT); INSERT INTO jobs VALUES('completed');", 0, "backed up"
        )
