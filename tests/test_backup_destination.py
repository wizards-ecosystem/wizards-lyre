import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from server import backup


class BackupDestinationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.projects = self.root / "projects"
        self.projects.mkdir()
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "LYRE_PROJECTS_DIR": str(self.projects),
                    "LYRE_DB_PATH": str(self.projects / "lyre.db"),
                },
            )
        )
        self.enterContext(patch.object(backup, "_writers_running", return_value=None))

    def run_backup(self, destination):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as error:
            code = backup.main(["backup", str(destination)])
        return code, error.getvalue()

    def seed_project(self):
        project = self.projects / "demo"
        project.mkdir()
        (project / "project.json").write_text('{"title":"Demo"}', encoding="utf-8")
        with closing(sqlite3.connect(self.projects / "lyre.db")) as db:
            db.execute("CREATE TABLE fixture(id INTEGER PRIMARY KEY)")
            db.execute("INSERT INTO fixture VALUES(7)")
            db.commit()

    def test_empty_project_root_is_not_a_backup_destination(self):
        code, error = self.run_backup(self.projects)
        self.assertEqual(code, 1)
        self.assertIn("outside the projects directory", error)
        self.assertEqual(list(self.projects.iterdir()), [])

    def test_nested_backup_does_not_copy_itself_as_project_data(self):
        self.seed_project()
        target = self.projects / "archives" / "today"
        code, error = self.run_backup(target)
        self.assertEqual(code, 1)
        self.assertIn("outside the projects directory", error)
        self.assertFalse(target.parent.exists())
        self.assertEqual((self.projects / "demo/project.json").read_text(), '{"title":"Demo"}')

    def test_neighbor_with_shared_name_prefix_keeps_project_and_db_separate(self):
        self.seed_project()
        target = self.root / "projects-backup"
        self.assertEqual(self.run_backup(target), (0, ""))
        record = json.loads((target / "backup.json").read_text())
        self.assertEqual(record["projects"], 1)
        self.assertEqual([file["path"] for file in record["files"]], ["demo/project.json"])
        self.assertEqual((target / "projects/demo/project.json").read_text(), '{"title":"Demo"}')
        with closing(sqlite3.connect(target / "lyre.db")) as db:
            self.assertEqual(db.execute("SELECT id FROM fixture").fetchall(), [(7,)])
