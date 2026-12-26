from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from server.storage import jsonio, projects


class ProjectListDuringDeleteTests(TestCase):
    def test_disappearing_project_does_not_hide_its_neighbors(self):
        with TemporaryDirectory() as root:
            base = Path(root)
            removed = base / "a" / "project.json"
            kept = base / "b" / "project.json"
            jsonio._write_json(removed, {"id": "a"})
            jsonio._write_json(kept, {"id": "b", "title": "Still here"})
            read_json = jsonio._read_json

            def read_after_delete(path):
                if path == removed:
                    removed.unlink()
                return read_json(path)

            with (
                patch.object(projects.config, "projects_dir", return_value=base),
                patch.object(jsonio, "_read_json", side_effect=read_after_delete),
            ):
                rows = projects.list_projects()

            self.assertEqual([(r["id"], r["title"]) for r in rows], [("b", "Still here")])

    def test_read_permission_errors_are_not_swallowed(self):
        with TemporaryDirectory() as root:
            base = Path(root)
            jsonio._write_json(base / "a" / "project.json", {"id": "a"})
            with (
                patch.object(projects.config, "projects_dir", return_value=base),
                patch.object(jsonio, "_read_json", side_effect=PermissionError),
                self.assertRaises(PermissionError),
            ):
                projects.list_projects()

    def test_permission_error_is_ignored_only_after_confirmed_removal(self):
        with TemporaryDirectory() as root:
            base = Path(root)
            removed = base / "a" / "project.json"
            kept = base / "b" / "project.json"
            jsonio._write_json(removed, {"id": "a"})
            jsonio._write_json(kept, {"id": "b"})
            read_json = jsonio._read_json

            def read_after_delete(path):
                if path == removed:
                    removed.unlink()
                    raise PermissionError(path)
                return read_json(path)

            with (
                patch.object(projects.config, "projects_dir", return_value=base),
                patch.object(jsonio, "_read_json", side_effect=read_after_delete),
            ):
                self.assertEqual([r["id"] for r in projects.list_projects()], ["b"])
