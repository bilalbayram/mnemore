"""Small functional checks that never request a GPU, download a model or contact a service."""

import base64
import contextlib
import gzip
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from experiments.paths import ARCHIVE, NOTEBOOKS
from mnemore import Memory, Neighborhoods
from mnemore.memory import CapacityError, StaleRevision
from scripts.build_notebooks import FILES, INFO
from scripts.unpack import unpack


class MemoryTests(unittest.TestCase):
    def test_failed_writes_leave_the_source_unchanged(self):
        mem = Memory(max_bytes=128)
        version = mem.commit(0, {"main.py": "VERSION = 1"})
        with self.assertRaises(StaleRevision):
            mem.commit(0, {"main.py": None})
        with self.assertRaises(CapacityError):
            mem.commit(version, {"main.py": None, "large.py": "x" * 200})
        self.assertEqual(mem.snapshot(), [version, {"main.py": "VERSION = 1"}])
        mem.commit(version, {"main.py": None})
        self.assertEqual(mem.snapshot(), [version + 1, {}])

    def test_cross_file_selection_and_limit(self):
        docs = {
            "ui.py": "def show_total():\n    return format_amount()\n",
            "units.py": "def format_amount():\n    return 'EUR'\n",
        }
        index = Neighborhoods(docs)
        snippet, refs = index.search("show_total", len, 200)
        self.assertEqual({path for path, _, _ in refs}, set(docs))
        self.assertIn("EUR", snippet)
        self.assertLessEqual(len(snippet), 200)
        self.assertEqual(index.search("show_total", len, 1), ("", []))
        self.assertEqual(index.search("unknown_word", len, 200), ("", []))

    def test_archive_integrity(self):
        raw = b'{"test": true}'
        b64 = base64.b64encode(gzip.compress(raw)).decode()
        log = f"SHA256 {hashlib.sha256(raw).hexdigest()}\nDATA128 0 {b64}\nEND128 {len(b64)}\n"
        self.assertEqual(unpack(log), raw)
        with self.assertRaises(ValueError):
            unpack(log.replace("DATA128 0", "DATA128 1"))


class ColabTests(unittest.TestCase):
    def test_both_notebooks_offline(self):
        for name, files in FILES.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                doc = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
                cells = ["".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"]
                namespace = {}
                runtime = Mock()
                calls = []

                def fake_process(command, **kwargs):
                    calls.append((command, kwargs))
                    return Mock(stdout=[], wait=lambda: 0)

                with (
                    patch("tempfile.mkdtemp", return_value=folder),
                    patch.dict(
                        sys.modules, {"google": Mock(), "google.colab": Mock(runtime=runtime)}
                    ),
                    patch("threading.Timer"),
                    patch("time.sleep"),
                    patch("subprocess.Popen", side_effect=fake_process),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    for code in cells:
                        exec(code, namespace)
                for rel in files:
                    self.assertTrue((root / rel).is_file(), rel)
                command, args = calls[-1]
                module = INFO[name][3]
                self.assertEqual(command[-2:], ["-m", module])
                self.assertTrue((root / Path(*module.split("."))).with_suffix(".py").exists())
                self.assertEqual(args["cwd"], root)
                self.assertIn(str(root / "src"), args["env"]["PYTHONPATH"].split(os.pathsep))
                self.assertTrue((root / ".cache" / "upstream").is_dir())
                self.assertTrue((root / ".cache" / "repos" / "django").is_dir())
                runtime.unassign.assert_called_once_with()

    def test_run_destinations_are_separate_from_the_archive(self):
        from experiments import paths

        with tempfile.TemporaryDirectory() as folder, patch.object(paths, "RUNS", Path(folder)):
            target = paths.output_file("gpu.json")
            self.assertFalse(target.is_relative_to(ARCHIVE))
            self.assertEqual(target, Path(folder) / "gpu.json")
