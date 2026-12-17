import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/install-comparison-weights.py"
spec = importlib.util.spec_from_file_location("comparison_installer", SCRIPT)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class RangeResponse(io.BytesIO):
    status = 206


class PrefetchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        data = io.BytesIO()
        self.weight = bytes(range(256))
        with tarfile.open(fileobj=data, mode="w:gz") as tar:
            for name, raw in (("config.json", b"{}"), ("pytorch_model.bin", self.weight)):
                member = tarfile.TarInfo(name)
                member.size = len(raw)
                tar.addfile(member, io.BytesIO(raw))
        self.payload = data.getvalue()
        self.artifact = installer.Artifact(len(self.payload), "123", hashlib.md5(self.payload).hexdigest())
        self.requests = []
        model = self.model = "progen2-medium"
        self.state = self.root / f".{model}-123"
        self.prefetch = self.state / "prefetch"
        self.final = self.root / model
        self.generation = self.artifact.generation
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(installer, "CHUNK", 32))
        stack.enter_context(patch.dict(installer.CATALOG, {model: self.artifact}))
        stack.enter_context(patch.object(installer, "urlopen", side_effect=self.urlopen))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def urlopen(self, request, timeout):
        self.assertTrue(request.full_url.endswith("generation=123"))
        start, stop = map(int, request.get_header("Range")[6:].split("-"))
        self.requests.append(start)
        response = RangeResponse(self.payload[start:stop + 1])
        response.headers = {"x-goog-generation": self.generation,
                            "Content-Range": f"bytes {start}-{stop}/{len(self.payload)}"}
        return response

    def test_handoff_with_legacy_marker_and_concurrent_range_owner(self):
        self.prefetch.mkdir(parents=True)
        span = installer.CHUNK
        archive = self.state / "archive.partial"
        with archive.open("wb") as f:
            f.write(self.payload[:span])
            f.truncate(len(self.payload))
        before = archive.read_bytes()
        (self.state / f"0-{span-1}.ok").touch()
        # Simulate a second host owning the next missing range while we fill the tail.
        owned = self.prefetch / f"{span}-{2 * span - 1}.lock"
        with owned.open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            installer.install(self.model, self.root, 1, prefetch_only=True)
            self.assertEqual(self.requests, list(reversed(range(span * 2, len(self.payload), span))))
            self.assertFalse(installer.coverage(self.artifact, self.state, self.final)["ready_for_handoff"])
        self.assertEqual(archive.read_bytes(), before)
        self.assertEqual(len(list(self.state.glob("*.ok"))), 1)
        self.requests.clear()
        installer.install(self.model, self.root, 2, prefetch_only=True)
        self.assertEqual(self.requests, [span])
        self.assertTrue(installer.coverage(self.artifact, self.state, self.final)["ready_for_handoff"])
        self.requests.clear()
        installer.install(self.model, self.root, 3)
        self.assertFalse(self.requests)
        self.assertEqual((self.final / "pytorch_model.bin").read_bytes(), self.weight)
        receipt = json.loads((self.final / installer.RECEIPT).read_text())
        self.assertEqual(receipt["archive_sha256"], hashlib.sha256(self.payload).hexdigest())
        self.assertFalse(list(self.prefetch.glob("*.bin")))

    def test_invalid_publication_and_origin_retry(self):
        report = installer.coverage(self.artifact, self.state, self.final)
        self.assertFalse(self.state.exists())
        self.assertFalse(report["ready_for_handoff"])
        self.generation = "999"
        with self.assertRaisesRegex(ValueError, "generation"):
            installer.install(self.model, self.root, 1, prefetch_only=True)
        self.assertFalse(list(self.prefetch.glob("*.bin")))
        self.assertFalse(list(self.prefetch.glob("*.part")))
        self.generation = self.artifact.generation
        invalid = self.prefetch / "0-31.bin"
        invalid.write_bytes(b"partial")
        self.requests.clear()
        installer.install(self.model, self.root, 2)
        self.assertIn(0, self.requests)
        self.assertEqual((self.final / "pytorch_model.bin").read_bytes(), self.weight)


if __name__ == "__main__":
    unittest.main()
