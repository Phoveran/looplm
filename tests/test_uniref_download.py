"""Verify the mirror queue preserves partial compressed ranges across retries."""

import gzip
import importlib.util
import random
from pathlib import Path

import pytest
from urllib3.exceptions import ProtocolError


def downloader():
    script = Path(__file__).resolve().parents[1] / "scripts" / "download-uniref.py"
    spec = importlib.util.spec_from_file_location("uniref_download", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CompressedRange:
    def __init__(self, data, interrupt):
        self.data = data
        self.interrupt = interrupt
        self.raw = self

    def stream(self, chunk_size, decode_content):
        assert decode_content is False
        for start in range(0, len(self.data), chunk_size):
            yield self.data[start:start + chunk_size]
            if self.interrupt:
                raise ProtocolError("Simulated interrupted transfer")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def test_resume_and_raw_bytes(tmp_path, monkeypatch):
    module = downloader()
    rng = random.Random(42)
    size = 131072
    archive = gzip.compress(rng.randbytes(size * 7 + 555))
    monkeypatch.setattr(module, "CHUNK", size)
    monkeypatch.setattr(module, "SIZE", len(archive))
    # Preserve one complete and one partial range from the previous process.
    (tmp_path / "00000.part").write_bytes(archive[:size])
    (tmp_path / "00001.part").write_bytes(archive[size:size + 512])
    requests = []

    def response(base, start, end, session):
        requests.append((start, end))
        return CompressedRange(archive[start:end + 1], start == 2 * size)

    monkeypatch.setattr(module, "range_response", response)
    count = (len(archive) + size - 1) // size
    module.download_ranges(["site-a", "site-b"], tmp_path, count, 2)
    restored = b"".join(p.read_bytes() for p in sorted(tmp_path.glob("*.part")))
    assert restored == archive
    assert min(start for start, _ in requests) == size + 512
    assert (2 * size + 65536, 3 * size - 1) in requests


def test_malformed_content_range_rejected():
    module = downloader()
    class Session:
        def get(self, *args, **kwargs):
            return type("Response", (), {
                "status_code": 206, "headers": {"Content-Range": "bytes 12-16/17"},
                "close": lambda self: None, "raise_for_status": lambda self: None,
            })()
    with pytest.raises(OSError, match="Unexpected byte range"):
        module.range_response("https://example.invalid/", 0, 15, Session())
