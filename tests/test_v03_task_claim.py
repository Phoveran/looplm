from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import runpy
from unittest.mock import patch
import pytest

MODULE = Path(__file__).resolve().parents[1] / "scripts/v03_task_claim.py"
spec = importlib.util.spec_from_file_location("v03_task_claim", MODULE)
claim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(claim)


def test_worker_defers_invisible_checkpoint_without_blocking_ready_work(tmp_path):
    worker = runpy.run_path(str(MODULE.with_name("improve-v03.py")))["worker_once"]
    control = tmp_path / "control"
    tasks = control / "tasks"
    tasks.mkdir(parents=True)
    calls = []

    def score(job, *unused):
        calls.append(job["key"])
        Path(job["output"]).write_text("done")

    for name in ("a", "b"):
        job = {"key": name, "kind": "val", "adapter": str(tmp_path / (name+".pt")),
               "output": str(tmp_path / (name+".score"))}
        (tasks / (name+".json")).write_text(json.dumps(job))
    ready = tmp_path / "b.pt"
    ready.write_bytes(b"published")
    queue = dict(worker.__globals__["QUEUE"], OUT=tmp_path/"devices", idle_devices=lambda: {0:"gpu"})
    with patch.dict(worker.__globals__, TASKS=tasks, CONTROL=control, HOST="test", QUEUE=queue, train_or_validate=score):
        worker(0, "gpu")
        assert calls == ["b"] and not (control/"owners/a.owner").exists()
        late = tmp_path / "a.pt"
        late.touch()
        worker(0, "gpu")
        assert calls == ["b"] and not (control/"owners/a.owner").exists()
        late.write_bytes(b"published")
        worker(0, "gpu")
        worker(0, "gpu")
    assert calls == ["b","a"]


def test_concurrent_hosts_and_resume(tmp_path):
    hosts = ["dgx3", "dgx4", "dgx8"] * 5
    with ThreadPoolExecutor(max_workers=15) as pool:
        won = list(pool.map(lambda host: claim.owns_task(tmp_path, "test-42", host), hosts))
    winners = {host for host, admitted in zip(hosts, won) if admitted}
    assert len(winners) == 1
    winner = winners.pop()
    owner = tmp_path / "owners/test-42.owner"
    assert owner.samefile(tmp_path / "owners/hosts" / winner)
    assert claim.owns_task(tmp_path, "test-42", winner)
    assert not claim.owns_task(tmp_path, "test-42", next(h for h in hosts if h!=winner))


def test_stale_negative_and_invalid_paths(tmp_path):
    assert claim.owns_task(tmp_path, "test-42", "dgx3")
    original = Path.read_bytes
    def stale(path):
        if path.suffix==".owner":
            raise FileNotFoundError(path)
        return original(path)
    with patch.object(Path, "read_bytes", stale):
        assert not claim.owns_task(tmp_path, "test-42", "dgx8")
    with pytest.raises(ValueError):
        claim.owns_task(tmp_path, "../test", "dgx3")
