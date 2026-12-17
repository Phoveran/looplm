"""Protect held-out sets and immutable split publication against regression."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verifier = load_script("verify-v03-data.py")
runner = load_script("run-v03-data.py")


class DataAcceptance(unittest.TestCase):
    def test_rejects_indirect_legacy_hit_and_incomplete_comparison(self):
        query = dict(search="final-pilot-forward", query_count=3, target_count=1, qualifying_nonself_rows=1)
        meta = {"old":{"cluster_id":"old"}, "new":{"cluster_id":"old"}, "other":{"cluster_id":"other"}}
        args = ("pilot-forward", [("old","pilot1")], query, {"pilot1"}, {"old"}, meta)
        with self.assertRaises(AssertionError):
            verifier.check_legacy(*args, {"old","other"}, 3)
        verifier.check_legacy(*args, {"other"}, 3)
        query["target_count"] = 0
        with self.assertRaises(AssertionError):
            verifier.check_legacy(*args, {"other"}, 3)

    def test_never_rebuilds_an_already_published_directory(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(runner.time,"sleep"):
            p = Path(tmp)
            frozen, accepted = p/"freeze.json", p/"accepted.json"
            calls = []

            def simulate(cmd, **kwargs):
                calls.append(cmd[-1])
                if cmd[-1] == "build":
                    frozen.write_text("{}")
                if calls == ["build","verify","verify"]:
                    accepted.write_text("{}")
                    return mock.Mock(returncode=0)
                return mock.Mock(returncode=1)

            with mock.patch.object(runner,"WORK",p), mock.patch.object(runner.subprocess,"run",side_effect=simulate):
                runner.run("expanded",["build"],frozen)
                runner.run("expanded",["build"],frozen)
                runner.run("accept",["verify"],accepted,recertify=True)
            self.assertEqual(calls,["build","verify","verify"])
