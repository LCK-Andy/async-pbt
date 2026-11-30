"""Manifest and JSONL event-log tests (core only)."""

import json

from async_pbt.observability import EventLog, build_manifest, write_manifest


def test_manifest_contains_environment_and_omits_member_identity(tmp_path):
    manifest = build_manifest(
        {"objective": "return", "policy_idx": 3, "num_policies": 4},
        argv=["train.py", "--member=3"],
        extra={"custom": "value"},
    )

    assert manifest["schema_version"] == 1
    assert manifest["pbt"]["objective"] == "return"
    assert manifest["pbt"]["num_policies"] == 4
    assert "policy_idx" not in manifest["pbt"]
    assert manifest["argv"] == ["train.py", "--member=3"]
    assert manifest["custom"] == "value"
    assert "python" in manifest and "packages" in manifest


def test_manifest_is_written_once(tmp_path):
    first = write_manifest(tmp_path, {"objective": "return", "num_policies": 2})
    original = first.read_text()
    second = write_manifest(tmp_path, {"objective": "success_return", "num_policies": 2})

    assert second == first
    assert first.read_text() == original
    assert json.loads(original)["pbt"]["objective"] == "return"


def test_event_log_appends_jsonl_records(tmp_path):
    log = EventLog(tmp_path / "events.jsonl", member=2)

    log.emit("selection", frame=10, reason="warmup", donor=None)
    log.emit("publication", frame=20, checkpoint="/tmp/example.pth", removed={"yaml": 0})

    records = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]

    assert [record["event"] for record in records] == ["selection", "publication"]
    assert all(record["schema_version"] == 1 for record in records)
    assert all(record["member"] == 2 for record in records)
    assert records[0]["reason"] == "warmup"
    assert records[1]["removed"] == {"yaml": 0}
    assert all(isinstance(record["time"], float) for record in records)
