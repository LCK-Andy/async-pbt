"""Atomic publication and checkpoint-integrity tests (core only)."""

import json

import pytest
import yaml

from async_pbt import pbt_utils


def test_sha256_and_integrity_verification(tmp_path):
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"payload")
    digest = pbt_utils.sha256_file(checkpoint)
    metadata = {"checkpoint_sha256": digest, "checkpoint_size_bytes": 7}

    pbt_utils.verify_checkpoint_integrity(checkpoint, metadata)

    checkpoint.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        pbt_utils.verify_checkpoint_integrity(checkpoint, metadata)


def test_integrity_verification_rejects_size_mismatch(tmp_path):
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"payload")
    metadata = {
        "checkpoint_sha256": pbt_utils.sha256_file(checkpoint),
        "checkpoint_size_bytes": 999,
    }

    with pytest.raises(ValueError, match="size mismatch"):
        pbt_utils.verify_checkpoint_integrity(checkpoint, metadata)


def test_stage_restart_records_and_verifies_copy(tmp_path):
    donor_checkpoint = tmp_path / "donor.pth"
    donor_checkpoint.write_bytes(b"donor-bytes")
    donor = {
        "checkpoint": str(donor_checkpoint),
        "checkpoint_sha256": pbt_utils.sha256_file(donor_checkpoint),
        "policy_idx": 1,
        "frame": 10,
        "params": {},
        "lineage": "member-1",
    }
    recipient = {"policy_idx": 0, "frame": 20, "epoch": 3}

    checkpoint, metadata_path = pbt_utils.stage_restart(
        tmp_path / "000", donor, recipient, {"learning_rate": 0.001}
    )
    with open(metadata_path) as stream:
        metadata = yaml.safe_load(stream)

    with open(checkpoint, "rb") as stream:
        assert stream.read() == b"donor-bytes"
    assert metadata["checkpoint_sha256"] == pbt_utils.sha256_file(checkpoint)
    assert metadata["checkpoint_size_bytes"] == len(b"donor-bytes")
    assert metadata["policy_idx"] == 0
    assert metadata["recipient_frame"] == 20
    pbt_utils.verify_checkpoint_integrity(checkpoint, metadata)


def test_stage_restart_rejects_a_donor_that_changed(tmp_path):
    donor_checkpoint = tmp_path / "donor.pth"
    donor_checkpoint.write_bytes(b"donor-bytes")
    donor = {
        "checkpoint": str(donor_checkpoint),
        "checkpoint_sha256": "0" * 64,
        "policy_idx": 1,
        "frame": 10,
        "params": {},
    }
    recipient = {"policy_idx": 0, "frame": 20, "epoch": 3}

    with pytest.raises(ValueError, match="Donor checkpoint changed"):
        pbt_utils.stage_restart(tmp_path / "000", donor, recipient, {})


def test_atomic_yaml_and_json_leave_no_temporary_files(tmp_path):
    yaml_path = tmp_path / "record.yaml"
    json_path = tmp_path / "record.json"

    pbt_utils.atomic_yaml(yaml_path, {"value": 1})
    pbt_utils.atomic_json(json_path, {"value": 2})

    assert yaml.safe_load(yaml_path.read_text()) == {"value": 1}
    assert json.loads(json_path.read_text()) == {"value": 2}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["record.json", "record.yaml"]
