"""Retention and orphan-collection tests for pbt_utils.cleanup (core only)."""

import yaml

from async_pbt.pbt_utils import cleanup


def _publication(root, iteration, checkpoint=None):
    checkpoint = checkpoint or root / f"{iteration:012d}.pth"
    checkpoint.write_bytes(f"checkpoint-{iteration}".encode())
    companion = root / f"{iteration:012d}.yaml"
    companion.write_text(yaml.safe_dump({"schema_version": 2, "checkpoint": str(checkpoint)}))
    return companion


def test_cleanup_keeps_retained_metadata_and_referenced_checkpoints(tmp_path):
    for iteration in range(1, 8):
        _publication(tmp_path, iteration)

    # The newest publication points at an old checkpoint; it must survive even
    # though an older YAML would normally be pruned.
    old_checkpoint = tmp_path / "000000000001.pth"
    (tmp_path / "000000000007.yaml").write_text(
        yaml.safe_dump({"schema_version": 2, "checkpoint": str(old_checkpoint)})
    )

    removed = cleanup({}, tmp_path, keep_back=2, max_yaml=2)

    assert sorted(path.name for path in tmp_path.glob("*.yaml")) == [
        "000000000006.yaml",
        "000000000007.yaml",
    ]
    assert (tmp_path / "000000000001.pth").exists()  # referenced by retained YAML
    assert (tmp_path / "000000000006.pth").exists()  # newest keep_back file
    assert (tmp_path / "000000000007.pth").exists()  # newest keep_back file
    assert not (tmp_path / "000000000002.pth").exists()
    assert not (tmp_path / "000000000003.pth").exists()
    assert removed["yaml"] == 5
    assert removed["checkpoints"] == 4


def test_cleanup_protects_explicit_records(tmp_path):
    checkpoint = tmp_path / "000000000001.pth"
    checkpoint.write_bytes(b"referenced")

    cleanup({0: {"checkpoint": str(checkpoint)}}, tmp_path, keep_back=0, max_yaml=0)

    assert checkpoint.exists()
    assert not list(tmp_path.glob("*.yaml"))


def test_cleanup_removes_unreferenced_orphans_but_not_unrelated_files(tmp_path):
    orphan = tmp_path / "000000000001.pth"
    orphan.write_bytes(b"orphan")
    final = tmp_path / "final.pth"
    final.write_bytes(b"final")
    stale = tmp_path / ".checkpoint-crashed.pth.tmp"
    stale.write_bytes(b"partial")

    cleanup({}, tmp_path, keep_back=0, max_yaml=0)

    assert not orphan.exists()
    assert final.exists()
    assert not stale.exists()
