"""Tests for scripts/download_domainnet126.py (synthetic zip, no network)."""

from __future__ import annotations

import importlib.util
import io
import stat
import zipfile
from pathlib import Path
from typing import List, Optional

import pytest
from PIL import Image

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "download_domainnet126.py"
_spec = importlib.util.spec_from_file_location("download_domainnet126", _SCRIPT)
dl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl)  # type: ignore[union-attr]
_KNOWN_ZIP_SHA256 = dl.KNOWN_ZIP_SHA256  # saved before the fixture clears it

CLASSES: List[str] = [f"class_{i:03d}" for i in range(dl.NUM_CLASSES)]
EXTRA: List[str] = ["zz_extra_a", "zz_extra_b"]


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _list_text() -> str:
    return "".join(
        f"clipart/{c}/{c}_{j}.png {i}\n" for i, c in enumerate(CLASSES) for j in range(2)
    )


def _make_zip(path: Path, bad_name: Optional[str] = None, symlink: bool = False) -> Path:
    img = _png()
    with zipfile.ZipFile(path, "w") as zf:
        for c in CLASSES + EXTRA:
            for j in range(2):
                zf.writestr(f"clipart/{c}/{c}_{j}.png", img)
        if bad_name:
            zf.writestr(bad_name, b"x")
        if symlink:
            info = zipfile.ZipInfo("clipart/class_000/link.png")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
    return path


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Serve the list file locally; fail loudly if anything tries to download."""
    def fake_fetch(dest: Path) -> str:
        dest.write_text(_list_text())
        return _list_text()

    def no_download(*_a, **_k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(dl, "fetch_list", fake_fetch)
    monkeypatch.setattr(dl, "KNOWN_ZIP_SHA256", None)  # synthetic zips differ
    monkeypatch.setattr(dl, "download", no_download)


def _dirs(tmp_path: Path):
    return tmp_path / "data" / "DomainNet-126", tmp_path / "data" / "extra"


def test_install_from_zip(tmp_path):
    data_dir, extra_dir = _dirs(tmp_path)
    z = _make_zip(tmp_path / "clipart.zip")
    dl.install(data_dir, extra_dir, z, None)

    folders = sorted(d.name for d in (data_dir / "clipart").iterdir())
    assert folders == CLASSES
    assert sorted(d.name for d in (extra_dir / "clipart").iterdir()) == EXTRA
    assert (data_dir / "clipart_list.txt").read_text() == _list_text()
    assert (data_dir / dl.SHA_FILE).read_text().split()[0] == dl.sha256_of(z)
    assert z.exists()  # a user-supplied zip is left in place
    assert not list((tmp_path / "data").glob(".domainnet_tmp_*"))


def test_install_is_accepted_by_loader(tmp_path):
    from superadditivity.datasets import domainnet126 as dn

    data_dir, extra_dir = _dirs(tmp_path)
    dl.install(data_dir, extra_dir, _make_zip(tmp_path / "clipart.zip"), None)
    train, test = dn.build_domainnet126(data_dir)
    assert len(train) + len(test) == 2 * dl.NUM_CLASSES


def test_second_run_only_verifies(tmp_path):
    data_dir, extra_dir = _dirs(tmp_path)
    z = _make_zip(tmp_path / "clipart.zip")
    dl.install(data_dir, extra_dir, z, None)
    dl.install(data_dir, extra_dir, z, None)  # must not fail or re-extract
    assert dl.verify(data_dir) == 2 * dl.NUM_CLASSES


@pytest.mark.parametrize("bad", [
    "../evil.png",
    "/abs/evil.png",
    "clipart/class_000/../../evil.png",
    "clipart/class_000/run.sh",
    "other/class_000/x.png",
    "clipart/class_000/deep/x.png",
])
def test_unsafe_entries_abort_and_install_nothing(tmp_path, bad):
    data_dir, extra_dir = _dirs(tmp_path)
    z = _make_zip(tmp_path / "clipart.zip", bad_name=bad)
    with pytest.raises(dl.InstallError):
        dl.install(data_dir, extra_dir, z, None)
    assert not data_dir.exists()
    assert not (tmp_path / "evil.png").exists()
    assert not (tmp_path / "data" / "evil.png").exists()


def test_symlink_rejected(tmp_path):
    data_dir, extra_dir = _dirs(tmp_path)
    z = _make_zip(tmp_path / "clipart.zip", symlink=True)
    with pytest.raises(dl.InstallError, match="Symlink"):
        dl.install(data_dir, extra_dir, z, None)
    assert not data_dir.exists()


def test_sha256_mismatch_aborts(tmp_path):
    data_dir, extra_dir = _dirs(tmp_path)
    z = _make_zip(tmp_path / "clipart.zip")
    with pytest.raises(dl.InstallError, match="SHA-256 mismatch"):
        dl.install(data_dir, extra_dir, z, "0" * 64)
    assert not data_dir.exists()


def test_recorded_sha256_is_enforced(tmp_path):
    data_dir, _ = _dirs(tmp_path)
    data_dir.mkdir(parents=True)
    (data_dir / dl.SHA_FILE).write_text("f" * 64 + "  clipart.zip\n")
    z = _make_zip(tmp_path / "clipart.zip")
    with pytest.raises(dl.InstallError, match="SHA-256 mismatch"):
        dl.check_zip_hash(z, data_dir, None)


def test_corrupt_image_fails_verification(tmp_path):
    data_dir, extra_dir = _dirs(tmp_path)
    dl.install(data_dir, extra_dir, _make_zip(tmp_path / "clipart.zip"), None)
    (data_dir / "clipart" / "class_005" / "class_005_0.png").write_bytes(b"not an image")
    with pytest.raises(dl.InstallError, match="Not a valid image"):
        dl.verify(data_dir)


def test_list_parsing_rejects_bad_lines():
    with pytest.raises(dl.InstallError):
        dl.parse_list("clipart/a/../../x.png 0\n")
    with pytest.raises(dl.InstallError):
        dl.parse_list("clipart/a/x.png\n")
    with pytest.raises(dl.InstallError, match="126"):
        dl.parse_list("clipart/a/x.png 0\n")


def test_wrong_release_rejected(tmp_path):
    """A VisDA-style zip (anonymised folders) fails with a clear message."""
    data_dir, extra_dir = _dirs(tmp_path)
    z = tmp_path / "visda.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("clipart/test/trunk00/abc.jpg", _png())
    with pytest.raises(dl.InstallError, match="wrong file"):
        dl.install(data_dir, extra_dir, z, None)
    assert not data_dir.exists()


def test_known_sha256_used_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "KNOWN_ZIP_SHA256", "e" * 64)
    data_dir, _ = _dirs(tmp_path)
    z = _make_zip(tmp_path / "clipart.zip")
    with pytest.raises(dl.InstallError, match="SHA-256 mismatch"):
        dl.check_zip_hash(z, data_dir, None)


def test_pinned_list_constants():
    assert dl.LIST_COMMIT in dl.LIST_URL
    assert dl.LIST_URL.startswith("https://")
    assert dl.ZIP_URLS[0].startswith("https://")
    assert all("/groundtruth/" in u for u in dl.ZIP_URLS)
    assert len(_KNOWN_ZIP_SHA256 or "") == 64
    assert len(dl.LIST_SHA256) == 64
