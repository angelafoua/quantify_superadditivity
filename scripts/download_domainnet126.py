#!/usr/bin/env python3
"""Download (or install from an uploaded zip) and verify DomainNet-126 clipart.

The experiment code never downloads DomainNet-126: it reads a local folder
(``superadditivity/datasets/domainnet126.py``). This script prepares that
folder once, so the loader itself stays unchanged.

Resulting layout::

    data/DomainNet-126/
    ├── clipart/                 # the 126 listed classes, one folder each
    ├── clipart_list.txt         # 126-class list (SSDA_MME, pinned commit)
    └── clipart.zip.sha256       # fingerprint of the zip that was installed
    data/DomainNet-clipart-extra/
    └── clipart/                 # the other 219 DomainNet classes (kept, unused)

The extra classes live outside ``DomainNet-126/clipart/`` because the loader
requires that folder to hold exactly the listed classes.

Security
--------
The official image host serves the zip over plain HTTP, so the file is
treated as untrusted until checked:

* HTTPS is tried first; HTTP is used only as a fallback, with a warning.
* The zip's SHA-256 must match ``--sha256``, the fingerprint recorded by an
  earlier install, or the known fingerprint of the official file, otherwise
  the script stops.
* The zip must contain every image in the list file; a wrong release (such as
  the VisDA-2019 challenge version) is rejected before extraction.
* Extraction never uses ``unzip``. Only ``clipart/<class>/<image>`` entries
  with an image extension are accepted. Absolute paths, ``..``, symlinks,
  other file types and oversized archives abort the whole install.
* Every listed image is opened with PIL to confirm it is a valid image.
* Nothing from the download is executed. The list file comes over HTTPS from
  a pinned commit and must match a known SHA-256.

Usage
-----
    # Download everything (needs access to csr.bu.edu and GitHub)
    python scripts/download_domainnet126.py

    # Use a clipart.zip you downloaded yourself and uploaded to the server
    python scripts/download_domainnet126.py --zip data/clipart.zip

    # Only re-check an existing install
    python scripts/download_domainnet126.py --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# The labelled DomainNet release (class-named folders). The clipart.zip one
# folder up is the VisDA-2019 challenge version (anonymised train/test/trunkNN
# folders) and does not contain the listed images.
ZIP_URLS: Tuple[str, ...] = (
    "https://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip",
    "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip",
)
#: SHA-256 of the groundtruth clipart.zip (downloaded over HTTPS, 2026-12-29,
#: and confirmed to contain all 18,703 listed images). Used when neither
#: --sha256 nor a recorded fingerprint is given.
KNOWN_ZIP_SHA256: Optional[str] = (
    "f8f248a3e8bbc9868c523ae24e6601b4c2ad102afc60c0efeb4f3255df22354d"
)
LIST_COMMIT = "ee04dddc846eec12eff1cbf2b0fa746945c2b173"
LIST_URL = (
    "https://raw.githubusercontent.com/VisionLearningGroup/SSDA_MME/"
    f"{LIST_COMMIT}/data/txt/multi/labeled_source_images_clipart.txt"
)
LIST_SHA256 = "8f241bd8400c2e1676c8ff96a63b8917e488cc318cbcc4e97883d15567d03d92"

DOMAIN = "clipart"
LIST_FILE = "clipart_list.txt"
SHA_FILE = "clipart.zip.sha256"
NUM_CLASSES = 126
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
#: Refuse archives that would unpack to more than this (zip-bomb guard).
MAX_UNCOMPRESSED_BYTES = 8 * 1024**3
MAX_ENTRIES = 200_000


class InstallError(RuntimeError):
    """Raised when a download or check fails; nothing is installed."""


# ----------------------------------------------------------------------
# Hashing and downloading
# ----------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest``, logging progress every 100 MB."""
    logger.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=60) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, next_report = 0, 100 * 1024**2
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            out.write(chunk)
            done += len(chunk)
            if done >= next_report:
                pct = f" ({100 * done / total:.0f}%)" if total else ""
                logger.info("  %.0f MB%s", done / 1024**2, pct)
                next_report += 100 * 1024**2
    if total and done != total:
        raise InstallError(f"Download of {url} incomplete: {done} of {total} bytes.")


def download_zip(dest: Path) -> None:
    """Download clipart.zip, trying HTTPS before the HTTP fallback."""
    errors: List[str] = []
    for url in ZIP_URLS:
        if url.startswith("http://"):
            logger.warning(
                "HTTPS failed; falling back to plain HTTP. The file is not "
                "authenticated in transit, so its SHA-256 and contents are "
                "checked before anything is installed."
            )
        try:
            download(url, dest)
            return
        except Exception as exc:  # noqa: BLE001 - report and try the next URL
            errors.append(f"{url}: {exc}")
            dest.unlink(missing_ok=True)
    raise InstallError(
        "Could not download clipart.zip:\n  " + "\n  ".join(errors)
        + "\nDownload it in a browser and rerun with --zip <path>."
    )


def check_zip_hash(zip_path: Path, data_dir: Path, expected: Optional[str]) -> str:
    """Compare the zip's SHA-256 with ``expected`` or the recorded one."""
    actual = sha256_of(zip_path)
    recorded_file = data_dir / SHA_FILE
    recorded = recorded_file.read_text().split()[0] if recorded_file.exists() else None
    reference = (expected or recorded or KNOWN_ZIP_SHA256 or "").lower() or None
    if reference and actual != reference:
        raise InstallError(
            f"SHA-256 mismatch for {zip_path}:\n  expected {reference}\n"
            f"  got      {actual}\nThe file may be corrupt or tampered with. "
            "Nothing was installed."
        )
    if reference:
        logger.info("Zip SHA-256 matches: %s", actual)
    else:
        logger.info(
            "Zip SHA-256 (no reference to compare; record it in your notes): %s",
            actual,
        )
    return actual


# ----------------------------------------------------------------------
# List file
# ----------------------------------------------------------------------

def _safe_relpath(name: str) -> PurePosixPath:
    """Return ``name`` as a relative path, rejecting absolute paths and ``..``."""
    p = PurePosixPath(name)
    if not name or p.is_absolute() or "\\" in name or ".." in p.parts or ":" in name:
        raise InstallError(f"Unsafe path rejected: {name!r}")
    return p


def parse_list(text: str) -> Dict[str, List[str]]:
    """Parse the 126-class list into ``{class_name: [relative image paths]}``.

    Every line must be ``clipart/<class>/<image> <int label>`` with an image
    extension; anything else aborts.
    """
    classes: Dict[str, List[str]] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdigit():
            raise InstallError(f"{LIST_FILE}:{lineno}: malformed line {line!r}")
        p = _safe_relpath(parts[0])
        if len(p.parts) != 3 or p.parts[0] != DOMAIN or p.suffix.lower() not in IMAGE_EXTENSIONS:
            raise InstallError(f"{LIST_FILE}:{lineno}: unexpected path {parts[0]!r}")
        classes.setdefault(p.parts[1], []).append(str(p))
    if len(classes) != NUM_CLASSES:
        raise InstallError(
            f"{LIST_FILE} has {len(classes)} classes, expected {NUM_CLASSES}."
        )
    return classes


def fetch_list(dest: Path) -> str:
    """Download the pinned list file over HTTPS and check its SHA-256."""
    download(LIST_URL, dest)
    actual = sha256_of(dest)
    if actual != LIST_SHA256:
        raise InstallError(
            f"List file SHA-256 mismatch (expected {LIST_SHA256}, got {actual})."
        )
    return dest.read_text()


# ----------------------------------------------------------------------
# Safe extraction
# ----------------------------------------------------------------------

def check_members(zf: zipfile.ZipFile) -> List[zipfile.ZipInfo]:
    """Validate every zip entry; return the image entries to extract.

    Accepted: directories and ``clipart/<class>/<image>`` files with an image
    extension. Anything else (other paths, other file types, symlinks,
    ``..``, absolute paths) aborts, as do oversized archives.
    """
    infos = zf.infolist()
    if len(infos) > MAX_ENTRIES:
        raise InstallError(f"Zip has {len(infos)} entries (limit {MAX_ENTRIES}).")
    total = sum(i.file_size for i in infos)
    if total > MAX_UNCOMPRESSED_BYTES:
        raise InstallError(
            f"Zip would unpack to {total / 1024**3:.1f} GB "
            f"(limit {MAX_UNCOMPRESSED_BYTES / 1024**3:.0f} GB)."
        )
    images: List[zipfile.ZipInfo] = []
    for info in infos:
        p = _safe_relpath(info.filename.rstrip("/"))
        mode = info.external_attr >> 16
        if mode and stat.S_ISLNK(mode):
            raise InstallError(f"Symlink in zip rejected: {info.filename!r}")
        if p.parts[0] != DOMAIN:
            raise InstallError(f"Entry outside {DOMAIN}/ rejected: {info.filename!r}")
        if info.is_dir():
            if len(p.parts) > 2:
                raise InstallError(f"Unexpected nested folder: {info.filename!r}")
            continue
        if len(p.parts) != 3 or p.suffix.lower() not in IMAGE_EXTENSIONS:
            raise InstallError(f"Unexpected file in zip rejected: {info.filename!r}")
        images.append(info)
    return images


def check_listed_present(zf: zipfile.ZipFile, listed_paths: List[str]) -> None:
    """Stop unless every listed image is in the zip (catches a wrong release)."""
    names = set(zf.namelist())
    missing = [p for p in listed_paths if p not in names]
    if missing:
        raise InstallError(
            f"{len(missing)} of {len(listed_paths)} listed images are not in the "
            f"zip (e.g. {missing[0]!r}). This is probably the wrong file: the "
            "VisDA-2019 challenge clipart.zip has anonymised train/test folders. "
            "Use the labelled release from .../multi-source/groundtruth/clipart.zip."
        )


def extract(
    zip_path: Path, staging: Path, listed: Set[str], listed_paths: List[str],
) -> Tuple[int, int]:
    """Extract images into ``staging/main`` (listed classes) and ``staging/extra``.

    Files are written by this function from validated names only, never by
    ``ZipFile.extractall``. Returns (main images, extra images).
    """
    n_main = n_extra = 0
    with zipfile.ZipFile(zip_path) as zf:
        check_listed_present(zf, listed_paths)
        images = check_members(zf)
        logger.info("Zip checked: %d images, all entries safe.", len(images))
        for info in images:
            p = PurePosixPath(info.filename)
            target_root = staging / ("main" if p.parts[1] in listed else "extra")
            target = target_root.joinpath(*p.parts)
            if not target.resolve().is_relative_to(target_root.resolve()):
                raise InstallError(f"Path escapes staging folder: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if target_root.name == "main":
                n_main += 1
            else:
                n_extra += 1
    return n_main, n_extra


# ----------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------

def verify(data_dir: Path) -> int:
    """Check an installed folder the same way the loader will; return image count."""
    from PIL import Image

    list_path = data_dir / LIST_FILE
    if not list_path.exists():
        raise InstallError(f"{list_path} is missing.")
    classes = parse_list(list_path.read_text())
    folders = sorted(d.name for d in (data_dir / DOMAIN).iterdir() if d.is_dir())
    if folders != sorted(classes):
        raise InstallError(
            f"Folders in {data_dir / DOMAIN} do not match the {NUM_CLASSES} "
            "listed classes."
        )
    n = 0
    for paths in classes.values():
        for rel in paths:
            img_path = data_dir / rel
            if not img_path.is_file():
                raise InstallError(f"Listed image missing: {img_path}")
            try:
                with Image.open(img_path) as im:
                    im.verify()
            except Exception as exc:  # noqa: BLE001
                raise InstallError(f"Not a valid image: {img_path} ({exc})") from exc
            n += 1
            if n % 5000 == 0:
                logger.info("  verified %d images", n)
    logger.info(
        "Verified %s: %d classes, %d images, all valid.", data_dir, len(classes), n,
    )
    return n


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def install(
    data_dir: Path, extra_dir: Path, zip_arg: Optional[Path], expected_sha: Optional[str],
) -> None:
    """Download or take the zip, check it, extract safely, verify, then move into place."""
    if (data_dir / DOMAIN).exists():
        logger.info("%s already exists; verifying it instead.", data_dir / DOMAIN)
        verify(data_dir)
        return

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir.parent, prefix=".domainnet_tmp_") as tmp:
        tmp_path = Path(tmp)
        list_text = fetch_list(tmp_path / LIST_FILE)
        parsed = parse_list(list_text)
        listed = set(parsed)
        listed_paths = [p for paths in parsed.values() for p in paths]

        if zip_arg is None:
            zip_path = tmp_path / "clipart.zip"
            download_zip(zip_path)
        else:
            zip_path = zip_arg
            if not zip_path.is_file():
                raise InstallError(f"{zip_path} not found.")
        sha = check_zip_hash(zip_path, data_dir, expected_sha)

        staging = tmp_path / "staging"
        n_main, n_extra = extract(zip_path, staging, listed, listed_paths)
        logger.info(
            "Extracted %d images for the %d listed classes and %d for other classes.",
            n_main, NUM_CLASSES, n_extra,
        )

        main_dir = staging / "main"
        shutil.copy2(tmp_path / LIST_FILE, main_dir / LIST_FILE)
        (main_dir / SHA_FILE).write_text(f"{sha}  clipart.zip\n")
        verify(main_dir)

        # Move into place only after every check passed.
        data_dir.mkdir(parents=True, exist_ok=True)
        for item in main_dir.iterdir():
            shutil.move(str(item), str(data_dir / item.name))
        if (staging / "extra" / DOMAIN).exists():
            if (extra_dir / DOMAIN).exists():
                logger.info("%s already exists; leaving it as is.", extra_dir / DOMAIN)
            else:
                extra_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(staging / "extra" / DOMAIN), str(extra_dir / DOMAIN))
                logger.info("Unused classes kept in %s", extra_dir / DOMAIN)
    # The temporary folder, including a downloaded zip, is removed here.
    # A zip given with --zip is left where it was.
    logger.info("DomainNet-126 is ready at %s", data_dir)


def main() -> None:
    """Parse arguments and run the install or the verification."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "DomainNet-126",
                        help="Target folder (config data.data_dir).")
    parser.add_argument("--extra-dir", type=Path, default=root / "data" / "DomainNet-clipart-extra",
                        help="Where the 219 unused clipart classes are kept.")
    parser.add_argument("--zip", type=Path, default=None,
                        help="Use this clipart.zip instead of downloading it.")
    parser.add_argument("--sha256", default=None,
                        help="Expected SHA-256 of clipart.zip; stop if it differs.")
    parser.add_argument("--verify-only", action="store_true",
                        help="Only check an existing install.")
    args = parser.parse_args()
    try:
        if args.verify_only:
            verify(args.data_dir)
        else:
            install(args.data_dir, args.extra_dir, args.zip, args.sha256)
    except InstallError as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
