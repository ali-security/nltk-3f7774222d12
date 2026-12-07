"""Shared pathsec sandbox fixtures for the unit tests.

``restricted_sandbox``, ``sandbox`` and ``pathsec_sandbox`` turn pathsec
enforcement on and pin ``nltk.data.path`` to one throwaway data root, restoring
every mutated global at teardown (via ``monkeypatch``).

The "outside" directories live under the real ``$HOME`` and never in a temp
dir: the private system temp directory is itself an allowed pathsec root on
macOS (per-user ``/var/folders`` mode 0700), so a temp target would be a false
"outside" there, while Linux ``/tmp`` is world-writable and never trusted.
"""

import os
import shutil
import tempfile
from pathlib import Path

import pytest

import nltk.data
import nltk.pathsec as pathsec


def _enforce_single_root(monkeypatch, data_root):
    """Turn ENFORCE on, restrict the allowed roots to *data_root*, and
    invalidate the cached roots. monkeypatch restores every mutated global."""
    monkeypatch.setattr(pathsec, "ENFORCE", True)
    monkeypatch.setattr(nltk.data, "path", [data_root])
    monkeypatch.setenv("NLTK_DATA", data_root)
    monkeypatch.setattr(pathsec, "_ALLOWED_ROOTS_CACHE", None, raising=False)
    monkeypatch.setattr(pathsec, "_LAST_DATA_PATHS", None, raising=False)
    return data_root


def _outside_base():
    # realpath folds an 8.3 short component (a Windows runner's profile under
    # RUNNER~1) to long form, so an in-root path clears the short-name guard.
    return os.path.realpath(
        tempfile.mkdtemp(prefix=".nltk_pathsec_test_", dir=str(Path.home()))
    )


@pytest.fixture
def restricted_sandbox(monkeypatch):
    """One fresh, private data root (str) is the only allowed pathsec root."""
    data_root = os.path.realpath(tempfile.mkdtemp(prefix="nltk_sandbox_root_"))
    try:
        yield _enforce_single_root(monkeypatch, data_root)
    finally:
        shutil.rmtree(data_root, ignore_errors=True)


@pytest.fixture
def sandbox(monkeypatch):
    """A real directory (Path) OUTSIDE every allowed pathsec root."""
    data_root = os.path.realpath(tempfile.mkdtemp(prefix="nltk_sandbox_root_"))
    outside = _outside_base()
    try:
        _enforce_single_root(monkeypatch, data_root)
        yield Path(outside)
    finally:
        shutil.rmtree(data_root, ignore_errors=True)
        shutil.rmtree(outside, ignore_errors=True)


@pytest.fixture
def pathsec_sandbox(monkeypatch):
    """``(root, outside)``: ``root`` is the only allowed pathsec root and
    ``outside`` is a sibling directory outside it (both Paths)."""
    base = _outside_base()
    root = os.path.join(base, "root")
    outside = os.path.join(base, "outside")
    os.mkdir(root, 0o700)
    os.mkdir(outside, 0o700)
    try:
        _enforce_single_root(monkeypatch, root)
        yield Path(root), Path(outside)
    finally:
        shutil.rmtree(base, ignore_errors=True)
