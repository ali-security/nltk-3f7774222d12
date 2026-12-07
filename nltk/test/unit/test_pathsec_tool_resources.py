# Natural Language Toolkit: pathsec tool/resource guard tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Focused tests for the caller-supplied path guards in :mod:`nltk.pathsec`.

These guards bound the values NLTK hands to external tools (Stanford, HunPos,
CRF) and the model artifacts it reads and writes itself:

* :func:`validate_tool_dir` bounds a directory a tool writes model files into.
* :func:`validate_tool_path` bounds a single file a tool opens to read or write.

Refusals of blank, NUL and URL-shaped values are checked directly, since they
raise before any containment check. Containment (outside a data root, a ``..``
traversal) is checked through the shared ``sandbox`` / ``restricted_sandbox``
fixtures in ``nltk/test/unit/conftest.py``, which turn enforcement on and pin
``nltk.data.path`` to one throwaway data root. That matters for portability: on
Linux ``tempfile.mkdtemp()`` lands under world-writable ``/tmp``, which pathsec
refuses to trust, so a fixture that registers its own root is the only way these
containment tests pass on Linux, macOS and Windows alike.
"""

import ntpath
import os
import posixpath

import pytest

from nltk.pathsec import (
    _reject_bad_name_syntax,
    validate_path,
    validate_tool_dir,
    validate_tool_path,
)

# validate_tool_dir


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_validate_tool_dir_refuses_blank_destination(blank):
    """A blank destination silently becomes a directory in the working dir."""
    with pytest.raises(PermissionError):
        validate_tool_dir(blank, context="test")


def test_validate_tool_dir_refuses_nul_byte():
    with pytest.raises(PermissionError):
        validate_tool_dir("models\x00evil", context="test")


@pytest.mark.parametrize(
    "url", ["http://evil/dir", "https://evil/dir", "ftp://evil/dir", "file:///etc"]
)
def test_validate_tool_dir_refuses_url_shaped(url):
    with pytest.raises(PermissionError):
        validate_tool_dir(url, context="test")


def test_validate_tool_dir_refuses_a_directory_outside_the_roots(sandbox):
    with pytest.raises((PermissionError, ValueError)):
        validate_tool_dir(str(sandbox), context="test")


def test_validate_tool_dir_refuses_a_traversal_out_of_the_root(restricted_sandbox):
    escape = os.path.join(restricted_sandbox, "..", "..", "etc")
    with pytest.raises((PermissionError, ValueError)):
        validate_tool_dir(escape, context="test")


def test_validate_tool_dir_allows_a_directory_inside_the_root(restricted_sandbox):
    """Over-block control: a destination inside a data root is returned as-is,
    and it need not exist yet (a tool creates it)."""
    dest = os.path.join(restricted_sandbox, "model_out")
    assert validate_tool_dir(dest, context="test") == dest


# validate_tool_path


def test_validate_tool_path_allows_an_in_root_file(restricted_sandbox):
    target = os.path.join(restricted_sandbox, "model.bin")
    with open(target, "w", encoding="utf-8") as handle:
        handle.write("weights")
    assert validate_tool_path(target, context="test") == target


def test_validate_tool_path_refuses_an_outside_file(sandbox):
    target = sandbox / "model.bin"
    target.write_text("weights")
    with pytest.raises((PermissionError, ValueError)):
        validate_tool_path(str(target), context="test")


def test_validate_tool_path_accepts_a_nonexistent_write_target_in_root(
    restricted_sandbox,
):
    dest = os.path.join(restricted_sandbox, "new_model.bin")
    assert validate_tool_path(dest, context="test", must_exist=False) == dest


def test_validate_tool_path_requires_an_existing_read_target(restricted_sandbox):
    missing = os.path.join(restricted_sandbox, "missing.bin")
    with pytest.raises(FileNotFoundError):
        validate_tool_path(missing, context="test")


@pytest.mark.parametrize("bad", ["-loadClassifier", "../escape", "ok\x00.bin"])
def test_validate_tool_path_refuses_option_traversal_and_nul(bad):
    with pytest.raises((PermissionError, ValueError)):
        validate_tool_path(bad, context="test")


def test_validate_tool_path_refuses_a_directory(restricted_sandbox):
    """A directory (or FIFO/device) is not a model file a tool may open."""
    with pytest.raises(PermissionError):
        validate_tool_path(restricted_sandbox, context="test")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs are POSIX-only")
def test_validate_tool_path_refuses_a_fifo_without_blocking(restricted_sandbox):
    """A FIFO planted in a data root would block the tool's open forever."""
    fifo = os.path.join(restricted_sandbox, "model.fifo")
    os.mkfifo(fifo)
    with pytest.raises(PermissionError):
        validate_tool_path(fifo, context="test")


@pytest.mark.skipif(os.name != "posix", reason="symlinks need privileges on Windows")
def test_validate_tool_path_refuses_a_symlink_to_outside(pathsec_sandbox):
    root, outside = pathsec_sandbox
    secret = outside / "secret.bin"
    secret.write_text("TOP-SECRET")
    link = root / "model.bin"
    os.symlink(str(secret), str(link))
    with pytest.raises((PermissionError, ValueError)):
        validate_tool_path(str(link), context="test")


# Review regression locks: the URL-scheme bypass (GHSA-8mgp) and the hardlink
# alias (CWE-59 / GHSA-f794) must stay refused; reworded messages must not weaken them.


@pytest.mark.parametrize(
    "evil",
    [
        "http://../../../../etc/passwd",
        "https://../../../../etc/passwd",
        "ftp://../../etc/passwd",
        "HTTP://../../etc/passwd",
        "  http://../../etc/passwd",
        "file:///etc/passwd",
        "file://../../etc/passwd",
        "file://evil",
    ],
)
def test_validate_path_rejects_url_scheme_traversal(restricted_sandbox, evil):
    """GHSA-8mgp-746c-j5xp: a scheme prefix must never authorize a kernel
    traversal. validate_path once returned (authorized) for any '://' http/https/
    ftp string, but 'http://..' is the directory 'http:' then '..', escaping every
    allowed root. restricted_sandbox pins ENFORCE on so the refusal is exercised.
    """
    with pytest.raises((ValueError, PermissionError)):
        validate_path(evil, context="test")


@pytest.mark.parametrize("guard", [validate_tool_path, validate_tool_dir])
@pytest.mark.parametrize(
    "evil",
    [
        "http://../../etc/passwd",
        "https://evil/x",
        "ftp://evil/x",
        "file:///etc",
        "HTTP://evil/x",
    ],
)
def test_all_caller_guards_reject_url_shapes(guard, evil):
    """Every caller-supplied guard refuses a URL shape whatever the error wording:
    the value is never a filesystem path and the tool would open it verbatim as a
    relative path. Locks the shared URL rejection after the message rewording."""
    with pytest.raises((ValueError, PermissionError)):
        guard(evil, context="test")


@pytest.mark.skipif(
    os.name != "posix", reason="the st_nlink hardlink guard is POSIX-only"
)
def test_validate_tool_path_refuses_a_hardlinked_file(restricted_sandbox):
    """CWE-59 / GHSA-f794 class: a hardlink names an inode that may live outside
    the roots, so a multiply-linked in-root file is refused for a read (the
    open-time st_nlink>1 guard) and a write (the aliased-write guard). Removing
    either check would resurface the hardlink-overwrite bypass."""
    real = os.path.join(restricted_sandbox, "real.bin")
    with open(real, "w", encoding="utf-8") as handle:
        handle.write("weights")
    alias = os.path.join(restricted_sandbox, "alias.bin")
    os.link(real, alias)
    with pytest.raises(PermissionError):
        validate_tool_path(alias, context="test")
    with pytest.raises(PermissionError):
        validate_tool_path(alias, context="test", for_write=True)


# Windows path forms that name a different file than they appear to. These only
# matter under Windows semantics, so ``_verdict`` runs each case with ``os.name``
# set to ``nt`` and the syntax-relevant ``os.path`` hooks (``altsep``,
# ``splitdrive``) swapped for Windows', so a Linux or macOS CI run covers the
# Windows behaviour that no single-platform test can. The 8.3 and device checks
# run on EVERY path component, not just the last.


def _verdict(guard, value, windows=True):
    saved = (os.name, os.path.altsep, os.path.splitdrive)
    if windows:
        os.name = "nt"
        os.path.altsep, os.path.splitdrive = ntpath.altsep, ntpath.splitdrive
    else:
        os.name = "posix"
        os.path.altsep, os.path.splitdrive = posixpath.altsep, posixpath.splitdrive
    try:
        guard(value, context="test")
        return "allowed"
    except (PermissionError, ValueError):
        return "blocked"
    finally:
        os.name, os.path.altsep, os.path.splitdrive = saved


_WINDOWS_HOSTILE = [
    "\\\\?\\C:\\Windows\\x",
    "\\\\?\\UNC\\server\\share\\x",
    "\\\\.\\C:\\x",
    "\\\\.\\PhysicalDrive0",
    "CONIN$",
    "CONOUT$",
    "PROGRA~1",
    "EVILFI~1.EXE",
    "dir/PROGRA~1/x",
    "a/CON/b",
    "x/CONIN$/y",
    "model.ser.gz::$DATA",
    "model.ser.gz:hidden",
    "C:model.mco",
    "\\model",
    "model.mco.",
    "model.mco ",
    "CON",
    "NUL",
    "COM1",
    "LPT1",
    "AUX",
    "PRN",
]


@pytest.mark.parametrize("value", _WINDOWS_HOSTILE)
def test_hostile_windows_forms_are_refused_by_both_guards(value):
    assert _verdict(validate_tool_path, value) == "blocked", value
    assert _verdict(validate_tool_dir, value) == "blocked", value


@pytest.mark.parametrize(
    "value",
    [
        "model~backup.mco",
        "file~.txt",
        "CONTEXT.mco",
        "console.gz",
        "edu/stanford/x.ser.gz",
    ],
)
def test_lookalikes_pass_the_name_checks(value):
    """Over-block control. A '~' without a trailing digit is not an 8.3 name, and
    a name that merely starts like a device (CONTEXT, console) is a real file."""
    assert _verdict(_reject_bad_name_syntax, value) == "allowed", value


@pytest.mark.parametrize(
    "value", ["CON", "NUL", "CONIN$", "PROGRA~1", "dir/EVILFI~1/x"]
)
def test_these_are_ordinary_filenames_on_posix(value):
    """The whole point of the os.name guard: on POSIX these are legal filenames
    and refusing them would break real usage."""
    assert _verdict(_reject_bad_name_syntax, value, windows=False) == "allowed", value
