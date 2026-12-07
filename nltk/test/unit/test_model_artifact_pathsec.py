# Natural Language Toolkit: model-artifact APIs stay inside the pathsec sandbox
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Exploit regression tests for GHSA-8mgp-746c-j5xp (CVE-2026-81726).

The model import/export helpers called the builtin ``open()`` on caller-supplied
paths instead of the pathsec-aware helpers, so with ``pathsec.ENFORCE`` on they
still read and wrote files outside every allowed NLTK data root (CWE-22/59/73):

* ``TransitionParser.train`` wrote a pickle anywhere, ``.parse`` read one back;
* ``AveragedPerceptron.save`` / ``.load`` wrote and read arbitrary JSON;
* ``PerceptronTagger.save_to_json`` created directories and files anywhere, and
  ``load_from_json`` appended any private caller directory to ``nltk.data.path``,
  disarming the sandbox for every later read;
* ``save_maxent_params`` wrote its tab files anywhere;
* ``CRFTagger``, ``HunposTagger`` and ``StanfordTagger`` handed an unbounded model
  path to a native loader / subprocess.

Each test pairs the attack with a negative control on the same path (proving the
target really is outside the sandbox) and asserts the attack's effect -- a file
created, truncated or read -- did not happen. The ``sandbox`` /
``pathsec_sandbox`` / ``restricted_sandbox`` fixtures live in ``conftest.py``.
"""

import json
import os
import pickle

import pytest

import nltk.data
import nltk.pathsec as pathsec

_GOLD = """\
Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""


def _assert_outside(path):
    """Negative control: the target is genuinely outside every allowed root."""
    with pytest.raises(PermissionError):
        pathsec.validate_path(str(path), context="control")


# --- TransitionParser.train / .parse -----------------------------------------


def test_transitionparser_train_cannot_write_outside_the_roots(sandbox):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    target = sandbox / "evil.model"
    _assert_outside(target)
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    with pytest.raises(PermissionError):
        parser.train([DependencyGraph(_GOLD)], str(target), verbose=False)
    assert not target.exists(), "train() wrote a model outside the sandbox"


def test_transitionparser_parse_cannot_read_outside_the_roots(sandbox, monkeypatch):
    import nltk.parse.transitionparser as tp
    from nltk.parse import DependencyGraph

    secret = sandbox / "secret.model"
    secret.write_bytes(pickle.dumps({"secret": "TOP-SECRET"}))
    _assert_outside(secret)

    read = []

    def _spy(f, **kwargs):
        read.append(f.read())
        raise RuntimeError("model bytes reached the unpickler")

    monkeypatch.setattr(tp, "allowlisted_pickle_load", _spy)
    parser = tp.TransitionParser(tp.TransitionParser.ARC_STANDARD)
    with pytest.raises(PermissionError):
        parser.parse([DependencyGraph(_GOLD)], str(secret))
    assert not read, "parse() read a model outside the sandbox"


def test_transitionparser_in_root_model_round_trips(restricted_sandbox):
    """Over-block control: a model saved inside a data root still loads."""
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    model = os.path.join(restricted_sandbox, "tp.model")
    gold = DependencyGraph(_GOLD)
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    parser.train([gold], model, verbose=False)
    assert len(parser.parse([gold], model)) == 1


# --- AveragedPerceptron.save / .load -----------------------------------------


def test_averaged_perceptron_save_cannot_write_outside_the_roots(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    target = sandbox / "weights.json"
    _assert_outside(target)
    model = AveragedPerceptron({"bias": {"NN": 1.0}})
    with pytest.raises(PermissionError):
        model.save(str(target))
    assert not target.exists(), "save() wrote outside the sandbox"


def test_averaged_perceptron_load_cannot_read_outside_the_roots(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    secret = sandbox / "weights.json"
    secret.write_text(json.dumps({"bias": {"SECRET": 1.0}}))
    _assert_outside(secret)
    model = AveragedPerceptron()
    with pytest.raises(PermissionError):
        model.load(str(secret))
    assert "bias" not in model.weights, "load() read a file outside the sandbox"


def test_averaged_perceptron_in_root_round_trip(restricted_sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    path = os.path.join(restricted_sandbox, "weights.json")
    AveragedPerceptron({"bias": {"NN": 1.0}}).save(path)
    back = AveragedPerceptron()
    back.load(path)
    assert back.weights == {"bias": {"NN": 1.0}}


# --- PerceptronTagger.save_to_json / load_from_json --------------------------


def _tagger(lang="eng"):
    from nltk.tag.perceptron import PerceptronTagger

    t = PerceptronTagger(load=False, lang=lang)
    t.model.weights = {"feat": {"NN": 1.0}}
    t.tagdict = {"the": "DT"}
    t.classes = {"NN", "DT"}
    return t


def test_perceptron_save_to_json_cannot_write_outside_the_roots(sandbox):
    loc = sandbox / "model_dir"
    _assert_outside(loc)
    with pytest.raises(PermissionError):
        _tagger().save_to_json(lang="eng", loc=str(loc))
    assert not loc.exists(), "save_to_json() created a directory outside the sandbox"


def test_perceptron_train_save_loc_cannot_write_outside_the_roots(sandbox):
    from nltk.tag.perceptron import PerceptronTagger

    loc = sandbox / "trained"
    tagger = PerceptronTagger(load=False)
    with pytest.raises(PermissionError):
        tagger.train([[("today", "NN"), ("is", "VBZ")]], save_loc=str(loc), nr_iter=1)
    assert not loc.exists(), "train(save_loc=...) wrote outside the sandbox"


def test_perceptron_load_from_json_cannot_read_outside_the_roots(sandbox):
    """An absolute caller loc outside the roots is refused before it is read."""
    from nltk.tag.perceptron import PerceptronTagger

    for name, value in (
        ("averaged_perceptron_tagger_eng.weights.json", {"bias": {"SECRET": 1}}),
        ("averaged_perceptron_tagger_eng.tagdict.json", {"secret": "SECRET"}),
        ("averaged_perceptron_tagger_eng.classes.json", ["SECRET"]),
    ):
        (sandbox / name).write_text(json.dumps(value))
    _assert_outside(sandbox)
    tagger = PerceptronTagger(load=False)
    with pytest.raises(PermissionError):
        tagger.load_from_json(lang="eng", loc=str(sandbox))
    assert "SECRET" not in tagger.classes


def test_perceptron_load_does_not_widen_the_sandbox(sandbox):
    """``load_from_json`` used to append any *private* caller directory to
    ``nltk.data.path``, after which pathsec authorized every file in it. A
    ready-made PathPointer to an outside directory must stay refused, and the
    data path must be left untouched."""
    from nltk.data import FileSystemPathPointer
    from nltk.tag.perceptron import PerceptronTagger

    for name, value in (
        ("averaged_perceptron_tagger_eng.weights.json", {"bias": {"SECRET": 1}}),
        ("averaged_perceptron_tagger_eng.tagdict.json", {"secret": "SECRET"}),
        ("averaged_perceptron_tagger_eng.classes.json", ["SECRET"]),
    ):
        (sandbox / name).write_text(json.dumps(value))
    before = list(nltk.data.path)
    tagger = PerceptronTagger(load=False)
    with pytest.raises(PermissionError):
        tagger.load_from_json(lang="eng", loc=FileSystemPathPointer(str(sandbox)))
    assert list(nltk.data.path) == before, "load_from_json widened nltk.data.path"
    assert "SECRET" not in tagger.classes
    _assert_outside(sandbox / "averaged_perceptron_tagger_eng.classes.json")


def test_sandbox_widening_primitive_is_gone():
    import inspect

    import nltk.tag.perceptron as perceptron

    assert not hasattr(perceptron, "_authorize_private_dir")
    source = inspect.getsource(perceptron)
    assert "nltk.data.path.append" not in source
    assert "_ALLOWED_ROOTS_CACHE" not in source


@pytest.mark.parametrize("lang", ["../../evil", "x/../../evil", "..", "a\x00b", "a\\b"])
def test_path_shaped_language_code_is_refused(restricted_sandbox, lang):
    """``lang`` is interpolated into the model filenames and the staging prefix,
    so a separator or ``..`` in it would place the files outside the root."""
    tagger = _tagger()
    with pytest.raises(ValueError):
        tagger.save_to_json(lang=lang, loc=os.path.join(restricted_sandbox, "m"))
    with pytest.raises(ValueError):
        _tagger(lang=lang).save_dir
    assert not os.path.exists(os.path.join(restricted_sandbox, "m"))


def test_default_save_dir_is_private_and_inside_a_root(restricted_sandbox):
    from nltk.data import FileSystemPathPointer
    from nltk.tag.perceptron import PerceptronTagger

    tagger = _tagger()
    save_dir = tagger.save_dir
    real = os.path.realpath(save_dir)
    assert real.startswith(os.path.realpath(restricted_sandbox) + os.sep)
    assert os.path.basename(real).startswith("nltk_averaged_perceptron_tagger_eng_")
    if os.name == "posix":
        assert (os.stat(real).st_mode & 0o077) == 0, "staging dir is not private"
    assert tagger.save_dir == save_dir, "save_dir must be stable per tagger"
    tagger.save_to_json(lang="eng")
    back = PerceptronTagger(load=False)
    back.load_from_json(lang="eng", loc=FileSystemPathPointer(save_dir))
    assert back.model.weights == {"feat": {"NN": 1.0}}


@pytest.mark.skipif(os.name != "posix", reason="hardlinks need POSIX semantics")
def test_perceptron_save_does_not_truncate_a_planted_hardlink(pathsec_sandbox):
    """A hardlink planted at a model file name inside the root aliases an
    outside inode: the save must neither write nor truncate through it."""
    root, outside = pathsec_sandbox
    victim = outside / "victim.txt"
    victim.write_text("ORIGINAL")
    loc = root / "model_dir"
    loc.mkdir(mode=0o700)
    try:
        os.link(str(victim), str(loc / "averaged_perceptron_tagger_eng.weights.json"))
    except OSError:
        pytest.skip("cross-directory hardlink not permitted here")
    with pytest.raises(PermissionError):
        _tagger().save_to_json(lang="eng", loc=str(loc))
    assert victim.read_text() == "ORIGINAL", "save wrote through a planted hardlink"


# --- maxent.save_maxent_params ------------------------------------------------


def test_save_maxent_params_cannot_write_outside_the_roots(sandbox):
    numpy = pytest.importorskip("numpy")
    from nltk.classify.maxent import save_maxent_params

    target = sandbox / "maxent"
    _assert_outside(target)
    with pytest.raises(PermissionError):
        save_maxent_params(numpy.array([0.1]), {}, ["L"], {}, tab_dir=str(target))
    assert not target.exists(), "save_maxent_params created an outside directory"


# --- CRFTagger ------------------------------------------------------------------


def test_crf_train_and_load_cannot_touch_outside_the_roots(sandbox):
    pytest.importorskip("pycrfsuite")
    from nltk.tag.crf import CRFTagger

    target = sandbox / "model.crf.tagger"
    _assert_outside(target)
    train = [[("the", "DT"), ("cat", "NN")], [("a", "DT"), ("dog", "NN")]]
    with pytest.raises(PermissionError):
        CRFTagger().train(train, str(target))
    assert not target.exists(), "CRFTagger.train wrote outside the sandbox"

    target.write_bytes(b"not a model")
    with pytest.raises(PermissionError):
        CRFTagger().set_model_file(str(target))


# --- HunposTagger / StanfordTagger: model path handed to a subprocess ----------


def test_hunpos_outside_model_is_refused_before_spawning(sandbox, monkeypatch):
    import nltk.tag.hunpos as hunpos

    model = sandbox / "en_wsj.model"
    model.write_bytes(b"model")
    _assert_outside(model)
    spawned = []
    monkeypatch.setattr(hunpos, "find_binary", lambda *a, **k: "/bin/hunpos-tag")
    monkeypatch.setattr(hunpos, "find_file", lambda *a, **k: str(model))
    monkeypatch.setattr(hunpos, "Popen", lambda *a, **k: spawned.append(a))
    with pytest.raises(PermissionError):
        hunpos.HunposTagger("en_wsj.model")
    assert not spawned, "hunpos-tag was spawned on an outside model"


def test_stanford_outside_model_is_refused(sandbox, monkeypatch):
    import nltk.tag.stanford as stanford

    model = sandbox / "english.tagger"
    model.write_bytes(b"model")
    _assert_outside(model)
    monkeypatch.setattr(stanford, "find_jar", lambda *a, **k: "/opt/stanford.jar")
    monkeypatch.setattr(stanford, "find_file", lambda *a, **k: str(model))
    monkeypatch.setattr(
        stanford, "java", lambda *a, **k: pytest.fail("JVM spawned on outside model")
    )
    with pytest.raises(PermissionError):
        stanford.StanfordPOSTagger("english.tagger")


# --- pathsec primitives the model APIs rely on ---------------------------------


@pytest.mark.skipif(os.name != "posix", reason="'http:' is not a Windows dirname")
def test_url_shaped_path_cannot_traverse_out(sandbox, monkeypatch):
    """``validate_path`` waved every ``http://`` string through as a "URL", but
    the kernel opens ``http://../secret`` as the directory ``http:`` then ``..``,
    so a sink that trusts validate_path (here pathsec.ZipFile) read outside."""
    import zipfile

    (sandbox / "http:").mkdir()
    secret = sandbox / "secret.zip"
    with zipfile.ZipFile(str(secret), "w") as zf:
        zf.writestr("TOP-SECRET.txt", "TOP-SECRET")
    monkeypatch.chdir(str(sandbox))
    _assert_outside(secret)
    with pytest.raises(PermissionError):
        pathsec.validate_path("http://../secret.zip", context="test")
    with pytest.raises(PermissionError):
        with pathsec.ZipFile("http://../secret.zip") as zf:
            pytest.fail(f"read an outside archive: {zf.namelist()}")
    with pytest.raises(PermissionError):
        pathsec.open("http://../secret.zip", "rb").read()


@pytest.mark.skipif(os.name != "posix", reason="Windows strips trailing spaces")
def test_blank_path_cannot_create_a_file_in_the_cwd(sandbox, monkeypatch):
    """A whitespace-only name is a real relative filename: it must be validated,
    not skipped, or a write lands in the (unauthorized) working directory."""
    monkeypatch.chdir(str(sandbox))
    with pytest.raises(PermissionError):
        pathsec.open("   ", "w")
    assert not (sandbox / "   ").exists(), "blank path created a file in the CWD"


@pytest.mark.skipif(os.name != "posix", reason="hardlinks need POSIX semantics")
def test_write_through_a_planted_hardlink_does_not_truncate(pathsec_sandbox):
    """``pathsec.open(..., "w")`` refuses a multiply-linked file, but it used to
    open it with ``O_TRUNC`` first, zeroing the outside inode before refusing."""
    root, outside = pathsec_sandbox
    victim = outside / "victim.txt"
    victim.write_text("ORIGINAL")
    hard = root / "model.json"
    try:
        os.link(str(victim), str(hard))
    except OSError:
        pytest.skip("cross-directory hardlink not permitted here")
    with pytest.raises(PermissionError):
        pathsec.open(str(hard), "w")
    assert victim.read_text() == "ORIGINAL", "outside file truncated via hardlink"


def test_unresolvable_traversal_is_not_approved_on_its_zip_prefix(restricted_sandbox):
    """When ``resolve()`` fails (a NUL, an over-long component) validate_path fell
    back to checking only the prefix up to ``.zip``, approving a path whose
    ``..`` components still climb out of the root."""
    payload = os.path.join(
        restricted_sandbox, "ok.zip", "x\x00", *([".."] * 16), "etc", "passwd"
    )
    with pytest.raises((PermissionError, ValueError)):
        pathsec.validate_path(payload, context="test")


# --- the staging-dir allocator ---------------------------------------------------

_PREFIX_ESCAPES = ["../../evil_", "sub/../../evil_", "a\x00b", "a\\b", "/abs_", "a/b_"]


@pytest.mark.parametrize("prefix", _PREFIX_ESCAPES)
def test_make_staging_dir_refuses_a_path_shaped_prefix(restricted_sandbox, prefix):
    """``tempfile.mkdtemp`` concatenates *prefix* onto *dir*, so a ``..`` inside
    it places the staging directory outside the validated data root (CWE-22)."""
    with pytest.raises(ValueError):
        nltk.data.make_staging_dir(prefix=prefix)


def test_make_staging_dir_stages_inside_the_root(restricted_sandbox):
    staged = nltk.data.make_staging_dir(prefix="nltk_probe_")
    real = os.path.realpath(staged)
    assert real.startswith(os.path.realpath(restricted_sandbox) + os.sep)
    assert os.path.basename(real).startswith("nltk_probe_")
    if os.name == "posix":
        assert (os.stat(real).st_mode & 0o077) == 0
    pathsec.validate_path(staged, context="probe")
