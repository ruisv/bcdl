"""bpurt and libdnn give the same bytes: every model, through bcdl's own Engine.

Engine runs models on bpurt, the BPU runtime BCDL and BLLM share, and keeps the vendor's libdnn
(with BCDL's CPU kernels) for the files bpurt refuses and for BCDL_RUNTIME=dnn. The
switch is only allowed to change speed. For every .hbm in the models directory (each
graph of a file that packs several), build/runtime_identity runs one inference on
fixed pseudo-random inputs in a process per runtime, and this compares:

  * the tensor descriptions (names, shapes, dtypes, strides, sizes, quantisation);
  * every output, valid elements only — the padding at the end of a padded row is not
    part of the result, and the BPU leaves whatever was there;
  * for two-plane NV12 models, the same inference with the planes bound in place at
    padded row strides, in separate buffers and in one (Engine::bindInput), which must
    also equal the copied-in run.

One process per model and runtime, so no two models are held at once. Files above
BCDL_IDENTITY_MAX_MB (default 512) are skipped: run those alone, on an otherwise idle
board, with BCDL_IDENTITY_MAX_MB raised.

    cd ~/projects/bcdl
    PYTHONPATH=build:python pytest -s tests/test_runtime_identity_board_py.py

BCDL_FALLBACK_MODEL names any model; the test has bpurt refuse it (BPURT_REFUSE, bpurt's
hook for this): the default then runs it on libdnn and says so, and BCDL_RUNTIME=bpurt
refuses it.
"""

import filecmp
import glob
import os
import subprocess

import pytest

bcdl = pytest.importorskip("bcdl")

import board_models as bm  # noqa: E402  (tests/ is on sys.path under pytest)

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.environ.get("BCDL_RUNTIME_IDENTITY",
                     os.path.join(_REPO, "build", "runtime_identity"))
MAX_MB = float(os.environ.get("BCDL_IDENTITY_MAX_MB", "512"))


def _cases():
    out = []
    for path in sorted(glob.glob(os.path.join(bm.MODELS, "*.hbm"))):
        if os.path.getsize(path) > MAX_MB * 1e6:
            continue
        try:
            names = bcdl.Engine.model_names(path)
        except Exception:  # noqa: BLE001 - a file neither runtime reads is not a case
            continue
        for n in names:
            out.append((path, n if len(names) > 1 else ""))
    return out


def _run(path, model, prefix, runtime, *extra):
    env = {k: v for k, v in os.environ.items() if k != "BCDL_RUNTIME"}
    if runtime:
        env["BCDL_RUNTIME"] = runtime
    cmd = [EXE, path, prefix] + (["--model", model] if model else []) + list(extra)
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)


def _runtime_of(p):
    return next((l.split()[1] for l in p.stdout.splitlines() if l.startswith("runtime ")), None)


@pytest.fixture(scope="module", autouse=True)
def _exe():
    if not os.path.exists(EXE):
        pytest.skip("build/runtime_identity not built (BCDL_BUILD_EXAMPLES=ON)")


@pytest.mark.parametrize("path,model", _cases(),
                         ids=lambda v: os.path.basename(v) if v else "")
def test_bpurt_equals_libdnn(path, model, tmp_path):
    runs = {}
    for rt in ("dnn", None):
        p = _run(path, model, str(tmp_path / (rt or "default")), rt, "--layouts")
        assert p.returncode == 0 and p.stdout.rstrip().endswith("ok"), p.stdout + p.stderr
        runs[rt] = p
    assert _runtime_of(runs["dnn"]) == "dnn"
    used = _runtime_of(runs[None])
    print("\n  %s%s: default runtime %s" % (os.path.basename(path),
                                           " [%s]" % model if model else "", used))
    a, b = tmp_path / "dnn", tmp_path / "default"
    assert open(f"{a}.meta").read() == open(f"{b}.meta").read(), "tensor descriptions differ"
    outs = sorted(os.path.basename(f)[len("dnn"):] for f in glob.glob(f"{a}*.out"))
    assert outs and outs == sorted(os.path.basename(f)[len("default"):]
                                   for f in glob.glob(f"{b}*.out"))
    differ = [s for s in outs if not filecmp.cmp(f"{a}{s}", f"{b}{s}", shallow=False)]
    assert not differ, "outputs differ between libdnn and %s: %s" % (used, differ)


def test_a_refused_file_falls_back_to_libdnn(tmp_path, monkeypatch):
    path = os.environ.get("BCDL_FALLBACK_MODEL")
    if not path:
        pytest.skip("set BCDL_FALLBACK_MODEL to a model")
    monkeypatch.setenv("BPURT_REFUSE", path)   # bpurt refuses this file, whatever it holds
    p = _run(path, "", str(tmp_path / "default"), None)
    assert p.returncode == 0, p.stdout + p.stderr
    assert _runtime_of(p) == "dnn"
    lines = [l for l in p.stderr.splitlines() if "runs on libdnn" in l]
    assert len(lines) == 1 and "bpurt cannot run it: " in lines[0], p.stderr
    strict = _run(path, "", str(tmp_path / "strict"), "bpurt")
    assert strict.returncode != 0 and "BCDL_RUNTIME=bpurt" in strict.stderr, strict.stderr
