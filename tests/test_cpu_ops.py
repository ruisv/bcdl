"""BCDL's CPU kernels (libbcdl_cpu_ops.so): switched on without being asked, and harmless.

Some compiled models leave operators on the CPU — LingBot depth refinement three bilinear
upsamplings, the PointPillars voxel encoder and backbone their int16 conversions, a
ScatterND and a Greater — and the hobot runtime runs them on one core. BCDL brings its own
kernels for them. They are only allowed to change the time: every one must give the
runtime's result bit for bit.

They are a libdnn plugin, so the models here run on libdnn (BCDL_RUNTIME=dnn); bpurt,
the default runtime, has kernels of its own (tests/test_runtime_identity_board_py.py
holds it to the same bytes).

The runtime picks its kernels up once per process, at the first model load, so each case
here is a process of its own. What has to hold:

  * loading a model turns the kernels on, and leaves HB_NN_CUSTOM_LIB_PATH as it was;
  * every way of not having them — switched off, not installed, another library loaded a
    model first — ends with the runtime's own kernels, a reason in runtime_info(), and a
    model that works;
  * a user's own HB_NN_CUSTOM_LIB_PATH is kept; a second library that does the same (BLLM)
    gets its kernels in as well, whichever of the two is imported first;
  * each kernel equals the runtime's own on the models' layouts and on the ones it hands
    back (build/cpu_ops_vs_stock), and so does every output of the graphs that use them,
    byte for byte, and the task results drawn from them.

Board only, from a build configured with -DBCDL_HBTL_INCLUDE_DIR (without it the library is
not built and these tests skip):

    cd ~/projects/bcdl
    PYTHONPATH=build:python pytest -s tests/test_cpu_ops.py

The BLLM case runs when `import bllm` works. Running this file directly is the child
process the tests start: `python tests/test_cpu_ops.py <out.npz> [reps]`.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ENV_KEYS = ("HB_NN_CUSTOM_LIB_PATH", "BCDL_CPU_OPS", "BCDL_CPU_OPS_LIB", "BCDL_RUNTIME")

# The child: load every model that has CPU operators, run it on real inputs, save each raw
# output and the task results, time the inference. Runs as a script, so imports here only.
CHILD = __name__ == "__main__"


def _child(out_path, reps):
    import ctypes
    import time

    sys.path.insert(0, _HERE)
    import bcdl
    import board_models as bm
    import cv2

    getenv = ctypes.CDLL(None).getenv
    getenv.restype = ctypes.c_char_p
    before = bcdl.runtime_info()["cpu_ops"]
    arrays, times = {}, {}

    def timed(name, fn):
        fn()
        best = 1e30
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t)
        times[name] = best * 1e3

    def raw(prefix, eng):
        for i in range(eng.num_outputs):
            arrays[f"{prefix}/out{i}"] = np.frombuffer(eng.output_packed(i), np.uint8)

    # LingBot depth refinement: RGB + a holey sensor depth, through DepthRefiner.
    lingbot = os.path.join(bm.MODELS, "lingbot_depth_v05_int16_nashm.hbm")
    left = os.path.join(bm.IMAGES, "stereo_left.png")
    if os.path.exists(lingbot) and os.path.exists(left):
        img = cv2.imread(left, cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        y0, x0 = max(0, (h - 480) // 2), max(0, (w - 640) // 2)
        bgr = np.ascontiguousarray(cv2.resize(img[y0:y0 + 480, x0:x0 + 640], (640, 480)))
        yy, xx = np.mgrid[0:480, 0:640].astype(np.float32)
        depth = 1.0 + 3.0 * (yy / 480) + 0.5 * np.sin(xx / 40.0)
        depth[120:200, 260:380] = 0.0
        depth[::37, :] = 0.0
        depth = np.ascontiguousarray(depth, np.float32)
        eng = bcdl.Engine(lingbot)
        refiner = bcdl.DepthRefiner(eng)
        res = refiner.run(bgr, depth)
        arrays["lingbot/depth"], arrays["lingbot/mask"] = res.depth, res.mask
        raw("lingbot", eng)
        timed("lingbot", lambda: eng._e.infer(0))
        del refiner, eng

    # PointPillars, the published chain: voxel encoder -> scatter -> backbone -> head.
    if bm.available("lidar3d"):
        task = bm.LidarTask(bcdl)
        boxes = task.decode()
        arrays["pointpillars/boxes"] = np.array(
            [[b.x, b.y, b.z, b.dx, b.dy, b.dz, b.heading, b.score, b.label] for b in boxes],
            np.float32).reshape(-1, 9)
        raw("pointpillars_vfe", task.vfe)
        raw("pointpillars_head", task.head)
        task.feed()
        timed("pointpillars_vfe", lambda: task.vfe._e.infer(0))
        if task.backbone is not None:
            raw("pointpillars_backbone", task.backbone)
            timed("pointpillars_backbone", lambda: task.backbone._e.infer(0))
        timed("pointpillars_chain", task.decode)
        del task

    # Depth Anything V2.
    if bm.available("depth"):
        task = bm.Task(bcdl, "depth")
        arrays["depth_any/depth"] = np.asarray(task.decode().data, np.float32)
        raw("depth_any", task.engine)
        task.feed()
        timed("depth_any", task.infer)
        del task

    np.savez(out_path, **arrays)
    print("RESULT" + json.dumps(dict(
        before=before, after=bcdl.runtime_info()["cpu_ops"],
        env=(getenv(b"HB_NN_CUSTOM_LIB_PATH") or b"").decode(), times=times)))


def _env(**extra):
    e = {k: v for k, v in os.environ.items() if k not in _ENV_KEYS}
    e["BCDL_RUNTIME"] = "dnn"   # the plugin is libdnn's
    e.update(extra)
    return e


def _run_child(tmp, name, **env):
    out = os.path.join(str(tmp), name + ".npz")
    p = subprocess.run([sys.executable, os.path.abspath(__file__), out, "3"], env=_env(**env),
                       capture_output=True, text=True)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT")), None)
    assert p.returncode == 0 and line, p.stdout[-3000:] + p.stderr[-3000:]
    r = json.loads(line[len("RESULT"):])
    r["arrays"] = dict(np.load(out))
    return r


# A short program for the switching cases: one small model, loaded and run once.
SWITCH = r"""
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[2])
model = sys.argv[1]
# A conda env's OpenCV needs the env's newer C++ runtime. Whatever is loaded before BCDL
# (libdnn here, or BLLM) would otherwise bring in the system's, and BCDL's import fails —
# that is about the environment, not about the kernels.
std = os.path.join(sys.prefix, "lib", "libstdc++.so.6")
if os.path.exists(std):
    ctypes.CDLL(std, mode=ctypes.RTLD_GLOBAL)
if "dnn-first" in sys.argv:      # another library loads a model before BCDL is imported
    dnn = ctypes.CDLL("/usr/hobot/lib/libdnn.so")
    h = ctypes.c_void_p()
    files = (ctypes.c_char_p * 1)(model.encode())
    assert dnn.hbDNNInitializeFromFiles(ctypes.byref(h), files, 1) == 0
mods = {}
for name in sys.argv[3].split(","):
    mods[name] = __import__(name)
bcdl = mods["bcdl"]
eng = bcdl.Engine(model)
getenv = ctypes.CDLL(None).getenv
getenv.restype = ctypes.c_char_p
maps = open("/proc/self/maps").read()
print("RESULT" + json.dumps(dict(
    status={n: m.runtime_info()["cpu_ops"] for n, m in mods.items()},
    mapped={n: ("lib%s_cpu_ops.so" % n) in maps for n in mods},
    env=(getenv(b"HB_NN_CUSTOM_LIB_PATH") or b"").decode(),
    outputs=eng.num_outputs)))
"""


def _switch(*flags, order="bcdl", **env):
    import board_models as bm

    model = os.path.join(bm.MODELS, "pointpillars_backbone.hbm")
    if not os.path.exists(model):
        pytest.skip("pointpillars_backbone.hbm not present (scripts/fetch_models.sh)")
    p = subprocess.run([sys.executable, "-c", SWITCH, model, _HERE, order, *flags],
                       env=_env(**env), capture_output=True, text=True)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT")), None)
    assert p.returncode == 0 and line, p.stdout[-3000:] + p.stderr[-3000:]
    r = json.loads(line[len("RESULT"):])
    assert r["outputs"] >= 1
    return r


if not CHILD:
    bcdl = pytest.importorskip("bcdl")

    @pytest.fixture(scope="module")
    def ours(tmp_path_factory):
        r = _run_child(tmp_path_factory.mktemp("ours"), "ours")
        if r["after"].startswith("off: libbcdl_cpu_ops.so not installed"):
            pytest.skip("built without libbcdl_cpu_ops.so (configure with -DBCDL_HBTL_INCLUDE_DIR)")
        if r["after"].startswith("off: not tested"):
            pytest.skip("this board's hobot runtime is not one the kernels are enabled for")
        if not r["arrays"]:
            pytest.skip("none of the models with CPU operators is present (scripts/fetch_models.sh)")
        return r

    @pytest.fixture(scope="module")
    def stock(tmp_path_factory):
        return _run_child(tmp_path_factory.mktemp("stock"), "stock", BCDL_CPU_OPS="0")

    def test_on_by_default_and_the_variable_is_put_back(ours):
        assert ours["before"] == "off: no model loaded yet"
        assert ours["after"] == "on"
        assert ours["env"] == ""

    def test_switched_off(stock):
        assert stock["after"] == "off: BCDL_CPU_OPS=0"

    def test_not_installed(ours):
        r = _switch(BCDL_CPU_OPS_LIB="/nonexistent/libbcdl_cpu_ops.so")
        assert r["status"]["bcdl"] == "off: libbcdl_cpu_ops.so not installed"
        assert not r["mapped"]["bcdl"]

    def test_a_plugin_the_user_set_is_kept(ours):
        r = _switch(HB_NN_CUSTOM_LIB_PATH="/nonexistent/theirs.so")
        assert r["status"]["bcdl"] == "on"
        assert r["env"] == "/nonexistent/theirs.so"

    def test_another_library_loaded_a_model_first(ours):
        r = _switch("dnn-first")
        assert r["status"]["bcdl"].startswith("off: another library loaded a model")
        assert not r["mapped"]["bcdl"]
        assert r["env"] == ""

    @pytest.mark.parametrize("order", ["bcdl,bllm", "bllm,bcdl"])
    def test_alongside_bllm(ours, order):
        """BLLM ships the same mechanism for its own kernels. Whichever library is imported
        first, the first model load must bring in both, and BCDL's entry must be gone from
        the variable afterwards (BLLM's stays until BLLM loads a model of its own)."""
        try:
            import bllm
        except ImportError:
            pytest.skip("bllm is not importable here")
        if not getattr(bllm, "_HAVE_NATIVE", False):
            pytest.skip("bllm's native extension is not built")
        r = _switch(order=order)
        if r["status"]["bllm"].startswith("off: libbllm_cpu_ops.so not installed"):
            pytest.skip("bllm was built without its CPU kernels")
        assert r["status"] == {"bcdl": "on", "bllm": "on"}, r
        assert r["mapped"] == {"bcdl": True, "bllm": True}, r
        assert "libbcdl_cpu_ops.so" not in r["env"], r

    def test_every_kernel_matches_the_runtimes(ours):
        exe = os.path.join(os.path.dirname(os.path.abspath(bcdl.bcdl_py.__file__)),
                           "cpu_ops_vs_stock")
        lib = os.path.join(os.path.dirname(exe), "libbcdl_cpu_ops.so")
        if not (os.path.exists(exe) and os.path.exists(lib)):
            pytest.skip("cpu_ops_vs_stock is built in the build tree only")
        p = subprocess.run([exe, lib], capture_output=True, text=True, env=_env())
        print(p.stdout)
        assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-2000:]
        assert "all identical" in p.stdout

    def test_graph_outputs_are_bit_identical(ours, stock):
        a, b = ours["arrays"], stock["arrays"]
        assert set(a) == set(b)
        differ = [k for k in sorted(a) if a[k].tobytes() != b[k].tobytes()]
        print("\n  compared: " + ", ".join(sorted(a)))
        assert not differ, "outputs differ: %s" % differ

    def test_faster(ours, stock, tmp_path):
        """Not under any lock, so loose: another process on the BPU stalls the graphs of
        either run for as long as it holds it. A miss is measured again, twice at most,
        keeping each side's best."""
        a, b = dict(ours["times"]), dict(stock["times"])
        keys = [k for k in ("lingbot", "pointpillars_vfe", "pointpillars_backbone") if k in a]
        for attempt in range(3):
            if all(a[k] < 0.8 * b[k] for k in keys):
                break
            if attempt < 2:
                for side, env in ((a, {}), (b, {"BCDL_CPU_OPS": "0"})):
                    t = _run_child(tmp_path, "again%d" % attempt, **env)["times"]
                    for k in side:
                        side[k] = min(side[k], t[k])
        print()
        for k in sorted(a):
            print("  %-24s %8.1f -> %7.1f ms" % (k, b[k], a[k]))
        for k in keys:
            assert a[k] < 0.8 * b[k], k


if CHILD:
    _child(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
