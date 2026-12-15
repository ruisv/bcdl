"""On-board monocular 3-D detection: the SMOKE model on a real KITTI frame.

test_mono3d_py.py pins the decode against upstream SMOKE on stored logits. This
one runs the compiled model end to end — the documented preprocessing, the BPU,
the C++ decode — on the calibrated sample frame the lidar test uses, and
compares the boxes with that frame's labels in the camera frame.

    cd ~/projects/bcdl
    PYTHONPATH=build:python pytest -s tests/test_mono3d_board_py.py

The model and the frame come from scripts/fetch_models.sh; docs/MODELS.md says
why neither is a download. Env-overridable: BCDL_MONO3D_MODEL, BCDL_LIDAR_FRAME.

The gates are per label rather than a golden box list. Every clearly visible car
within 50 m needs a predicted car under it, with the allowed centre error growing
with range the way monocular depth error does. Headings must be right to within
0.5 rad — not modulo pi — on all but one of those cars. One is allowed because
this frame has a borderline car: the one at 30.7 m comes out right, turned
around, or two radians off depending on the build, among builds whose
orientation scores over all of KITTI val are the same. What the gate is for is
a systematic error — a decode that gets a quadrant wrong turns most cars at once.
"""
import math
import os

import numpy as np
import pytest

bcdl = pytest.importorskip("bcdl")

import board_models as bm  # noqa: E402  (tests/ is on sys.path under pytest)
import kitti_frame  # noqa: E402

MODEL = os.environ.get("BCDL_MONO3D_MODEL",
                       os.path.join(bm.MODELS, "mono3d_m3_384x1280_tsplit_nashm.hbm"))
NAMES = ["Car", "Cyclist", "Pedestrian"]  # Mono3dBox.class_id order (dim_ref rows)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
MAX_RANGE = 50.0

pytestmark = pytest.mark.skipif(
    not (os.path.exists(MODEL) and kitti_frame.KittiFrame.available(bm.LIDAR_FRAME)),
    reason="mono3d .hbm or the KITTI sample frame missing (scripts/fetch_models.sh)")


def _centre_tolerance(z):
    return 0.5 + 0.05 * z


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _labels(frame_dir):
    """The frame's labels in the CAMERA frame, as dicts. KITTI's y is the box
    bottom, which is also what Mono3dBox.y is, so no conversion is needed."""
    out = []
    for line in open(os.path.join(frame_dir, "label_2.txt")):
        f = line.split()
        if len(f) < 15 or f[0] not in NAMES:
            continue
        out.append(dict(cls=f[0], trunc=float(f[1]), occ=int(f[2]),
                        h=float(f[8]), w=float(f[9]), l=float(f[10]),
                        x=float(f[11]), y=float(f[12]), z=float(f[13]), ry=float(f[14])))
    return out


@pytest.fixture(scope="module")
def run():
    import cv2

    frame = kitti_frame.KittiFrame(bm.LIDAR_FRAME)
    P2 = frame.P2
    K = bcdl.CameraIntrinsics(float(P2[0, 0]), float(P2[1, 1]), float(P2[0, 2]), float(P2[1, 2]))
    bgr = frame.image()
    h, w = bgr.shape[:2]
    # Exactly the preprocessing docs/API.md documents: scale to the width,
    # centre the height, then /255 and the ImageNet mean/std.
    xf = bcdl.compute_mono3d_feature_xform(w, h, 1280, 384)
    m = np.float32([[xf.scale, 0, xf.pad_x], [0, xf.scale, xf.pad_y]])
    rgb = cv2.warpAffine(bgr, m, (1280, 384))[..., ::-1].astype(np.float32) / 255.0
    x = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None], np.float32)
    det = bcdl.Mono3dDetector(bcdl.Engine(MODEL))
    boxes = det.detect(x, w, h, K)
    labels = _labels(bm.LIDAR_FRAME)
    print("\n[mono3d] %s on frame %s: %d boxes, %d labels"
          % (os.path.basename(MODEL), frame.name, len(boxes), len(labels)))
    return boxes, labels


def _cars(boxes, min_score=0.0):
    return [b for b in boxes if NAMES[b.class_id] == "Car" and b.score > min_score]


def _nearest(b_or_g, cands):
    best = min(cands, key=lambda c: (c["x"] - b_or_g.x) ** 2 + (c["z"] - b_or_g.z) ** 2)
    return best, math.hypot(best["x"] - b_or_g.x, best["z"] - b_or_g.z)


def test_visible_cars_are_found_where_the_labels_put_them(run):
    boxes, labels = run
    cars = _cars(boxes)
    visible = [g for g in labels
               if g["cls"] == "Car" and g["trunc"] <= 0.3 and g["occ"] == 0 and g["z"] < MAX_RANGE]
    assert len(visible) >= 5, "the sample frame should have several clearly visible cars"
    assert cars, "no car predicted on a KITTI street frame"
    wrong_heading = []
    for g in visible:
        b = min(cars, key=lambda c: (c.x - g["x"]) ** 2 + (c.z - g["z"]) ** 2)
        d = math.hypot(b.x - g["x"], b.z - g["z"])
        dyaw = abs(_wrap(b.yaw - g["ry"]))
        print("  car at z %5.1f m: centre off by %.2f m (allowed %.2f), heading off by %.2f rad"
              % (g["z"], d, _centre_tolerance(g["z"]), dyaw))
        assert d < _centre_tolerance(g["z"]), \
            "car at z=%.1f m: nearest prediction %.2f m away" % (g["z"], d)
        if dyaw >= 0.5:
            wrong_heading.append("z=%.1f m off by %.2f rad" % (g["z"], dyaw))
    assert len(wrong_heading) <= 1, \
        "headings wrong on %d of %d visible cars (pi means turned around): %s" \
        % (len(wrong_heading), len(visible), "; ".join(wrong_heading))


def test_confident_cars_are_on_labelled_cars(run):
    """No invented cars: every confident car prediction sits on a labelled one
    (any truncation or occlusion — those are still cars)."""
    boxes, labels = run
    truth = [g for g in labels if g["cls"] == "Car"]
    for b in _cars(boxes, min_score=0.5):
        g, d = _nearest(b, truth)
        assert d < _centre_tolerance(b.z), \
            "confident car (score %.2f) at z=%.1f m has no label within %.2f m" % (b.score, b.z, d)


def test_car_boxes_are_car_sized(run):
    boxes, _ = run
    for b in _cars(boxes, min_score=0.5):
        assert 1.2 < b.h < 2.2, "car height %.2f m" % b.h
        assert 1.3 < b.w < 2.2, "car width %.2f m" % b.w
        assert 3.0 < b.l < 5.5, "car length %.2f m" % b.l
        assert 0.0 < b.z < 80.0, "car depth %.2f m" % b.z
        x1, y1, x2, y2 = b.box2d
        assert x2 > x1 and y2 > y1, "degenerate projected box %s" % (b.box2d,)
