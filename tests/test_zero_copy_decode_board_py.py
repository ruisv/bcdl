"""Decoded frames go to the BPU where they are: JPU and VPU frames, no copy.

Engine.bind_nv12() makes the Y and UV planes of an NV12 VpImage the model's two inputs
for the next inference, so a frame the hardware decoder produced is read in place instead
of being copied into the Engine's buffers. The detection pipelines do the same with their
letterboxed frames. What has to hold, on whichever runtime the process uses:

  * a frame read in place gives the bytes the copied-in frame gives;
  * on the default runtime the same as on libdnn (a child process with
    BCDL_RUNTIME=dnn decodes the same stream and runs the same model);
  * a frame destroyed between binding and inference is still read correctly — the
    Engine keeps the memory until it is done with it;
  * compressed video through AsyncVideoDetectionPipeline (VPU decode, letterbox, BPU
    infer, decode) gives the same detections on both runtimes.

Board only:

    cd ~/projects/bcdl
    PYTHONPATH=build:python pytest -s tests/test_zero_copy_decode_board_py.py

Running this file directly is the child the tests start:
`python tests/test_zero_copy_decode_board_py.py <stream-dir>`.
"""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
CHILD = __name__ == "__main__"
SIZE = 640
N_FRAMES = 6


def _digest(outs):
    h = hashlib.sha256()
    for o in outs:
        h.update(np.ascontiguousarray(o).tobytes())
    return h.hexdigest()


def _copied(eng, img):
    """The copy path: the frame's pixels out of the VpImage, into the Engine's buffers."""
    nv = img.to_numpy()
    n = img.width * img.height
    return eng.infer([nv[:n], nv[n:]])


def _in_place(eng, img):
    assert eng.bind_nv12(img), "a %dx%d NV12 frame should bind in place" % (img.width, img.height)
    return eng.infer([])


def _dets(dets):
    return [[round(d.x1, 3), round(d.y1, 3), round(d.x2, 3), round(d.y2, 3),
             round(d.score, 5), d.class_id] for d in dets]


def _streams(bcdl, cv2, bm, out_dir):
    """A JPEG of a 640x640 frame and an H.264 stream of it panning, written once."""
    img = cv2.imread(bm.find_image("bus.jpg"), cv2.IMREAD_COLOR)
    frame, _ = bcdl.letterbox_numpy(img, SIZE + 64, SIZE + 64)
    jpeg = cv2.imencode(".jpg", frame[:SIZE, :SIZE], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    cfg = bcdl.VideoEncConfig()
    cfg.type = bcdl.VideoType.H264
    cfg.width, cfg.height = SIZE, SIZE
    cfg.format = bcdl.ImageFormat.NV12
    enc = bcdl.VideoEncoder(cfg)
    packets = []

    def drain(timeout_ms=0):
        while True:
            pkt = enc.receive(timeout_ms)
            if pkt is None:
                return
            packets.append(pkt)

    for i in range(N_FRAMES):
        crop = np.ascontiguousarray(frame[8 * i:8 * i + SIZE, 8 * i:8 * i + SIZE])
        yuv = cv2.cvtColor(crop, cv2.COLOR_BGR2YUV_I420)
        y = yuv[:SIZE]
        u = yuv[SIZE:SIZE + SIZE // 4].reshape(SIZE // 2, SIZE // 2)
        v = yuv[SIZE + SIZE // 4:].reshape(SIZE // 2, SIZE // 2)
        uv = np.stack([u, v], axis=-1).reshape(SIZE // 2, SIZE)
        vp = bcdl.vp_image_from_nv12(np.concatenate([y, uv]), SIZE, SIZE)
        for _ in range(100):
            if enc.feed(vp, i * 33333):
                break
            drain(5)
        drain()
    while True:
        pkt = enc.flush()
        if pkt is None:
            break
        packets.append(pkt)
    with open(os.path.join(out_dir, "frame.jpg"), "wb") as f:
        f.write(jpeg)
    # The packets one by one (each one coded picture), length-prefixed.
    with open(os.path.join(out_dir, "packets.bin"), "wb") as f:
        for p in packets:
            f.write(len(p).to_bytes(4, "little") + p)


def _packets(stream_dir):
    data = open(os.path.join(stream_dir, "packets.bin"), "rb").read()
    out, i = [], 0
    while i < len(data):
        n = int.from_bytes(data[i:i + 4], "little")
        out.append(data[i + 4:i + 4 + n])
        i += 4 + n
    return out


def _decode_h264(bcdl, packets):
    cfg = bcdl.VideoDecConfig()
    cfg.type = bcdl.VideoType.H264
    dec = bcdl.VideoDecoder(cfg)
    frames = []
    for p in packets:
        assert dec.feed(p)
        while True:
            f = dec.receive(0)
            if f is None:
                break
            frames.append(f)
    while True:
        f = dec.flush()
        if f is None:
            break
        frames.append(f)
    return frames


def _run(stream_dir):
    """Decode both streams, infer every frame in place; digests, and the pipeline's
    detections. The same function in the parent (default runtime) and the child (dnn)."""
    sys.path.insert(0, _HERE)
    import bcdl
    import board_models as bm

    eng = bcdl.Engine(os.path.join(bm.MODELS, "yolo26n_detect_nashm_640x640_nv12.hbm"))
    out = {"runtime": eng.runtime}
    jpeg = open(os.path.join(stream_dir, "frame.jpg"), "rb").read()
    img = bcdl.JpegDecoder().decode(jpeg)
    out["jpu"] = _digest(_in_place(eng, img))
    out["jpu_copied"] = _digest(_copied(eng, img))
    packets = _packets(stream_dir)
    h264 = b"".join(packets)
    frames = _decode_h264(bcdl, packets)
    out["vpu"] = [_digest(_in_place(eng, f)) for f in frames]
    out["vpu_copied"] = [_digest(_copied(eng, f)) for f in frames]
    # Bound, then the frame dropped before the inference reads it.
    f = _decode_h264(bcdl, packets)[0]
    assert eng.bind_nv12(f)
    del f
    out["vpu_dropped"] = _digest(eng.infer([]))

    cfg = bcdl.PipelineConfig()
    pipe = bcdl.AsyncVideoDetectionPipeline(eng, cfg)
    pipe.submit(h264)
    pipe.finish()
    dets = []
    while True:
        d = pipe.next()
        if d is None:
            break
        dets.append(_dets(d))
    out["pipeline"] = dets
    return out


if not CHILD:
    bcdl = pytest.importorskip("bcdl")
    cv2 = pytest.importorskip("cv2")
    import board_models as bm  # noqa: E402

    @pytest.fixture(scope="module")
    def streams(tmp_path_factory):
        if not os.path.exists(os.path.join(bm.MODELS, "yolo26n_detect_nashm_640x640_nv12.hbm")):
            pytest.skip("yolo26n_detect not present (scripts/fetch_models.sh)")
        if not all(hasattr(bcdl, n) for n in ("VideoEncoder", "VideoDecoder", "JpegDecoder")):
            pytest.skip("codec bindings not built")
        d = tmp_path_factory.mktemp("zero_copy")
        _streams(bcdl, cv2, bm, str(d))
        return str(d)

    @pytest.fixture(scope="module")
    def here(streams):
        return _run(streams)

    @pytest.fixture(scope="module")
    def dnn(streams):
        env = {k: v for k, v in os.environ.items() if k != "BCDL_RUNTIME"}
        env["BCDL_RUNTIME"] = "dnn"
        p = subprocess.run([sys.executable, os.path.abspath(__file__), streams], env=env,
                           capture_output=True, text=True, timeout=600)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT")), None)
        assert p.returncode == 0 and line, p.stdout[-3000:] + p.stderr[-3000:]
        r = json.loads(line[len("RESULT"):])
        assert r["runtime"] == "dnn"
        return r

    def test_jpu_frame_in_place_equals_copied(here):
        assert here["jpu"] == here["jpu_copied"]

    def test_vpu_frames_in_place_equal_copied(here):
        assert len(here["vpu"]) == N_FRAMES
        assert here["vpu"] == here["vpu_copied"]
        assert len(set(here["vpu"])) == N_FRAMES   # the frames differ, so this is no tautology

    def test_a_dropped_frame_is_still_read(here):
        assert here["vpu_dropped"] == here["vpu"][0]

    def test_same_bytes_as_libdnn(here, dnn):
        print("\n  runtime here: %s" % here["runtime"])
        for k in ("jpu", "vpu", "vpu_dropped"):
            assert here[k] == dnn[k], k

    def test_video_pipeline_same_detections_as_libdnn(here, dnn):
        assert len(here["pipeline"]) == N_FRAMES
        assert any(here["pipeline"]), "no detections in any frame"
        assert here["pipeline"] == dnn["pipeline"]


if CHILD:
    print("RESULT" + json.dumps(_run(sys.argv[1])))
