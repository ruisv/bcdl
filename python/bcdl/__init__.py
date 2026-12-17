"""BCDL — BPU Common Deep Learning (Python wrapper).

Thin numpy-friendly layer over the compiled ``bcdl_py`` extension. The C++ core
exchanges raw bytes; this wrapper reshapes outputs into numpy arrays.
"""

from __future__ import annotations

import os
import warnings

import numpy as np

import bcdl_py

__version__ = bcdl_py.__version__


def runtime_info() -> dict[str, str]:
    """The runtimes this process actually loaded.

    Models run on bpurt, the BPU runtime BCDL and BLLM share, unless ``BCDL_RUNTIME=dnn`` or
    bpurt cannot run a file; those run on the vendor's libdnn
    (:attr:`Engine.runtime` says which). BCDL links against the hobot SDK that
    ships with the board's OS image rather than bundling one, so it always
    matches the board's firmware. Keys: ``dnn_version``, ``ucp_version``,
    ``soc_name``, ``dnn_library`` -- the file libdnn was resolved from,
    normally under ``/usr/hobot/lib``. A path anywhere else means another copy
    of the SDK is shadowing the board's. ``cpu_ops`` is ``"on"`` once a model is
    loaded on libdnn with BCDL's CPU kernels in use, else ``"off: <why>"``.
    ``bpurt_version`` and ``bpurt_library`` are the version and the file of the
    bpurt that was loaded, ``bcdl_runtime`` the
    ``BCDL_RUNTIME`` setting as Engines read it (``auto``, ``bpurt``, ``dnn``).
    Include this dict in bug reports.
    """
    return dict(bcdl_py.runtime_info())


class Engine:
    """Load an ``.hbm`` model and run BPU inference with numpy in/out.

    The model runs on bpurt, the BPU runtime BCDL and BLLM share, or on the vendor's libdnn
    when ``BCDL_RUNTIME=dnn`` is set or bpurt cannot run the file (one line on
    stderr says why). :attr:`runtime` tells which; results are the same.
    """

    def __init__(self, hbm_path: str, model_name: str = ""):
        self._e = bcdl_py.Engine(hbm_path, model_name)

    @staticmethod
    def model_names(hbm_path: str) -> list[str]:
        """Every model name packed into an ``.hbm``, without loading it.

        A ``.hbm`` is a package and may hold several models (e.g. SigLIP's
        global-embedding and patch-feature submodels). Pass one of these as
        ``model_name``; the default picks the first.
        """
        return bcdl_py.Engine.model_names(hbm_path)

    @property
    def model_name(self) -> str:
        return self._e.model_name

    @property
    def runtime(self) -> str:
        """``"bpurt"`` (the BPU runtime shared with BLLM, the default) or ``"dnn"`` (libdnn)."""
        return self._e.runtime

    def bind_nv12(self, image) -> bool:
        """Run the next :meth:`infer` on an NV12 ``VpImage`` where it is.

        The image's Y and UV planes become inputs 0 and 1 without a copy -- a
        decoded frame goes straight to the BPU. Call ``infer([])`` next (an
        empty list sets no input). Returns False, binding nothing, when the
        layout does not allow it: a fused 1-input model, a frame size other than
        the model's, or rows not on 64-byte boundaries; pass the pixels to
        :meth:`infer` then. Later inferences read the Engine's own buffers again.
        """
        return self._e.bind_nv12(image)

    @property
    def num_inputs(self) -> int:
        return self._e.num_inputs

    @property
    def num_outputs(self) -> int:
        return self._e.num_outputs

    def input_name(self, i: int) -> str:
        return self._e.input_name(i)

    def output_name(self, i: int) -> str:
        return self._e.output_name(i)

    def input_shape(self, i: int) -> list[int]:
        return self._e.input_shape(i)

    def input_bytes(self, i: int) -> int:
        """Size of input i in the device layout (post BPU stride alignment)."""
        return self._e.input_bytes(i)

    def input_packed_bytes(self, i: int) -> int:
        """Size of input i as a contiguous row-major array.

        Smaller than :meth:`input_bytes` when the model pads a dimension —
        ArcFace R50's 112 f32 rows (448 B) are padded to 512 B, for instance.
        """
        return self._e.input_packed_bytes(i)

    def input_stride(self, i: int) -> list[int]:
        """Resolved byte strides of input i, innermost last."""
        return self._e.input_stride(i)

    def output_stride(self, i: int) -> list[int]:
        """Resolved byte strides of output i, innermost last.

        Outputs get padded as well: a ``[1,133,64,48]`` float heatmap comes back
        with a 256-byte row stride, so reshaping ``output_bytes`` flat shears
        every map. The task decoders already de-stride; direct readers need this.
        """
        return self._e.output_stride(i)

    def output_packed_bytes(self, i: int) -> int:
        """Byte size of output i as a contiguous row-major array. Smaller than
        the device buffer whenever the model pads a dimension — the mirror of
        ``input_packed_bytes``."""
        return self._e.output_packed_bytes(i)

    def output_packed(self, i: int) -> bytes:
        """Output i gathered into a contiguous row-major array of its declared
        shape and dtype: padding removed, quantization left alone.

        ``infer()`` already returns packed arrays, so this is for callers who
        drive the engine themselves and want the bytes."""
        return self._e.output_packed(i)

    def output_shape(self, i: int) -> list[int]:
        return self._e.output_shape(i)

    def input_dtype(self, i: int) -> str:
        return self._e.input_dtype(i)

    def output_dtype(self, i: int) -> str:
        return self._e.output_dtype(i)

    def infer(self, inputs: list[np.ndarray], timeout_ms: int = 0) -> list[np.ndarray]:
        """Run one inference. ``inputs`` are copied into the device buffers in
        order; returns one numpy array per model output, in the output's own
        dtype (quantized outputs come back as raw integers — see the note above
        ``decode()`` below).

        Padded outputs are gathered back to a packed layout first. Taking the
        flat prefix of the device buffer instead is a silent shear: PointPillars'
        ``[1,64,11546,1]`` head pads each channel by 6 float slots, which
        displaces channel c by 6c and returns a tensor that still looks like
        plausible data.
        """
        for i, arr in enumerate(inputs):
            self._e.set_input(i, np.ascontiguousarray(arr))
        self._e.infer(timeout_ms)
        outs = []
        for i in range(self._e.num_outputs):
            dtype = np.dtype(self._e.output_dtype(i))
            shape = self._e.output_shape(i)
            flat = np.frombuffer(self._e.output_packed(i), dtype=dtype)
            outs.append(flat.reshape(shape))
        return outs


# --- detection: re-export the C++ decode/NMS + geometry --------------------
# These are the "numpy Python path": preprocess in numpy, run the Engine, then
# decode the float output with the same C++ kernel the native path uses.
#
# NOTE: decode() expects a float32 array. For an F16 output, cast first
# (np.asarray(out, np.float32)). For a QUANTIZED int output (int8/int16) decode()
# would see raw quantized integers with NO dequant and produce wrong boxes — use
# the native Detector.postprocess() path instead, which dequantizes via the
# tensor's scale/zero-point.
LetterboxInfo = bcdl_py.LetterboxInfo
DetectConfig = bcdl_py.DetectConfig
DecodeLayout = bcdl_py.DecodeLayout
Detection = bcdl_py.Detection
compute_letterbox = bcdl_py.compute_letterbox
decode = bcdl_py.decode
nms = bcdl_py.nms
iou = bcdl_py.iou

# Anchor-free LTRB multi-scale head (YOLO26 / standard RDK YOLO NV12 export):
# the model emits a (cls, box) output pair per stride. Use YoloLtrbConfig +
# the native YoloLtrbDetector (wrapped below) for that family.
YoloLtrbConfig = bcdl_py.YoloLtrbConfig


def letterbox_numpy(img: np.ndarray, dst_w: int, dst_h: int, pad: int = 114):
    """Aspect-preserving letterbox of an HxWxC (or HxW) uint8 image into a
    (dst_h, dst_w) canvas. Returns (canvas, LetterboxInfo). Requires OpenCV
    (imported lazily); the geometry matches the C++ VP letterbox()."""
    import cv2

    h0, w0 = img.shape[:2]
    lb = compute_letterbox(w0, h0, dst_w, dst_h, True)
    new_w = max(1, int(round(w0 * lb.scale)))
    new_h = max(1, int(round(h0 * lb.scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if img.ndim == 3:
        canvas = np.full((dst_h, dst_w, img.shape[2]), pad, np.uint8)
    else:
        canvas = np.full((dst_h, dst_w), pad, np.uint8)
    x0 = int(round(lb.pad_x))
    y0 = int(round(lb.pad_y))
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas, lb


def letterbox_chw_float(img: np.ndarray, dst_w: int, dst_h: int, pad: int = 114,
                        to_rgb: bool = True, scale: float = 1.0 / 255.0,
                        mean=None, std=None):
    """Preprocess a BGR (or gray) image for a FLOAT-input model — e.g. a
    **QAT-exported** YOLO whose input is ``[1,3,H,W]`` float32 rather than the
    NV12 two-plane layout the PTQ (hb_compile) export takes.

    Aspect-preserving letterbox to (dst_h, dst_w) with border value ``pad``,
    optional BGR->RGB, multiply by ``scale`` (default 1/255), optional per-channel
    ``(x - mean) / std`` (ImageNet-style), then HWC->NCHW contiguous float32.
    Returns ``(nchw, LetterboxInfo)``; feed ``nchw`` as the single model input to
    ``YoloLtrbDetector.detect([nchw], lb)`` (or use ``detect_float`` below).

    The letterbox geometry is identical to :func:`letterbox_numpy`, so the
    returned ``lb`` maps decoded boxes back to original-image pixels exactly as
    the NV12 path does.

    Fast path (``mean is None``): a single ``cv2.dnn.blobFromImage`` call fuses
    uint8->float32 + scale + BGR->RGB + HWC->NCHW into one optimized C pass (no
    intermediate numpy allocations). The ImageNet ``mean/std`` path preallocates
    the NCHW output and writes each channel in place."""
    import cv2

    canvas, lb = letterbox_numpy(img, dst_w, dst_h, pad)
    if canvas.ndim == 2:
        canvas = canvas[:, :, None]
    if mean is None:
        # scalefactor*(img) + swapRB + NCHW, all in one C call -> contiguous (1,C,H,W) f32.
        return cv2.dnn.blobFromImage(canvas, scalefactor=float(scale),
                                     swapRB=bool(to_rgb and canvas.shape[2] == 3),
                                     crop=False), lb
    # ImageNet-style (x*scale - mean)/std: one output alloc, per-channel in place.
    C = canvas.shape[2]
    out = np.empty((1, C, canvas.shape[0], canvas.shape[1]), np.float32)
    order = range(C - 1, -1, -1) if (to_rgb and C == 3) else range(C)
    m = np.asarray(mean, np.float32).reshape(-1)
    s = np.asarray(std, np.float32).reshape(-1)
    sc = np.float32(scale)
    for dc, srcc in enumerate(order):
        np.multiply(canvas[:, :, srcc], sc, out=out[0, dc])   # uint8->f32 + scale, no temp
        out[0, dc] -= m[dc]
        out[0, dc] /= s[dc]
    return out, lb


class Detector:
    """High-level detector: wraps an Engine + DetectConfig. Preprocessing is the
    caller's responsibility (model layout/normalization vary); pass the formatted
    model input and the LetterboxInfo from letterbox_numpy()."""

    def __init__(self, engine: "Engine", config: DetectConfig, output_index: int = 0):
        self.engine = engine
        self.config = config
        self._det = bcdl_py.Detector(engine._e, config, output_index)

    def detect(self, model_input: np.ndarray, lb: LetterboxInfo, timeout_ms: int = 0):
        """Run inference on one preprocessed input and post-process to a list of
        Detection (original-image pixel coords). `model_input` bytes must match
        the model's input buffer layout."""
        self.engine._e.set_input(0, np.ascontiguousarray(model_input))
        self.engine._e.infer(timeout_ms)
        return self._det.postprocess(lb)

    def postprocess(self, lb: LetterboxInfo):
        """Decode the Engine's current output (run engine.infer() first).

        Needed for MULTI-HEAD models, where one inference feeds several decoders
        — a panoptic driving model emits detection plus two segmentation masks,
        and :meth:`detect` cannot express "infer once, decode three outputs"."""
        return self._det.postprocess(lb)


class YoloLtrbDetector:
    """High-level anchor-free LTRB detector (YOLO26 / RDK YOLO). Wraps an Engine
    that emits one (cls, box) output pair per stride. Preprocessing is the
    caller's responsibility; for the two-input NV12 layout pass [Y, UV] planes."""

    def __init__(self, engine: "Engine", config: "YoloLtrbConfig | None" = None,
                 output_base: int = 0):
        self.engine = engine
        self.config = config if config is not None else YoloLtrbConfig()
        self._det = bcdl_py.YoloLtrbDetector(engine._e, self.config, output_base)

    def detect(self, inputs: "list[np.ndarray]", lb: LetterboxInfo, timeout_ms: int = 0):
        """Set the model inputs in order (e.g. [Y, UV] for the NV12 two-input
        layout), infer, and post-process to a list of Detection (original-image
        pixel coords)."""
        for i, arr in enumerate(inputs):
            self.engine._e.set_input(i, np.ascontiguousarray(arr))
        self.engine._e.infer(timeout_ms)
        return self._det.postprocess(lb)

    def postprocess(self, lb: LetterboxInfo):
        """Post-process the Engine's current output (run engine.infer() first)."""
        return self._det.postprocess(lb)

    def detect_float(self, img_bgr: np.ndarray, dst_w: int = 640, dst_h: int = 640,
                     pad: int = 114, to_rgb: bool = True, scale: float = 1.0 / 255.0,
                     mean=None, std=None, timeout_ms: int = 0):
        """One-call detect for a **FLOAT-input (QAT-exported) LTRB model**: letterbox
        + normalize + NCHW (:func:`letterbox_chw_float`), set the single input,
        infer, and decode to Detections in original-image pixels. ``img_bgr`` is
        the original frame. Use this instead of the NV12 ``detect([Y,UV], lb)``
        when the model input is ``[1,3,H,W]`` float32 (the horizon_plugin_pytorch
        QAT / hbdk4 export). Postprocess is identical — the LTRB head decode +
        sigmoid + NMS are the same for PTQ and QAT models."""
        nchw, lb = letterbox_chw_float(img_bgr, dst_w, dst_h, pad, to_rgb, scale, mean, std)
        return self.detect([nchw], lb, timeout_ms)


# --- media: VpImage + JPU/VPU codecs ---------------------------------------
# VpImage is the unified shared-memory image. Construct one from numpy via the
# vp_image_from_* factories (which honor the device row stride), and read a
# decoded image back with VpImage.to_numpy(). All of these allocate cached
# device buffers / drive the JPU/VPU, so they only work on the board.
ImageFormat = bcdl_py.ImageFormat
VideoType = bcdl_py.VideoType
VpImage = bcdl_py.VpImage
vp_image_from_bgr = bcdl_py.vp_image_from_bgr
vp_image_from_nv12 = bcdl_py.vp_image_from_nv12
JpegEncoder = bcdl_py.JpegEncoder
JpegDecoder = bcdl_py.JpegDecoder
# GDC hardware ops — only present when built with BCDL_HAVE_GDC (board).
GdcLetterbox = getattr(bcdl_py, "GdcLetterbox", None)
GdcRemap = getattr(bcdl_py, "GdcRemap", None)
VideoEncConfig = bcdl_py.VideoEncConfig
VideoDecConfig = bcdl_py.VideoDecConfig
VideoEncoder = bcdl_py.VideoEncoder
VideoDecoder = bcdl_py.VideoDecoder


def bgr_to_nv12(bgr: np.ndarray) -> np.ndarray:
    """Convert an HxWx3 uint8 BGR image to a packed NV12 buffer of shape
    (H*3//2, W). Requires even width/height and OpenCV (imported lazily).
    The result feeds vp_image_from_nv12() / jpeg_encode()."""
    import cv2

    h, w = bgr.shape[:2]
    if (w & 1) or (h & 1):
        raise ValueError("bgr_to_nv12 requires even width and height")
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)  # (H*3//2, W): Y, U, V planes
    nv12 = np.empty((h * 3 // 2, w), np.uint8)
    nv12[:h] = i420[:h]
    u = i420[h : h + h // 4].reshape(-1)
    v = i420[h + h // 4 :].reshape(-1)
    uv = nv12[h:].reshape(-1)
    uv[0::2] = u  # interleave U/V -> NV12 (UVUV...)
    uv[1::2] = v
    return nv12


def jpeg_encode(image, quality: int = 50) -> bytes:
    """One-shot hardware (JPU) JPEG encode. `image` is either an HxWx3 uint8 BGR
    ndarray, or an NV12 ``VpImage`` (e.g. straight from ``jpeg_decode`` /
    ``GdcLetterbox`` — no BGR round-trip). Returns the JPEG byte stream.

    The JPU requires width%16==0 and height%8==0. A misaligned BGR image is padded
    with a black bottom/right border to the aligned size (the padded dims are what
    get encoded); a misaligned NV12 VpImage is rejected (pad it before wrapping)."""
    # NV12 VpImage fast path — encode the device buffer directly, no CPU convert.
    if isinstance(image, VpImage):
        if image.format != ImageFormat.NV12:
            raise ValueError("jpeg_encode(VpImage) requires an NV12 image")
        w, h = image.width, image.height
        if (w & 15) or (h & 7):
            raise ValueError(
                f"jpeg_encode: NV12 VpImage {w}x{h} is not JPU-aligned (need w%16, h%8)")
        return JpegEncoder(w, h, quality, ImageFormat.NV12).encode(image)

    # BGR ndarray path.
    bgr = image
    h, w = bgr.shape[:2]
    aw, ah = (w + 15) & ~15, (h + 7) & ~7
    if aw != w or ah != h:
        import cv2

        bgr = cv2.copyMakeBorder(bgr, 0, ah - h, 0, aw - w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        h, w = ah, aw
    nv12 = bgr_to_nv12(bgr)
    enc = JpegEncoder(w, h, quality, ImageFormat.NV12)
    return enc.encode(vp_image_from_nv12(np.ascontiguousarray(nv12), w, h))


def jpeg_save(image, path: str, quality: int = 90) -> int:
    """Hardware (JPU) JPEG-encode `image` (BGR ndarray or NV12 ``VpImage``) and
    write it to `path`. Returns the number of bytes written. This is the JPU
    counterpart to ``cv2.imwrite`` — the encode runs on the JPU, not libjpeg."""
    data = jpeg_encode(image, quality)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def jpeg_decode(data) -> "VpImage":
    """Decode JPEG bytes (or a uint8 numpy buffer) into an NV12 VpImage via the
    JPU. Use the returned image's .to_numpy() for the raw planes."""
    if isinstance(data, np.ndarray):
        data = data.tobytes()
    return JpegDecoder().decode(bytes(data))


# --- depth + segmentation post-processing ----------------------------------
# decode_depth/decode_seg are the "numpy Python path" (mirror of the native
# DepthEstimator/Segmenter): pass a float32 engine output, get a DepthMap/SegMask.
DepthConfig = bcdl_py.DepthConfig
DepthMap = bcdl_py.DepthMap
decode_depth = bcdl_py.decode_depth
depth_colorize = bcdl_py.depth_colorize
depth_to_gray8 = bcdl_py.depth_to_gray8

# RGB-D depth refinement: an existing noisy/holey depth map + the aligned RGB
# frame in, cleaned metric depth + a trust mask out. preprocess_refine_* are the
# exact host preprocessing the model was calibrated with, exposed so the numpy
# path can feed the graph directly.
DepthRefineConfig = bcdl_py.DepthRefineConfig
RefinedDepth = bcdl_py.RefinedDepth
Intrinsics = bcdl_py.Intrinsics
scale_intrinsics = bcdl_py.scale_intrinsics
preprocess_refine_image = bcdl_py.preprocess_refine_image
preprocess_refine_depth = bcdl_py.preprocess_refine_depth
decode_refined_depth = bcdl_py.decode_refined_depth
depth_to_pointcloud = bcdl_py.depth_to_pointcloud

SegConfig = bcdl_py.SegConfig
SegMask = bcdl_py.SegMask
decode_seg = bcdl_py.decode_seg
seg_colorize = bcdl_py.seg_colorize

# Lidar: pillar encoding and 3-D detection. The pipeline is deliberately several
# separate pieces (voxelize -> [pillar_point_features ->] VFE engine -> scatter
# -> backbone engine -> head engine -> decode) rather than one class: on this
# model the CPU and BPU stages have wildly different costs, and a single call
# would hide which.
#
# Two VFE forms exist and the difference is worth 179x. A VFE that takes
# (pillars, points, 4) does the feature expansion inside its own graph, and pays
# for it: that shape is a huge pillar axis against a 4-wide channel axis, the
# worst case for a convolution engine (290 ms for a 95 MFLOP MLP). A VFE
# re-exported as a 1x1 convolution over (1, 10, pillars, points) runs the same
# arithmetic in 1.6 ms and takes `pillar_point_features()` instead. Feed whichever
# one the model's input shape asks for.
VoxelConfig = bcdl_py.VoxelConfig
Pillars = bcdl_py.Pillars
voxelize_pillars = bcdl_py.voxelize_pillars
pillar_point_features = bcdl_py.pillar_point_features
scatter_pillars = bcdl_py.scatter_pillars
Box3D = bcdl_py.Box3D
Anchor3dConfig = bcdl_py.Anchor3dConfig
Det3dConfig = bcdl_py.Det3dConfig
generate_anchors_3d = bcdl_py.generate_anchors_3d
decode_det3d = bcdl_py.decode_det3d
bev_iou = bcdl_py.bev_iou
nms3d = bcdl_py.nms3d

# Industrial anomaly detection. One-class: the model has only ever seen normal
# parts, so it is per-product and the shipped model is an example rather than a
# general detector — and the threshold is a per-line decision, not a default.
AnomalyConfig = bcdl_py.AnomalyConfig
AnomalyMap = bcdl_py.AnomalyMap
decode_anomaly = bcdl_py.decode_anomaly
anomaly_mask = bcdl_py.anomaly_mask
anomaly_preprocess = bcdl_py.anomaly_preprocess

# Dense optical flow. Two frames in, one displacement field out — the vectors
# come back in SOURCE pixels, not the model's, because a field silently scaled
# to the model's resolution warps everything by the wrong amount without ever
# looking wrong.
FlowConfig = bcdl_py.FlowConfig
FlowField = bcdl_py.FlowField
decode_flow = bcdl_py.decode_flow
flow_colorize = bcdl_py.flow_colorize
flow_endpoint_error = bcdl_py.flow_endpoint_error
flow_preprocess = bcdl_py.flow_preprocess

# End-to-end driving (camera + lidar -> planned trajectory). The sensor tensors
# are geometric contracts, so the builders are bound to the same C++ used by the
# native path rather than reimplemented here in numpy: one definition of what the
# model is fed, not two that can quietly drift apart.
LidarBevConfig = bcdl_py.LidarBevConfig
lidar_bev_histogram = bcdl_py.lidar_bev_histogram
DriveCameraConfig = bcdl_py.DriveCameraConfig
stitch_drive_cameras = bcdl_py.stitch_drive_cameras
DriveConfig = bcdl_py.DriveConfig
DrivePose = bcdl_py.DrivePose
DriveAgent = bcdl_py.DriveAgent
DriveResult = bcdl_py.DriveResult
DriveStatus = bcdl_py.DriveStatus
DriveAnchorConfig = bcdl_py.DriveAnchorConfig
DriveIoConfig = bcdl_py.DriveIoConfig
drive_status_vector = bcdl_py.drive_status_vector
drive_anchor_noise = bcdl_py.drive_anchor_noise
decode_drive = bcdl_py.decode_drive


class DepthEstimator:
    """High-level depth head: wraps an Engine + DepthConfig. Preprocessing is the
    caller's responsibility (model layout/normalization vary); pass the formatted
    model input to estimate(), or call postprocess() yourself after engine.infer()."""

    def __init__(self, engine: "Engine", config: "DepthConfig | None" = None,
                 output_index: int = 0):
        self.engine = engine
        self.config = config if config is not None else DepthConfig()
        self._d = bcdl_py.DepthEstimator(engine._e, self.config, output_index)

    def estimate(self, model_input: np.ndarray, timeout_ms: int = 0) -> "DepthMap":
        """Run inference on one preprocessed input and post-process to a DepthMap."""
        self.engine._e.set_input(0, np.ascontiguousarray(model_input))
        self.engine._e.infer(timeout_ms)
        return self._d.postprocess()

    def postprocess(self) -> "DepthMap":
        """Post-process the Engine's current output (run engine.infer() first)."""
        return self._d.postprocess()


class DepthRefiner:
    """High-level RGB-D refinement head: wraps an Engine + DepthRefineConfig.

    Unlike DepthEstimator this one owns its preprocessing, because the model's
    two inputs (area-resized normalized RGB, and log depth with 0 for "no
    reading") have to match what the .hbm was calibrated with exactly."""

    def __init__(self, engine: "Engine", config: "DepthRefineConfig | None" = None,
                 image_input: int = 0, depth_input: int = 1, depth_output: int = 0,
                 mask_output: int = 1):
        self.engine = engine
        self.config = config if config is not None else DepthRefineConfig()
        self._r = bcdl_py.DepthRefiner(engine._e, self.config, image_input, depth_input,
                                       depth_output, mask_output)

    def run(self, bgr: np.ndarray, depth_m: np.ndarray) -> "RefinedDepth":
        """Refine one frame: BGR (H,W,3) uint8 + metric depth (H,W) float32."""
        return self._r.run(np.ascontiguousarray(bgr),
                           np.ascontiguousarray(depth_m, dtype=np.float32))

    def postprocess(self) -> "RefinedDepth":
        """Decode the Engine's current outputs (run engine.infer() first)."""
        return self._r.postprocess()


class Segmenter:
    """High-level segmentation head: wraps an Engine + SegConfig. Preprocessing is
    the caller's responsibility; pass the formatted model input to segment(), or
    call postprocess() yourself after engine.infer()."""

    def __init__(self, engine: "Engine", config: "SegConfig | None" = None,
                 output_index: int = 0):
        self.engine = engine
        self.config = config if config is not None else SegConfig()
        self._s = bcdl_py.Segmenter(engine._e, self.config, output_index)

    def segment(self, model_input: np.ndarray, timeout_ms: int = 0) -> "SegMask":
        """Run inference on one preprocessed input and post-process to a SegMask."""
        self.engine._e.set_input(0, np.ascontiguousarray(model_input))
        self.engine._e.infer(timeout_ms)
        return self._s.postprocess()

    def postprocess(self) -> "SegMask":
        """Post-process the Engine's current output (run engine.infer() first)."""
        return self._s.postprocess()


class LidarDetector3d:
    """Anchor decode + BEV NMS for a pillar detector's head.

    Deliberately the LAST stage only. A pillar detector is
    voxelize_pillars -> VFE engine -> scatter_pillars -> backbone engine -> this,
    and the stages have very different costs; one all-in-one call would hide
    which one you are actually paying for."""

    def __init__(self, engine: "Engine", config: "Det3dConfig | None" = None,
                 cls_index: int = 0, box_index: int = 1, dir_index: int = 2):
        self.engine = engine
        self.config = config if config is not None else Det3dConfig()
        self._d = bcdl_py.LidarDetector3d(engine._e, self.config, cls_index, box_index,
                                          dir_index)

    def postprocess(self) -> list:
        """Decode the Engine's current outputs (run engine.infer() first)."""
        return self._d.postprocess()

    @property
    def anchors(self) -> np.ndarray:
        return self._d.anchors


class AnomalyDetector:
    """One-class anomaly detection: one BGR image in, a per-pixel anomaly map out.

    `map.score` is the map's maximum, because a part is as bad as its worst
    patch — a mean would let one large clean region hide a small defect, which is
    the case the method exists to catch. The map defaults to the model's input
    resolution (the head's own grid is coarse)."""

    def __init__(self, engine: "Engine", config: "AnomalyConfig | None" = None,
                 output_index: int = 0, input_index: int = 0):
        self.engine = engine
        self.config = config if config is not None else AnomalyConfig()
        self._a = bcdl_py.AnomalyDetector(engine._e, self.config, output_index, input_index)

    def detect(self, bgr: np.ndarray, timeout_ms: int = 0) -> "AnomalyMap":
        """Run one image through preprocess -> BPU -> upsample/smooth."""
        return self._a.detect(np.ascontiguousarray(bgr), timeout_ms)

    def postprocess(self) -> "AnomalyMap":
        """Decode the Engine's current output (run engine.infer() first)."""
        return self._a.postprocess()

    @property
    def input_size(self) -> tuple:
        return (self._a.input_width, self._a.input_height)


class OpticalFlowEstimator:
    """Dense optical flow: two BGR frames in, a FlowField out.

    Owns its preprocessing because a flow model is picky about it in a way that
    fails silently — the reference implementation feeds BGR in 0-255 and divides
    by 255 inside the graph, so handing it RGB or pre-normalised pixels returns a
    plausible field rather than an error."""

    def __init__(self, engine: "Engine", config: "FlowConfig | None" = None,
                 output_index: int = 0, input0_index: int = 0, input1_index: int = 1):
        self.engine = engine
        self.config = config if config is not None else FlowConfig()
        self._f = bcdl_py.OpticalFlowEstimator(engine._e, self.config, output_index,
                                               input0_index, input1_index)

    def estimate(self, frame0: np.ndarray, frame1: np.ndarray,
                 timeout_ms: int = 0) -> "FlowField":
        """Two same-sized (H, W, 3) uint8 BGR frames -> flow in source pixels."""
        return self._f.estimate(np.ascontiguousarray(frame0),
                                np.ascontiguousarray(frame1), timeout_ms)

    def postprocess(self) -> "FlowField":
        """Decode the Engine's current output (run engine.infer() first)."""
        return self._f.postprocess()

    @property
    def input_size(self) -> tuple:
        return (self._f.input_width, self._f.input_height)


class DrivePlanner:
    """End-to-end driving head: camera + lidar + ego status in, one planned
    trajectory (plus detected vehicles and a BEV semantic map) out.

    Unlike the other task wrappers this one owns the input side too, because the
    model takes four tensors — including the clustered trajectory anchors the
    diffusion decoder starts from, which are fixed per model and are therefore
    built once here rather than by every caller. Build the camera canvas with
    stitch_drive_cameras() and the lidar grid with lidar_bev_histogram()."""

    def __init__(self, engine: "Engine", anchors: np.ndarray,
                 config: "DriveConfig | None" = None,
                 anchor_config: "DriveAnchorConfig | None" = None,
                 io: "DriveIoConfig | None" = None):
        self.engine = engine
        self.config = config if config is not None else DriveConfig()
        self.anchor_config = anchor_config if anchor_config is not None else DriveAnchorConfig()
        self.io = io if io is not None else DriveIoConfig()
        self._p = bcdl_py.DrivePlanner(
            engine._e, np.ascontiguousarray(anchors, dtype=np.float32),
            self.config, self.anchor_config, self.io)

    def plan(self, camera: np.ndarray, lidar: np.ndarray, status: "DriveStatus",
             timeout_ms: int = 0) -> "DriveResult":
        """Run one planning pass. `camera` is the (3,H,W) RGB canvas in [0,1],
        `lidar` the (C,H,W) BEV histogram; both are quantized to the model's
        declared input dtype on the way in."""
        return self._p.plan(np.ascontiguousarray(camera, dtype=np.float32),
                            np.ascontiguousarray(lidar, dtype=np.float32),
                            status, timeout_ms)

    def postprocess(self) -> "DriveResult":
        """Decode the Engine's current outputs (run engine.infer() first)."""
        return self._p.postprocess()

    @property
    def diffusion_input(self) -> np.ndarray:
        """The normalized, noised anchor tensor fed to the diffusion decoder."""
        return self._p.diffusion_input


# --- face: detection with 5 landmarks + alignment for recognition ----------
# Recognition itself reuses the embedding task: an aligned crop goes through
# ImageEmbedder and matching is EmbeddingBank. What is face-specific is the
# landmark decode and the warp onto the canonical template — feeding a plain box
# crop to a recognition model degrades embeddings badly without erroring.
FaceDetection = bcdl_py.FaceDetection
FaceDetectConfig = bcdl_py.FaceDetectConfig
decode_scrfd = bcdl_py.decode_scrfd
arcface_template = bcdl_py.arcface_template
similarity_transform = bcdl_py.similarity_transform
align_face = bcdl_py.align_face


def face_letterbox(img: np.ndarray, size: int = 640):
    """Preprocess for the SCRFD detector: scale to fit and pad BOTTOM-RIGHT.

    This differs from :func:`letterbox_numpy`, which centres the content. The
    reference SCRFD preprocessing puts the image at the top-left corner, so the
    returned LetterboxInfo carries pad_x = pad_y = 0; passing a centred letterbox
    to the decoder instead shifts every box and landmark by the pad."""
    import cv2

    h0, w0 = img.shape[:2]
    r = min(size / w0, size / h0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    lb = compute_letterbox(w0, h0, size, size, True)
    lb.pad_x = 0.0
    lb.pad_y = 0.0
    lb.scale = r
    return canvas, lb


class FaceDetector:
    """High-level SCRFD face detector: wraps an Engine + FaceDetectConfig,
    returning boxes with five landmarks in original-image pixels. Pair with
    :func:`face_letterbox` for preprocessing and :func:`align_face` before
    embedding."""

    def __init__(self, engine: "Engine", config: "FaceDetectConfig | None" = None,
                 output_base: int = 0):
        self.engine = engine
        self.config = config if config is not None else FaceDetectConfig()
        self._det = bcdl_py.FaceDetector(engine._e, self.config, output_base)

    def detect(self, inputs: "list[np.ndarray]", lb: LetterboxInfo, timeout_ms: int = 0):
        for i, arr in enumerate(inputs):
            self.engine._e.set_input(i, np.ascontiguousarray(arr))
        self.engine._e.infer(timeout_ms)
        return self._det.postprocess(lb)

    def postprocess(self, lb: LetterboxInfo):
        """Decode the Engine's current output (run engine.infer() first)."""
        return self._det.postprocess(lb)


# --- whole-body pose: 133 keypoints, top-down -----------------------------
# TOP-DOWN, unlike PoseEstimator: this runs once per PERSON on a crop, so it
# needs a detector in front of it and its cost scales with the head count. In
# exchange it resolves feet, face and hands, which a 17-joint bottom-up head
# does not have at all.
WholeBodyCrop = bcdl_py.WholeBodyCrop
WholeBodyConfig = bcdl_py.WholeBodyConfig
wholebody_preprocess = bcdl_py.wholebody_preprocess
decode_wholebody = bcdl_py.decode_wholebody


class WholeBodyEstimator:
    """High-level ViTPose whole-body estimator: wraps an Engine, taking a BGR
    frame plus one person box and returning 133 keypoints in original-image
    pixels.

    Keypoint layout (COCO-WholeBody): 0-16 body, 17-22 feet, 23-90 face,
    91-111 left hand, 112-132 right hand.
    """

    def __init__(self, engine: "Engine", config: "WholeBodyConfig | None" = None,
                 output_index: int = 0):
        self.engine = engine
        self.config = config if config is not None else WholeBodyConfig()
        self._est = bcdl_py.WholeBodyEstimator(engine._e, self.config, output_index)
        shape = engine.input_shape(0)          # [1,3,H,W]
        self.in_h, self.in_w = int(shape[2]), int(shape[3])

    def estimate(self, bgr: np.ndarray, box, timeout_ms: int = 0):
        """Run one person: preprocess the crop, infer, decode."""
        x, crop = wholebody_preprocess(bgr, float(box[0]), float(box[1]), float(box[2]),
                                       float(box[3]), self.in_w, self.in_h, self.config)
        self.engine._e.set_input(0, x)
        self.engine._e.infer(timeout_ms)
        return self._est.postprocess(crop)

    def postprocess(self, crop: "WholeBodyCrop"):
        """Decode the Engine's current output (run engine.infer() first)."""
        return self._est.postprocess(crop)


# --- sparse local features (XFeat) + matching ------------------------------
# The detector/descriptor half of the geometric-vision layer, alongside stereo
# and GDC. Only the convolutional trunk is on the BPU: the input's InstanceNorm
# and everything after the three maps (softmax, NMS, top-k, sparse sampling) run
# here, because they are data-dependent and would put dynamic control flow in a
# graph that is otherwise straight-line.
Feature = bcdl_py.Feature
FeatureMatch = bcdl_py.FeatureMatch
FeatureSet = bcdl_py.FeatureSet
XfeatConfig = bcdl_py.XfeatConfig
xfeat_preprocess = bcdl_py.xfeat_preprocess
decode_xfeat = bcdl_py.decode_xfeat
match_features = bcdl_py.match_features


class FeatureExtractor:
    """High-level XFeat extractor: a BGR frame in, keypoints + L2-normalized
    64-d descriptors out, in original-image pixels.

    Pair with :func:`match_features` for mutual-NN matching; descriptors are
    unit-length, so a plain dot product is the cosine similarity.
    """

    def __init__(self, engine: "Engine", config: "XfeatConfig | None" = None,
                 output_base: int = 0):
        self.engine = engine
        self.config = config if config is not None else XfeatConfig()
        self._ext = bcdl_py.FeatureExtractor(engine._e, self.config, output_base)
        shape = engine.input_shape(0)           # [1,1,H,W]
        self.in_h, self.in_w = int(shape[2]), int(shape[3])

    def extract(self, bgr: np.ndarray, timeout_ms: int = 0) -> "FeatureSet":
        return self._ext.extract(bgr, timeout_ms)

    def postprocess(self, scale_x: float = 1.0, scale_y: float = 1.0) -> "FeatureSet":
        """Decode the Engine's current outputs (run engine.infer() first)."""
        return self._ext.postprocess(scale_x, scale_y)


# --- super-resolution (tiled) ---------------------------------------------
# The model upscales one FIXED tile, so an arbitrary image is cut into
# overlapping tiles and cross-faded back together. The overlap is not cosmetic:
# pixels near a tile edge see a truncated receptive field, and butt-joining
# tiles turns that into a visible straight-line seam.
SuperResConfig = bcdl_py.SuperResConfig
TilePlacement = bcdl_py.TilePlacement
plan_tiles = bcdl_py.plan_tiles
tile_weight = bcdl_py.tile_weight


class SuperResolver:
    """High-level tiled upscaler: a BGR image in, a `scale`x BGR image out.

    ``scale`` and ``tile`` come from the model's own shapes, not from config.
    """

    def __init__(self, engine: "Engine", config: "SuperResConfig | None" = None,
                 input_index: int = 0, output_index: int = 0):
        self.engine = engine
        self.config = config if config is not None else SuperResConfig()
        self._sr = bcdl_py.SuperResolver(engine._e, self.config, input_index, output_index)

    def upscale(self, bgr: np.ndarray, timeout_ms: int = 0) -> np.ndarray:
        return self._sr.upscale(bgr, timeout_ms)

    @property
    def scale(self) -> int:
        return self._sr.scale

    @property
    def tile(self) -> int:
        return self._sr.tile

    @property
    def last_tile_count(self) -> int:
        """Tiles the last upscale() ran — cost is linear in this."""
        return self._sr.last_tile_count


# --- anchor-based detection (panoptic driving heads) -----------------------
# Anchor-BASED YOLOv5-style head, as distinct from the anchor-free LTRB/DFL
# decoders above: a cell predicts an offset from its centre plus a multiplier on
# a prior box, rather than distances to the box edges. Used by panoptic driving
# models, whose published exports bake this decode into the graph via ScatterND
# — which does not survive BPU compilation, so the graph is cut before it and
# the arithmetic runs here.
Anchor = bcdl_py.Anchor
AnchorDetectConfig = bcdl_py.AnchorDetectConfig
decode_yolov5_anchor = bcdl_py.decode_yolov5_anchor


class AnchorDetector:
    """High-level anchor-based detector: wraps an Engine + AnchorDetectConfig,
    reading one raw head output per scale starting at ``output_base``.
    Preprocessing is the caller's responsibility; pass the LetterboxInfo from
    :func:`letterbox_numpy` so boxes come back in original-image pixels."""

    def __init__(self, engine: "Engine", config: "AnchorDetectConfig | None" = None,
                 output_base: int = 0):
        self.engine = engine
        self.config = config if config is not None else AnchorDetectConfig()
        self._det = bcdl_py.AnchorDetector(engine._e, self.config, output_base)

    def detect(self, inputs: "list[np.ndarray]", lb: LetterboxInfo, timeout_ms: int = 0):
        """Set the model inputs in order (e.g. [Y, UV] for NV12), infer, and
        decode to Detections in original-image pixels."""
        for i, arr in enumerate(inputs):
            self.engine._e.set_input(i, np.ascontiguousarray(arr))
        self.engine._e.infer(timeout_ms)
        return self._det.postprocess(lb)

    def postprocess(self, lb: LetterboxInfo):
        """Decode the Engine's current output (run engine.infer() first). This is
        the entry point for a multi-head model, where one inference feeds this
        detector plus separate segmentation decoders."""
        return self._det.postprocess(lb)


# --- embeddings: retrieval / zero-shot classification ----------------------
EmbedConfig = bcdl_py.EmbedConfig
EmbedMatch = bcdl_py.EmbedMatch
EmbeddingBank = bcdl_py.EmbeddingBank
decode_embedding = bcdl_py.decode_embedding


def embed_preprocess(img: np.ndarray, size: int = 224, to_rgb: bool = True,
                     scale: float = 1.0 / 127.5, shift: float = -1.0):
    """Preprocess a BGR image for a dual-encoder image tower -> ``[1,3,size,size]``
    float32 NCHW.

    **This is a squashing resize, NOT a letterbox** — and that is deliberate. The
    image towers of these models are trained on a direct resize to a square, so
    an aspect-preserving letterbox feeds them grey bars they never saw and moves
    the output vector enough to cost retrieval accuracy. There is no geometry to
    invert on the way out (an embedding has no coordinates), so nothing is lost
    by squashing.

    Defaults implement the usual ``x/127.5 - 1`` normalization into [-1,1] on RGB
    channel order. Pass ``scale``/``shift`` for a tower with a different
    convention; check the model card before assuming.
    """
    import cv2

    if img.ndim == 2:
        img = img[:, :, None]
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    if resized.ndim == 2:
        resized = resized[:, :, None]
    # blobFromImage fuses uint8->f32 + scale + BGR->RGB + HWC->NCHW in one C pass.
    nchw = cv2.dnn.blobFromImage(
        resized, scalefactor=float(scale),
        swapRB=bool(to_rgb and resized.shape[2] == 3), crop=False)
    if shift:
        nchw += np.float32(shift)
    return nchw


class ImageEmbedder:
    """High-level image embedder: wraps an Engine + EmbedConfig, returning one
    L2-normalized vector per image.

    An embedding ``.hbm`` often packs several submodels (a pooled whole-image
    vector and a per-patch feature grid). Pick the pooled one when constructing
    the Engine — ``Engine.model_names(path)`` lists what is inside — and sanity-
    check :attr:`dim` against the tower's documented width once at startup. A
    patch-feature submodel flattens to ``num_patches * width`` instead, which
    this class cannot tell apart from a very wide embedding.
    """

    def __init__(self, engine: "Engine", config: "EmbedConfig | None" = None,
                 output_index: int = 0):
        self.engine = engine
        self.config = config if config is not None else EmbedConfig()
        self._e = bcdl_py.ImageEmbedder(engine._e, self.config, output_index)

    @property
    def dim(self) -> int:
        """Embedding width, from the bound output's shape."""
        return self._e.dim

    def embed(self, model_input: np.ndarray, timeout_ms: int = 0):
        """Run inference on one preprocessed input (see :func:`embed_preprocess`)
        and read out the embedding as a list of floats."""
        self.engine._e.set_input(0, np.ascontiguousarray(model_input))
        self.engine._e.infer(timeout_ms)
        return self._e.postprocess()

    def embed_image(self, img_bgr: np.ndarray, size: int = 224, timeout_ms: int = 0):
        """One-call embed of an original BGR frame: :func:`embed_preprocess` then
        :meth:`embed`."""
        return self.embed(embed_preprocess(img_bgr, size), timeout_ms)

    def postprocess(self):
        """Read the Engine's current output as an embedding (infer() first)."""
        return self._e.postprocess()


# --- stereo: two-image disparity / depth (e.g. LAS2) -----------------------
StereoFit = bcdl_py.StereoFit
StereoConfig = bcdl_py.StereoConfig
StereoResult = bcdl_py.StereoResult
pack_stereo_input = bcdl_py.pack_stereo_input
disparity_to_depth = bcdl_py.disparity_to_depth
stereo_valid_mask = bcdl_py.stereo_valid_mask


class StereoPipeline:
    """Streaming two-image stereo. Wraps an Engine + StereoConfig and turns a
    rectified BGR pair into a disparity map (+ optional metric depth / validity
    mask). Preprocessing (fit + BGR->RGB + F32 NCHW pack) happens in the C++
    core; pixel normalization is fused into the .hbm. The fit mode (resize/crop)
    MUST match the mode the model was calibrated with."""

    def __init__(self, engine: "Engine", config: "StereoConfig | None" = None):
        self.engine = engine
        self.config = config if config is not None else StereoConfig()
        self._p = bcdl_py.StereoPipeline(engine._e, self.config)

    def process(self, left: np.ndarray, right: np.ndarray) -> "StereoResult":
        """Run one stereo pair (two HxWx3 uint8 BGR frames). Returns a
        StereoResult (.disparity, and .depth/.valid when enabled in the config)."""
        l, r = np.asarray(left), np.asarray(right)
        if l.dtype != np.uint8 or r.dtype != np.uint8:
            raise TypeError("StereoPipeline.process expects uint8 BGR images")
        if l.ndim != 3 or l.shape[2] != 3 or r.shape != l.shape:
            raise ValueError(f"expected matching HxWx3 BGR images, got {l.shape}/{r.shape}")
        return self._p.process(np.ascontiguousarray(l), np.ascontiguousarray(r))

    @property
    def input_w(self) -> int:
        return self._p.input_w

    @property
    def input_h(self) -> int:
        return self._p.input_h


# --- extra task heads: classification / pose / instance-seg / obb ----------
# Each mirrors the standard RDK YOLO26 export. The struct/config types are
# re-exported raw; the high-level wrapper classes pass engine._e like Detector.
ClsConfig = bcdl_py.ClsConfig
ClsResult = bcdl_py.ClsResult
decode_classification = bcdl_py.decode_classification
Keypoint = bcdl_py.Keypoint
PoseDetection = bcdl_py.PoseDetection
PoseConfig = bcdl_py.PoseConfig
# Pose numpy path: per-scale [H,W,1]/[H,W,4]/[H,W,K*3] float tensors -> PoseDetections
# (no Engine; mirrors PoseEstimator). Lists are one ndarray per stride.
decode_pose = bcdl_py.decode_pose
InstanceSegConfig = bcdl_py.InstanceSegConfig
InstanceMask = bcdl_py.InstanceMask
# Instance-seg numpy path: per-scale [H,W,nc]/[H,W,4]/[H,W,np] + proto [mH,mW,np]
# float tensors -> InstanceMasks (no Engine; mirrors InstanceSegmenter).
decode_instance_seg = bcdl_py.decode_instance_seg
RotatedBox = bcdl_py.RotatedBox
ObbDetection = bcdl_py.ObbDetection
ObbConfig = bcdl_py.ObbConfig
rotated_iou = bcdl_py.rotated_iou
# OBB numpy path: per-scale [H,W,nc]/[H,W,4]/[H,W,1] float tensors -> ObbDetections.
decode_obb = bcdl_py.decode_obb
CameraIntrinsics = bcdl_py.CameraIntrinsics
Mono3dBox = bcdl_py.Mono3dBox
Mono3dConfig = bcdl_py.Mono3dConfig
compute_mono3d_feature_xform = bcdl_py.compute_mono3d_feature_xform
# Mono3d (SMOKE) numpy path: channel-first cls[nc,H,W]/reg[8,H,W] raw logits +
# feature affine + camera K -> Mono3dBoxes (no Engine; mirrors Mono3dDetector).
decode_mono3d = bcdl_py.decode_mono3d

# --- open-vocabulary label table (YOLOE prompt-free) -----------------------
# class_id -> prompt-name map; detection decode is unchanged (reuse
# YoloLtrbDetector / Detector with num_classes == len(LabelMap)).
LabelMap = bcdl_py.LabelMap

# --- ReID appearance embeddings (BoT-SORT association primitives) ----------
normalize_embedding = bcdl_py.normalize_embedding
cosine_similarity = bcdl_py.cosine_similarity

# --- promptable segmentation (EdgeSAM / SAM mask decoder tail) --------------
SamConfig = bcdl_py.SamConfig
SamMask = bcdl_py.SamMask
# SAM numpy path: low_res_logits [Nmask,Hm,Wm] + iou_pred [Nmask] -> best SamMask.
decode_sam_masks = bcdl_py.decode_sam_masks


def _read_packed_output(engine, idx, shape):
    """Read a PACKED (contiguous) float engine output, reshaped to `shape`, using
    the tensor's DECLARED dtype (F32/F16) rather than assuming float32. Used by
    SamSession for the encoder embedding + low-res mask logits (both packed F32
    from the EdgeSAM hbms). Rejects non-float (scaled-int) outputs — those need
    per-tensor dequant via the C++ `outputAsFloat` path, not a raw byte read —
    and rejects a short buffer."""
    dt = np.dtype(engine.output_dtype(idx))
    if dt.kind != "f":
        raise RuntimeError(
            f"SamSession: output {idx} dtype {dt} is not float; a scaled-int output "
            "needs the C++ dequant path (outputAsFloat), not this packed reader")
    n = int(np.prod(shape))
    flat = np.frombuffer(engine._e.output_packed(idx), dt)
    if flat.size < n:
        raise RuntimeError(
            f"SamSession: output {idx} has {flat.size} elems < {n} for shape {shape}")
    return flat[:n].reshape(shape)


class SamMaskDecoder:
    """SAM/EdgeSAM mask-decoder tail. 2 outputs: low-res mask logits + iou_pred."""

    def __init__(self, engine: "Engine", config: "SamConfig | None" = None,
                 masks_index: int = 0, iou_index: int = 1):
        self.engine = engine
        self.config = config if config is not None else SamConfig()
        self._d = bcdl_py.SamMaskDecoder(engine._e, self.config, masks_index, iou_index)

    def postprocess(self):
        return self._d.postprocess()


class SamSession:
    """EdgeSAM interactive segmentation over the two-hbm (encoder + decoder)
    pipeline.

    ``set_image(bgr)`` SAM-preprocesses one image (resize longest side to
    ``input_size`` + pad, BGR->RGB; the ImageNet norm is baked into the encoder
    ``.hbm`` so raw pixels are fed) and caches the encoder embedding. Then each
    ``predict(x, y)`` runs only the (lightweight) decoder against that cached
    embedding, so repeated clicks are cheap.

    Each deployed EdgeSAM decoder is a FIXED-point-count graph (statically shaped
    at conversion): the ``decoder`` handles a single click point; the optional
    ``box_decoder`` handles a 2-corner box. The iou-prediction head is int8-
    degraded, so mask selection among the multimask outputs defaults to ``"area"``
    (largest) rather than the unreliable predicted-iou argmax; pass ``select=<int>``
    to force an index. ``predict`` / ``predict_box`` return ``(mask, index)`` where
    ``mask`` is a full-resolution ``(H, W)`` uint8 (0/1) array in the ORIGINAL
    image size.
    """

    def __init__(self, encoder: "Engine", decoder: "Engine",
                 box_decoder: "Engine | None" = None, input_size: int = 1024):
        self.enc = encoder
        self.dec = decoder
        self.box_dec = box_decoder
        self.input_size = input_size
        self._emb = None
        self._scale = 1.0
        self._nh = self._nw = self._ow = self._oh = 0

    @staticmethod
    def _masks_out_index(decoder: "Engine") -> int:
        # The masks output is the 4-D one ([1, Nmask, mh, mw]); scores is [1, Nmask].
        return next((i for i in range(decoder.num_outputs)
                     if len(decoder.output_shape(i)) == 4), decoder.num_outputs - 1)

    def set_image(self, bgr) -> "SamSession":
        import cv2
        h, w = bgr.shape[:2]
        s = self.input_size / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        canvas = np.zeros((self.input_size, self.input_size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh))
        x = np.ascontiguousarray(
            cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32))
        self.enc._e.set_input(0, x)
        self.enc._e.infer(0)
        eshape = self.enc.output_shape(0)
        self._emb = _read_packed_output(self.enc, 0, eshape).astype(np.float32, copy=True)
        self._scale, self._nh, self._nw, self._ow, self._oh = s, nh, nw, w, h
        return self

    def _decode(self, decoder, coords, labels, select):
        """Run one decoder pass. `coords` are ORIGINAL-image (x,y) pairs; `labels`
        the matching SAM prompt labels. Returns (full-res mask, index)."""
        import cv2
        if self._emb is None:
            raise RuntimeError("SamSession: call set_image() first")
        pt = np.array([[[cx * self._scale, cy * self._scale] for cx, cy in coords]], np.float32)
        lab = np.array([[float(v) for v in labels]], np.float32)
        decoder._e.set_input(0, self._emb)
        decoder._e.set_input(1, np.ascontiguousarray(pt))
        decoder._e.set_input(2, np.ascontiguousarray(lab))
        decoder._e.infer(0)
        mo = self._masks_out_index(decoder)
        _, nmask, mh, mw = decoder.output_shape(mo)
        masks = _read_packed_output(decoder, mo, (nmask, mh, mw))
        binm = (masks > 0).astype(np.uint8)
        areas = binm.reshape(nmask, -1).sum(1)
        idx = int(select) if isinstance(select, int) else int(areas.argmax())
        # low-res mask -> input canvas -> crop scaled region -> original size.
        up = cv2.resize(binm[idx], (self.input_size, self.input_size),
                        interpolation=cv2.INTER_NEAREST)[:self._nh, :self._nw]
        full = cv2.resize(up, (self._ow, self._oh), interpolation=cv2.INTER_NEAREST)
        return full.astype(np.uint8), idx

    def predict(self, x: float, y: float, label: int = 1, select="area"):
        return self._decode(self.dec, [(x, y)], [label], select)

    def predict_box(self, x1: float, y1: float, x2: float, y2: float, select="area"):
        if self.box_dec is None:
            raise RuntimeError("SamSession.predict_box: no box_decoder was provided")
        # SAM box convention: two corners with labels 2 (top-left) / 3 (bottom-right).
        return self._decode(self.box_dec, [(x1, y1), (x2, y2)], [2, 3], select)


class Classifier:
    """Top-k image classifier. Run engine.infer() (or pass via classify())."""

    def __init__(self, engine: "Engine", config: "ClsConfig | None" = None,
                 output_index: int = 0):
        self.engine = engine
        self.config = config if config is not None else ClsConfig()
        self._d = bcdl_py.Classifier(engine._e, self.config, output_index)

    def classify(self, inputs, timeout_ms: int = 0):
        """Set input(s) (a single array or a list, e.g. [Y, UV] for NV12), infer,
        return the top-k ClsResult list."""
        if isinstance(inputs, np.ndarray):
            inputs = [inputs]
        for i, arr in enumerate(inputs):
            self.engine._e.set_input(i, np.ascontiguousarray(arr))
        self.engine._e.infer(timeout_ms)
        return self._d.postprocess()

    def postprocess(self):
        return self._d.postprocess()


class PoseEstimator:
    """LTRB multi-scale pose head (box + keypoints). 2-input NV12 [Y,UV]."""

    def __init__(self, engine: "Engine", config: "PoseConfig | None" = None,
                 output_base: int = 0):
        self.engine = engine
        self.config = config if config is not None else PoseConfig()
        self._d = bcdl_py.PoseEstimator(engine._e, self.config, output_base)

    def detect(self, inputs, lb, timeout_ms: int = 0):
        for i, arr in enumerate(inputs):
            self.engine._e.set_input(i, np.ascontiguousarray(arr))
        self.engine._e.infer(timeout_ms)
        return self._d.postprocess(lb)

    def postprocess(self, lb):
        return self._d.postprocess(lb)


class InstanceSegmenter:
    """LTRB instance segmentation (box + per-instance binary mask)."""

    def __init__(self, engine: "Engine", config: "InstanceSegConfig | None" = None,
                 output_base: int = 0):
        self.engine = engine
        self.config = config if config is not None else InstanceSegConfig()
        self._d = bcdl_py.InstanceSegmenter(engine._e, self.config, output_base)

    def detect(self, inputs, lb, orig_w, orig_h, timeout_ms: int = 0):
        for i, arr in enumerate(inputs):
            self.engine._e.set_input(i, np.ascontiguousarray(arr))
        self.engine._e.infer(timeout_ms)
        return self._d.postprocess(lb, orig_w, orig_h)

    def postprocess(self, lb, orig_w, orig_h):
        return self._d.postprocess(lb, orig_w, orig_h)


class ObbDetector:
    """LTRB+angle oriented-box detector (rotated NMS)."""

    def __init__(self, engine: "Engine", config: "ObbConfig | None" = None,
                 output_base: int = 0):
        self.engine = engine
        self.config = config if config is not None else ObbConfig()
        self._d = bcdl_py.ObbDetector(engine._e, self.config, output_base)

    def detect(self, inputs, lb, timeout_ms: int = 0):
        for i, arr in enumerate(inputs):
            self.engine._e.set_input(i, np.ascontiguousarray(arr))
        self.engine._e.infer(timeout_ms)
        return self._d.postprocess(lb)

    def postprocess(self, lb):
        return self._d.postprocess(lb)


class Mono3dDetector:
    """SMOKE monocular-3D detector. Single F32 NCHW RGB input [1,3,384,1280]
    (ImageNet-normalized); postprocess takes the ORIGINAL image (W,H) and its
    camera intrinsics K to lift heatmap peaks to 3D boxes."""

    def __init__(self, engine: "Engine", config: "Mono3dConfig | None" = None,
                 output_base: int = 0):
        self.engine = engine
        self.config = config if config is not None else Mono3dConfig()
        self._d = bcdl_py.Mono3dDetector(engine._e, self.config, output_base)

    def detect(self, image, orig_w, orig_h, K, timeout_ms: int = 0):
        self.engine._e.set_input(0, np.ascontiguousarray(image))
        self.engine._e.infer(timeout_ms)
        return self._d.postprocess(orig_w, orig_h, K)

    def postprocess(self, orig_w, orig_h, K):
        return self._d.postprocess(orig_w, orig_h, K)


# --- ReID: appearance vectors for tracking ---------------------------------
# A person-ReID model (OSNet and friends) turns a detection crop into a vector
# that stays close to itself across frames and far from other identities. That
# is what lets a tracker survive an occlusion or a crossing that pure motion
# would lose. There is no new decode here: a ReID head IS an embedding head, so
# the read-out is ImageEmbedder — what is ReID-specific is the crop geometry and
# the normalization, both of which live in ReIDExtractor below.


ReidConfig = bcdl_py.ReidConfig
reid_crop_preprocess = bcdl_py.reid_crop_preprocess


def reid_preprocess(crop_bgr: np.ndarray, width: int = 128, height: int = 256,
                    config: "ReidConfig | None" = None):
    """Preprocess one BGR person crop for a ReID model -> ``[1,3,height,width]``
    float32 NCHW, ImageNet-normalized.

    **Squashing resize, not a letterbox**, and the 1:2 target shape is not
    arbitrary: person-ReID models are trained on 256x128 crops squashed from
    whatever aspect the box had, so padding to preserve aspect feeds them bars
    they never saw. Defaults are the torchreid convention (RGB, /255, ImageNet
    mean/std); a model trained otherwise needs its own numbers.

    This delegates to the C++ :func:`reid_crop_preprocess` (the whole crop as the
    box) rather than repeating the arithmetic in numpy, so the Python path and
    the C++ ``TrackingPipeline`` cannot drift into feeding the model different
    pixels. Pass a frame and a box to that function directly to skip the slice.
    """
    arr = np.ascontiguousarray(crop_bgr)
    h, w = arr.shape[:2]
    return reid_crop_preprocess(arr, 0.0, 0.0, float(w), float(h), width, height,
                                config if config is not None else ReidConfig())


class ReIDExtractor:
    """Per-detection appearance vectors, ready to hand to ``ByteTracker.update``.

    Wraps an Engine holding a ReID ``.hbm``. The output is L2-normalized, so
    cosine similarity between two vectors is a dot product — same convention as
    :class:`EmbeddingBank`, which is what to use for a long-term gallery.

    The model runs ONCE PER CROP, so this is the expensive half of appearance
    tracking. :meth:`embed_detections` therefore takes a ``min_score``: crops
    below it get an empty vector instead of an inference, and ByteTracker treats
    an empty entry as "match this one on geometry alone". Low-score boxes are
    exactly the occluded and blurred ones whose embeddings are least worth
    paying for.
    """

    def __init__(self, engine: "Engine", config: "EmbedConfig | None" = None,
                 output_index: int = 0):
        self.engine = engine
        self.config = config if config is not None else EmbedConfig()
        self._e = bcdl_py.ImageEmbedder(engine._e, self.config, output_index)

    @property
    def dim(self) -> int:
        """Embedding width, from the bound output's shape."""
        return self._e.dim

    def embed(self, model_input: np.ndarray, timeout_ms: int = 0):
        """Run one preprocessed crop (see :func:`reid_preprocess`) and read out
        the L2-normalized appearance vector."""
        self.engine._e.set_input(0, np.ascontiguousarray(model_input))
        self.engine._e.infer(timeout_ms)
        return self._e.postprocess()

    def embed_crop(self, crop_bgr: np.ndarray, timeout_ms: int = 0):
        """One-call embed of a BGR person crop."""
        return self.embed(reid_preprocess(crop_bgr), timeout_ms)

    def embed_detections(self, frame_bgr: np.ndarray, detections,
                         min_score: float = 0.0, timeout_ms: int = 0):
        """Embed each detection's crop out of ``frame_bgr``.

        Returns a list PARALLEL to ``detections`` — pass it straight to
        ``ByteTracker.update(detections, embeddings)``. An entry is the empty
        list when the detection scored below ``min_score`` or its box does not
        enclose any pixels after clamping to the frame (a box can sit partly
        outside the image, and an empty crop would otherwise crash the resize).
        """
        h, w = frame_bgr.shape[:2]
        out = []
        for d in detections:
            if d.score < min_score:
                out.append([])
                continue
            x1, y1 = max(0, int(d.x1)), max(0, int(d.y1))
            x2, y2 = min(w, int(d.x2)), min(h, int(d.y2))
            if x2 - x1 < 1 or y2 - y1 < 1:
                out.append([])
                continue
            out.append(self.embed_crop(frame_bgr[y1:y2, x1:x2], timeout_ms))
        return out


# --- multi-object tracking (ByteTrack) -------------------------------------
# Directly usable, no model: ByteTracker(cfg).update(list[Detection]) per frame.
# Passing a parallel list of ReID vectors as a second argument switches on
# BoT-SORT appearance association (see ReIDExtractor above).
Track = bcdl_py.Track
BoostConfig = bcdl_py.BoostConfig
ByteTrackConfig = bcdl_py.ByteTrackConfig
ByteTracker = bcdl_py.ByteTracker

# --- detect + track in one call: TrackingPipeline --------------------------
# Needs an NV12-input YOLO .hbm. process(bgr) runs the C++ DetectionPipeline
# (NV12 preproc + infer + decode/NMS, buffer-reuse) then ByteTracker, returning
# this frame's active Tracks. This is the native detect->track path; for the
# numpy-composition alternative, drive Detector/YoloLtrbDetector + ByteTracker.
DetectHead = bcdl_py.DetectHead
PipelineConfig = bcdl_py.PipelineConfig
StageProfile = bcdl_py.StageProfile  # per-stage timing (DetectionPipeline / async)


TrackingReidConfig = bcdl_py.TrackingReidConfig


class TrackingPipeline:
    """Streaming detect-and-track. Wraps an Engine + (PipelineConfig, ByteTrackConfig)
    and tracks objects across frames with stable ids — all preprocessing happens
    in the C++ core (no per-frame numpy letterbox).

    Pass ``reid_engine`` to add appearance: each qualifying detection's crop goes
    through the ReID model and association uses both geometry and appearance,
    which is what holds ids through occlusions and crossings. That runs the ReID
    model ONCE PER CROP, so on a crowded frame it, not the detector, sets the
    frame time — see :attr:`last_embed_count` and ``TrackingReidConfig``."""

    def __init__(self, engine: "Engine",
                 det_config: "PipelineConfig | None" = None,
                 track_config: "ByteTrackConfig | None" = None,
                 reid_engine: "Engine | None" = None,
                 reid_config: "TrackingReidConfig | None" = None):
        self.det_config = det_config if det_config is not None else PipelineConfig()
        self.track_config = track_config if track_config is not None else ByteTrackConfig()
        self.reid_config = reid_config if reid_config is not None else TrackingReidConfig()
        if reid_engine is None:
            self._p = bcdl_py.TrackingPipeline(engine._e, self.det_config,
                                               self.track_config)
        else:
            self._p = bcdl_py.TrackingPipeline(engine._e, reid_engine._e,
                                               self.det_config, self.track_config,
                                               self.reid_config)

    def process(self, bgr: np.ndarray) -> list:
        """Detect + track one BGR frame (HxWx3 uint8). Returns this frame's Tracks
        (stable track_id, original-image pixel boxes)."""
        arr = np.asarray(bgr)
        # Reject non-uint8 loudly instead of silently truncating: a normalized
        # float image (e.g. [0,1]) cast to uint8 would become all zeros and
        # detect nothing, which is far harder to diagnose than a clear error.
        if arr.dtype != np.uint8:
            raise TypeError(
                f"TrackingPipeline.process expects a uint8 BGR image, got {arr.dtype}")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected an HxWx3 BGR image, got shape {arr.shape}")
        return self._p.process(np.ascontiguousarray(arr))

    @property
    def last_detections(self) -> list:
        """Detections from the most recent process(), pre-association."""
        return self._p.last_detections

    @property
    def has_reid(self) -> bool:
        """True when this pipeline was built with a ReID engine."""
        return self._p.has_reid

    @property
    def last_embed_count(self) -> int:
        """Crops embedded on the most recent frame (0 without ReID) — the term
        that makes frame time scale with how crowded the frame is."""
        return self._p.last_embed_count

    def reset(self) -> None:
        self._p.reset()


# --- streaming detect with preproc‖infer overlap: AsyncDetectionPipeline ----
# Two C++ worker threads (preproc | infer+decode) overlap so steady-state
# throughput approaches 1/max(preproc, infer+decode) instead of the sum. submit()
# and next() block (backpressure / wait-for-result) but RELEASE the GIL, so other
# Python threads keep running. Results come back from next() in submission order;
# next() returns None once finished AND fully drained.
class AsyncDetectionPipeline:
    """Threaded streaming detector that overlaps CPU preprocessing of later frames
    with BPU inference + decode of earlier ones. Needs an NV12-input YOLO .hbm.

    Typical streaming use (keep ~`depth` frames in flight, drain in order)::

        p = bcdl.AsyncDetectionPipeline(engine, cfg, depth=3)
        for i, frame in enumerate(stream):
            p.submit(frame)                 # blocks if the pipeline is full
            if i >= 3:
                for d in p.next():          # results in submission order
                    ...
        p.finish()
        while (dets := p.next()) is not None:
            ...                             # last in-flight results
    """

    def __init__(self, engine: "Engine",
                 config: "PipelineConfig | None" = None,
                 depth: int = 3):
        self.config = config if config is not None else PipelineConfig()
        self._p = bcdl_py.AsyncDetectionPipeline(engine._e, self.config, depth)

    def submit(self, bgr: np.ndarray) -> bool:
        """Enqueue an HxWx3 uint8 BGR frame (bytes copied, caller may reuse the
        array immediately). Blocks while the pipeline is full (backpressure).
        Returns False if the pipeline has been finish()ed (frame not accepted)."""
        arr = np.asarray(bgr)
        # Reject non-uint8 loudly: a normalized float image cast to uint8 would
        # become all zeros and detect nothing (see TrackingPipeline.process).
        if arr.dtype != np.uint8:
            raise TypeError(
                f"AsyncDetectionPipeline.submit expects a uint8 BGR image, got {arr.dtype}")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected an HxWx3 BGR image, got shape {arr.shape}")
        return self._p.submit(np.ascontiguousarray(arr))

    def next(self) -> "list | None":
        """Pop the next result in submission order (blocks until ready). Returns
        the frame's Detections, or None once the pipeline is finished AND fully
        drained."""
        return self._p.next()

    def finish(self) -> None:
        """Signal that no more frames will be submitted; after the in-flight
        frames drain, next() returns None. Idempotent (also called on GC)."""
        self._p.finish()

    @property
    def head(self) -> "DetectHead":
        """Resolved decoder family (kAuto replaced by the concrete choice)."""
        return self._p.head

    def profile(self) -> "StageProfile":
        """Per-stage service timing (preproc / infer / postproc), each measured on
        its own worker thread — the slowest stage bounds throughput. Read after
        finish() + full drain for a settled value."""
        return self._p.profile()


class AsyncVideoDetectionPipeline:
    """Full compressed-video -> detections pipeline (VPU decode ‖ CPU preproc ‖
    BPU infer), all in C++. Feed raw Annex-B byte chunks; the pipeline segments
    and decodes them internally, so Python only pumps bytes (e.g. from an
    ``ffmpeg -c copy`` RTSP/mp4 demux). submit()/next() release the GIL.

        pipe = bcdl.AsyncVideoDetectionPipeline(engine, cfg, bcdl.VideoType.H264, depth=4)
        while chunk := ffmpeg.stdout.read(65536):
            pipe.submit(chunk)                       # blocks on backpressure
            while (dets := pipe.next_nowait()) is not None:
                draw(dets)
        pipe.finish()
        while (dets := pipe.next()) is not None:      # drain the last frames
            draw(dets)
    """

    def __init__(self, engine: "Engine",
                 config: "PipelineConfig | None" = None,
                 codec: "VideoType" = None,
                 depth: int = 4):
        self.config = config if config is not None else PipelineConfig()
        codec = codec if codec is not None else VideoType.H264
        self._p = bcdl_py.AsyncVideoDetectionPipeline(engine._e, self.config, codec, depth)

    def submit(self, data: bytes) -> bool:
        """Feed a chunk of Annex-B compressed bytes. Blocks on backpressure;
        returns False once finish()ed."""
        return self._p.submit(bytes(data))

    def next(self) -> "list | None":
        """Blocking pop of the next frame's detections in decode order; None once
        finished AND drained."""
        return self._p.next()

    def next_nowait(self) -> "list | None":
        """Non-blocking pop: detections if one is ready, else None."""
        return self._p.next_nowait()

    def finish(self) -> None:
        """Signal end of stream; drains in-flight frames then next() ends."""
        self._p.finish()

    def profile(self) -> "StageProfile":
        """Per-stage timing incl. decode_ms (VPU decode + NV12->BGR)."""
        return self._p.profile()

# --- speech: Kaldi fbank front end + Paraformer ASR --------------------------
# The front end is the C++ one, bound, rather than a numpy re-implementation:
# a model trained on kaldi.fbank features transcribes worse — silently — on
# features that are merely similar, so there is exactly one definition of them.
FbankConfig = bcdl_py.FbankConfig
Fbank = bcdl_py.Fbank
lfr_stack = bcdl_py.lfr_stack
Cmvn = bcdl_py.Cmvn
parse_kaldi_cmvn = bcdl_py.parse_kaldi_cmvn
load_kaldi_cmvn = bcdl_py.load_kaldi_cmvn
CifConfig = bcdl_py.CifConfig
cif_integrate = bcdl_py.cif_integrate
load_token_list = bcdl_py.load_token_list
argmax_tokens = bcdl_py.argmax_tokens
tokens_to_text = bcdl_py.tokens_to_text
AsrResult = bcdl_py.AsrResult
ParaformerConfig = bcdl_py.ParaformerConfig
to_pinyin = bcdl_py.to_pinyin
CommandMatch = bcdl_py.CommandMatch
CommandMatcher = bcdl_py.CommandMatcher
VadConfig = bcdl_py.VadConfig
KwsConfig = bcdl_py.KwsConfig
KwsDetection = bcdl_py.KwsDetection
VadSegment = bcdl_py.VadSegment
IstftConfig = bcdl_py.IstftConfig
Istft = bcdl_py.Istft
VocosConfig = bcdl_py.VocosConfig
MatchaFrontendConfig = bcdl_py.MatchaFrontendConfig
MatchaFrontend = bcdl_py.MatchaFrontend
MatchaConfig = bcdl_py.MatchaConfig
MatchaResult = bcdl_py.MatchaResult
TtsResult = bcdl_py.TtsResult
TextToSpeechConfig = bcdl_py.TextToSpeechConfig


def scale_silence(pcm, sample_rate: int, scale: float, min_pause_s: float = 0.2,
                  level: float = 0.01) -> np.ndarray:
    """Shorten every pause (``|x| <= level`` for at least ``min_pause_s``) to
    ``scale`` of its length — sherpa-onnx's silence_scale. float32 PCM in and out."""
    return bcdl_py.scale_silence(np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1),
                                 sample_rate, scale, min_pause_s, level)


class ParaformerAsr:
    """Non-autoregressive speech recognition: one 16 kHz utterance in, text out.

    Three compiled stages (encoder, predictor, decoder) with continuous
    integrate-and-fire on the CPU between the last two. Feed ONE utterance of at
    most :attr:`max_seconds` — longer audio is truncated and flagged on the
    result, so segment it with a VAD first. There is no resampler: the PCM must
    already be 16 kHz mono float in [-1, 1]."""

    def __init__(self, encoder: "Engine", predictor: "Engine", decoder: "Engine",
                 vocab, cmvn: "Cmvn", config: "ParaformerConfig | None" = None):
        self.encoder, self.predictor, self.decoder = encoder, predictor, decoder
        self.config = config if config is not None else ParaformerConfig()
        self._a = bcdl_py.ParaformerAsr(encoder._e, predictor._e, decoder._e, list(vocab),
                                        cmvn, self.config)

    @classmethod
    def from_files(cls, encoder: str, predictor: str, decoder: str, tokens: str,
                   cmvn: str, config: "ParaformerConfig | None" = None) -> "ParaformerAsr":
        """Build from the three ``.hbm`` paths, a token list and an ``am.mvn``."""
        return cls(Engine(encoder), Engine(predictor), Engine(decoder),
                   load_token_list(tokens), load_kaldi_cmvn(cmvn), config)

    def transcribe(self, pcm: np.ndarray, timeout_ms: int = 0) -> "AsrResult":
        """Mono 16 kHz PCM (float in [-1, 1], or int16) -> AsrResult."""
        return self._a.transcribe(_as_float_pcm(pcm), timeout_ms)

    def transcribe_features(self, feats: np.ndarray, timeout_ms: int = 0) -> "AsrResult":
        """(frames, feature_dim) LFR + CMVN features -> AsrResult."""
        return self._a.transcribe_features(np.ascontiguousarray(feats, dtype=np.float32),
                                           timeout_ms)

    def features(self, pcm: np.ndarray) -> np.ndarray:
        """Front end only: PCM (float in [-1, 1], or int16) -> (frames, feature_dim)
        normalised features."""
        return self._a.features(_as_float_pcm(pcm))

    @property
    def max_seconds(self) -> float:
        return self._a.max_seconds

    @property
    def max_frames(self) -> int:
        return self._a.max_frames

    @property
    def feature_dim(self) -> int:
        return self._a.feature_dim

    @property
    def max_tokens(self) -> int:
        return self._a.max_tokens

    @property
    def vocab_size(self) -> int:
        return self._a.vocab_size


def _as_float_pcm(pcm) -> np.ndarray:
    """float in [-1, 1] as is; int16 rescaled to it (not just cast)."""
    pcm = np.asarray(pcm)
    if pcm.dtype == np.int16:
        pcm = pcm.astype(np.float32) / 32768.0
    return np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)


class SileroVad:
    """Silero VAD v6 on the BPU: speech probability per 512-sample (32 ms)
    chunk of 16 kHz audio. Streaming: the network's state and the previous
    chunk's tail carry over between calls, so feed one stream in order and
    :meth:`reset` between streams."""

    chunk = bcdl_py.SileroVad.chunk
    sample_rate = bcdl_py.SileroVad.sample_rate

    def __init__(self, engine: "Engine | str"):
        self.engine = Engine(engine) if isinstance(engine, str) else engine
        self._v = bcdl_py.SileroVad(self.engine._e)

    def probability(self, chunk, timeout_ms: int = 0) -> float:
        """512 samples (float in [-1, 1], or int16) -> speech probability."""
        return self._v.probability(_as_float_pcm(chunk), timeout_ms)

    def probabilities(self, pcm, timeout_ms: int = 0) -> np.ndarray:
        """A whole recording from a reset -> one probability per full chunk."""
        pcm = _as_float_pcm(pcm)
        self.reset()
        n = len(pcm) // self.chunk
        return np.array([self._v.probability(pcm[i * self.chunk:(i + 1) * self.chunk], timeout_ms)
                         for i in range(n)], dtype=np.float32)

    def reset(self) -> None:
        self._v.reset()


class VadSegmenter:
    """Cuts a 16 kHz stream into utterances with a :class:`SileroVad`.

    ``feed(pcm)`` takes audio of any length and returns the :class:`VadSegment`
    s that closed during it (``start``/``end`` in samples since the last reset,
    ``pcm`` ready for :meth:`ParaformerAsr.transcribe`); ``flush()`` ends the
    stream. ``segments(pcm)`` does a whole recording at once."""

    def __init__(self, vad: "SileroVad | Engine | str", config: "VadConfig | None" = None):
        self.vad = vad if isinstance(vad, SileroVad) else SileroVad(vad)
        self.config = config if config is not None else VadConfig()
        self._s = bcdl_py.VadSegmenter(self.vad._v, self.config)

    def feed(self, pcm, timeout_ms: int = 0) -> "list[VadSegment]":
        return self._s.feed(_as_float_pcm(pcm), timeout_ms)

    def flush(self) -> "list[VadSegment]":
        return self._s.flush()

    def segments(self, pcm, timeout_ms: int = 0) -> "list[VadSegment]":
        return self._s.segments(_as_float_pcm(pcm), timeout_ms)

    def reset(self) -> None:
        self._s.reset()

    @property
    def in_speech(self) -> bool:
        return self._s.in_speech

    @property
    def last_probability(self) -> float:
        return self._s.last_probability


class KeywordSpotter:
    """Wake words on the BPU: a streaming zipformer transducer (sherpa-onnx's
    KWS model) whose encoder runs one 160 ms chunk per call, with the decoder,
    joiner and keyword search on the CPU. Keywords are token lines in
    sherpa-onnx's format (``"n ǐ h ǎo x iǎo ch ē @你好小车"``), so a new wake
    word needs no new model. Streaming: feed one stream in order."""

    def __init__(self, encoder: "Engine | str", decoder_joiner: str, tokens: str,
                 keywords: "str | None" = None, config: "KwsConfig | None" = None):
        self.engine = Engine(encoder) if isinstance(encoder, str) else encoder
        self.config = config if config is not None else KwsConfig()
        self._k = bcdl_py.KeywordSpotter(self.engine._e, decoder_joiner, tokens, self.config)
        if keywords is not None:
            if "\n" not in keywords and os.path.isfile(keywords):
                self._k.load_keywords(keywords)
            else:
                self._k.set_keywords(keywords)

    def set_keywords(self, text: str) -> None:
        """Keyword lines (``tokens [:boost] [#threshold] @phrase``); resets the stream."""
        self._k.set_keywords(text)

    def load_keywords(self, path: str) -> None:
        self._k.load_keywords(path)

    @property
    def keywords(self) -> "list[str]":
        return self._k.keywords

    def feed(self, pcm, timeout_ms: int = 0) -> "list[KwsDetection]":
        """16 kHz PCM (float in [-1, 1], or int16), any length -> what fired."""
        return self._k.feed(_as_float_pcm(pcm), timeout_ms)

    def flush(self, timeout_ms: int = 0) -> "list[KwsDetection]":
        """End of stream: pushes the last partial chunk through with silence,
        returns what fires, then resets. Call it when a recording ends."""
        return self._k.flush(timeout_ms)

    def encode(self, pcm, timeout_ms: int = 0) -> np.ndarray:
        """Encoder output ``(frames, D)`` for a whole recording, from a reset."""
        return self._k.encode(_as_float_pcm(pcm), timeout_ms)

    def reset(self) -> None:
        self._k.reset()

    def token_id(self, token: str) -> int:
        return self._k.token_id(token)

    @property
    def vocab_size(self) -> int:
        return self._k.vocab_size


class VocosVocoder:
    """Mel spectrogram -> waveform: Vocos on the BPU, inverse STFT on the CPU.

    The compiled model takes a fixed number of mel frames (:attr:`chunk_frames`);
    longer input is cut into overlapping chunks whose seams are exact. Feed the
    ``(num_mels, frames)`` log-mel an acoustic model such as Matcha-TTS emits;
    the result is float PCM at :attr:`sample_rate`, ``(frames - 1) * hop``
    samples long."""

    def __init__(self, engine: "Engine | str", config: "VocosConfig | None" = None):
        self.engine = Engine(engine) if isinstance(engine, str) else engine
        self.config = config if config is not None else VocosConfig()
        self._v = bcdl_py.VocosVocoder(self.engine._e, self.config)

    def synthesize(self, mel: np.ndarray, timeout_ms: int = 0) -> np.ndarray:
        """``(num_mels, frames)`` log-mel (a leading batch of 1 is accepted) -> float32 PCM."""
        mel = np.asarray(mel, dtype=np.float32)
        if mel.ndim == 3 and mel.shape[0] == 1:
            mel = mel[0]
        return self._v.synthesize(np.ascontiguousarray(mel), timeout_ms)

    @property
    def num_mels(self) -> int:
        return self._v.num_mels

    @property
    def chunk_frames(self) -> int:
        return self._v.chunk_frames

    @property
    def body_frames(self) -> int:
        return self._v.body_frames

    @property
    def sample_rate(self) -> int:
        return self._v.sample_rate


class MatchaAcoustic:
    """Matcha-TTS acoustic model: one sentence's token ids -> log-mel.

    Two compiled graphs (encoder with the duration predictor; decoder with three
    flow-matching steps), length regulation on the CPU between them."""

    def __init__(self, encoder: "Engine | str", decoder: "Engine | str", embedding: str,
                 config: "MatchaConfig | None" = None):
        self.encoder = Engine(encoder) if isinstance(encoder, str) else encoder
        self.decoder = Engine(decoder) if isinstance(decoder, str) else decoder
        self.config = config if config is not None else MatchaConfig()
        self._a = bcdl_py.MatchaAcoustic(self.encoder._e, self.decoder._e, embedding,
                                         self.config)

    def synthesize(self, ids, timeout_ms: int = 0) -> "MatchaResult":
        return self._a.synthesize([int(i) for i in ids], timeout_ms)

    def seed(self, seed: int) -> None:
        self._a.seed(seed)

    @property
    def max_tokens(self) -> int:
        return self._a.max_tokens

    @property
    def max_frames(self) -> int:
        return self._a.max_frames

    @property
    def num_mels(self) -> int:
        return self._a.num_mels

    @property
    def vocab_size(self) -> int:
        return self._a.vocab_size


class TextToSpeech:
    """Chinese text in, 16 kHz float PCM out — Matcha-TTS + Vocos, all on the board.

    ``TextToSpeech.from_files(encoder, decoder, embedding, vocoder, tokens, lexicon)``; then
    ``.synthesize(text).pcm``. Each sentence is synthesised on its own, the
    audio concatenated, and pauses longer than 0.2 s shortened to
    ``tts_config.silence_scale`` (0.2, as sherpa-onnx; 1 keeps them)."""

    def __init__(self, frontend: "MatchaFrontend", acoustic: "MatchaAcoustic",
                 vocoder: "VocosVocoder", tts_config: "TextToSpeechConfig | None" = None):
        self.frontend, self.acoustic, self.vocoder = frontend, acoustic, vocoder
        self.tts_config = tts_config if tts_config is not None else TextToSpeechConfig()
        self._t = bcdl_py.TextToSpeech(frontend, acoustic._a, vocoder._v, self.tts_config)

    @classmethod
    def from_files(cls, encoder: str, decoder: str, embedding: str, vocoder: str, tokens: str,
                   lexicon: str, config: "MatchaConfig | None" = None,
                   tts_config: "TextToSpeechConfig | None" = None) -> "TextToSpeech":
        return cls(MatchaFrontend(tokens, lexicon),
                   MatchaAcoustic(encoder, decoder, embedding, config), VocosVocoder(vocoder),
                   tts_config)

    def synthesize(self, text: str, timeout_ms: int = 0) -> "TtsResult":
        return self._t.synthesize(text, timeout_ms)

    @property
    def sample_rate(self) -> int:
        return self.vocoder.sample_rate


# --- OCR: DBNet detect / orientation cls / CTC recognize -------------------
# decode_ctc/decode_dbnet/load_char_dict are pure (no model). The Engine-bound
# TextRecognizer/TextAngleClassifier/DbTextDetector take engine._e and need an
# OCR .hbm on the board (model conversion lives in a sibling project).
RecResult = bcdl_py.RecResult
ClsDirResult = bcdl_py.ClsDirResult
TextBox = bcdl_py.TextBox
DbConfig = bcdl_py.DbConfig
load_char_dict = bcdl_py.load_char_dict
decode_ctc = bcdl_py.decode_ctc
decode_dbnet = bcdl_py.decode_dbnet
decode_cls_dir = bcdl_py.decode_cls_dir
TextRecognizer = bcdl_py.TextRecognizer
TextAngleClassifier = bcdl_py.TextAngleClassifier
DbTextDetector = bcdl_py.DbTextDetector


__all__ = [
    "runtime_info",
    "Engine",
    "Detector",
    "DetectConfig",
    "DecodeLayout",
    "Detection",
    "LetterboxInfo",
    "compute_letterbox",
    "letterbox_numpy",
    "letterbox_chw_float",
    "FaceDetection",
    "FaceDetectConfig",
    "FaceDetector",
    "decode_scrfd",
    "align_face",
    "WholeBodyEstimator",
    "WholeBodyConfig",
    "WholeBodyCrop",
    "wholebody_preprocess",
    "decode_wholebody",
    "FeatureExtractor",
    "FeatureSet",
    "Feature",
    "FeatureMatch",
    "XfeatConfig",
    "xfeat_preprocess",
    "decode_xfeat",
    "match_features",
    "SuperResolver",
    "SuperResConfig",
    "TilePlacement",
    "plan_tiles",
    "tile_weight",
    "arcface_template",
    "similarity_transform",
    "face_letterbox",
    "Anchor",
    "AnchorDetectConfig",
    "AnchorDetector",
    "decode_yolov5_anchor",
    "embed_preprocess",
    "EmbedConfig",
    "EmbedMatch",
    "EmbeddingBank",
    "decode_embedding",
    "ImageEmbedder",
    "ReIDExtractor",
    "reid_preprocess",
    "reid_crop_preprocess",
    "ReidConfig",
    "decode",
    "nms",
    "iou",
    "YoloLtrbConfig",
    "YoloLtrbDetector",
    # media
    "ImageFormat",
    "VideoType",
    "VpImage",
    "vp_image_from_bgr",
    "vp_image_from_nv12",
    "JpegEncoder",
    "JpegDecoder",
    "VideoEncConfig",
    "VideoDecConfig",
    "VideoEncoder",
    "VideoDecoder",
    "bgr_to_nv12",
    "jpeg_encode",
    "jpeg_save",
    "jpeg_decode",
    "GdcLetterbox",
    "GdcRemap",
    # depth
    "DepthConfig",
    "DepthMap",
    "DepthEstimator",
    "decode_depth",
    "depth_colorize",
    "depth_to_gray8",
    # depth refinement (RGB-D)
    "DepthRefineConfig",
    "RefinedDepth",
    "DepthRefiner",
    "Intrinsics",
    "scale_intrinsics",
    "preprocess_refine_image",
    "preprocess_refine_depth",
    "decode_refined_depth",
    "depth_to_pointcloud",
    # segmentation
    "SegConfig",
    "SegMask",
    "Segmenter",
    "decode_seg",
    "seg_colorize",
    # stereo
    "StereoFit",
    "StereoConfig",
    "StereoResult",
    "StereoPipeline",
    "pack_stereo_input",
    "disparity_to_depth",
    "stereo_valid_mask",
    # classification
    "ClsConfig",
    "ClsResult",
    "Classifier",
    "decode_classification",
    # pose
    "Keypoint",
    "PoseDetection",
    "PoseConfig",
    "PoseEstimator",
    "decode_pose",
    # instance segmentation
    "InstanceSegConfig",
    "InstanceMask",
    "InstanceSegmenter",
    "decode_instance_seg",
    # oriented bounding box
    "RotatedBox",
    "ObbDetection",
    "ObbConfig",
    "decode_obb",
    "ObbDetector",
    "rotated_iou",
    # monocular 3D detection (SMOKE)
    "CameraIntrinsics",
    "Mono3dBox",
    "Mono3dConfig",
    "compute_mono3d_feature_xform",
    "decode_mono3d",
    "Mono3dDetector",
    # open-vocabulary label table (YOLOE prompt-free)
    "LabelMap",
    # ReID appearance embeddings (BoT-SORT primitives)
    "normalize_embedding",
    "cosine_similarity",
    # promptable segmentation (EdgeSAM / SAM mask decoder tail)
    "SamConfig",
    "SamMask",
    "SamMaskDecoder",
    "SamSession",
    "decode_sam_masks",
    # multi-object tracking
    "Track",
    "ByteTrackConfig",
    "BoostConfig",
    "TrackingReidConfig",
    "ByteTracker",
    "DetectHead",
    "PipelineConfig",
    "StageProfile",
    "TrackingPipeline",
    "AsyncDetectionPipeline",
    "AsyncVideoDetectionPipeline",
    # OCR
    "RecResult",
    "ClsDirResult",
    "TextBox",
    "DbConfig",
    "load_char_dict",
    "decode_ctc",
    "decode_dbnet",
    "decode_cls_dir",
    "TextRecognizer",
    "TextAngleClassifier",
    "DbTextDetector",
    # lidar 3-D detection (PointPillars family)
    "VoxelConfig",
    "Pillars",
    "voxelize_pillars",
    "pillar_point_features",
    "scatter_pillars",
    "Box3D",
    "Anchor3dConfig",
    "Det3dConfig",
    "generate_anchors_3d",
    "decode_det3d",
    "bev_iou",
    "nms3d",
    "LidarDetector3d",
    # industrial anomaly detection (one-class)
    "AnomalyConfig",
    "AnomalyMap",
    "decode_anomaly",
    "anomaly_mask",
    "anomaly_preprocess",
    "AnomalyDetector",
    # speech recognition (fbank front end + Paraformer)
    "FbankConfig",
    "Fbank",
    "lfr_stack",
    "Cmvn",
    "parse_kaldi_cmvn",
    "load_kaldi_cmvn",
    "CifConfig",
    "cif_integrate",
    "load_token_list",
    "argmax_tokens",
    "tokens_to_text",
    "AsrResult",
    "ParaformerConfig",
    "ParaformerAsr",
    "to_pinyin",
    "CommandMatch",
    "CommandMatcher",
    # voice activity detection (Silero VAD + streaming segmenter)
    "SileroVad",
    "VadConfig",
    "VadSegment",
    "VadSegmenter",
    # keyword spotting (wake word)
    "KwsConfig",
    "KwsDetection",
    "KeywordSpotter",
    # speech synthesis back end (iSTFT + Vocos)
    "IstftConfig",
    "Istft",
    "VocosConfig",
    "VocosVocoder",
    # speech synthesis (Matcha-TTS front end + acoustic model, whole chain)
    "MatchaFrontendConfig",
    "MatchaFrontend",
    "MatchaConfig",
    "MatchaResult",
    "MatchaAcoustic",
    "TtsResult",
    "TextToSpeech",
    "TextToSpeechConfig",
    "scale_silence",
    # dense optical flow
    "FlowConfig",
    "FlowField",
    "decode_flow",
    "flow_colorize",
    "flow_endpoint_error",
    "flow_preprocess",
    "OpticalFlowEstimator",
    # end-to-end driving (camera + lidar -> trajectory)
    "LidarBevConfig",
    "lidar_bev_histogram",
    "DriveCameraConfig",
    "stitch_drive_cameras",
    "DriveConfig",
    "DrivePose",
    "DriveAgent",
    "DriveResult",
    "DriveStatus",
    "DriveAnchorConfig",
    "DriveIoConfig",
    "drive_status_vector",
    "drive_anchor_noise",
    "decode_drive",
    "DrivePlanner",
]


# --- deprecated camelCase aliases -------------------------------------------
# Nine decoders once carried a second, camelCase name mirroring their C++
# spelling, in a package that is otherwise strictly snake_case. They covered 9 of
# ~40 comparable decode_* functions, so they read as a distinction rather than a
# convention, and every reader had to work out that the two names were one
# function. They resolve here instead of in the namespace: still importable, no
# longer part of the documented surface, and they say what to use instead.
_DEPRECATED_ALIASES = {
    "decodeDepth": "decode_depth",
    "decodeSeg": "decode_seg",
    "decodeDet3d": "decode_det3d",
    "decodeAnomaly": "decode_anomaly",
    "decodeFlow": "decode_flow",
    "decodeDrive": "decode_drive",
    "decodeRefinedDepth": "decode_refined_depth",
    "depthToPointCloud": "depth_to_pointcloud",
    "scaleIntrinsics": "scale_intrinsics",
}


def __getattr__(name):  # PEP 562
    target = _DEPRECATED_ALIASES.get(name)
    if target is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    warnings.warn(
        "bcdl.%s is deprecated; use bcdl.%s (this package is snake_case)" % (name, target),
        DeprecationWarning,
        stacklevel=2,
    )
    return globals()[target]


def __dir__():
    return sorted(list(globals()) + list(_DEPRECATED_ALIASES))
