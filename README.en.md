# BCDL — a common AI framework for the RDK BPU: vision and speech

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C++](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/python-3.9%E2%80%933.14-3776AB.svg)](pyproject.toml)
[![Platform](https://img.shields.io/badge/platform-RDK%20S100%20%2F%20S100P%20%2F%20S600%20(aarch64)-0A7BBB.svg)](#requirements)
[![Version](https://img.shields.io/badge/version-0.12.1-informational.svg)](CHANGELOG.md)

**English** | [简体中文](README.md)

> ### Build a BPU vision or speech application in minutes.
> One set of C++ and Python APIs across capture → hardware codec → preprocessing →
> BPU inference → post-processing.
> **Built on the official SDK and driver — not a replacement for them.**

```python
import bcdl, cv2

engine = bcdl.Engine("models/yolo26s_det_nashm_640x640_nv12.hbm")
pipe   = bcdl.AsyncDetectionPipeline(engine)       # input size and head read from the model

pipe.submit(cv2.imread("data/images/bus.jpg"))     # HxWx3 uint8 BGR
pipe.finish()
for d in pipe.next():
    print(d.class_id, d.score, d.x1, d.y1, d.x2, d.y2)
```

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bcdl
```

Install on the board and run — no compiler, no line of `hbDNN` / `hbUCP`, no NMS
of your own.

**Jump to:**
[Why BCDL](#why-bcdl) ·
[Relation to the official SDK](#relation-to-the-official-sdk) ·
[Architecture](#architecture) ·
[Quickstart](#quickstart) ·
[Examples](#examples) ·
[Capabilities](#capabilities) ·
[Models](#models) ·
[Benchmarks](#benchmarks) ·
[Documentation](#documentation) ·
[Build from source](#build-from-source) ·
[Tests](#tests) ·
[Community](#community)

## Gallery

Annotated outputs from the on-board benchmark suite (real models on RDK S100P).
Reproduce with `scripts/board_bench.py`; full numbers in
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

| Classification (top-k) | Detection (YOLO26 LTRB) | Detection — DFL head (YOLOv8) |
|:---:|:---:|:---:|
| <img src="benchmarks/figures/cls.jpg" width="250"> | <img src="benchmarks/figures/det.jpg" width="250"> | <img src="benchmarks/figures/det_dfl.jpg" width="250"> |
| **Oriented boxes (OBB)** | **Multi-object tracking (ByteTrack)** | **Pose (17-keypoint)** |
| <img src="benchmarks/figures/obb.jpg" width="250"> | <img src="benchmarks/figures/track.jpg" width="250"> | <img src="benchmarks/figures/pose.jpg" width="250"> |
| **Instance segmentation** | **Semantic segmentation** | **Monocular depth** |
| <img src="benchmarks/figures/seg.jpg" width="250"> | <img src="benchmarks/figures/semseg.jpg" width="250"> | <img src="benchmarks/figures/depth.jpg" width="250"> |
| **Stereo depth (LAS2)** | **OCR (3-stage PP-OCR)** | **Hardware JPEG decode (JPU)** |
| <img src="benchmarks/figures/stereo.jpg" width="250"> | <img src="benchmarks/figures/ocr.jpg" width="250"> | <img src="benchmarks/figures/decode_jpu.jpg" width="250"> |
| **Whole-body pose (133 keypoints)** | **Sparse features & matching (XFeat)** | **Super-resolution x4 (SPAN)** |
| <img src="benchmarks/figures/wholebody.jpg" width="250"> | <img src="benchmarks/figures/features.jpg" width="250"> | <img src="benchmarks/figures/superres_span.jpg" width="250"> |
| **Optical flow (NeuFlow v2)** | **Industrial anomaly detection (GLASS)** | **End-to-end driving (DiffusionDrive)** |
| <img src="benchmarks/figures/flow.jpg" width="250"> | <img src="benchmarks/figures/anomaly.jpg" width="250"> | <img src="benchmarks/figures/drive.jpg" width="250"> |

**Lidar 3-D detection (PointPillars)** — the model's own 3-D boxes projected back
onto the camera image, scored against the labels. See
[how to read it](docs/MODELS.md#reading-the-lidar-check-figure).

<img src="benchmarks/figures/lidar3d.jpg" width="780">

## Why BCDL

Between "I have a board and an `.hbm`" and "boxes on screen" sit: allocating
device memory, flushing caches at the right moments, releasing task handles,
dequantising output tensors, writing NMS / DFL / CTC, and getting the decoder's
NV12 into the model without a BGR round-trip. BCDL does all of that once, and
does it correctly.

- **✅ One-line install** — prebuilt linux-aarch64 conda packages (Python
  3.9–3.14). No toolchain on the board; `import bcdl` right after install.
- **✅ Unified API** — 22 vision tasks and a whole voice pipeline (wake word, VAD, recognition,
  synthesis) share one `Engine` + task-class model.
  Switching task doesn't switch mental model, and C++ and Python are peers.
- **✅ No hand-written memory or cache discipline** — `SysMem` lifetime, clean
  before infer and invalidate before read are the `Engine`'s job. **This is the
  most common correctness bug on the BPU**, and it presents as results that look
  almost right and simply aren't.
- **✅ Post-processing included** — per-class NMS, DFL, rotated IoU, CTC,
  proto × mask-coef… all portable CPU/NEON implementations (rewritten from CUDA
  kernels) and pinned by deterministic tests.
- **✅ Zero-copy pipelines by default** — JPU decode → GDC hardware letterbox →
  BPU infer → VPU encode, with no BGR hop and no `memcpy` in between. Compressed
  video end to end at 1080p: **441 FPS**.
- **✅ The traps are already handled** — YOLOP's anchor decode does not survive
  BPU compilation, the face detector pads bottom-right, embedding towers want a
  squashing resize rather than a letterbox… all dealt with in the library
  (see [Capabilities](#capabilities)) instead of costing you a week.
- **✅ Verifiable and reproducible** — 515 tests (356 of which touch no model at all,
  running the pure-numpy decode paths), and
  an on-board benchmark that reruns itself until the board is provably quiet.

## Relation to the official SDK

BCDL **does not replace the official SDK, it is built on it**: the BPU is driven
through the board's own driver library (`libbpu`), and the codecs and
preprocessing units through the D-Robotics hobot SDK (media codec, VPS/GDC,
`hb_vp`). Models run on **bpurt**, the BPU runtime BCDL and BLLM share, which reads the
`.hbm` itself and gives the vendor runtime's results byte for byte; the vendor's
`libdnn` stays for any file bpurt cannot run, and `BCDL_RUNTIME=dnn` selects it
for everything. The difference is the **level of abstraction**:

| | Official SDK (hbDNN / hbUCP / media codec) | BCDL |
|---|---|---|
| Shape | low-level runtime + sample programs | a reusable framework (library) |
| Interface | mostly C APIs | C++17 RAII classes + Python bindings |
| Device memory | malloc/free `hbUCPSysMem` yourself, clean/invalidate yourself | handled by `Engine` |
| Post-processing | write your own (NMS / DFL / rotated IoU / CTC…) | 22 vision tasks + the whole voice pipeline, out of the box |
| Media plumbing | per-unit APIs, move buffers yourself | one `SysMem`, zero-copy pipelines |
| Languages | C / C++ | C++ and Python as peers, NumPy in/out |
| Getting started | copy a sample, adapt per model | `conda install` + ten lines |
| Organisation | a sample per model | one interface per task |

In one line: **the official SDK makes the BPU run; BCDL turns it into an
application in minutes.**

## Architecture

```
                  your application (C++ / Python)
                              ↓
   ┌──────────────────────────────────────────────────────┐
   │  BCDL                                                 │
   │  tasks · tracks · pipeline · media · preproc · backend │
   └──────────────────────────────────────────────────────┘
                              ↓
       bpurt — the BPU runtime BCDL and BLLM share (libdnn as the fallback)
                              ↓
       D-Robotics hobot SDK (the official driver and media stack)
       libbpu · hbUCP · media codec · VPS/GDC · hb_vp
                              ↓
              BPU "Nash" · JPU · VPU · GDC
```

The whole S-series compute + media stack is unified on two hobot primitives —
which is why zero-copy is the default rather than an optimization:

- **`hbUCPSysMem`** — one shared-memory buffer (`phyAddr` + `virAddr`) used alike
  by BPU tensors, JPU/VPU codec images, and the VP preprocessing units. bpurt maps
  these buffers for the BPU where they are, so a decoded frame is a model input
  without a copy.
- **`hbUCPTaskHandle_t`** — one task/queue model; JPEG/H.264/H.265 codec and
  resize/cvtColor submit & wait through the `hbUCP` scheduler, and `bcdl::Task`
  wraps a bpurt inference the same way.

So **zero-copy across JPU → VP/GDC → BPU → VPU is the default, not an
optimization.** BCDL is a thin, RAII-clean C++ layer over that fabric plus
portable post-processing.

Repository layers:

```
python/    nanobind bindings (NumPy <-> tensors), GIL-released infer
tasks/     det · cls · pose · seg · obb · semseg · depth · mono3d · ocr · open-vocab · sam · embed
           drive · face · wholebody · features · superres · depth-refine · flow · anomaly
           e2e-drive · lidar3d
           speech: kws · vad · asr · command · tts · vocoder
tracks/    ByteTrack multi-object tracker · ReID appearance embeddings
pipeline/  sync / async detection · tracking · stereo  (JPU -> VP -> BPU -> CPU/VPU)
media/     JpegCodec (JPU) · VideoCodec H.264/H.265 (VPU)
backend/   Engine, output readers          (bpurt -> libbpu; libdnn -> hbDNN* as fallback)
preproc/   CPU letterbox + BGR->NV12 (OpenCV/OpenMP); GDC HW letterbox + dense remap (VPS); VP (hb_vp)
core/      SysMem · Task · Status · MemPool (libhbucp -> hbUCP*)
```

## Quickstart

### 1. Install (one minute)

Prebuilt **linux-aarch64** packages (Python 3.9–3.14) are published to a conda
channel, so on the board you can skip the source build entirely:

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge bcdl
python -c "import bcdl; print(bcdl.__version__)"
```

Prefer a clean, reproducible environment? Create one and pin a version:

```bash
conda create -n bcdl -c https://mirrors.ruis.ai/conda -c conda-forge \
    python=3.12 bcdl
conda activate bcdl
# or pin an exact build:   conda install ... "bcdl=0.12.1"
```

To avoid passing `-c` every time, add the channel to the env (it must sit
**above** conda-forge so the `hobot-*` packages resolve from here):

```bash
conda config --env --add channels https://mirrors.ruis.ai/conda
conda config --env --add channels conda-forge
```

Then `conda install bcdl` / `conda update bcdl` resolve against the channel
directly. Verify the install end-to-end (prints the version and the loaded
native extension path):

```bash
python -c "import bcdl, bcdl_py; print('bcdl', bcdl.__version__); print(bcdl_py.__file__)"
```

That resolves two bcdl packages — the Python bindings and the C++ library —
plus OpenCV from conda-forge. The D-Robotics hobot SDK is **not** in them: BCDL
links against the copy that ships with the board's OS image (`/usr/hobot/lib`),
so the runtime always matches the board's firmware and BPU, and one package
serves the S100, S100P and S600 alike:

| package | ships |
|---------|-------|
| **bcdl** | the `bcdl` / `bcdl_py` Python bindings (one build per Python 3.9–3.14) |
| **libbcdl** | the C++ library — `libbcdl.so`, public headers, and the `find_package(bcdl)` CMake config |
| **libopencv** / **py-opencv** | OpenCV, from conda-forge. The C++ side is what `libbcdl` links; the bindings are what the letterbox, NV12 and JPEG helpers import |

For a **C++-only** consumer, install just the library and build against it with
`find_package(bcdl)` (the hobot headers and libraries come from the board's
`/usr/include/hobot` and `/usr/hobot/lib` here too):

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge libbcdl
```

> The hobot runtime (`libdnn`, `libhbucp`, …) and the device platform libraries it
> needs (`libbpu`, `libhbmem`, …) ship with the RDK system image and must match the
> board's firmware, so they are intentionally not redistributed. Packages before
> 0.9.0 bundled an S100 build of the SDK that shadowed the board's — on an S600
> that shifted outputs or turned them into NaN. Upgrading from one removes
> `hobot-dnn` / `hobot-media` from the environment. To check which runtime was
> loaded, run `python -c "import bcdl; print(bcdl.runtime_info())"`:
> `dnn_library` should be under `/usr/hobot/lib`.

### 2. Get a model (one minute)

BCDL is a generic runtime and loads any `.hbm`. The four fastest routes:

- **models we already compiled, ready to download** — OCR, monocular depth,
  zero-shot stereo, RGB-D depth refinement, super-resolution, sparse features,
  scene classification, whole-body pose, real-time segmentation, panoptic
  driving, industrial anomaly detection, voice activity detection and speech
  synthesis — on Hugging Face at
  [`ruisv/bcdl-*`](https://huggingface.co/ruisv). **No ONNX export, no
  calibration, no `hb_compile`, no x86 conversion host**;
  `scripts/fetch_models.sh` fetches them for you. Only models whose *weights*
  are redistributable are there — the list and their licences are in
  [`docs/MODELS.md`](docs/MODELS.md#prebuilt-models-on-hugging-face).
- what the board image already ships (`/opt/hobot/model/s100/basic` — e.g. YOLOv8
  detection, DeepLabV3+);
- the prebuilt models in D-Robotics **`rdk_model_zoo`**;
- convert your own: the full recipes (export, calibration, `hb_compile` config,
  measured accuracy/latency) live in the companion
  [**bcdl-model-zoo**](https://github.com/ruisv/bcdl-model-zoo) repository.

Drop the `.hbm` under [`models/`](models/) — the examples and tests reference
models only by the repo-relative path `models/<name>.hbm`. What each model is,
where it came from, which build to take and under what licence:
[`docs/MODELS.md`](docs/MODELS.md).

### 3. Run (one minute)

The Python snippet at the top is the whole program. On the C++ side,
[`examples/`](examples/) holds standalone programs:

```bash
./build/det_demo    models/yolo26s_det_nashm_640x640_nv12.hbm data/images/bus.jpg
./build/ocr_demo    data/images/ocr.jpg          # PP-OCR det -> cls -> rec
./build/track_demo  models/yolo26s_det_nashm_640x640_nv12.hbm  # detect + ByteTrack
./build/video_det_demo  stream.h264 model.hbm    # VPU decode -> BPU detect
./build/voice_assistant                          # wake word -> VAD -> ASR -> command -> spoken reply
```

## Community

Join the **BCDL (BPU) tech chat group** to discuss RDK / BPU deployment and using
this project.

<img src="https://ruisv.oss-cn-beijing.aliyuncs.com/public/rdk/images/bllm-qrcode.jpg" alt="BCDL chat group QR" width="240">

> WeChat group QR codes expire; the image above is refreshed in place at the same
> link. If scanning still fails, open an [Issue](../../issues) — you're also
> welcome to just discuss there.

Want large language models on the same board? The sister project
[**BLLM**](https://github.com/ruisv/bllm) is an on-board LLM / VLM runtime for the
BPU built with the same design taste — the two share the BPU and can be scheduled
against each other.

If BCDL saved you time, a **Star** is genuinely useful to us — it is how we
judge which directions are worth continuing, and it helps other RDK developers
find the project. Questions and requests are just as welcome as issues.

## Examples

Everything under [`examples/`](examples/) is a standalone runnable program:

**Vision tasks**

| example | what it does |
|---|---|
| [`det_demo.cc`](examples/det_demo.cc) | object detection, boxes drawn to an image |
| [`ocr_demo.cc`](examples/ocr_demo.cc) | 3-stage OCR: detect → angle classify → recognize |
| [`depth_demo.cc`](examples/depth_demo.cc) | monocular depth |
| [`stereo_demo.cc`](examples/stereo_demo.cc) | stereo disparity / depth |
| [`depth_refine_demo.cc`](examples/depth_refine_demo.cc) | RGB-D depth refinement: hole-filling + point cloud |
| [`embed_demo.cc`](examples/embed_demo.cc) | image embeddings (retrieval / zero-shot classification) |
| [`track_demo.cc`](examples/track_demo.cc) | detection + ByteTrack multi-object tracking |

**Video and streaming**

| example | what it does |
|---|---|
| [`video_det_demo.py`](examples/video_det_demo.py) | video file end to end: VPU decode → BPU detect → draw → VPU encode → mp4 |
| [`video_det_demo_async.cc`](examples/video_det_demo_async.cc) | the same path, async, in C++ |
| [`rtsp_det_demo.py`](examples/rtsp_det_demo.py) | **live RTSP detection**, pure hardware decode (~233 FPS at 1080p H.264) |
| [`video_decode.cc`](examples/video_decode.cc) · [`video_roundtrip.cc`](examples/video_roundtrip.cc) | H.264/H.265 decode / codec round-trip |
| [`jpeg_roundtrip.cc`](examples/jpeg_roundtrip.cc) | hardware JPEG encode/decode (JPU) |

**Speech**

| Example | What it does |
|---|---|
| [`voice_assistant.py`](examples/voice_assistant.py) · [`voice_assistant.cc`](examples/voice_assistant.cc) | **A voice-controlled robot**: wake word → VAD → recognition → command → spoken reply, every network on the BPU. With no argument it first synthesises a demo session, so it runs without a microphone |

**Performance and probes**

| example | what it does |
|---|---|
| [`pipeline_bench.cc`](examples/pipeline_bench.cc) · [`async_bench.cc`](examples/async_bench.cc) | sync / async pipeline throughput |
| [`gdc_letterbox_bench.cc`](examples/gdc_letterbox_bench.cc) | GDC hardware letterbox vs CPU |
| [`mempool_demo.cc`](examples/mempool_demo.cc) · [`vp_probe.cc`](examples/vp_probe.cc) | device memory pool / VP unit probes |

The minimal Python usage for every task is in [`docs/API.md`](docs/API.md); for speech,
start at the [voice pipeline overview](docs/API.md#voice-pipeline).

## Capabilities

Every task is available at **two levels**: a high-level task class (give it an
`Engine` + config, get results in one call), or a pure `decode_*` function that
takes float32 NumPy arrays — **no Engine, no board, no model needed**.

- **Backend** — `Engine` over bpurt, the BPU runtime BCDL and BLLM share (`libdnn` for files it
  cannot run, or with `BCDL_RUNTIME=dnn`; same bytes either way); automatic cache
  discipline (clean before infer, invalidate before read); decoded frames bound in
  place (`bind_nv12`); zero-copy / dequantising output readers.
- **Tasks** (CPU/NEON post-process):
  - **Detection** — anchor-free LTRB multi-scale + DFL heads (YOLO26 / YOLOv8 /
    v5 / v11), per-class NMS.
  - **Classification, Pose** (17-keypoint), **Instance segmentation** (proto ×
    mask-coef), **Oriented boxes** (OBB, rotated-IoU NMS), **Semantic
    segmentation**, **Monocular depth**, **Stereo depth** (two-image disparity),
    **Monocular 3D detection** (SMOKE — 3D box + orientation from a single image).
  - **RGB-D depth refinement** — **LingBot-Depth**: feed an existing noisy, holey
    sensor depth map (stereo or ToF) together with the aligned RGB frame, get
    back hole-filled metric depth plus a per-pixel trust mask, ready to unproject
    into a point cloud. It refines rather than estimates, so it complements the
    two depth heads above.
  - **OCR** — full 3-stage pipeline: DBNet detect → PP-LCNet direction classifier
    (0°/180°) → CRNN/CTC recognize. **Defaults to PP-OCRv6** with an all-int16
    recogniser build (on the S100P it roughly halves the character error of the
    compiler's default mixed-precision int8 build *and* is ~2× faster); PP-OCRv5
    is kept as a fallback.
  - **Open-vocabulary detection / segmentation** — **YOLOE** (prompt-free: the
    vocabulary is folded into the head at export, so it reuses the LTRB / DFL
    decode and a `LabelMap` names the classes — a new vocabulary is a re-export,
    not a retrain).
  - **Promptable segmentation** — **EdgeSAM** interactive segmentation (point / box
    prompts; RepViT image encoder → cached embedding → prompt decoder two-stage,
    `SamSession`).
  - **Panoptic driving perception** — YOLOP emits three heads from one
    inference: vehicle detection (anchor-based `AnchorDetector`) plus drivable
    area and lane lines (both through `Segmenter`). Note that the published ONNX
    bakes the anchor decode into the graph via ScatterND, and **that decode does
    not survive BPU compilation** — the objectness/class columns are never
    written, giving zero detections at any threshold — so the graph is cut before
    it and `decodeYoloV5Anchor` runs the arithmetic on the CPU.
  - **Image embeddings** — `ImageEmbedder` + `EmbeddingBank` (retrieval and
    zero-shot classification: pooled read-out + L2 normalize + cosine top-k).
    Note that an embedding `.hbm` commonly packs several submodels (a pooled
    whole-image vector and a per-patch feature grid) — pick the pooled one with
    `Engine::modelNames`; preprocessing is a **squashing resize, not a
    letterbox** (these towers never saw padding bars).
  - **Face** — SCRFD detection (5 keypoints, 0.35 px against the float keypoints)
    plus closed-form Umeyama alignment `alignFace` to the 112×112 template;
    recognition needs no new task — run the aligned crop through `ImageEmbedder`
    and compare with `EmbeddingBank`. Note this detector **places the image
    top-left and pads bottom-right** (`face_letterbox` returns zero padding); a
    centred letterbox shifts every box and keypoint.
  - **Whole-body pose (133 keypoints)** — ViTPose, **top-down**: unlike the pose
    head above it runs once per **person** crop, so it needs a detector in front
    and its cost grows with the crowd; in exchange you get feet, a 68-point face
    and both hands. 1.68 ms/person.
  - **Sparse features & matching** — XFeat: repeatable keypoints + L2-normalized
    64-D descriptors, with mutual-nearest-neighbour matching (`matchFeatures`).
    Only the convolutional trunk is on the BPU (~1.0 ms, 3.1 MB); the input
    InstanceNorm and the softmax / NMS / top-k / sparse sampling stay on the CPU,
    so the graph carries no dynamic control flow.
  - **Super-resolution** — tiled ×4 upscaling (`SuperResolver`, overlapped
    cross-faded stitching). **Two models, two strengths**: SPAN is
    fidelity-oriented — more accurate on clean input and 6× smaller; Compact is
    perceptual, trained on real degradations, and stronger on blurry/compressed
    input. Choose by input domain; neither supersedes the other.
  - **Multi-object tracking** — ByteTrack (Kalman + two-stage association); ReID
    appearance embeddings with L2-normalize + cosine similarity (BoT-SORT
    association primitives), BoostTrack++ and camera-motion compensation.
  - **Optical flow** — NeuFlow v2: a dense displacement field, Middlebury-wheel
    colourisation and an EPE metric. **Shipped at int16 on purpose**: int8
    degrades into a flat ~1.9 px noise floor, so fast pixels look fine and slow
    ones are pure noise — while the compiler reports 0.9954 output cosine for it.
    A head that regresses a physical quantity has to be scored in that
    quantity's units. 19.3 ms on the BPU.
  - **Industrial anomaly detection** — GLASS one-class detection: trained on one
    product's **normal** images only, out comes a per-pixel anomaly map. The
    image score is the **maximum, not the mean** — a part is as bad as its worst
    patch. The backbone is a frozen ImageNet WideResNet-50 and only two small
    heads are trained per product, so the shipped model is an **example** and the
    threshold is a line-side decision. Image and pixel AUROC both 0.9905 on
    MVTec-AD bottle, matching float.
  - **End-to-end driving** — DiffusionDrive: a stitched three-camera strip, a
    lidar BEV histogram and ego state in; a 4-second planned trajectory, 30 agents
    and a 7-class BEV semantic map out. The first model here whose **inputs are
    quantized too** (four int16 tensors with per-tensor scales — feed them float
    bytes and it runs happily on noise). Trajectory cosine 0.9994 against FP32
    over 120 real frames.
  - **Lidar 3-D detection** — PointPillars: a sweep in, oriented 3-D boxes out.
    The chain is deliberately separate pieces (voxelize → VFE → scatter →
    backbone+head → decode + BEV NMS) because their costs differ wildly. The
    anchor decode runs on the CPU: the published graph bakes it in with
    `ScatterND`, which **compiles without an error into a model whose outputs are
    never written**.
  - Detection heads take both **PTQ (NV12 two-plane) and QAT-exported float-input**
    models (`detect_float` / `letterbox_chw_float`).
- **Speech** (every network on the BPU; the whole chain in [`voice_assistant.py`](examples/voice_assistant.py)):
  - **Wake words** — sherpa-onnx's open-vocabulary zipformer KWS (zh-en, 3M):
    the encoder on the BPU every 160 ms, decoding and keyword search on the
    CPU, step for step as sherpa-onnx; a new wake word is a line of text. Recall 97.5% / 89.1% (clean / noisy; float 96.5% / 87.1%),
    no false wake-ups in 4.4 h, 2.0 ms of BPU per 160 ms.
  - **Voice activity detection** — Silero VAD v6 (int16, BPU): one call per
    32 ms chunk, 0.39 ms; `VadSegmenter` cuts the stream into whole utterances
    for the recogniser. Frame F1 0.924 / 0.863 on noisy sessions (10 / 0 dB;
    float 0.929 / 0.870), end of speech declared a median 0.36 s after the
    speaker stops, no false speech in 24 minutes of noise. The model's STFT
    runs on the CPU: squared on the BPU, int16 loses the quiet bins.
  - **Speech recognition** — Paraformer-large (Chinese, non-autoregressive): one
    16 kHz mono utterance in, text out, in a single forward pass — three BPU
    stages with CIF on the CPU, ~36 ms per utterance on the board. The front end
    is a C++ reproduction of Kaldi fbank (LFR and CMVN included). **The official
    fixed-shape build drops the last character of many utterances at CIF**: its
    tail weight lands at the end of the padding, which masking then clears.
    `ParaformerAsr` puts it back at the true end of speech — CER on the 300
    shortest AISHELL-1 test utterances goes from 3.9% to 2.7%.
    `CommandMatcher` maps the text onto a fixed command list in pinyin,
    absorbing homophones and stray particles: on 40 commands, 84.7% exact
    becomes 96.9% matched, with no false accepts on news sentences.
  - **Speech synthesis** — Matcha-TTS zh-en + Vocos: Chinese text in, 16 kHz
    speech out, every network on the BPU, 26 ms per sentence (RTF 0.009) and
    1.73% round-trip CER against 1.61% for the float model on the CPU. The front
    end matches sherpa-onnx id for id; the fixed-length export rewrites the
    decoder's GroupNorm and attention mask, without which padding changes the
    output.
  - **Speech synthesis back end** — the Vocos vocoder (Matcha-TTS zh-en's): mel
    in, 16 kHz waveform out, int16 on the BPU with the inverse STFT on the CPU;
    7.9 ms per 3 s of audio, 0.54 dB from float over the audible spectrum.
- **Hardware preprocessing** — fixed geometric transforms on the VPS GDC engine:
  hardware letterbox and arbitrary dense remap `GdcRemap` (cv2.remap semantics, for
  stereo rectification; 2448×2048 ≈ 6.3 ms, CPU mostly idle).
- **Media** — hardware **JPEG** (JPU) and **H.264 / H.265** (VPU) encode/decode,
  plus a path that feeds an RTSP network stream straight into the hardware decoder.
- **Pipelines** — synchronous buffer-reuse `DetectionPipeline`, threaded
  `AsyncDetectionPipeline` (preproc ‖ infer overlap), `TrackingPipeline`,
  `StereoPipeline`, and a video-file / RTSP → decode → detect path.
- **Python** — nanobind bindings: NumPy in/out, every decoder + pipeline, GIL
  released around blocking infer.

## Models

Compiled BPU models (`.hbm`) are **not** committed (they are large) — place them
under [`models/`](models/), populated by
[`scripts/fetch_models.sh`](scripts/fetch_models.sh). Model conversion
(ONNX → `.hbm`, PTQ calibration) is done **offline** with the D-Robotics
**OpenExplorer** toolchain on an x86 host; the full conversion recipes — export,
calibration, `hb_compile` config and each model's measured accuracy/latency —
live in the companion [**bcdl-model-zoo**](https://github.com/ruisv/bcdl-model-zoo)
repository. Each `.hbm` is compiled for a specific BPU **march**, so use one built
for your board (the S100 / S100P share the Nash march; S600 is compiled for its
own) — the BCDL runtime itself is the same across the S-series.

**What each model is, where it came from, which build to take, and its licence:
[`docs/MODELS.md`](docs/MODELS.md).** The example/benchmark models come from
third parties, and **the weights and their compiled `.hbm` follow their own
upstream licences** — notably the Ultralytics YOLO weights are **AGPL-3.0**
(copyleft; commercial use needs their Enterprise license) and the insightface
face weights are **academic / non-commercial**. Check each before redistributing
or using commercially. BCDL's own code (this repo, Apache-2.0) is independent of
these — it's a generic runtime that can load any `.hbm`; those licences apply to
the model weights, not to BCDL.

## Benchmarks

Measured on **RDK S100P** (sw 4.0.5). `infer` is BPU inference only; `decode`
adds BCDL's post-processing; `model` is the `.hbm` size on disk. Annotated
outputs for each row are in the [Gallery](#gallery).

| task | model | input | infer ms | infer FPS | decode ms | model MB |
|------|-------|-------|----------|-----------|-----------|----------|
| cls    | yolo26n              | 224²        | 0.44  | 2251 | 0.49  | 3.9  |
| det    | yolo26n (LTRB)       | 640²        | 1.16  | 860  | 2.02  | 7.8  |
| det_dfl| yolov8 (DFL head)    | 640²        | 1.45  | 689  | 9.49  | 3.7  |
| pose   | yolo26n              | 640²        | 1.29  | 778  | 1.46  | 7.7  |
| seg    | yolo26n              | 640²        | 1.63  | 615  | 10.7  | 9.9  |
| obb    | yolo26n              | 640²        | 1.11  | 900  | 1.65  | 5.8  |
| semseg | deeplabv3plus        | 2048×1024   | 49.0  | 20   | 57.2  | 39.1 |
| semseg_rt| PIDNet-S (1/8 output)| 2048×1024  | 4.52  | 221  | 4.70  | 19.0 |
| depth  | depth-anything-v2 S  | 686×518     | 33.6  | 30   | 34.9  | 97.3 |
| stereo | las2-m (crop)        | 640×480     | 13.9  | 72   | 17.5  | 40.2 |
| ocr    | PP-OCRv5 server (det→cls→rec)| 960² / 48×320 | 20.0 | 50  | 135   | 35.3 |
| embed  | SigLIP base/16       | 224²        | 19.3  | 52   | 20.2  | 129  |
| drive  | YOLOP (det+drivable+lane)| 640²   | 2.80  | 358  | 5.44  | 12.0 |
| face⁰  | SCRFD-10G            | 640²        | 60.2  | 17   | 61.5  | 5.9  |
| wholebody| ViTPose-S (133 kpt) | 192×256     | 1.69  | 593  | 17.3¹ | 29.1 |
| features| XFeat              | 640×480     | 1.00  | 998  | 201²  | 3.2  |
| superres| Compact ×4         | 128²        | 2.04  | 491  | 27.6³ | 38.9 |
| superres| SPAN ch48 ×4       | 128²        | 1.14  | 874  | 22.5³ | 6.1  |

⁰ Face is not in the `board_bench.py` suite (it needs a face image), so this row was
  measured separately; every other row comes from one clean run. SCRFD-10G is the
  heavy tier — drop to 2.5g for speed. Recognition runs through `ImageEmbedder`
  (cosine 0.975 against float).
¹ Top-down: `infer` is **per person**, `decode` is the whole frame (2 people in that
  image) — the cost grows with the crowd.
² Includes extraction on both images **and** the matching; matching is
  O(|a|·|b|·64), and at the default 4096 points per side it is ~130 ms of that —
  `top_k` at 1024 costs 8 ms.
³ Tiled upscaling: `infer` is **one tile**, `decode` is the whole image
  (202×270 → 808×1080, 6 tiles).

### Runtimes compared

One `.hbm`, the same output bytes, inference time on three runtimes (RDK S100P, median ms, the three
runtimes alternating back to back; minimums and details in [CHANGELOG.md](CHANGELOG.md), 0.11.0, and 0.12.0 for Depth Anything V2).
"Vendor libdnn" is the vendor runtime as it ships; BCDL adds its CPU kernels to libdnn by default
(`BCDL_CPU_OPS=0` turns them off); the default runtime is bpurt.

| model | vendor libdnn | libdnn + BCDL's CPU kernels | bpurt (default) |
|---|---|---|---|
| yolo26n detect 640² | 1.14 | 1.14 | **0.98** |
| yolo26s detect 640² | 1.86 | 1.87 | **1.70** |
| XFeat 640×480 | 0.99 | 0.99 | **0.88** |
| LingBot depth refinement (int16) | 1439.6 | 894.4 | 894.4 |
| PointPillars voxel encoder | 285.7 | 21.1 | **14.2** |
| PointPillars backbone | 105.6 | 14.5 | **13.9** |
| Depth Anything V2 Small | 33.7 | 33.8 | **33.5** |
| PP-OCRv5 detection 960² | 19.8 | 19.8 | **19.6** |
| PP-OCRv5 recognition 48×320 | 4.78 | 4.78 | **2.83** |
| Paraformer encoder (int16) | 24.7 | 24.7 | **24.6** |
| Matcha decoder (int16) | 7.94 | 7.93 | **7.82** |
| Vocos (int16) | 1.29 | 1.30 | **1.20** |
| Silero VAD (int16) | 0.34 | 0.33 | **0.22** |

Models with many CPU nodes (LingBot, PointPillars) gain most from the CPU kernels; pure-BPU models save
0.1–0.2 ms a run on bpurt.

Streaming throughput on yolo26s @1280×720: synchronous **216 FPS**, async
overlap **334 FPS** (1.55×). Hardware **JPEG** decode (JPU) is **≈3.6–5.3×**
faster than `cv2`/libjpeg on the sample images and offloads the CPU (zero-copy
NV12→BPU).

Compressed video, end to end (`AsyncVideoDetectionPipeline`, yolo26n @1080p):
**441 FPS** on H.264 and **439–451 FPS** on H.265, bounded by the VPU decode. The
decoded NV12 is letterboxed straight into the model input on the GDC hardware
engine — no BGR round-trip (0.97 ms/frame, only ~0.3 ms of it CPU). Pure VPU
decode runs at 452 / 481 FPS. The input must be an **Annex-B elementary stream**;
demux an MP4 first with `ffmpeg -c:v copy -bsf:v h264_mp4toannexb` (container
only, pixels untouched).

The voice pipeline (every network on the BPU; accuracy against float is in
[Capabilities](#capabilities)):

| stage | model | per | time |
|-------|-------|-----|------|
| wake word | zipformer2 KWS zh-en 3M (int16) | 160 ms of audio | 2.0 ms of BPU; RTF 0.023 with the CPU search |
| VAD | Silero VAD v6 (int16) | 32 ms of audio | 0.39 ms |
| recognition | Paraformer-large (int16, three stages) | utterance, front end included | ~36 ms |
| synthesis | Matcha-TTS zh-en + Vocos (int16) | sentence | 26 ms (RTF 0.009) |

Reproduce on the board:

```bash
PYTHONPATH=build:python python scripts/board_bench.py --retry-until-clean 3
```

> `--retry-until-clean` checks the `det` / `depth` rows against the committed
> `results.json` and, if they drift too far, calls the board **busy with someone
> else's work**, discards the run and retries. This is not belt-and-braces — the
> same model has been measured **30× apart**. Every other signal lies: load average
> sits near the core count because of resident D-state kernel threads; a process
> check lands between two batches of someone else's job; even `hrt_model_exec` is
> dragged down the same way (22 ms on a dirty board vs 0.95 ms on a clean one).
> **The results themselves are the only reliable signal.**

## Documentation

| Document | What it covers |
|----------|----------------|
| [`docs/API.md`](docs/API.md) | **Python API reference** — every class, config, and `decode_*` function, with a usage snippet per task. ([简体中文](docs/API.zh.md)) |
| [`docs/CPP_API.md`](docs/CPP_API.md) | **C++ API reference** — the same surface in `namespace bcdl`, keyed to the headers. ([简体中文](docs/CPP_API.zh.md)) |
| [`docs/MODELS.md`](docs/MODELS.md) | **Model catalogue** — every `.hbm` the examples and benchmarks use: origin, which build to take, and licence. ([简体中文](docs/MODELS.zh.md)) |
| [`docs/GDC.md`](docs/GDC.md) | **GDC hardware geometry** — hardware letterbox and dense remap: usage and limits. ([简体中文](docs/GDC.zh.md)) |
| [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) | Full on-board benchmark numbers + the annotated check images in the [Gallery](#gallery). |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to set up, build (on the board), test, and submit changes. ([简体中文](CONTRIBUTING.zh.md)) |
| [`CHANGELOG.md`](CHANGELOG.md) | Release notes (Keep a Changelog / SemVer). ([简体中文](CHANGELOG.zh.md)) |

Public headers live in [`include/bcdl/`](include/bcdl/); runnable programs in
[`examples/`](examples/).

## Requirements

- An **RDK S100 / S100P / S600** board (RDK OS, aarch64); its system image ships the
  D-Robotics hobot SDK (`/usr/include/hobot`, `/usr/hobot/lib`: `libbpu`, `libdnn`,
  `libhbucp`, `libhbvp`). BCDL's
  source is the same across the S-series; a compiled `.hbm` is **march-specific**,
  so run a model built for your target board (see [Models](#models)).
- CMake ≥ 3.22, GCC 11, Ninja.
- **bpurt**, the BPU runtime BCDL and BLLM share, a separate shared library: building BCDL needs it
  installed where CMake finds it (`find_package(bpurt)`, e.g. in the conda env).
- OpenCV 5 (image ops; guarded by `BCDL_HAVE_OPENCV` with hand-written fallbacks).
- For the Python module: a Python env with **nanobind** (and NumPy, OpenCV).

## Build from source

Build on the board in your Python/conda env (needs the system image's hobot SDK
at `/usr/include/hobot` + `/usr/hobot/lib`, and bpurt installed in the env):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This builds the `bcdl` library, the C++ examples, and the `bcdl_py` Python module.

The CPU kernels that take almost 40% off a LingBot depth-refinement frame and make
PointPillars several times faster (`libbcdl_cpu_ops.so`, see `runtime_info()` in [docs/API.md](docs/API.md))
build only with the hobot kernel headers (`ude/`, `hbtl/`), which the board image
does not have; they are in the OpenExplorer toolchain's
`hbdk4_runtime_aarch64_unknown_linux_gnu_nash` wheel. Unpack it and configure with
`-DBCDL_HBTL_INCLUDE_DIR=<.../include>`. Without the headers everything else builds
as usual and the runtime's own kernels are used; `BCDL_CPU_OPS_LIB=<path>/libbcdl_cpu_ops.so`
in the environment points a build at a copy of the library from elsewhere.

**Install & consume from CMake** — `find_package(bcdl)` is supported:

```bash
cmake --install build --prefix /your/prefix
```
```cmake
find_package(bcdl CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE bcdl::bcdl)   # pulls in headers + hobot deps
```

**Install the Python module** — a pip-installable wheel (scikit-build-core);
build it on the board (the C++ build needs the hobot SDK):

```bash
pip install .          # or: pip wheel . -w dist/
python -c "import bcdl; print(bcdl.__version__)"
```

## Tests

With **bcdl installed** (from the conda channel above, or a pip wheel), run the
suite straight against the installed module — no `PYTHONPATH` needed:

```bash
pip install pytest          # plus the repo checked out for the test files
pytest tests/               # full suite; on-board tests skip if a model is absent
```

From a **source build**, point pytest at the in-tree module instead:

```bash
# (1) Engine-free numpy decode tests — no board / no models required:
PYTHONPATH=build:python pytest tests/test_detection.py tests/test_pose.py \
    tests/test_obb.py tests/test_instance_seg.py tests/test_depth_seg.py \
    tests/test_depth_seg_py.py tests/test_classification.py tests/test_ocr.py

# (2) On-board, real-model end-to-end — needs models/ populated; each task skips
#     cleanly if its model/image is absent:
PYTHONPATH=build:python pytest tests/
```

Two layers: the post-processing math is pinned by **deterministic NumPy tests**
through the Engine-free `decode_*` bindings (run anywhere), then the **on-board
suite** validates the full BPU/codec path on real models. Three tests skip by
default: one needs an explicit `--hbm`, two need a separate reference bundle.

> Run in one process, the suite loads several dozen models in turn. If another
> program on the board is holding BPU memory (ION) at the same time, the factory
> ION reservation can run out — it shows as `RESOURCE_EXHAUSTED` /
> `Cannot malloc bpu memory`, not as a test failure. Run the files separately,
> or raise ION to ~8 GB with the board's own
> `sudo /usr/hobot/bin/hb_switch_ion.sh balanced` (takes effect on reboot, leaves
> the system ~6 GB less RAM; `default` reverts it) and the suite runs in one go.

| group | tests | needs an `.hbm`? |
|-------|-------|--------------|
| **Decode and geometry math** — the pure-numpy path for every task family: detection, classification, pose, OBB, instance seg, semantic seg, depth, RGB-D refinement, OCR, stereo, embeddings, features, super-resolution, ReID, optical flow, anomaly, end-to-end driving, lidar 3-D; for speech the fbank / LFR / CMVN front end, CIF, command matching, the inverse STFT, the TTS text front end and pause shortening — plus calibration geometry and memory safety | **356** | no |
| **Real models, end to end** — each task's result gate on a real `.hbm` (wake word, VAD, recognition, vocoder and synthesis included), media codecs (JPU / VPU), pipelines (ByteTrack, async detection), Engine input/output stride | **159** | yes |
| **total** | **515** | |

The 356 that need no `.hbm` are deliberately the thick half: a decoder's
arithmetic can be caught without a board, while board tests are slow and depend
on which models have been downloaded.

## Contributing

Contributions are welcome — issues and pull requests alike. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) for the full guide; the essentials:

- **Develop anywhere, build & run on the board.** The hobot SDK exists only on
  RDK hardware, so the C++ library and the on-board test suite must be built and
  exercised on an S100 / S100P / S600 board. The Engine-free NumPy `decode_*` tests run
  on any host (see [Tests](#tests)).
- **Conventions** — headers `.h`, implementations `.cc`; namespace `bcdl`;
  errors via `BCDL_CHECK(...)` → `bcdl::Error`. Match the style and structure of
  the surrounding code.
- **Tests** — add or update tests for any behavior change. Pin post-processing
  math with a deterministic NumPy test through the `decode_*` bindings (runs
  anywhere) and, where a model is involved, an on-board end-to-end test that
  skips cleanly when its model is absent.
- **Commits** — keep them focused; follow the existing
  [Conventional Commits](https://www.conventionalcommits.org/) style in the log.
- **Changelog** — note user-visible changes under `[Unreleased]` in
  [`CHANGELOG.md`](CHANGELOG.md), and the same entry in the Chinese
  [`CHANGELOG.zh.md`](CHANGELOG.zh.md) in the same commit.

## Acknowledgments

- **D-Robotics** — the RDK S100 / S100P / S600 platform and the hobot SDK (`hbDNN`,
  `hbUCP`, `hb_vp`, media/codec) that BCDL is built on, and the `rdk_model_zoo`
  reference models.
- **[nanobind](https://github.com/wjakob/nanobind)** — the Python binding layer.
- **[OpenCV](https://opencv.org/)** — image ops on the preprocessing path.
- The upstream model authors whose post-processing BCDL re-implements —
  **PaddleOCR / PaddlePaddle** (PP-OCRv6 / v5, PP-LCNet), **Ultralytics** (YOLO
  family), **Depth-Anything-V2**, and **DeepLabV3+**. See [Models](#models) for
  their licenses; BCDL bundles none of these weights.
- The upstream projects the voice pipeline reproduces or ports — **k2-fsa /
  sherpa-onnx** (the zipformer wake-word model and keyword search, the Matcha-TTS
  zh-en text front end), **FunASR** (Paraformer and its Kaldi-compatible front
  end), **Silero VAD**, **Matcha-TTS** and **Vocos**; the built-in pinyin table
  is generated from **pypinyin** (MIT).

If this project helped you, consider giving it a **Star** ⭐ — thanks for reading this far.

## License

BCDL is licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE).

This covers BCDL's own source code only. The third-party model weights under
`models/` and the `.hbm` compiled from them are governed by their own upstream
licenses (see [Models](#models)) — most notably the Ultralytics YOLO weights are
AGPL-3.0, so follow their upstream terms before using or redistributing.
