# Changelog

**English** | [简体中文](CHANGELOG.zh.md)

All notable changes to BCDL are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- This file ships verbatim with the published package: there is ONE copy, and
     it is written at a publishable register. Keep it free of local filesystem
     paths, machine names, customer references, and links to documents that are
     not published alongside it. Detail that cannot meet that bar belongs in the
     roadmap/design notes, not here. -->

## [Unreleased]

## [0.12.1] — 2026-12-19

### Added
- **Voice activity detection, speech synthesis and scene classification download from Hugging
  Face.** `scripts/fetch_models.sh` takes Silero VAD (`ruisv/bcdl-silero-vad`), Matcha-TTS zh-en
  with its front-end tables (`ruisv/bcdl-matcha-tts`), Vocos (`ruisv/bcdl-vocos`) and Places365
  (`ruisv/bcdl-places365`) from there; they are the files the tests and the measurements use, byte
  for byte. `BCDL_SRC_VAD`, `BCDL_SRC_MATCHA` and `BCDL_SRC_VOCOS` still point it at a local
  rebuild. The wake-word model stays recipe-only: its licence is unresolved.

### Changed
- **Built against bpurt 0.3.** bpurt 0.3 changes its soname to `libbpurt.so.0.3`, so building BCDL
  needs `find_package(bpurt 0.3 REQUIRED)` and the conda packages take bpurt 0.3.x. Nothing else in
  the library changed; BCDL 0.12.0 packages stay on bpurt 0.2.

## [0.12.0] — 2026-12-18

### Changed
- **Monocular depth is 2.9x faster: a Depth Anything V2 Small build converted for BCDL replaces the
  vendor zoo's.** `scripts/fetch_models.sh` downloads `depth_anything_v2_vits_nashm_686x518.hbm`
  from Hugging Face (`ruisv/bcdl-depth-anything-v2`) in place of `depth_any.hbm`, and the tests, the
  benchmark row and its figure use it. Against the
  float model on 250 images that calibration does not use, its AbsRel is 0.024 and its δ1 0.994.
  The whole graph is on the BPU. The recipe is `depth_anything_v2` in bcdl-model-zoo. RDK S100P,
  inference only, min / median, the three runtimes alternating:

  | model | vendor libdnn | libdnn + BCDL's CPU ops | bpurt |
  |---|---|---|---|
  | `depth_any` (zoo) | 103.5 / 103.9 ms | 98.2 / 98.3 ms | 97.9 / 98.1 ms |
  | `depth_anything_v2_vits_nashm_686x518` | 33.5 / 33.7 ms | 33.5 / 33.8 ms | **33.4 / 33.5 ms** |

  - The input is the same: 686×518 RGB, ImageNet-normalised, NCHW float32. The output means the
    same thing, relative inverse depth (larger is nearer), but its raw values are on another
    scale. `DepthEstimator` normalises to [0, 1] by default, so code that goes through it gets the
    same range; code that reads the raw output does not.
  - The tensors are named `image` and `depth`. They were `pixel_values` and `predicted_depth`.
  - The new model has no CPU operators, so the CPU-kernel table in the API reference loses its
    Depth Anything V2 row.
- **`letterboxNv12Cpu` is 3–7x faster with `YuvRange::kStudioToFull`, its default.** The
  studio-to-full table ran on one core over the whole content window and took longer than the
  multi-threaded resize before it; it is now a NEON lookup spread over OpenCV's threads, and only
  the border is filled before the resize instead of the whole canvas. Exactly 2:1 letterboxes
  also skip `cv::resize` now (see Fixed). The output is byte for byte the same as before,
  except for the chroma of exactly 2:1 letterboxes. RDK S100P, median over OpenCV's default
  threads, synthetic frames, 0.11.0 and this version alternating:

  | source → model input | 0.11.0 | now |
  |---|---|---|
  | 1920×1080 → 640×640 | 0.619 ms | **0.209 ms** |
  | 1280×720 → 640×640 (2:1) | 0.639 ms | **0.108 ms** |
  | 640×480 → 640×640 | 0.356 ms | **0.104 ms** |
  | 1920×1080 → 960×960 (2:1) | 1.327 ms | **0.199 ms** |
  | 1920×1080 → 2048×1024 | 3.497 ms | **0.895 ms** |

  With `YuvRange::kAsIs` it is up to 42% faster at 2:1 (1920×1080 → 960×960: 0.207 → 0.121 ms)
  and 0–19% faster at other ratios, from the smaller fill.
- **The conda packages need bpurt 0.2.1.** It also runs files from toolchain 4.7.5 that put Sort
  on the CPU, which 0.2.0 left to libdnn. BCDL's own models have no such operator and run as
  before.

### Fixed
- **Exactly 2:1 letterboxes are exact.** When the source is exactly twice the content window
  (1280×720 into 640×640, 1920×1080 into 960×960), `letterboxNv12Cpu`, `letterboxCpu` and
  `packStereoInputCHW` now set each output to the mean of its 2×2 source block, rounded half up.
  That is the bilinear value at this ratio.
  - They used `cv::resize`. On the board, conda-forge's aarch64 OpenCV rounds 2- and 3-channel
    images twice at 2:1, and the result is one level high on 37.5% of random samples. That
    affected NV12 chroma (about a tenth of a photo's chroma samples) and BGR letterboxes. Y was
    not affected.
  - x86 OpenCV is exact for 3 channels, which is where model calibration usually runs. So a BGR
    letterbox on the board did not match the same letterbox there.
  - Results at these sizes change slightly. Every other ratio is unchanged byte for byte.
  - It is also faster. `letterboxCpu` from 1280×720 BGR into 640×640 now takes 0.116 ms in all,
    against 0.217 ms for the `cv::resize` call alone before.
- **The README no longer lists the speech models among the Hugging Face downloads.** They were
  never published there; build them from their bcdl-model-zoo recipes.

## [0.11.0] — 2026-12-17

### Added
- **Models run on bpurt, the BPU runtime BCDL and BLLM share, by default.** bpurt reads the `.hbm`
  itself, runs the graph's CPU operators on its own kernels and drives the BPU through
  the board's driver library (`libbpu`) alone. Its results are the vendor runtime's,
  byte for byte: every output of all 55 `.hbm` files on the test board — each graph of
  a file that packs several, NV12 inputs at five plane layouts, valid elements only —
  equals what `libdnn` with BCDL's CPU kernels gives. Inference alone, RDK S100P,
  minimum / median of back-to-back runs, the three runtimes alternating. "libdnn" is the
  vendor runtime as it ships; BCDL adds its CPU kernels to it unless `BCDL_CPU_OPS=0`:

  | model | libdnn | libdnn + BCDL's CPU kernels | bpurt |
  |---|---|---|---|
  | `yolo26n_detect` 640×640 | 1.12 / 1.14 ms | 1.11 / 1.14 ms | **0.97 / 0.98 ms** |
  | `yolo26s_det` 640×640 | 1.84 / 1.86 ms | 1.85 / 1.87 ms | **1.69 / 1.70 ms** |
  | `xfeat` 640×480 | 0.97 / 0.99 ms | 0.96 / 0.99 ms | **0.86 / 0.88 ms** |
  | `lingbot_depth_v05_int16` | 1433.8 / 1439.6 ms | 894.0 / 894.4 ms | 894.1 / 894.4 ms |
  | `pointpillars_vfe` | 284.8 / 285.7 ms | 20.8 / 21.1 ms | **14.0 / 14.2 ms** |
  | `pointpillars_backbone` | 103.7 / 105.6 ms | 13.9 / 14.5 ms | **13.7 / 13.9 ms** |
  | `depth_any` (Depth Anything V2) | 103.6 / 103.9 ms | 98.3 / 98.4 ms | **98.0 / 98.1 ms** |
  | `ppocrv5_server_det` 960×960 | 19.7 / 19.8 ms | 19.7 / 19.8 ms | **19.6 / 19.6 ms** |
  | `ppocrv5_server_rec` 48×320 | 4.68 / 4.78 ms | 4.70 / 4.78 ms | **2.80 / 2.83 ms** |
  | `paraformer_encoder_int16` | 24.7 / 24.7 ms | 24.7 / 24.7 ms | **24.5 / 24.6 ms** |
  | `matcha_zh_en_dec_t512_int16` | 7.90 / 7.94 ms | 7.90 / 7.93 ms | **7.80 / 7.82 ms** |
  | `vocos_16k_t256_int16` | 1.27 / 1.29 ms | 1.27 / 1.30 ms | **1.19 / 1.20 ms** |
  | `silero_vad_16k_int16` | 0.32 / 0.34 ms | 0.32 / 0.33 ms | **0.20 / 0.22 ms** |

  The vendor's `libdnn` stays: a file bpurt cannot run — an operator it has no kernel
  for, say — runs there, and one line on stderr says why. `BCDL_RUNTIME=dnn` runs every
  model on libdnn; `BCDL_RUNTIME=bpurt` refuses to fall back. Building BCDL needs bpurt 0.2
  (`find_package(bpurt 0.2 REQUIRED)`), installed on its own.
- **`Engine.runtime`** (`Engine::runtime()` in C++): `"bpurt"` or `"dnn"`.
  `runtime_info()` gains `bpurt_version` and `bpurt_library`, the version and the file
  of the bpurt loaded, and `bcdl_runtime`, the `BCDL_RUNTIME` setting.
  `Engine.infer(timeout_ms)` holds on bpurt too: a non-zero value bounds each BPU
  segment of the run.
- **Decoded frames go to the BPU without a copy.** `Engine::bindInput(i, mem, offset,
  strides)` makes the next `infer()` read an input from a `SysMem` where it is, and
  `bindNv12Input(engine, image)` — `Engine.bind_nv12(image)` in Python — does it for
  the two planes of an NV12 frame, a JPU- or VPU-decoded one for instance.
  `DetectionPipeline`, `AsyncDetectionPipeline` and `AsyncVideoDetectionPipeline` bind
  their letterboxed frames instead of copying them. Both runtimes; a frame freed
  before the inference reads it is kept until it has.
- **`SysMem::cached()`.**

### Changed
- **Building needs bpurt**, installed where CMake finds it (`find_package(bpurt)`).
- An input whose model declares an aligned size past its last element (a `[1]` int32
  that takes 128 bytes, say) gets a buffer of that size; `libdnn` could read past the
  old one. `inputBytes()` still reports the size of the layout.
- `bcdl::Task` can also hold a bpurt run; its constructors are no longer inline, so
  code that uses it needs rebuilding.
- `libbcdl_cpu_ops.so` is libdnn's alone; `BCDL_CPU_OPS_THREADS` also sets the cores
  bpurt gives a model's CPU operators.

### Fixed
- `pytest tests/test_engine.py --hbm model.hbm` runs: the option was never registered.

## [0.10.0] — 2026-12-15

### Added
- **CPU kernels for the operators some models leave on the CPU (`libbcdl_cpu_ops.so`),
  on by default.** A compiled graph runs the operators the BPU cannot take on the CPU,
  and the hobot runtime does that on one core: LingBot depth refinement spends 40% of a
  frame on three bilinear upsamplings, the PointPillars voxel encoder and backbone over
  90% on int16 conversions, a `ScatterND` and a `Greater`. Before it loads its first
  model, BCDL now has the runtime use its own NEON kernels for those, on two cores (four
  on a board with 12 or more). Every one reproduces the runtime's arithmetic exactly —
  every output of these graphs, and the depth maps and 3-D boxes drawn from them, are
  byte for byte what they were. Inference alone, RDK S100P:

  | model | before | after |
  |---|---|---|
  | `lingbot_depth_v05_int16` (RGB-D refinement) | 1452 ms | **895 ms** |
  | `pointpillars_vfe` (voxel encoder) | 289 ms | **21 ms** |
  | `pointpillars_backbone` | 104 ms | **14 ms** |
  | `depth_any` (Depth Anything V2) | 104 ms | **98 ms** |

  The whole PointPillars chain, sweep to boxes, goes from 459 ms to 103 ms. Any operator
  layout, type or attribute the kernels do not cover goes to the runtime's own kernel.
  Building the library takes the runtime's kernel headers (`-DBCDL_HBTL_INCLUDE_DIR`, see
  the README); without them everything else builds as before.
- **`bcdl.runtime_info()["cpu_ops"]`** (`RuntimeInfo::cpu_ops` in C++): `"on"`, or
  `"off: <why>"`. The kernels are enabled on the HBRT 4.7 hobot runtime (the RDK S100 /
  S100P / S600 images); on any other the runtime's own stay in use. `BCDL_CPU_OPS=0`
  switches them off, `BCDL_CPU_OPS_THREADS=n` sets the cores.
- **`bcdl::enableCpuOps()` in C++.** The runtime picks its kernels up once per process, at
  the first model load, so a program in which another library loads a model first calls
  this before it does; in Python, `import bcdl` has done so. A library that registers
  kernels the same way (BLLM) can be imported before or after BCDL: each adds only its own
  entry to `HB_NN_CUSTOM_LIB_PATH` and takes only its own out again after the load.
- **A model for monocular 3-D detection: `mono3d_m3_384x1280_tsplit_nashm`.**
  The SMOKE head (`Mono3dDetector`) had shipped without a catalogued model. This
  build — a SMOKE head on DINOv3 ViT-S/16 + DPT, trained on KITTI — runs the
  ViT's five prefix tokens (class + four registers) as their own residual stream.
  They reach residual values near 1800 against the patch tokens' usual under
  100, so a build that quantizes all tokens with one scale gets an int16 step
  too coarse for depth: the all-int16 build of the same network is three times
  slower and reads depth about 0.35 m short on average. On KITTI val (3769
  frames, R40, Car at IoU 0.7) the split build scores 3D 10.15 / 6.89 / 5.97
  against the int16 build's 7.82 / 5.53 / 4.71. The weights are KITTI-trained
  and not published; `fetch_models.sh` stages your own build, and
  `tests/test_mono3d_board_py.py` checks it against the labels of the staged
  KITTI frame, heading included. See `docs/MODELS.md`.
- **Chinese documentation beyond the API references.** `CHANGELOG.zh.md`,
  `docs/MODELS.zh.md`, `docs/GDC.zh.md` and `CONTRIBUTING.zh.md` translate their
  English counterparts in full, and the Chinese README links to them. The
  Chinese changelog is kept version for version with this one;
  `tests/test_changelog_zh.py` fails when a version or an entry is missing
  from either.
- **The API references cover every task the library exports.** Six task
  families had shipped without a word in `docs/API.md` or `docs/CPP_API.md`:
  face detection and alignment (SCRFD, `align_face`), image embeddings
  (`ImageEmbedder`, `EmbeddingBank`), monocular 3-D detection (SMOKE),
  promptable segmentation (EdgeSAM), open-vocabulary detection (YOLOE's
  `LabelMap`) and panoptic driving (YOLOP's `AnchorDetector`). Each now has a
  section in both languages and both references, as do `TilePlacement`,
  `jpeg_save`, `letterbox_chw_float`, the output reader and input writer, the
  GDC hardware warp, and the streaming `VideoEncoder` calls (`feed`, `receive`,
  `flush`).

### Fixed
- **`VideoDecoder.feed()` takes one access unit per call.** The Python
  reference said arbitrary byte chunks were fine; the decoder runs in
  frame-size feeding mode and needs exactly one picture's NALs per call.
  `AsyncVideoDetectionPipeline.submit()` is the call that accepts arbitrary
  Annex-B chunks.
- The C++ reference's `GdcLetterbox` example still passed the `binPath`
  argument that 0.3.0 removed.
- The version links at the foot of this file pointed at a placeholder domain;
  they now compare the real tags.

## [0.9.0] — 2026-11

### Added
- **Indoor objects with instance masks: `yoloe26m_indoor99_seg`.** YOLOE-26m
  with a fixed 99-class indoor vocabulary folded into its head — ten navigation
  landmarks (door, open door, glass door, elevator, elevator door, escalator,
  stairs, handrail, exit sign, wet floor sign) followed by furniture,
  appliances, electronics, tableware, bathroom fittings, lighting and decor. It
  decodes through the existing `InstanceSegmenter` into boxes and masks; the
  class names ship beside it as `yoloe26m_indoor99_labels.txt`. On 1952
  held-out Open Images indoor images the int8 board build scores 0.484 mAP50
  over the 25 classes with at least 20 boxes (float: 0.478). It is zero-shot,
  and `docs/MODELS.md` lists where that shows: monitors are a blind spot,
  stairs trail a supervised detector, and the navigation classes need a lower
  score threshold than 0.25.
- **Scene classification: `places365_resnet50`.** CSAIL's Places365 ResNet50,
  365 scenes with an indoor/outdoor flag, through the existing `Classifier`.
  54.5% top-1 / 84.6% top-5 on the board over the Places365 validation images
  not used for calibration (float: 54.6% / 85.0%). Feed it a resize and centre
  crop, not a letterbox — letterboxing a 4:3 frame costs 3.6 points top-1.
- `scripts/fetch_models.sh` fetches both, plus the Places365 class names and
  indoor flags from upstream; the board tests and `board_bench.py` cover both.
  Conversion recipes: `yoloe26_indoor` and `places365` in bcdl-model-zoo.
- **`runtime_info()` / `bcdl::runtimeInfo()`** — which hobot runtime the process
  actually loaded: the DNN and UCP versions, the SoC name, and the file libdnn
  was resolved from. Normally that file is under `/usr/hobot/lib`; anywhere else
  means another copy of the SDK is shadowing the board's, which is invisible from
  the results alone.

### Changed
- **The conda packages no longer bundle the hobot SDK.** `libbcdl` used to
  depend on `hobot-dnn` / `hobot-media`, which put an S100 build of the runtime
  (`libdnn`, `libhbucp`, `libhbrt4`, `libhbmem`, `libmultimedia`, …) into the
  environment, ahead of the board's own in `/usr/hobot/lib`. That runtime has to
  match the board's firmware, so on an S600 it ran against a platform it was not
  built for, and `Engine.infer()` returned outputs that were shifted or NaN. Now
  `libbcdl` links against the board's SDK — the headers are identical across the
  S-series, so one package serves the S100, S100P and S600, and survives an OS
  upgrade. Upgrading an existing environment removes `hobot-dnn` and
  `hobot-media` from it. On S100P the published 0.8.1 binary passes the full
  board suite unchanged once those two are gone.

### Fixed
- **Models whose input rows are not a multiple of 64 bytes failed on the S600.**
  `Engine` resolves a model's dynamic input strides itself, and aligned them to
  32 bytes. S100 and S100P accept that; the S600 runtime requires 64 and rejects
  the stride at infer time ("stride should be align to 64, but get 224"), so a
  224-wide classifier or a 672-wide detector could not run there at all. 640-wide
  models were unaffected, which is why it went unnoticed. Strides now align to
  64, which every S-series board accepts. On S100/S100P this changes the layout
  only for such rows (a 224-wide NV12 plane is now 256 bytes per row), and the
  outputs are bit-identical to the 32-byte layout. Code that writes an input
  buffer directly instead of through `setInput()` must take the row stride from
  `inputStride()` / `input_stride()` rather than assuming one.

## [0.8.1] — 2026-11

### Fixed
- **`JpegDecoder` failed every decode on the board's "balanced" ION layout.**
  The JPU maps its input as a fixed 10 MiB window from the start of the input
  buffer, whatever the buffer's size, and the decoder staged each JPEG in a
  buffer just big enough for it — 64 KiB, one page, for a small image. In the
  balanced layout the carveout heap is 128 MiB and, with another BPU program
  resident, nearly full, so that buffer landed 320 KiB from the end of the
  heap, its window ran into the next ION region, the JPU driver refused the
  mapping (`not in ion range`) and the decode timed out. The input buffer is
  now at least 10 MiB, so the whole window is its own; each decoder holds
  10 MiB of ION memory for its lifetime. Constructing one still costs ~5 ms.
  On that layout the whole suite now passes in one process (512 passed,
  3 skipped).

## [0.8.0] — 2026-11

### Added
- **`examples/voice_assistant.py` and `voice_assistant.cc`**: a voice-controlled
  robot end to end — wake word, VAD, recognition, command matching and a
  spoken reply, fed in 100 ms blocks as from a microphone. With no recording
  it synthesises a demo session first, so it runs on a board with no
  microphone. The API reference gains a voice-pipeline overview: audio format,
  how to make a wake word, a tuning table and the usual pitfalls.
- **Speech recognition: `ParaformerAsr`** (Chinese, non-autoregressive). One
  16 kHz mono utterance in, text out: a C++ Kaldi-compatible front end
  (`Fbank`, `lfr_stack`, `Cmvn` — `torchaudio.compliance.kaldi.fbank` to ~2e-4,
  the float32 floor, and bit-exact with FunASR's LFR), the official three-stage int16 Paraformer-large
  build on the BPU, and continuous integrate-and-fire (`cif_integrate`) on the
  CPU between predictor and decoder. ~36 ms per utterance on the S100P,
  front end included. `scripts/fetch_models.sh` downloads the build; four
  AISHELL-1 clips in `data/audio/` drive the board test.
- The CIF puts the predictor's tail weight at the **true end of speech**. The
  fixed-shape build adds it at the end of its 24 s padding, where masking the
  padding removes it, so any utterance whose last character needed the tail lost it:
  on the 300 shortest AISHELL-1 test utterances that is 3.88% CER against
  2.72% with the tail restored (float model: 1.76%).
- **Wake words: `KeywordSpotter`**. sherpa-onnx's open-vocabulary zipformer2
  KWS model (zh-en, 3M): the encoder on the BPU one 160 ms chunk per call, the
  decoder, joiner and keyword search on the CPU, step for step as sherpa-onnx's
  KeywordSpotter (in float, the same search gave sherpa-onnx's detections on
  all 87 clips checked). A wake word is a line of tokens
  (`n ǐ h ǎo x iǎo ch ē @你好小车`), not a model. Recall 97.5% / 89.1% (clean / noisy) against
  96.5% / 87.1% for float, no false wake-ups in 4.4 h of speech and noise,
  5.7% / 4.0% of confusable phrases fire (float 5.4% / 4.6%); 2.0 ms of BPU
  per 160 ms, real-time factor 0.023 all in. The
  published encoder needed four rewrites to compile (int64 mask input,
  softplus, relative-position gathers, over-padded depthwise convs); see
  MODELS.md. `FbankConfig.window` (`"povey"`) is new, for icefall models.
- **Voice activity detection: `SileroVad`** and `VadSegmenter`. Silero VAD
  v6.2.3 on the BPU, one call per 32 ms chunk, with a streaming segmenter that
  hands whole utterances to the recogniser. On 100 noisy AISHELL-1 sessions (10 / 0 dB SNR) frame F1 is
  0.924 / 0.863 against 0.929 / 0.870 for the float model, the end of speech
  is declared a median 0.36 s after the speaker stops, and 24 minutes of noise
  alone produce no speech; 0.39 ms per chunk. The model's STFT
  runs on the CPU: compiled whole, the squared spectrum spans ~5000 on the BPU,
  int16 loses the quiet bins and the probability sagged mid-sentence.
  `Engine.input_name` / `output_name` (C++ `inputName` / `outputName`) are new.
- **Voice commands: `CommandMatcher`** and `to_pinyin`. Matches recogniser
  text against a fixed command list in toneless pinyin, so homophones
  (打开灯 → 大开灯) and trailing particles (前进 → 前进了) still map to the right
  command and non-commands are rejected. On 40 commands × 9 synthetic voices it
  takes Paraformer from 84.7% / 82.8% exact (clean / 5 dB SNR) to 96.9% /
  95.6% matched, 0.6% / 1.1% wrong command, no false accepts on 600 news
  sentences; a few µs per call. The pinyin table is compiled in
  (`scripts/gen_pinyin_table.py`, from pypinyin, MIT).
- **Speech synthesis: `TextToSpeech`** — Chinese text in, 16 kHz speech out,
  every network on the BPU: `MatchaFrontend` (sherpa-onnx's lexicon front end
  for Matcha-TTS zh-en, reproduced id for id on 100 sentences, plus reading out
  digits), `MatchaAcoustic` (two int16 graphs, length regulation on the CPU) and
  `VocosVocoder`. Round-trip CER 1.73% on 60 sentences against 1.61% for the
  float model on the CPU, at RTF 0.009 (26 ms per sentence). A fixed-length
  export of stock Matcha is not the model: its GroupNorm and its additive 0/1
  attention mask both depend on how much padding there is, so the decoder's
  were rewritten to see exactly the unpadded frames (9e-5 from float). Token
  ids are looked up on the CPU because the compiler quantised a float id input
  to a range of 127. Pauses of 0.2 s or more are shortened to
  `TextToSpeechConfig.silence_scale` (0.2, as sherpa-onnx; `scale_silence` on
  its own): 225 s of audio for the 60 sentences becomes 172 s (sherpa-onnx:
  176 s), round-trip CER unchanged.
- **Speech synthesis back end: `VocosVocoder`** and `Istft`. Mel spectrogram in,
  16 kHz waveform out: Vocos (the Matcha-TTS zh-en vocoder) converted to an
  int16 BPU build with a fixed 256-frame window, the inverse STFT in C++ on the
  CPU. Longer mels are chunked with exact seams. 7.9 ms per 3 s of audio (RTF
  0.0026); 0.54 dB log-spectral distance from float over the audible cells, and
  Paraformer transcribes the output exactly. The graph is cut before `exp` and
  `cos`/`sin`: compiled as published, the quantised `cos`/`sin` take the phase
  to cosine 0.58 at int8 and 0.97–0.99 at int16. int8 is rejected too — still
  intelligible, but 5.4 dB from float, a noise floor.
- **LAS2-L stereo builds** (`las2_l_crop2_nashm.hbm`,
  `las2_l_resize2_nashm.hbm`): twice M's aggregation depth, bad-1px 14.2% →
  11.0% on the crop set, at 44 FPS against M's 72. The gain is close-range;
  see the "LAS2: M or L" section of `docs/MODELS.md`.

### Changed
- **BCDL now stands for BPU Common Deep Learning**, and the README presents it
  as a framework for vision *and* speech; the speech pieces are grouped on
  their own in the capability list.

### Fixed
- **The shipped LAS2 stereo builds clipped disparity at 131 px and 47.7 px.**
  An int16 output threshold is the largest value the calibration set produced,
  and the crop and resize builds were calibrated on scenes with no near field —
  so anything closer than that read as farther away, out of the model's
  0–192 px, with no error. The repo's own stereo pair spans 44–129 px, just
  under the crop cap, so no test noticed. The replacements,
  `las2_m_crop2_nashm.hbm` and `las2_m_resize2_nashm.hbm`, are calibrated across
  the full range (output thresholds 180–187 px). On held-out ETH3D and
  Middlebury 2021 scenes with ground truth, the worst crop scene went from
  14.7 px to 0.30–0.43 px against the float model, and resize EPE from 2.17 px
  to 0.60 px. A new test shifts the repo pair to ~175 px and fails on the old
  builds.

## [0.7.5] — 2026-08

### Fixed
- **A zero-height detection box overflowed the tracker's assignment solver.**
  A box lying entirely above the frame clamps to `y1 == y2 == 0`, and the
  Kalman state is `[cx, cy, w/h, h]` — so `h == 0` made the aspect term
  infinite and the box came back out as NaN. The shape-similarity term has no
  NaN guard, so a whole row of the assignment cost went NaN; in the Hungarian
  solver every comparison against NaN is false, the target column index stayed
  at its `-1` initialiser, and the code read `p[-1]` and wrote `used[-1]`.
  AddressSanitizer reports it as a heap-buffer-overflow from an ordinary
  `update()` call. Box sides are now clamped to a sub-pixel floor where the
  state is built, and the solver stays in bounds whatever it is handed. Beyond
  the overflow this restores association: on the same input the tracker
  recovers four tracks where the NaN cost row had collapsed it to one.

- **Ten `Engine` accessors indexed their tensor vectors without a range
  check**, beside five that did. All ten are re-exported to Python, where
  `engine.output_bytes(99)` built a bytes object over a garbage pointer and
  segfaulted the interpreter. Three task heads also passed a caller-supplied
  index through before validating it.

- **SCRFD face decoding trusted one tensor's shape for three.** The per-scale
  prediction count came from the score head, and the two regression heads were
  then indexed at four and ten floats per prediction without ever being
  measured. A model grouped per-scale rather than per-type, or with fewer than
  five landmarks, over-read the heap by up to ten times with no error. The
  monocular 3-D detector had the same shape: it fetched the regression tensor's
  shape and never used it, sizing eight channel planes from the *classification*
  tensor instead and returning plausible-looking garbage boxes.

- **Three copies of the tensor element reader had missed a bounds fix.** Depth,
  refined depth and segmentation each carried a copy-pasted `readElement`
  predating the clamp that the shared reader added, so a per-channel-quantised
  output read past the SDK's scale array. All three now call the shared
  `outputAsFloat()`, which also takes its zero-copy path for a packed F32 head.

- **A failed codec constructor leaked a VPU instance.** `hb_mm_mc_initialize`
  had already taken one when a rejected configuration threw, and a constructor
  that throws never runs its destructor — a retry loop exhausts all 32 and they
  do not come back before a reboot. The GDC paths leaked an output frame the
  same way when the copy-out threw: three of those and the next frame request
  blocks for its full timeout forever.

- **The JPU's output was copied out with no cache invalidate**, against the
  rule this project states in `core/sys_mem.h` and honours elsewhere. The
  codec-owned buffer is reallocated per call, so the same addresses return with
  the previous frame's cache lines still valid — an intermittent stale-pixel
  read on exactly the reused-decoder path that class exists to make fast.

- **The umbrella header re-exported 27 of 46 public headers.** The C++ API
  reference says including `bcdl/bcdl.h` is enough; for `TrackingPipeline`,
  `outputAsFloat`, `AnomalyDetector` and sixteen more it was not, and the
  examples had quietly worked around it by including sub-headers directly. A
  test now compares the umbrella against the install tree in both directions.

- **A truncated video chunk read one byte past the buffer.** The Annex-B
  start-code scan accepted an offset with no NAL header byte after it, which
  `finish()` then dereferenced. The async pipeline's documented three-step slot
  protocol also showed `acquireSlot()` feeding straight into
  `letterboxIntoSlot()` with no check between them, one line below the sentence
  saying `acquireSlot` returns `-1` once finished; the calls now validate.

### Changed
- **Python releases the GIL around every blocking call.** `Engine.infer` held
  it for the full inference — 116 ms for the depth model, 271 ms for the
  monocular 3-D one — as did the JPU and VPU codecs, the GDC letterbox, the
  depth refiner, and the stereo and tracking pipelines. A camera-reader or HTTP
  thread stopped dead for the duration of every frame. Measured on the board
  with a helper thread ticking every 0.5 ms across ten depth inferences
  (1046 ms): 10 ticks before, 1851 after, against 1871 if the interpreter were
  entirely free.

- **The nine camelCase decoder aliases are deprecated.** `decodeDepth`,
  `decodeSeg`, `decodeDet3d`, `decodeAnomaly`, `decodeFlow`, `decodeDrive`,
  `decodeRefinedDepth`, `depthToPointCloud` and `scaleIntrinsics` covered nine
  of roughly forty comparable `decode_*` functions in a package that is
  otherwise strictly snake_case, so they read as a distinction rather than a
  convention. They still resolve and now warn with the name to use instead;
  what goes away is the doubled surface, out of `__all__` and out of the API
  reference.

- **The hbVP preprocessing path is documented as unverified.** `letterbox()`,
  `cvtColor()` and `resizeExact()` run on the vDSP, and the vDSP is not online
  on this software release: the device node exists but the core reports OFFLINE
  even as root, and no DSP firmware is installed, so the calls throw rather
  than execute. The affine convention has therefore never been observed
  producing a frame. The header and both API references now say so and name the
  two measured alternatives — the CPU letterbox and the GDC engine.

## [0.7.4] — 2026-08

### Changed
- **The conda package declares the OpenCV Python bindings it has always used.**
  Seven documented functions — `letterbox_numpy`, `letterbox_chw_float`,
  `bgr_to_nv12`, `jpeg_encode`, `face_letterbox`, `embed_preprocess` and
  `SamSession` — import `cv2` lazily, and the package never said so. It went
  unnoticed because the OpenCV build the channel carried happened to bundle the
  Python bindings inside the C++ package, so `cv2` arrived by accident with the
  library every install needs. The channel now uses the upstream OpenCV, which
  splits the two the way conda-forge does, and `bcdl` depends on `py-opencv`
  explicitly. The extra download is the bindings alone: the C++ side was already
  being installed for `libbcdl`.

  A caller who feeds the engine tensors it prepared elsewhere never touches
  those seven functions, but the letterbox helpers are the front door of nearly
  every pipeline here, and a documented function that raises `ImportError` on a
  default install is not optional in any sense a user would recognise.

### Fixed
- **Everything 0.7.0 added was missing from `bcdl.__all__`** — all 45 names
  across the four task heads (lidar 3-D, anomaly, optical flow, end-to-end
  driving), the four wrapper classes included. The classes are plain module
  attributes, so `bcdl.AnomalyDetector` worked, every example and board test
  kept passing, and the documented snippets in `docs/API.md` ran exactly as
  written. What disagreed with the reference was `from bcdl import *` and any
  type checker reading `__all__` as the public surface of a `py.typed` package.
  Found by installing the published conda package into an empty environment and
  asking the package what it exports, rather than by calling it.

  `tests/test_python_exports.py` closes it from two directions: every
  `bcdl.Something` the API reference names must be in `__all__` (needs the
  package importable — it is what a user hits), and every public class defined
  in the wrapper must be in `__all__` (static, so the next one is caught on the
  machine it was written on rather than on a board). Same family as the 0.7.2
  fix and the 0.7.3 C++ check: the documentation named a symbol, and nothing
  asserted the package agreed.

## [0.7.3] — 2026-08

### Changed
- **The community section moved up, to just after the quickstart.** It sat below
  the test tables, which is the wrong place for it: the moment someone most wants
  a way to ask a question is right after running the three install commands —
  either it worked and they want more, or it did not and they are stuck. The
  sections it now precedes are browsing material they can come back to.

### Added
- **The C++ API reference is now checked against the headers.** `docs/CPP_API.md`
  and its Chinese twin promise a set of members and `bcdl::` types; a test reads
  the member tables and the `// pure:` lines and asserts each one is declared in
  a public header. It also asserts the two languages promise the *same* API — a
  translation that drifts tells one reader about something the other never hears
  about.

  This is the C++ half of the hole 0.7.2 closed on the Python side, and the
  quieter half: a documented-but-absent Python attribute raises at the call, while
  a documented-but-absent C++ member is only discovered by whoever tries to
  compile against it. The check runs on any machine — it reads files, no board and
  no model — and it verifies itself by breaking a copy of the doc on purpose and
  confirming it is caught, because a member-existence check that cannot fail
  proves nothing.

## [0.7.2] — 2026-08

### Fixed
- **`Engine.output_packed_bytes()` and `Engine.output_packed()` were documented
  but not there.** 0.7.1 added both to the nanobind binding and listed
  `output_packed_bytes(i)` in `docs/API.md`'s `Engine` member table, right beside
  the `input_packed_bytes(i)` that *is* forwarded — but the Python wrapper class
  never forwarded them, so following the documentation got an `AttributeError`.
  Both are now on the wrapper.

  It survived because every test reached through the private `engine._e` handle
  rather than the public class, so the binding was covered and the surface users
  actually call was not. The new test asserts that each member the API reference
  promises exists on the wrapper.

## [0.7.1] — 2026-08

Compiled models published, so a board is now the only hardware you need.

### Added
- **Prebuilt models on Hugging Face — no toolchain needed.** Nine packages under
  [`ruisv/bcdl-*`](https://huggingface.co/ruisv) carry ready-to-load `.hbm` for
  OCR (v6 and v5, **with the matching dictionary**), zero-shot stereo, RGB-D
  depth refinement, ×4 super-resolution, sparse features, whole-body pose,
  real-time segmentation and panoptic driving. `scripts/fetch_models.sh` pulls
  them automatically and falls back to a locally staged build, so a maintainer
  rebuilding a model still gets their own copy.

  Only models whose **weights** are redistributable are published — a different
  question from the upstream repository's licence, settled per model in the
  conversion recipes. The Ultralytics-derived builds (AGPL), the face models and
  PointPillars (non-commercial weights), and EdgeSAM and OSNet (unresolved) stay
  recipe-only. Four of the ten are redistributable but **non-commercial**, and
  each of those cards says so in a banner at the top rather than in a footnote.
- **The anomaly detector is published too**
  ([`ruisv/bcdl-glass-bottle`](https://huggingface.co/ruisv/bcdl-glass-bottle)),
  under CC BY-NC-SA 4.0 — MIT code and weights, but trained on MVTec AD, which
  is CC BY-NC-SA and so reaches the trained model, share-alike included. That
  restriction does not reach a real deployment: a deployed GLASS is retrained on
  your own defect-free parts, so what is encumbered is the example checkpoint.

  **The optical-flow model is not published, and the reason is worth reading**
  before assuming a permissive badge settles anything. NeuFlow v2 is Apache-2.0
  *with its weights committed in the same repository* — normally the end of the
  question — but it is trained on FlyingThings3D, whose terms are research-only
  and say nothing whatever about models trained on the data. Neither extending
  the restriction nor granting permission. Silence is not permission, so it stays
  recipe-only. Both recipes now exist in the companion model-zoo.

## [0.7.0] — 2026-08

Four new task heads — optical flow, industrial anomaly detection, end-to-end
driving and lidar 3-D detection — a lidar chain that is 46× faster on the BPU,
an output-side stride fix that had been quietly shearing one model in five, and
check figures rebuilt around what actually settles a detection.

### Changed
- **OCR decoding is 2.2× faster — 205 ms to 93 ms** — and nothing about OCR
  changed. `outputAsFloat()`'s slow path decomposed indices element by element,
  and the PP-OCRv6 recogniser's `[1,40,18710]` output is row-padded (74880-byte
  stride against 74840 valid), so it took that path. Copying whole rows instead
  costs 4 ms where it used to cost 56. Every padded output benefits: whole-body
  pose heatmaps, segmentation logits, XFeat's three heads, YOLOP's three.

### Fixed
- **`Engine.infer()` no longer shears a padded output.** Outputs are allocated in
  the device layout, which pads a dimension on 8 of the models this library
  ships against — a `[1,133,64,48]` ViTPose heatmap carries a 256-byte row
  stride against 192 valid bytes. `infer()` took the flat valid prefix of that
  buffer, which displaces row `r` by `r * pad`; the result still looked like
  data, so nothing raised. This is the mirror of the input-side stride fix in
  0.4.0, and the same class of bug: a re-compiled PointPillars stage was scored
  at cosine 0.70 against its own float reference and written off as a
  quantization failure, when the artifact was faithful to 0.9988 and the reader
  was wrong. The high-level task classes were never affected — they decode
  through the native `outputAsFloat()`, which honored the stride all along.

### Added
- **Four new task heads**, the four named in the summary above.
  - **`tasks/optical_flow.h`** — dense optical flow. The first task here that
    takes *two* images and answers a question about the pair rather than about
    either one: where did each pixel go. Everything else in this library reduces
    a frame to a description; this one keeps the frame's shape and fills it with
    motion.
  - **`tasks/anomaly.h`** — industrial anomaly detection, one-class. There is no
    class list and no training set of defects: the model is shown only *normal*
    examples of one product and reports how unlike them each patch looks. Two
    consequences a caller has to respect: the model is per-product, so the
    shipped `.hbm` is an example rather than a general-purpose detector and a
    new part means retraining; and the score is calibrated against that
    product's own normal variation, so the threshold is a per-line decision, not
    a library default.
  - **`tasks/e2e_drive.h`** — end-to-end driving, camera plus lidar to a planned
    trajectory. Unlike every other task in this library, this model does not
    report what it sees and leave the decision to you; it emits the ego
    trajectory to drive. The diffusion decoder that denoises the clustered
    trajectory anchors lives inside the compiled graph — anchors go in, one
    already-selected trajectory comes out, alongside the perception heads the
    planner was trained jointly with. Poses are the future at a fixed interval
    (the stock model: 8 poses over 4 s), not a spatial path.
  - **`tasks/lidar_det3d.h`** — lidar 3-D detection, anchor-based, PointPillars
    family. The first task here whose output is a box in *space* rather than in
    an image: centre, extent and yaw in the ego frame, in metres. The head
    predicts a residual against a fixed grid of anchors, so decoding needs the
    same anchor set the model was trained with — get it wrong and the boxes come
    out plausible, well-formed and in the wrong places. The decode runs on the
    CPU deliberately: the published head bakes it into the graph with ScatterND,
    which compiles without a single error into a model whose outputs are never
    written.

  `docs/MODELS.md` carries the measured latency and accuracy of each, and which
  of them arrive as a downloadable model rather than as a conversion recipe.
- **Check figures that can be used to judge the model, not just admire it.** The
  two bird's-eye figures are now drawn as SVG and rasterised with librsvg
  (`tests/bev_svg.py`) — real typography, vectors and CSS, with only the
  genuinely raster layers embedded as images. More importantly, the lidar figure
  changed what it shows: with a calibrated frame staged it projects the model's
  own 3-D boxes back onto the camera photograph and scores them against the
  labels — matched, false positive, missed — at KITTI's own BEV IoU thresholds,
  restricted to the camera frustum because the labels only cover what the camera
  saw. A top-down footprint cannot show that a box is half a metre too low or
  turned around; a projected cuboid shows both at a glance. No dataset is
  redistributed: `scripts/fetch_models.sh` stages four files out of your own
  KITTI checkout, and without them the figure falls back to bird's-eye only.
  `docs/MODELS.md` has a walkthrough of what every colour means and how to
  regenerate the figure on your own sensor rig.
- **`tests/kitti_frame.py`** — one calibrated frame's sweep, image, calibration
  and labels, with the projection and the camera↔lidar conventions documented at
  the lines that depend on them, plus greedy BEV-IoU matching.
- **`pillarPointFeatures()` (`preproc/lidar_voxelize.h`, Python
  `pillar_point_features`)**, and with it support for a PointPillars chain that
  is **45.9× faster on the BPU**. A VFE that takes the three raw pillar tensors
  expands them into per-point features inside its own graph and spends 290 ms on
  a 95 MFLOP MLP: `(pillars, points, 4)` is a huge pillar axis against a 4-wide
  channel axis, the worst shape a convolution engine can be handed. Re-exported
  as a 1×1 convolution over `(1, 10, P, 32)` with the max over points as a
  pooling window, the same arithmetic takes 1.62 ms, and this function does the
  expansion on the CPU in 1.13 ms. Re-exporting the backbone and head as one int8
  graph takes another 113.7 ms to 7.20 ms. End to end the chain goes from 468.8
  to 43.0 ms on the sample sweep.

  Quantization is scored against this chain's **own** float, because the
  published chain is different weights and comparing against it mixes the
  checkpoint change into the int8 cost: 18 boxes where float finds 18, matched
  centres within 0.07 m, scores 0.035 low, 93% of the anchors float scores above
  0.3 surviving. Getting there needed the head calibrated on eight real sweeps
  rather than one — a single-frame set cost 4 of 18 boxes and two π heading
  flips, and *lowering the threshold did not recover them* because the ranking
  itself degrades. These are single-sweep fidelity figures, not KITTI mAP.

  Both chains are supported and neither is selected by file name: a VFE with one
  input is taken as the convolution form, and a head whose input is the scatter
  canvas is taken to have the backbone fused in. The faster builds are **not
  distributed** — they come from a KITTI-trained checkpoint, so what ships is the
  runtime and the conversion recipe; `docs/MODELS.md` covers both chains.

  What is left is no longer compute: 8.8 ms of BPU work now sits behind ~17 ms of
  host-to-device copying, most of it the 55 MB BEV canvas.
- `Engine::outputPackedBytes()` / `Engine::copyOutput()` (C++) and
  `output_packed_bytes()` / `output_packed()` (Python): read an output as a
  contiguous row-major array of its declared shape and dtype, with the padding
  gathered out and the quantization left alone. The symmetric counterparts of
  `inputPackedBytes()` / `setInput()`.

## [0.6.0] — 2026-08

### Added
- **RGB-D depth refinement (`tasks/depth_refine.h`).** A new task head that takes
  a depth map you already have — a stereo or ToF reading, noisy and full of
  holes — plus the aligned RGB frame, and returns hole-filled metric depth with a
  per-pixel trust mask, ready to unproject into a camera-space point cloud. It
  refines rather than estimates, so it complements the monocular and stereo depth
  heads instead of replacing either. `DepthRefiner` owns its preprocessing,
  because the two graph inputs (area-resized normalized RGB, and log depth with 0
  standing for "no reading") have to match what the model was calibrated with
  exactly; `preprocessRefineImage` / `preprocessRefineDepth` /
  `decodeRefinedDepth` / `depthToPointCloud` are exposed as pure functions for
  callers who drive the engine themselves. New `examples/depth_refine_demo.cc`
  writes an input-vs-refined comparison and an optional `.xyz` point cloud.

  Two properties of the deployed graph are worth knowing. Upstream drops depth
  tokens whose patch holds no valid reading, which makes the transformer's
  sequence length depend on the data and cannot be compiled statically; the
  deployed graph keeps every token, measured at 0.06% mean absolute relative
  depth error and 0.9999 mask IoU across the reference scenes — but those scenes
  are 87–100% valid, so very sparse input depth is outside what was measured. And
  the RGB downscale is area-averaged rather than bilinear: against the reference
  implementation's antialiased resize, area costs 6.1e-4 mean absolute relative
  error where plain bilinear costs 9.1e-4.

  The shipped build is all-int16 because int8 PTQ does not survive a 24-layer
  ViT-L: it compiles cleanly and returns a depth map whose dynamic range has
  collapsed (2.9–13.8 m against the float model's 0.97–45.8 m, 233% mean
  absolute relative error, 0.53 cosine). See `docs/MODELS.md`.

  **This is the slowest model in the catalogue by an order of magnitude: 1457 ms
  per frame (0.69 FPS) on the S100P**, against 2.9% mean absolute relative error
  and 0.959 mask IoU versus the float model. Treat it as on-demand refinement of
  a keyframe, not as something to put in a video loop. The cost is the attention
  score matrix, which is quadratic in a sequence length of 1 + 2N (image and
  depth tokens are concatenated) and moves 23 GB of DDR per frame at int16 —
  the attention matmuls spend 4.3 ms computing inside a 21.9 ms slot. The token
  budget is therefore the latency lever, and its accuracy cost is mild: against a
  3600-token float reference, the shipped 1200 tokens give 1.20% mean absolute
  relative error, 768 give 1.75% at 2.4× cheaper attention, and 432 give 2.56% at
  7.5× cheaper. Quantization error already exceeds all of those.
- **YOLO26n-sem semantic segmentation (Cityscapes, 19 classes).** A second
  real-time segmentation model, and no new C++: it decodes through the existing
  `Segmenter` argmax path exactly as DeepLabV3+ and PIDNet-S do. What it adds is
  native 640×640 output, so unlike the 1024×2048 `semseg_rt` build the caller
  does not have to upsample the label map itself.

  The shipped build is int16 **and** calibrated on real Cityscapes frames, and
  both halves are load-bearing. An all-int8 build compiles cleanly and passes
  every per-tensor cosine gate (>0.95 on every layer, ≥0.98 on the output) while
  agreeing with the float model on only 61% of pixel-level class decisions —
  whole classes swap wholesale. A dense 19-way per-pixel classifier is
  decision-boundary sensitive in a way an aggregate cosine cannot see, which is
  worth remembering the next time a cosine gate says a segmentation model is
  fine. Uniform int16 recovers 85%; the rest was calibration domain rather than
  precision, and recalibrating on real Cityscapes frames instead of a
  general street-scene stand-in closes it to 96%.
- **Chinese API references.** `docs/API.zh.md` (Python) and `docs/CPP_API.zh.md`
  (C++) are full translations of the English pair, not summaries: every class,
  config field, decoder signature, gotcha and measurement carries over. Each doc
  links to its counterpart, and the READMEs point at the reference in their own
  language.

### Changed
- The API references describe OCR as PP-OCRv6 by default with v5 as the
  fallback, matching the 0.5.0 behaviour.

## [0.5.0] — 2026-07

### Changed
- **OCR now defaults to PP-OCRv6.** The detection and recognition defaults move
  from PP-OCRv5 to PP-OCRv6 medium across the demo, the tests and the fetch
  script. The change is small on purpose: the recogniser reads its CTC class
  count from the model output and loads the character set from a file, so going
  from 18385 to 18710 classes needed only a new dictionary
  (`data/ppocr_keys_v6_18710.txt`) and the model paths — nothing in the
  recognition code changed, and the preprocessing was already the
  aspect-ratio-preserving pad PP-OCRv6 expects. PP-OCRv6 ships no textline
  classifier, so the angle-classification stage keeps the v5 PP-LCNet model, and
  the v5 detection/recognition builds remain available as a fallback.
- **The default recogniser is the all-int16 build**, not the compiler's default
  mixed-precision one. On the board a uniform int16 graph is both more accurate
  (roughly half the character error) and faster (about 2×), because it carries no
  int8/int16 requantisation on its layer boundaries. A 960-wide int16 build is
  available for long text lines and is selectable through `BCDL_OCR_REC`. See
  [`docs/MODELS.md`](docs/MODELS.md); conversion recipes for every build live in
  the companion model-zoo repository.

## [0.4.0] — 2026-07

### Added
- **Appearance-aware multi-object tracking.** `ByteTracker::update()` gains an
  overload taking one ReID embedding per detection, and the first association's
  cost becomes `min(IoU distance, gated cosine distance)`. Taking the MINIMUM is
  what makes it safe: appearance can only lower a cost, so a bad embedding can
  never break a match that geometry already had — it can only rescue one that
  geometry was about to miss. Three gates keep it from inventing matches: a
  proximity gate on the RAW IoU distance (computed before score fusion, or a
  confident detection would widen its own spatial gate), a cosine gate, and a
  class gate (there is no shared appearance space across classes). The low-score
  second association stays pure IoU, since those crops are the occluded and
  blurred ones whose embeddings are worth least.

  Tracklet templates use a confidence-adaptive EMA: the smoothing factor rises
  toward 1 — no update at all — as a detection's score falls, so a half-occluded
  crop cannot poison what the target is remembered as looking like.

  An EMPTY embedding means "no appearance for this detection", which is the
  supported way to skip the ReID model on cheap crops. The single-argument
  `update()` is unchanged, bit for bit.
- **Person ReID.** New `tracks/reid.h` / `src/tracks/reid.cc`: `reidPreprocess()`
  cuts a detection box to the model's 256x128 input (a squashing resize, NOT a
  letterbox — these models are trained on squashed crops). Read-out reuses the
  embedding task. Python: `bcdl.ReIDExtractor`, `bcdl.reid_preprocess`,
  `bcdl.reid_crop_preprocess`. The Python preprocessing binds to the C++ one so
  the two paths cannot drift into feeding the model different pixels.
  **0.84 ms per crop** in a 6.6 MB model.
- **`TrackingPipeline` takes an optional ReID Engine**, so the native C++ path
  gets appearance too. Crop size is read from the model. `lastEmbedCount()`
  exposes the term that makes frame time scale with crowd size — the ReID model
  runs once per crop, so on a busy frame it, not the detector, sets the pace;
  `TrackingReidConfig` caps it.
- **BoostTrack++ additions**, each behind its own switch and all off by default
  (`BoostConfig`): soft buffered IoU, which grows both boxes in proportion to
  `1 - tracklet confidence` so a tracklet that has been coasting searches wider;
  Mahalanobis and shape-agreement terms in the association cost; and DLO/DUO
  detection-confidence boosting, which raises the scores of detections the
  tracklets vouch for BEFORE the high/low split.

  Measured per switch rather than shipped on faith. On a sequence where the
  detector performs normally, soft-BIoU and the similarity terms are small
  consistent wins (IDF1 0.510 to 0.554, with MOTA up); detection boosting is
  **situational** — there it costs 0.084 MOTA by turning detector noise into new
  tracks, but on a detection-starved sequence it is the only one of the three
  that helps at all. Which way it goes depends on whether your detector is
  limited by misses or by false positives, which is why it defaults to off.
- **Camera-motion compensation.** `ByteTracker::applyCameraMotion(affine)` warps
  every tracklet by a 2x3 transform before the next update. Position and size
  are warped, velocity is not: velocity is a property of the target in the
  world, and a one-frame camera jolt should not be read as the target
  accelerating. The transform comes from the caller because this class only ever
  sees boxes; Python takes whatever OpenCV's `estimateAffinePartial2D` returns.
  Under camera motion that pushes identity switches from 15 to 38, compensating
  recovers the static-camera result exactly, and it costs nothing when the
  camera is still.
- **A second x4 upscaler (SPAN), and it is not a replacement for the first.**
  Adding it needed no library code at all — `SuperResolver` reads scale and tile
  from the model, so a different upscaler is a path change. The two are
  complementary rather than ranked: SPAN is fidelity-oriented, wins on a clean
  downscale (32.95 dB against bicubic's 32.29 and the Compact model's 30.01),
  and is **5.8 MB at 1.13 ms/tile**; the perceptual, degradation-trained Compact
  model wins on blurred and JPEG-compressed input (28.54 vs 27.60 dB). Choose by
  what your input looks like.
- **x4 super-resolution, applied by tiling.** New `tasks/superres.{h,cc}`:
  `planTiles()`, `tileWeight()` and `SuperResolver`. Python:
  `bcdl.SuperResolver`, `bcdl.plan_tiles`, `bcdl.tile_weight`. The model
  upscales one fixed tile; an arbitrary image is cut into overlapping tiles and
  cross-faded back together. **2.04 ms per tile**; a 202x270 frame becomes
  808x1080 in 27.7 ms.

  The blend is a weighted average — each tile contributes `w * pixel` and `w` to
  two accumulators and the result is their ratio — which is what lets the image
  border need no special case: a border pixel is covered by one tile, divides by
  that tile's own weight, and comes back unchanged.

  **Pick the tile size with the `.hbm` in mind.** The compiled instruction
  stream scales with tile AREA, not with the weights: this net is 1.2 MB of int8
  weights, but compiling it for 256x256 yields a **147.9 MB** file where 128x128
  yields **37.1 MB** and 64x64 yields **11.4 MB**. Per-pixel throughput is
  identical across all three (0.126 vs 0.127 us per input pixel), so where you
  tile in software anyway a smaller model tile is nearly free — the only cost is
  that a fixed overlap is a larger share of a smaller tile. The shipped model
  uses 128.

  On what to expect from it: this is a perceptual, GAN-trained upscaler, so on a
  clean downscale it scores *below* bicubic on PSNR (20.5 vs 21.0 dB) while
  carrying visibly more detail — 0.56x of the ground truth's gradient energy
  against bicubic's 0.40x. On the degraded input it is actually meant for (blur
  plus JPEG q40) it wins on PSNR too, 28.5 vs 27.9 dB. The benchmark prints both
  numbers because either one alone is misleading.
- **Sparse local features + matching (XFeat).** New `tasks/features.{h,cc}`:
  `xfeatPreprocess()`, `decodeXfeat()`, `FeatureExtractor` and
  `matchFeatures()`. Python: `bcdl.FeatureExtractor`, `bcdl.decode_xfeat`,
  `bcdl.match_features`, `bcdl.xfeat_preprocess`. Repeatable keypoints with
  L2-normalized 64-d descriptors, for calibration, stitching, tracking and SLAM
  front-ends — the detector/descriptor half of the geometric-vision layer next
  to stereo and GDC.

  The compiled model is **3.1 MB and runs in ~1.0 ms**, because only the
  convolutional trunk is on the BPU. Everything data-dependent is deliberately
  outside it: the input's InstanceNorm (a per-image statistic, and the worst
  kind of thing to quantize) moves to preprocessing, and softmax, non-maximum
  suppression, top-k and sparse sampling live in the decode. That is what keeps
  the graph straight-line with no dynamic shapes.

  **Cost is dominated by the CPU, not the BPU**, and `XfeatConfig::top_k` is the
  knob: per 640x480 image, preprocessing 3.7 ms and inference 1.2 ms are fixed,
  the decode is 21-28 ms, and matching a pair is 130 ms at the default 4096
  features but 8.4 ms at 1024 and 2.2 ms at 512 — it grows with the product of
  the two feature counts. The decode's ~21 ms floor is the full-resolution
  heatmap scatter plus NMS over 307k pixels, which does not depend on top_k.

  Against the reference on identical inputs: keypoints 99.95% identical and
  descriptor cosine **1.000000**; on-board features reproduce 93% of the float
  ones within 2 px; and matching finds 326 pairs where the reference finds 325.
  Note one detail worth copying if you write your own decode — descriptors are
  sampled **bicubically** (the reference sampler's default) while the
  reliability map beside them is bilinear. Reading it as bilinear leaves every
  shape, count and keypoint correct and costs 0.4% of descriptor cosine, which
  looks exactly like float noise.
- **Whole-body pose — 133 keypoints (body, feet, face, hands).** New
  `tasks/wholebody.{h,cc}`: `wholeBodyPreprocess()` turns a person box into the
  model's canvas, `decodeWholeBody()` turns heatmaps back into original-image
  keypoints, and `WholeBodyEstimator` binds both to an Engine. Python:
  `bcdl.WholeBodyEstimator`, `bcdl.wholebody_preprocess`,
  `bcdl.decode_wholebody`. **1.68 ms / 589 FPS** per person in a 28 MB model.

  This is the library's first TOP-DOWN task: it runs once per person on a crop,
  so it needs a detector in front of it and its cost scales with the head count,
  unlike the bottom-up `PoseEstimator` that reads a frame once for every person.
  What you get for that is feet, a 68-point face and both hands, which a
  17-joint head does not have at all.

  Two details of the reference geometry are load-bearing and easy to get wrong:
  the model takes **RGB** (only the detector in front of it wants BGR — though
  `wholeBodyPreprocess` takes BGR like the rest of this library and flips
  internally), and the crop is **not** the usual mmpose affine — the box is
  widened, zero-padded to 3:4, and resized, making the inverse map a pure
  scale-and-translate. The sub-pixel refinement is DARK-UDP; bcdl blurs only a
  13x13 window around each peak rather than all 133 maps in full, which is the
  same arithmetic to within 2e-3 px for ~1/300 of the work.

  Against the float model on identical inputs: heatmap cosine 0.996/0.988, and
  for keypoints the float model is confident about (score >= 0.6) the error is
  2.07 px mean / 0.89 px median. The large-error tail is entirely
  low-confidence keypoints on occluded or out-of-frame limbs, where the heatmap
  is flat and float and int8 simply pick different noise peaks — the usual
  visibility threshold drops them.
- **Face detection with 5 landmarks + alignment.** New `tasks/face.{h,cc}`:
  `decodeScrfd()` (multi-scale distance regression plus landmarks),
  `similarityTransform()` (closed-form Umeyama) and `alignFace()` (warp onto the
  canonical 112x112 template), bound to Python as `bcdl.FaceDetector`,
  `bcdl.decode_scrfd`, `bcdl.align_face` and `bcdl.face_letterbox`. Against the
  float reference on the same frames: landmark error 0.35 px mean / 0.89 px max,
  box corners 0.52 px mean. 60.2 ms detection, 0.29 ms alignment.

  Recognition needs no new task — an aligned crop goes through `ImageEmbedder`
  and matching is `EmbeddingBank`. Two things to know: this detector pads
  BOTTOM-RIGHT rather than centring, so `face_letterbox()` returns a
  LetterboxInfo with zero padding (a centred one shifts every box and landmark);
  and alignment is a correctness requirement, not a refinement, because the
  recognition model only ever saw faces warped onto the template.

  Recognition is validated end-to-end on-board at **0.975 mean cosine** against
  the float reference (0.966 min), matching its separation between same-person
  and different-person pairs. It took a detour to get there: embeddings first
  came back near-orthogonal to the float model (0.015 cosine), which turned out
  to be the `setInput` stride bug fixed below rather than anything about the
  recognition backbone.
- **Panoptic driving perception — detection + drivable area + lane lines.** New
  `tasks/panoptic_drive.{h,cc}`: `decodeYoloV5Anchor()` and the Engine-bound
  `AnchorDetector`, the library's first ANCHOR-BASED decode (everything else here
  is anchor-free LTRB/DFL). One inference feeds all three heads at **2.80 ms /
  358 FPS** with 2.64 ms of CPU post-processing, in a 12 MB model. Bound to
  Python as `bcdl.AnchorDetector` / `bcdl.decode_yolov5_anchor`.

  The published export emits a ready-decoded `[1,25200,6]` tensor, which looks
  like it makes a CPU decode unnecessary. **It does not survive BPU
  compilation**: that decode is assembled from ScatterND, the compile succeeds
  with no error, and the resulting tensor never has its objectness or class
  columns written — only two of every eight floats carry data, all coordinates
  — so a detector reads zero objects at any threshold. The graph is therefore
  cut before the decode, exporting the three raw head convolutions, and the
  arithmetic runs on the CPU. That is also **10x faster**: the in-graph decode
  cost 28.33 ms on device versus 2.80 ms cut.
- Python `Detector.postprocess(lb)`, for multi-head models where one inference
  feeds several decoders — `detect()` could not express that.
- **Real-time semantic segmentation head (PIDNet-S).** Same 2048x1024 input as
  the existing deeplabv3plus head, at **4.52 ms / 221 FPS versus 49.6 ms / 20 FPS
  — 11x faster** in a 19 MB model instead of 38 MB, holding 0.9859 cosine and
  94.63% per-pixel agreement against the float reference. No new decoder: it
  runs through the existing `Segmenter` unchanged, registered as the `semseg_rt`
  task. The one difference to know about is that it emits logits at 1/8
  resolution (`[1,19,128,256]`), so the label map is 256x128 and the caller
  upsamples; set `SegConfig::channels_first = true` for it (NCHW), where
  deeplabv3plus is NHWC.
- **Image embeddings — retrieval and zero-shot classification.** New
  `tasks/embedding.{h,cc}`: `decodeEmbedding()` (read-out + L2 normalize),
  `EmbeddingBank` (cosine top-k over a table of vectors), and the Engine-bound
  `ImageEmbedder`. Python gets `bcdl.ImageEmbedder`, `bcdl.EmbeddingBank` and
  `bcdl.embed_preprocess()`, plus `examples/embed_demo.cc` (gallery retrieval).
  Measured against the model author's float implementation on identical input
  tensors: per-image cosine 0.9977–0.9995, and recall@1/@5 over a 200-image
  gallery identical to the float baseline (0.9250 / 1.0000).

  Two traps this API is shaped around. An embedding `.hbm` packs *several*
  submodels — a pooled whole-image vector and a per-patch feature grid — so bind
  the pooled one by name (`Engine::modelNames()` lists them) and check
  `ImageEmbedder::dim()`; the patch grid otherwise flattens into a very wide,
  meaningless "embedding". And `embed_preprocess()` deliberately does a
  *squashing* resize rather than a letterbox: these towers never saw padding
  bars, and there is no geometry to invert afterwards.
- **`VideoEncoder` decoupled API + H.265 encode.** `feed(frame, pts_us)` /
  `receive(timeout_ms)` / `flush()` / `feed_end_of_stream()`, bound to Python
  alongside the existing `encode()`. H.265 encoding now works and is covered by
  `tests/test_codec_py.py::test_video_encode_decoupled` (parametrized over both
  codecs); previously the encoder was only ever exercised as H.264.
- **`Engine::modelNames(path)` / `bcdl.Engine.model_names(path)`** — list every
  model packed into an `.hbm` without loading it. A `.hbm` is a *package* and may
  hold several models (the official SigLIP encoders ship a global-embedding and a
  patch-feature submodel in one file). The constructor could already select one
  by name; there was no way to discover the names.

### Changed
- **`VideoEncoder` rewritten on the `media_codec` (`hb_mm_mc_*`) streaming API**,
  replacing `hbVPVideoEncode` + an immediate `hbVPGetVideoEncOutputBuffer(task)`
  — the same "one frame in, that frame's output back from the same task" model
  that timed out on real HEVC decode, and equally wrong for an encoder whose rate
  controller may buffer a frame and emit nothing. Inputs are queued and packets
  drained independently. `encode()` keeps its signature and meaning (feed + short
  wait, may return empty).

  Validated H.264 and H.265 at 640×384 and 1920×1088, worst Y MAE 0.09–0.16 grey
  levels against the source pattern; the 1080p HEVC stream verified externally
  with `ffprobe`, keyframes matching the configured `intra_period`.

  **Callers must drain**: a packet does not necessarily come out per frame fed
  in, and on a `false` from `feed()` (input queue momentarily full — easy to hit
  at 1080p, where generating a frame is far cheaper than encoding one) the right
  response is to drain and retry, not to treat it as fatal. The tail needs
  `flush()`. `examples/video_roundtrip.cc` and `examples/video_det_demo.py` show
  the cadence; the latter previously assumed one packet per frame and so dropped
  frames under load and lost the tail.

### Fixed
- **`Engine::setInput` ignored the input's row stride.** Input buffers are sized
  from the model's stride-resolved properties, but the copy into them was a flat
  `memcpy` guarded only by `bytes > size` — so a packed array shorter than the
  device buffer went in silently. Models whose input rows are contiguous (nearly
  all of them) were unaffected; one whose rows are padded was not. ArcFace R50 is
  the case in point: 112 float columns are 448 B/row padded to a **512 B stride**,
  so every row after the first landed shifted and the model saw the same scrambled
  image no matter what was fed to it, producing near-collinear embeddings.

  `setInput` now takes either `inputPackedBytes(i)` — a contiguous row-major
  array, scattered row by row into the device layout with the pad bytes zeroed —
  or `inputBytes(i)`, data already in the device layout. **Any other size now
  throws** instead of being copied in as a short prefix. New accessors
  `inputPackedBytes()`, `inputStride()` and `inputData()` (Python:
  `input_packed_bytes`, `input_stride`, `input_buffer_bytes`) make the layout
  introspectable; anything writing an input buffer directly rather than through
  `setInput` must honor `inputStride`. `outputStride()` / `output_stride()` do
  the same for the output side, which pads as well: a `[1,133,64,48]` float
  heatmap comes back with a 256-byte row stride, so reshaping the raw output
  buffer flat shears every map. (`outputAsFloat()` and the task decoders already
  handled this — the accessor is for code reading the buffer directly.)
- **Encoder `bitstream_buf_size` clamped to the codec's 64 KiB floor.** It was
  sized as `w*h*3/2`, so a small frame (256×128 = 48 KiB) made
  `hb_mm_mc_configure` reject the entire context.
- **Two 1080p codec contexts do not fit in one process.** With an encoder alive
  (5 frame buffers) a decoder (8) never obtained buffers at 1920×1088: it
  produced no frame, its input queue filled, and `feed()` began returning false.
  This is a capacity limit, not a concurrency one — at 640×384 both fit, which
  hid it. `examples/video_roundtrip.cc` destroys the encoder before building the
  decoder; a real transcoder should size `frame_buf_count` deliberately rather
  than assume both defaults fit.
- **`scripts/fetch_models.sh` is self-healing.** Five models were missing from it
  and had never been staged onto the board either, so "re-run this to repopulate"
  was false. It now uses the board-local copy when present and otherwise pulls
  from the convert host and stages it for next time, via a `.part` temporary name
  so a truncated transfer cannot masquerade as a good model.

### Notes
- **The ReID model needs QAT; int8 PTQ is not adequate for this network.** PTQ
  compiles cleanly and returns perfectly well-formed unit vectors whose
  Market-1501 Rank-1 is 51% against the float model's 85% — three architecture
  variants, three calibration methods and a six-fold larger calibration set all
  failed the same way. QAT self-distillation against the float model's embedding
  (no identity labels and no ReID training set: the defect is function-matching,
  not identity learning) restores **84.6% Rank-1 and 0.980 board-vs-float
  cosine**. A quantized embedding tower that has genuinely collapsed still
  returns unit-length, deterministic, correctly-shaped vectors, so cosine
  against a float reference and a retrieval metric — not shape checks — are what
  catch it.

## [0.3.1] — 2026-07

Packaging fix. No library or binding changes.

### Fixed
- **`python/bcdl_py.pyi` regenerated.** The committed type stub had fallen behind
  the nanobind bindings and was missing 14 classes/enums, 8 module functions and
  `InstanceSegConfig.reg_max` — the stereo pipeline, the Mono3D head, the two GDC
  classes, and the SOTA heads (`LabelMap`, the SAM mask decoder, the ReID
  embedding helpers). `GdcLetterbox` also still advertised the `bin_path`
  argument removed in 0.3.0. Since the stub ships in the wheel and the conda
  package, the gap reached users as absent type information. Types and module
  functions now match the bindings 67/67 and 28/28.

  Regenerating needs `-DBCDL_BUILD_STUBS=ON` on a board, in a build with GDC
  enabled (the stub is produced by importing the module, so a GDC-less build
  silently drops `GdcLetterbox`/`GdcRemap`). Note that a plain rebuild will not
  refresh it: the stub target is keyed on `bcdl_py.so`, so once the `.pyi` is
  newer than the module, ninja skips it. Delete the `.pyi` to force it.

## [0.3.0] — 2026-07

Hardening of the video path, and NV12-native preprocessing. The compressed-video
pipeline is 1.8x faster and no longer detours through BGR.

### Changed (breaking)
- **`GdcLetterbox` builds its warp LUT at construction** — the `bin_path`
  argument is gone, along with the need for an offline `.bin`. The affine
  letterbox is expressed as a CUSTOM sampling grid and generated at runtime.
- **`VideoDecoder::feed()` / `decode()` take exactly one access unit.** The
  decoder now runs in `MC_FEEDING_MODE_FRAME_SIZE`; feeding arbitrary byte chunks
  is no longer supported. (`AsyncVideoDetectionPipeline::submit()` still takes
  arbitrary Annex-B bytes and does the reassembly for you.)
- **`StageProfile` gained `cvt_ms`**, which `totalMs()` now includes.

### Added
- **`AsyncDetectionPipeline::submitNv12()`** — letterboxes a decoded NV12 frame
  straight into a model-input slot, on the GDC hardware engine when present and
  on the CPU otherwise. No BGR round-trip and no copy of the frame. Split into
  `acquireSlot()` / `letterboxIntoSlot()` / `commitSlot()` for callers that must
  not hold a recycled buffer while waiting for pipeline capacity.
- **`letterboxNv12Cpu()`** — NV12→NV12 letterbox with no colour conversion; the
  fallback when GDC is unavailable. `BCDL_NO_GDC=1` forces it, for A/B.
- **`YuvRange`** (`preproc/geometry.h`) — makes the studio→full-range expansion
  explicit. Video carries studio-swing NV12 (Y in [16,235]) while models are
  calibrated on full-range pixels; the old BGR round-trip did this conversion by
  accident, as a side effect of `cv::cvtColor`.
- `StageProfile::cvt_ms` / `cvtPerFrame()` (Python: `cvt_ms`, `cvt_per_frame`).

### Fixed
- **VPU `INTERRUPT TIMEOUT` hang.** Feeding faster than dequeuing fills the
  decoder's frame buffers and the next hardware decode stalls. Every decode path
  now feeds one AU, drains every ready frame, then flushes the reorder tail.
- **Heap corruption / random `SIGSEGV`.** The decoder ran in
  `MC_FEEDING_MODE_STREAM_SIZE`, whose bitstream-ring update path corrupts the
  glibc heap from inside the codec. Single-threaded decode alone crashed 6 runs
  in 20, with no BPU in the process; `FRAME_SIZE` is clean and also faster (pure
  decode 452 vs 281 FPS) and no longer drops a frame.
- **H.265 stalled at 16 FPS and lost frames.** A blocking output dequeue holds
  the codec's internal lock, so a feed thread racing a receive thread stalls
  whenever the decoder has no frame ready. One thread now owns the codec context.
- **Deadlock under backpressure.** The caller-facing results queue was bounded,
  so a full queue blocked the infer stage, which stopped slots recycling, which
  stalled every upstream stage — while the caller, blocked inside `submit()`, was
  the only one who could drain it.
- **`~VideoDecoder` hung** when the decoder still held decoded frames:
  `hb_mm_mc_stop()` waits for the codec to empty its output port, and only the
  application can empty it. The destructor now returns every pending buffer first.
- **One `Component vdec_render isn't ready!` error line per decoded frame.** A
  dequeue that finds no frame prints it (to stdout), and a drain-to-empty cadence
  ends every access unit with such a call. `recv()` now asks
  `hb_mm_mc_get_status()` first, which is silent.
- **`AsyncVideoDetectionPipeline` dropped the last frame** at end of stream: the
  trailing buffer can hold two access units, and under `FRAME_SIZE` only the
  first of them decodes.
- **Per-frame device allocation** in the video pipeline (334 allocations per 319
  frames → 22, all warm-up).
- **`nv12ToBgrCpu()`'s two build configurations produced different pixels** — the
  OpenCV fast path expanded studio swing, the hand-written fallback did not. It
  now takes a `YuvRange` and both branches implement each range.

### Performance
- `AsyncVideoDetectionPipeline`, 1080p H.264, yolo26n: **249 → 441 FPS**
  (1385/1385 frames), decode-bound. H.265: **439–451 FPS** (300/300 frames).
- Pure VPU decode: **452 FPS** (H.264) / **481 FPS** (H.265).
- GDC hardware letterbox, 1920×1080 → 640×640: 0.97 ms/frame wall, ~0.3 ms of it
  CPU, against 4.71 ms of pure CPU for the BGR chain it replaces.

## [0.2.0] — 2026-07

### Added
- **Video object detection — `AsyncVideoDetectionPipeline`** — the whole
  compressed-video → detections path in C++: `submit(Annex-B bytes)` → internal
  AU segmentation → four overlapped stages (VPU decode ‖ NV12→BGR ‖ CPU preproc
  ‖ BPU infer+NMS) → `next()`/`next_nowait()`. A thin caller that only pumps an
  `ffmpeg -c copy` byte stream reaches the decode-bound ceiling (yolo26n 1080p
  H.264 ~240 FPS); the Python binding releases the GIL. New demos
  `examples/video_det_demo.{cc,py}`, `examples/video_det_demo_async.cc`, and the
  thin RTSP driver `examples/rtsp_det_demo.py`.
- **H.265 decode** — `VideoDecoder` rewritten on the `media_codec` (`hb_mm_mc_*`)
  streaming API with reorder support and a decoupled `feed()` / `receive()` /
  `flush()` interface (the old per-AU model timed out on HEVC). Caveat: a
  hierarchical-GOP HEVC stream (camera SVC / smart-codec) decodes its base
  temporal layer only.
- **Per-stage `StageProfile` timing** — `decode` / `preproc` / `infer` /
  `postproc` ms per frame from `DetectionPipeline` and `AsyncDetectionPipeline`
  (in the async path the slowest stage bounds throughput), plus
  `AsyncDetectionPipeline::tryNext()` (non-blocking pop) and `nv12ToBgrCpu()`
  (NV12→BGR, OpenCV SIMD + BT.601 fallback).
- **`bcdl::GdcRemap` — hardware dense remap on the VPS GDC engine** (+ Python
  binding `bcdl.GdcRemap(map_x, map_y, in_w, in_h, grid_step=16)`). An arbitrary
  FIXED warp with cv2.remap semantics (built for stereo rectification) compiled
  at construction into a GDC CUSTOM-grid warp LUT — generated **at runtime** by
  driving `libgdcbin` directly (`gdc_init`/`gdc_set_custom_points`/
  `gdc_calculate`); no offline bin file. The public `hbn_gen_gdc_cfg` cannot do
  this (it never forwards custom grid points — verified by disassembly). Key
  semantics recovered from `transform_custom` (the SDK header comments are
  wrong/misleading): `custom.w/h` are TILE counts (points = `(w+1)*(h+1)`
  nodes) and `centerx/centery` are in GRID-INDEX units (`w/2, h/2`), not input
  pixels. Measured (2448×2048 NV12, real stereo-rectify maps, S100P):
  **6.3 ms/frame wall, ~1 ms of it CPU** (copy-in 0.5 + copy-out 0.5; the
  5.3 ms GDC op leaves the CPU free) vs 14.7 ms on all 6 cores for `cv2.remap`;
  matches cv2.remap to mean 0.25 / p99 2 grey-levels over the valid map region.
  Correctness/bench suite: `tests/test_gdc_remap.py`. `GdcRemap.run` releases
  the GIL, so two instances (stereo top/bottom) overlap one camera's CPU
  conversions with the other's hardware op from Python threads (a two-camera
  stereo application measured 24.3 → 18.6 ms for both cams).
- **Open-vocabulary detection / segmentation (YOLOE)** — prompt-free YOLOE reuses
  the existing LTRB / DFL decode with a `bcdl::LabelMap` (COCO-80 by default,
  `from_file` / `from_list`); no new post-process math. Board bench + figures:
  `yoloe_det`, `yoloe_seg` (~520 / ~397 infer FPS on S100P).
- **Promptable segmentation (EdgeSAM / SAM mask-decoder tail)** — `SamConfig`,
  `SamMask`, `SamMaskDecoder`, `decode_sam_masks`, and the two-stage
  `SamSession` Python wrapper (RepViT encoder → cached embedding → point/box
  prompt decoder). `tests/test_promptable_seg.py`.
- **ReID appearance embeddings** — `normalize_embedding` (L2) + `cosine_similarity`
  BoT-SORT association primitives. `tests/test_reid.py`.
- **QAT float-input detection path** — `YoloLtrbDetector.detect_float()` and
  `letterbox_chw_float()` feed a `[1,3,H,W]` float32 (QAT-exported) model; the
  LTRB/DFL decode is identical to the NV12 PTQ path.
- **Instance-seg DFL box heads** — `InstanceSegmenter` auto-detects plain-LTRB
  (4 ch) vs DFL (`4*reg_max`, e.g. 64) box channels, so yolov8/v11/YOLOE seg
  heads decode without config; `InstanceSegConfig.reg_max` exposed for the raw
  `decode_instance_seg()` entry point.

### Changed
- **Semantic-seg argmax 73× faster** — `Segmenter::postprocess()` argmaxes over
  the channel axis directly on the F32 device buffer (byte-stride aware, OpenMP),
  instead of materializing the whole logit tensor element-by-element first.
  Full-res deeplabv3plus `[1,1024,2048,19]` decode ~660 ms → ~8.7 ms, labels
  byte-identical. No model change (the materialize fallback covers F16/quantized).
- **Docs overhaul** — reorganized README around a 12-task check-image Gallery,
  a Documentation hub, badges/TOC, a fuller private-conda install (env pin,
  channel config, smoke test), and a Quickstart. Documented platform support as
  RDK **S100 / S100P / S600** (same S-series runtime; a compiled `.hbm` is
  march-specific). `scripts/board_bench.py` now annotates the JPU check image
  with the measured cv2-vs-JPU bars and generates a ByteTrack check figure
  (`benchmarks/figures/track.jpg`).

### Added
- **Bilingual README** — Simplified Chinese as the default (`README.md`) with a
  full English translation (`README.en.md`) and a language switcher
  (`English | 简体中文`) at the top of both files.
- **Stereo** — `StereoPipeline`: two-image (left/right) F32 NCHW RGB input
  (resize **or** center-crop fit) → disparity, with optional metric depth
  (`z=fx·baseline/disp`) and a geometry validity mask (disparity range +
  left-border + optional left-right consistency). Pure `pack_stereo_input` /
  `disparity_to_depth` / `stereo_valid_mask` helpers + nanobind bindings +
  `examples/stereo_demo.cc`. Validated on LAS2-M (cosine 1.0 / EPE 0 px vs the
  reference preproc, 70 FPS @480×640).
- Packaging: `find_package(bcdl)` CMake export (`bcdlConfig.cmake` +
  `bcdlTargets.cmake`, bundled `FindHobot.cmake`), `install()` rules, and a
  generated `bcdl/version.h` (`BCDL_VERSION*` macros).
- Python: `pip install .` via scikit-build-core (`pyproject.toml`), `py.typed`
  marker, and `bcdl.__version__`.
- Docs: `CONTRIBUTING.md`, plus full Python (`docs/API.md`) and C++
  (`docs/CPP_API.md`) API references — every class, config, and decoder with a
  usage snippet per task.

### Fixed
- Docs: corrected stale benchmark numbers (semseg decode `660 → 58 ms` after the
  argmax speedup; JPU decode `2.6–3.5× → ≈3.6–5.3×`, now consistent with the
  measured table), the tracking module location (`tracks/`, not `tasks/`), and
  API-reference signature mismatches (the `Detector` wrapper has no
  `postprocess()`; the `decode_*` letterbox parameter name).

## [0.1.0] — 2026-06

First tagged release. On-board validated on RDK S100P (79 passed, 1 skipped).

### Added
- **Core** — `SysMem` / `Task` / `MemPool` (RAII over `hbUCP`), `Engine` over
  `hbDNN` with automatic cache discipline, zero-copy / dequantising output readers.
- **Tasks** — detection (LTRB multi-scale + DFL: YOLO26 / YOLOv8 / v5 / v11),
  classification, pose, instance segmentation, oriented boxes (OBB), semantic
  segmentation, monocular depth, and a 3-stage **PP-OCRv5** OCR pipeline
  (DBNet detect → PP-LCNet direction cls → CRNN/CTC recognize). Each decoder is
  also exposed as an Engine-free pure `decode_*` function.
- **Tracking** — ByteTrack multi-object tracker (Kalman + Hungarian + two-stage
  association).
- **Media** — hardware JPEG (JPU) and H.264 / H.265 (VPU) encode/decode.
- **Pipelines** — synchronous buffer-reuse `DetectionPipeline`, threaded
  `AsyncDetectionPipeline` (preproc ‖ infer overlap, GIL released in Python),
  `TrackingPipeline`, and a video-file → decode → detect path.
- **Python** — nanobind bindings (NumPy in/out) for every decoder + pipeline.
- **Tooling** — on-board benchmark + check-figure generator
  (`scripts/board_bench.py`), repo-local model dir (`scripts/fetch_models.sh`),
  two-tier test suite (Engine-free NumPy + on-board real-model).

[Unreleased]: https://github.com/ruisv/bcdl/compare/v0.12.1...HEAD
[0.12.1]: https://github.com/ruisv/bcdl/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/ruisv/bcdl/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/ruisv/bcdl/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/ruisv/bcdl/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/ruisv/bcdl/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/ruisv/bcdl/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/ruisv/bcdl/compare/v0.7.5...v0.8.0
[0.7.5]: https://github.com/ruisv/bcdl/compare/v0.7.4...v0.7.5
[0.7.4]: https://github.com/ruisv/bcdl/compare/v0.7.3...v0.7.4
[0.7.3]: https://github.com/ruisv/bcdl/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/ruisv/bcdl/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/ruisv/bcdl/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/ruisv/bcdl/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/ruisv/bcdl/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/ruisv/bcdl/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/ruisv/bcdl/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/ruisv/bcdl/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/ruisv/bcdl/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/ruisv/bcdl/compare/v0.1.1...v0.2.0
[0.1.0]: https://github.com/ruisv/bcdl/tree/v0.1.1
