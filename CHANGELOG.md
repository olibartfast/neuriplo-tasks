# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.0] - 2026-11-28

### Added
- Gaze estimation task: `GazeEstimationTask` (`gaze`, `ethxgaze*`, `gazetr*`)
  with `GazePreprocessor` (ImageNet 224 face crop) and `GazePostprocessor`
  decoding `[B,2]` pitch/yaw or `[B,3]` gaze vectors in the ETH-XGaze/OpenGaze
  angle convention, verified against `hysts/ptgaze-eth-xgaze-resnet18` (see
  `export/gaze_estimation/`). Appends `GazeEstimation` to `Result` and
  `TaskType` without renumbering existing alternatives.
- Monocular 3D detection task: `Monocular3DDetectionTask` (`urbanomni*`,
  `monocular3d*`, `mono3d`) with YOLO letterbox preprocessing and a
  YOLO-pose-style single-tensor cuboid decoder (`kd=2/3` corner values,
  channels-first/rows/end-to-end rows, ground-first order), verified against
  `urbanomnidetect_yolo11n-p2_640` (see `export/monocular_3d_detection/`).
  Appends `Monocular3DDetection` to `Result` and `TaskType` without renumbering
  existing alternatives.
- LightGlue keypoint-matching decoder, verified against
  `thomasonzhou/superpoint-lightglue`. `LightGluePreprocessor` packs the pair
  into the export's single `images [2, C, H, W]` input (grayscale for
  SuperPoint, channel count from the model shape) and `LightGluePostprocessor`
  decodes `keypoints [2, K, 2]` (input-space pixels), `matches [M, 3]`
  (`[pair_index, source, target]`) and `mscores [M]`, rescaling to each original
  image, filtering by `TaskConfig::confidence_threshold`, and decoding
  zero-match outputs as an empty correspondence list. MatchAnything remains
  undecoded.
- FlexGlue keypoint-matching decoder (`flexglue*`), verified against the
  `cvg/FlexGlue` v0.1 release (`flexglue_descriptor.onnx` +
  `flexglue_matcher.onnx`). `FlexGluePreprocessor` emits one RGB `[0, 1]`
  descriptor buffer per image; `FlexGluePostprocessor` decodes
  `matches0`/`mscores0` with the externally detected keypoints forwarded as
  tensors (corner-origin original pixels, passed through unscaled).
- Depth Anything 3 relative-depth support (`da3-small`, `da3mono-large`,
  `depth-anything-3`): `DepthAnything3Preprocessor` (504 default, ImageNet),
  shared `[1,H,W]` postprocessing via `DepthAnythingV2Postprocessor`,
  factory routing, and an export setup guide. Metric/nested variants are
  rejected until focal-length scaling is plumbed through.
- Video classification families: V-JEPA 2 (`vjepa*`), VideoPrism
  (`videoprism*`), and PE Video (`pevideo*`), with preprocessors matching their
  `transformers` processors and clip length derived from the model's 5D input
  shape:
  - V-JEPA 2: shortest-edge resize to `crop*256/224` (292), center crop, and
    ImageNet normalization.
  - VideoPrism: bicubic resize to 288x288, `[0,1]` rescaling, no mean/std.
  - PE Video: resize to 336x336, mean/std `0.5`; requires a fixed-vocabulary
    ONNX export with baked text embeddings (see `export/video_classification/`).
- Opt-in RT-DETR ONNX export adapter for OpenCV 5: expands constant-vector
  `MatMul` into matrix `MatMul` with equivalent `Squeeze` operations while
  preserving model I/O and keeping the original artifact.

### Removed
- **Breaking:** Remove optional OpenCV interop (`vision-opencv`) adapter
  target (available since 0.6.0), its sources, tests, and CMake plumbing; the
  library now builds completely dependency-free. Consumers at an OpenCV
  boundary should construct `vision::ImageView`/`vision::Image` directly from
  contiguous buffers instead of linking the adapter.

## [0.8.5] - 2026-11-03

### Added
- Keypoint-matching task scaffold: `KeypointMatchingTask` routes `superglue*`,
  `lightglue*`, and `matchanything*` and consumes one image pair per call
  (`getRequiredFrames() == 2`). Adds `KeypointMatch` / `KeypointMatching` to the
  `Result` variant and TaskType, a pair preprocessor, and per-family
  postprocessor seams (see `specs/2026-10-15-keypoint-matching/`).
- SuperGlue keypoint-matching decoder, verified against the
  `magic-leap-community/superglue_outdoor` ONNX export. `SuperGluePreprocessor`
  packs the pair into the export's single rank-5 `pixel_values` tensor
  (grayscale, `[0,1]`, 640x480), so `preprocess()` returns one buffer that maps
  1:1 onto the model input. `SuperGluePostprocessor` drops masked-out padding
  keypoints, rescales normalized coordinates to each original image size, and
  keeps matches above `TaskConfig::confidence_threshold`. `export/keypoint_matching/`
  gains the verified contract, an Optimum export recipe, and
  `probe_superglue.py`.
- LightGlue and MatchAnything postprocessors still throw `std::logic_error`
  until their output layouts are probed.
- YOLO-World fixed-vocabulary export recipe (`export/detection/yolo_world/`): bakes a
  class list into an Ultralytics `-worldv2` model and exports ONNX with the YOLOv8
  output layout, plus a `<model>_classes.txt` labels file. The `yoloworld` model type
  routes to the existing YOLO detection task; a smoke test covers routing and decoding
  a custom class count.

### Fixed
- Resolve RF-DETR outputs by shape under synthetic exporter names, fixing empty segmentation renders and Torch label/mask index collapse.

## [0.8.4] - 2026-10-30

### Fixed
- Preserve each runtime input datatype and pack size tensors, token IDs and masks independently, including mixed FP32/INT32/INT64/BOOL model inputs.
- Accept the single output of Ultralytics RT-DETR at the task boundary instead of silently discarding detections before decoding.
- Recover the RT-DETR/DEIM/DFINE output layout from tensor rank and element type when an export carries no output names, so TorchScript label tensors are no longer decoded as confidence scores.

## [0.8.3] - 2026-10-28

### Fixed
- Support native GELU depth export with ONNX opset 20 for OpenCV 5; default other depth exports to opset 18 and test numerical output on a small deterministic model.
- Export TensorFlow ResNet50 with raw BGR preprocessing and logits; verify resource restoration through a SavedModel Session.
- Preserve pretrained classifier weights and evaluation mode during export; reject a class-count mismatch instead of creating a random head.
- Match TensorFlow classifier input layout and dtype to model metadata.
- Decode current Ultralytics RT-DETR normalized end-to-end outputs and accept YOLO end-to-end models exported with the legacy head.
- Decode YOLO26 pose class IDs and xyxy boxes without treating class zero as zero confidence.

## [0.8.2] - 2026-09-11

### Added
- `Preprocessor::applyImageInputType(model_info)` and `isImageInputShape(shape)`:
  image preprocessing now honors `ModelInfo::input_types` for image inputs (rank
  3 or more). Every task that preprocesses images through `Preprocessor` applies
  it when it is constructed. `supportsRawPixelOutput()` lets a preprocessor with
  its own float normalization refuse raw output.

### Changed
- An image input typed `UInt8` now receives raw 0-255 pixels — same resize,
  letterbox, color order, and layout, without `[0, 1]` scaling or ImageNet
  statistics — instead of `Float32` bytes the model cannot read. Consumers that
  fill `input_types` from server metadata (tritonic from Triton, neuriplo-infer
  from its backends) get this for `UINT8` image models. `Float32`, the default,
  leaves every task's preprocessing byte-identical, including the TensorFlow
  classifier's existing `UINT8` output.
- An image input typed anything other than `Float32` or `UInt8`, image inputs
  that disagree, and `UInt8` on preprocessing with its own float normalization
  (RAFT, VideoMAE, ViViT, TimeSformer) now throw `std::invalid_argument` naming the
  input when the task is constructed, rather than sending mislabelled bytes.

### Fixed
- `UINT8` preprocessing output from a `Float32` or `Int32` source image packed
  four-byte storage as one-byte elements: NCHW output was truncated and NHWC
  output was four times too large. The source is now converted to `UInt8` first,
  as `FLOAT32` output already converts it to `Float32`. This also covers the
  TensorFlow classifier's existing `UINT8` path.

## [0.8.1] - 2026-08-20

### Added
- `vision::decodeImage(bytes, size, desired_channels)` decodes an encoded image
  already held in memory, the same way `loadImage` decodes one from disk.
  Serving runtimes receive encoded bytes on the wire and have no file to point
  at; server-side ensembles need this to decode without a filesystem round trip.

### Fixed
- YOLO NMS-free detection (`yolov10`, `yolo26`) detects whether the `[1,300,6]`
  output carries normalized or input-pixel coordinates instead of assuming
  normalized. Exports of the same model type use both conventions, and assuming
  normalized multiplied pixel coordinates by the input size, placing every box
  off-frame.
- RT-DETR, RT-DETRv2, D-FINE, and DEIM preprocessing no longer applies ImageNet
  mean/std normalization — these models expect `images` scaled to `[0,1]` only.
  The extra statistics shifted the input distribution and produced a handful of
  misplaced boxes. RF-DETR and EdgeCrafter keep ImageNet statistics, the latter
  through a dedicated `EdgeCrafterPreprocessor`.
- `TaskFactory` routes `rtdetrv2`, `dfine`, `deim`, and later DEIM revisions.
  `ObjectDetectionTask` already mapped these names, but the factory runs first
  and rejected them with `Unrecognized model type: dfine`.

## [0.8.0] - 2026-08-04

### Added
- YOLO26 depth estimation task (`yolo-depth`, `yolo26n-depth`, or any YOLO-prefixed
  model type containing `depth`): letterboxed metric depth-map inference with
  normalized display output and observed min/max depth.

### Changed
- `Image::convertTo`, `resizeBilinear`, and `splitChannels` hoist their per-element
  pixel-type dispatch out of the hot loop into a type-specialized fast path
  (UInt8 source, UInt8->Float32 conversion, 1/4-byte element copies), cutting
  preprocessing time without changing output — verified bit-identical against the
  existing test suite and the `cpu_preprocess_sha256.json` fixture baseline.

## [0.7.0] - 2026-08-01

### Added
- Instance-segmentation tasks can return framework-neutral polygon exteriors and
  holes through `TaskConfig::segmentation_output`; mask output remains the default.
- `maskToPolygons` converts single-channel `UINT8` masks into convex-hull polygons
  while preserving disconnected regions and holes.

## [0.6.1] - 2026-07-16

### Fixed
- EdgeCrafter detection, segmentation, and pose export documentation links now
  appear inside their corresponding supported-model subsections.

## [0.6.0] - 2026-07-10

### Added
- Backend-neutral `core/vision` image, geometry, and operation APIs.
- Optional `vision-stb` image I/O and `vision-opencv` interoperability targets.

### Changed
- Core task APIs now use native `vision::Image`, `vision::Size`, and `vision::PixelType` contracts.
- OpenCV is no longer a required or transitive dependency of `neuriplo-tasks`.

### Removed
- Completed implementation roadmaps and retired planning documents; batch documentation now stands on its own as current consumer guidance.

## [0.5.0] - 2026-06-24

### Added
- RF-DETR keypoint pose estimation (`RfDetrPose` task family). TaskFactory now
  routes `rfdetrpose`, `rfdetr-pose`, `rfdetrkeypoint`, `rfdetr-keypoint`,
  `rfdetrkpt`, and `rfdetr-kpt` to single-stage pose estimation returning the
  bounding box plus 17 COCO keypoints with per-keypoint visibility and a 2x2
  pixel covariance (decoded from the Cholesky factor via the `log_l11`, `l21`,
  and `log_l22` ONNX channels).
- `Keypoint` extended with `visibility` and `covariance` fields, backed by the
  new `RfDetrPosePostprocessor`.
- Batch (shape[0]) support across 10 postprocessors and multi-image stacking in
  4 preprocess strategies; 16 model families are now batch-ready.
- Windows (MSVC + vcpkg) build and test support, including
  `target_link_whole_archive` wiring for post-merge tests.
- `export/pose_estimation/rfdetr/export_keypoint.py` keypoint exporter.

### Changed
- CI gained a PR branch-policy workflow and link linting.

### Fixed
- Pose uncertainty reduction is clamped so keypoint scores can no longer exceed 1.0.
- RF-DETR keypoint export made compatible with the rfdetr export API.
- Windows CI: OpenCV DLL directory added to PATH; the windows-2022 runner is
  pinned and uses pre-built OpenCV binaries.

## [0.4.1] - 2026-06-14

### Fixed
- YOLOv10/YOLO26 NMS-free detection now applies class-aware NMS so duplicate TFLite end-to-end detections collapse without suppressing overlapping detections from different classes.
- Object detection tasks now handle YOLO models with a generic `size` input (no explicit anchor count) without crashing.

## [0.4.0] - 2026-06-07

### Added
- Batch processing utilities: `batch_types.hpp`, `batchPreprocess`, `batchPostprocess`
- Domain batch adoption for classification (`[N,C]` logits), YOLO standard detection, depth, and ViTPose
- `tests/test_batch_integration.cpp` — end-to-end `batchPreprocess` + `batchPostprocess` for classification and YOLO detection
- `docs/batch_processing.md` — consumer migration guide (engine vs library, N=2 worked examples)
- `task_pipeline.hpp` — composable `Result` pipeline stages for detection → pose / segmentation workflows
- CI Valgrind job for Debug test binaries with strict definite/indirect leak and memory-error checks

### Changed
- **Repository and API rename:** `vision-core` → `neuriplo-tasks`.
  C++ namespace `vision_core` → `neuriplo_tasks`; public include root
  `vision-core/...` → `neuriplo/tasks/...`; CMake project/target/package
  `vision-core` → `neuriplo-tasks`; version env `VISION_CORE_VERSION` →
  `NEURIPLO_TASKS_VERSION`. Task contracts, result schema, tensor shapes, and
  model type strings are unchanged.
- Documentation updated to reference renamed siblings (`neuriplo-infer`,
  `neuriplo-track`).
- TaskFactory registry now uses named `TaskDescriptor` entries grouped by task family, with additional boundary tests for routing precedence.

## [0.3.2] - 2026-05-28

### Fixed
- YOLOv10/YOLO26 NMS-free postprocessor now scales normalized model output
  coordinates to pixel space before the inverse letterbox transformation.
  Without this, detections land at negative coordinates and render off-screen.

## [0.3.1] - 2026-05-21

### Added
- Reverse README ↔ TaskFactory contract test: every model-key string literal in `task_factory.cpp` must be documented in the README model-type block (the existing test only checked the forward direction). Plus explicit factory routing tests for hyphenated, long-form, and image-understanding aliases

### Changed
- TaskFactory: removed an unreachable `normalized == "lgm-mini"` comparison in the Gaussian Splatting branch — `normalizeModelType` strips hyphens before the check, so the existing `lgmmini` branch already covers it

### Fixed
- README Features list had drifted from the registered TaskFactory model types: restored RF-DETR and YOLOv4 under Object Detection, and YOLOv10-seg / YOLO26-seg under Instance Segmentation
- README "Supported Model Types" table now documents previously undocumented routable aliases (`rtdetrultralytics`, `gemma`/`llama`/`llamacpp`) and the `resnet*` / `*tensorflow*` classification matching rules
- `test_readme_model_types` resolves the README and `task_factory.cpp` paths relative to the `tests/` directory (`CMAKE_CURRENT_SOURCE_DIR`) instead of `CMAKE_SOURCE_DIR`, so the contract test works when neuriplo-tasks is built as a FetchContent sub-project of another repo

## [0.3.0] - 2026-05-21

### Added
- Image Understanding task with VLM multimodal preprocessing (`ImageUnderstandingTask`, `gemma4` / `imageunderstanding` aliases)
- Gaussian Splatting task: LGM, LGM-mini, and GRM support
- Grounding DINO open-vocabulary detection
- Agent tooling kit: Claude Code hooks for formatting, CI gating (local), and CI guardian skill
- LGM Gaussian Splatting ONNX export script and model validation test
- Image Understanding export guide and updated export README
- GTest contract locking README ↔ TaskFactory alias consistency

### Changed
- CI lint workflow skips on docs-only pushes (`**.md`, `export/**`, `docs/**`)

### Fixed
- `InputDimensionError` restored for invalid spatial shapes; `memcpy` `-DWERROR` fix
- Gaussian Splatting task: parse NHWC input shapes before choosing resize dimensions
- LGM postprocessor: preserve all batches in [N,G,14] Gaussian outputs

## [0.2.0] - 2026-03-31

### Added
- OWLv2 open-vocabulary detection scaffold and CLIP tokenizer
- OWLv2 ONNX export script

### Fixed
- Use int64 for tokenizer byte buffer to match ONNX model expectations

## [0.1.0] - 2026-03-02

### Added
- Unified task design with `TaskInterface` and `TaskFactory`
- `TaskConfig` struct for passing configuration parameters to tasks
- Object detection: YOLO (v4/v5/v7/v8/v10/v11), RT-DETR, RF-DETR
- Image classification: TorchVision, TensorFlow, ViT
- Video classification: VideoMAE, ViViT, TimeSformer
- Instance segmentation: YOLOSeg, YOLOv10Seg, RF-DETR-Seg
- Pose estimation: ViTPose, YOLO Pose
- Optical flow: RAFT
- Depth estimation: Depth Anything V2
- YOLO pose export script and documentation
- GTest-based unit test suite
- clang-format and clang-tidy configuration
- CI workflow with lint, static analysis, build, and test jobs

[Unreleased]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.8.5...HEAD
[0.8.5]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.8.4...v0.8.5
[0.8.4]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.8.3...v0.8.4
[0.8.3]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.8.2...v0.8.3
[0.8.2]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/olibartfast/neuriplo-tasks/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/olibartfast/neuriplo-tasks/releases/tag/v0.1.0
