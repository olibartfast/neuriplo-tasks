# neuriplo-tasks

> 🚧 Status: Under Development — expect frequent updates.

A set of framework-agnostic computer vision algorithms including common pre-processing and post-processing steps designed to be reused across multiple inference engine projects such as:
* [tritonic](https://github.com/olibartfast/tritonic)
* [neuriplo-infer](https://github.com/olibartfast/neuriplo-infer)
* [neuriplo-track](https://github.com/olibartfast/neuriplo-track)

## Features

- **Object Detection**: YOLO (v4-v12, yolo26), YOLO-World (fixed vocabulary), RT-DETR family (RT-DETR v1/v2/v4, D-FINE, DEIM v1/v2), YOLO-NAS, RF-DETR, EdgeCrafter
- **Instance Segmentation**: YOLOv5/v8-seg, YOLO11-seg, YOLOv10-seg, YOLO26-seg, RF-DETR-Seg, EdgeCrafter; mask output by default or framework-neutral polygons on request
- **Classification**: Torchvision (ResNet, EfficientNet, etc.), TensorFlow/Keras Models, Vision Transformers (ViT)
- **Video Classification**: VideoMAE, ViViT, TimeSformer, V-JEPA 2, VideoPrism, PE Video (fixed-vocabulary export)
- **Optical Flow**: RAFT
- **Keypoint Matching**: SuperGlue, LightGlue and FlexGlue (image pair → matched keypoints, decoded); MatchAnything routed, decoder pending a verified ONNX contract
- **Pose Estimation (2D Human Pose)**: YOLO pose (v5/v8/v11/v26), ViTPose, EdgeCrafter, RF-DETR keypoint pose
- **Monocular 3D Detection**: UrbanOmniDetect-style projected cuboids (single YOLO-pose tensor: 2D box + 8 projected corners, verified against a real export)
- **Gaze Estimation**: ETH-XGaze-style appearance-based gaze (pitch/yaw radians or 3D vector, ImageNet 224 face crop)
- **Depth Estimation**: Depth Anything V2, Depth Anything 3 (relative depth), YOLO26 Depth
- **Open-Vocabulary Detection**: OWLv2 / OWL-ViT style text-conditioned detection; Grounding DINO; YOLO-World (fixed vocabulary)
- **Gaussian Splatting**: LGM, LGM-mini, GRM (feed-forward image → 3D Gaussians)
- **Image Understanding (VLM)**: Gemma 4 and compatible vision-language models via llama.cpp (image captioning, visual Q&A)
- **Unified Task Interface**: Factory pattern for creating task instances with integrated preprocessing and postprocessing
- **Composite Task Pipelines**: Ordered `Result` stages for multi-task flows such as detection → pose or detection → segmentation
- **Unified Tensor Interface**: Simplified API using `Tensor` struct that encapsulates data and shape information


## Usage Patterns

### 1. Direct Preprocessor/Postprocessor Usage (Flexible)

Use individual preprocessors and postprocessors for maximum flexibility:

```cpp
#include <neuriplo/tasks/object_detection/yolo_postprocessor.hpp>
#include <neuriplo/tasks/object_detection/detection_preprocessor.hpp>
#include <neuriplo/tasks/object_detection/object_detection_task.hpp>
#include <neuriplo/tasks/core/vision/stb_io.hpp>

using namespace neuriplo_tasks;

// Object Detection with Preprocessing Example
DetectionPreprocessor yolo_prep(vision::Size(640, 640));
vision::Image image = vision::loadImage("image.jpg");

// Preprocess
auto preprocessed = yolo_prep.preprocess({image});
// ... run inference with your engine ...

// Postprocess
// Create postprocessor instance (reusable)
YoloPostprocessor postprocessor(
    ObjectDetectionTask::ModelType::YOLO_STANDARD,
    vision::Size(640, 640), // must match the preprocessor input size
    0.25f, // confidence threshold
    0.45f  // NMS threshold
);

// Convert inference outputs to Tensor format
std::vector<Tensor> tensors;
for (size_t i = 0; i < inference_outputs.size(); ++i) {
    tensors.emplace_back(inference_outputs[i], output_shapes[i]);
}

std::vector<Detection> detections = postprocessor.postprocess(
    tensors,       // std::vector<Tensor>
    image.size()
);
```

### 2. TaskInterface/TaskFactory Usage (Unified)

Use the unified task interface for integrated preprocessing and postprocessing:

```cpp
#include <neuriplo/tasks/core/task_factory.hpp>
#include <neuriplo/tasks/core/task_interface.hpp>
#include <neuriplo/tasks/core/model_info.hpp>
#include <neuriplo/tasks/core/vision/stb_io.hpp>

using namespace neuriplo_tasks;

// Setup model info
ModelInfo model_info;
model_info.input_shapes = {{1, 3, 640, 640}};
model_info.input_formats = {"FORMAT_NCHW"};
model_info.input_names = {"images"};
model_info.output_names = {"output0"};

// Create task instance via factory
auto task = TaskFactory::createTaskInstance("yolov8", model_info);

// Preprocess
std::vector<vision::Image> images = {vision::loadImage("image.jpg")};
auto preprocessed = task->preprocess(images);

// ... run inference ...

// Convert inference outputs to Tensor format
std::vector<Tensor> tensors;
for (size_t i = 0; i < inference_outputs.size(); ++i) {
    tensors.emplace_back(inference_outputs[i], output_shapes[i]);
}

// Postprocess
auto results = task->postprocess(
    images[0].size(),
    tensors  // std::vector<Tensor>
);

// Access results via std::variant
for (const auto& result : results) {
    if (std::holds_alternative<Detection>(result)) {
        const auto& det = std::get<Detection>(result);
        std::cout << "Class: " << det.class_id
                  << " Confidence: " << det.class_confidence << std::endl;
    }
}
```

`ModelInfo::input_types` tells a task what its image inputs (shape rank 3 or
more) accept. `Float32`, the default, keeps each task's preprocessing as it is.
`UInt8` makes preprocessing emit raw 0–255 pixels — same resize, letterbox, color
order, and layout, without `[0, 1]` scaling or ImageNet statistics — for models
that normalize in-graph. Any other image-input type, image inputs that disagree,
or `UInt8` on preprocessing with its own float normalization (RAFT, VideoMAE,
ViViT, TimeSformer) throws `std::invalid_argument` when the task is created.

## Batch and Pipeline Utilities

### Batch Processing Utilities

Helpers for running **N independent images** through the same task without reimplementing
batch metadata or per-domain split logic.

- **Consumer guide:** [docs/batch_processing.md](docs/batch_processing.md) — worked examples, engine vs library responsibilities, migration from `N=1`
- **Per-family readiness:** [docs/batch_support_matrix.md](docs/batch_support_matrix.md)

**Headers:** `batch_types.hpp`, `batch_preprocess.hpp`, `batch_postprocess.hpp`

```cpp
#include <neuriplo/tasks/core/batch_preprocess.hpp>
#include <neuriplo/tasks/core/batch_postprocess.hpp>
#include <neuriplo/tasks/core/task_factory.hpp>

using namespace neuriplo_tasks;

ModelInfo model_info;
model_info.input_shapes = {{2, 3, 224, 224}};
model_info.input_formats = {"FORMAT_NCHW"};
model_info.max_batch_size_ = 2;
model_info.batch_size_ = 2;

auto task = TaskFactory::createTaskInstance("resnet50", model_info);

BatchRequest request;
request.images = {vision::loadImage("a.jpg"), vision::loadImage("b.jpg")};

// 1. Preprocess — one buffer per image; batch_size = N
BatchPreprocessOutput pre = batchPreprocess(*task, request);

// 2. Run inference (consumer responsibility): stack pre.buffers into [N,C,H,W]
//    or feed separate inputs per your engine contract.

// 3. Postprocess — align vector<Result> with batch indices
std::vector<Tensor> output_tensors = { /* engine output, e.g. shape [N, num_classes] */ };
BatchPostprocessOutput post =
    batchPostprocess(*task, request.images[0].size(), output_tensors, pre.batch_size);

// Classification with N>1: one top-1 Result per image (post.results.size() == N).
// Detection: variable detections per image; post.batch_size stays N.
```

Set `ModelInfo::max_batch_size_` so `batchPreprocess` / `batchPostprocess` reject oversized
batches. `batch_size_` is a consumer hint for the inference request.

### Task Pipeline Utilities

`TaskPipeline` composes explicit `Result` stages without hiding inference engine boundaries.
Use it for workflows such as detection → pose or detection → segmentation after each model
has produced its own `Result` vector.

```cpp
#include <neuriplo/tasks/core/task_pipeline.hpp>

using namespace neuriplo_tasks;

SequentialTaskPipeline pipeline;
pipeline.addStage([](const std::vector<Result>& detections) {
    std::vector<Result> pose_inputs;
    // Convert/filter detection results for the next model boundary.
    return pose_inputs;
});

auto next_results = pipeline.run(detection_results);
```

## Usage

### As CMake Submodule

```cmake
add_subdirectory(neuriplo-tasks)
target_link_libraries(your_target neuriplo-tasks::neuriplo-tasks)
# Needed only if you use vision::loadImage / saveImage (stb_io.hpp):
# target_link_libraries(your_target neuriplo-tasks::vision-stb)
```

### As Installed Package

```bash
# Install
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build
sudo cmake --install build
```

```cmake
# In your CMakeLists.txt
find_package(neuriplo-tasks REQUIRED)
target_link_libraries(your_target neuriplo-tasks::neuriplo-tasks)
# Needed only if you use vision::loadImage / saveImage (stb_io.hpp):
# target_link_libraries(your_target neuriplo-tasks::vision-stb)
```

### Supported Model Types (TaskFactory)

`TaskFactory` routes model type strings through a **built-in, compile-time**
registration table in `src/core/task_factory.cpp`. New built-in tasks require
editing that table and the README list below. **Third-party or runtime task
plugins are not supported**; if plugin extension becomes a product goal, add a
separate explicit extension registry rather than growing the internal table
indefinitely.

<!-- TASKFACTORY_MODEL_LIST:START -->
The TaskFactory supports the following model type strings. Matching normalizes strings by lowercasing and stripping whitespace, hyphens, and underscores, so `YOLO-V8`, `yolo_v8`, and ` yolo v8 ` route identically. Specific segmentation, pose, and depth aliases are checked before generic detection aliases.

**Object Detection:**

- `"yolo"`, `"yolov7e2e"`, `"yolov10"`, `"yolo26"`, `"yolov4"` - YOLO-based variants
- `"yolonas"` - YOLO-NAS
- `"yoloworld"` - Ultralytics YOLO-World exported with a fixed class list (same output as YOLOv8; see the [YOLO-World export guide](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/detection/yolo_world/README.md))
- `"rtdetr"`, `"rtdetrv2"` - RT-DETR family (RT-DETR v1, v2, and v4; excludes v3)
- `"dfine"`, `"deim"`, `"deimv2"` - D-FINE and DEIM; same export signature and postprocessing as RT-DETR, matched by prefix so later revisions resolve too
- `"rtdetrul"`, `"rtdetrultralytics"` - RT-DETR (Ultralytics implementation)
- `"rfdetr"` - RF-DETR
- `"ecdet"` - EdgeCrafter detection (any string starting with `ecdet`)
- `"edgecrafter"`, `"edgecrafter-det"` - EdgeCrafter detection unless the normalized string contains `seg` or `pose`

For EdgeCrafter detection export details, see [export/detection/edgecrafter/README.md](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/detection/edgecrafter/README.md).

**Instance Segmentation:**
- `"ecseg"` - EdgeCrafter segmentation (any string starting with `ecseg` or `edgecrafter` and containing `seg`)
- `"yoloseg"`, `"yolo-seg"`, `"yolov8-seg"` - YOLOv5/YOLOv8/YOLO11-style segmentation
- `"yolov10seg"` - YOLOv10
- `"yolo26seg"` - YOLO26
- `"rfdetrseg"` - RF-DETR

For EdgeCrafter segmentation export details, see [export/segmentation/edgecrafter/README.md](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/segmentation/edgecrafter/README.md).

Instance-segmentation tasks return masks by default. Set `TaskConfig::segmentation_output` to `SegmentationOutput::Polygon` to return full-image exterior rings and holes instead; see [instance-segmentation output representations](docs/segmentation_outputs.md).

**Classification:**
- `"torchvision-classifier"` - Torchvision models (ResNet, EfficientNet, etc.)
- `"tensorflow-classifier"` - TensorFlow/Keras models
- `"vit-classifier"` - Vision Transformers

Any model type starting with `resnet` (e.g. `resnet50`) or containing `tensorflow` also routes to classification.

**Video Classification:**
- `"videomae"` - VideoMAE
- `"vivit"` - ViViT
- `"timesformer"` - TimeSformer
- `"pevideo"` - PE Video (any string starting with `pevideo`; classification needs a fixed-vocabulary export, see the export guide)
- `"vjepa"` - V-JEPA 2 (any string starting with `vjepa`, e.g. `vjepa2-vitl-fpc16-256-ssv2`)
- `"videoprism"` - VideoPrism (any string starting with `videoprism`)

**Optical Flow:**
- `"raft"` - RAFT optical flow

**Keypoint Matching:**
- `"superglue"` - SuperGlue-style end-to-end matching pipelines (any string starting with `superglue`)
- `"lightglue"` - LightGlue matching pipelines, including the LightGlue-ONNX exports (any string starting with `lightglue`)
- `"matchanything"` - MatchAnything detector-free matchers (EfficientLoFTR / RoMa backbones; any string starting with `matchanything`)
- `"flexglue"` - FlexGlue sparse matcher (descriptor + matcher; any string starting with `flexglue`)

One image pair per call — `getRequiredFrames()` returns 2. Results are `KeypointMatching` entries containing source/target keypoints and matched index pairs.

`"superglue"` covers end-to-end `SuperGlueForKeypointMatching` exports (transformers/Optimum, e.g. `magic-leap-community/superglue_outdoor`). Those take the pair as **one** rank-5 input `pixel_values [1, 2, 3, 480, 640]` — grayscale replicated across three channels in `[0, 1]` — so `preprocess()` returns **one** packed buffer, source image first, and every buffer maps 1:1 onto a model input. Keypoints come back normalized (`x / width`, `y / height`) and are rescaled to each original image; matches at or below `TaskConfig::confidence_threshold` (default 0.25) are dropped, as are masked-out padding keypoints. The export carries no SuperPoint detector score, so `Keypoint::confidence` is 0 — use `KeypointMatch::score` for match quality.

`"lightglue"` covers end-to-end LightGlue pipelines (extractor and matcher in one graph, e.g. `thomasonzhou/superpoint-lightglue`). Their single input is the pair interleaved on the batch axis, `images [2, C, H, W]`, so `preprocess()` again returns one packed buffer, source first, with the channel count taken from the model input (1 for the SuperPoint pipeline, 3 for ALIKED/DISK variants). Keypoints come back as input-space pixels (int64) and are rescaled to each original image; `matches [M, 3]` rows are `[pair_index, source_index, target_index]`, and rows for other pairs plus scores at or below `TaskConfig::confidence_threshold` are dropped. The decoder needs the model input size (from `ModelInfo`) to rescale correctly.

`"flexglue"` covers the FlexGlue sparse matcher (`flexglue_descriptor.onnx` + `flexglue_matcher.onnx`, v0.1 release). Unlike the end-to-end families this is two models: `preprocess()` returns **two** buffers (source first), one RGB `[0, 1]` descriptor input per image, and the matcher additionally needs externally detected keypoints (any detector, corner convention: top-left pixel center at 0.5, 0.5). Forward those keypoints as `[1, N, 2]` float tensors (source, target) alongside the matcher outputs `matches0 [1, N0]` (int64, index into kpts1 or -1) and `mscores0 [1, N0]`; keypoints already live in original-image pixels so nothing is rescaled, and matches at or below `TaskConfig::confidence_threshold` are dropped. Gating on `min_covisibility` happens inside the matcher graph. The export carries no detector score, so `Keypoint::confidence` is 0 — use `KeypointMatch::score` for match quality.

**MatchAnything decoding is not implemented yet**: its postprocessor throws `std::logic_error` until its output layout has been verified against a real ONNX export. Matcher-only exports (keypoints and descriptors in — the original SuperGlue matcher) do not fit the image-in task contract and are not supported.

For export and verification details, see [export/keypoint_matching/README.md](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/keypoint_matching/README.md).

**Pose Estimation (2D Human Pose):**
- `"yolov8pose"`, `"yolov8-pose"` - YOLOv8 pose (single-stage, returns bbox + keypoints)
- `"yolo11pose"`, `"yolo11-pose"` - YOLO11 pose
- `"yolo26pose"`, `"yolo26-pose"` - YOLO26 pose
- `"yolov5pose"`, `"yolov5-pose"` - YOLOv5 pose
- `"rfdetrpose"`, `"rfdetr-pose"`, `"rfdetrkeypoint"`, `"rfdetr-keypoint"`, `"rfdetrkpt"`, `"rfdetr-kpt"` - RF-DETR keypoint pose (single-stage, returns bbox + 17 COCO keypoints with visibility and per-keypoint covariance)
- `"vitpose"` - ViTPose (top-down, heatmap-based)
- `"ecpose"` - EdgeCrafter pose estimation (any string starting with `ecpose`, or `edgecrafter` and containing `pose`)

For EdgeCrafter pose-estimation export details, see [export/pose_estimation/edgecrafter/README.md](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/pose_estimation/edgecrafter/README.md).

RF-DETR keypoint models output per-keypoint visibility and 2×2 pixel covariance (decoded from Cholesky L via the ONNX `log_l11`, `l21`, `log_l22` channels). Keypoints are filtered by an uncertainty-weighted score fusion that discounts high-covariance predictions.

**Monocular 3D Detection:**
- `"urbanomni"`, `"urbanomnidetect"` - UrbanOmniDetect v1 projected cuboids, YOLO-pose-style single tensor (any string starting with `urbanomni`)
- `"urbanomnidetect2"` - UrbanOmniDetect-2, YOLO26 end-to-end rows (any string starting with `urbanomnidetect2`, or containing `v2`/`26` alongside `urbanomni`)
- `"monocular3d"`, `"mono3d"` - generic aliases (`monocular3d` by prefix, `mono3d` exact)

Input: RGB NCHW float `[B,3,H,W]` (640/1280/1920 to match the checkpoint) with YOLO letterboxing to `[0,1]`. Output is one `output0` tensor: v1 `[B, 4+nc+16, N]` channels-first (`cx, cy, w, h`, class scores, 8× corner `x, y` pairs in input pixels — no per-corner confidence) or kd=3 variants with `x, y, conf` triples, v1 rows `[B, N, 5+nc+8kd]` with objectness, or v2 `[B, N, 30]` end-to-end rows (`x1, y1, x2, y2, score, class_id`, corners). Boxes and corners are mapped back past letterbox padding to the original frame. Results are `Monocular3DDetection` entries with `bbox`, `class_id`, `class_confidence`, 8 `projected_corners` (0-3 ground, 4-7 roof, `i+4` above `i`, 0/3 front face), and `geometry_confidence` as the mean corner confidence (falls back to the detection score when the export carries none). Rows below `TaskConfig::confidence_threshold` (default 0.25) are dropped, then class-agnostic NMS runs.

For export details, see [export/monocular_3d_detection/urbanomnidetect/README.md](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/monocular_3d_detection/urbanomnidetect/README.md).

**Gaze Estimation:**
- `"gaze"` - generic appearance-based gaze
- `"ethxgaze"` - ETH-XGaze-style models (any string starting with `ethxgaze`)
- `"gazetr"` - GazeTR-style models (any string starting with `gazetr`)

Input: normalized face/eye crop RGB NCHW float `[B,3,224,224]` with ImageNet mean/std. Output tensor 0 is `[B,2]` pitch/yaw radians (`[pitch, yaw]`) or `[B,3]` xyz gaze vector; an optional second tensor carries confidence. Direction follows the ETH-XGaze / OpenGaze normalized camera: `direction=[-cos(pitch)sin(yaw), -sin(pitch), -cos(pitch)cos(yaw)]`, with `pitch=asin(-y)`, `yaw=atan2(-x,-z)`. Results are `GazeEstimation` entries with `pitch`, `yaw`, normalized `direction`, and `confidence`.

For export details, see [export/gaze_estimation/eth_xgaze/README.md](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/gaze_estimation/eth_xgaze/README.md).

**Depth Estimation:**
- `"depth_anything_v2"`, `"depth-anything-v2"` - Depth Anything V2
- `"depth_anything_3"`, `"depth-anything-3"`, `"da3"`, `"da3-small"`, `"da3mono-large"` - Depth Anything 3 relative-depth models; any type containing `depthanything3` or starting with `da3` routes here (metric/nested variants are rejected: they need focal-length scaling)
- `"yolo*depth*"` - YOLO depth (any type starting with `yolo` and containing `depth`, e.g. `yolo26depth`)

Depth Anything 3 expects RGB NCHW float input `[B,3,H,W]` (default 504x504, multiples of 14) normalized to `[0,1]` with ImageNet mean/std. Its exported output is a relative depth map `[B,H,W]` (an optional second `conf` map is currently ignored); postprocessing resizes the map to the original frame. See the [Depth Anything 3 export guide](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/depth_estimation/depth_anything_3/README.md).

YOLO26 depth expects RGB NCHW float input normalized to `[0,1]` with YOLO letterboxing. Its exported output is an unbounded metric-depth map shaped `[B,1,H,W]`; postprocessing removes letterbox padding and resizes the map to the original frame. See the [YOLO depth export guide](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/depth_estimation/yolo_depth/README.md).

**Open-Vocabulary Detection:**
- `"owlv2"` - OWLv2 open-vocabulary detection
- `"owlvit"` - OWL-ViT compatible open-vocabulary detection
- `"groundingdino"` - Grounding DINO text-conditioned detection
- `"yoloworld"` - YOLO-World with the class list baked in at export time; no runtime prompts, so it routes to the YOLO detection task and returns `Detection` results (see the [YOLO-World export guide](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/detection/yolo_world/README.md))

OWLv2, OWL-ViT, and Grounding DINO use text prompts supplied at runtime through `TaskConfig::text_prompts`. Tokenizer assets can be passed either as file paths (`tokenizer_vocab_path`, `tokenizer_merges_path`) or preloaded text blobs (`tokenizer_vocab_json`, `tokenizer_merges_text`).

Their expected ONNX contract is:
- Inputs: `pixel_values`, `input_ids`, `attention_mask`
- Outputs: `logits`, `pred_boxes`, and optional `objectness_logits`

Results are returned as `OpenVocabDetection` entries containing `bbox`, `score`, `prompt_index`, and resolved `label`.

YOLO-World exports instead use the YOLOv8 contract — `images` in, `output0` `[1, 4 + num_classes, 8400]` out — with class IDs in the exported class-list order; changing the vocabulary means re-exporting.

For export details, see [export/open_vocab_detection/OWLv2.md](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/open_vocab_detection/OWLv2.md).

**Image Understanding (VLM):**
- `"gemma4"`, `"gemma"`, `"llama"`, `"llamacpp"`, `"imageunderstanding"` - Vision-language model image captioning / Q&A via llama.cpp backend

Input contract: `preprocess()` returns two tensors — `[0]` UTF-8 prompt bytes, `[1]` raw RGB pixels with an 8-byte header `[uint32 width LE][uint32 height LE][H×W×3 bytes]`. When no image is provided only tensor `[0]` is returned (text-only mode). Output is a UTF-8 string returned as float-encoded bytes (one `float` per byte value).

Requires the llama.cpp `LLAMACPP` backend with an mmproj (vision projector) GGUF.

For model download and setup details, see [export/image_understanding/ImageUnderstanding.md](https://github.com/olibartfast/neuriplo-tasks/blob/master/export/image_understanding/ImageUnderstanding.md).

**Gaussian Splatting:**
- `"lgm"`, `"lgm-mini"` - LGM (Large Gaussian Model)
- `"grm"` - GRM
- `"gaussiansplatting"`, any string containing `"splat"` - generic alias

<!-- TASKFACTORY_MODEL_LIST:END -->

## Building

Requirements: C++17, CMake >= 3.15. The core `neuriplo-tasks` target has no runtime dependencies.

```bash
cmake -S . -B build -DBUILD_TESTS=ON
cmake --build build --parallel
```

The core `neuriplo-tasks` target has no image-library dependency. Link `neuriplo-tasks::vision-stb` for file loading and saving. Public task contracts use `vision::Image`, `vision::Size`, and `vision::PixelType`.

### Build Options

| Option | Default | Description |
|--------|---------|-------------|
| `-DBUILD_TESTS=ON/OFF` | `OFF` | Build unit tests |
| `-DWERROR=ON/OFF` | `OFF` | Treat compiler warnings as errors (used in CI) |
| `-DSANITIZERS=ON/OFF` | `OFF` | Enable AddressSanitizer + UndefinedBehaviorSanitizer |
| `-DNEURIPLO_TASKS_WITH_STB=ON/OFF` | `ON` | Build the optional `neuriplo-tasks::vision-stb` image I/O target |

### Format Code (Optional)

Install clang-format if needed:
```bash
sudo apt-get install -y clang-format-21
```

Check for formatting issues without modifying files:
```bash
find src include tests \( -name '*.cpp' -o -name '*.hpp' \) | xargs clang-format-21 --dry-run --Werror
```

Apply formatting in place:
```bash
find src include tests \( -name '*.cpp' -o -name '*.hpp' \) | xargs clang-format-21 -i
```

Configuration: `.clang-format` at the project root.

### Static Analysis — clang-tidy (Optional)

Install clang-tidy if needed:
```bash
sudo apt-get install -y clang-tidy-18
```

`compile_commands.json` is enabled by default via `CMAKE_EXPORT_COMPILE_COMMANDS` in `CMakeLists.txt`. Run clang-tidy on all project sources:
```bash
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
find src -name '*.cpp' | xargs clang-tidy-18 -p build
```

Configuration: `.clang-tidy` at the project root.

> **Note:** Never blindly apply `--fix` — some checks (e.g. `modernize-pass-by-value`) change function signatures and break link-time compatibility with already-compiled objects. Always do a clean build after applying fixes.

### Static Analysis — cppcheck (Optional)

Install cppcheck if needed:
```bash
sudo apt-get install -y cppcheck
```

Run flow-based static analysis:
```bash
cppcheck --enable=warning --std=c++17 \
  --suppress=missingIncludeSystem \
  --suppress=unmatchedSuppression \
  --error-exitcode=1 \
  -I include src/
```

### Sanitizers (Optional)

Build with AddressSanitizer and UndefinedBehaviorSanitizer enabled. Use a separate build directory to keep sanitizer and release builds independent:

```bash
cmake -S . -B build-san \
  -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_TESTS=ON \
  -DSANITIZERS=ON

cmake --build build-san --parallel

# Run tests under sanitizers:
ctest --test-dir build-san --output-on-failure
```

Sanitizers catch memory errors, use-after-free, undefined behavior, and integer overflow at runtime with minimal code changes.

### Valgrind (Optional)

Build tests in Debug mode and run every test binary under Valgrind:

```bash
sudo apt-get install -y valgrind

cmake -S . -B build-valgrind -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTS=ON
cmake --build build-valgrind --parallel

for test_bin in build-valgrind/tests/test_*; do
  [ -x "$test_bin" ] || continue
  valgrind \
    --error-exitcode=1 \
    --leak-check=full \
    --show-leak-kinds=definite,indirect \
    --errors-for-leak-kinds=definite,indirect \
    --track-origins=yes \
    --num-callers=25 \
    "$test_bin"
done
```

CI runs this as a separate code-quality job.

### Pre-commit (Optional)

[pre-commit](https://pre-commit.com/) runs `clang-format` and `cppcheck` automatically on every commit:

```bash
pip install pre-commit
pre-commit install          # install the git hook
pre-commit run --all-files  # run manually on all files
```

### Strict Compilation (Optional)

To treat all compiler warnings as errors (as CI does), pass `-DWERROR=ON`:

```bash
cmake -S . -B build -DWERROR=ON
cmake --build build
```

## Code Quality Tools

| Tool | Purpose | How to run |
|------|---------|------------|
| `clang-format-21` | Code formatting | `find src include tests \( -name '*.cpp' -o -name '*.hpp' \) \| xargs clang-format-21 -i` |
| `clang-tidy-18` | Static analysis (AST-based) | `find src -name '*.cpp' \| xargs clang-tidy-18 -p build` |
| `cppcheck` | Static analysis (flow-based) | `cppcheck --enable=warning --std=c++17 -I include src/` |
| ASan + UBSan | Runtime memory/UB detection | `-DSANITIZERS=ON` at configure time |
| Valgrind | Runtime leak/error detection | `build-valgrind` + `valgrind --error-exitcode=1 ...` |
| pre-commit | Automates format + cppcheck on commit | `pre-commit install` |

## License

MIT License

