#include "neuriplo/tasks/object_detection/detection_preprocessor.hpp"
#include "neuriplo/tasks/object_detection/object_detection_task.hpp"
#include "neuriplo/tasks/object_detection/yolo_postprocessor.hpp"
#include "vision_test_utils.hpp"

#include <gtest/gtest.h>
#include <type_traits>

using namespace neuriplo_tasks;

// Locks README §1 direct-usage example to the API: the documented
// DetectionPreprocessor name must exist and the documented 4-arg
// YoloPostprocessor constructor must compile and behave.
TEST(YoloDirect, DetectionPreprocessorAliasMatchesYoloPreprocessor) {
    static_assert(std::is_same<DetectionPreprocessor, YoloPreprocessor>::value,
                  "DetectionPreprocessor must alias YoloPreprocessor");

    DetectionPreprocessor via_alias(vision::Size(640, 640));
    YoloPreprocessor canonical(vision::Size(640, 640));

    Image image = vision_test::makeImage(320, 240, 3, 128);
    auto from_alias = via_alias.preprocess(image.view());
    auto from_canonical = canonical.preprocess(image.view());

    EXPECT_FALSE(from_alias.empty());
    EXPECT_EQ(from_alias, from_canonical);
}

TEST(YoloDirect, PreprocessVectorOfImages) {
    DetectionPreprocessor yolo_prep(vision::Size(640, 640));
    Image image = vision_test::makeImage(320, 240, 3, 64);

    auto preprocessed = yolo_prep.preprocess({image});

    ASSERT_EQ(preprocessed.size(), 1U);
    EXPECT_FALSE(preprocessed[0].empty());
    // NCHW float32 3x640x640
    EXPECT_EQ(preprocessed[0].size(), static_cast<size_t>(3 * 640 * 640 * sizeof(float)));
}

TEST(YoloDirect, YoloPostprocessorDocumentedConstructor) {
    // Exact form documented in README §1 (model type, input size, conf, NMS).
    YoloPostprocessor postprocessor(ObjectDetectionTask::ModelType::YOLO_STANDARD, vision::Size(640, 640), 0.25f,
                                    0.45f);

    // Empty inference output decodes to no detections.
    std::vector<Tensor> empty_tensors;
    auto empty_detections = postprocessor.postprocess(empty_tensors, vision::Size(640, 480));
    EXPECT_TRUE(empty_detections.empty());

    // One high-confidence YOLOv8 row: [1, 4 + 80, N] in input pixels.
    // Layout is channels-outer, anchors-inner: index = c * N + i.
    constexpr int kClasses = 80;
    constexpr int kBoxes = 100;
    constexpr int kChannels = 4 + kClasses;
    std::vector<TensorElement> output(static_cast<size_t>(kChannels * kBoxes), TensorElement{0.0f});
    output[0 * kBoxes + 0] = TensorElement{320.0f};
    output[1 * kBoxes + 0] = TensorElement{240.0f};
    output[2 * kBoxes + 0] = TensorElement{100.0f};
    output[3 * kBoxes + 0] = TensorElement{150.0f};
    output[4 * kBoxes + 0] = TensorElement{0.95f};
    std::vector<Tensor> tensors{Tensor(output, {1, kChannels, kBoxes})};

    auto detections = postprocessor.postprocess(tensors, vision::Size(640, 480));
    ASSERT_EQ(detections.size(), 1U);
    EXPECT_EQ(detections[0].class_id, 0);
    EXPECT_GT(detections[0].class_confidence, 0.9f);
}
