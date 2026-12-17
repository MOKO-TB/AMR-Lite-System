#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace amr {

inline constexpr size_t kNumClasses = 11;
inline constexpr size_t kChannels = 2;
inline constexpr size_t kSeqLen = 128;
inline constexpr size_t kInputSize = kChannels * kSeqLen;
inline constexpr float kL2Eps = 1e-8f;

inline const std::array<const char*, kNumClasses> kModClasses = {
    "8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK",
    "GFSK", "PAM4", "QAM16", "QAM64", "QPSK", "WBFM"
};

/**
 * @brief 单帧 I/Q 信号推理结果结构体。
 */
struct InferResult {
    int pred_idx = -1;
    std::string pred_label;
    float confidence = 0.0f;
    std::array<float, kNumClasses> probs{};
    std::array<float, kNumClasses> logits{};
};

/**
 * @brief 连续 I/Q 数据流滑动窗口检测结果。
 */
struct StreamWindowResult {
    size_t start_idx = 0;
    int pred_idx = -1;
    std::string pred_label;
    float confidence = 0.0f;
};

/**
 * @brief 基于 ONNX Runtime C++ API 的轻量级调制识别推理引擎（预分配固定 Buffer，单帧推理零堆内存分配）。
 */
class AMREngine {
public:
    explicit AMREngine(const std::string& model_path, int intra_threads = 1);

    /**
     * @brief 对单条 (2, 128) I/Q 信号执行单样本 L2 能量归一化。
     */
    static void normalize_iq_l2(const float* raw_iq, float* norm_iq, size_t n = kInputSize);

    /**
     * @brief 执行单帧 (2, 128) 实时推理（复用预分配输入/输出 Tensor）。
     */
    InferResult infer_one(const float* raw_iq_2x128);

    /**
     * @brief 对连续 I/Q 信号流按固定步长做滑动窗口识别。
     */
    std::vector<StreamWindowResult> infer_stream(
        const float* raw_i,
        const float* raw_q,
        size_t total_len,
        size_t stride = 64
    );

private:
    Ort::Env env_;
    Ort::Session session_{nullptr};
    Ort::MemoryInfo mem_info_{nullptr};
    Ort::RunOptions run_options_{nullptr};

    std::string input_name_;
    std::string output_name_;

    // 预分配固定长度输入/输出缓冲区与复用 Ort::Value
    std::array<float, kInputSize> input_buf_{};
    std::array<float, kNumClasses> output_buf_{};
    Ort::Value input_tensor_{nullptr};
    Ort::Value output_tensor_{nullptr};
};

}  // namespace amr
