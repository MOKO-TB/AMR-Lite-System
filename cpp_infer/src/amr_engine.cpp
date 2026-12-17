#include "amr_engine.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace amr {

namespace {

#ifdef _WIN32
std::wstring utf8_to_wstring(const std::string& utf8) {
    if (utf8.empty()) {
        return {};
    }
    int len = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), static_cast<int>(utf8.size()), nullptr, 0);
    if (len <= 0) {
        return std::wstring(utf8.begin(), utf8.end());
    }
    std::wstring out(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), static_cast<int>(utf8.size()), out.data(), len);
    return out;
}
#endif

}  // namespace

AMREngine::AMREngine(const std::string& model_path, int intra_threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "amr_infer"),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(intra_threads);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
    std::wstring wpath = utf8_to_wstring(model_path);
    session_ = Ort::Session(env_, wpath.c_str(), opts);
#else
    session_ = Ort::Session(env_, model_path.c_str(), opts);
#endif

    Ort::AllocatorWithDefaultOptions allocator;
    auto in_alloc = session_.GetInputNameAllocated(0, allocator);
    auto out_alloc = session_.GetOutputNameAllocated(0, allocator);
    input_name_ = in_alloc.get();
    output_name_ = out_alloc.get();

    const std::array<int64_t, 3> input_shape = {1, static_cast<int64_t>(kChannels), static_cast<int64_t>(kSeqLen)};
    const std::array<int64_t, 2> output_shape = {1, static_cast<int64_t>(kNumClasses)};

    input_tensor_ = Ort::Value::CreateTensor<float>(
        mem_info_, input_buf_.data(), input_buf_.size(), input_shape.data(), input_shape.size()
    );
    output_tensor_ = Ort::Value::CreateTensor<float>(
        mem_info_, output_buf_.data(), output_buf_.size(), output_shape.data(), output_shape.size()
    );
}

void AMREngine::normalize_iq_l2(const float* raw_iq, float* norm_iq, size_t n) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(raw_iq[i]);
        sum_sq += v * v;
    }
    const float denom = static_cast<float>(std::sqrt(sum_sq)) + kL2Eps;
    const float inv_denom = 1.0f / denom;
    for (size_t i = 0; i < n; ++i) {
        norm_iq[i] = raw_iq[i] * inv_denom;
    }
}

void AMREngine::normalize_iq_split_l2(
    const float* raw_i,
    const float* raw_q,
    float* norm_iq,
    size_t seq_len
) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < seq_len; ++i) {
        const double vi = static_cast<double>(raw_i[i]);
        const double vq = static_cast<double>(raw_q[i]);
        sum_sq += vi * vi + vq * vq;
    }
    const float denom = static_cast<float>(std::sqrt(sum_sq)) + kL2Eps;
    const float inv_denom = 1.0f / denom;
    for (size_t i = 0; i < seq_len; ++i) {
        norm_iq[i] = raw_i[i] * inv_denom;
        norm_iq[seq_len + i] = raw_q[i] * inv_denom;
    }
}

InferResult AMREngine::run_bound_session() {
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};

    session_.Run(run_options_, input_names, &input_tensor_, 1, output_names, &output_tensor_, 1);

    InferResult res;
    res.logits = output_buf_;

    float max_logit = res.logits[0];
    for (size_t i = 1; i < kNumClasses; ++i) {
        if (res.logits[i] > max_logit) {
            max_logit = res.logits[i];
        }
    }

    float exp_sum = 0.0f;
    for (size_t i = 0; i < kNumClasses; ++i) {
        const float e = std::exp(res.logits[i] - max_logit);
        res.probs[i] = e;
        exp_sum += e;
    }

    int best_idx = 0;
    float best_prob = -1.0f;
    const float inv_sum = 1.0f / exp_sum;
    for (size_t i = 0; i < kNumClasses; ++i) {
        res.probs[i] *= inv_sum;
        if (res.probs[i] > best_prob) {
            best_prob = res.probs[i];
            best_idx = static_cast<int>(i);
        }
    }

    res.pred_idx = best_idx;
    res.pred_label = kModClasses[static_cast<size_t>(best_idx)];
    res.confidence = best_prob;
    return res;
}

InferResult AMREngine::infer_one(const float* raw_iq_2x128) {
    normalize_iq_l2(raw_iq_2x128, input_buf_.data(), kInputSize);
    return run_bound_session();
}

InferResult AMREngine::infer_one_split(const float* raw_i, const float* raw_q) {
    normalize_iq_split_l2(raw_i, raw_q, input_buf_.data(), kSeqLen);
    return run_bound_session();
}

std::vector<StreamWindowResult> AMREngine::infer_stream(
    const float* raw_i,
    const float* raw_q,
    size_t total_len,
    size_t stride
) {
    if (stride == 0) {
        throw std::invalid_argument("stride 必须大于 0");
    }
    std::vector<StreamWindowResult> results;
    if (total_len < kSeqLen) {
        return results;
    }

    results.reserve((total_len - kSeqLen) / stride + 1);
    for (size_t start = 0; start + kSeqLen <= total_len; start += stride) {
        InferResult r = infer_one_split(raw_i + start, raw_q + start);
        results.push_back(StreamWindowResult{start, r.pred_idx, r.pred_label, r.confidence});
    }
    return results;
}

}  // namespace amr
