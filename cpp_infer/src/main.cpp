#include "amr_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/**
 * @brief 轻量级 NumPy .npy (float32, shape (2, 128) 或 (1, 2, 128)) 读取器。
 */
std::vector<float> load_npy_float32_2x128(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("无法打开 .npy 文件: " + path);
    }

    char magic[6]{};
    ifs.read(magic, 6);
    if (ifs.gcount() != 6 || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("无效的 .npy 文件头: " + path);
    }

    uint8_t ver[2]{};
    ifs.read(reinterpret_cast<char*>(ver), 2);
    uint32_t header_len = 0;
    if (ver[0] == 1) {
        uint16_t len16 = 0;
        ifs.read(reinterpret_cast<char*>(&len16), 2);
        header_len = len16;
    } else if (ver[0] == 2 || ver[0] == 3) {
        ifs.read(reinterpret_cast<char*>(&header_len), 4);
    } else {
        throw std::runtime_error("不支持的 .npy 版本号");
    }

    std::string header(header_len, '\0');
    ifs.read(header.data(), header_len);
    if (header.find("<f4") == std::string::npos && header.find("float32") == std::string::npos) {
        throw std::runtime_error(".npy 数据类型必须为 float32 (<f4)");
    }
    if (header.find("(2, 128)") == std::string::npos && header.find("(1, 2, 128)") == std::string::npos) {
        throw std::runtime_error(".npy 形状必须为 (2, 128) 或 (1, 2, 128)");
    }

    std::vector<float> data(amr::kInputSize);
    ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (ifs.gcount() != static_cast<std::streamsize>(data.size() * sizeof(float))) {
        throw std::runtime_error(".npy 数据字节长度不足");
    }
    return data;
}

double percentile_sorted(const std::vector<double>& sorted_vals, double pct) {
    if (sorted_vals.empty()) {
        return 0.0;
    }
    const double idx = (pct / 100.0) * static_cast<double>(sorted_vals.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(lo + 1, sorted_vals.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        std::string model_path = "weights/pet_cgdnn_fp32.onnx";
        std::string sample_path = "data/sample_iq/QPSK_10dB.npy";
        int warmup = 200;
        int iters = 2000;
        bool stream_demo = false;
        bool json_mode = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--model" && i + 1 < argc) {
                model_path = argv[++i];
            } else if (arg == "--sample" && i + 1 < argc) {
                sample_path = argv[++i];
            } else if (arg == "--warmup" && i + 1 < argc) {
                warmup = std::stoi(argv[++i]);
            } else if (arg == "--iters" && i + 1 < argc) {
                iters = std::stoi(argv[++i]);
            } else if (arg == "--stream_demo") {
                stream_demo = true;
            } else if (arg == "--json") {
                json_mode = true;
            } else {
                std::cerr << "未知或残缺参数: " << arg << "\n";
                return 2;
            }
        }

        const std::vector<float> iq_sample = load_npy_float32_2x128(sample_path);
        amr::AMREngine engine(model_path, 1);

        for (int i = 0; i < warmup; ++i) {
            (void)engine.infer_one(iq_sample.data());
        }

        std::vector<double> latencies_ms;
        latencies_ms.reserve(static_cast<size_t>(iters));
        amr::InferResult last_res;

        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            last_res = engine.infer_one(iq_sample.data());
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            latencies_ms.push_back(ms);
        }

        const double sum_ms = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
        const double mean_ms = sum_ms / static_cast<double>(latencies_ms.size());
        std::sort(latencies_ms.begin(), latencies_ms.end());
        const double p50_ms = percentile_sorted(latencies_ms, 50.0);
        const double p95_ms = percentile_sorted(latencies_ms, 95.0);
        const double p99_ms = percentile_sorted(latencies_ms, 99.0);
        const double throughput = 1000.0 / mean_ms;

        if (json_mode) {
            std::cout << std::fixed << std::setprecision(6)
                      << "{\"pred_label\":\"" << last_res.pred_label
                      << "\",\"confidence\":" << last_res.confidence
                      << ",\"mean_ms\":" << mean_ms
                      << ",\"p50_ms\":" << p50_ms
                      << ",\"p95_ms\":" << p95_ms
                      << ",\"p99_ms\":" << p99_ms
                      << ",\"throughput_fps\":" << throughput << "}\n";
            return 0;
        }

        std::cout << "[C++17 ONNX Runtime] 模型: " << model_path << " | 样本: " << sample_path << "\n";
        std::cout << std::fixed << std::setprecision(4)
                  << "  预测类别: " << last_res.pred_label
                  << " (置信度: " << (last_res.confidence * 100.0f) << "%)\n"
                  << "  单线程单样本耗时 (" << iters << " 次): "
                  << "Mean=" << mean_ms << " ms | "
                  << "P50=" << p50_ms << " ms | "
                  << "P95=" << p95_ms << " ms | "
                  << "P99=" << p99_ms << " ms | "
                  << std::setprecision(1) << "吞吐=" << throughput << " Frames/s\n";

        if (stream_demo) {
            // 构造 4 帧拼接而成的 512 点连续 I/Q 流，按 stride=64 滑动窗口检测
            std::vector<float> stream_i;
            std::vector<float> stream_q;
            stream_i.reserve(amr::kSeqLen * 4);
            stream_q.reserve(amr::kSeqLen * 4);
            for (int rep = 0; rep < 4; ++rep) {
                stream_i.insert(stream_i.end(), iq_sample.begin(), iq_sample.begin() + amr::kSeqLen);
                stream_q.insert(stream_q.end(), iq_sample.begin() + amr::kSeqLen, iq_sample.end());
            }
            const auto windows = engine.infer_stream(stream_i.data(), stream_q.data(), stream_i.size(), 64);
            std::cout << "  [滑动窗口流式检测] 总采样点=" << stream_i.size()
                      << ", 窗口=128, 步长=64, 输出窗口数=" << windows.size() << "\n";
            for (const auto& w : windows) {
                std::cout << "    offset=" << std::setw(3) << w.start_idx
                          << " -> " << w.pred_label
                          << " (" << std::fixed << std::setprecision(2) << (w.confidence * 100.0f) << "%)\n";
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[错误] " << ex.what() << "\n";
        return 1;
    }
}
