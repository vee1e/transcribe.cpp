#include "ane_encoder.h"

#include "transcribe-log.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace transcribe::parakeet {

namespace {

inline int sub2(int n) {
    return (n - 1) / 2 + 1;
}

inline void f32_to_f16_row(const float * src, __fp16 * dst, int n) {
    int i = 0;
#if defined(__aarch64__) || defined(__arm64__)
    for (; i + 7 < n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1_f16(dst + i, lo);
        vst1_f16(dst + i + 4, hi);
    }
    for (; i + 3 < n; i += 4) {
        vst1_f16(dst + i, vcvt_f16_f32(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = static_cast<__fp16>(src[i]);
    }
}

struct AneBucket {
    int                           T        = 0;
    MLModel *                     model    = nil;
    MLMultiArray *                mel      = nil;
    MLMultiArray *                pe_mask1 = nil;
    MLMultiArray *                pe_mask2 = nil;
    MLMultiArray *                pe_mask3 = nil;
    MLMultiArray *                valid    = nil;
    MLMultiArray *                attn     = nil;
    MLDictionaryFeatureProvider * provider = nil;
    NSInteger                     mel_row_stride = 0;
    std::mutex                    mtx;

    ~AneBucket() {
        @autoreleasepool {
            provider = nil;
            mel      = nil;
            pe_mask1 = nil;
            pe_mask2 = nil;
            pe_mask3 = nil;
            valid    = nil;
            attn     = nil;
            model    = nil;
        }
    }
};

MLMultiArray * make_f16_array(NSArray<NSNumber *> * shape, NSError ** err) {
    return [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:err];
}

}  // namespace

struct ParakeetAneEncoder::Impl {
    int                                      n_mels  = 0;
    int                                      joint_h = 0;
    std::vector<std::unique_ptr<AneBucket>>  buckets;

    bool run_bucket(AneBucket & b,
                    const float * mel_ft,
                    int           T_mel_total,
                    int           mel_col_offset,
                    int           mel_cols,
                    float *       dst_enc_proj,
                    int           dst_frame_start,
                    int           keep_start,
                    int           keep_end,
                    int           valid_frames_override = -1) {
        std::lock_guard<std::mutex> lock(b.mtx);
        @autoreleasepool {
            const int T       = b.T;
            const int Tmel    = 8 * T;
            const int n_c     = std::min(mel_cols, Tmel);
            const int t1      = std::min(sub2(n_c), 4 * T);
            const int t2      = std::min(sub2(t1), 2 * T);
            const int t3      = std::min(sub2(t2), T);
            const int valid_n = (valid_frames_override >= 0) ? std::min(valid_frames_override, t3) : t3;

            // Fill mel [1, 1, n_mels, 8*T] directly row-by-row (zero transpose!).
            auto * mel_ptr = static_cast<__fp16 *>(b.mel.dataPointer);
            const NSInteger row_stride = b.mel_row_stride;
            const int pad_cols = Tmel - n_c;
            for (int m = 0; m < n_mels; ++m) {
                const float * src = mel_ft + static_cast<size_t>(m) * static_cast<size_t>(T_mel_total) + mel_col_offset;
                __fp16 *      dst = mel_ptr + static_cast<size_t>(m) * static_cast<size_t>(row_stride);
                f32_to_f16_row(src, dst, n_c);
                if (pad_cols > 0) {
                    std::memset(dst + n_c, 0, static_cast<size_t>(pad_cols) * sizeof(__fp16));
                }
            }

            // Fill 1D masks (tiny: <= 4*T halfs).
            auto fill_bin = [](MLMultiArray * arr, int valid_n, int total_n, __fp16 v_valid, __fp16 v_pad) {
                auto * p = static_cast<__fp16 *>(arr.dataPointer);
                for (int i = 0; i < valid_n; ++i) {
                    p[i] = v_valid;
                }
                for (int i = valid_n; i < total_n; ++i) {
                    p[i] = v_pad;
                }
            };
            const __fp16 kOne  = static_cast<__fp16>(1.0f);
            const __fp16 kZero = static_cast<__fp16>(0.0f);
            const __fp16 kNeg  = static_cast<__fp16>(-10000.0f);
            fill_bin(b.pe_mask1, t1, 4 * T, kOne, kZero);
            fill_bin(b.pe_mask2, t2, 2 * T, kOne, kZero);
            fill_bin(b.pe_mask3, t3, T, kOne, kZero);
            fill_bin(b.valid, valid_n, T, kOne, kZero);
            fill_bin(b.attn, valid_n, T, kZero, kNeg);

            NSError * err = nil;
            id<MLFeatureProvider> out_fp = [b.model predictionFromFeatures:b.provider error:&err];
            if (out_fp == nil || err != nil) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet ANE: prediction failed for T=%d: %s", T,
                        err ? err.localizedDescription.UTF8String : "unknown");
                return false;
            }

            MLFeatureValue * out_val = [out_fp featureValueForName:@"enc_proj"];
            if (out_val == nil || out_val.multiArrayValue == nil) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet ANE: missing output 'enc_proj'");
                return false;
            }
            MLMultiArray * out_arr = out_val.multiArrayValue;
            // out_arr has shape [1, joint_h, 1, T]. Convert [keep_start..keep_end)
            // to row-major float32 [frame, joint_h].
            const NSInteger c_stride = [out_arr.strides[1] integerValue];
            const NSInteger t_stride = [out_arr.strides[3] integerValue];
            const int       k0       = std::max(0, keep_start);
            const int       k1       = std::min(t3, keep_end);

            if (out_arr.dataType == MLMultiArrayDataTypeFloat16) {
                const auto * src = static_cast<const __fp16 *>(out_arr.dataPointer);
                const int    n_t = k1 - k0;
                if (t_stride == 1 && n_t > 0) {
                    // Contiguous-source transpose with NEON fp16->fp32 conversion
                    for (int c = 0; c < joint_h; ++c) {
                        const __fp16 * row = src + static_cast<size_t>(c) * static_cast<size_t>(c_stride) + k0;
                        float *        col = dst_enc_proj + static_cast<size_t>(dst_frame_start) *
                                                                static_cast<size_t>(joint_h) +
                                             c;
                        int dt = 0;
#if defined(__aarch64__) || defined(__arm64__)
                        for (; dt + 3 < n_t; dt += 4) {
                            float32x4_t v = vcvt_f32_f16(vld1_f16(row + dt));
                            col[static_cast<size_t>(dt + 0) * static_cast<size_t>(joint_h)] = vgetq_lane_f32(v, 0);
                            col[static_cast<size_t>(dt + 1) * static_cast<size_t>(joint_h)] = vgetq_lane_f32(v, 1);
                            col[static_cast<size_t>(dt + 2) * static_cast<size_t>(joint_h)] = vgetq_lane_f32(v, 2);
                            col[static_cast<size_t>(dt + 3) * static_cast<size_t>(joint_h)] = vgetq_lane_f32(v, 3);
                        }
#endif
                        for (; dt < n_t; ++dt) {
                            col[static_cast<size_t>(dt) * static_cast<size_t>(joint_h)] = static_cast<float>(row[dt]);
                        }
                    }
                } else {
                    for (int t = k0; t < k1; ++t) {
                        float * dst = dst_enc_proj + static_cast<size_t>(dst_frame_start + (t - k0)) *
                                                         static_cast<size_t>(joint_h);
                        const __fp16 * col = src + static_cast<size_t>(t) * static_cast<size_t>(t_stride);
                        for (int c = 0; c < joint_h; ++c) {
                            dst[c] = static_cast<float>(col[static_cast<size_t>(c) * static_cast<size_t>(c_stride)]);
                        }
                    }
                }
            } else if (out_arr.dataType == MLMultiArrayDataTypeFloat32) {
                const auto * src = static_cast<const float *>(out_arr.dataPointer);
                for (int t = k0; t < k1; ++t) {
                    float * dst = dst_enc_proj + static_cast<size_t>(dst_frame_start + (t - k0)) *
                                                     static_cast<size_t>(joint_h);
                    const float * col = src + static_cast<size_t>(t) * static_cast<size_t>(t_stride);
                    for (int c = 0; c < joint_h; ++c) {
                        dst[c] = col[static_cast<size_t>(c) * static_cast<size_t>(c_stride)];
                    }
                }
            } else {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet ANE: unexpected enc_proj dtype %ld",
                        static_cast<long>(out_arr.dataType));
                return false;
            }
            return true;
        }
    }
};

ParakeetAneEncoder::ParakeetAneEncoder()  = default;
ParakeetAneEncoder::~ParakeetAneEncoder() = default;

bool ParakeetAneEncoder::ready() const {
    return impl != nullptr && !impl->buckets.empty();
}

bool ParakeetAneEncoder::load(const std::string & ane_dir, int n_mels, int joint_h) {
    namespace fs = std::filesystem;
    if (ane_dir.empty() || !fs::exists(ane_dir) || !fs::is_directory(ane_dir)) {
        return false;
    }

    std::vector<std::pair<int, std::string>> found;
    std::error_code                          ec;
    for (const auto & entry : fs::directory_iterator(ane_dir, ec)) {
        if (!entry.is_directory()) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (name.size() > 10 && name[0] == 'T' && name.substr(name.size() - 9) == ".mlmodelc") {
            const std::string num_s = name.substr(1, name.size() - 10);
            char *            endp  = nullptr;
            const long        t_val = std::strtol(num_s.c_str(), &endp, 10);
            if (endp != num_s.c_str() && *endp == '\0' && t_val >= 16 && t_val <= 2048) {
                found.emplace_back(static_cast<int>(t_val), entry.path().string());
            }
        }
    }
    if (found.empty()) {
        return false;
    }
    std::sort(found.begin(), found.end());

    auto new_impl     = std::make_unique<Impl>();
    new_impl->n_mels  = n_mels;
    new_impl->joint_h = joint_h;

    @autoreleasepool {
        MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits           = MLComputeUnitsCPUAndNeuralEngine;

        for (const auto & [T, path] : found) {
            NSString * ns_path = [NSString stringWithUTF8String:path.c_str()];
            NSURL *    url     = [NSURL fileURLWithPath:ns_path];
            NSError *  err     = nil;
            MLModel *  model   = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
            if (model == nil || err != nil) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet ANE: failed to load %s: %s", path.c_str(),
                        err ? err.localizedDescription.UTF8String : "unknown");
                continue;
            }

            auto b   = std::make_unique<AneBucket>();
            b->T     = T;
            b->model = model;
            b->mel      = make_f16_array(@[ @1, @1, @(n_mels), @(8 * T) ], &err);
            b->pe_mask1 = make_f16_array(@[ @1, @1, @1, @(4 * T) ], &err);
            b->pe_mask2 = make_f16_array(@[ @1, @1, @1, @(2 * T) ], &err);
            b->pe_mask3 = make_f16_array(@[ @1, @1, @1, @(T) ], &err);
            b->valid    = make_f16_array(@[ @1, @1, @1, @(T) ], &err);
            b->attn     = make_f16_array(@[ @1, @1, @1, @(T) ], &err);
            if (!b->mel || !b->pe_mask1 || !b->pe_mask2 || !b->pe_mask3 || !b->valid || !b->attn) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet ANE: MLMultiArray alloc failed for T=%d", T);
                continue;
            }
            b->mel_row_stride = [b->mel.strides[2] integerValue];

            NSDictionary<NSString *, id> * dict = @{
                @"mel" : b->mel,
                @"pe_mask1" : b->pe_mask1,
                @"pe_mask2" : b->pe_mask2,
                @"pe_mask3" : b->pe_mask3,
                @"valid_mask" : b->valid,
                @"attn_mask" : b->attn,
            };
            b->provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&err];
            if (b->provider == nil || err != nil) {
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "parakeet ANE: feature provider failed for T=%d", T);
                continue;
            }

            // Warm up once at load so the very first transcription runs at peak ANE speed.
            std::memset(b->mel.dataPointer, 0,
                        static_cast<size_t>(n_mels) * static_cast<size_t>(b->mel_row_stride) * sizeof(__fp16));
            std::memset(b->pe_mask1.dataPointer, 0, static_cast<size_t>(4 * T) * sizeof(__fp16));
            std::memset(b->pe_mask2.dataPointer, 0, static_cast<size_t>(2 * T) * sizeof(__fp16));
            std::memset(b->pe_mask3.dataPointer, 0, static_cast<size_t>(T) * sizeof(__fp16));
            std::memset(b->valid.dataPointer, 0, static_cast<size_t>(T) * sizeof(__fp16));
            std::memset(b->attn.dataPointer, 0, static_cast<size_t>(T) * sizeof(__fp16));
            (void) [b->model predictionFromFeatures:b->provider error:&err];

            new_impl->buckets.push_back(std::move(b));
        }
    }

    if (new_impl->buckets.empty()) {
        return false;
    }

    std::string list;
    for (size_t i = 0; i < new_impl->buckets.size(); ++i) {
        if (i > 0) {
            list += ",";
        }
        list += "T" + std::to_string(new_impl->buckets[i]->T);
    }
    log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "parakeet ANE: loaded %zu buckets (%s) from %s",
            new_impl->buckets.size(), list.c_str(), ane_dir.c_str());

    impl = std::move(new_impl);
    return true;
}

bool ParakeetAneEncoder::encode(const float *        mel_ft,
                                int                  T_mel,
                                std::vector<float> & out_enc_proj,
                                int &                out_T_enc,
                                bool (*should_abort)(void *),
                                void * abort_ud,
                                bool * aborted) {
    if (aborted != nullptr) {
        *aborted = false;
    }
    if (!ready() || mel_ft == nullptr || T_mel <= 0) {
        return false;
    }

    const int T_enc = sub2(sub2(sub2(T_mel)));
    if (T_enc <= 0) {
        return false;
    }
    out_T_enc = T_enc;
    out_enc_proj.resize(static_cast<size_t>(T_enc) * static_cast<size_t>(impl->joint_h));

    // Fast path: single bucket covers the entire clip.
    for (auto & bp : impl->buckets) {
        if (T_enc <= bp->T) {
            if (should_abort != nullptr && should_abort(abort_ud)) {
                if (aborted != nullptr) {
                    *aborted = true;
                }
                return false;
            }
            return impl->run_bucket(*bp, mel_ft, T_mel, /*mel_col_offset=*/0, /*mel_cols=*/T_mel,
                                    out_enc_proj.data(), /*dst_frame_start=*/0, /*keep_start=*/0, /*keep_end=*/T_enc);
        }
    }

    // Chunked path for clips longer than the largest bucket:
    // overlapping windows with midpoint stitching (overlap = 16 frames = 1.28 s).
    AneBucket & big     = *impl->buckets.back();
    const int   T_win   = big.T;
    const int   overlap = std::min(16, T_win / 4);
    const int   stride  = T_win - overlap;

    int win_start = 0;
    while (win_start < T_enc) {
        if (should_abort != nullptr && should_abort(abort_ud)) {
            if (aborted != nullptr) {
                *aborted = true;
            }
            return false;
        }
        const int mel_start = win_start * 8;
        const int mel_end   = std::min(T_mel, (win_start + T_win) * 8);
        const int local_T   = sub2(sub2(sub2(mel_end - mel_start)));
        const int is_first  = (win_start == 0) ? 1 : 0;
        const int is_last   = (win_start + T_win >= T_enc) ? 1 : 0;

        const int keep_l = is_first ? 0 : (overlap / 2);
        const int keep_r = is_last ? std::min(local_T, T_enc - win_start) : (T_win - overlap / 2);

        AneBucket * win_bucket = &big;
        if (is_last) {
            for (auto & bp : impl->buckets) {
                if (local_T <= bp->T) {
                    win_bucket = bp.get();
                    break;
                }
            }
        }

        if (keep_r > keep_l) {
            if (!impl->run_bucket(*win_bucket, mel_ft, T_mel, mel_start, mel_end - mel_start, out_enc_proj.data(),
                                  /*dst_frame_start=*/win_start + keep_l, keep_l, keep_r)) {
                return false;
            }
        }
        if (is_last) {
            break;
        }
        win_start += stride;
    }

    return true;
}

bool ParakeetAneEncoder::encode_buffered(const float *        mel_ft,
                                         int                  T_mel,
                                         int                  valid_frames,
                                         std::vector<float> & out_enc_proj,
                                         int &                out_T_enc) {
    if (!ready() || mel_ft == nullptr || T_mel <= 0) {
        return false;
    }

    const int T_enc = sub2(sub2(sub2(T_mel)));
    if (T_enc <= 0) {
        return false;
    }
    for (auto & bp : impl->buckets) {
        if (T_enc <= bp->T) {
            out_T_enc = T_enc;
            out_enc_proj.resize(static_cast<size_t>(T_enc) * static_cast<size_t>(impl->joint_h));
            return impl->run_bucket(*bp, mel_ft, T_mel, /*mel_col_offset=*/0, /*mel_cols=*/T_mel,
                                    out_enc_proj.data(), /*dst_frame_start=*/0, /*keep_start=*/0, /*keep_end=*/T_enc,
                                    /*valid_frames_override=*/valid_frames);
        }
    }
    return false;
}

bool ParakeetAneEncoder::prewarm_bucket(int target_T) {
    if (!ready()) {
        return false;
    }
    AneBucket * chosen = impl->buckets.back().get();
    if (target_T <= 0) {
        chosen = impl->buckets.front().get();
    } else if (target_T > 1) {
        for (auto & bp : impl->buckets) {
            if (bp->T >= target_T) {
                chosen = bp.get();
                break;
            }
        }
    }
    AneBucket & b = *chosen;
    std::lock_guard<std::mutex> lock(b.mtx);
    @autoreleasepool {
        NSError * err = nil;
        id<MLFeatureProvider> out_fp = [b.model predictionFromFeatures:b.provider error:&err];
        return out_fp != nil && err == nil;
    }
}

std::string resolve_parakeet_ane_dir(const std::string & gguf_path) {
    namespace fs = std::filesystem;
    if (const char * env = std::getenv("TRANSCRIBE_PARAKEET_ANE_DIR"); env != nullptr) {
        std::string s(env);
        if (s == "0" || s == "off" || s == "false" || s == "none") {
            return {};
        }
        if (!s.empty() && fs::exists(s) && fs::is_directory(s)) {
            return s;
        }
    }
    if (gguf_path.empty()) {
        return {};
    }
    std::error_code ec;
    const fs::path  p(gguf_path);
    const fs::path  dir = p.parent_path();

    // 1. Exact stem sibling: e.g. foo-Q8_0.gguf -> foo-Q8_0.ane
    const fs::path stem_ane = dir / (p.stem().string() + ".ane");
    if (fs::exists(stem_ane, ec) && fs::is_directory(stem_ane, ec)) {
        return stem_ane.string();
    }

    // 2. Quant-stripped sibling: e.g. parakeet-unified-en-0.6b-Q8_0.gguf -> parakeet-unified-en-0.6b.ane
    const std::string stem = p.stem().string();
    const size_t      dash = stem.rfind('-');
    if (dash != std::string::npos) {
        const fs::path base_ane = dir / (stem.substr(0, dash) + ".ane");
        if (fs::exists(base_ane, ec) && fs::is_directory(base_ane, ec)) {
            return base_ane.string();
        }
    }

    // 3. Canonical name in same directory
    const fs::path canonical = dir / "parakeet-unified-en-0.6b.ane";
    if (fs::exists(canonical, ec) && fs::is_directory(canonical, ec)) {
        return canonical.string();
    }

    return {};
}

}  // namespace transcribe::parakeet
