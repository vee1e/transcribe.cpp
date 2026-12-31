#pragma once

#include <memory>
#include <string>
#include <vector>

namespace transcribe::parakeet {

// Apple Neural Engine (CoreML) encoder for Parakeet Unified EN 0.6B.
// Loads precompiled T<N>.mlmodelc buckets from an `.ane` directory and runs
// mel [n_mels, T_mel] -> enc_proj [T_enc, joint_h] directly on ANE with zero
// host transpose. Clips longer than the largest bucket are encoded in
// overlapping windows (overlap = 16 frames) and stitched at window midpoints.
struct ParakeetAneEncoder {
    struct Impl;
    std::unique_ptr<Impl> impl;

    ParakeetAneEncoder();
    ~ParakeetAneEncoder();
    ParakeetAneEncoder(const ParakeetAneEncoder &)             = delete;
    ParakeetAneEncoder & operator=(const ParakeetAneEncoder &) = delete;

    // Discover and load precompiled T*.mlmodelc buckets from `ane_dir`.
    // Returns true if at least one valid bucket loaded.
    bool load(const std::string & ane_dir, int n_mels, int joint_h);

    bool ready() const;

    // Encode row-major mel [n_mels, T_mel] -> row-major enc_proj [T_enc, joint_h].
    // Returns true on success and writes `out_T_enc`.
    // Optional `should_abort` is polled between chunked windows; if it returns true,
    // encoding stops early and returns false with `*aborted = true`.
    bool encode(const float *        mel_ft,
                int                  T_mel,
                std::vector<float> & out_enc_proj,
                int &                out_T_enc,
                bool (*should_abort)(void *) = nullptr,
                void * abort_ud              = nullptr,
                bool * aborted               = nullptr);

    // Buffered-streaming variant: encodes a single window that fits inside a bucket,
    // masking conv/attention overhang frames beyond `valid_frames`.
    bool encode_buffered(const float *        mel_ft,
                         int                  T_mel,
                         int                  valid_frames,
                         std::vector<float> & out_enc_proj,
                         int &                out_T_enc);

    // Direct ANE bucket prewarm (zero mel, zero decoder, zero host copy).
    // target_T: 0 = smallest bucket, 1 = largest bucket, >1 = smallest bucket with T >= target_T.
    bool prewarm_bucket(int target_T);
};

// Resolve the `.ane` bundle directory for a loaded GGUF path:
//   1. TRANSCRIBE_PARAKEET_ANE_DIR env var ("0" or "off" disables ANE)
//   2. Sibling `<stem>.ane` or `<dir>/parakeet-unified-en-0.6b.ane`
std::string resolve_parakeet_ane_dir(const std::string & gguf_path);

}  // namespace transcribe::parakeet
