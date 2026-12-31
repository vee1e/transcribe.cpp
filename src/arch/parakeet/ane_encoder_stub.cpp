#include "ane_encoder.h"

namespace transcribe::parakeet {

struct ParakeetAneEncoder::Impl {};

ParakeetAneEncoder::ParakeetAneEncoder()  = default;
ParakeetAneEncoder::~ParakeetAneEncoder() = default;

bool ParakeetAneEncoder::ready() const {
    return false;
}

bool ParakeetAneEncoder::load(const std::string &, int, int) {
    return false;
}

bool ParakeetAneEncoder::encode(const float *,
                                int,
                                std::vector<float> &,
                                int &,
                                bool (*)(void *),
                                void *,
                                bool * aborted) {
    if (aborted != nullptr) {
        *aborted = false;
    }
    return false;
}

bool ParakeetAneEncoder::encode_buffered(const float *, int, int, std::vector<float> &, int &) {
    return false;
}

bool ParakeetAneEncoder::prewarm_bucket(int) {
    return false;
}

std::string resolve_parakeet_ane_dir(const std::string &) {
    return {};
}

}  // namespace transcribe::parakeet
