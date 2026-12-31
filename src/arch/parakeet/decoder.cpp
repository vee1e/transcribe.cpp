// arch/parakeet/decoder.cpp - Parakeet TDT decoder implementation.
//
// See decoder.h for the API contract. The predictor LSTM, encoder
// projection, and joint network all run as ggml backend graphs on a
// single shared CPU backend + persistent threadpool (owned by PredGraph).
// Decode weights are uploaded to resident ggml tensors at load and the
// host fp32 mirrors then freed.
//
// Numerical note: ggml's reduction order differs slightly from a naive
// host loop, so per-step values drift ~1e-7 vs the reference; over an
// utterance this stays within ~1e-4 and the greedy transcript is
// unchanged.

#include "decoder.h"

#include "parakeet.h"
#include "transcribe-allowed-languages.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-log.h"
#include "transcribe-mmap.h"
#include "vocabulary.h"
#include "weights.h"

// ggml-backend.h, not ggml-cpu.h: under GGML_BACKEND_DL the CPU backend
// is a loadable module, so backend-specific entry points must be reached
// through the registry (ggml_backend_init_by_type / get_proc_address),
// never by direct link-time reference.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"  // ggml_threadpool_params_default (rest via registry)
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <fstream>
#include <sys/stat.h>
#include <thread>
#if !defined(_WIN32)
#    include <sys/mman.h>
#endif

#if TRANSCRIBE_HAS_BLAS
#    ifdef __APPLE__
#        include <Accelerate/Accelerate.h>
#        include <pthread/qos.h>
#    else
#        include <cblas.h>
#    endif
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__aarch64__) || defined(__arm64__)
#    include <arm_neon.h>
#endif

namespace transcribe::parakeet {

// ---------------------------------------------------------------------------
// Host weight extraction
// ---------------------------------------------------------------------------

namespace {

// Read all elements of a ggml_tensor into a host fp32 vector,
// dequantizing via ggml_get_type_traits()->to_float. Source dtype
// support is whatever ggml registers a to_float for (F32, F16, BF16, all
// Q*/IQ*). ggml_backend_tensor_get is universal (memcpy on host buffers,
// readback on discrete GPUs); we stage the raw bytes then materialize
// fp32 in `out`. Returns false on missing-trait / size errors.
bool read_tensor_to_f32(const ggml_tensor * t, std::vector<float> & out) {
    if (t == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: read_tensor_to_f32: null tensor");
        return false;
    }
    const size_t nbytes = ggml_nbytes(t);
    if (nbytes == 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: tensor \"%s\" has 0 bytes", t->name);
        return false;
    }
    const int64_t nelem = ggml_nelements(t);
    if (nelem <= 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: tensor \"%s\" has nelem=%lld", t->name,
                static_cast<long long>(nelem));
        return false;
    }

    out.resize(static_cast<size_t>(nelem));

    // F32 fast path. type_traits[GGML_TYPE_F32] has no to_float (identity
    // is left null upstream), so short-circuit rather than dispatch.
    if (t->type == GGML_TYPE_F32) {
        if (nbytes != static_cast<size_t>(nelem) * sizeof(float)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                    "parakeet decoder: tensor \"%s\" f32 nbytes %zu "
                    "!= nelem*sizeof(float) %zu",
                    t->name, nbytes, static_cast<size_t>(nelem) * sizeof(float));
            return false;
        }
        ggml_backend_tensor_get(t, out.data(), 0, nbytes);
        return true;
    }

    // Quantized / non-fp32 path: stage the raw bytes off the backend,
    // then walk the type's to_float to materialize fp32.
    const auto * tt = ggml_get_type_traits(t->type);
    if (tt == nullptr || tt->to_float == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: tensor \"%s\" type %s has no to_float", t->name,
                ggml_type_name(t->type));
        return false;
    }

    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    tt->to_float(raw.data(), out.data(), nelem);
    return true;
}

// Make the joint network's weights resident as fp32 ggml tensors on the
// model: enc / pred / out projections. Built once at load. out_w is
// dequantized from the model tensor src_out_w; the rest come from the
// host mirrors, freed here once uploaded. On failure frees partial state
// and returns false (w_ready stays false → hard decode error).
bool build_joint_weight(HostJoint & j, const ggml_tensor * src_out_w) {
    const int joint_h = j.joint_h;
    const int joint_n = j.joint_n;

    auto fail = [&]() -> bool {
        if (j.w_buf != nullptr) {
            safe_buffer_free(j.w_buf);
            j.w_buf = nullptr;
        }
        if (j.w_ctx != nullptr) {
            ggml_free(j.w_ctx);
            j.w_ctx = nullptr;
        }
        if (j.w_backend != nullptr) {
            safe_backend_free(j.w_backend);
            j.w_backend = nullptr;
        }
        j.g_enc_w  = nullptr;
        j.g_enc_b  = nullptr;
        j.g_pred_w = nullptr;
        j.g_pred_b = nullptr;
        j.gw_w     = nullptr;
        j.gw_b     = nullptr;
        j.w_ready  = false;
        return false;
    };

    // CPU backend used ONLY to allocate the resident weight buffer —
    // never graph_compute'd, so it carries no per-step state.
    j.w_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (j.w_backend == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: ggml CPU backend init failed");
        return fail();
    }

    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * 8;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    j.w_ctx       = ggml_init(ip);
    if (j.w_ctx == nullptr) {
        return fail();
    }

    j.g_enc_w  = ggml_new_tensor_2d(j.w_ctx, GGML_TYPE_F32, j.d_enc, joint_h);
    j.g_enc_b  = ggml_new_tensor_1d(j.w_ctx, GGML_TYPE_F32, joint_h);
    j.g_pred_w = ggml_new_tensor_2d(j.w_ctx, GGML_TYPE_F32, j.pred_hidden, joint_h);
    j.g_pred_b = ggml_new_tensor_1d(j.w_ctx, GGML_TYPE_F32, joint_h);
    j.gw_w     = ggml_new_tensor_2d(j.w_ctx, GGML_TYPE_F32, joint_h, joint_n);
    j.gw_b     = ggml_new_tensor_1d(j.w_ctx, GGML_TYPE_F32, joint_n);

    j.w_buf = ggml_backend_alloc_ctx_tensors(j.w_ctx, j.w_backend);
    if (j.w_buf == nullptr) {
        return fail();
    }

    // out_w: dequantize the model tensor to fp32 once.
    {
        std::vector<float> tmp;
        if (!read_tensor_to_f32(src_out_w, tmp)) {
            return fail();
        }
        ggml_backend_tensor_set(j.gw_w, tmp.data(), 0, tmp.size() * sizeof(float));
    }
    // The rest come from the host mirrors.
    ggml_backend_tensor_set(j.g_enc_w, j.enc_w.data(), 0, j.enc_w.size() * sizeof(float));
    ggml_backend_tensor_set(j.g_enc_b, j.enc_b.data(), 0, j.enc_b.size() * sizeof(float));
    ggml_backend_tensor_set(j.g_pred_w, j.pred_w.data(), 0, j.pred_w.size() * sizeof(float));
    ggml_backend_tensor_set(j.g_pred_b, j.pred_b.data(), 0, j.pred_b.size() * sizeof(float));
    ggml_backend_tensor_set(j.gw_b, j.out_b.data(), 0, j.out_b.size() * sizeof(float));

    // Host mirrors are now resident in ggml — release them (load-time scratch).
    std::vector<float>().swap(j.enc_w);
    std::vector<float>().swap(j.enc_b);
    std::vector<float>().swap(j.pred_w);
    std::vector<float>().swap(j.pred_b);
    std::vector<float>().swap(j.out_b);

    j.w_ready = true;
    return true;
}

// Make the predictor LSTM weights resident as fp32 ggml tensors for the
// per-call PredGraph. Built once at load. ne is [pred_hidden, 4*pred_hidden]
// for Wx/Wh (row-major [4*H, H] host bytes as a mul_mat operand) and
// [4*pred_hidden] for the bias. On failure frees partial state and returns
// false (lstm_ready stays false → hard decode error).
bool build_pred_weights(HostPredictor & p) {
    const int H      = p.pred_hidden;
    const int four_H = 4 * H;
    const int L      = static_cast<int>(p.lstm.size());
    if (L == 0 || H == 0) {
        return false;
    }

    auto fail = [&]() -> bool {
        if (p.lstm_w_buf != nullptr) {
            safe_buffer_free(p.lstm_w_buf);
            p.lstm_w_buf = nullptr;
        }
        if (p.lstm_w_ctx != nullptr) {
            ggml_free(p.lstm_w_ctx);
            p.lstm_w_ctx = nullptr;
        }
        if (p.lstm_w_backend != nullptr) {
            safe_backend_free(p.lstm_w_backend);
            p.lstm_w_backend = nullptr;
        }
        for (auto & lh : p.lstm) {
            lh.g_Wx = nullptr;
            lh.g_Wh = nullptr;
            lh.g_b  = nullptr;
        }
        p.lstm_ready = false;
        return false;
    };

    // Alloc-only backend (never graph_compute'd), mirroring HostJoint::w_backend.
    p.lstm_w_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (p.lstm_w_backend == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: ggml CPU backend init failed (pred)");
        return fail();
    }

    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * static_cast<size_t>(L * 3 + 1);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    p.lstm_w_ctx  = ggml_init(ip);
    if (p.lstm_w_ctx == nullptr) {
        return fail();
    }

    for (int l = 0; l < L; ++l) {
        auto & lh = p.lstm[l];
        lh.g_Wx   = ggml_new_tensor_2d(p.lstm_w_ctx, GGML_TYPE_F32, H, four_H);
        lh.g_Wh   = ggml_new_tensor_2d(p.lstm_w_ctx, GGML_TYPE_F32, H, four_H);
        lh.g_b    = ggml_new_tensor_1d(p.lstm_w_ctx, GGML_TYPE_F32, four_H);
    }

    p.lstm_w_buf = ggml_backend_alloc_ctx_tensors(p.lstm_w_ctx, p.lstm_w_backend);
    if (p.lstm_w_buf == nullptr) {
        return fail();
    }

    for (int l = 0; l < L; ++l) {
        auto & lh = p.lstm[l];
        ggml_backend_tensor_set(lh.g_Wx, lh.Wx.data(), 0, lh.Wx.size() * sizeof(float));
        ggml_backend_tensor_set(lh.g_Wh, lh.Wh.data(), 0, lh.Wh.size() * sizeof(float));
        ggml_backend_tensor_set(lh.g_b, lh.b.data(), 0, lh.b.size() * sizeof(float));
        // Host mirrors now resident in ggml — release them.
        std::vector<float>().swap(lh.Wx);
        std::vector<float>().swap(lh.Wh);
        std::vector<float>().swap(lh.b);
    }

    p.lstm_ready = true;
    return true;
}

}  // namespace

// Per-call joint compute graph (the mutable half of the joint network):
//   pred_proj = pred_w @ pred_in + pred_b      [joint_h]
//   summed    = enc_proj + pred_proj           [joint_h]
//   activated = activation(summed)             [joint_h]
//   logits    = out_w @ activated + out_b      [joint_n]
// Built on a BORROWED backend (PredGraph's shared pool) so the joint runs
// on the same threadpool as the pred LSTM and enc_proj. Inputs are the
// predictor output and this frame's precomputed enc projection; output is
// the logits. Built fresh per decode call (reentrant); weights are the
// shared resident HostJoint tensors.
namespace {

struct JointGraph {
    ggml_context *        ctx       = nullptr;
    ggml_backend_t        backend   = nullptr;  // BORROWED (PredGraph's); NOT freed here
    ggml_backend_buffer_t buf       = nullptr;
    ggml_cgraph *         graph     = nullptr;
    ggml_tensor *         pred_in   = nullptr;  // [joint_h] if projected else [pred_hidden]
    ggml_tensor *         enc_in    = nullptr;  // [joint_h, batch] fp32 input
    ggml_tensor *         logits    = nullptr;  // [joint_n, batch] fp32 output
    bool                  projected = false;
    bool                  ready     = false;

    JointGraph() = default;

    ~JointGraph() {
        if (buf != nullptr) {
            safe_buffer_free(buf);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
        // backend is borrowed from PredGraph — do NOT free here.
    }

    JointGraph(const JointGraph &)             = delete;
    JointGraph & operator=(const JointGraph &) = delete;
};

// Build the joint graph on the shared `backend` (PredGraph's pool).
// When `projected` is true (batched RNN-T), `pred_in` is the pre-projected
// [joint_h] vector cached in PredGraph across speculative frames; when false
// (B=1 TDT/large-vocab, where duration jumps make ~95% of steps emit tokens),
// `pred_in` is the raw [pred_hidden] LSTM hidden state projected here.
bool build_joint_graph(JointGraph &      g,
                       const HostJoint & j,
                       ggml_backend_t    backend,
                       int               batch_size = 1,
                       bool              projected  = false) {
    if (backend == nullptr || batch_size < 1) {
        return false;
    }
    if (!j.w_ready || j.gw_w == nullptr || j.gw_b == nullptr) {
        return false;
    }
    if (!projected && (j.g_pred_w == nullptr || j.g_pred_b == nullptr)) {
        return false;
    }

    g.backend   = backend;  // borrowed
    g.projected = projected;

    auto fail = [&]() -> bool {
        if (g.buf != nullptr) {
            safe_buffer_free(g.buf);
            g.buf = nullptr;
        }
        if (g.ctx != nullptr) {
            ggml_free(g.ctx);
            g.ctx = nullptr;
        }
        g.pred_in = nullptr;
        g.enc_in  = nullptr;
        g.logits  = nullptr;
        g.graph   = nullptr;
        g.ready   = false;
        return false;
    };

    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    g.ctx         = ggml_init(ip);
    if (g.ctx == nullptr) {
        return fail();
    }

    g.pred_in = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, projected ? j.joint_h : j.pred_hidden);
    ggml_set_input(g.pred_in);
    g.enc_in = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, j.joint_h, batch_size);
    ggml_set_input(g.enc_in);

    ggml_tensor * pred_proj =
        projected ? g.pred_in : ggml_add(g.ctx, ggml_mul_mat(g.ctx, j.g_pred_w, g.pred_in), j.g_pred_b);
    // summed = enc_proj + pred_proj           [joint_h, batch_size]
    ggml_tensor * summed = ggml_add(g.ctx, g.enc_in, pred_proj);
    // activation — loader allow-list guarantees exactly one of relu/sigmoid/tanh.
    ggml_tensor * activated;
    if (j.activation == "relu") {
        activated = ggml_relu(g.ctx, summed);
    } else if (j.activation == "sigmoid") {
        activated = ggml_sigmoid(g.ctx, summed);
    } else {  // "tanh"
        activated = ggml_tanh(g.ctx, summed);
    }
    // logits = out_w @ activated + out_b      [joint_n]
    ggml_tensor * mm = ggml_mul_mat(g.ctx, j.gw_w, activated);
    g.logits         = ggml_add(g.ctx, mm, j.gw_b);
    ggml_set_output(g.logits);

    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, g.backend);
    if (g.buf == nullptr) {
        return fail();
    }

    g.graph = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.graph, g.logits);
    g.ready = true;
    return true;
}

// CPU-backend threadpool entry points, reached through the registry so
// the library stays DL-safe (under GGML_BACKEND_DL these symbols are not
// directly linkable). Resolved via ggml_backend_reg_get_proc_address.
typedef ggml_threadpool_t (*pfn_threadpool_new)(ggml_threadpool_params *);
typedef void (*pfn_threadpool_free)(ggml_threadpool_t);
typedef void (*pfn_set_threadpool)(ggml_backend_t, ggml_threadpool_t);

static void * cpu_backend_proc(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = backend != nullptr ? ggml_backend_get_device(backend) : nullptr;
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg != nullptr ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

// Free a CPU-backend threadpool via the registry. Resolving the free fn needs
// the backend alive, so callers must invoke this BEFORE freeing the backend.
static void free_cpu_threadpool(ggml_backend_t backend, ggml_threadpool_t tp) {
    if (tp == nullptr || backend == nullptr) {
        return;
    }
    if (auto fn = (pfn_threadpool_free) cpu_backend_proc(backend, "ggml_threadpool_free")) {
        fn(tp);
    }
}

// Per-call predictor LSTM graph (the mutable half of the predictor):
// a single per-step graph built fresh per decode call around the
// model-resident HostPredictor::lstm weights, recomputed in place each
// step. Inputs are the embedding x and per-layer previous (h, c); outputs
// are the new (h, c) per layer. Reentrant: every concurrent decode owns
// its own PredGraph (backend + threadpool + I/O tensors).
struct PredGraph {
    ggml_context *             ctx     = nullptr;
    ggml_backend_t             backend = nullptr;
    ggml_backend_buffer_t      buf     = nullptr;
    ggml_cgraph *              graph   = nullptr;
    ggml_threadpool_t          tp      = nullptr;
    ggml_tensor *              x       = nullptr;    // [H] input embedding
    std::vector<ggml_tensor *> ph;                   // [H] prev hidden per layer (input)
    std::vector<ggml_tensor *> pc;                   // [H] prev cell   per layer (input)
    std::vector<ggml_tensor *> nh;                   // [H] new  hidden per layer (output)
    std::vector<ggml_tensor *> nc;                   // [H] new  cell   per layer (output)
    ggml_tensor *              projected = nullptr;  // optional [joint_h] predictor projection
    int                        H         = 0;
    int                        L         = 0;
    bool                       ready     = false;

    PredGraph() = default;

    ~PredGraph() {
        if (buf != nullptr) {
            safe_buffer_free(buf);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
        free_cpu_threadpool(backend, tp);  // before safe_backend_free(backend)
        if (backend != nullptr) {
            safe_backend_free(backend);
        }
    }

    PredGraph(const PredGraph &)             = delete;
    PredGraph & operator=(const PredGraph &) = delete;
};

// Build the per-call LSTM graph around the resident p.lstm[*].g_Wx/g_Wh/g_b.
// Returns false if the resident weights are absent or any ggml step fails
// (→ hard decode error). n_threads is the resolved (>0) thread count.
bool build_pred_graph(PredGraph & g, const HostPredictor & p, int n_threads, const HostJoint * joint = nullptr) {
    if (!p.lstm_ready) {
        return false;
    }
    if (joint != nullptr && (!joint->w_ready || joint->g_pred_w == nullptr || joint->g_pred_b == nullptr)) {
        return false;
    }
    const int H = p.pred_hidden;
    const int L = static_cast<int>(p.lstm.size());
    if (H == 0 || L == 0) {
        return false;
    }

    auto fail = [&]() -> bool {
        if (g.buf != nullptr) {
            safe_buffer_free(g.buf);
            g.buf = nullptr;
        }
        if (g.ctx != nullptr) {
            ggml_free(g.ctx);
            g.ctx = nullptr;
        }
        free_cpu_threadpool(g.backend, g.tp);
        g.tp = nullptr;  // before freeing backend
        if (g.backend != nullptr) {
            safe_backend_free(g.backend);
            g.backend = nullptr;
        }
        g.x         = nullptr;
        g.projected = nullptr;
        g.graph     = nullptr;
        g.ready     = false;
        g.ph.clear();
        g.pc.clear();
        g.nh.clear();
        g.nc.clear();
        return false;
    };

    g.H = H;
    g.L = L;

    g.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (g.backend == nullptr) {
        return fail();
    }
    if (ggml_backend_dev_t dev = ggml_backend_get_device(g.backend)) {
        auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads");
        if (set_n_threads != nullptr) {
            set_n_threads(g.backend, std::max(1, n_threads));
        }
    }
    // Persistent threadpool so the per-step graph_compute reuses workers instead
    // of spawning a transient pool each call. ggml's default hybrid-polling
    // (poll=50) keeps the workers hot between the sub-millisecond per-step
    // dispatches; poll=0 (park-immediately) was measured to regress pred to
    // 70-110 ms because parked workers are slow to reschedule.
    {
        auto tp_new = (pfn_threadpool_new) cpu_backend_proc(g.backend, "ggml_threadpool_new");
        auto tp_set = (pfn_set_threadpool) cpu_backend_proc(g.backend, "ggml_backend_cpu_set_threadpool");
        if (tp_new != nullptr && tp_set != nullptr) {
            ggml_threadpool_params tpp = ggml_threadpool_params_default(std::max(1, n_threads));
            g.tp                       = tp_new(&tpp);
            if (g.tp != nullptr) {
                tp_set(g.backend, g.tp);
            }
        }
        // If unresolved (non-CPU exotic backend), g.tp stays null and each
        // graph_compute spawns a transient pool — correct, just less tuned.
    }

    ggml_init_params ip{};
    // ~17 op nodes/layer + (1 + 2L) input tensors; generous headroom.
    ip.mem_size   = ggml_tensor_overhead() * static_cast<size_t>(32 * L + 16) + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    g.ctx         = ggml_init(ip);
    if (g.ctx == nullptr) {
        return fail();
    }

    g.x = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, H);
    ggml_set_input(g.x);
    g.ph.assign(static_cast<size_t>(L), nullptr);
    g.pc.assign(static_cast<size_t>(L), nullptr);
    g.nh.assign(static_cast<size_t>(L), nullptr);
    g.nc.assign(static_cast<size_t>(L), nullptr);
    for (int l = 0; l < L; ++l) {
        g.ph[l] = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, H);
        ggml_set_input(g.ph[l]);
        g.pc[l] = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, H);
        ggml_set_input(g.pc[l]);
    }

    // gates = Wx@x + Wh@h_prev + b; split [i,f,g,o]; c' = f*c + i*g; h' = o*tanh(c').
    // Gate order [i, f, g, o] (PyTorch standard).
    ggml_tensor * in = g.x;
    for (int l = 0; l < L; ++l) {
        const auto &  lh = p.lstm[static_cast<size_t>(l)];
        ggml_tensor * gates =
            ggml_add(g.ctx, ggml_add(g.ctx, ggml_mul_mat(g.ctx, lh.g_Wx, in), ggml_mul_mat(g.ctx, lh.g_Wh, g.ph[l])),
                     lh.g_b);  // [4H]
        auto part = [&](int k) {
            return ggml_view_1d(g.ctx, gates, H,
                                static_cast<size_t>(k) * static_cast<size_t>(H) * ggml_element_size(gates));
        };
        ggml_tensor * i_ = ggml_sigmoid(g.ctx, part(0));
        ggml_tensor * f_ = ggml_sigmoid(g.ctx, part(1));
        ggml_tensor * gg = ggml_tanh(g.ctx, part(2));
        ggml_tensor * o_ = ggml_sigmoid(g.ctx, part(3));
        g.nc[l]          = ggml_add(g.ctx, ggml_mul(g.ctx, f_, g.pc[l]), ggml_mul(g.ctx, i_, gg));
        ggml_set_output(g.nc[l]);
        g.nh[l] = ggml_mul(g.ctx, o_, ggml_tanh(g.ctx, g.nc[l]));
        ggml_set_output(g.nh[l]);
        in = g.nh[l];
    }

    if (joint != nullptr) {
        g.projected = ggml_add(g.ctx, ggml_mul_mat(g.ctx, joint->g_pred_w, in), joint->g_pred_b);
        ggml_set_output(g.projected);
    }

    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, g.backend);
    if (g.buf == nullptr) {
        return fail();
    }

    g.graph = ggml_new_graph(g.ctx);
    for (int l = 0; l < L; ++l) {
        ggml_build_forward_expand(g.graph, g.nh[l]);
        ggml_build_forward_expand(g.graph, g.nc[l]);
    }
    if (g.projected != nullptr) {
        ggml_build_forward_expand(g.graph, g.projected);
    }
    g.ready = true;
    return true;
}

}  // namespace

HostJoint::~HostJoint() {
    if (w_buf != nullptr) {
        safe_buffer_free(w_buf);
    }
    if (w_ctx != nullptr) {
        ggml_free(w_ctx);
    }
    if (w_backend != nullptr) {
        safe_backend_free(w_backend);
    }
}

HostPredictor::~HostPredictor() {
    if (lstm_w_buf != nullptr) {
        safe_buffer_free(lstm_w_buf);
    }
    if (lstm_w_ctx != nullptr) {
        ggml_free(lstm_w_ctx);
    }
    if (lstm_w_backend != nullptr) {
        safe_backend_free(lstm_w_backend);
    }
}

// ---------------------------------------------------------------------------
// Fast ARM64 NEON + BLAS RNN-T decoder weights & sleeping-burst spin pool
// ---------------------------------------------------------------------------

#if (defined(__aarch64__) || defined(__arm64__)) && TRANSCRIBE_HAS_BLAS

struct FastSpinPool {
    int                      n_threads = 1;
    std::vector<std::thread> workers;
    std::mutex               mtx;
    std::condition_variable  cv;
    std::atomic<bool>        burst_active{ false };
    std::atomic<bool>        stop{ false };
    // Packed work state: [63:24] epoch | [23:12] total_chunks | [11:0] next_chunk.
    // A worker only touches fn_ptr/fn_ctx after winning a CAS on next_chunk < total_chunks,
    // and run_chunks() waits only for chunks_done == total_chunks — never for sleeping or
    // preempted workers that did not claim a chunk.
    alignas(64) std::atomic<uint64_t> job_state{ 0 };
    alignas(64) std::atomic<int>      chunks_done{ 0 };
    uint64_t                 epoch_counter = 0;
    void (*fn_ptr)(void *, int) = nullptr;
    void * fn_ctx               = nullptr;

    explicit FastSpinPool(int nt) : n_threads(std::max(1, nt)) {
        const int nw = n_threads - 1;
        workers.reserve(static_cast<size_t>(nw));
        for (int w = 0; w < nw; ++w) {
            workers.emplace_back([this]() {
#ifdef __APPLE__
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
                while (true) {
                    if (!burst_active.load(std::memory_order_acquire)) {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv.wait(lk, [this]() {
                            return stop.load(std::memory_order_relaxed) || burst_active.load(std::memory_order_acquire);
                        });
                        if (stop.load(std::memory_order_relaxed)) {
                            return;
                        }
                        continue;
                    }
                    uint64_t s   = job_state.load(std::memory_order_acquire);
                    uint32_t c   = static_cast<uint32_t>(s & 0xFFFu);
                    uint32_t tot = static_cast<uint32_t>((s >> 12) & 0xFFFu);
                    if (c < tot) {
                        if (job_state.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel,
                                                            std::memory_order_acquire)) {
                            fn_ptr(fn_ctx, static_cast<int>(c));
                            chunks_done.fetch_add(1, std::memory_order_release);
                        }
                    } else {
                        __asm__ volatile("yield");
                    }
                }
            });
        }
    }

    ~FastSpinPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop.store(true, std::memory_order_release);
            burst_active.store(false, std::memory_order_release);
        }
        cv.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    void begin_burst() {
        if (workers.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            burst_active.store(true, std::memory_order_release);
        }
        cv.notify_all();
    }

    void end_burst() {
        if (workers.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx);
        burst_active.store(false, std::memory_order_release);
    }

    template <typename Fn> void run_chunks(int total_chunks, Fn && fn) {
        if (total_chunks <= 0) {
            return;
        }
        if (workers.empty() || total_chunks == 1 || total_chunks > 4095) {
            for (int c = 0; c < total_chunks; ++c) {
                fn(c);
            }
            return;
        }
        fn_ctx = static_cast<void *>(&fn);
        fn_ptr = [](void * ctx, int chunk) {
            (*static_cast<Fn *>(ctx))(chunk);
        };
        chunks_done.store(0, std::memory_order_relaxed);
        const uint64_t ep = ++epoch_counter;
        job_state.store((ep << 24) | (static_cast<uint64_t>(total_chunks) << 12), std::memory_order_release);
        for (;;) {
            uint64_t s   = job_state.load(std::memory_order_acquire);
            uint32_t c   = static_cast<uint32_t>(s & 0xFFFu);
            uint32_t tot = static_cast<uint32_t>((s >> 12) & 0xFFFu);
            if (c >= tot) {
                break;
            }
            if (job_state.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                fn(static_cast<int>(c));
                chunks_done.fetch_add(1, std::memory_order_release);
            }
        }
        while (chunks_done.load(std::memory_order_acquire) < total_chunks) {
            __asm__ volatile("yield");
        }
    }
};

struct FastRnntWeights {
    bool                          ready      = false;
    int                           H          = 0;
    int                           pred_vocab = 0;
    int                           joint_h    = 0;
    int                           joint_n    = 0;
    // Optional owned heap backing (non-ANE path) or clean read-only mmap backing (ANE path)
    transcribe::MappedFile        mmap_backing;
    std::vector<__fp16>           wx0_emb_lut;
    std::vector<int8_t>           wh0_i8;
    std::vector<float>            wh0_sw;
    std::vector<int8_t>           w1_cat_i8;
    std::vector<float>            w1_cat_sw;
    std::vector<float>            b1_interleaved;
    std::vector<int8_t>           jp_i8;
    std::vector<float>            jp_sw;
    std::vector<float>            jp_b;
    // Active read-only views (pointing either at vectors above or into mmap_backing)
    const __fp16 *                wx0_emb_lut_p    = nullptr;
    const int8_t *                wh0_i8_p         = nullptr;
    const float *                 wh0_sw_p         = nullptr;
    const int8_t *                w1_cat_i8_p      = nullptr;
    const float *                 w1_cat_sw_p      = nullptr;
    const float *                 b1_interleaved_p = nullptr;
    const int8_t *                jp_i8_p          = nullptr;
    const float *                 jp_sw_p          = nullptr;
    const float *                 jp_b_p           = nullptr;
    const int8_t *                jo_w_i8_p        = nullptr;
    const float *                 jo_w_sw_p        = nullptr;
    const float *                 jo_b_p           = nullptr;
    int                           joint_n_pad4     = 0;
    std::mutex                    pool_mtx;
    std::unique_ptr<FastSpinPool> pool;
};

static inline float quantize_f32_to_i8(const float * x, int n, int8_t * q) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (int i = 0; i < n; i += 4) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + i)));
    }
    const float amax = vmaxvq_f32(vmax);
    if (amax <= 1e-12f) {
        std::memset(q, 0, static_cast<size_t>(n));
        return 0.0f;
    }
    const float       inv  = 127.0f / amax;
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < n; i += 16) {
        int32x4_t a  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
        int32x4_t b  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
        int32x4_t c  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
        int32x4_t d  = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
        int16x8_t ab = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
        int16x8_t cd = vcombine_s16(vqmovn_s32(c), vqmovn_s32(d));
        vst1q_s8(q + i, vcombine_s8(vqmovn_s16(ab), vqmovn_s16(cd)));
    }
    return amax / 127.0f;
}

static inline int32x4_t dot4_i8_vec(const int8_t * w4, const int8_t * x, int K) {
    const int8_t * r0 = w4;
    const int8_t * r1 = w4 + K;
    const int8_t * r2 = w4 + 2 * K;
    const int8_t * r3 = w4 + 3 * K;
    int32x4_t      a0 = vdupq_n_s32(0);
    int32x4_t      a1 = vdupq_n_s32(0);
    int32x4_t      a2 = vdupq_n_s32(0);
    int32x4_t      a3 = vdupq_n_s32(0);
    int32x4_t      b0 = vdupq_n_s32(0);
    int32x4_t      b1 = vdupq_n_s32(0);
    int32x4_t      b2 = vdupq_n_s32(0);
    int32x4_t      b3 = vdupq_n_s32(0);
    int            k  = 0;
    for (; k + 31 < K; k += 32) {
        int8x16_t vx0 = vld1q_s8(x + k);
        int8x16_t vx1 = vld1q_s8(x + k + 16);
        a0            = vdotq_s32(a0, vld1q_s8(r0 + k), vx0);
        a1            = vdotq_s32(a1, vld1q_s8(r1 + k), vx0);
        a2            = vdotq_s32(a2, vld1q_s8(r2 + k), vx0);
        a3            = vdotq_s32(a3, vld1q_s8(r3 + k), vx0);
        b0            = vdotq_s32(b0, vld1q_s8(r0 + k + 16), vx1);
        b1            = vdotq_s32(b1, vld1q_s8(r1 + k + 16), vx1);
        b2            = vdotq_s32(b2, vld1q_s8(r2 + k + 16), vx1);
        b3            = vdotq_s32(b3, vld1q_s8(r3 + k + 16), vx1);
    }
    for (; k < K; k += 16) {
        int8x16_t vx = vld1q_s8(x + k);
        a0           = vdotq_s32(a0, vld1q_s8(r0 + k), vx);
        a1           = vdotq_s32(a1, vld1q_s8(r1 + k), vx);
        a2           = vdotq_s32(a2, vld1q_s8(r2 + k), vx);
        a3           = vdotq_s32(a3, vld1q_s8(r3 + k), vx);
    }
    a0            = vaddq_s32(a0, b0);
    a1            = vaddq_s32(a1, b1);
    a2            = vaddq_s32(a2, b2);
    a3            = vaddq_s32(a3, b3);
    int32x4_t p01 = vpaddq_s32(a0, a1);
    int32x4_t p23 = vpaddq_s32(a2, a3);
    return vpaddq_s32(p01, p23);
}

static inline void fast_joint_out_i8(FastRnntWeights & fw,
                                     const float *     h_joint,
                                     int               n,
                                     float *           logits_out,
                                     bool              use_pool) {
    const int joint_h  = fw.joint_h;
    const int joint_n  = fw.joint_n;
    const int n_pad4   = fw.joint_n_pad4;
    const int8_t * jw  = fw.jo_w_i8_p;
    const float *  jsw = fw.jo_w_sw_p;
    const float *  jb  = fw.jo_b_p;
    alignas(16) int8_t q_buf[8][1024];  // stack-only, zero malloc (joint_h <= 1024, n <= 8)
    float              scales[8];
    const int          nb = std::min(n, 8);
    for (int k = 0; k < nb; ++k) {
        scales[k] = quantize_f32_to_i8(h_joint + static_cast<size_t>(k) * static_cast<size_t>(joint_h), joint_h, q_buf[k]);
    }
    auto run_rows = [&](int r0, int r1) {
        if (nb == 1) {
            const float32x4_t vsx = vdupq_n_f32(scales[0]);
            const int8_t *    q0  = q_buf[0];
            for (int r = r0; r < r1; r += 4) {
                const float32x4_t acc =
                    vcvtq_f32_s32(dot4_i8_vec(jw + static_cast<size_t>(r) * static_cast<size_t>(joint_h), q0, joint_h));
                const float32x4_t sw  = vmulq_f32(vld1q_f32(jsw + r), vsx);
                const float32x4_t val = vfmaq_f32(vld1q_f32(jb + r), acc, sw);
                if (r + 4 <= joint_n) {
                    vst1q_f32(logits_out + r, val);
                } else {
                    alignas(16) float tmp[4];
                    vst1q_f32(tmp, val);
                    for (int i = 0; r + i < joint_n; ++i) {
                        logits_out[r + i] = tmp[i];
                    }
                }
            }
            return;
        }
        for (int r = r0; r < r1; r += 4) {
            const int8_t *    w4  = jw + static_cast<size_t>(r) * static_cast<size_t>(joint_h);
            const float32x4_t vsw = vld1q_f32(jsw + r);
            const float32x4_t vb  = vld1q_f32(jb + r);
            for (int k = 0; k < nb; ++k) {
                float *           out = logits_out + static_cast<size_t>(k) * static_cast<size_t>(joint_n);
                const float32x4_t acc = vcvtq_f32_s32(dot4_i8_vec(w4, q_buf[k], joint_h));
                const float32x4_t sw  = vmulq_f32(vsw, vdupq_n_f32(scales[k]));
                const float32x4_t val = vfmaq_f32(vb, acc, sw);
                if (r + 4 <= joint_n) {
                    vst1q_f32(out + r, val);
                } else {
                    alignas(16) float tmp[4];
                    vst1q_f32(tmp, val);
                    for (int i = 0; r + i < joint_n; ++i) {
                        out[r + i] = tmp[i];
                    }
                }
            }
        }
    };
    if (!use_pool) {
        run_rows(0, n_pad4);
    } else {
        constexpr int kChunkRows = 128;
        const int     n_chunks   = (n_pad4 + kChunkRows - 1) / kChunkRows;
        fw.pool->run_chunks(n_chunks, [&](int c) {
            const int r0 = c * kChunkRows;
            run_rows(r0, std::min(n_pad4, r0 + kChunkRows));
        });
    }
}

static inline float32x4_t fast_tanh_v4(float32x4_t x) {
    const float32x4_t lim = vdupq_n_f32(4.97f);
    x                     = vmaxq_f32(vnegq_f32(lim), vminq_f32(lim, x));
    const float32x4_t x2  = vmulq_f32(x, x);
    const float32x4_t c0  = vdupq_n_f32(135135.0f);
    float32x4_t       num = vaddq_f32(vdupq_n_f32(378.0f), x2);
    num                   = vfmaq_f32(vdupq_n_f32(17325.0f), x2, num);
    num                   = vfmaq_f32(c0, x2, num);
    num                   = vmulq_f32(x, num);
    float32x4_t den       = vfmaq_f32(vdupq_n_f32(3150.0f), x2, vdupq_n_f32(28.0f));
    den                   = vfmaq_f32(vdupq_n_f32(62370.0f), x2, den);
    den                   = vfmaq_f32(c0, x2, den);
    return vdivq_f32(num, den);
}

static inline float fast_tanh_s(float x) {
    if (x >= 4.97f) {
        return 1.0f;
    }
    if (x <= -4.97f) {
        return -1.0f;
    }
    const float x2  = x * x;
    const float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    const float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
    return num / den;
}

static inline void lstm_cell_step_4gates(float32x4_t gates, float c_prev, float & c_out, float & h_out) {
    // gates = {gi, gf, gg, go}; scale by {0.5, 0.5, 1.0, 0.5} so one fast_tanh_v4
    // computes {tanh(0.5*gi), tanh(0.5*gf), tanh(gg), tanh(0.5*go)} in parallel.
    alignas(16) static constexpr float kScale[4] = { 0.5f, 0.5f, 1.0f, 0.5f };
    const float32x4_t                  t         = fast_tanh_v4(vmulq_f32(gates, vld1q_f32(kScale)));
    const float                        sig_gi    = 0.5f + 0.5f * vgetq_lane_f32(t, 0);
    const float                        sig_gf    = 0.5f + 0.5f * vgetq_lane_f32(t, 1);
    const float                        tan_gg    = vgetq_lane_f32(t, 2);
    const float                        sig_go    = 0.5f + 0.5f * vgetq_lane_f32(t, 3);
    const float                        cn        = sig_gf * c_prev + sig_gi * tan_gg;
    c_out                                        = cn;
    h_out                                        = sig_go * fast_tanh_s(cn);
}

static inline void quantize_row_i8(const float * src, int K, int8_t * dst, float & scale_out) {
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float a = std::fabs(src[k]);
        if (a > amax) {
            amax = a;
        }
    }
    if (amax <= 1e-12f) {
        std::memset(dst, 0, static_cast<size_t>(K));
        scale_out = 0.0f;
        return;
    }
    const float inv = 127.0f / amax;
    for (int k = 0; k < K; ++k) {
        const int v = static_cast<int>(std::lrintf(src[k] * inv));
        dst[k]      = static_cast<int8_t>(std::max(-127, std::min(127, v)));
    }
    scale_out = amax / 127.0f;
}

static int resolve_fast_rnnt_threads() {
    int nt = 4;
    if (const char * env = std::getenv("TRANSCRIBE_FAST_RNNT_THREADS"); env != nullptr && env[0] != '\0') {
        const int parsed = std::atoi(env);
        if (parsed >= 1 && parsed <= 8) {
            nt = parsed;
        }
    }
    return nt;
}

static void pack_fast_rnnt_arrays(int H,
                                  int pred_vocab,
                                  int joint_h,
                                  const float * embed_w,
                                  const float * wx0,
                                  const float * wh0,
                                  const float * b0,
                                  const float * wx1,
                                  const float * wh1,
                                  const float * b1,
                                  const float * jpw,
                                  const float * jpb,
                                  __fp16 *      wx0_emb_lut,
                                  int8_t *      wh0_i8,
                                  float *       wh0_sw,
                                  int8_t *      w1_cat_i8,
                                  float *       w1_cat_sw,
                                  float *       b1_interleaved,
                                  int8_t *      jp_i8,
                                  float *       jp_sw,
                                  float *       jp_b) {
    const int G  = 4 * H;
    const int K1 = 2 * H;

    // 1. Precompute Wx0 @ embed_w^T + b0 in gate-interleaved fp16 [pred_vocab + 1, H, 4].
    std::vector<float> tmp_lut(static_cast<size_t>(pred_vocab) * static_cast<size_t>(G));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, pred_vocab, G, H, 1.0f, embed_w, H, wx0, H, 0.0f,
                tmp_lut.data(), G);
    for (int t = 0; t < pred_vocab; ++t) {
        const float * src = tmp_lut.data() + static_cast<size_t>(t) * static_cast<size_t>(G);
        __fp16 *      dst = wx0_emb_lut + static_cast<size_t>(t) * static_cast<size_t>(G);
        for (int j = 0; j < H; ++j) {
            dst[4 * j + 0] = static_cast<__fp16>(src[j + 0 * H] + b0[j + 0 * H]);
            dst[4 * j + 1] = static_cast<__fp16>(src[j + 1 * H] + b0[j + 1 * H]);
            dst[4 * j + 2] = static_cast<__fp16>(src[j + 2 * H] + b0[j + 2 * H]);
            dst[4 * j + 3] = static_cast<__fp16>(src[j + 3 * H] + b0[j + 3 * H]);
        }
    }
    {
        __fp16 * dst = wx0_emb_lut + static_cast<size_t>(pred_vocab) * static_cast<size_t>(G);
        for (int j = 0; j < H; ++j) {
            dst[4 * j + 0] = static_cast<__fp16>(b0[j + 0 * H]);
            dst[4 * j + 1] = static_cast<__fp16>(b0[j + 1 * H]);
            dst[4 * j + 2] = static_cast<__fp16>(b0[j + 2 * H]);
            dst[4 * j + 3] = static_cast<__fp16>(b0[j + 3 * H]);
        }
    }
    std::vector<float>().swap(tmp_lut);

    // 2. Quantize Wh0 in gate-interleaved layout [H, 4, H].
    for (int j = 0; j < H; ++j) {
        for (int g = 0; g < 4; ++g) {
            const int dst_r = 4 * j + g;
            const int src_r = g * H + j;
            quantize_row_i8(wh0 + static_cast<size_t>(src_r) * static_cast<size_t>(H), H,
                            wh0_i8 + static_cast<size_t>(dst_r) * static_cast<size_t>(H), wh0_sw[dst_r]);
        }
    }

    // 3. Quantize [Wx1 | Wh1] concatenated in gate-interleaved layout [H, 4, 2*H].
    std::vector<float> cat_row(static_cast<size_t>(K1));
    for (int j = 0; j < H; ++j) {
        for (int g = 0; g < 4; ++g) {
            const int dst_r = 4 * j + g;
            const int src_r = g * H + j;
            std::memcpy(cat_row.data(), wx1 + static_cast<size_t>(src_r) * static_cast<size_t>(H),
                        static_cast<size_t>(H) * sizeof(float));
            std::memcpy(cat_row.data() + H, wh1 + static_cast<size_t>(src_r) * static_cast<size_t>(H),
                        static_cast<size_t>(H) * sizeof(float));
            quantize_row_i8(cat_row.data(), K1, w1_cat_i8 + static_cast<size_t>(dst_r) * static_cast<size_t>(K1),
                            w1_cat_sw[dst_r]);
            b1_interleaved[dst_r] = b1[src_r];
        }
    }

    // 4. Quantize joint.pred [joint_h, H].
    std::memcpy(jp_b, jpb, static_cast<size_t>(joint_h) * sizeof(float));
    for (int r = 0; r < joint_h; ++r) {
        quantize_row_i8(jpw + static_cast<size_t>(r) * static_cast<size_t>(H), H,
                        jp_i8 + static_cast<size_t>(r) * static_cast<size_t>(H), jp_sw[r]);
    }
}

static void build_fast_rnnt_weights(HostDecoderWeights & out) {
    if (out.head_kind != HostHeadKind::RNNT || out.predictor.lstm.size() != 2 || !out.predictor.lstm_ready ||
        !out.joint.w_ready || out.joint.activation != "relu") {
        return;
    }
    const int H          = out.predictor.pred_hidden;
    const int pred_vocab = out.predictor.pred_vocab;
    const int joint_h    = out.joint.joint_h;
    const int joint_n    = out.joint.joint_n;
    if (H <= 0 || (H % 16) != 0 || joint_h <= 0 || (joint_h % 4) != 0) {
        return;
    }

    const auto * wx0 = static_cast<const float *>(out.predictor.lstm[0].g_Wx->data);
    const auto * wh0 = static_cast<const float *>(out.predictor.lstm[0].g_Wh->data);
    const auto * b0  = static_cast<const float *>(out.predictor.lstm[0].g_b->data);
    const auto * wx1 = static_cast<const float *>(out.predictor.lstm[1].g_Wx->data);
    const auto * wh1 = static_cast<const float *>(out.predictor.lstm[1].g_Wh->data);
    const auto * b1  = static_cast<const float *>(out.predictor.lstm[1].g_b->data);
    const auto * jpw = static_cast<const float *>(out.joint.g_pred_w->data);
    const auto * jpb = static_cast<const float *>(out.joint.g_pred_b->data);
    if (!wx0 || !wh0 || !b0 || !wx1 || !wh1 || !b1 || !jpw || !jpb) {
        return;
    }

    auto      fw   = std::make_unique<FastRnntWeights>();
    const int G    = 4 * H;
    const int K1   = 2 * H;
    fw->H          = H;
    fw->pred_vocab = pred_vocab;
    fw->joint_h    = joint_h;
    fw->joint_n    = joint_n;

    fw->wx0_emb_lut.resize(static_cast<size_t>(pred_vocab + 1) * static_cast<size_t>(G));
    fw->wh0_i8.resize(static_cast<size_t>(G) * static_cast<size_t>(H));
    fw->wh0_sw.resize(static_cast<size_t>(G));
    fw->w1_cat_i8.resize(static_cast<size_t>(G) * static_cast<size_t>(K1));
    fw->w1_cat_sw.resize(static_cast<size_t>(G));
    fw->b1_interleaved.resize(static_cast<size_t>(G));
    fw->jp_i8.resize(static_cast<size_t>(joint_h) * static_cast<size_t>(H));
    fw->jp_sw.resize(static_cast<size_t>(joint_h));
    fw->jp_b.resize(static_cast<size_t>(joint_h));

    pack_fast_rnnt_arrays(H, pred_vocab, joint_h, out.predictor.embed_w.data(), wx0, wh0, b0, wx1, wh1, b1, jpw, jpb,
                          fw->wx0_emb_lut.data(), fw->wh0_i8.data(), fw->wh0_sw.data(), fw->w1_cat_i8.data(),
                          fw->w1_cat_sw.data(), fw->b1_interleaved.data(), fw->jp_i8.data(), fw->jp_sw.data(),
                          fw->jp_b.data());

    fw->wx0_emb_lut_p    = fw->wx0_emb_lut.data();
    fw->wh0_i8_p         = fw->wh0_i8.data();
    fw->wh0_sw_p         = fw->wh0_sw.data();
    fw->w1_cat_i8_p      = fw->w1_cat_i8.data();
    fw->w1_cat_sw_p      = fw->w1_cat_sw.data();
    fw->b1_interleaved_p = fw->b1_interleaved.data();
    fw->jp_i8_p          = fw->jp_i8.data();
    fw->jp_sw_p          = fw->jp_sw.data();
    fw->jp_b_p           = fw->jp_b.data();
    fw->pool             = std::make_unique<FastSpinPool>(resolve_fast_rnnt_threads());
    fw->ready            = true;
    out.fast_rnnt        = std::move(fw);
}

struct FastDecCacheHeader {
    uint32_t magic;       // 'VXFD'
    uint32_t version;     // 1
    uint64_t gguf_size;
    int64_t  gguf_mtime;
    int32_t  H;
    int32_t  pred_vocab;
    int32_t  joint_h;
    int32_t  joint_n;
    uint64_t total_bytes;
    uint64_t reserved[2];
};
static_assert(sizeof(FastDecCacheHeader) == 64, "header must be 64-byte aligned");

struct FastDecLayout {
    size_t off_wx0, off_wh0_i8, off_wh0_sw, off_w1_i8, off_w1_sw, off_b1;
    size_t off_jp_i8, off_jp_sw, off_jp_b, off_jo_i8, off_jo_sw, off_jo_b, total;
    int    joint_n_pad4;

    static size_t align64(size_t n) { return (n + 63u) & ~size_t(63u); }

    static FastDecLayout compute(int H, int pred_vocab, int joint_h, int joint_n) {
        FastDecLayout L{};
        const size_t  G  = static_cast<size_t>(4 * H);
        const size_t  K1 = static_cast<size_t>(2 * H);
        L.joint_n_pad4   = (joint_n + 3) & ~3;
        size_t        o  = sizeof(FastDecCacheHeader);
        L.off_wx0        = o;
        o += align64(static_cast<size_t>(pred_vocab + 1) * G * sizeof(__fp16));
        L.off_wh0_i8 = o;
        o += align64(G * static_cast<size_t>(H) * sizeof(int8_t));
        L.off_wh0_sw = o;
        o += align64(G * sizeof(float));
        L.off_w1_i8 = o;
        o += align64(G * K1 * sizeof(int8_t));
        L.off_w1_sw = o;
        o += align64(G * sizeof(float));
        L.off_b1 = o;
        o += align64(G * sizeof(float));
        L.off_jp_i8 = o;
        o += align64(static_cast<size_t>(joint_h) * static_cast<size_t>(H) * sizeof(int8_t));
        L.off_jp_sw = o;
        o += align64(static_cast<size_t>(joint_h) * sizeof(float));
        L.off_jp_b = o;
        o += align64(static_cast<size_t>(joint_h) * sizeof(float));
        L.off_jo_i8 = o;
        o += align64(static_cast<size_t>(L.joint_n_pad4) * static_cast<size_t>(joint_h) * sizeof(int8_t));
        L.off_jo_sw = o;
        o += align64(static_cast<size_t>(L.joint_n_pad4) * sizeof(float));
        L.off_jo_b = o;
        o += align64(static_cast<size_t>(L.joint_n_pad4) * sizeof(float));
        L.total = o;
        return L;
    }
};

static bool read_gguf_tensor_f32_direct(const gguf_context * gguf,
                                        ggml_context *       ctx,
                                        const uint8_t *      base,
                                        size_t               file_size,
                                        const char *         name,
                                        size_t               expected_nelem,
                                        std::vector<float> & out) {
    const int64_t tid = gguf_find_tensor(gguf, name);
    if (tid < 0) {
        return false;
    }
    const ggml_tensor * t = ggml_get_tensor(ctx, name);
    if (t == nullptr) {
        return false;
    }
    const int64_t nelem  = ggml_nelements(t);
    const size_t  nbytes = ggml_nbytes(t);
    const size_t  off    = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, tid);
    if (nelem <= 0 || static_cast<size_t>(nelem) != expected_nelem || off + nbytes > file_size) {
        return false;
    }
    out.resize(expected_nelem);
    const uint8_t * src = base + off;
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), src, nbytes);
        return true;
    }
    const auto * tt = ggml_get_type_traits(t->type);
    if (tt == nullptr || tt->to_float == nullptr) {
        return false;
    }
    tt->to_float(src, out.data(), nelem);
    return true;
}

bool build_ane_fast_decoder_from_gguf(const std::string &     gguf_path,
                                      const ParakeetHParams & hp,
                                      HostDecoderWeights &    out) {
    if (hp.head_kind != HeadKind::RNNT || hp.pred_n_layers != 2 || hp.joint_activation != "relu") {
        return false;
    }
    const int H          = hp.pred_hidden;
    const int pred_vocab = hp.pred_vocab;
    const int joint_h    = hp.joint_hidden;
    const int joint_n    = hp.joint_n_classes();
    if (H <= 0 || (H % 16) != 0 || joint_h <= 0 || (joint_h % 4) != 0 || pred_vocab <= 0 || joint_n <= 0) {
        return false;
    }
    struct stat st{};
    if (stat(gguf_path.c_str(), &st) != 0 || st.st_size <= 0) {
        return false;
    }
    const uint64_t      gguf_size  = static_cast<uint64_t>(st.st_size);
    const int64_t       gguf_mtime = static_cast<int64_t>(st.st_mtime);
    const FastDecLayout L          = FastDecLayout::compute(H, pred_vocab, joint_h, joint_n);
    const std::string   cache_path = gguf_path + ".fastdec.v2";

    auto try_map_cache = [&](std::unique_ptr<FastRnntWeights> & fw_out) -> bool {
        auto        fw = std::make_unique<FastRnntWeights>();
        std::string why;
        if (!fw->mmap_backing.open(cache_path, &why) || fw->mmap_backing.size() != L.total) {
            return false;
        }
        const auto * hdr = static_cast<const FastDecCacheHeader *>(fw->mmap_backing.addr());
        if (hdr->magic != 0x44465856u || hdr->version != 2u || hdr->gguf_size != gguf_size ||
            hdr->gguf_mtime != gguf_mtime || hdr->H != H || hdr->pred_vocab != pred_vocab || hdr->joint_h != joint_h ||
            hdr->joint_n != joint_n || hdr->total_bytes != L.total) {
            return false;
        }
        const auto * base    = static_cast<const uint8_t *>(fw->mmap_backing.addr());
        fw->H                = H;
        fw->pred_vocab       = pred_vocab;
        fw->joint_h          = joint_h;
        fw->joint_n          = joint_n;
        fw->joint_n_pad4     = L.joint_n_pad4;
        fw->wx0_emb_lut_p    = reinterpret_cast<const __fp16 *>(base + L.off_wx0);
        fw->wh0_i8_p         = reinterpret_cast<const int8_t *>(base + L.off_wh0_i8);
        fw->wh0_sw_p         = reinterpret_cast<const float *>(base + L.off_wh0_sw);
        fw->w1_cat_i8_p      = reinterpret_cast<const int8_t *>(base + L.off_w1_i8);
        fw->w1_cat_sw_p      = reinterpret_cast<const float *>(base + L.off_w1_sw);
        fw->b1_interleaved_p = reinterpret_cast<const float *>(base + L.off_b1);
        fw->jp_i8_p          = reinterpret_cast<const int8_t *>(base + L.off_jp_i8);
        fw->jp_sw_p          = reinterpret_cast<const float *>(base + L.off_jp_sw);
        fw->jp_b_p           = reinterpret_cast<const float *>(base + L.off_jp_b);
        fw->jo_w_i8_p        = reinterpret_cast<const int8_t *>(base + L.off_jo_i8);
        fw->jo_w_sw_p        = reinterpret_cast<const float *>(base + L.off_jo_sw);
        fw->jo_b_p           = reinterpret_cast<const float *>(base + L.off_jo_b);
        fw->pool             = std::make_unique<FastSpinPool>(resolve_fast_rnnt_threads());
        fw->ready            = true;
        fw_out               = std::move(fw);
        return true;
    };

    std::unique_ptr<FastRnntWeights> fw;
    if (!try_map_cache(fw)) {
        // First-run cache build: open GGUF read-only, extract only the 11 decoder tensors,
        // write packed cache atomically, then unmap GGUF immediately.
        ggml_context *   ctx_meta = nullptr;
        gguf_init_params gp{};
        gp.no_alloc         = true;
        gp.ctx              = &ctx_meta;
        gguf_context * gguf = gguf_init_from_file(gguf_path.c_str(), gp);
        if (gguf == nullptr || ctx_meta == nullptr) {
            if (gguf) gguf_free(gguf);
            if (ctx_meta) ggml_free(ctx_meta);
            return false;
        }
        transcribe::MappedFile gguf_map;
        std::string            why;
        if (!gguf_map.open(gguf_path, &why)) {
            gguf_free(gguf);
            ggml_free(ctx_meta);
            return false;
        }
        const auto * base = static_cast<const uint8_t *>(gguf_map.addr());
        const size_t fsz  = gguf_map.size();
        const size_t G    = static_cast<size_t>(4 * H);
        const size_t mat  = G * static_cast<size_t>(H);

        std::vector<float> embed_w, wx0, wh0, b0, wx1, wh1, b1, jpw, jpb, jow, job;
        bool               ok =
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "pred.embed.weight",
                                        static_cast<size_t>(pred_vocab) * static_cast<size_t>(H), embed_w) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "pred.lstm.0.Wx", mat, wx0) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "pred.lstm.0.Wh", mat, wh0) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "pred.lstm.0.bias", G, b0) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "pred.lstm.1.Wx", mat, wx1) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "pred.lstm.1.Wh", mat, wh1) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "pred.lstm.1.bias", G, b1) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "joint.pred.weight",
                                        static_cast<size_t>(joint_h) * static_cast<size_t>(H), jpw) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "joint.pred.bias", static_cast<size_t>(joint_h),
                                        jpb) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "joint.out.weight",
                                        static_cast<size_t>(joint_n) * static_cast<size_t>(joint_h), jow) &&
            read_gguf_tensor_f32_direct(gguf, ctx_meta, base, fsz, "joint.out.bias", static_cast<size_t>(joint_n), job);

        gguf_map.reset();
        gguf_free(gguf);
        ggml_free(ctx_meta);
        if (!ok) {
            return false;
        }

        std::vector<uint8_t> blob(L.total, 0);
        auto *               hdr = reinterpret_cast<FastDecCacheHeader *>(blob.data());
        hdr->magic               = 0x44465856u;
        hdr->version             = 2u;
        hdr->gguf_size           = gguf_size;
        hdr->gguf_mtime          = gguf_mtime;
        hdr->H                   = H;
        hdr->pred_vocab          = pred_vocab;
        hdr->joint_h             = joint_h;
        hdr->joint_n             = joint_n;
        hdr->total_bytes         = L.total;

        pack_fast_rnnt_arrays(H, pred_vocab, joint_h, embed_w.data(), wx0.data(), wh0.data(), b0.data(), wx1.data(),
                              wh1.data(), b1.data(), jpw.data(), jpb.data(),
                              reinterpret_cast<__fp16 *>(blob.data() + L.off_wx0),
                              reinterpret_cast<int8_t *>(blob.data() + L.off_wh0_i8),
                              reinterpret_cast<float *>(blob.data() + L.off_wh0_sw),
                              reinterpret_cast<int8_t *>(blob.data() + L.off_w1_i8),
                              reinterpret_cast<float *>(blob.data() + L.off_w1_sw),
                              reinterpret_cast<float *>(blob.data() + L.off_b1),
                              reinterpret_cast<int8_t *>(blob.data() + L.off_jp_i8),
                              reinterpret_cast<float *>(blob.data() + L.off_jp_sw),
                              reinterpret_cast<float *>(blob.data() + L.off_jp_b));
        auto * jo_i8 = reinterpret_cast<int8_t *>(blob.data() + L.off_jo_i8);
        auto * jo_sw = reinterpret_cast<float *>(blob.data() + L.off_jo_sw);
        for (int r = 0; r < joint_n; ++r) {
            quantize_row_i8(jow.data() + static_cast<size_t>(r) * static_cast<size_t>(joint_h), joint_h,
                            jo_i8 + static_cast<size_t>(r) * static_cast<size_t>(joint_h), jo_sw[r]);
        }
        std::memcpy(blob.data() + L.off_jo_b, job.data(), job.size() * sizeof(float));

        const std::string tmp_path = cache_path + ".tmp";
        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs || !ofs.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(L.total))) {
                std::remove(tmp_path.c_str());
                return false;
            }
        }
        if (std::rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            return false;
        }
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "parakeet ANE: built packed decoder cache (%.1f MiB): %s",
                static_cast<double>(L.total) / (1024.0 * 1024.0), cache_path.c_str());
        if (!try_map_cache(fw)) {
            return false;
        }
    } else {
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "parakeet ANE: mapped packed decoder cache (%.1f MiB clean mmap)",
                static_cast<double>(L.total) / (1024.0 * 1024.0));
    }

    out.head_kind                = HostHeadKind::RNNT;
    out.predictor.pred_hidden    = H;
    out.predictor.pred_vocab     = pred_vocab;
    out.predictor.lstm.assign(hp.pred_n_layers, HostLstmLayer{});
    out.joint.d_enc              = hp.enc_d_model;
    out.joint.pred_hidden        = H;
    out.joint.joint_h            = joint_h;
    out.joint.joint_n            = joint_n;
    out.joint.activation         = hp.joint_activation;
    out.tdt_durations            = hp.tdt_durations;
    out.tdt_max_symbols          = hp.tdt_max_symbols;
    out.tdt_global_symbol_budget = hp.tdt_global_symbol_budget;
    out.n_vocab                  = pred_vocab - 1;
    out.blank_id                 = pred_vocab - 1;
    out.fast_rnnt                = std::move(fw);
    return true;
}

void prefetch_fast_rnnt(const HostDecoderWeights & w) {
#if !defined(_WIN32)
    if (w.fast_rnnt != nullptr && w.fast_rnnt->mmap_backing.addr() != nullptr &&
        w.fast_rnnt->mmap_backing.size() > 0) {
        (void) madvise(w.fast_rnnt->mmap_backing.addr(), w.fast_rnnt->mmap_backing.size(), MADV_WILLNEED);
    }
#else
    (void) w;
#endif
}

#else

struct FastRnntWeights {
    bool ready = false;
};

static void build_fast_rnnt_weights(HostDecoderWeights &) {}

bool build_ane_fast_decoder_from_gguf(const std::string &, const ParakeetHParams &, HostDecoderWeights &) {
    return false;
}

void prefetch_fast_rnnt(const HostDecoderWeights &) {}

#endif

HostDecoderWeights::HostDecoderWeights()  = default;
HostDecoderWeights::~HostDecoderWeights() = default;

// Resolve a decode thread count: n_threads <= 0 means "auto" →
// default_n_threads() (min(8, usable cpus)), matching the encoder.
static int resolve_decode_threads(int n_threads) {
    return n_threads > 0 ? n_threads : transcribe::default_n_threads();
}

transcribe_status build_host_decoder_weights(const ParakeetModel & model, HostDecoderWeights & out) {
    const ParakeetHParams & hp = model.hparams;
    const ParakeetWeights & w  = model.weights;

    // Head-kind dispatch. CTC skips predictor/joint entirely; RNNT and
    // TDT share the predictor + joint mirror code below.
    switch (hp.head_kind) {
        case HeadKind::TDT:
            out.head_kind = HostHeadKind::TDT;
            break;
        case HeadKind::RNNT:
            out.head_kind = HostHeadKind::RNNT;
            break;
        case HeadKind::CTC:
            out.head_kind = HostHeadKind::CTC;
            break;
    }

    if (hp.head_kind == HeadKind::CTC) {
        // CTC head mirror. Source weight ne [1, d_model, n_classes]
        // (PyTorch [n_classes, d_model, 1]); bytes are already row-major
        // [n_classes, d_model] as the host decoder consumes them. Bias is
        // [n_classes].
        out.ctc_head.n_classes = hp.head_ctc_n_classes;
        out.ctc_head.blank_id  = hp.head_ctc_n_classes - 1;  // NeMo convention
        out.ctc_head.d_enc     = hp.enc_d_model;

        if (!read_tensor_to_f32(w.ctc_head.weight, out.ctc_head.weight)) {
            return TRANSCRIBE_ERR_GGUF;
        }
        if (!read_tensor_to_f32(w.ctc_head.bias, out.ctc_head.bias)) {
            return TRANSCRIBE_ERR_GGUF;
        }

        const size_t expected_w = static_cast<size_t>(out.ctc_head.n_classes) * static_cast<size_t>(out.ctc_head.d_enc);
        if (out.ctc_head.weight.size() != expected_w) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                    "parakeet decoder: head.ctc.weight size %zu "
                    "!= n_classes*d_enc %zu",
                    out.ctc_head.weight.size(), expected_w);
            return TRANSCRIBE_ERR_GGUF;
        }
        if (static_cast<int>(out.ctc_head.bias.size()) != out.ctc_head.n_classes) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                    "parakeet decoder: head.ctc.bias size %zu "
                    "!= n_classes %d",
                    out.ctc_head.bias.size(), out.ctc_head.n_classes);
            return TRANSCRIBE_ERR_GGUF;
        }

        out.tdt_durations.clear();
        out.tdt_max_symbols = 0;
        out.blank_id        = out.ctc_head.blank_id;
        out.n_vocab         = out.ctc_head.n_classes - 1;
        return TRANSCRIBE_OK;
    }

    // ----- Predictor mirror (TDT, RNNT) -----
    out.predictor.pred_hidden = hp.pred_hidden;
    out.predictor.pred_vocab  = hp.pred_vocab;

    if (!read_tensor_to_f32(w.predictor.embed_w, out.predictor.embed_w)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    // Sanity-check the flattened size against the catalog shape.
    {
        const size_t expected = static_cast<size_t>(hp.pred_vocab) * static_cast<size_t>(hp.pred_hidden);
        if (out.predictor.embed_w.size() != expected) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                    "parakeet decoder: pred.embed.weight size %zu "
                    "!= pred_vocab*pred_hidden %zu",
                    out.predictor.embed_w.size(), expected);
            return TRANSCRIBE_ERR_GGUF;
        }
    }

    out.predictor.lstm.assign(hp.pred_n_layers, HostLstmLayer{});
    for (int i = 0; i < hp.pred_n_layers; ++i) {
        const auto & lw = w.predictor.lstm[i];
        auto &       lh = out.predictor.lstm[i];
        if (!read_tensor_to_f32(lw.Wx, lh.Wx)) {
            return TRANSCRIBE_ERR_GGUF;
        }
        if (!read_tensor_to_f32(lw.Wh, lh.Wh)) {
            return TRANSCRIBE_ERR_GGUF;
        }
        if (!read_tensor_to_f32(lw.b, lh.b)) {
            return TRANSCRIBE_ERR_GGUF;
        }

        const size_t gates    = static_cast<size_t>(4 * hp.pred_hidden);
        const size_t mat_size = gates * static_cast<size_t>(hp.pred_hidden);
        if (lh.Wx.size() != mat_size || lh.Wh.size() != mat_size) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: pred.lstm.%d Wx/Wh wrong size", i);
            return TRANSCRIBE_ERR_GGUF;
        }
        if (lh.b.size() != gates) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: pred.lstm.%d bias wrong size", i);
            return TRANSCRIBE_ERR_GGUF;
        }
    }

    // Make the predictor LSTM weights resident. Fatal: a failure means
    // the model cannot decode — fail fast at load.
    if (!build_pred_weights(out.predictor)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: predictor ggml weight build failed");
        return TRANSCRIBE_ERR_BACKEND;
    }

    // ----- Joint mirror -----
    out.joint.d_enc       = hp.enc_d_model;
    out.joint.pred_hidden = hp.pred_hidden;
    out.joint.joint_h     = hp.joint_hidden;
    out.joint.joint_n     = hp.joint_n_classes();
    out.joint.activation  = hp.joint_activation;

    // enc/pred/out_b are mirrored to host fp32; out_w is NOT mirrored
    // here (build_joint_weight dequantizes it from the model tensor).
    if (!read_tensor_to_f32(w.joint.enc_w, out.joint.enc_w)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.joint.enc_b, out.joint.enc_b)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.joint.pred_w, out.joint.pred_w)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.joint.pred_b, out.joint.pred_b)) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!read_tensor_to_f32(w.joint.out_b, out.joint.out_b)) {
        return TRANSCRIBE_ERR_GGUF;
    }

    // Make the joint weights resident as fp32 ggml tensors. Fatal: a
    // failure means the model cannot decode — fail fast at load.
    if (w.joint.out_w == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: joint out_w missing");
        return TRANSCRIBE_ERR_GGUF;
    }
    const int ne0 = static_cast<int>(w.joint.out_w->ne[0]);
    const int ne1 = static_cast<int>(w.joint.out_w->ne[1]);
    if (ne0 != out.joint.joint_h || ne1 != out.joint.joint_n) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: out_w ne [%d,%d] != [joint_h=%d, joint_n=%d]", ne0, ne1,
                out.joint.joint_h, out.joint.joint_n);
        return TRANSCRIBE_ERR_GGUF;
    }
    if (!build_joint_weight(out.joint, w.joint.out_w)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: joint ggml weight build failed");
        return TRANSCRIBE_ERR_BACKEND;
    }

    // ----- TDT params -----
    out.tdt_durations            = hp.tdt_durations;
    out.tdt_max_symbols          = hp.tdt_max_symbols;
    out.tdt_global_symbol_budget = hp.tdt_global_symbol_budget;
    out.n_vocab                  = hp.pred_vocab - 1;  // raw SP vocab size
    out.blank_id                 = hp.pred_vocab - 1;  // blank lives at vocab_size

    build_fast_rnnt_weights(out);

    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// LSTM state
// ---------------------------------------------------------------------------

void LstmState::reset(int n_layers, int pred_hidden) {
    h.resize(static_cast<size_t>(n_layers));
    c.resize(static_cast<size_t>(n_layers));
    for (int layer = 0; layer < n_layers; ++layer) {
        h[static_cast<size_t>(layer)].assign(static_cast<size_t>(pred_hidden), 0.0f);
        c[static_cast<size_t>(layer)].assign(static_cast<size_t>(pred_hidden), 0.0f);
    }
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

namespace {

// One predictor step on the ggml graph: reads prev_state, writes the new
// step's (h, c) into new_state, returns a borrowed pointer into
// new_state.h.back(). Feeds prev state + embedding into the resident
// per-call graph, computes, reads new state back into the host LstmState.
// Caller guarantees g.ready and that new_state is sized to (L, H). Returns
// nullptr if the graph compute fails.
const float * predictor_step_ggml(const HostPredictor & predictor,
                                  PredGraph &           g,
                                  int                   last_token,
                                  const LstmState &     prev_state,
                                  LstmState &           new_state,
                                  std::vector<float> &  scratch_x) {
    const int H = predictor.pred_hidden;
    if (static_cast<int>(scratch_x.size()) < H) {
        scratch_x.resize(static_cast<size_t>(H));
    }

    // Embed lookup (or start-state zeros).
    const size_t  hb    = static_cast<size_t>(H) * sizeof(float);
    const float * x_src = nullptr;
    if (last_token < 0) {
        std::fill_n(scratch_x.data(), H, 0.0f);
        x_src = scratch_x.data();
    } else {
        x_src = predictor.embed_w.data() + static_cast<size_t>(last_token) * static_cast<size_t>(H);
        if (transcribe::debug::enabled()) {
            std::memcpy(scratch_x.data(), x_src, hb);
        }
    }
    ggml_backend_tensor_set(g.x, x_src, 0, hb);
    for (int l = 0; l < g.L; ++l) {
        ggml_backend_tensor_set(g.ph[l], prev_state.h[static_cast<size_t>(l)].data(), 0, hb);
        ggml_backend_tensor_set(g.pc[l], prev_state.c[static_cast<size_t>(l)].data(), 0, hb);
    }

    if (const ggml_status gs = ggml_backend_graph_compute(g.backend, g.graph); gs != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: predictor compute failed (%d)", static_cast<int>(gs));
        return nullptr;
    }

    for (int l = 0; l < g.L; ++l) {
        ggml_backend_tensor_get(g.nh[l], new_state.h[static_cast<size_t>(l)].data(), 0, hb);
        ggml_backend_tensor_get(g.nc[l], new_state.c[static_cast<size_t>(l)].data(), 0, hb);
    }
    return new_state.h.back().data();
}

void normalize_joint_dump(const HostJoint & j, float * out_logits) {
    // log_softmax over the full joint output matches NeMo's CPU-inference
    // representation of joint_after_projection. It is a uniform per-row
    // shift, so it leaves token/duration argmax AND token_confidence
    // (which re-softmaxes the token sub-range) invariant — the decode
    // output is bit-identical with or without it. It is only needed to
    // make the dec.joint.0 dump element-wise comparable to NeMo's
    // normalized reference, so skip it unless dumping.
    if (transcribe::debug::enabled()) {
        float max_v = out_logits[0];
        for (int i = 1; i < j.joint_n; ++i) {
            if (out_logits[i] > max_v) {
                max_v = out_logits[i];
            }
        }
        double sum = 0.0;
        for (int i = 0; i < j.joint_n; ++i) {
            sum += std::exp(static_cast<double>(out_logits[i] - max_v));
        }
        const float log_sum = static_cast<float>(std::log(sum)) + max_v;
        for (int i = 0; i < j.joint_n; ++i) {
            out_logits[i] -= log_sum;
        }
    }
}

// Speculate across consecutive encoder frames while the predictor is unchanged.
// A token invalidates every remaining lane; blanks can reuse any covered frame,
// including TDT duration jumps. The caller still owns every state/budget advance.
struct GreedyJoint {
    // Large vocabularies and multi-frame TDT jumps make discarded speculative
    // logits costlier than the saved dispatches; project inside JointGraph and
    // evaluate one joint column per dispatch.
    explicit GreedyJoint(int joint_n, bool short_hops = true) :
        batch_size(joint_n <= 2048 && short_hops ? 4 : 1),
        cached(static_cast<size_t>(batch_size) * static_cast<size_t>(joint_n)) {}

    const int          batch_size;
    int                first      = 0;
    int                end        = 0;
    int                dispatches = 0;
    std::vector<float> cached;

    const float * step(const HostJoint &          j,
                       JointGraph &               graph,
                       const PredGraph &          pred,
                       const float *              pred_state,
                       const std::vector<float> & enc,
                       int                        frame,
                       int                        frames,
                       bool                       predictor_changed) {
        if (predictor_changed) {
            if (graph.projected) {
                ggml_backend_tensor_copy(pred.projected, graph.pred_in);
            } else {
                ggml_backend_tensor_set(graph.pred_in, pred_state, 0,
                                        static_cast<size_t>(j.pred_hidden) * sizeof(float));
            }
            end = 0;
        }
        if (frame < first || frame >= end) {
            first                  = frame;
            end                    = std::min(frames, frame + batch_size);
            const size_t row_bytes = static_cast<size_t>(j.joint_h) * sizeof(float);
            ggml_backend_tensor_set(graph.enc_in, enc.data() + static_cast<size_t>(frame) * j.joint_h, 0,
                                    static_cast<size_t>(end - first) * row_bytes);
            // Fixed-width graph: pad the tail with the final valid frame. These
            // lanes are never consumed, and cannot read beyond the encoder.
            for (int lane = end - first; lane < batch_size; ++lane) {
                ggml_backend_tensor_set(graph.enc_in, enc.data() + static_cast<size_t>(end - 1) * j.joint_h,
                                        static_cast<size_t>(lane) * row_bytes, row_bytes);
            }
            if (const ggml_status gs = ggml_backend_graph_compute(graph.backend, graph.graph);
                gs != GGML_STATUS_SUCCESS) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: joint compute failed (%d)",
                        static_cast<int>(gs));
                return nullptr;
            }
            ++dispatches;
            ggml_backend_tensor_get(graph.logits, cached.data(), 0, cached.size() * sizeof(float));
        }
        float * row = cached.data() + static_cast<size_t>(frame - first) * j.joint_n;
        normalize_joint_dump(j, row);
        return row;
    }
};

// Compute the per-utterance encoder projection out[T, joint_h] =
// enc_out[T, d_enc] @ enc_w^T + enc_b as a single GEMM on `backend`
// (the shared decoder pool). Weight + bias are the model-resident
// j.g_enc_w / j.g_enc_b; only the input and result are allocated here.
// At n = T the matmul is a real GEMM (tinyBLAS engages with
// GGML_LLAMAFILE=ON). Returns false on ggml failure (→ hard decode error).
bool precompute_enc_proj_ggml(const HostJoint &    j,
                              ggml_backend_t       backend,
                              const float *        enc_out,
                              int                  T,
                              int                  d_enc,
                              std::vector<float> & out) {
    if (backend == nullptr || j.g_enc_w == nullptr || j.g_enc_b == nullptr) {
        return false;
    }
    const int joint_h = j.joint_h;
    out.resize(static_cast<size_t>(T) * static_cast<size_t>(joint_h));

    ggml_init_params ip{};
    ip.mem_size        = ggml_tensor_overhead() * 6 + ggml_graph_overhead();
    ip.mem_buffer      = nullptr;
    ip.no_alloc        = true;
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor * in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_enc, T);
    ggml_set_input(in);
    ggml_tensor * mm  = ggml_mul_mat(ctx, j.g_enc_w, in);  // [joint_h, T]
    ggml_tensor * res = ggml_add(ctx, mm, j.g_enc_b);      // + [joint_h] (broadcast over T)
    ggml_set_output(res);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(in, enc_out, 0, static_cast<size_t>(T) * static_cast<size_t>(d_enc) * sizeof(float));

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, res);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        safe_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_get(res, out.data(), 0, static_cast<size_t>(T) * static_cast<size_t>(joint_h) * sizeof(float));

    safe_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

// Argmax over a contiguous fp32 range. Returns the index of the
// largest value; ties go to the first occurrence (matches the numpy
// argmax convention). The decoder uses this for both the token and
// duration argmaxes.
int argmax_range(const float * data, int n) {
    int   best_i = 0;
    float best_v = data[0];
    for (int i = 1; i < n; ++i) {
        if (data[i] > best_v) {
            best_v = data[i];
            best_i = i;
        }
    }
    return best_i;
}

// Token argmax under an optional script mask (allowed_languages). Without a
// mask, or with nothing blocked, it is argmax_range.
int argmax_tokens(const float * data, int n, const allowed::ScriptMask * mask) {
    return mask != nullptr && mask->active() ? mask->argmax(data, n) : argmax_range(data, n);
}

// Entropy-based confidence over a token-logit slice. Mirrors the
// reference ParakeetTDT.decode_greedy path:
//
//     token_probs = softmax(token_logits)
//     entropy     = -sum(p * log(p + 1e-10))
//     max_entropy = log(vocab_size + 1)
//     confidence  = 1 - entropy / max_entropy
//
// In our terms `vocab_size + 1 == pred_vocab == n_token_classes`.
// The result lives in [0, 1] modulo the +1e-10 epsilon (which
// matches the reference verbatim, including its slight
// negative-bias for nearly-uniform distributions).
float token_confidence(const float * token_logits, int n_token_classes, std::vector<float> & scratch_probs) {
    // Numerically stable softmax: subtract max before exp.
    float max_logit = token_logits[0];
    for (int i = 1; i < n_token_classes; ++i) {
        if (token_logits[i] > max_logit) {
            max_logit = token_logits[i];
        }
    }
    if (static_cast<int>(scratch_probs.size()) < n_token_classes) {
        scratch_probs.resize(static_cast<size_t>(n_token_classes));
    }
    double sum_exp = 0.0;
#if TRANSCRIBE_HAS_BLAS && defined(__APPLE__)
    for (int i = 0; i < n_token_classes; ++i) {
        scratch_probs[static_cast<size_t>(i)] = token_logits[i] - max_logit;
    }
    int n_cls = n_token_classes;
    vvexpf(scratch_probs.data(), scratch_probs.data(), &n_cls);
    for (int i = 0; i < n_token_classes; ++i) {
        sum_exp += static_cast<double>(scratch_probs[static_cast<size_t>(i)]);
    }
    const float inv_sum = static_cast<float>(1.0 / sum_exp);
    // For p < 1e-6, -p * log(p + 1e-10) < 1.4e-5 (negligible vs max_entropy ~ 6.93),
    // while avoiding 1000+ scalar log() calls on near-zero tail classes.
    double      entropy = 0.0;
    for (int i = 0; i < n_token_classes; ++i) {
        const float p = scratch_probs[static_cast<size_t>(i)] * inv_sum;
        if (p > 1e-7f) {
            entropy -= static_cast<double>(p) * std::log(static_cast<double>(p) + 1e-10);
        }
    }
#else
    for (int i = 0; i < n_token_classes; ++i) {
        const float e                         = std::exp(token_logits[i] - max_logit);
        scratch_probs[static_cast<size_t>(i)] = e;
        sum_exp += static_cast<double>(e);
    }
    const float inv_sum = static_cast<float>(1.0 / sum_exp);
    double      entropy = 0.0;
    for (int i = 0; i < n_token_classes; ++i) {
        const float p = scratch_probs[static_cast<size_t>(i)] * inv_sum;
        // +1e-10 matches the reference.
        entropy -= static_cast<double>(p) * std::log(static_cast<double>(p) + 1e-10);
    }
#endif
    const double max_entropy = std::log(static_cast<double>(n_token_classes));
    if (max_entropy <= 0.0) {
        return 1.0f;
    }
    return static_cast<float>(1.0 - entropy / max_entropy);
}

}  // namespace

// ---------------------------------------------------------------------------
// Greedy decode driver
// ---------------------------------------------------------------------------

transcribe_status decode_tdt_greedy(const HostDecoderWeights &  w,
                                    const float *               enc_out,
                                    int                         T_enc,
                                    int                         d_enc,
                                    int                         n_threads,
                                    std::vector<TdtToken> &     out_tokens,
                                    DecodeCapture *             capture,
                                    const allowed::ScriptMask * mask) {
    if (enc_out == nullptr || T_enc <= 0 || d_enc <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (d_enc != w.joint.d_enc) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "parakeet decoder: enc d_model mismatch (got %d, "
                "expected %d)",
                d_enc, w.joint.d_enc);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    const int nt          = resolve_decode_threads(n_threads);
    const int n_layers    = static_cast<int>(w.predictor.lstm.size());
    const int H           = w.predictor.pred_hidden;
    const int n_token_cls = w.predictor.pred_vocab;  // == vocab_size + 1
    const int n_dur       = static_cast<int>(w.tdt_durations.size());
    const int blank_id    = w.blank_id;

    // All-ggml decode on ONE shared threadpool: PredGraph owns the
    // backend + pool; enc_proj and the joint graph borrow it. pg is
    // declared first so it is destroyed LAST (jg's buffer lives on pg's
    // backend). Built per decode call, reentrant. A build failure is a
    // hard decode error.
    PredGraph   pg;
    JointGraph  jg;
    GreedyJoint joint(w.joint.joint_n, std::all_of(w.tdt_durations.begin(), w.tdt_durations.end(),
                                                   [](int duration) { return duration <= 1; }));
    const bool  cache_pred_proj = joint.batch_size > 1;
    build_pred_graph(pg, w.predictor, nt, cache_pred_proj ? &w.joint : nullptr);
    if (pg.ready) {
        build_joint_graph(jg, w.joint, pg.backend, joint.batch_size, cache_pred_proj);
    }
    if (!pg.ready || !jg.ready) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: ggml decode graph build failed");
        return TRANSCRIBE_ERR_BACKEND;
    }

    // Two LSTM states, both pre-sized: `state` is the committed
    // state we read from each iteration; `next_state` is where the
    // predictor writes the new step's outputs. On a non-blank
    // emission we swap; on a blank emission we just discard the
    // contents of `next_state` (overwritten on the next iteration).
    LstmState state;
    LstmState next_state;
    state.reset(n_layers, H);
    next_state.reset(n_layers, H);

    // Precompute encoder projections for all T_enc frames (decode-state
    // independent; one sgemm before the loop). See precompute_enc_proj_ggml.
    std::vector<float> enc_proj_all;
    const int64_t      t_enc_proj_start = ggml_time_us();
    if (!precompute_enc_proj_ggml(w.joint, pg.backend, enc_out, T_enc, d_enc, enc_proj_all)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: enc_proj graph failed");
        return TRANSCRIBE_ERR_BACKEND;
    }
    const int64_t t_enc_proj_us = ggml_time_us() - t_enc_proj_start;

    // Per-call scratch reused across every decode step.
    std::vector<float> scratch_x;
    std::vector<float> scratch_probs;

    int last_token  = -1;  // sentinel: no previous token (start state)
    int step        = 0;
    int new_symbols = 0;

    // Runaway-protection cap; legitimate transcriptions never approach it.
    const int max_iters = 16 * T_enc + 1024;
    int       iter      = 0;
    int64_t   t_pred_us = 0, t_joint_us = 0, t_conf_us = 0;

    // On a blank emission (last_token, state) are preserved, so the
    // predictor would write the same next_state next iteration. Skip the
    // LSTM unroll and reuse the previous decoder_out; recompute on a
    // non-blank emission (state.swap + last_token change). Bit-exact with
    // the unconditional path.
    bool predictor_dirty = true;

    // See ParakeetHParams::tdt_global_symbol_budget.
    const bool global_budget   = w.tdt_global_symbol_budget;
    int64_t    steps_remaining = static_cast<int64_t>(w.tdt_max_symbols) * T_enc;

    while (step < T_enc && iter < max_iters && (!global_budget || steps_remaining > 0)) {
        ++iter;

        // ----- Predictor (one LSTM step) -----
        const int64_t t0                = ggml_time_us();
        const bool    predictor_changed = predictor_dirty;
        const float * decoder_out       = nullptr;
        if (predictor_dirty) {
            decoder_out = predictor_step_ggml(w.predictor, pg, last_token, state, next_state, scratch_x);
            if (decoder_out == nullptr) {
                return TRANSCRIBE_ERR_BACKEND;
            }
            predictor_dirty = false;
        } else {
            decoder_out = next_state.h.back().data();
        }
        const int64_t t1 = ggml_time_us();

        // ----- Joint (using precomputed encoder projection) -----
        const float * token_logits =
            joint.step(w.joint, jg, pg, decoder_out, enc_proj_all, step, T_enc, predictor_changed);
        if (token_logits == nullptr) {
            return TRANSCRIBE_ERR_BACKEND;
        }
        const int64_t t2 = ggml_time_us();
        t_pred_us += t1 - t0;
        t_joint_us += t2 - t1;

        // ----- Argmax (token + duration) -----
        const float * duration_logits = token_logits + n_token_cls;

        const int pred_token = argmax_tokens(token_logits, n_token_cls, mask);
        const int decision   = argmax_range(duration_logits, n_dur);
        const int duration   = w.tdt_durations[static_cast<size_t>(decision)];

        // Optional dump of the first decode step (start state, encoder
        // frame 0): embed input, per-layer LSTM h, joint logits. Mirrors
        // the Python reference dumper's decode subcommand.
        if (iter == 1 && transcribe::debug::enabled()) {
            // Predictor scratch_x at start: zeros (vector of length H).
            const long long s_h = H;
            transcribe::debug::dump_host_f32("dec.embed.0", scratch_x.data(), s_h, &s_h, 1, "decoder.embed");

            for (int layer = 0; layer < n_layers; ++layer) {
                char name_h[64];
                char name_c[64];
                std::snprintf(name_h, sizeof(name_h), "dec.lstm.%d.h.0", layer);
                std::snprintf(name_c, sizeof(name_c), "dec.lstm.%d.c.0", layer);
                transcribe::debug::dump_host_f32(name_h, next_state.h[layer].data(), s_h, &s_h, 1, "decoder.lstm");
                transcribe::debug::dump_host_f32(name_c, next_state.c[layer].data(), s_h, &s_h, 1, "decoder.lstm");
            }

            const long long s_n = w.joint.joint_n;
            transcribe::debug::dump_host_f32("dec.joint.0", token_logits, s_n, &s_n, 1, "decoder.joint");
        }

        // ----- TDT emit + state advance -----
        const bool is_blank = (pred_token == blank_id);
        if (!is_blank) {
            const int64_t tc0 = ggml_time_us();
            const float   p   = token_confidence(token_logits, n_token_cls, scratch_probs);
            t_conf_us += ggml_time_us() - tc0;
            TdtToken tok;
            tok.id              = pred_token;
            tok.p               = p;
            tok.step_at_emit    = step;
            tok.duration_frames = duration;
            if (capture != nullptr && out_tokens.size() % DecodeCapture::k_checkpoint_every == 0) {
                capture->checkpoints.push_back({ static_cast<int>(out_tokens.size()), last_token, state });
            }
            out_tokens.push_back(tok);

            last_token = pred_token;
            std::swap(state, next_state);  // commit
            predictor_dirty = true;
        }

        if (global_budget) {
            step += (is_blank && duration == 0) ? 1 : duration;
            --steps_remaining;
            continue;
        }

        // Step / stuck advance. Matches the reference:
        //   step += duration
        //   new_symbols += 1
        //   if duration != 0: new_symbols = 0
        //   elif max_symbols and new_symbols >= max_symbols:
        //       step += 1; new_symbols = 0
        step += duration;
        new_symbols += 1;
        if (duration != 0) {
            new_symbols = 0;
        } else if (w.tdt_max_symbols > 0 && new_symbols >= w.tdt_max_symbols) {
            step += 1;
            new_symbols = 0;
        } else if (is_blank && w.tdt_max_symbols > 0) {
            // A blank with duration 0 leaves (step, last_token, state)
            // unchanged, so every following iteration is identical until
            // max_symbols forces the step to advance. Fast-forward those
            // repeated no-op loops without changing the observable result.
            const int skip = w.tdt_max_symbols - new_symbols;
            if (skip > 0 && iter + skip < max_iters) {
                iter += skip;
                step += 1;
                new_symbols = 0;
            }
        }
    }

    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG,
            "decoder: %d iters, %d tokens, T_enc=%d  "
            "enc_proj=%.1f ms  pred=%.1f ms  joint=%.1f ms  conf=%.1f ms  "
            "total=%.1f ms  per_iter=%.0f us",
            iter, static_cast<int>(out_tokens.size()), T_enc, t_enc_proj_us / 1000.0, t_pred_us / 1000.0,
            t_joint_us / 1000.0, t_conf_us / 1000.0, (t_enc_proj_us + t_pred_us + t_joint_us + t_conf_us) / 1000.0,
            static_cast<double>(t_pred_us + t_joint_us) / std::max(iter, 1));

    if (iter >= max_iters && !global_budget) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "parakeet decoder: hit iteration cap (%d) — pathological "
                "logits or loop bug",
                max_iters);
        return TRANSCRIBE_ERR_BACKEND;
    }
    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG, "decoder: joint dispatches=%d batch=%d", joint.dispatches, joint.batch_size);
    if (capture != nullptr) {
        capture->enc_proj             = std::move(enc_proj_all);
        capture->enc_proj_first_frame = 0;
    }
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// RNNT greedy decode
// ---------------------------------------------------------------------------
//
// Same predictor + joint forward as TDT, but the joint emits exactly
// `vocab+1` logits (no duration extras). Step rule:
//
//   per iteration:
//     run predictor (one LSTM step)
//     run joint -> token_logits[vocab+1]
//     argmax -> pred_token
//     if pred_token == blank:
//         step += 1
//         new_symbols = 0
//     else:
//         emit token, swap predictor state, last_token = pred_token
//         new_symbols += 1
//         if max_symbols and new_symbols >= max_symbols:
//             step += 1; new_symbols = 0   # break out of stuck-on-frame loop
//
// Mirrors NeMo's `RNNTGreedyDecodeInfer.step_per_frame` (without
// duration). Matches the reference dump points (`dec.embed.0`,
// `dec.lstm.{layer}.{h,c}.0`, `dec.joint.0`) emitted on iter 1.

#if (defined(__aarch64__) || defined(__arm64__)) && TRANSCRIBE_HAS_BLAS
static transcribe_status decode_rnnt_greedy_fast(const HostDecoderWeights &  w,
                                                 const float *               enc_out,
                                                 int                         T_enc,
                                                 int                         d_enc,
                                                 std::vector<TdtToken> &     out_tokens,
                                                 DecodeCapture *             capture,
                                                 const allowed::ScriptMask * mask,
                                                 bool                        enc_is_projected,
                                                 LstmState *                 state_io      = nullptr,
                                                 int *                       last_token_io = nullptr,
                                                 int                         frame_offset  = 0) {
    FastRnntWeights & fw       = *w.fast_rnnt;
    const int         H        = fw.H;
    const int         G        = 4 * H;
    const int         K1       = 2 * H;
    const int         joint_h  = fw.joint_h;
    const int         joint_n  = fw.joint_n;
    const int         blank_id = w.blank_id;
    const float *     jo_w     = fw.jo_w_i8_p ? nullptr : static_cast<const float *>(w.joint.gw_w->data);
    const float *     jo_b     = fw.jo_b_p ? fw.jo_b_p : static_cast<const float *>(w.joint.gw_b->data);

    std::vector<float> enc_proj_buf;
    const float *      enc_proj_ptr = nullptr;
    const int64_t      t_ep0        = ggml_time_us();
    if (enc_is_projected) {
        enc_proj_ptr = enc_out;
        if (capture != nullptr) {
            enc_proj_buf.assign(enc_out, enc_out + static_cast<size_t>(T_enc) * static_cast<size_t>(joint_h));
        }
    } else {
        const auto * ew = static_cast<const float *>(w.joint.g_enc_w->data);
        const auto * eb = static_cast<const float *>(w.joint.g_enc_b->data);
        enc_proj_buf.resize(static_cast<size_t>(T_enc) * static_cast<size_t>(joint_h));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T_enc, joint_h, d_enc, 1.0f, enc_out, d_enc, ew, d_enc,
                    0.0f, enc_proj_buf.data(), joint_h);
        for (int t = 0; t < T_enc; ++t) {
            float * row = enc_proj_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(joint_h);
            for (int j = 0; j < joint_h; ++j) {
                row[j] += eb[j];
            }
        }
        enc_proj_ptr = enc_proj_buf.data();
    }
    const int64_t t_enc_proj_us = ggml_time_us() - t_ep0;

    std::vector<float> h0(static_cast<size_t>(H), 0.0f);
    std::vector<float> c0(static_cast<size_t>(H), 0.0f);
    std::vector<float> h1(static_cast<size_t>(H), 0.0f);
    std::vector<float> c1(static_cast<size_t>(H), 0.0f);
    int                init_last_token = -1;
    if (state_io != nullptr) {
        const bool valid_state =
            state_io->h.size() == 2 && state_io->c.size() == 2 && static_cast<int>(state_io->h[0].size()) == H &&
            static_cast<int>(state_io->c[0].size()) == H && static_cast<int>(state_io->h[1].size()) == H &&
            static_cast<int>(state_io->c[1].size()) == H;
        if (valid_state) {
            h0 = state_io->h[0];
            c0 = state_io->c[0];
            h1 = state_io->h[1];
            c1 = state_io->c[1];
            if (last_token_io != nullptr) {
                init_last_token = *last_token_io;
            }
        } else {
            state_io->reset(2, H);
            if (last_token_io != nullptr) {
                *last_token_io = -1;
            }
        }
    }
    std::vector<float>  nh0(static_cast<size_t>(H), 0.0f);
    std::vector<float>  nc0(static_cast<size_t>(H), 0.0f);
    std::vector<float>  nh1(static_cast<size_t>(H), 0.0f);
    std::vector<float>  nc1(static_cast<size_t>(H), 0.0f);
    std::vector<int8_t> q0(static_cast<size_t>(H));
    std::vector<float>  cat_x(static_cast<size_t>(K1));
    std::vector<int8_t> q1(static_cast<size_t>(K1));
    std::vector<int8_t> qout(static_cast<size_t>(H));
    std::vector<float>  pred_proj(static_cast<size_t>(joint_h));
    std::vector<float>  h_joint(static_cast<size_t>(joint_h));
    std::vector<float>  logits(static_cast<size_t>(joint_n));
    std::vector<float>  scratch_probs;

    const bool use_pool = (fw.pool->n_threads > 1);

    auto run_pred_step = [&](int last_token) {
        const int      tok_row = (last_token >= 0 && last_token < fw.pred_vocab) ? last_token : fw.pred_vocab;
        const __fp16 * wx_row  = fw.wx0_emb_lut_p + static_cast<size_t>(tok_row) * static_cast<size_t>(G);

        // Layer 0: quantize h0, run interleaved 4-gate dot + LSTM update.
        const float       sx0  = quantize_f32_to_i8(h0.data(), H, q0.data());
        const float32x4_t vsx0 = vdupq_n_f32(sx0);
        auto              run_l0 = [&](int j0, int j1) {
            for (int j = j0; j < j1; ++j) {
                const int         base = 4 * j;
                const float32x4_t acc =
                    vcvtq_f32_s32(dot4_i8_vec(fw.wh0_i8_p + static_cast<size_t>(base) * static_cast<size_t>(H),
                                              q0.data(), H));
                const float32x4_t sw    = vmulq_f32(vld1q_f32(fw.wh0_sw_p + base), vsx0);
                const float32x4_t gates = vfmaq_f32(vcvt_f32_f16(vld1_f16(wx_row + base)), acc, sw);
                lstm_cell_step_4gates(gates, c0[j], nc0[j], nh0[j]);
            }
        };
        if (!use_pool) {
            run_l0(0, H);
        } else {
            constexpr int kChunkJ  = 32;
            const int     n_chunks = (H + kChunkJ - 1) / kChunkJ;
            fw.pool->run_chunks(n_chunks, [&](int c) {
                const int j0 = c * kChunkJ;
                run_l0(j0, std::min(H, j0 + kChunkJ));
            });
        }

        // Layer 1: quantize [nh0 | h1], run interleaved 4-gate dot + LSTM update.
        std::memcpy(cat_x.data(), nh0.data(), static_cast<size_t>(H) * sizeof(float));
        std::memcpy(cat_x.data() + H, h1.data(), static_cast<size_t>(H) * sizeof(float));
        const float       sx1  = quantize_f32_to_i8(cat_x.data(), K1, q1.data());
        const float32x4_t vsx1 = vdupq_n_f32(sx1);
        auto              run_l1 = [&](int j0, int j1) {
            for (int j = j0; j < j1; ++j) {
                const int         base = 4 * j;
                const float32x4_t acc =
                    vcvtq_f32_s32(dot4_i8_vec(fw.w1_cat_i8_p + static_cast<size_t>(base) * static_cast<size_t>(K1),
                                              q1.data(), K1));
                const float32x4_t sw    = vmulq_f32(vld1q_f32(fw.w1_cat_sw_p + base), vsx1);
                const float32x4_t gates = vfmaq_f32(vld1q_f32(fw.b1_interleaved_p + base), acc, sw);
                lstm_cell_step_4gates(gates, c1[j], nc1[j], nh1[j]);
            }
        };
        if (!use_pool) {
            run_l1(0, H);
        } else {
            constexpr int kChunkJ  = 32;
            const int     n_chunks = (H + kChunkJ - 1) / kChunkJ;
            fw.pool->run_chunks(n_chunks, [&](int c) {
                const int j0 = c * kChunkJ;
                run_l1(j0, std::min(H, j0 + kChunkJ));
            });
        }

        // joint.pred: quantize nh1, compute pred_proj [joint_h].
        const float       sxp  = quantize_f32_to_i8(nh1.data(), H, qout.data());
        const float32x4_t vsxp = vdupq_n_f32(sxp);
        auto              run_jp = [&](int r0, int r1) {
            for (int r = r0; r < r1; r += 4) {
                const float32x4_t acc =
                    vcvtq_f32_s32(dot4_i8_vec(fw.jp_i8_p + static_cast<size_t>(r) * static_cast<size_t>(H),
                                              qout.data(), H));
                const float32x4_t sw = vmulq_f32(vld1q_f32(fw.jp_sw_p + r), vsxp);
                vst1q_f32(pred_proj.data() + r, vfmaq_f32(vld1q_f32(fw.jp_b_p + r), acc, sw));
            }
        };
        if (!use_pool) {
            run_jp(0, joint_h);
        } else {
            constexpr int kChunkR  = 80;
            const int     n_chunks = (joint_h + kChunkR - 1) / kChunkR;
            fw.pool->run_chunks(n_chunks, [&](int c) {
                const int r0 = c * kChunkR;
                run_jp(r0, std::min(joint_h, r0 + kChunkR));
            });
        }
    };

    int       last_token      = init_last_token;
    int       step            = 0;
    int       new_symbols     = 0;
    const int max_iters       = 16 * T_enc + 1024;
    int       iter            = 0;
    bool      predictor_dirty = true;
    int64_t   t_pred_us = 0, t_joint_us = 0, t_conf_us = 0;

    std::unique_lock<std::mutex> pool_lock;

    struct BurstGuard {
        FastSpinPool * p = nullptr;

        ~BurstGuard() {
            if (p != nullptr) {
                p->end_burst();
            }
        }
    } burst_guard;

    if (use_pool) {
        pool_lock = std::unique_lock<std::mutex>(fw.pool_mtx);
        fw.pool->begin_burst();
        burst_guard.p = fw.pool.get();
    }

    const float32x4_t vzero = vdupq_n_f32(0.0f);

    while (step < T_enc && iter < max_iters) {
        ++iter;
        if (predictor_dirty) {
            const int64_t t0 = ggml_time_us();
            run_pred_step(last_token);
            t_pred_us += ggml_time_us() - t0;
            predictor_dirty = false;
        }

        const int64_t t1 = ggml_time_us();
        const float * ep = enc_proj_ptr + static_cast<size_t>(step) * static_cast<size_t>(joint_h);
        for (int j = 0; j < joint_h; j += 4) {
            vst1q_f32(h_joint.data() + j,
                      vmaxq_f32(vaddq_f32(vld1q_f32(ep + j), vld1q_f32(pred_proj.data() + j)), vzero));
        }
        if (fw.jo_w_i8_p != nullptr) {
            fast_joint_out_i8(fw, h_joint.data(), 1, logits.data(), use_pool);
        } else {
            std::memcpy(logits.data(), jo_b, static_cast<size_t>(joint_n) * sizeof(float));
            cblas_sgemv(CblasRowMajor, CblasNoTrans, joint_n, joint_h, 1.0f, jo_w, joint_h, h_joint.data(), 1, 1.0f,
                        logits.data(), 1);
        }
        t_joint_us += ggml_time_us() - t1;

        const int pred_token = argmax_tokens(logits.data(), joint_n, mask);
        if (pred_token == blank_id) {
            step += 1;
            new_symbols = 0;
        } else {
            const int64_t tc0 = ggml_time_us();
            const float   p   = token_confidence(logits.data(), joint_n, scratch_probs);
            t_conf_us += ggml_time_us() - tc0;

            TdtToken tok;
            tok.id              = pred_token;
            tok.p               = p;
            tok.step_at_emit    = frame_offset + step;
            tok.duration_frames = 1;
            if (capture != nullptr && out_tokens.size() % DecodeCapture::k_checkpoint_every == 0) {
                LstmState st_snap;
                st_snap.h = { h0, h1 };
                st_snap.c = { c0, c1 };
                capture->checkpoints.push_back({ static_cast<int>(out_tokens.size()), last_token, std::move(st_snap) });
            }
            out_tokens.push_back(tok);

            last_token = pred_token;
            h0.swap(nh0);
            c0.swap(nc0);
            h1.swap(nh1);
            c1.swap(nc1);
            predictor_dirty = true;

            new_symbols += 1;
            if (w.tdt_max_symbols > 0 && new_symbols >= w.tdt_max_symbols) {
                step += 1;
                new_symbols = 0;
            }
        }
    }

    if (state_io == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG,
                "decoder (rnnt-fast): %d iters, %d tokens, T_enc=%d  "
                "enc_proj=%.1f ms  pred=%.1f ms  joint=%.1f ms  conf=%.1f ms  "
                "total=%.1f ms",
                iter, static_cast<int>(out_tokens.size()), T_enc, t_enc_proj_us / 1000.0, t_pred_us / 1000.0,
                t_joint_us / 1000.0, t_conf_us / 1000.0, (t_enc_proj_us + t_pred_us + t_joint_us + t_conf_us) / 1000.0);
    }

    if (iter >= max_iters) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "parakeet decoder (rnnt-fast): hit iteration cap (%d) — "
                "pathological logits or loop bug",
                max_iters);
        return TRANSCRIBE_ERR_BACKEND;
    }
    if (state_io != nullptr) {
        state_io->h = { std::move(h0), std::move(h1) };
        state_io->c = { std::move(c0), std::move(c1) };
        if (last_token_io != nullptr) {
            *last_token_io = last_token;
        }
        if (capture != nullptr) {
            capture->enc_proj.insert(capture->enc_proj.end(), enc_proj_buf.begin(),
                                     enc_proj_buf.begin() + static_cast<std::ptrdiff_t>(T_enc) * joint_h);
        }
    } else if (capture != nullptr) {
        capture->enc_proj             = std::move(enc_proj_buf);
        capture->enc_proj_first_frame = 0;
    }
    return TRANSCRIBE_OK;
}
#endif

transcribe_status decode_rnnt_greedy(const HostDecoderWeights &  w,
                                     const float *               enc_out,
                                     int                         T_enc,
                                     int                         d_enc,
                                     int                         n_threads,
                                     std::vector<TdtToken> &     out_tokens,
                                     DecodeCapture *             capture,
                                     const allowed::ScriptMask * mask,
                                     bool                        enc_is_projected) {
    if (enc_out == nullptr || T_enc <= 0 || d_enc <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const int expected_d = enc_is_projected ? w.joint.joint_h : w.joint.d_enc;
    if (d_enc != expected_d) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "parakeet decoder (rnnt): enc dim mismatch (got %d, "
                "expected %d)",
                d_enc, expected_d);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

#if (defined(__aarch64__) || defined(__arm64__)) && TRANSCRIBE_HAS_BLAS
    if (w.fast_rnnt != nullptr && w.fast_rnnt->ready && !transcribe::debug::enabled()) {
        return decode_rnnt_greedy_fast(w, enc_out, T_enc, d_enc, out_tokens, capture, mask, enc_is_projected);
    }
#endif

    const int nt          = resolve_decode_threads(n_threads);
    const int n_layers    = static_cast<int>(w.predictor.lstm.size());
    const int H           = w.predictor.pred_hidden;
    const int n_token_cls = w.predictor.pred_vocab;  // == vocab + 1
    const int blank_id    = w.blank_id;

    // Per-call decode graphs (see decode_tdt_greedy for the lifecycle).
    PredGraph   pg;
    JointGraph  jg;
    GreedyJoint joint(w.joint.joint_n);
    const bool  cache_pred_proj = joint.batch_size > 1;
    build_pred_graph(pg, w.predictor, nt, cache_pred_proj ? &w.joint : nullptr);
    if (pg.ready) {
        build_joint_graph(jg, w.joint, pg.backend, joint.batch_size, cache_pred_proj);
    }
    if (!pg.ready || !jg.ready) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: ggml decode graph build failed");
        return TRANSCRIBE_ERR_BACKEND;
    }

    LstmState state;
    LstmState next_state;
    state.reset(n_layers, H);
    next_state.reset(n_layers, H);

    // Precompute encoder projections for all T_enc frames (same as TDT).
    std::vector<float> enc_proj_all;
    const int64_t      t_enc_proj_start = ggml_time_us();
    if (enc_is_projected) {
        enc_proj_all.assign(enc_out, enc_out + static_cast<size_t>(T_enc) * static_cast<size_t>(w.joint.joint_h));
    } else if (!precompute_enc_proj_ggml(w.joint, pg.backend, enc_out, T_enc, d_enc, enc_proj_all)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: enc_proj graph failed");
        return TRANSCRIBE_ERR_BACKEND;
    }
    const int64_t t_enc_proj_us = ggml_time_us() - t_enc_proj_start;

    std::vector<float> scratch_x;
    std::vector<float> scratch_probs;

    int last_token  = -1;
    int step        = 0;
    int new_symbols = 0;

    const int max_iters = 16 * T_enc + 1024;
    int       iter      = 0;
    int64_t   t_pred_us = 0, t_joint_us = 0, t_conf_us = 0;

    // Predictor-step cache (see decode_tdt_greedy). Bit-exact with the
    // unconditional path; elides 60-80% of predictor work on a typical
    // RNN-T iters/token ratio.
    bool predictor_dirty = true;

    while (step < T_enc && iter < max_iters) {
        ++iter;

        const int64_t t0                = ggml_time_us();
        const bool    predictor_changed = predictor_dirty;
        const float * decoder_out       = nullptr;
        if (predictor_dirty) {
            decoder_out = predictor_step_ggml(w.predictor, pg, last_token, state, next_state, scratch_x);
            if (decoder_out == nullptr) {
                return TRANSCRIBE_ERR_BACKEND;
            }
            predictor_dirty = false;
        } else {
            decoder_out = next_state.h.back().data();
        }
        const int64_t t1 = ggml_time_us();

        // RNNT joint output is just `n_token_cls` floats (no duration extras).
        const float * token_logits =
            joint.step(w.joint, jg, pg, decoder_out, enc_proj_all, step, T_enc, predictor_changed);
        if (token_logits == nullptr) {
            return TRANSCRIBE_ERR_BACKEND;
        }
        const int64_t t2 = ggml_time_us();
        t_pred_us += t1 - t0;
        t_joint_us += t2 - t1;
        const int pred_token = argmax_tokens(token_logits, n_token_cls, mask);

        if (iter == 1 && transcribe::debug::enabled()) {
            const long long s_h = H;
            transcribe::debug::dump_host_f32("dec.embed.0", scratch_x.data(), s_h, &s_h, 1, "decoder.embed");
            for (int layer = 0; layer < n_layers; ++layer) {
                char name_h[64];
                char name_c[64];
                std::snprintf(name_h, sizeof(name_h), "dec.lstm.%d.h.0", layer);
                std::snprintf(name_c, sizeof(name_c), "dec.lstm.%d.c.0", layer);
                transcribe::debug::dump_host_f32(name_h, next_state.h[layer].data(), s_h, &s_h, 1, "decoder.lstm");
                transcribe::debug::dump_host_f32(name_c, next_state.c[layer].data(), s_h, &s_h, 1, "decoder.lstm");
            }
            const long long s_n = w.joint.joint_n;
            transcribe::debug::dump_host_f32("dec.joint.0", token_logits, s_n, &s_n, 1, "decoder.joint");
        }

        const bool is_blank = (pred_token == blank_id);
        if (is_blank) {
            step += 1;
            new_symbols = 0;
        } else {
            const int64_t tc0 = ggml_time_us();
            const float   p   = token_confidence(token_logits, n_token_cls, scratch_probs);
            t_conf_us += ggml_time_us() - tc0;
            TdtToken tok;
            tok.id              = pred_token;
            tok.p               = p;
            tok.step_at_emit    = step;
            tok.duration_frames = 1;
            if (capture != nullptr && out_tokens.size() % DecodeCapture::k_checkpoint_every == 0) {
                capture->checkpoints.push_back({ static_cast<int>(out_tokens.size()), last_token, state });
            }
            out_tokens.push_back(tok);

            last_token = pred_token;
            std::swap(state, next_state);
            predictor_dirty = true;

            new_symbols += 1;
            if (w.tdt_max_symbols > 0 && new_symbols >= w.tdt_max_symbols) {
                step += 1;
                new_symbols = 0;
            }
        }
    }

    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG,
            "decoder (rnnt): %d iters, %d tokens, T_enc=%d  "
            "enc_proj=%.1f ms  pred=%.1f ms  joint=%.1f ms  conf=%.1f ms  "
            "total=%.1f ms",
            iter, static_cast<int>(out_tokens.size()), T_enc, t_enc_proj_us / 1000.0, t_pred_us / 1000.0,
            t_joint_us / 1000.0, t_conf_us / 1000.0, (t_enc_proj_us + t_pred_us + t_joint_us + t_conf_us) / 1000.0);

    if (iter >= max_iters) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "parakeet decoder (rnnt): hit iteration cap (%d) — "
                "pathological logits or loop bug",
                max_iters);
        return TRANSCRIBE_ERR_BACKEND;
    }
    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG, "decoder: joint dispatches=%d batch=%d", joint.dispatches, joint.batch_size);
    if (capture != nullptr) {
        capture->enc_proj             = std::move(enc_proj_all);
        capture->enc_proj_first_frame = 0;
    }
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// RNNT greedy decode — streaming
// ---------------------------------------------------------------------------
//
// Same algorithm as decode_rnnt_greedy but with externally-managed
// LSTM state (state_io) and previous token (last_token_io). The
// chunk's encoder frames are decoded in stream-wide coordinates
// (step_at_emit = frame_offset + local_step). No timing log.
transcribe_status decode_rnnt_greedy_streaming(const HostDecoderWeights &  w,
                                               const float *               enc_out,
                                               int                         T_enc_new,
                                               int                         d_enc,
                                               LstmState &                 state_io,
                                               int &                       last_token_io,
                                               int                         frame_offset,
                                               int                         n_threads,
                                               std::vector<TdtToken> &     out_tokens,
                                               DecodeCapture *             capture,
                                               const allowed::ScriptMask * mask,
                                               bool                        enc_is_projected) {
    if (enc_out == nullptr || T_enc_new <= 0 || d_enc <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    // Pure RNN-T greedy only: a TDT head's durations would be silently
    // ignored and a CTC head carries no predictor state. Fail loud rather
    // than mis-decode a hypothetical future TDT/CTC streaming model.
    if (w.head_kind != HostHeadKind::RNNT) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "parakeet decoder (rnnt-stream): streaming decode "
                "requires an RNN-T head; this model's head is not "
                "RNN-T");
        return TRANSCRIBE_ERR_NOT_IMPLEMENTED;
    }
    const int expected_d = enc_is_projected ? w.joint.joint_h : w.joint.d_enc;
    if (d_enc != expected_d) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "parakeet decoder (rnnt-stream): enc d_model mismatch "
                "(got %d, expected %d)",
                d_enc, expected_d);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

#if (defined(__aarch64__) || defined(__arm64__)) && TRANSCRIBE_HAS_BLAS
    if (w.fast_rnnt != nullptr && w.fast_rnnt->ready && !transcribe::debug::enabled()) {
        return decode_rnnt_greedy_fast(w, enc_out, T_enc_new, d_enc, out_tokens, capture, mask, enc_is_projected,
                                       &state_io, &last_token_io, frame_offset);
    }
#endif

    const int nt          = resolve_decode_threads(n_threads);
    const int n_layers    = static_cast<int>(w.predictor.lstm.size());
    const int H           = w.predictor.pred_hidden;
    const int n_token_cls = w.predictor.pred_vocab;
    const int blank_id    = w.blank_id;

    // Per-call decode graphs (see decode_tdt_greedy for the lifecycle).
    PredGraph   pg;
    JointGraph  jg;
    GreedyJoint joint(w.joint.joint_n);
    const bool  cache_pred_proj = joint.batch_size > 1;
    build_pred_graph(pg, w.predictor, nt, cache_pred_proj ? &w.joint : nullptr);
    if (pg.ready) {
        build_joint_graph(jg, w.joint, pg.backend, joint.batch_size, cache_pred_proj);
    }
    if (!pg.ready || !jg.ready) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder: ggml decode graph build failed");
        return TRANSCRIBE_ERR_BACKEND;
    }

    // Validate state_io shape; reset if degenerate.
    if (static_cast<int>(state_io.h.size()) != n_layers || static_cast<int>(state_io.c.size()) != n_layers) {
        state_io.reset(n_layers, H);
        last_token_io = -1;
    }
    for (int l = 0; l < n_layers; ++l) {
        if (static_cast<int>(state_io.h[l].size()) != H || static_cast<int>(state_io.c[l].size()) != H) {
            state_io.reset(n_layers, H);
            last_token_io = -1;
            break;
        }
    }

    // Precompute encoder projections for this chunk only.
    const int          joint_h = w.joint.joint_h;
    std::vector<float> enc_proj_all;
    if (enc_is_projected) {
        enc_proj_all.assign(enc_out, enc_out + static_cast<size_t>(T_enc_new) * static_cast<size_t>(joint_h));
    } else if (!precompute_enc_proj_ggml(w.joint, pg.backend, enc_out, T_enc_new, d_enc, enc_proj_all)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder (rnnt-stream): enc_proj graph failed");
        return TRANSCRIBE_ERR_BACKEND;
    }

    // Working state. On return, `state` (committed after the last
    // non-blank emission, or unchanged for an all-blank chunk) and
    // last_token are copied back into state_io / last_token_io.
    LstmState state = state_io;
    LstmState next_state;
    next_state.reset(n_layers, H);

    std::vector<float> scratch_x;
    std::vector<float> scratch_probs;

    int last_token  = last_token_io;
    int step        = 0;
    int new_symbols = 0;

    const int max_iters = 16 * T_enc_new + 1024;
    int       iter      = 0;

    bool predictor_dirty = true;

    while (step < T_enc_new && iter < max_iters) {
        ++iter;

        const bool    predictor_changed = predictor_dirty;
        const float * decoder_out       = nullptr;
        if (predictor_dirty) {
            decoder_out = predictor_step_ggml(w.predictor, pg, last_token, state, next_state, scratch_x);
            if (decoder_out == nullptr) {
                return TRANSCRIBE_ERR_BACKEND;
            }
            predictor_dirty = false;
        } else {
            decoder_out = next_state.h.back().data();
        }

        const float * token_logits =
            joint.step(w.joint, jg, pg, decoder_out, enc_proj_all, step, T_enc_new, predictor_changed);
        if (token_logits == nullptr) {
            return TRANSCRIBE_ERR_BACKEND;
        }
        const int pred_token = argmax_tokens(token_logits, n_token_cls, mask);

        const bool is_blank = (pred_token == blank_id);
        if (is_blank) {
            step += 1;
            new_symbols = 0;
        } else {
            const float p = token_confidence(token_logits, n_token_cls, scratch_probs);
            TdtToken    tok;
            tok.id              = pred_token;
            tok.p               = p;
            tok.step_at_emit    = frame_offset + step;
            tok.duration_frames = 1;
            if (capture != nullptr && out_tokens.size() % DecodeCapture::k_checkpoint_every == 0) {
                capture->checkpoints.push_back({ static_cast<int>(out_tokens.size()), last_token, state });
            }
            out_tokens.push_back(tok);

            last_token = pred_token;
            std::swap(state, next_state);
            predictor_dirty = true;

            new_symbols += 1;
            if (w.tdt_max_symbols > 0 && new_symbols >= w.tdt_max_symbols) {
                step += 1;
                new_symbols = 0;
            }
        }
    }

    if (iter >= max_iters) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder (rnnt-stream): hit iteration cap (%d)", max_iters);
        return TRANSCRIBE_ERR_BACKEND;
    }

    // Commit final state. After the loop, `state` is the post-last-
    // non-blank state (the predictor's "current" since the last emit).
    state_io      = std::move(state);
    last_token_io = last_token;
    if (capture != nullptr) {
        capture->enc_proj.insert(capture->enc_proj.end(), enc_proj_all.begin(),
                                 enc_proj_all.begin() + static_cast<std::ptrdiff_t>(T_enc_new) * joint_h);
    }
    return TRANSCRIBE_OK;
}

// CTC greedy decode.
//
// Per-frame: logits[t] = W @ enc[t] + b -> log_softmax -> argmax.
// Collapse: drop adjacent duplicates ("aaab" -> "ab"), then drop blanks
// (standard CTC greedy, cf. NeMo GreedyCTCInfer).
transcribe_status decode_ctc_greedy(const HostDecoderWeights &  w,
                                    const float *               enc_out,
                                    int                         T_enc,
                                    int                         d_enc,
                                    int                         n_threads,
                                    std::vector<TdtToken> &     out_tokens,
                                    const allowed::ScriptMask * mask) {
    if (enc_out == nullptr || T_enc <= 0 || d_enc <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (d_enc != w.ctc_head.d_enc) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,
                "parakeet decoder (ctc): enc d_model mismatch "
                "(got %d, expected %d)",
                d_enc, w.ctc_head.d_enc);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }

    const int n_classes = w.ctc_head.n_classes;
    const int blank_id  = w.ctc_head.blank_id;

    // Compute T_enc frames of logits: [T_enc, n_classes] = enc_out[T_enc, d_enc] @ W^T + b.
    std::vector<float> logits_all(static_cast<size_t>(T_enc) * static_cast<size_t>(n_classes));

    const int64_t t_proj_start = ggml_time_us();
#if TRANSCRIBE_HAS_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T_enc, n_classes, d_enc, 1.0f, enc_out, d_enc,
                w.ctc_head.weight.data(), d_enc, 0.0f, logits_all.data(), n_classes);
#else
    // No BLAS: project all T frames in parallel over parallel_for_all
    // (rows within a frame are a serial, auto-vectorized dot). Bias folded
    // in below.
    {
        const int     nt = resolve_decode_threads(n_threads);
        const float * Wc = w.ctc_head.weight.data();
        transcribe::parallel_for_all(T_enc, nt, [&](int t) {
            const float * frame = enc_out + static_cast<size_t>(t) * static_cast<size_t>(d_enc);
            float *       row   = logits_all.data() + static_cast<size_t>(t) * static_cast<size_t>(n_classes);
            for (int r = 0; r < n_classes; ++r) {
                const float * wr  = Wc + static_cast<size_t>(r) * static_cast<size_t>(d_enc);
                float         acc = 0.0f;
                for (int c = 0; c < d_enc; ++c) {
                    acc += wr[c] * frame[c];
                }
                row[r] = acc;
            }
            return true;
        });
    }
#endif
    for (int t = 0; t < T_enc; ++t) {
        float * row = logits_all.data() + static_cast<size_t>(t) * static_cast<size_t>(n_classes);
        for (int c = 0; c < n_classes; ++c) {
            row[c] += w.ctc_head.bias[static_cast<size_t>(c)];
        }
    }
    const int64_t t_proj_us = ggml_time_us() - t_proj_start;

    // Per-frame log-softmax in place. The reference dumps log-probs,
    // not raw logits.
    for (int t = 0; t < T_enc; ++t) {
        float * row   = logits_all.data() + static_cast<size_t>(t) * static_cast<size_t>(n_classes);
        float   max_v = row[0];
        for (int c = 1; c < n_classes; ++c) {
            if (row[c] > max_v) {
                max_v = row[c];
            }
        }
        double sum = 0.0;
        for (int c = 0; c < n_classes; ++c) {
            sum += std::exp(static_cast<double>(row[c] - max_v));
        }
        const float log_sum = static_cast<float>(std::log(sum)) + max_v;
        for (int c = 0; c < n_classes; ++c) {
            row[c] -= log_sum;
        }
    }

    // Optional dumps. Frame 0 is shape [n_classes]; full is
    // [T_enc, n_classes] in row-major (== ggml ne fast-to-slow
    // [n_classes, T_enc]).
    if (transcribe::debug::enabled()) {
        const long long s_n = n_classes;
        transcribe::debug::dump_host_f32("dec.ctc.logprobs.0", logits_all.data(), s_n, &s_n, 1,
                                         "decoder.ctc.logprobs.0");
        const long long shape_full[2] = { T_enc, n_classes };
        transcribe::debug::dump_host_f32("dec.ctc.logprobs", logits_all.data(),
                                         static_cast<long long>(logits_all.size()), shape_full, 2,
                                         "decoder.ctc.logprobs");
    }

    // Greedy collapse: drop runs of identical labels, then drop blanks.
    // Per-emit `step_at_emit` is the encoder frame at which the label
    // first changed; duration_frames = 1.
    int prev_label = -1;
    for (int t = 0; t < T_enc; ++t) {
        const float * row   = logits_all.data() + static_cast<size_t>(t) * static_cast<size_t>(n_classes);
        const int     label = argmax_tokens(row, n_classes, mask);
        if (label == prev_label) {
            continue;  // run-length collapse
        }
        prev_label = label;
        if (label == blank_id) {
            continue;
        }
        TdtToken tok;
        tok.id              = label;
        // CTC greedy confidence = exp(top log-prob); this is the
        // model's own probability for the chosen label, in [0, 1].
        tok.p               = std::exp(row[label]);
        tok.step_at_emit    = t;
        tok.duration_frames = 1;
        out_tokens.push_back(tok);
    }

    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG, "decoder (ctc): T_enc=%d  proj=%.1f ms  emitted=%d", T_enc, t_proj_us / 1000.0,
            static_cast<int>(out_tokens.size()));

    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Vocabulary rescoring (see vocabulary.h)
// ---------------------------------------------------------------------------

namespace {

constexpr double k_neg_inf = -1e30;

double log_add(double a, double b) {
    if (a <= k_neg_inf) {
        return b;
    }
    if (b <= k_neg_inf) {
        return a;
    }
    const double hi = std::max(a, b);
    return hi + std::log1p(std::exp(std::min(a, b) - hi));
}

// The joint over a window of W encoder frames for one predictor output:
// logits[joint_n, W] = out_w @ act(enc_proj[:, t] + pred_proj) + out_b.
// Built per window on the decoder pool; enc_in is set once, pred_in per
// predictor output.
struct WindowJoint {
    ggml_context *        ctx     = nullptr;
    ggml_backend_t        backend = nullptr;  // BORROWED
    ggml_backend_buffer_t buf     = nullptr;
    ggml_cgraph *         graph   = nullptr;
    ggml_tensor *         enc_in  = nullptr;
    ggml_tensor *         pred_in = nullptr;
    ggml_tensor *         logits  = nullptr;
    int                   W       = 0;

    WindowJoint() = default;

    ~WindowJoint() {
        if (buf != nullptr) {
            safe_buffer_free(buf);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }

    WindowJoint(const WindowJoint &)             = delete;
    WindowJoint & operator=(const WindowJoint &) = delete;
};

bool build_window_joint(WindowJoint & g, const HostJoint & j, ggml_backend_t backend, int W) {
    g.backend = backend;
    g.W       = W;
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    g.ctx         = ggml_init(ip);
    if (g.ctx == nullptr) {
        return false;
    }
    g.enc_in = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, j.joint_h, W);
    ggml_set_input(g.enc_in);
    g.pred_in = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, j.pred_hidden);
    ggml_set_input(g.pred_in);
    ggml_tensor * pred_proj = ggml_add(g.ctx, ggml_mul_mat(g.ctx, j.g_pred_w, g.pred_in), j.g_pred_b);
    ggml_tensor * summed    = ggml_add(g.ctx, g.enc_in, pred_proj);  // [joint_h] broadcast over W
    ggml_tensor * activated;
    if (j.activation == "relu") {
        activated = ggml_relu(g.ctx, summed);
    } else if (j.activation == "sigmoid") {
        activated = ggml_sigmoid(g.ctx, summed);
    } else {
        activated = ggml_tanh(g.ctx, summed);
    }
    g.logits = ggml_add(g.ctx, ggml_mul_mat(g.ctx, j.gw_w, activated), j.gw_b);  // [joint_n, W]
    ggml_set_output(g.logits);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    if (g.buf == nullptr) {
        return false;
    }
    g.graph = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.graph, g.logits);
    return true;
}

double log_sum_exp(const float * v, int n) {
#ifdef __APPLE__
    if (n <= 2048) {
        float hi = 0.0f;
        vDSP_maxv(v, 1, &hi, static_cast<vDSP_Length>(n));
        float       tmp[2048];
        const float neg_hi = -hi;
        vDSP_vsadd(v, 1, &neg_hi, tmp, 1, static_cast<vDSP_Length>(n));
        vvexpf(tmp, tmp, &n);
        float sum_f = 0.0f;
        vDSP_sve(tmp, 1, &sum_f, static_cast<vDSP_Length>(n));
        return static_cast<double>(hi) + std::log(static_cast<double>(sum_f));
    }
#endif
    float hi = v[0];
    for (int i = 1; i < n; ++i) {
        hi = std::max(hi, v[i]);
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += std::exp(static_cast<double>(v[i] - hi));
    }
    return static_cast<double>(hi) + std::log(sum);
}

struct PredictorSnapshot {
    LstmState state;
    int       last_token = -1;
};

struct WindowScorer {
    const HostDecoderWeights & w;
    PredGraph &                pg;
    WindowJoint &              joint;
    std::vector<float>         scratch_x;
    std::vector<float>         logits;
    int64_t                    joint_columns = 0;

    // log P(ids | frames [s, s + W)) under the transducer, starting from
    // `start`. RNN-T: every alignment that has emitted all of `ids` when it
    // reaches the window's last frame, then emits next_id there (or blank
    // when next_id < 0). TDT: every alignment that has emitted all of `ids`
    // by the last frame, with token and duration probabilities; arrivals
    // that jump past the last frame count as reaching it.
    //
    // Every alignment emits each id once at some frame and pays nothing
    // positive elsewhere, so the sum of each id's best frame bounds the
    // result. Once that bound falls below `floor`, scoring stops and `out`
    // is the bound (a term that cannot win costs only the rows it lost on).
    bool score(const PredictorSnapshot &    start,
               const std::vector<int32_t> & ids,
               int                          next_id,
               double                       floor,
               double &                     out) {
        const int  W           = joint.W;
        const int  U           = static_cast<int>(ids.size());
        const int  n_token_cls = w.predictor.pred_vocab;
        const int  joint_n     = w.joint.joint_n;
        const bool tdt         = w.head_kind == HostHeadKind::TDT;
        const int  n_dur       = tdt ? static_cast<int>(w.tdt_durations.size()) : 0;
        const int  blank       = w.blank_id;

        // lp_blank[u][t], lp_tok[u][t], lp_dur[(u*W + t)*n_dur + k]
        std::vector<double> lp_blank(static_cast<size_t>((U + 1) * W), k_neg_inf);
        std::vector<double> lp_tok(static_cast<size_t>((U + 1) * W), k_neg_inf);
        std::vector<double> lp_dur(static_cast<size_t>((U + 1) * W * std::max(n_dur, 1)), k_neg_inf);
        double              lp_next = k_neg_inf;

        LstmState state = start.state;
        LstmState next_state;
        next_state.reset(static_cast<int>(w.predictor.lstm.size()), w.predictor.pred_hidden);
        int token = start.last_token;
        logits.resize(static_cast<size_t>(joint_n) * static_cast<size_t>(W));
        double bound = 0.0;
        for (int u = 0; u <= U; ++u) {
            const float * g = predictor_step_ggml(w.predictor, pg, token, state, next_state, scratch_x);
            if (g == nullptr) {
                return false;
            }
            ggml_backend_tensor_set(joint.pred_in, g, 0, static_cast<size_t>(w.joint.pred_hidden) * sizeof(float));
            if (ggml_backend_graph_compute(joint.backend, joint.graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_tensor_get(joint.logits, logits.data(), 0, logits.size() * sizeof(float));
            joint_columns += W;
            for (int t = 0; t < W; ++t) {
                const float * col = logits.data() + static_cast<size_t>(t) * static_cast<size_t>(joint_n);
                const double  lse = log_sum_exp(col, n_token_cls);
                const size_t  ut  = static_cast<size_t>(u * W + t);
                lp_blank[ut]      = col[blank] - lse;
                if (u < U) {
                    lp_tok[ut] = col[ids[static_cast<size_t>(u)]] - lse;
                }
                if (tdt) {
                    const double dlse = log_sum_exp(col + n_token_cls, n_dur);
                    for (int k = 0; k < n_dur; ++k) {
                        lp_dur[ut * static_cast<size_t>(n_dur) + static_cast<size_t>(k)] = col[n_token_cls + k] - dlse;
                    }
                } else if (u == U && t == W - 1) {
                    lp_next = next_id >= 0 ? col[next_id] - lse : lp_blank[ut];
                }
            }
            if (u < U) {
                double best = k_neg_inf;
                for (int t = 0; t < W; ++t) {
                    best = std::max(best, lp_tok[static_cast<size_t>(u * W + t)]);
                }
                bound += best;
                if (bound < floor) {
                    out = bound;
                    return true;
                }
            }
            std::swap(state, next_state);
            if (u < U) {
                token = ids[static_cast<size_t>(u)];
            }
        }

        if (!tdt) {
            // alpha[t][u]: emitted ids[0..u) and standing on frame t.
            std::vector<double> alpha(static_cast<size_t>((U + 1) * W), k_neg_inf);
            for (int t = 0; t < W; ++t) {
                for (int u = 0; u <= U; ++u) {
                    double a = (t == 0 && u == 0) ? 0.0 : k_neg_inf;
                    if (t > 0) {
                        a = log_add(a, alpha[static_cast<size_t>((t - 1) * (U + 1) + u)] +
                                           lp_blank[static_cast<size_t>(u * W + t - 1)]);
                    }
                    if (u > 0) {
                        a = log_add(a, alpha[static_cast<size_t>(t * (U + 1) + u - 1)] +
                                           lp_tok[static_cast<size_t>((u - 1) * W + t)]);
                    }
                    alpha[static_cast<size_t>(t * (U + 1) + u)] = a;
                }
            }
            out = alpha[static_cast<size_t>((W - 1) * (U + 1) + U)] + lp_next;
            return true;
        }

        // TDT: expand from every frame; a jump to or past the last frame
        // with all ids emitted ends the alignment (blank jumps from the
        // last frame itself are not taken, so nothing is counted twice).
        int max_dur = 0;
        for (const int32_t d : w.tdt_durations) {
            max_dur = std::max(max_dur, static_cast<int>(d));
        }
        const int           T2 = W + max_dur;
        std::vector<double> alpha(static_cast<size_t>((U + 1) * T2), k_neg_inf);
        alpha[0]   = 0.0;
        double end = k_neg_inf;
        for (int t = 0; t < W; ++t) {
            for (int u = 0; u <= U; ++u) {
                const double a = alpha[static_cast<size_t>(t * (U + 1) + u)];
                if (a <= k_neg_inf) {
                    continue;
                }
                const size_t ut = static_cast<size_t>(u * W + t);
                for (int k = 0; k < n_dur; ++k) {
                    const int    d  = w.tdt_durations[static_cast<size_t>(k)];
                    const double ld = lp_dur[ut * static_cast<size_t>(n_dur) + static_cast<size_t>(k)];
                    if (u < U) {
                        auto & dst = alpha[static_cast<size_t>((t + d) * (U + 1) + u + 1)];
                        dst        = log_add(dst, a + lp_tok[ut] + ld);
                    }
                    if (d > 0 && !(u == U && t == W - 1)) {
                        auto & dst = alpha[static_cast<size_t>((t + d) * (U + 1) + u)];
                        dst        = log_add(dst, a + lp_blank[ut] + ld);
                    }
                }
            }
        }
        for (int t = W - 1; t < T2; ++t) {
            end = log_add(end, alpha[static_cast<size_t>(t * (U + 1) + U)]);
        }
        out = end;
        return true;
    }
};

struct ScoredCandidate {
    VocabularyCandidate c;
    double              gain = 0.0;
};

}  // namespace

transcribe_status rescore_vocabulary(const HostDecoderWeights &    w,
                                     const transcribe::Tokenizer & tok,
                                     const VocabularyBias &        bias,
                                     const DecodeCapture &         capture,
                                     int                           n_threads,
                                     std::vector<TdtToken> &       tokens) {
    const int64_t joint_h  = w.joint.joint_h;
    const int     n_frames = joint_h > 0 ? static_cast<int>(capture.enc_proj.size() / static_cast<size_t>(joint_h)) : 0;
    if (!bias.active() || tokens.empty() || w.head_kind == HostHeadKind::CTC) {
        return TRANSCRIBE_OK;
    }
    const int64_t                          t_start    = ggml_time_us();
    const std::vector<VocabularyWord>      words      = vocabulary_words(tok, tokens);
    const std::vector<VocabularyCandidate> candidates = find_vocabulary_candidates(words, bias);
    if (candidates.empty()) {
        return TRANSCRIBE_OK;
    }

    // Exact spellings need no scores and never enter the acoustic
    // comparison. Resolve them first so they win any overlap with an
    // ordinary candidate, then score only the candidates that remain.
    const std::vector<VocabularyCandidate> spellings = resolve_vocabulary_spellings(candidates, words, bias);
    std::vector<VocabularyCandidate>       scored_candidates;
    for (const VocabularyCandidate & c : candidates) {
        if (c.spelling) {
            continue;
        }
        bool overlaps_spelling = false;
        for (const VocabularyCandidate & s : spellings) {
            overlaps_spelling = overlaps_spelling || (c.first < s.end && s.first < c.end);
        }
        if (!overlaps_spelling) {
            scored_candidates.push_back(c);
        }
    }

    std::vector<ScoredCandidate> accepted;
    int64_t                      joint_columns = 0;
    int                          scored        = 0;
    int64_t                      t_replayed    = t_start;
    if (!scored_candidates.empty() && n_frames > 0 && !capture.checkpoints.empty()) {
        const float * enc_proj             = capture.enc_proj.data();
        const int64_t enc_proj_first_frame = capture.enc_proj_first_frame;

        // Predictor state before each candidate's first token: the decoder's
        // nearest checkpoint at or before it, stepped through the tokens in
        // between (the same lazy state machine as the decoders). A candidate
        // before the first retained checkpoint is not rescored.
        std::vector<int> needed;
        for (const VocabularyCandidate & c : scored_candidates) {
            if (c.first >= capture.checkpoints.front().token) {
                needed.push_back(c.first);
            }
        }
        std::sort(needed.begin(), needed.end());
        needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
        if (!needed.empty()) {
            PredGraph pg;
            build_pred_graph(pg, w.predictor, resolve_decode_threads(n_threads));
            if (!pg.ready) {
                return TRANSCRIBE_ERR_BACKEND;
            }

            std::vector<PredictorSnapshot> snapshots(needed.size());
            {
                const int          n_layers = static_cast<int>(w.predictor.lstm.size());
                const int          H        = w.predictor.pred_hidden;
                LstmState          next_state;
                std::vector<float> scratch_x;
                next_state.reset(n_layers, H);
                for (size_t k = 0; k < needed.size(); ++k) {
                    const auto cp = std::upper_bound(capture.checkpoints.begin(), capture.checkpoints.end(), needed[k],
                                                     [](int t, const PredictorCheckpoint & c) { return t < c.token; }) -
                                    1;
                    LstmState  state = cp->state;
                    int        last  = cp->last_token;
                    for (int i = cp->token; i < needed[k]; ++i) {
                        if (predictor_step_ggml(w.predictor, pg, last, state, next_state, scratch_x) == nullptr) {
                            return TRANSCRIBE_ERR_BACKEND;
                        }
                        std::swap(state, next_state);
                        last = tokens[static_cast<size_t>(i)].id;
                    }
                    snapshots[k].state      = std::move(state);
                    snapshots[k].last_token = last;
                }
            }
            t_replayed = ggml_time_us();

            const int64_t last_frame = enc_proj_first_frame + n_frames - 1;
            for (const VocabularyCandidate & c : scored_candidates) {
                const TdtToken & first = tokens[static_cast<size_t>(c.first)];
                const TdtToken & lastk = tokens[static_cast<size_t>(c.end - 1)];
                // Window: a few frames either side of the span, clipped to the
                // neighbouring tokens' frames. When the next token falls inside the
                // tail, both paths must end by emitting it there; otherwise by a
                // blank at the window's last frame.
                int64_t          s     = std::max<int64_t>(first.step_at_emit - k_vocab_window_lead, 0);
                if (c.first > 0) {
                    s = std::max<int64_t>(s, tokens[static_cast<size_t>(c.first - 1)].step_at_emit);
                }
                int     next_id = -1;
                int64_t e       = lastk.step_at_emit + std::max(lastk.duration_frames, 1) + k_vocab_window_tail;
                if (c.end < static_cast<int>(tokens.size())) {
                    const TdtToken & nx = tokens[static_cast<size_t>(c.end)];
                    if (nx.step_at_emit <= e) {
                        e       = nx.step_at_emit;
                        next_id = nx.id;
                    }
                }
                e = std::min(e, last_frame);
                if (s < enc_proj_first_frame || e < s || e - s + 1 > k_vocab_max_window_frames) {
                    continue;
                }
                const int W = static_cast<int>(e - s + 1);

                WindowJoint joint;
                if (!build_window_joint(joint, w.joint, pg.backend, W)) {
                    return TRANSCRIBE_ERR_BACKEND;
                }
                ggml_backend_tensor_set(
                    joint.enc_in,
                    enc_proj + static_cast<size_t>(s - enc_proj_first_frame) * static_cast<size_t>(w.joint.joint_h), 0,
                    static_cast<size_t>(W) * static_cast<size_t>(w.joint.joint_h) * sizeof(float));

                const auto snap_at = std::lower_bound(needed.begin(), needed.end(), c.first);
                if (snap_at == needed.end() || *snap_at != c.first) {
                    continue;
                }
                const size_t         snap = static_cast<size_t>(snap_at - needed.begin());
                std::vector<int32_t> heard;
                for (int i = c.first; i < c.end; ++i) {
                    heard.push_back(tokens[static_cast<size_t>(i)].id);
                }
                WindowScorer scorer{ w, pg, joint, {}, {}, 0 };
                double       heard_lp = 0.0;
                double       term_lp  = 0.0;
                const auto & term     = bias.terms[static_cast<size_t>(c.term)];
                const double boost =
                    vocabulary_term_bonus(static_cast<double>(bias.boost), static_cast<int>(term.ids.size()));
                if (!scorer.score(snapshots[snap], heard, next_id, k_neg_inf, heard_lp) ||
                    !scorer.score(snapshots[snap], term.ids, next_id, heard_lp - boost, term_lp)) {
                    return TRANSCRIBE_ERR_BACKEND;
                }
                joint_columns += scorer.joint_columns;
                ++scored;
                const double gain = term_lp + boost - heard_lp;
                std::string  span;
                for (const VocabularyWord & word : words) {
                    if (word.first >= c.first && word.first < c.end) {
                        span += span.empty() ? word.text : " " + word.text;
                    }
                }
                log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG,
                        "parakeet vocabulary: \"%s\" for \"%s\" frames %lld-%lld heard %.2f term %.2f boost %.2f -> %s",
                        term.text.c_str(), span.c_str(), static_cast<long long>(s), static_cast<long long>(e), heard_lp,
                        term_lp, boost, gain >= 0.0 ? "replace" : "keep");
                if (gain >= 0.0) {
                    accepted.push_back({ c, gain });
                }
            }
        }
    }

    // Best gain first; overlapping spans give way.
    std::stable_sort(accepted.begin(), accepted.end(),
                     [](const ScoredCandidate & a, const ScoredCandidate & b) { return a.gain > b.gain; });
    std::vector<ScoredCandidate> chosen;
    for (const ScoredCandidate & a : accepted) {
        bool overlaps = false;
        for (const ScoredCandidate & b : chosen) {
            overlaps = overlaps || (a.c.first < b.c.end && b.c.first < a.c.end);
        }
        if (!overlaps) {
            chosen.push_back(a);
        }
    }

    std::vector<VocabularyCandidate> replacements = spellings;
    for (const ScoredCandidate & ch : chosen) {
        replacements.push_back(ch.c);
    }
    std::sort(replacements.begin(), replacements.end(),
              [](const VocabularyCandidate & a, const VocabularyCandidate & b) { return a.first < b.first; });
    splice_vocabulary_replacements(replacements, bias, tokens);

    log_msg(TRANSCRIBE_LOG_LEVEL_INFO,
            "parakeet vocabulary: %d candidates, %d scored, %d replaced, %lld joint columns, %.1f ms (replay %.1f ms)",
            static_cast<int>(candidates.size()), scored, static_cast<int>(replacements.size()),
            static_cast<long long>(joint_columns), (ggml_time_us() - t_start) / 1000.0,
            (t_replayed - t_start) / 1000.0);
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// RNN-T greedy decode with vocabulary-tree branching
// ---------------------------------------------------------------------------

namespace {

// One LSTM step for N hypotheses at once: PredGraph's graph with a batch
// dimension, on PredGraph's backend (borrowed).
struct BatchPredGraph {
    ggml_context *             ctx   = nullptr;
    ggml_backend_buffer_t      buf   = nullptr;
    ggml_cgraph *              graph = nullptr;
    ggml_tensor *              x     = nullptr;  // [H, N]
    std::vector<ggml_tensor *> ph, pc, nh, nc;   // [H, N] per layer
    ggml_tensor *              proj = nullptr;   // [joint_h, N] pred_w @ h + pred_b
    int                        N    = 0;

    BatchPredGraph() = default;

    ~BatchPredGraph() {
        if (buf != nullptr) {
            safe_buffer_free(buf);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }

    BatchPredGraph(const BatchPredGraph &)             = delete;
    BatchPredGraph & operator=(const BatchPredGraph &) = delete;
};

bool build_batch_pred_graph(BatchPredGraph &      g,
                            const HostPredictor & p,
                            const HostJoint &     j,
                            ggml_backend_t        backend,
                            int                   N) {
    const int H = p.pred_hidden;
    const int L = static_cast<int>(p.lstm.size());
    g.N         = N;
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * static_cast<size_t>(48 * L + 16) + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    g.ctx         = ggml_init(ip);
    if (g.ctx == nullptr) {
        return false;
    }
    g.x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, H, N);
    ggml_set_input(g.x);
    g.ph.assign(static_cast<size_t>(L), nullptr);
    g.pc.assign(static_cast<size_t>(L), nullptr);
    g.nh.assign(static_cast<size_t>(L), nullptr);
    g.nc.assign(static_cast<size_t>(L), nullptr);
    for (int l = 0; l < L; ++l) {
        g.ph[l] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, H, N);
        ggml_set_input(g.ph[l]);
        g.pc[l] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, H, N);
        ggml_set_input(g.pc[l]);
    }
    ggml_tensor * in = g.x;
    for (int l = 0; l < L; ++l) {
        const auto &  lh = p.lstm[static_cast<size_t>(l)];
        ggml_tensor * gates =
            ggml_add(g.ctx, ggml_add(g.ctx, ggml_mul_mat(g.ctx, lh.g_Wx, in), ggml_mul_mat(g.ctx, lh.g_Wh, g.ph[l])),
                     lh.g_b);  // [4H, N]
        auto part = [&](int k) {
            return ggml_cont(g.ctx,
                             ggml_view_2d(g.ctx, gates, H, N, gates->nb[1],
                                          static_cast<size_t>(k) * static_cast<size_t>(H) * ggml_element_size(gates)));
        };
        ggml_tensor * i_ = ggml_sigmoid(g.ctx, part(0));
        ggml_tensor * f_ = ggml_sigmoid(g.ctx, part(1));
        ggml_tensor * gg = ggml_tanh(g.ctx, part(2));
        ggml_tensor * o_ = ggml_sigmoid(g.ctx, part(3));
        g.nc[l]          = ggml_add(g.ctx, ggml_mul(g.ctx, f_, g.pc[l]), ggml_mul(g.ctx, i_, gg));
        ggml_set_output(g.nc[l]);
        g.nh[l] = ggml_mul(g.ctx, o_, ggml_tanh(g.ctx, g.nc[l]));
        ggml_set_output(g.nh[l]);
        in = g.nh[l];
    }
    g.proj = ggml_add(g.ctx, ggml_mul_mat(g.ctx, j.g_pred_w, in), j.g_pred_b);
    ggml_set_output(g.proj);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    if (g.buf == nullptr) {
        return false;
    }
    g.graph = ggml_new_graph(g.ctx);
    for (int l = 0; l < L; ++l) {
        ggml_build_forward_expand(g.graph, g.nh[l]);
        ggml_build_forward_expand(g.graph, g.nc[l]);
    }
    ggml_build_forward_expand(g.graph, g.proj);
    return true;
}

// The joint for N hypotheses at one encoder frame, from each one's
// projected predictor output (computed once, with its predictor step):
// logits[joint_n, N] = out_w @ act(enc_proj + proj[:, n]) + out_b.
struct BatchJoint {
    ggml_context *        ctx     = nullptr;
    ggml_backend_buffer_t buf     = nullptr;
    ggml_cgraph *         graph   = nullptr;
    ggml_tensor *         proj_in = nullptr;  // [joint_h, N]
    ggml_tensor *         enc_in  = nullptr;  // [joint_h]
    ggml_tensor *         logits  = nullptr;  // [joint_n, N]
    int                   N       = 0;

    BatchJoint() = default;

    ~BatchJoint() {
        if (buf != nullptr) {
            safe_buffer_free(buf);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }

    BatchJoint(const BatchJoint &)             = delete;
    BatchJoint & operator=(const BatchJoint &) = delete;
};

bool build_batch_joint(BatchJoint & g, const HostJoint & j, ggml_backend_t backend, int N) {
    g.N = N;
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    g.ctx         = ggml_init(ip);
    if (g.ctx == nullptr) {
        return false;
    }
    g.proj_in = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, j.joint_h, N);
    ggml_set_input(g.proj_in);
    g.enc_in = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, j.joint_h);
    ggml_set_input(g.enc_in);
    ggml_tensor * summed = ggml_add(g.ctx, g.proj_in, g.enc_in);
    ggml_tensor * activated;
    if (j.activation == "relu") {
        activated = ggml_relu(g.ctx, summed);
    } else if (j.activation == "sigmoid") {
        activated = ggml_sigmoid(g.ctx, summed);
    } else {
        activated = ggml_tanh(g.ctx, summed);
    }
    g.logits = ggml_add(g.ctx, ggml_mul_mat(g.ctx, j.gw_w, activated), j.gw_b);
    ggml_set_output(g.logits);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    if (g.buf == nullptr) {
        return false;
    }
    g.graph = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.graph, g.logits);
    return true;
}

// One emitted token of some hypothesis. Hypotheses share their prefixes
// through `parent`. A node at token index i % k_checkpoint_every == 0
// holds the predictor as it stood before that token, for rescoring; the
// nodes no surviving hypothesis reaches drop theirs (see gc below).
struct BeamNode {
    int                                  parent = -1;
    int                                  id     = 0;
    float                                p      = 0.0f;
    int                                  step   = 0;
    std::unique_ptr<PredictorCheckpoint> checkpoint;
};

struct BeamHyp {
    double                                    score      = 0.0;  // log P(tokens, alignment so far)
    uint64_t                                  key        = 0;    // hash of the token sequence
    int                                       tail       = -1;
    int                                       len        = 0;
    int                                       last_token = -1;
    LstmState                                 prev;   // the predictor before consuming last_token
    LstmState                                 state;  // and after; state.h.back() is the decoder output
    std::shared_ptr<const std::vector<float>> proj;   // pred_w @ state.h.back() + pred_b
};

// A predictor step's result, kept by token-sequence key: in a long pause the
// same expansion is proposed frame after frame, and the LSTM is the costliest
// part of a step.
struct PredResult {
    LstmState                                 state;
    std::shared_ptr<const std::vector<float>> proj;
};

uint64_t extend_key(uint64_t key, int token) {
    uint64_t z = key + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(token + 2);
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}  // namespace

namespace {

struct TreeShadow {
    double                                    raw_score             = 0.0;
    double                                    vit_score             = 0.0;
    uint64_t                                  key                   = 0;
    int                                       tail                  = -1;
    int                                       len                   = 0;
    int                                       last_token            = -1;
    int                                       origin_len            = 0;
    int                                       origin_frame          = 0;
    int                                       node                  = 0;
    int                                       depth                 = 0;
    int                                       wait_left             = 0;
    int                                       completed_term        = -1;
    int                                       completed_pieces      = 0;
    int                                       completed_frame       = 0;
    int                                       post_tokens           = 0;
    int                                       post_words            = 0;
    int                                       first_post_word_frame = -1;
    bool                                      post_apostrophe       = false;
    LstmState                                 prev;
    LstmState                                 state;
    std::shared_ptr<const std::vector<float>> proj;
};

struct TreeExpansion {
    int       parent                = -1;
    int       token                 = 0;
    double    raw_score             = 0.0;
    double    vit_score             = 0.0;
    int       origin_len            = 0;
    int       origin_frame          = 0;
    int       node                  = 0;
    int       depth                 = 0;
    int       completed_term        = -1;
    int       completed_pieces      = 0;
    int       completed_frame       = 0;
    int       post_tokens           = 0;
    int       post_words            = 0;
    int       first_post_word_frame = -1;
    bool      post_apostrophe       = false;
    uint64_t  g_key                 = 0;
    int       g_tail                = -1;
    int       g_len                 = 0;
    int       g_last_token          = -1;
    LstmState g_prev;
    LstmState g_state;
    float     tok_p       = 0.0f;
    int       target_step = 1;
};

void merge_shadow(std::vector<TreeShadow> & set, TreeShadow && h) {
    for (TreeShadow & b : set) {
        if (b.key == h.key && b.len == h.len && b.origin_len == h.origin_len && b.node == h.node &&
            b.completed_term == h.completed_term) {
            const double merged = log_add(b.raw_score, h.raw_score);
            const double vit    = std::max(b.vit_score, h.vit_score);
            if (h.vit_score > b.vit_score) {
                b = std::move(h);
            }
            b.raw_score = merged;
            b.vit_score = vit;
            return;
        }
    }
    set.push_back(std::move(h));
}

}  // namespace

transcribe_status decode_rnnt_tree(const HostDecoderWeights &    w,
                                   const transcribe::Tokenizer & tok,
                                   const float *                 enc_out,
                                   int                           T_enc,
                                   int                           d_enc,
                                   int                           n_threads,
                                   const TreeOptions &           options,
                                   const VocabularyBias &        bias,
                                   std::vector<TdtToken> &       out_tokens,
                                   DecodeCapture *               capture,
                                   const allowed::ScriptMask *   mask,
                                   bool                          enc_is_projected) {
    if (enc_out == nullptr || T_enc <= 0 || d_enc <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const int expected_d = enc_is_projected ? w.joint.joint_h : w.joint.d_enc;
    if (d_enc != expected_d || w.head_kind != HostHeadKind::RNNT) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (!bias.active() || bias.tree.empty()) {
        return decode_rnnt_greedy(w, enc_out, T_enc, d_enc, n_threads, out_tokens, capture, mask, enc_is_projected);
    }

    const VocabularyTree & tree          = bias.tree;
    const int              nt            = resolve_decode_threads(n_threads);
    const int              n_layers      = static_cast<int>(w.predictor.lstm.size());
    const int              H             = w.predictor.pred_hidden;
    const int              n_token_cls   = w.predictor.pred_vocab;
    const int              joint_n       = w.joint.joint_n;
    const int              joint_h       = w.joint.joint_h;
    const int              blank_id      = w.blank_id;
    const int              max_sym       = w.tdt_max_symbols > 0 ? w.tdt_max_symbols : 10;
    constexpr int          k_max_shadows = 8;
    constexpr double       k_prune_slack = 4.5;
    constexpr int          k_max_age     = 28;
    const double           tree_boost    = static_cast<double>(options.boost);
    const double skel_boost = options.skeleton_boost > 0.0f ? static_cast<double>(options.skeleton_boost) : tree_boost;
    const double B_max      = std::max(tree_boost, skel_boost);
    auto         bonus_n    = [&](int n_pcs) -> double {
        return vocabulary_term_bonus(B_max, n_pcs);
    };
    const double max_tree_bonus = bonus_n(tree.nodes[0].max_rem);

    int apostrophe_id = -1;
    for (int id = 0; id < tok.n_tokens(); ++id) {
        if (tok.decode(&id, 1) == "'") {
            apostrophe_id = id;
            break;
        }
    }

#if (defined(__aarch64__) || defined(__arm64__)) && TRANSCRIBE_HAS_BLAS
    const bool use_fast = (w.fast_rnnt != nullptr && w.fast_rnnt->ready && !transcribe::debug::enabled());
#else
    const bool use_fast = false;
#endif

    PredGraph pg;
    if (!use_fast) {
        build_pred_graph(pg, w.predictor, nt);
        if (!pg.ready) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder (tree): ggml decode graph build failed");
            return TRANSCRIBE_ERR_BACKEND;
        }
    }
    std::vector<std::unique_ptr<BatchPredGraph>> preds(k_max_shadows + 2);
    std::vector<std::unique_ptr<BatchJoint>>     joints(k_max_shadows + 2);

    const int64_t      t_start = ggml_time_us();
    std::vector<float> enc_proj_all;
    const float *      enc_proj_ptr = nullptr;
    if (enc_is_projected) {
        enc_proj_ptr = enc_out;
        if (capture != nullptr || !use_fast) {
            enc_proj_all.assign(enc_out, enc_out + static_cast<size_t>(T_enc) * static_cast<size_t>(joint_h));
            enc_proj_ptr = enc_proj_all.data();
        }
    } else if (use_fast) {
#if (defined(__aarch64__) || defined(__arm64__)) && TRANSCRIBE_HAS_BLAS
        const auto * ew = static_cast<const float *>(w.joint.g_enc_w->data);
        const auto * eb = static_cast<const float *>(w.joint.g_enc_b->data);
        enc_proj_all.resize(static_cast<size_t>(T_enc) * static_cast<size_t>(joint_h));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T_enc, joint_h, d_enc, 1.0f, enc_out, d_enc, ew, d_enc,
                    0.0f, enc_proj_all.data(), joint_h);
        for (int t = 0; t < T_enc; ++t) {
            float * row = enc_proj_all.data() + static_cast<size_t>(t) * static_cast<size_t>(joint_h);
            for (int j = 0; j < joint_h; ++j) {
                row[j] += eb[j];
            }
        }
        enc_proj_ptr = enc_proj_all.data();
#endif
    } else if (!precompute_enc_proj_ggml(w.joint, pg.backend, enc_out, T_enc, d_enc, enc_proj_all)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet decoder (tree): enc_proj graph failed");
        return TRANSCRIBE_ERR_BACKEND;
    } else {
        enc_proj_ptr = enc_proj_all.data();
    }

#if (defined(__aarch64__) || defined(__arm64__)) && TRANSCRIBE_HAS_BLAS
    std::unique_lock<std::mutex> fast_pool_lock;

    struct TreeBurstGuard {
        FastSpinPool * p = nullptr;

        ~TreeBurstGuard() {
            if (p != nullptr) {
                p->end_burst();
            }
        }
    } fast_burst_guard;

    std::vector<int8_t> fast_q0;
    std::vector<float>  fast_cat_x;
    std::vector<int8_t> fast_q1;
    std::vector<int8_t> fast_qout;
    std::vector<float>  fast_h_joint;
    const bool          use_fast_pool = use_fast && (w.fast_rnnt->pool->n_threads > 1);
    if (use_fast) {
        if (use_fast_pool) {
            fast_pool_lock = std::unique_lock<std::mutex>(w.fast_rnnt->pool_mtx);
            w.fast_rnnt->pool->begin_burst();
            fast_burst_guard.p = w.fast_rnnt->pool.get();
        }
        fast_q0.resize(static_cast<size_t>(H));
        fast_cat_x.resize(static_cast<size_t>(2 * H));
        fast_q1.resize(static_cast<size_t>(2 * H));
        fast_qout.resize(static_cast<size_t>(H));
    }
#endif

    const size_t       hb = static_cast<size_t>(H) * sizeof(float);
    std::vector<float> x_host;
    int64_t            t_pred_us = 0, t_joint_us = 0;
    int                n_pred = 0, n_joint = 0, n_cached = 0, n_replaced = 0;

    auto predict = [&](const std::vector<int> & tokens, const std::vector<const LstmState *> & prev,
                       std::vector<PredResult> & out) -> bool {
        const int n = static_cast<int>(tokens.size());
#if (defined(__aarch64__) || defined(__arm64__)) && TRANSCRIBE_HAS_BLAS
        if (use_fast) {
            const int64_t     t0  = ggml_time_us();
            FastRnntWeights & fw  = *w.fast_rnnt;
            const int         G   = 4 * H;
            const int         K1  = 2 * H;
            out.resize(static_cast<size_t>(n));
            for (int k = 0; k < n; ++k) {
                PredResult & r = out[static_cast<size_t>(k)];
                r.state.reset(2, H);
                auto          proj = std::make_shared<std::vector<float>>(static_cast<size_t>(joint_h));
                const float * h0   = prev[static_cast<size_t>(k)]->h[0].data();
                const float * c0   = prev[static_cast<size_t>(k)]->c[0].data();
                const float * h1   = prev[static_cast<size_t>(k)]->h[1].data();
                const float * c1   = prev[static_cast<size_t>(k)]->c[1].data();
                float *       nh0  = r.state.h[0].data();
                float *       nc0  = r.state.c[0].data();
                float *       nh1  = r.state.h[1].data();
                float *       nc1  = r.state.c[1].data();

                const int      tok_id  = tokens[static_cast<size_t>(k)];
                const int      tok_row = (tok_id >= 0 && tok_id < fw.pred_vocab) ? tok_id : fw.pred_vocab;
                const __fp16 * wx_row  = fw.wx0_emb_lut_p + static_cast<size_t>(tok_row) * static_cast<size_t>(G);

                const float       sx0  = quantize_f32_to_i8(h0, H, fast_q0.data());
                const float32x4_t vsx0 = vdupq_n_f32(sx0);
                auto              run_l0 = [&](int j0, int j1) {
                    for (int j = j0; j < j1; ++j) {
                        const int         base = 4 * j;
                        const float32x4_t acc  = vcvtq_f32_s32(dot4_i8_vec(
                            fw.wh0_i8_p + static_cast<size_t>(base) * static_cast<size_t>(H), fast_q0.data(), H));
                        const float32x4_t sw    = vmulq_f32(vld1q_f32(fw.wh0_sw_p + base), vsx0);
                        const float32x4_t gates = vfmaq_f32(vcvt_f32_f16(vld1_f16(wx_row + base)), acc, sw);
                        lstm_cell_step_4gates(gates, c0[j], nc0[j], nh0[j]);
                    }
                };
                if (!use_fast_pool) {
                    run_l0(0, H);
                } else {
                    constexpr int kChunkJ  = 32;
                    const int     n_chunks = (H + kChunkJ - 1) / kChunkJ;
                    fw.pool->run_chunks(n_chunks, [&](int c) {
                        const int j0 = c * kChunkJ;
                        run_l0(j0, std::min(H, j0 + kChunkJ));
                    });
                }

                std::memcpy(fast_cat_x.data(), nh0, static_cast<size_t>(H) * sizeof(float));
                std::memcpy(fast_cat_x.data() + H, h1, static_cast<size_t>(H) * sizeof(float));
                const float       sx1  = quantize_f32_to_i8(fast_cat_x.data(), K1, fast_q1.data());
                const float32x4_t vsx1 = vdupq_n_f32(sx1);
                auto              run_l1 = [&](int j0, int j1) {
                    for (int j = j0; j < j1; ++j) {
                        const int         base = 4 * j;
                        const float32x4_t acc  = vcvtq_f32_s32(dot4_i8_vec(
                            fw.w1_cat_i8_p + static_cast<size_t>(base) * static_cast<size_t>(K1),
                            fast_q1.data(), K1));
                        const float32x4_t sw    = vmulq_f32(vld1q_f32(fw.w1_cat_sw_p + base), vsx1);
                        const float32x4_t gates = vfmaq_f32(vld1q_f32(fw.b1_interleaved_p + base), acc, sw);
                        lstm_cell_step_4gates(gates, c1[j], nc1[j], nh1[j]);
                    }
                };
                if (!use_fast_pool) {
                    run_l1(0, H);
                } else {
                    constexpr int kChunkJ  = 32;
                    const int     n_chunks = (H + kChunkJ - 1) / kChunkJ;
                    fw.pool->run_chunks(n_chunks, [&](int c) {
                        const int j0 = c * kChunkJ;
                        run_l1(j0, std::min(H, j0 + kChunkJ));
                    });
                }

                const float       sxp  = quantize_f32_to_i8(nh1, H, fast_qout.data());
                const float32x4_t vsxp = vdupq_n_f32(sxp);
                float *           pd   = proj->data();
                auto              run_jp = [&](int r0, int r1) {
                    for (int row = r0; row < r1; row += 4) {
                        const float32x4_t acc = vcvtq_f32_s32(dot4_i8_vec(
                            fw.jp_i8_p + static_cast<size_t>(row) * static_cast<size_t>(H), fast_qout.data(), H));
                        const float32x4_t sw = vmulq_f32(vld1q_f32(fw.jp_sw_p + row), vsxp);
                        vst1q_f32(pd + row, vfmaq_f32(vld1q_f32(fw.jp_b_p + row), acc, sw));
                    }
                };
                if (!use_fast_pool) {
                    run_jp(0, joint_h);
                } else {
                    constexpr int kChunkR  = 80;
                    const int     n_chunks = (joint_h + kChunkR - 1) / kChunkR;
                    fw.pool->run_chunks(n_chunks, [&](int c) {
                        const int r0 = c * kChunkR;
                        run_jp(r0, std::min(joint_h, r0 + kChunkR));
                    });
                }
                r.proj = std::move(proj);
            }
            t_pred_us += ggml_time_us() - t0;
            ++n_pred;
            return true;
        }
#endif
        if (static_cast<size_t>(n) >= preds.size()) {
            preds.resize(static_cast<size_t>(n) + 1);
        }
        auto & gp = preds[static_cast<size_t>(n)];
        if (gp == nullptr) {
            gp = std::make_unique<BatchPredGraph>();
            if (!build_batch_pred_graph(*gp, w.predictor, w.joint, pg.backend, n)) {
                return false;
            }
        }
        const int64_t t0 = ggml_time_us();
        x_host.assign(static_cast<size_t>(n) * static_cast<size_t>(H), 0.0f);
        for (int k = 0; k < n; ++k) {
            if (tokens[static_cast<size_t>(k)] >= 0) {
                std::memcpy(x_host.data() + static_cast<size_t>(k) * static_cast<size_t>(H),
                            w.predictor.embed_w.data() +
                                static_cast<size_t>(tokens[static_cast<size_t>(k)]) * static_cast<size_t>(H),
                            hb);
            }
        }
        ggml_backend_tensor_set(gp->x, x_host.data(), 0, hb * static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            for (int l = 0; l < n_layers; ++l) {
                ggml_backend_tensor_set(gp->ph[l], prev[static_cast<size_t>(k)]->h[static_cast<size_t>(l)].data(),
                                        hb * static_cast<size_t>(k), hb);
                ggml_backend_tensor_set(gp->pc[l], prev[static_cast<size_t>(k)]->c[static_cast<size_t>(l)].data(),
                                        hb * static_cast<size_t>(k), hb);
            }
        }
        if (ggml_backend_graph_compute(pg.backend, gp->graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        out.resize(static_cast<size_t>(n));
        const size_t jb = static_cast<size_t>(joint_h) * sizeof(float);
        for (int k = 0; k < n; ++k) {
            PredResult & r = out[static_cast<size_t>(k)];
            r.state.reset(n_layers, H);
            for (int l = 0; l < n_layers; ++l) {
                ggml_backend_tensor_get(gp->nh[l], r.state.h[static_cast<size_t>(l)].data(),
                                        hb * static_cast<size_t>(k), hb);
                ggml_backend_tensor_get(gp->nc[l], r.state.c[static_cast<size_t>(l)].data(),
                                        hb * static_cast<size_t>(k), hb);
            }
            auto proj = std::make_shared<std::vector<float>>(static_cast<size_t>(joint_h));
            ggml_backend_tensor_get(gp->proj, proj->data(), jb * static_cast<size_t>(k), jb);
            r.proj = std::move(proj);
        }
        t_pred_us += ggml_time_us() - t0;
        ++n_pred;
        return true;
    };

    std::vector<float> logits;
    auto               joint_projs = [&](const std::vector<const float *> & projs, int t) -> bool {
        const int n = static_cast<int>(projs.size());
#if (defined(__aarch64__) || defined(__arm64__)) && TRANSCRIBE_HAS_BLAS
        if (use_fast) {
            const int64_t     t0    = ggml_time_us();
            const float *     ep    = enc_proj_ptr + static_cast<size_t>(t) * static_cast<size_t>(joint_h);
            FastRnntWeights & fw_j  = *w.fast_rnnt;
            const float32x4_t vzero = vdupq_n_f32(0.0f);
            fast_h_joint.resize(static_cast<size_t>(n) * static_cast<size_t>(joint_h));
            for (int k = 0; k < n; ++k) {
                const float * pp  = projs[static_cast<size_t>(k)];
                float *       dst = fast_h_joint.data() + static_cast<size_t>(k) * static_cast<size_t>(joint_h);
                for (int j = 0; j < joint_h; j += 4) {
                    vst1q_f32(dst + j, vmaxq_f32(vaddq_f32(vld1q_f32(ep + j), vld1q_f32(pp + j)), vzero));
                }
            }
            logits.resize(static_cast<size_t>(joint_n) * static_cast<size_t>(n));
            if (fw_j.jo_w_i8_p != nullptr && n <= 8) {
                fast_joint_out_i8(fw_j, fast_h_joint.data(), n, logits.data(), use_fast_pool);
            } else {
                const float * jo_w = static_cast<const float *>(w.joint.gw_w->data);
                const float * jo_b = fw_j.jo_b_p ? fw_j.jo_b_p : static_cast<const float *>(w.joint.gw_b->data);
                if (n == 1) {
                    std::memcpy(logits.data(), jo_b, static_cast<size_t>(joint_n) * sizeof(float));
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, joint_n, joint_h, 1.0f, jo_w, joint_h,
                                fast_h_joint.data(), 1, 1.0f, logits.data(), 1);
                } else {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, joint_n, joint_h, 1.0f,
                                fast_h_joint.data(), joint_h, jo_w, joint_h, 0.0f, logits.data(), joint_n);
                    for (int k = 0; k < n; ++k) {
                        float * row = logits.data() + static_cast<size_t>(k) * static_cast<size_t>(joint_n);
                        int     j   = 0;
                        for (; j + 3 < joint_n; j += 4) {
                            vst1q_f32(row + j, vaddq_f32(vld1q_f32(row + j), vld1q_f32(jo_b + j)));
                        }
                        for (; j < joint_n; ++j) {
                            row[j] += jo_b[j];
                        }
                    }
                }
            }
            t_joint_us += ggml_time_us() - t0;
            ++n_joint;
            return true;
        }
#endif
        if (static_cast<size_t>(n) >= joints.size()) {
            joints.resize(static_cast<size_t>(n) + 1);
        }
        auto & gj = joints[static_cast<size_t>(n)];
        if (gj == nullptr) {
            gj = std::make_unique<BatchJoint>();
            if (!build_batch_joint(*gj, w.joint, pg.backend, n)) {
                return false;
            }
        }
        const int64_t t0 = ggml_time_us();
        const size_t  pb = static_cast<size_t>(joint_h) * sizeof(float);
        for (int k = 0; k < n; ++k) {
            ggml_backend_tensor_set(gj->proj_in, projs[static_cast<size_t>(k)], pb * static_cast<size_t>(k), pb);
        }
        ggml_backend_tensor_set(gj->enc_in, enc_proj_ptr + static_cast<size_t>(t) * static_cast<size_t>(joint_h), 0,
                                pb);
        if (ggml_backend_graph_compute(pg.backend, gj->graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        logits.resize(static_cast<size_t>(joint_n) * static_cast<size_t>(n));
        ggml_backend_tensor_get(gj->logits, logits.data(), 0, logits.size() * sizeof(float));
        t_joint_us += ggml_time_us() - t0;
        ++n_joint;
        return true;
    };

    auto max_bonus_of = [&](const TreeShadow & s) -> double {
        if (s.completed_term >= 0) {
            return bonus_n(s.completed_pieces);
        }
        if (s.node > 0) {
            return bonus_n(s.depth + tree.nodes[static_cast<size_t>(s.node)].max_rem);
        }
        return max_tree_bonus;
    };

    std::vector<BeamNode> nodes;
    BeamHyp               G;
    {
        G.prev.reset(n_layers, H);
        std::vector<PredResult> out;
        if (!predict({ -1 }, { &G.prev }, out)) {
            return TRANSCRIBE_ERR_BACKEND;
        }
        G.state = std::move(out[0].state);
        G.proj  = std::move(out[0].proj);
    }

    const auto & root_children = tree.nodes[0].children;

    std::vector<TreeShadow>                  shadows;
    std::vector<std::vector<TreeShadow>>     step_shadows(static_cast<size_t>(max_sym) + 1);
    std::vector<TreeExpansion>               root_reqs;
    std::vector<TreeExpansion>               expansions;
    std::vector<const float *>               proj_ptrs;
    std::vector<float>                       scratch_probs;
    std::vector<uint8_t>                     reached;
    std::vector<PredResult>                  new_states;
    std::unordered_map<uint64_t, PredResult> pred_cache;
    constexpr size_t                         k_pred_cache_max = 512;
    const int                                k_cp             = DecodeCapture::k_checkpoint_every;

    int g_last_emit_frame       = -10;
    int g_last_word_start_frame = -10;

    auto materialize_expansions = [&](std::vector<TreeExpansion> & exps, const std::vector<TreeShadow> * parents,
                                      std::vector<std::vector<TreeShadow>> & dst_steps, int fixed_step) -> bool {
        if (exps.empty()) {
            return true;
        }
        std::vector<int>               tokens;
        std::vector<const LstmState *> prev;
        std::vector<uint64_t>          keys;
        std::vector<int>               batch_of(exps.size(), -1);
        if (pred_cache.size() + exps.size() > k_pred_cache_max) {
            pred_cache.clear();
        }
        for (size_t k = 0; k < exps.size(); ++k) {
            const TreeExpansion & e    = exps[k];
            const uint64_t        pkey = e.parent >= 0 ? (*parents)[static_cast<size_t>(e.parent)].key : e.g_key;
            const uint64_t        key  = extend_key(pkey, e.token);
            keys.push_back(key);
            if (pred_cache.count(key) != 0) {
                ++n_cached;
                continue;
            }
            batch_of[k] = static_cast<int>(tokens.size());
            tokens.push_back(e.token);
            prev.push_back(e.parent >= 0 ? &(*parents)[static_cast<size_t>(e.parent)].state : &e.g_state);
        }
        if (!tokens.empty() && !predict(tokens, prev, new_states)) {
            return false;
        }
        for (size_t k = 0; k < exps.size(); ++k) {
            if (batch_of[k] >= 0) {
                pred_cache[keys[k]] = new_states[static_cast<size_t>(batch_of[k])];
            }
        }
        for (size_t k = 0; k < exps.size(); ++k) {
            const TreeExpansion & e      = exps[k];
            const int             p_tail = e.parent >= 0 ? (*parents)[static_cast<size_t>(e.parent)].tail : e.g_tail;
            const int             p_len  = e.parent >= 0 ? (*parents)[static_cast<size_t>(e.parent)].len : e.g_len;
            const int             p_last_tok =
                e.parent >= 0 ? (*parents)[static_cast<size_t>(e.parent)].last_token : e.g_last_token;
            const LstmState & p_prev  = e.parent >= 0 ? (*parents)[static_cast<size_t>(e.parent)].prev : e.g_prev;
            const LstmState & p_state = e.parent >= 0 ? (*parents)[static_cast<size_t>(e.parent)].state : e.g_state;
            BeamNode          node;
            node.parent = p_tail;
            node.id     = e.token;
            node.p      = e.tok_p;
            node.step   = 0;
            if (capture != nullptr && p_len % k_cp == 0) {
                node.checkpoint =
                    std::make_unique<PredictorCheckpoint>(PredictorCheckpoint{ p_len, p_last_tok, p_prev });
            }
            nodes.push_back(std::move(node));

            const PredResult & r =
                pred_cache.count(keys[k]) != 0 ? pred_cache.at(keys[k]) : new_states[static_cast<size_t>(batch_of[k])];
            TreeShadow h;
            h.raw_score             = e.raw_score;
            h.vit_score             = e.vit_score;
            h.key                   = keys[k];
            h.tail                  = static_cast<int>(nodes.size()) - 1;
            h.len                   = p_len + 1;
            h.last_token            = e.token;
            h.origin_len            = e.origin_len;
            h.origin_frame          = e.origin_frame;
            h.node                  = e.node;
            h.depth                 = e.depth;
            h.completed_term        = e.completed_term;
            h.completed_pieces      = e.completed_pieces;
            h.completed_frame       = e.completed_frame;
            h.post_tokens           = e.post_tokens;
            h.post_words            = e.post_words;
            h.first_post_word_frame = e.first_post_word_frame;
            h.post_apostrophe       = e.post_apostrophe;
            h.prev                  = p_state;
            h.state                 = r.state;
            h.proj                  = r.proj;
            const int step_idx      = fixed_step >= 0 ? fixed_step : e.target_step;
            merge_shadow(dst_steps[static_cast<size_t>(step_idx)], std::move(h));
        }
        return true;
    };

    for (int t = 0; t < T_enc; ++t) {
        for (auto & ss : step_shadows) {
            ss.clear();
        }
        step_shadows[0].swap(shadows);
        shadows.clear();
        root_reqs.clear();

        // 1. Advance greedy backbone G across frame t.
        for (int gs = 0; gs <= max_sym; ++gs) {
            proj_ptrs = { G.proj->data() };
            if (!joint_projs(proj_ptrs, t)) {
                return TRANSCRIBE_ERR_BACKEND;
            }
            const float * col        = logits.data();
            const int     pred_token = argmax_tokens(col, n_token_cls, mask);
            const double  lse        = log_sum_exp(col, n_token_cls);
            const float   best_logit = col[pred_token];

            const auto pred_kind = (pred_token >= 0 && pred_token < static_cast<int>(tree.piece_kind.size())) ?
                                       tree.piece_kind[static_cast<size_t>(pred_token)] :
                                       VocabularyTree::k_other;
            const bool mid_word  = (pred_token != blank_id && pred_kind == VocabularyTree::k_word_continue);

            if (gs < max_sym && !mid_word) {
                const float gate     = (pred_token == blank_id) ? 5.5f : 8.0f;
                float       p_cached = -1.0f;
                for (const auto & rc : root_children) {
                    const int32_t rid   = rc.first;
                    const int     rnode = rc.second;
                    if (rid == blank_id || rid >= n_token_cls || col[rid] < best_logit - gate) {
                        continue;
                    }
                    const double lp = static_cast<double>(col[rid]) - lse;
                    if (lp < (pred_token == blank_id ? -5.5 : -8.0)) {
                        continue;
                    }
                    const int    rem       = tree.nodes[static_cast<size_t>(rnode)].max_rem;
                    const double max_bonus = bonus_n(1 + rem);
                    if (lp + max_bonus < -k_prune_slack) {
                        continue;
                    }
                    if (p_cached < 0.0f) {
                        p_cached = token_confidence(col, n_token_cls, scratch_probs);
                    }
                    auto make_req = [&](bool end_now) {
                        TreeExpansion req;
                        req.parent           = -1;
                        req.token            = rid;
                        req.raw_score        = G.score + lp;
                        req.vit_score        = G.score + lp;
                        req.origin_len       = G.len;
                        req.origin_frame     = t;
                        req.node             = end_now ? 0 : rnode;
                        req.depth            = end_now ? 0 : 1;
                        req.completed_term   = end_now ? tree.nodes[static_cast<size_t>(rnode)].term : -1;
                        req.completed_pieces = end_now ? 1 : 0;
                        req.completed_frame  = t;
                        req.g_key            = G.key;
                        req.g_tail           = G.tail;
                        req.g_len            = G.len;
                        req.g_last_token     = G.last_token;
                        req.g_prev           = G.prev;
                        req.g_state          = G.state;
                        req.tok_p            = p_cached;
                        req.target_step      = gs + 1;
                        root_reqs.push_back(std::move(req));
                    };
                    if (tree.nodes[static_cast<size_t>(rnode)].end) {
                        make_req(true);
                    }
                    if (!tree.nodes[static_cast<size_t>(rnode)].children.empty()) {
                        make_req(false);
                    }
                }
                if (pred_token != blank_id && pred_kind == VocabularyTree::k_word_start) {
                    const double lp_b = static_cast<double>(col[blank_id]) - lse;
                    if (lp_b >= -5.0) {
                        TreeShadow waiter;
                        waiter.raw_score    = G.score + lp_b;
                        waiter.vit_score    = G.score + lp_b;
                        waiter.key          = G.key;
                        waiter.tail         = G.tail;
                        waiter.len          = G.len;
                        waiter.last_token   = G.last_token;
                        waiter.origin_len   = G.len;
                        waiter.origin_frame = t;
                        waiter.wait_left    = 2;
                        waiter.prev         = G.prev;
                        waiter.state        = G.state;
                        waiter.proj         = G.proj;
                        merge_shadow(shadows, std::move(waiter));
                    }
                }
            }

            if (pred_token == blank_id || gs == max_sym) {
                G.score += static_cast<double>(col[blank_id]) - lse;
                break;
            }

            G.score += static_cast<double>(col[pred_token]) - lse;
            BeamNode node;
            node.parent = G.tail;
            node.id     = pred_token;
            node.p      = token_confidence(col, n_token_cls, scratch_probs);
            node.step   = t;
            if (capture != nullptr && G.len % k_cp == 0) {
                node.checkpoint =
                    std::make_unique<PredictorCheckpoint>(PredictorCheckpoint{ G.len, G.last_token, G.prev });
            }
            nodes.push_back(std::move(node));

            const uint64_t new_key = extend_key(G.key, pred_token);
            if (pred_cache.size() + 1 > k_pred_cache_max) {
                pred_cache.clear();
            }
            if (pred_cache.count(new_key) != 0) {
                ++n_cached;
            } else {
                if (!predict({ pred_token }, { &G.state }, new_states)) {
                    return TRANSCRIBE_ERR_BACKEND;
                }
                pred_cache[new_key] = std::move(new_states[0]);
            }
            const PredResult & r = pred_cache.at(new_key);
            G.key                = new_key;
            G.tail               = static_cast<int>(nodes.size()) - 1;
            G.len += 1;
            G.last_token      = pred_token;
            G.prev            = std::move(G.state);
            G.state           = r.state;
            G.proj            = r.proj;
            g_last_emit_frame = t;
            if (pred_token >= 0 && pred_token < static_cast<int>(tree.piece_kind.size()) &&
                tree.piece_kind[static_cast<size_t>(pred_token)] == VocabularyTree::k_word_start) {
                g_last_word_start_frame = t;
            }
        }

        // Materialize root spawns from G into step_shadows[gs + 1].
        if (!root_reqs.empty()) {
            root_reqs.erase(
                std::remove_if(root_reqs.begin(), root_reqs.end(),
                               [&](const TreeExpansion & e) {
                                   const double mb =
                                       e.completed_term >= 0 ?
                                           bonus_n(e.completed_pieces) :
                                           bonus_n(e.depth + tree.nodes[static_cast<size_t>(e.node)].max_rem);
                                   return e.raw_score + mb < G.score - k_prune_slack;
                               }),
                root_reqs.end());
            if (static_cast<int>(root_reqs.size()) > 12) {
                std::sort(root_reqs.begin(), root_reqs.end(),
                          [](const TreeExpansion & a, const TreeExpansion & b) { return a.raw_score > b.raw_score; });
                root_reqs.resize(12);
            }
            const size_t n_before = nodes.size();
            if (!materialize_expansions(root_reqs, nullptr, step_shadows, -1)) {
                return TRANSCRIBE_ERR_BACKEND;
            }
            for (size_t ni = n_before; ni < nodes.size(); ++ni) {
                nodes[ni].step = t;
            }
        }

        // 2. Advance active trie shadows across frame t.
        for (int s = 0; s <= max_sym; ++s) {
            auto & cur = step_shadows[static_cast<size_t>(s)];
            cur.erase(std::remove_if(cur.begin(), cur.end(),
                                     [&](const TreeShadow & h) {
                                         return t - h.origin_frame > k_max_age ||
                                                h.raw_score + max_bonus_of(h) < G.score - k_prune_slack;
                                     }),
                      cur.end());
            if (cur.empty()) {
                continue;
            }
            if (static_cast<int>(cur.size()) > k_max_shadows) {
                std::sort(cur.begin(), cur.end(), [&](const TreeShadow & a, const TreeShadow & b) {
                    return a.raw_score + max_bonus_of(a) > b.raw_score + max_bonus_of(b);
                });
                cur.resize(k_max_shadows);
            }

            proj_ptrs.resize(cur.size());
            for (size_t i = 0; i < cur.size(); ++i) {
                proj_ptrs[i] = cur[i].proj->data();
            }
            if (!joint_projs(proj_ptrs, t)) {
                return TRANSCRIBE_ERR_BACKEND;
            }

            expansions.clear();
            for (size_t i = 0; i < cur.size(); ++i) {
                const float *      col = logits.data() + i * static_cast<size_t>(joint_n);
                const double       lse = log_sum_exp(col, n_token_cls);
                const TreeShadow & a   = cur[i];

                // Blank transition to next frame.
                {
                    const double lp_b     = static_cast<double>(col[blank_id]) - lse;
                    const double next_raw = a.raw_score + lp_b;
                    const double next_vit = a.vit_score + lp_b;
                    if (a.node == 0 && a.completed_term < 0) {
                        if (a.wait_left > 1 && next_raw >= G.score - 5.0) {
                            TreeShadow b = a;
                            b.raw_score  = next_raw;
                            b.vit_score  = next_vit;
                            b.wait_left  = a.wait_left - 1;
                            merge_shadow(shadows, std::move(b));
                        }
                    } else if (next_raw + max_bonus_of(a) >= G.score - k_prune_slack) {
                        TreeShadow b = a;
                        b.raw_score  = next_raw;
                        b.vit_score  = next_vit;
                        merge_shadow(shadows, std::move(b));
                    }
                }
                if (s == max_sym) {
                    continue;
                }

                float p_cached = -1.0f;
                auto  conf     = [&]() {
                    if (p_cached < 0.0f) {
                        p_cached = token_confidence(col, n_token_cls, scratch_probs);
                    }
                    return p_cached;
                };

                if (a.node == 0 && a.completed_term < 0) {
                    for (const auto & rc : root_children) {
                        const int32_t rid   = rc.first;
                        const int     rnode = rc.second;
                        if (rid == blank_id || rid >= n_token_cls) {
                            continue;
                        }
                        const double lp = static_cast<double>(col[rid]) - lse;
                        if (lp < -8.0) {
                            continue;
                        }
                        const int    rem = tree.nodes[static_cast<size_t>(rnode)].max_rem;
                        const double mb  = bonus_n(1 + rem);
                        if (a.raw_score + lp + mb < G.score - k_prune_slack) {
                            continue;
                        }
                        auto add_root = [&](bool end_now) {
                            TreeExpansion e;
                            e.parent           = static_cast<int>(i);
                            e.token            = rid;
                            e.raw_score        = a.raw_score + lp;
                            e.vit_score        = a.vit_score + lp;
                            e.origin_len       = a.origin_len;
                            e.origin_frame     = a.origin_frame;
                            e.node             = end_now ? 0 : rnode;
                            e.depth            = end_now ? 0 : 1;
                            e.completed_term   = end_now ? tree.nodes[static_cast<size_t>(rnode)].term : -1;
                            e.completed_pieces = end_now ? 1 : 0;
                            e.completed_frame  = t;
                            e.tok_p            = conf();
                            expansions.push_back(std::move(e));
                        };
                        if (tree.nodes[static_cast<size_t>(rnode)].end) {
                            add_root(true);
                        }
                        if (!tree.nodes[static_cast<size_t>(rnode)].children.empty()) {
                            add_root(false);
                        }
                    }
                } else if (a.node > 0) {
                    for (const auto & [cid, next_node] : tree.nodes[static_cast<size_t>(a.node)].children) {
                        if (cid == blank_id || cid >= n_token_cls) {
                            continue;
                        }
                        const double lp         = static_cast<double>(col[cid]) - lse;
                        const int    next_depth = a.depth + 1;
                        const auto & nn         = tree.nodes[static_cast<size_t>(next_node)];
                        if (nn.end) {
                            const double mb = bonus_n(next_depth);
                            if (a.raw_score + lp + mb >= G.score - k_prune_slack) {
                                TreeExpansion e;
                                e.parent           = static_cast<int>(i);
                                e.token            = cid;
                                e.raw_score        = a.raw_score + lp;
                                e.vit_score        = a.vit_score + lp;
                                e.origin_len       = a.origin_len;
                                e.origin_frame     = a.origin_frame;
                                e.node             = 0;
                                e.depth            = 0;
                                e.completed_term   = nn.term;
                                e.completed_pieces = next_depth;
                                e.completed_frame  = t;
                                e.tok_p            = conf();
                                expansions.push_back(std::move(e));
                            }
                        }
                        if (!nn.children.empty()) {
                            const double mb = bonus_n(next_depth + nn.max_rem);
                            if (a.raw_score + lp + mb >= G.score - k_prune_slack) {
                                TreeExpansion e;
                                e.parent       = static_cast<int>(i);
                                e.token        = cid;
                                e.raw_score    = a.raw_score + lp;
                                e.vit_score    = a.vit_score + lp;
                                e.origin_len   = a.origin_len;
                                e.origin_frame = a.origin_frame;
                                e.node         = next_node;
                                e.depth        = next_depth;
                                e.tok_p        = conf();
                                expansions.push_back(std::move(e));
                            }
                        }
                    }
                } else {
                    const int gtok = argmax_tokens(col, n_token_cls, mask);
                    if (gtok != blank_id) {
                        const auto kind = (gtok >= 0 && gtok < static_cast<int>(tree.piece_kind.size())) ?
                                              tree.piece_kind[static_cast<size_t>(gtok)] :
                                              VocabularyTree::k_other;
                        if (!(a.post_tokens == 0 && kind == VocabularyTree::k_word_continue)) {
                            const double lp = static_cast<double>(col[gtok]) - lse;
                            const double mb = bonus_n(a.completed_pieces);
                            if (a.raw_score + lp + mb >= G.score - k_prune_slack) {
                                TreeExpansion e;
                                e.parent                = static_cast<int>(i);
                                e.token                 = gtok;
                                e.raw_score             = a.raw_score + lp;
                                e.vit_score             = a.vit_score + lp;
                                e.origin_len            = a.origin_len;
                                e.origin_frame          = a.origin_frame;
                                e.completed_term        = a.completed_term;
                                e.completed_pieces      = a.completed_pieces;
                                e.completed_frame       = a.completed_frame;
                                e.post_tokens           = a.post_tokens + 1;
                                e.post_words            = a.post_words + (kind == VocabularyTree::k_word_start ? 1 : 0);
                                e.first_post_word_frame = (a.post_words == 0 && kind == VocabularyTree::k_word_start) ?
                                                              t :
                                                              a.first_post_word_frame;
                                e.post_apostrophe = a.post_apostrophe || (a.post_tokens == 0 && gtok == apostrophe_id);
                                e.tok_p           = conf();
                                expansions.push_back(std::move(e));
                            }
                        }
                    }
                }
            }

            if (expansions.empty()) {
                continue;
            }
            if (static_cast<int>(expansions.size()) > k_max_shadows) {
                std::sort(expansions.begin(), expansions.end(), [&](const TreeExpansion & a, const TreeExpansion & b) {
                    const double ma = a.completed_term >= 0 ?
                                          bonus_n(a.completed_pieces) :
                                          bonus_n(a.depth + tree.nodes[static_cast<size_t>(a.node)].max_rem);
                    const double mb = b.completed_term >= 0 ?
                                          bonus_n(b.completed_pieces) :
                                          bonus_n(b.depth + tree.nodes[static_cast<size_t>(b.node)].max_rem);
                    return a.raw_score + ma > b.raw_score + mb;
                });
                expansions.resize(k_max_shadows);
            }
            const size_t n_before = nodes.size();
            if (!materialize_expansions(expansions, &cur, step_shadows, s + 1)) {
                return TRANSCRIBE_ERR_BACKEND;
            }
            for (size_t ni = n_before; ni < nodes.size(); ++ni) {
                nodes[ni].step = t;
            }
        }

        // 3. Synchronize completed term shadows with greedy backbone G.
        int    best_idx = -1;
        double best_eff = G.score;
        for (size_t i = 0; i < shadows.size(); ++i) {
            const TreeShadow & s = shadows[i];
            if (s.completed_term < 0) {
                continue;
            }
            const bool synced =
                (t == T_enc - 1) ||
                (s.post_words >= 1 && s.last_token == G.last_token && g_last_word_start_frame > s.origin_frame) ||
                (s.post_words == 0 && t - s.completed_frame >= 3 && t - g_last_emit_frame >= 2) ||
                (t - s.completed_frame >= 6);
            if (!synced) {
                continue;
            }

            std::vector<TdtToken> g_since;
            if (G.len > s.origin_len) {
                g_since.resize(static_cast<size_t>(G.len - s.origin_len));
                int cur_n = G.tail;
                for (int k = G.len - 1; k >= s.origin_len && cur_n >= 0; --k) {
                    const BeamNode & bn                            = nodes[static_cast<size_t>(cur_n)];
                    g_since[static_cast<size_t>(k - s.origin_len)] = TdtToken{ bn.id, bn.p, bn.step, 1 };
                    cur_n                                          = bn.parent;
                }
            }
            if (!g_since.empty() && s.origin_len > 0) {
                const int first_id = g_since.front().id;
                if (first_id >= 0 && first_id < static_cast<int>(tree.piece_kind.size()) &&
                    tree.piece_kind[static_cast<size_t>(first_id)] == VocabularyTree::k_word_continue) {
                    continue;
                }
            }
            std::vector<VocabularyWord> g_words = vocabulary_words(tok, g_since);
            if (s.post_words > 0) {
                int to_drop = s.post_words;
                while (!g_words.empty() && to_drop > 0) {
                    const int w_step = g_since[static_cast<size_t>(g_words.back().first)].step_at_emit;
                    if (w_step >= s.first_post_word_frame - 1 && w_step > s.origin_frame) {
                        g_words.pop_back();
                        --to_drop;
                    } else {
                        break;
                    }
                }
            } else {
                while (!g_words.empty()) {
                    const int w_step = g_since[static_cast<size_t>(g_words.back().first)].step_at_emit;
                    if (w_step > s.completed_frame + 1 && w_step > s.origin_frame) {
                        g_words.pop_back();
                    } else {
                        break;
                    }
                }
            }

            bool dropped_possessive = false;
            if (!g_words.empty() && apostrophe_id >= 0 && !s.post_apostrophe) {
                const VocabularyWord & lw = g_words.back();
                for (int ti = lw.core_end; ti < lw.end; ++ti) {
                    if (g_since[static_cast<size_t>(ti)].id == apostrophe_id) {
                        dropped_possessive = true;
                        break;
                    }
                }
            }
            if (dropped_possessive) {
                continue;
            }

            const int cls = classify_vocabulary_span(g_words, bias, s.completed_term);
            if (cls < 0) {
                continue;
            }
            const double per_pc = (cls > 0) ? skel_boost : tree_boost;
            const double base   = cls == 0 ? s.vit_score : s.raw_score;
            const double eff    = base + vocabulary_term_bonus(per_pc, s.completed_pieces);
            if (eff > best_eff) {
                best_eff = eff;
                best_idx = static_cast<int>(i);
            }
        }

        if (best_idx >= 0) {
            TreeShadow & win = shadows[static_cast<size_t>(best_idx)];
            log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG, "parakeet tree: \"%s\" beat greedy at frame %d (score %.2f > %.2f)",
                    bias.terms[static_cast<size_t>(win.completed_term)].text.c_str(), t, best_eff, G.score);
            if (win.tail >= 0) {
                g_last_emit_frame = std::max(g_last_emit_frame, nodes[static_cast<size_t>(win.tail)].step);
            }
            if (win.first_post_word_frame >= 0) {
                g_last_word_start_frame = std::max(g_last_word_start_frame, win.first_post_word_frame);
            } else {
                g_last_word_start_frame = std::max(g_last_word_start_frame, win.origin_frame);
            }
            G.score      = win.vit_score;
            G.key        = win.key;
            G.tail       = win.tail;
            G.len        = win.len;
            G.last_token = win.last_token;
            G.prev       = std::move(win.prev);
            G.state      = std::move(win.state);
            G.proj       = std::move(win.proj);
            shadows.clear();
            ++n_replaced;
        } else {
            shadows.erase(std::remove_if(shadows.begin(), shadows.end(),
                                         [&](const TreeShadow & s) {
                                             if (s.completed_term < 0) {
                                                 return t - s.origin_frame > k_max_age ||
                                                        s.raw_score + max_bonus_of(s) < G.score - k_prune_slack;
                                             }
                                             const bool synced = (t == T_enc - 1) ||
                                                                 (s.post_words >= 1 && s.last_token == G.last_token &&
                                                                  g_last_word_start_frame > s.origin_frame) ||
                                                                 (s.post_words == 0 && t - s.completed_frame >= 3 &&
                                                                  t - g_last_emit_frame >= 2) ||
                                                                 (t - s.completed_frame >= 6);
                                             return synced || s.raw_score + max_bonus_of(s) < G.score - k_prune_slack;
                                         }),
                          shadows.end());
            if (static_cast<int>(shadows.size()) > k_max_shadows) {
                std::sort(shadows.begin(), shadows.end(), [&](const TreeShadow & a, const TreeShadow & b) {
                    return a.raw_score + max_bonus_of(a) > b.raw_score + max_bonus_of(b);
                });
                shadows.resize(k_max_shadows);
            }
        }

        if (capture != nullptr && (t % 64 == 63)) {
            reached.assign(nodes.size(), 0);
            for (int i = G.tail; i >= 0 && reached[static_cast<size_t>(i)] == 0;
                 i     = nodes[static_cast<size_t>(i)].parent) {
                reached[static_cast<size_t>(i)] = 1;
            }
            for (const TreeShadow & h : shadows) {
                for (int i = h.tail; i >= 0 && reached[static_cast<size_t>(i)] == 0;
                     i     = nodes[static_cast<size_t>(i)].parent) {
                    reached[static_cast<size_t>(i)] = 1;
                }
            }
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (reached[i] == 0) {
                    nodes[i].checkpoint.reset();
                }
            }
        }
    }

    std::vector<int> path;
    for (int i = G.tail; i >= 0; i = nodes[static_cast<size_t>(i)].parent) {
        path.push_back(i);
    }
    std::reverse(path.begin(), path.end());
    const size_t first_out = out_tokens.size();
    for (const int i : path) {
        BeamNode & node = nodes[static_cast<size_t>(i)];
        if (capture != nullptr && node.checkpoint != nullptr) {
            PredictorCheckpoint cp = std::move(*node.checkpoint);
            cp.token += static_cast<int>(first_out);
            capture->checkpoints.push_back(std::move(cp));
        }
        TdtToken tok_out;
        tok_out.id              = node.id;
        tok_out.p               = node.p;
        tok_out.step_at_emit    = node.step;
        tok_out.duration_frames = 1;
        out_tokens.push_back(tok_out);
    }

    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG,
            "decoder (rnnt tree): %d tokens, T_enc=%d  %d joint (%.1f ms)  %d pred (%.1f ms)  %d cached  "
            "%d replaced  %zu nodes  total=%.1f ms",
            static_cast<int>(path.size()), T_enc, n_joint, t_joint_us / 1000.0, n_pred, t_pred_us / 1000.0, n_cached,
            n_replaced, nodes.size(), (ggml_time_us() - t_start) / 1000.0);

    if (capture != nullptr) {
        capture->enc_proj             = std::move(enc_proj_all);
        capture->enc_proj_first_frame = 0;
    }
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::parakeet
