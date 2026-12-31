#!/usr/bin/env python3
"""
Build CoreML W8A8 ANE encoder bundles (T=48, T=96, T=144) directly from a
Parakeet Unified EN 0.6B GGUF checkpoint.

Layout (zero-transpose end-to-end with transcribe.cpp):
  Input  mel        : [1, 1, 128, 8*T]  fp16  (matches MelFrontend [num_mels, T_mel])
  Input  pe_mask1   : [1, 1, 1,   4*T]  fp16
  Input  pe_mask2   : [1, 1, 1,   2*T]  fp16
  Input  pe_mask3   : [1, 1, 1,     T]  fp16
  Input  valid_mask : [1, 1, 1,     T]  fp16  (1 valid, 0 pad)
  Input  attn_mask  : [1, 1, 1,     T]  fp16  (0 valid, -1e4 pad)
  Output enc_proj   : [1, 640, 1,   T]  fp16  (post joint.enc projection)
"""

import argparse
import math
import os
import shutil
import subprocess
import time
import wave

import coremltools as ct
import coremltools.optimize.coreml as cto
import coremltools.optimize.coreml.experimental as ctoe
import gguf
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def load_gguf_tensors(path):
    t0 = time.perf_counter()
    r = gguf.GGUFReader(path)
    tensors = {}
    for t in r.tensors:
        tensors[t.name] = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
    print(f"Loaded {len(tensors)} GGUF tensors in {(time.perf_counter()-t0)*1e3:.0f} ms")
    return tensors


def make_pos_emb(T, d_model=1024):
    pos_len = 2 * T - 1
    zero_index = T - 1
    half = d_model // 2
    div_term = np.exp(np.arange(0, half, dtype=np.float32) * (2.0 * (-math.log(10000.0) / d_model)))
    pos = (zero_index - np.arange(pos_len, dtype=np.float32))[:, None]
    angles = pos * div_term[None, :]
    pe = np.zeros((pos_len, d_model), dtype=np.float32)
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe


def read_wav_16k(path):
    with wave.open(path, "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getsampwidth() == 2
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def hz_to_mel_slaney(f):
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    f = np.asarray(f, dtype=np.float64)
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, f / f_sp)


def mel_to_hz_slaney(m):
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    m = np.asarray(m, dtype=np.float64)
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def compute_nemo_mel_ft(pcm, n_mels=128, n_fft=512, win_length=400, hop_length=160, preemph=0.97):
    """Returns [128, T_mel] float32 (matching transcribe.cpp MelFrontend)."""
    x = np.empty_like(pcm)
    x[0] = pcm[0]
    x[1:] = pcm[1:] - preemph * pcm[:-1]
    pad = n_fft // 2
    x = np.pad(x, (pad, pad), mode="constant")
    n_frames = 1 + (len(x) - n_fft) // hop_length
    hann = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(win_length, dtype=np.float32) / win_length)
    win = np.zeros(n_fft, dtype=np.float32)
    left = (n_fft - win_length) // 2
    win[left : left + win_length] = hann
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop_length)[:, None]
    spec = np.fft.rfft(x[idx] * win[None, :], n=n_fft, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float64)
    freqs = np.linspace(0.0, 8000.0, n_fft // 2 + 1)
    mels = np.linspace(hz_to_mel_slaney(0.0), hz_to_mel_slaney(8000.0), n_mels + 2)
    f_pts = mel_to_hz_slaney(mels)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        lo, mid, hi = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        w = np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
        fb[i] = w * (2.0 / (hi - lo))
    mel = np.log(power @ fb.T + 5.960464477539063e-8).astype(np.float32)  # [T_mel, 128]
    mean = mel.mean(axis=0, keepdims=True)
    std = np.sqrt(((mel - mean) ** 2).sum(axis=0, keepdims=True) / max(1, mel.shape[0] - 1)) + 1e-5
    mel = (mel - mean) / std
    return mel.T.copy()  # [128, T_mel]


def make_calib_sample(wav_path, T_bucket):
    mel_ft = compute_nemo_mel_ft(read_wav_16k(wav_path))  # [128, T_mel]
    T_mel = min(mel_ft.shape[1], 8 * T_bucket)
    t1 = (T_mel - 1) // 2 + 1
    t2 = (t1 - 1) // 2 + 1
    T_enc = min((t2 - 1) // 2 + 1, T_bucket)

    mel_pad = np.zeros((1, 1, 128, 8 * T_bucket), dtype=np.float16)
    mel_pad[0, 0, :, :T_mel] = mel_ft[:, :T_mel].astype(np.float16)
    pm1 = np.zeros((1, 1, 1, 4 * T_bucket), dtype=np.float16)
    pm1[0, 0, 0, : min(t1, 4 * T_bucket)] = 1.0
    pm2 = np.zeros((1, 1, 1, 2 * T_bucket), dtype=np.float16)
    pm2[0, 0, 0, : min(t2, 2 * T_bucket)] = 1.0
    pm3 = np.zeros((1, 1, 1, T_bucket), dtype=np.float16)
    pm3[0, 0, 0, :T_enc] = 1.0
    vm = np.zeros((1, 1, 1, T_bucket), dtype=np.float16)
    vm[0, 0, 0, :T_enc] = 1.0
    am = np.full((1, 1, 1, T_bucket), -1e4, dtype=np.float16)
    am[0, 0, 0, :T_enc] = 0.0
    return {
        "mel": mel_pad,
        "pe_mask1": pm1,
        "pe_mask2": pm2,
        "pe_mask3": pm3,
        "valid_mask": vm,
        "attn_mask": am,
    }


def build_bucket(W, T, calib_wavs, out_dir, use_w8a8=True, weight_mode="int8"):
    D, H, Dh = 1024, 8, 128
    scale = 1.0 / math.sqrt(Dh)
    pos_emb = make_pos_emb(T, D)

    # Transpose spatial axes (H=T, W=F) -> (H=F, W=T) on 3x3 pre_encode kernels so mel is [1, 1, 128, 8*T]!
    w0 = W["enc.pre_encode.conv.0.weight"].transpose(0, 1, 3, 2).astype(np.float16)
    w2 = W["enc.pre_encode.conv.2.weight"].transpose(0, 1, 3, 2).astype(np.float16)
    w3 = W["enc.pre_encode.conv.3.weight"].astype(np.float16)
    w5 = W["enc.pre_encode.conv.5.weight"].transpose(0, 1, 3, 2).astype(np.float16)
    w6 = W["enc.pre_encode.conv.6.weight"].astype(np.float16)

    input_specs = [
        mb.TensorSpec(shape=(1, 1, 128, 8 * T), dtype=types.fp16),
        mb.TensorSpec(shape=(1, 1, 1, 4 * T), dtype=types.fp16),
        mb.TensorSpec(shape=(1, 1, 1, 2 * T), dtype=types.fp16),
        mb.TensorSpec(shape=(1, 1, 1, T), dtype=types.fp16),
        mb.TensorSpec(shape=(1, 1, 1, T), dtype=types.fp16),
        mb.TensorSpec(shape=(1, 1, 1, T), dtype=types.fp16),
    ]

    @mb.program(input_specs=input_specs, opset_version=ct.target.macOS15)
    def prog(mel, pe_mask1, pe_mask2, pe_mask3, valid_mask, attn_mask):
        # --- Pre-encode (zero-transpose!) ---
        x = mb.conv(
            x=mel, weight=w0, bias=W["enc.pre_encode.conv.0.bias"].astype(np.float16),
            strides=[2, 2], pad_type="custom", pad=[1, 1, 1, 1], name="pe_conv0",
        )
        x = mb.mul(x=mb.relu(x=x), y=pe_mask1)

        x = mb.conv(
            x=x, weight=w2, bias=W["enc.pre_encode.conv.2.bias"].astype(np.float16),
            strides=[2, 2], pad_type="custom", pad=[1, 1, 1, 1], groups=256, name="pe_conv2",
        )
        x = mb.conv(x=x, weight=w3, bias=W["enc.pre_encode.conv.3.bias"].astype(np.float16), name="pe_conv3")
        x = mb.mul(x=mb.relu(x=x), y=pe_mask2)

        x = mb.conv(
            x=x, weight=w5, bias=W["enc.pre_encode.conv.5.bias"].astype(np.float16),
            strides=[2, 2], pad_type="custom", pad=[1, 1, 1, 1], groups=256, name="pe_conv5",
        )
        x = mb.conv(x=x, weight=w6, bias=W["enc.pre_encode.conv.6.bias"].astype(np.float16), name="pe_conv6")
        x = mb.mul(x=mb.relu(x=x), y=pe_mask3)

        # x is ALREADY [1, 256, 16, T] -> flat index c*16 + f' -> [1, 4096, 1, T] with ZERO transpose!
        x = mb.reshape(x=x, shape=[1, 4096, 1, T])
        x = mb.conv(
            x=x,
            weight=W["enc.pre_encode.out.weight"].reshape(D, 4096, 1, 1).astype(np.float16),
            bias=W["enc.pre_encode.out.bias"].astype(np.float16),
            name="pe_out",
        )
        x = mb.mul(x=x, y=np.float16(math.sqrt(D)))
        x = mb.mul(x=x, y=valid_mask)

        # --- 24 Conformer Blocks ---
        for i in range(24):
            p = f"enc.blocks.{i}"

            # 1. FF1 (0.5x Macaron folded into linear2)
            h = mb.layer_norm(
                x=x, axes=[1],
                gamma=W[f"{p}.norm_ff1.weight"].astype(np.float16),
                beta=W[f"{p}.norm_ff1.bias"].astype(np.float16),
                epsilon=np.float16(1e-5),
            )
            h = mb.conv(
                x=h,
                weight=W[f"{p}.ff1.linear1.weight"].reshape(4096, D, 1, 1).astype(np.float16),
                bias=W[f"{p}.ff1.linear1.bias"].astype(np.float16),
                name=f"b{i}_ff1_l1",
            )
            h = mb.silu(x=h)
            h = mb.conv(
                x=h,
                weight=(0.5 * W[f"{p}.ff1.linear2.weight"]).reshape(D, 4096, 1, 1).astype(np.float16),
                bias=(0.5 * W[f"{p}.ff1.linear2.bias"]).astype(np.float16),
                name=f"b{i}_ff1_l2",
            )
            x = mb.add(x=x, y=h)

            # 2. RelPos MHSA (with P_even eliminating mb.pad!)
            h = mb.layer_norm(
                x=x, axes=[1],
                gamma=W[f"{p}.norm_attn.weight"].astype(np.float16),
                beta=W[f"{p}.norm_attn.bias"].astype(np.float16),
                epsilon=np.float16(1e-5),
            )
            q = mb.conv(
                x=h,
                weight=(scale * W[f"{p}.attn.linear_q.weight"]).reshape(D, D, 1, 1).astype(np.float16),
                bias=(scale * W[f"{p}.attn.linear_q.bias"]).astype(np.float16),
                name=f"b{i}_attn_q",
            )
            k = mb.conv(
                x=h,
                weight=W[f"{p}.attn.linear_k.weight"].reshape(D, D, 1, 1).astype(np.float16),
                bias=W[f"{p}.attn.linear_k.bias"].astype(np.float16),
                name=f"b{i}_attn_k",
            )
            v = mb.conv(
                x=h,
                weight=W[f"{p}.attn.linear_v.weight"].reshape(D, D, 1, 1).astype(np.float16),
                bias=W[f"{p}.attn.linear_v.bias"].astype(np.float16),
                name=f"b{i}_attn_v",
            )
            q_4d = mb.reshape(x=q, shape=[1, H, Dh, T])
            k_4d = mb.reshape(x=k, shape=[1, H, Dh, T])
            v_4d = mb.reshape(x=v, shape=[1, H, Dh, T])

            pos_u = (scale * W[f"{p}.attn.pos_bias_u"]).reshape(1, H, Dh, 1).astype(np.float16)
            pos_v = (scale * W[f"{p}.attn.pos_bias_v"]).reshape(1, H, Dh, 1).astype(np.float16)
            q_u = mb.add(x=q_4d, y=pos_u)
            q_v = mb.add(x=q_4d, y=pos_v)

            # Precompute P_even [1, H, Dh, 2*T] with col 0 = 0 (replaces runtime mb.pad!)
            P_raw = (pos_emb @ W[f"{p}.attn.linear_pos.weight"].T).reshape(2 * T - 1, H, Dh).transpose(1, 2, 0)
            P_even = np.zeros((1, H, Dh, 2 * T), dtype=np.float16)
            P_even[0, :, :, 1:] = P_raw.astype(np.float16)

            ac = mb.matmul(x=q_u, y=k_4d, transpose_x=True, transpose_y=False)
            bd = mb.matmul(x=q_v, y=P_even, transpose_x=True, transpose_y=False)  # [1, H, T, 2T]
            bd = mb.reshape(x=bd, shape=[1, H, 2 * T, T])
            bd = mb.slice_by_size(x=bd, begin=[0, 0, 1, 0], size=[1, H, 2 * T - 1, T])
            bd = mb.reshape(x=bd, shape=[1, H, T, 2 * T - 1])
            bd = mb.slice_by_size(x=bd, begin=[0, 0, 0, 0], size=[1, H, T, T])

            scores = mb.add(x=mb.add(x=ac, y=bd), y=attn_mask)
            probs = mb.softmax(x=scores, axis=-1)
            ctx = mb.matmul(x=v_4d, y=probs, transpose_x=False, transpose_y=True)
            ctx = mb.reshape(x=ctx, shape=[1, D, 1, T])
            out = mb.conv(
                x=ctx,
                weight=W[f"{p}.attn.linear_out.weight"].reshape(D, D, 1, 1).astype(np.float16),
                bias=W[f"{p}.attn.linear_out.bias"].astype(np.float16),
                name=f"b{i}_attn_out",
            )
            x = mb.add(x=x, y=out)

            # 3. Conv module (BN fused into depthwise conv!)
            h = mb.layer_norm(
                x=x, axes=[1],
                gamma=W[f"{p}.norm_conv.weight"].astype(np.float16),
                beta=W[f"{p}.norm_conv.bias"].astype(np.float16),
                epsilon=np.float16(1e-5),
            )
            h = mb.conv(
                x=h,
                weight=W[f"{p}.conv.pointwise1.weight"].reshape(2 * D, D, 1, 1).astype(np.float16),
                bias=W[f"{p}.conv.pointwise1.bias"].astype(np.float16),
                name=f"b{i}_conv_pw1",
            )
            a, b = mb.split(x=h, num_splits=2, axis=1)
            h = mb.mul(x=mb.mul(x=a, y=mb.sigmoid(x=b)), y=valid_mask)

            bn_scale = W[f"{p}.conv.bn.weight"] / np.sqrt(W[f"{p}.conv.bn.running_var"] + 1e-5)
            bn_shift = W[f"{p}.conv.bn.bias"] - W[f"{p}.conv.bn.running_mean"] * bn_scale
            dw_w = (W[f"{p}.conv.depthwise.weight"] * bn_scale[:, None, None]).reshape(D, 1, 1, 9).astype(np.float16)
            dw_b = (W[f"{p}.conv.depthwise.bias"] * bn_scale + bn_shift).astype(np.float16)
            h = mb.conv(
                x=h, weight=dw_w, bias=dw_b, pad_type="custom", pad=[0, 0, 4, 4], groups=D,
                name=f"b{i}_conv_dw",
            )
            h = mb.silu(x=h)
            h = mb.conv(
                x=h,
                weight=W[f"{p}.conv.pointwise2.weight"].reshape(D, D, 1, 1).astype(np.float16),
                bias=W[f"{p}.conv.pointwise2.bias"].astype(np.float16),
                name=f"b{i}_conv_pw2",
            )
            x = mb.add(x=x, y=h)

            # 4. FF2 (0.5x Macaron folded into linear2)
            h = mb.layer_norm(
                x=x, axes=[1],
                gamma=W[f"{p}.norm_ff2.weight"].astype(np.float16),
                beta=W[f"{p}.norm_ff2.bias"].astype(np.float16),
                epsilon=np.float16(1e-5),
            )
            h = mb.conv(
                x=h,
                weight=W[f"{p}.ff2.linear1.weight"].reshape(4096, D, 1, 1).astype(np.float16),
                bias=W[f"{p}.ff2.linear1.bias"].astype(np.float16),
                name=f"b{i}_ff2_l1",
            )
            h = mb.silu(x=h)
            h = mb.conv(
                x=h,
                weight=(0.5 * W[f"{p}.ff2.linear2.weight"]).reshape(D, 4096, 1, 1).astype(np.float16),
                bias=(0.5 * W[f"{p}.ff2.linear2.bias"]).astype(np.float16),
                name=f"b{i}_ff2_l2",
            )
            x = mb.add(x=x, y=h)

            # 5. Final LayerNorm
            x = mb.layer_norm(
                x=x, axes=[1],
                gamma=W[f"{p}.norm_out.weight"].astype(np.float16),
                beta=W[f"{p}.norm_out.bias"].astype(np.float16),
                epsilon=np.float16(1e-5),
            )

        # 6. Fused joint.enc (1024 -> 640) right on ANE!
        enc_proj = mb.conv(
            x=x,
            weight=W["joint.enc.weight"].reshape(640, D, 1, 1).astype(np.float16),
            bias=W["joint.enc.bias"].astype(np.float16),
            name="enc_proj",
        )
        return enc_proj

    t0 = time.perf_counter()
    mlmodel = ct.convert(
        prog,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
    )
    if weight_mode == "int8":
        # W8A16 linear symmetric per-channel weights (skip tiny depthwise convs via threshold=16384)
        w_cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", weight_threshold=16384)
        )
        mlmodel = cto.linear_quantize_weights(mlmodel, config=w_cfg)
        mode_tag = "W8A8" if (use_w8a8 and calib_wavs) else "W8A16"
    elif weight_mode == "int4":
        # W4A16 blockwise int4 symmetric weights (native M4 ANE weight decompression on macOS 15+)
        w_cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int4",
                granularity="per_block",
                block_size=32,
                weight_threshold=16384,
            )
        )
        mlmodel = cto.linear_quantize_weights(mlmodel, config=w_cfg)
        use_w8a8 = False
        mode_tag = "W4A16-int4-b32"
    elif weight_mode == "pal4":
        # 4-bit LUT palettization (grouped channel, group_size=16) for M3/M4 ANE LUT decompression
        w_cfg = cto.OptimizationConfig(
            global_config=cto.OpPalettizerConfig(
                mode="kmeans",
                nbits=4,
                granularity="per_grouped_channel",
                group_size=16,
                weight_threshold=16384,
            )
        )
        mlmodel = cto.palettize_weights(mlmodel, config=w_cfg)
        use_w8a8 = False
        mode_tag = "W4A16-pal4-g16"
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")

    if use_w8a8 and calib_wavs:
        # Quantize activations ONLY on Conformer block 1x1 linears; keep pre_encode, depthwise, and enc_proj in FP16!
        op_name_cfgs = {}
        for name in ["pe_conv0", "pe_conv2", "pe_conv3", "pe_conv5", "pe_conv6", "pe_out", "enc_proj"]:
            op_name_cfgs[name] = None
        for i in range(24):
            op_name_cfgs[f"b{i}_conv_dw"] = None
        act_cfg = cto.OptimizationConfig(
            op_type_configs={"conv": ctoe.OpActivationLinearQuantizerConfig(mode="linear_symmetric")},
            op_name_configs=op_name_cfgs,
        )
        calib_data = [make_calib_sample(w, T) for w in calib_wavs]
        mlmodel = ctoe.linear_quantize_activations(mlmodel, act_cfg, calib_data)

    pkg_path = os.path.join(out_dir, f"T{T}.mlpackage")
    if os.path.exists(pkg_path):
        shutil.rmtree(pkg_path)
    mlmodel.save(pkg_path)

    # Compile to .mlmodelc for ~150 ms startup load in C++/ObjC++!
    compiled_tmp = mlmodel.get_compiled_model_path()
    c_path = os.path.join(out_dir, f"T{T}.mlmodelc")
    if os.path.exists(c_path):
        shutil.rmtree(c_path)
    shutil.copytree(compiled_tmp, c_path)
    # Remove the uncompiled .mlpackage to save 600 MB/bucket on disk (keep only .mlmodelc!)
    shutil.rmtree(pkg_path)
    print(f"Built & compiled T={T} ({mode_tag}) in {time.perf_counter()-t0:.1f}s -> {c_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples-dir", required=True)
    ap.add_argument("--buckets", default="32,60,100,144")
    ap.add_argument("--weight-mode", default="int8", choices=["int8", "int4", "pal4"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    W = load_gguf_tensors(args.gguf)
    calib_wavs = [
        os.path.join(args.samples_dir, w)
        for w in ["turn-complete-en.wav", "turn-incomplete-en.wav", "jfk.wav", "fleurs-en.wav", "dots.wav"]
        if os.path.exists(os.path.join(args.samples_dir, w))
    ]
    for T in [int(x) for x in args.buckets.split(",")]:
        # T=48/60 is weight-bandwidth bound (W8A16 and W8A8 are both ~6 ms), so W8A16 gives full FP16 activations
        # at zero speed cost! T>=96 is compute-bound where W8A8 gives 1.6-2x speedup!
        use_w8a8 = (args.weight_mode == "int8") and (T >= 96)
        build_bucket(W, T, calib_wavs, args.out_dir, use_w8a8=use_w8a8, weight_mode=args.weight_mode)


if __name__ == "__main__":
    main()
