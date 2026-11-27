#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint  N_LAYERS        = 42u;
constant uint  D_MODEL         = 2560u;
constant uint  D_FFN           = 10240u;
constant uint  D_PLE           = 256u;
constant uint  N_HEAD          = 8u;
constant uint  N_HEAD_KV       = 2u;
constant uint  HEAD_DIM_SWA    = 256u;
constant uint  HEAD_DIM_GLOBAL = 512u;
constant uint  D_Q_SWA         = 2048u;
constant uint  D_KV_SWA        = 512u;
constant uint  D_Q_GLOBAL      = 4096u;
constant uint  D_KV_GLOBAL     = 1024u;
constant uint  SWA_WINDOW      = 512u;
constant uint  SWA_RING_CAP    = 1024u;
constant uint  SWA_RING_MASK   = 1023u;
constant uint  N_VOCAB_TOTAL   = 262144u;
constant uint  N_GLOBAL_KV     = 4u;

constant uint  FLAG_GLOBAL     = 1u << 0u;
constant uint  FLAG_SHARED_KV  = 1u << 1u;

constant float EMBED_SCALE     = 50.59644256269407f; // sqrt(2560.0)
constant float PLE_EMB_SCALE   = 16.0f;              // sqrt(256.0)
constant float INV_SQRT2       = 0.7071067811865476f;

// Permanent Unified Scratch Layout (229,376 B = 224.0 KiB total):
//   [0      .. 8192)   : KernelCtrl (4480 B) + 42x layer_ids @ 4608 + 8x ChunkCtrl @ 5280
//   [8192   .. 49152)  : res_buf  (40 KiB: decode res_a[2560] + emb0_h[2560] + ple_all[42*256] | prefill B<=4 res_bf + emb0_h)
//   [49152  .. 69632)  : norm_buf (20 KiB: decode prescaled float[4096+256] | prefill B<=4 norm_h[4,2560])
//   [69632  .. 229376) : work_buf (156 KiB: QKV / Split-K / FFN / PLE / lmhead sx_h @ 221184)
constant ulong OFF_RES        = 8192ul;
constant ulong OFF_DEC_EMB0   = 8192ul + 10240ul;
constant ulong OFF_DEC_PLE    = 8192ul + 15360ul;
constant ulong OFF_PRE_EMB0   = 8192ul + 20480ul;
constant ulong OFF_NORM       = 49152ul;
constant ulong OFF_WORK       = 69632ul;
constant ulong OFF_LM_SXH     = 221184ul; // 229376 - 8192

struct LayerDesc {
    uint  flags;
    uint  kv_slot;
    float layer_scale;
    uint  attn_norm_off32;
    uint  post_attn_norm_off32;
    uint  ffn_norm_off32;
    uint  post_ffn_norm_off32;
    uint  post_norm_off32;
    uint  attn_q_off32;
    uint  attn_k_off32;
    uint  attn_v_off32;
    uint  attn_out_off32;
    uint  attn_q_norm_off32;
    uint  attn_k_norm_off32;
    uint  ffn_gate_off32;
    uint  ffn_up_off32;
    uint  ffn_down_off32;
    uint  inp_gate_off32;
    uint  proj_off32;
    uint  _pad;
};

struct KernelCtrl {
    uint  token_ids[4];
    uint  base_pos;
    uint  batch_len;
    uint  max_seq;
    uint  top_k;
    float temp;
    float repeat_penalty;
    float rms_eps;
    float final_softcap;
    uint  rng_seed;
    uint  n_recent;
    uint  sample_last;
    uint  out_token;
    uint  tok_embd_off32;
    uint  out_norm_off32;
    uint  ple_tok_embd_off32;
    uint  ple_model_proj_off32;
    uint  ple_proj_norm_off32;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
    uint  recent_tokens[64];
    float inv_freq_global[64];
    float inv_freq_swa[128];
    LayerDesc layers[42];
};

struct ChunkCtrl {
    uint token_ids[8];
    uint base_pos;
    uint batch_len;
    uint sample_last;
    uint eph_info;
};

struct __attribute__((packed)) BlockQ4_0 {
    half   d;
    ushort qs[8];
};

struct __attribute__((packed)) BlockQ6_K {
    uchar ql[128];
    uchar qh[64];
    char  scales[16];
    half  d;
};

struct TopKPair {
    float val;
    uint  id;
};

struct Float8 {
    float4 lo;
    float4 hi;
};

inline ulong off_bytes(uint off32) {
    return ulong(off32) << 5ul;
}

inline float gelu_tanh(float x) {
    float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + precise::tanh(c));
}

inline float dequant_q6k_elem(device const BlockQ6_K *row_blocks, uint d) {
    uint sb = d >> 8u, rem = d & 255u, half_idx = rem >> 7u;
    uint r128 = rem & 127u, q_grp = r128 >> 5u, l = r128 & 31u, is_idx = l >> 4u;
    device const BlockQ6_K &blk = row_blocks[sb];
    uint ql_idx = half_idx * 64u + l + ((q_grp & 1u) * 32u);
    uint ql_sh  = (q_grp >> 1u) * 4u;
    uint qh_sh  = q_grp * 2u;
    uint sc_idx = half_idx * 8u + is_idx + q_grp * 2u;
    int q = int(((uint(blk.ql[ql_idx]) >> ql_sh) & 0xFu) |
                (((uint(blk.qh[half_idx * 32u + l]) >> qh_sh) & 3u) << 4u)) - 32;
    return float(blk.d) * float(blk.scales[sc_idx]) * float(q);
}

inline float q4_prescale_factor(uint idx_in_blk) {
    bool hi  = (idx_in_blk >= 16u);
    bool odd = ((idx_in_blk & 1u) != 0u);
    return hi ? (odd ? (1.0f / 4096.0f) : (1.0f / 16.0f))
              : (odd ? (1.0f / 256.0f)  : 1.0f);
}

// Zero-SRAM float4 register-direct prescale for 2560 floats (320 threads = 10 simdgroups x 8 floats = float4 x 2!)
inline void write_prescaled_reg8_2560(
    float4 x0,
    float4 x1,
    device float *dst_norm,
    uint lid
) {
    uint base = lid * 8u;
    bool hi = ((lid & 2u) != 0u);
    float s_even = hi ? (1.0f / 16.0f)   : 1.0f;
    float s_odd  = hi ? (1.0f / 4096.0f) : (1.0f / 256.0f);
    float4 scale4 = float4(s_even, s_odd, s_even, s_odd);
    *(device float4 *)(dst_norm + base + 0u) = x0 * scale4;
    *(device float4 *)(dst_norm + base + 4u) = x1 * scale4;
    float s8  = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    float s16 = s8 + simd_shuffle_xor(s8, 2u);
    if (!hi) {
        dst_norm[D_MODEL + (lid >> 2u) * 2u + (lid & 1u)] = -8.0f * s16;
    }
}

// Shift-free 8-row Q4_0 GEMV for K = K_BLKS * 32 (L1-cached `device const` — Metal 4 barriers guarantee coherence!)
template <uint K_BLKS>
inline Float8 q4_mv_8rows(
    device const BlockQ4_0 *w_base,
    device const float *x_pre,
    device const float *x_bsum,
    ushort lane
) {
    const uint ix  = uint(lane) >> 1u;
    const uint sub = uint(lane) & 1u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    device const BlockQ4_0 *w0 = w_base + 0ul * K_BLKS, *w1 = w_base + 1ul * K_BLKS;
    device const BlockQ4_0 *w2 = w_base + 2ul * K_BLKS, *w3 = w_base + 3ul * K_BLKS;
    device const BlockQ4_0 *w4 = w_base + 4ul * K_BLKS, *w5 = w_base + 5ul * K_BLKS;
    device const BlockQ4_0 *w6 = w_base + 6ul * K_BLKS, *w7 = w_base + 7ul * K_BLKS;

    for (uint ib = ix; ib < K_BLKS; ib += 16u) {
        device const float *yb = x_pre + ib * 32u + sub * 8u;
        float4 yl0 = *(device const float4 *)(yb + 0u);
        float4 yl1 = *(device const float4 *)(yb + 4u);
        float4 yh0 = *(device const float4 *)(yb + 16u);
        float4 yh1 = *(device const float4 *)(yb + 20u);
        float bsum = x_bsum[ib * 2u + sub];

        #define DOT8_SF(WP, SUMF) { \
            device const BlockQ4_0 &blk = WP[ib]; \
            ushort4 q = *(device const packed_ushort4 *)(&blk.qs[4u * sub]); \
            float acc = bsum \
                + yl0.x * float(q.x & 0x000Fu) + yl0.y * float(q.x & 0x0F00u) \
                + yl0.z * float(q.y & 0x000Fu) + yl0.w * float(q.y & 0x0F00u) \
                + yl1.x * float(q.z & 0x000Fu) + yl1.y * float(q.z & 0x0F00u) \
                + yl1.z * float(q.w & 0x000Fu) + yl1.w * float(q.w & 0x0F00u) \
                + yh0.x * float(q.x & 0x00F0u) + yh0.y * float(q.x & 0xF000u) \
                + yh0.z * float(q.y & 0x00F0u) + yh0.w * float(q.y & 0xF000u) \
                + yh1.x * float(q.z & 0x00F0u) + yh1.y * float(q.z & 0xF000u) \
                + yh1.z * float(q.w & 0x00F0u) + yh1.w * float(q.w & 0xF000u); \
            SUMF += float(blk.d) * acc; \
        }
        DOT8_SF(w0, s0) DOT8_SF(w1, s1) DOT8_SF(w2, s2) DOT8_SF(w3, s3)
        DOT8_SF(w4, s4) DOT8_SF(w5, s5) DOT8_SF(w6, s6) DOT8_SF(w7, s7)
        #undef DOT8_SF
    }
    return {
        float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3)),
        float4(simd_sum(s4), simd_sum(s5), simd_sum(s6), simd_sum(s7))
    };
}

// Shift-free 4-row Q4_0 GEMV for higher occupancy & half the register pressure on medium matrices (QKV / Attn-Out)
template <uint K_BLKS>
inline float4 q4_mv_4rows(
    device const BlockQ4_0 *w_base,
    device const float *x_pre,
    device const float *x_bsum,
    ushort lane
) {
    const uint ix  = uint(lane) >> 1u;
    const uint sub = uint(lane) & 1u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    device const BlockQ4_0 *w0 = w_base + 0ul * K_BLKS, *w1 = w_base + 1ul * K_BLKS;
    device const BlockQ4_0 *w2 = w_base + 2ul * K_BLKS, *w3 = w_base + 3ul * K_BLKS;

    for (uint ib = ix; ib < K_BLKS; ib += 16u) {
        device const float *yb = x_pre + ib * 32u + sub * 8u;
        float4 yl0 = *(device const float4 *)(yb + 0u);
        float4 yl1 = *(device const float4 *)(yb + 4u);
        float4 yh0 = *(device const float4 *)(yb + 16u);
        float4 yh1 = *(device const float4 *)(yb + 20u);
        float bsum = x_bsum[ib * 2u + sub];

        #define DOT4_SF(WP, SUMF) { \
            device const BlockQ4_0 &blk = WP[ib]; \
            ushort4 q = *(device const packed_ushort4 *)(&blk.qs[4u * sub]); \
            float acc = bsum \
                + yl0.x * float(q.x & 0x000Fu) + yl0.y * float(q.x & 0x0F00u) \
                + yl0.z * float(q.y & 0x000Fu) + yl0.w * float(q.y & 0x0F00u) \
                + yl1.x * float(q.z & 0x000Fu) + yl1.y * float(q.z & 0x0F00u) \
                + yl1.z * float(q.w & 0x000Fu) + yl1.w * float(q.w & 0x0F00u) \
                + yh0.x * float(q.x & 0x00F0u) + yh0.y * float(q.x & 0xF000u) \
                + yh0.z * float(q.y & 0x00F0u) + yh0.w * float(q.y & 0xF000u) \
                + yh1.x * float(q.z & 0x00F0u) + yh1.y * float(q.z & 0xF000u) \
                + yh1.z * float(q.w & 0x00F0u) + yh1.w * float(q.w & 0xF000u); \
            SUMF += float(blk.d) * acc; \
        }
        DOT4_SF(w0, s0) DOT4_SF(w1, s1) DOT4_SF(w2, s2) DOT4_SF(w3, s3)
        #undef DOT4_SF
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

// ============================================================================
// PART 1: Decode (`B = 1`) Zero-SRAM Shift-Free Kernels for Gemma 4 E4B
// ============================================================================

kernel void k_dec_embed_prenorm(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *res_a           = (device float *)(scratch + OFF_RES);
    device half  *emb0_h          = (device half  *)(scratch + OFF_DEC_EMB0);
    device float *norm_buf        = (device float *)(scratch + OFF_NORM);

    threadgroup float red[10];

    uint tok = ctrl->token_ids[0];
    device const BlockQ6_K *emb_row = (device const BlockQ6_K *)(gguf_base + off_bytes(ctrl->tok_embd_off32) + ulong(tok) * 2100ul);
    device const float *nw          = (device const float *)(gguf_base + off_bytes(ctrl->layers[0].attn_norm_off32));

    uint base = lid * 8u;
    float4 v0 = float4(
        dequant_q6k_elem(emb_row, base + 0u), dequant_q6k_elem(emb_row, base + 1u),
        dequant_q6k_elem(emb_row, base + 2u), dequant_q6k_elem(emb_row, base + 3u)
    ) * EMBED_SCALE;
    float4 v1 = float4(
        dequant_q6k_elem(emb_row, base + 4u), dequant_q6k_elem(emb_row, base + 5u),
        dequant_q6k_elem(emb_row, base + 6u), dequant_q6k_elem(emb_row, base + 7u)
    ) * EMBED_SCALE;
    *(device float4 *)(res_a  + base + 0u) = v0;
    *(device float4 *)(res_a  + base + 4u) = v1;
    *(device half4  *)(emb0_h + base + 0u) = half4(v0);
    *(device half4  *)(emb0_h + base + 4u) = half4(v1);

    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    float4 nw0 = *(device const float4 *)(nw + base + 0u);
    float4 nw1 = *(device const float4 *)(nw + base + 4u);
    write_prescaled_reg8_2560(v0 * inv * nw0, v1 * inv * nw1, norm_buf, lid);
}

// Precompute all 42 layers' Per-Layer Embeddings (PLE) in parallel (42 TGs x 256 threads!)
kernel void k_dec_ple_prepare(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    if (tgid >= N_LAYERS) return;
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *emb0_h     = (device const half *)(scratch + OFF_DEC_EMB0);
    device half *ple_all          = (device half *)(scratch + OFF_DEC_PLE);

    const uint il = tgid;
    const uint tok = ctrl->token_ids[0];
    device const half *w_proj = (device const half *)(gguf_base + off_bytes(ctrl->ple_model_proj_off32)) + ulong(il) * (256ul * ulong(D_MODEL));

    threadgroup float proj_sram[256];
    threadgroup float red[8];

    for (uint r0 = sg_id * 32u; r0 < sg_id * 32u + 32u; r0 += 4u) {
        device const half *w0 = w_proj + ulong(r0 + 0u) * ulong(D_MODEL);
        device const half *w1 = w_proj + ulong(r0 + 1u) * ulong(D_MODEL);
        device const half *w2 = w_proj + ulong(r0 + 2u) * ulong(D_MODEL);
        device const half *w3 = w_proj + ulong(r0 + 3u) * ulong(D_MODEL);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint k = lane * 4u; k < D_MODEL; k += 128u) {
            float4 x4 = float4(*(device const half4 *)(emb0_h + k));
            a0 += dot(x4, float4(*(device const half4 *)(w0 + k)));
            a1 += dot(x4, float4(*(device const half4 *)(w1 + k)));
            a2 += dot(x4, float4(*(device const half4 *)(w2 + k)));
            a3 += dot(x4, float4(*(device const half4 *)(w3 + k)));
        }
        float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
        if (lane == 0u) {
            proj_sram[r0 + 0u] = s0;
            proj_sram[r0 + 1u] = s1;
            proj_sram[r0 + 2u] = s2;
            proj_sram[r0 + 3u] = s3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p = proj_sram[lid];
    float sq = simd_sum(p * p);
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / 256.0f) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *pnw = (device const float *)(gguf_base + off_bytes(ctrl->ple_proj_norm_off32));
    device const BlockQ6_K *ple_blk = (device const BlockQ6_K *)(gguf_base + off_bytes(ctrl->ple_tok_embd_off32) + ulong(tok) * 8820ul + ulong(il) * 210ul);
    float tok_ple = dequant_q6k_elem(ple_blk, lid) * PLE_EMB_SCALE;
    float p_norm  = p * red[0] * pnw[lid];
    ple_all[il * 256u + lid] = half((p_norm + tok_ple) * INV_SQRT2);
}

kernel void k_dec_attn_qkv(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const float *norm_buf  = (device const float *)(scratch + OFF_NORM);
    device float *work_buf        = (device float *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const bool is_global = (ld.flags & FLAG_GLOBAL) != 0u;
    const bool is_shared = (ld.flags & FLAG_SHARED_KV) != 0u;
    const uint d_q  = is_global ? D_Q_GLOBAL  : D_Q_SWA;
    const uint d_kv = is_global ? D_KV_GLOBAL : D_KV_SWA;

    const uint tile   = tgid * 2u + uint(sg_id);
    const uint q_t    = d_q  >> 2u;
    const uint kv_t   = d_kv >> 2u;
    const uint total  = is_shared ? q_t : (q_t + 2u * kv_t);
    if (tile >= total) return;

    device const float *xp = norm_buf;
    device const float *xb = norm_buf + D_MODEL;

    if (tile < q_t) {
        uint r = tile * 4u;
        device const BlockQ4_0 *wq = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.attn_q_off32)) + ulong(r) * 80ul;
        float4 v = q4_mv_4rows<80u>(wq, xp, xb, lane);
        if (lane == 0u) *(device float4 *)(work_buf + r) = v;
    } else if (tile < q_t + kv_t) {
        uint r = (tile - q_t) * 4u;
        device const BlockQ4_0 *wk = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.attn_k_off32)) + ulong(r) * 80ul;
        float4 v = q4_mv_4rows<80u>(wk, xp, xb, lane);
        if (lane == 0u) *(device float4 *)(work_buf + 4096u + r) = v;
    } else {
        uint r = (tile - q_t - kv_t) * 4u;
        device const BlockQ4_0 *wv = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.attn_v_off32)) + ulong(r) * 80ul;
        float4 v = q4_mv_4rows<80u>(wv, xp, xb, lane);
        if (lane == 0u) *(device float4 *)(work_buf + 5120u + r) = v;
    }
}

inline void qk_norm_rope_head(
    device const float *src,
    device const float *nw,
    device const KernelCtrl *ctrl,
    uint pos,
    bool is_global,
    float eps,
    uint lane,
    threadgroup float *dst_f,
    device half *dst_h
) {
    if (!is_global) {
        float a[4], b[4];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint i = lane + k * 32u;
            a[k] = src[i];
            b[k] = src[i + 128u];
            sq += a[k]*a[k] + b[k]*b[k];
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + eps);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            uint i = lane + k * 32u;
            float xa = a[k] * inv_rms * nw[i];
            float xb = b[k] * inv_rms * nw[i + 128u];
            float ang = float(pos) * ctrl->inv_freq_swa[i];
            float c = precise::cos(ang), s = precise::sin(ang);
            float ra = xa * c - xb * s;
            float rb = xb * c + xa * s;
            if (dst_f != nullptr) { dst_f[i] = ra; dst_f[i + 128u] = rb; }
            if (dst_h != nullptr) { dst_h[i] = half(ra); dst_h[i + 128u] = half(rb); }
        }
    } else {
        float a[8], b[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            uint i = lane + k * 32u;
            a[k] = src[i];
            b[k] = src[i + 256u];
            sq += a[k]*a[k] + b[k]*b[k];
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 512.0f) + eps);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            uint i = lane + k * 32u;
            float xa = a[k] * inv_rms * nw[i];
            float xb = b[k] * inv_rms * nw[i + 256u];
            if (k < 2u) {
                float ang = float(pos) * ctrl->inv_freq_global[i];
                float c = precise::cos(ang), s = precise::sin(ang);
                float ra = xa * c - xb * s;
                float rb = xb * c + xa * s;
                xa = ra; xb = rb;
            }
            if (dst_f != nullptr) { dst_f[i] = xa; dst_f[i + 256u] = xb; }
            if (dst_h != nullptr) { dst_h[i] = half(xa); dst_h[i + 256u] = half(xb); }
        }
    }
}

inline void v_norm_head(
    device const float *src,
    bool is_global,
    float eps,
    uint lane,
    threadgroup float *dst_f,
    device half *dst_h
) {
    uint n_iters = is_global ? 16u : 8u;
    float inv_n  = is_global ? (1.0f / 512.0f) : (1.0f / 256.0f);
    float v[16];
    float sq = 0.0f;
    for (uint k = 0u; k < n_iters; ++k) {
        float x = src[lane + k * 32u];
        v[k] = x;
        sq += x * x;
    }
    float inv_rms = rsqrt(simd_sum(sq) * inv_n + eps);
    for (uint k = 0u; k < n_iters; ++k) {
        float y = v[k] * inv_rms;
        if (dst_f != nullptr) dst_f[lane + k * 32u] = y;
        if (dst_h != nullptr) dst_h[lane + k * 32u] = half(y);
    }
}

kernel void k_dec_attn_fused(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device half        *kv_cache  [[buffer(2)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *norm_buf        = (device float *)(scratch + OFF_NORM);
    device const float *work_buf  = (device const float *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint h         = tgid;
    const uint kv_h      = h >> 2u;
    const uint pos       = ctrl->base_pos;
    const float eps      = ctrl->rms_eps;
    const bool is_global = (ld.flags & FLAG_GLOBAL) != 0u;
    const bool is_shared = (ld.flags & FLAG_SHARED_KV) != 0u;
    const uint hd        = is_global ? HEAD_DIM_GLOBAL : HEAD_DIM_SWA;
    const uint d_kv      = is_global ? D_KV_GLOBAL : D_KV_SWA;
    const uint d_q       = is_global ? D_Q_GLOBAL  : D_Q_SWA;

    ulong global_stride = ulong(ctrl->max_seq) * ulong(D_KV_GLOBAL);
    device half *swa_kv_base = kv_cache + ulong(N_GLOBAL_KV * 2u) * global_stride;
    device half *k_cache_layer = is_global
        ? (kv_cache    + (ulong(ld.kv_slot) * 2ul + 0ul) * global_stride)
        : (swa_kv_base + (ulong(ld.kv_slot) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA)));
    device half *v_cache_layer = is_global
        ? (kv_cache    + (ulong(ld.kv_slot) * 2ul + 1ul) * global_stride)
        : (swa_kv_base + (ulong(ld.kv_slot) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA)));
    ulong wslot = is_global ? ulong(pos) : ulong(pos & SWA_RING_MASK);

    threadgroup float q_sram[512];
    threadgroup float k_pos_sram[512];
    threadgroup float v_pos_sram[512];
    threadgroup float part_m[8];
    threadgroup float part_l[8];
    threadgroup float part_acc[8 * 512];

    if (sg_id == 0u) {
        device const float *qnw = (device const float *)(gguf_base + off_bytes(ld.attn_q_norm_off32));
        qk_norm_rope_head(work_buf + h * hd, qnw, ctrl, pos, is_global, eps, lane, q_sram, nullptr);
    } else if (!is_shared && sg_id == 1u) {
        device const float *knw = (device const float *)(gguf_base + off_bytes(ld.attn_k_norm_off32));
        device half *k_dst = ((h & 3u) == 0u) ? (k_cache_layer + wslot * ulong(d_kv) + kv_h * hd) : nullptr;
        qk_norm_rope_head(work_buf + 4096u + kv_h * hd, knw, ctrl, pos, is_global, eps, lane, k_pos_sram, k_dst);
    } else if (!is_shared && sg_id == 2u) {
        device half *v_dst = ((h & 3u) == 0u) ? (v_cache_layer + wslot * ulong(d_kv) + kv_h * hd) : nullptr;
        v_norm_head(work_buf + 5120u + kv_h * hd, is_global, eps, lane, v_pos_sram, v_dst);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint start_t = (!is_global && pos >= SWA_WINDOW) ? (pos - (SWA_WINDOW - 1u)) : 0u;
    uint end_cache_t = is_shared ? (pos + 1u) : pos;

    float4 q4_0 = *(threadgroup const float4 *)(q_sram + lane * 4u);
    float4 q4_1 = *(threadgroup const float4 *)(q_sram + 128u + lane * 4u);
    float4 q4_2 = is_global ? *(threadgroup const float4 *)(q_sram + 256u + lane * 4u) : float4(0.0f);
    float4 q4_3 = is_global ? *(threadgroup const float4 *)(q_sram + 384u + lane * 4u) : float4(0.0f);

    float m_i = -1e30f, l_i = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    for (uint t = start_t + sg_id; t < end_cache_t; t += 8u) {
        ulong t_slot = is_global ? ulong(t) : ulong(t & SWA_RING_MASK);
        ulong kv_base = t_slot * ulong(d_kv) + kv_h * hd;
        float sc = dot(q4_0, float4(*(device const half4 *)(k_cache_layer + kv_base + lane * 4u)))
                 + dot(q4_1, float4(*(device const half4 *)(k_cache_layer + kv_base + 128u + lane * 4u)));
        if (is_global) {
            sc += dot(q4_2, float4(*(device const half4 *)(k_cache_layer + kv_base + 256u + lane * 4u)))
                + dot(q4_3, float4(*(device const half4 *)(k_cache_layer + kv_base + 384u + lane * 4u)));
        }
        float score = simd_sum(sc);
        float m_new = max(m_i, score);
        float alpha = (l_i == 0.0f) ? 0.0f : fast::exp(m_i - m_new);
        float beta  = fast::exp(score - m_new);
        l_i  = l_i * alpha + beta;
        acc0 = acc0 * alpha + beta * float4(*(device const half4 *)(v_cache_layer + kv_base + lane * 4u));
        acc1 = acc1 * alpha + beta * float4(*(device const half4 *)(v_cache_layer + kv_base + 128u + lane * 4u));
        if (is_global) {
            acc2 = acc2 * alpha + beta * float4(*(device const half4 *)(v_cache_layer + kv_base + 256u + lane * 4u));
            acc3 = acc3 * alpha + beta * float4(*(device const half4 *)(v_cache_layer + kv_base + 384u + lane * 4u));
        }
        m_i = m_new;
    }

    if (!is_shared && sg_id == 0u) {
        float sc = dot(q4_0, *(threadgroup const float4 *)(k_pos_sram + lane * 4u))
                 + dot(q4_1, *(threadgroup const float4 *)(k_pos_sram + 128u + lane * 4u));
        if (is_global) {
            sc += dot(q4_2, *(threadgroup const float4 *)(k_pos_sram + 256u + lane * 4u))
                + dot(q4_3, *(threadgroup const float4 *)(k_pos_sram + 384u + lane * 4u));
        }
        float score = simd_sum(sc);
        float m_new = max(m_i, score);
        float alpha = (l_i == 0.0f) ? 0.0f : fast::exp(m_i - m_new);
        float beta  = fast::exp(score - m_new);
        l_i  = l_i * alpha + beta;
        acc0 = acc0 * alpha + beta * (*(threadgroup const float4 *)(v_pos_sram + lane * 4u));
        acc1 = acc1 * alpha + beta * (*(threadgroup const float4 *)(v_pos_sram + 128u + lane * 4u));
        if (is_global) {
            acc2 = acc2 * alpha + beta * (*(threadgroup const float4 *)(v_pos_sram + 256u + lane * 4u));
            acc3 = acc3 * alpha + beta * (*(threadgroup const float4 *)(v_pos_sram + 384u + lane * 4u));
        }
        m_i = m_new;
    }

    if (lane == 0u) { part_m[sg_id] = m_i; part_l[sg_id] = l_i; }
    *(threadgroup float4 *)(part_acc + sg_id * 512u + lane * 4u)        = acc0;
    *(threadgroup float4 *)(part_acc + sg_id * 512u + 128u + lane * 4u) = acc1;
    if (is_global) {
        *(threadgroup float4 *)(part_acc + sg_id * 512u + 256u + lane * 4u) = acc2;
        *(threadgroup float4 *)(part_acc + sg_id * 512u + 384u + lane * 4u) = acc3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_all = -1e30f;
        for (uint s = 0u; s < 8u; ++s) {
            if (part_l[s] > 0.0f) m_all = max(m_all, part_m[s]);
        }
        float l_all = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            float ls = part_l[s];
            if (ls > 0.0f) {
                float ws = fast::exp(part_m[s] - m_all);
                l_all += ls * ws;
                o0 += (*(threadgroup const float4 *)(part_acc + s * 512u + lane * 4u)) * ws;
                o1 += (*(threadgroup const float4 *)(part_acc + s * 512u + 128u + lane * 4u)) * ws;
                if (is_global) {
                    o2 += (*(threadgroup const float4 *)(part_acc + s * 512u + 256u + lane * 4u)) * ws;
                    o3 += (*(threadgroup const float4 *)(part_acc + s * 512u + 384u + lane * 4u)) * ws;
                }
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        *(threadgroup float4 *)(q_sram + lane * 4u)        = o0 * inv_l;
        *(threadgroup float4 *)(q_sram + 128u + lane * 4u) = o1 * inv_l;
        if (is_global) {
            *(threadgroup float4 *)(q_sram + 256u + lane * 4u) = o2 * inv_l;
            *(threadgroup float4 *)(q_sram + 384u + lane * 4u) = o3 * inv_l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = lid; d < hd; d += 256u) {
        uint gd = h * hd + d;
        norm_buf[gd] = q_sram[d] * q4_prescale_factor(gd & 31u);
    }
    uint n_sub = hd >> 4u;
    if (lid < n_sub) {
        uint blk_local = lid >> 1u;
        uint sub       = lid & 1u;
        uint b0 = blk_local * 32u + sub * 8u;
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) s += q_sram[b0 + j] + q_sram[b0 + 16u + j];
        norm_buf[d_q + h * n_sub + lid] = -8.0f * s;
    }
}

// Dedicated Register-Spill-Free SWA (head_dim = 256) Split-K=8 Cooperative 4-Head GQA Flash-Decoding!
kernel void k_dec_attn_gqa_split_swa(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device half        *kv_cache  [[buffer(2)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *work_buf        = (device float *)(scratch + OFF_WORK);

    const uint kv_h      = tgid >> 3u;
    const uint split_id  = tgid & 7u;
    const uint stripe    = split_id * 4u + sg_id;
    const uint h_base    = kv_h * 4u;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint pos       = ctrl->base_pos;
    const float eps      = ctrl->rms_eps;
    const bool is_shared = (ld.flags & FLAG_SHARED_KV) != 0u;

    ulong global_stride = ulong(ctrl->max_seq) * ulong(D_KV_GLOBAL);
    device half *swa_kv_base   = kv_cache + ulong(N_GLOBAL_KV * 2u) * global_stride;
    device half *k_cache_layer = swa_kv_base + (ulong(ld.kv_slot) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA));
    device half *v_cache_layer = swa_kv_base + (ulong(ld.kv_slot) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA));
    ulong wslot = ulong(pos & SWA_RING_MASK);

    threadgroup float q_sram[4 * 256];
    threadgroup float k_pos_sram[256];
    threadgroup float v_pos_sram[256];
    threadgroup float pm[4][4];
    threadgroup float pl[4][4];

    {
        uint qh = h_base + sg_id;
        device const float *qnw = (device const float *)(gguf_base + off_bytes(ld.attn_q_norm_off32));
        qk_norm_rope_head(work_buf + qh * 256u, qnw, ctrl, pos, false, eps, lane, q_sram + sg_id * 256u, nullptr);
    }
    if (!is_shared && split_id == 0u) {
        if (sg_id == 0u) {
            device const float *knw = (device const float *)(gguf_base + off_bytes(ld.attn_k_norm_off32));
            qk_norm_rope_head(work_buf + 4096u + kv_h * 256u, knw, ctrl, pos, false, eps, lane, k_pos_sram, k_cache_layer + wslot * ulong(D_KV_SWA) + kv_h * 256u);
        } else if (sg_id == 1u) {
            v_norm_head(work_buf + 5120u + kv_h * 256u, false, eps, lane, v_pos_sram, v_cache_layer + wslot * ulong(D_KV_SWA) + kv_h * 256u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 q00 = *(threadgroup const float4 *)(q_sram + 0u * 256u + lane * 4u);
    float4 q01 = *(threadgroup const float4 *)(q_sram + 0u * 256u + 128u + lane * 4u);
    float4 q10 = *(threadgroup const float4 *)(q_sram + 1u * 256u + lane * 4u);
    float4 q11 = *(threadgroup const float4 *)(q_sram + 1u * 256u + 128u + lane * 4u);
    float4 q20 = *(threadgroup const float4 *)(q_sram + 2u * 256u + lane * 4u);
    float4 q21 = *(threadgroup const float4 *)(q_sram + 2u * 256u + 128u + lane * 4u);
    float4 q30 = *(threadgroup const float4 *)(q_sram + 3u * 256u + lane * 4u);
    float4 q31 = *(threadgroup const float4 *)(q_sram + 3u * 256u + 128u + lane * 4u);

    float m0 = -1e30f, l0 = 0.0f; float4 a00 = 0.0f, a01 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f; float4 a10 = 0.0f, a11 = 0.0f;
    float m2 = -1e30f, l2 = 0.0f; float4 a20 = 0.0f, a21 = 0.0f;
    float m3 = -1e30f, l3 = 0.0f; float4 a30 = 0.0f, a31 = 0.0f;

    uint start_t = (pos >= SWA_WINDOW) ? (pos - (SWA_WINDOW - 1u)) : 0u;
    uint end_cache_t = is_shared ? (pos + 1u) : pos;

    for (uint t = start_t + stripe; t < end_cache_t; t += 32u) {
        ulong kv_base = ulong(t & SWA_RING_MASK) * ulong(D_KV_SWA) + kv_h * 256u;
        float4 k0 = float4(*(device const half4 *)(k_cache_layer + kv_base + lane * 4u));
        float4 k1 = float4(*(device const half4 *)(k_cache_layer + kv_base + 128u + lane * 4u));

        float sc0 = simd_sum(dot(q00, k0) + dot(q01, k1));
        float sc1 = simd_sum(dot(q10, k0) + dot(q11, k1));
        float sc2 = simd_sum(dot(q20, k0) + dot(q21, k1));
        float sc3 = simd_sum(dot(q30, k0) + dot(q31, k1));

        float4 v0 = float4(*(device const half4 *)(v_cache_layer + kv_base + lane * 4u));
        float4 v1 = float4(*(device const half4 *)(v_cache_layer + kv_base + 128u + lane * 4u));

        #define UPD_SWA(M, L, SC, A0, A1) { \
            float mn = max(M, SC); \
            float al = (L == 0.0f) ? 0.0f : fast::exp(M - mn); \
            float bt = fast::exp(SC - mn); \
            L  = L * al + bt; \
            A0 = A0 * al + bt * v0; A1 = A1 * al + bt * v1; \
            M  = mn; \
        }
        UPD_SWA(m0, l0, sc0, a00, a01)
        UPD_SWA(m1, l1, sc1, a10, a11)
        UPD_SWA(m2, l2, sc2, a20, a21)
        UPD_SWA(m3, l3, sc3, a30, a31)
        #undef UPD_SWA
    }

    if (!is_shared && split_id == 0u && sg_id == 0u) {
        float4 k0 = *(threadgroup const float4 *)(k_pos_sram + lane * 4u);
        float4 k1 = *(threadgroup const float4 *)(k_pos_sram + 128u + lane * 4u);
        float sc0 = simd_sum(dot(q00, k0) + dot(q01, k1));
        float sc1 = simd_sum(dot(q10, k0) + dot(q11, k1));
        float sc2 = simd_sum(dot(q20, k0) + dot(q21, k1));
        float sc3 = simd_sum(dot(q30, k0) + dot(q31, k1));
        float4 v0 = *(threadgroup const float4 *)(v_pos_sram + lane * 4u);
        float4 v1 = *(threadgroup const float4 *)(v_pos_sram + 128u + lane * 4u);
        #define UPD_SWA(M, L, SC, A0, A1) { \
            float mn = max(M, SC); \
            float al = (L == 0.0f) ? 0.0f : fast::exp(M - mn); \
            float bt = fast::exp(SC - mn); \
            L  = L * al + bt; \
            A0 = A0 * al + bt * v0; A1 = A1 * al + bt * v1; \
            M  = mn; \
        }
        UPD_SWA(m0, l0, sc0, a00, a01)
        UPD_SWA(m1, l1, sc1, a10, a11)
        UPD_SWA(m2, l2, sc2, a20, a21)
        UPD_SWA(m3, l3, sc3, a30, a31)
        #undef UPD_SWA
    }

    if (lane == 0u) {
        pm[0][sg_id] = m0; pl[0][sg_id] = l0;
        pm[1][sg_id] = m1; pl[1][sg_id] = l1;
        pm[2][sg_id] = m2; pl[2][sg_id] = l2;
        pm[3][sg_id] = m3; pl[3][sg_id] = l3;
    }

    device float  *split_ml  = work_buf + 6144u;
    device float4 *split_acc = (device float4 *)(work_buf + 6272u);

    float4 ha0[4] = { a00, a10, a20, a30 };
    float4 ha1[4] = { a01, a11, a21, a31 };

    for (uint hh = 0u; hh < 4u; ++hh) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup float4 *)(q_sram + sg_id * 256u + lane * 4u)        = ha0[hh];
        *(threadgroup float4 *)(q_sram + sg_id * 256u + 128u + lane * 4u) = ha1[hh];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float m_all = -1e30f;
            for (uint s = 0u; s < 4u; ++s) {
                if (pl[hh][s] > 0.0f) m_all = max(m_all, pm[hh][s]);
            }
            float l_all = 0.0f;
            float4 o0 = 0.0f, o1 = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                float ls = pl[hh][s];
                if (ls > 0.0f) {
                    float ws = fast::exp(pm[hh][s] - m_all);
                    l_all += ls * ws;
                    o0 += (*(threadgroup const float4 *)(q_sram + s * 256u + lane * 4u)) * ws;
                    o1 += (*(threadgroup const float4 *)(q_sram + s * 256u + 128u + lane * 4u)) * ws;
                }
            }
            uint idx = (h_base + hh) * 8u + split_id;
            if (lane == 0u) {
                split_ml[idx * 2u + 0u] = m_all;
                split_ml[idx * 2u + 1u] = l_all;
            }
            split_acc[idx * 128u + 0u  + lane] = o0;
            split_acc[idx * 128u + 32u + lane] = o1;
        }
    }
}

// 2-Stage Split-K=8 Cooperative 4-Head GQA Flash-Decoding for Global d=512 (half4 Q keeps live regs <= 96 -> 0 spills!)
kernel void k_dec_attn_gqa_split(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device half        *kv_cache  [[buffer(2)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *work_buf        = (device float *)(scratch + OFF_WORK);

    const uint kv_h      = tgid >> 3u;
    const uint split_id  = tgid & 7u;
    const uint stripe    = split_id * 4u + sg_id;
    const uint h_base    = kv_h * 4u;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint pos       = ctrl->base_pos;
    const float eps      = ctrl->rms_eps;
    const bool is_shared = (ld.flags & FLAG_SHARED_KV) != 0u;

    ulong global_stride = ulong(ctrl->max_seq) * ulong(D_KV_GLOBAL);
    device half *k_cache_layer = kv_cache + (ulong(ld.kv_slot) * 2ul + 0ul) * global_stride;
    device half *v_cache_layer = kv_cache + (ulong(ld.kv_slot) * 2ul + 1ul) * global_stride;
    ulong wslot = ulong(pos);

    threadgroup float q_sram[4 * 512];
    threadgroup float k_pos_sram[512];
    threadgroup float v_pos_sram[512];
    threadgroup float pm[4][4];
    threadgroup float pl[4][4];

    {
        uint qh = h_base + sg_id;
        device const float *qnw = (device const float *)(gguf_base + off_bytes(ld.attn_q_norm_off32));
        qk_norm_rope_head(work_buf + qh * 512u, qnw, ctrl, pos, true, eps, lane, q_sram + sg_id * 512u, nullptr);
    }
    if (!is_shared && split_id == 0u) {
        if (sg_id == 0u) {
            device const float *knw = (device const float *)(gguf_base + off_bytes(ld.attn_k_norm_off32));
            qk_norm_rope_head(work_buf + 4096u + kv_h * 512u, knw, ctrl, pos, true, eps, lane, k_pos_sram, k_cache_layer + wslot * ulong(D_KV_GLOBAL) + kv_h * 512u);
        } else if (sg_id == 1u) {
            v_norm_head(work_buf + 5120u + kv_h * 512u, true, eps, lane, v_pos_sram, v_cache_layer + wslot * ulong(D_KV_GLOBAL) + kv_h * 512u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    half4 q00 = half4(*(threadgroup const float4 *)(q_sram + 0u * 512u + lane * 4u));
    half4 q01 = half4(*(threadgroup const float4 *)(q_sram + 0u * 512u + 128u + lane * 4u));
    half4 q02 = half4(*(threadgroup const float4 *)(q_sram + 0u * 512u + 256u + lane * 4u));
    half4 q03 = half4(*(threadgroup const float4 *)(q_sram + 0u * 512u + 384u + lane * 4u));

    half4 q10 = half4(*(threadgroup const float4 *)(q_sram + 1u * 512u + lane * 4u));
    half4 q11 = half4(*(threadgroup const float4 *)(q_sram + 1u * 512u + 128u + lane * 4u));
    half4 q12 = half4(*(threadgroup const float4 *)(q_sram + 1u * 512u + 256u + lane * 4u));
    half4 q13 = half4(*(threadgroup const float4 *)(q_sram + 1u * 512u + 384u + lane * 4u));

    half4 q20 = half4(*(threadgroup const float4 *)(q_sram + 2u * 512u + lane * 4u));
    half4 q21 = half4(*(threadgroup const float4 *)(q_sram + 2u * 512u + 128u + lane * 4u));
    half4 q22 = half4(*(threadgroup const float4 *)(q_sram + 2u * 512u + 256u + lane * 4u));
    half4 q23 = half4(*(threadgroup const float4 *)(q_sram + 2u * 512u + 384u + lane * 4u));

    half4 q30 = half4(*(threadgroup const float4 *)(q_sram + 3u * 512u + lane * 4u));
    half4 q31 = half4(*(threadgroup const float4 *)(q_sram + 3u * 512u + 128u + lane * 4u));
    half4 q32 = half4(*(threadgroup const float4 *)(q_sram + 3u * 512u + 256u + lane * 4u));
    half4 q33 = half4(*(threadgroup const float4 *)(q_sram + 3u * 512u + 384u + lane * 4u));

    float m0 = -1e30f, l0 = 0.0f; float4 a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f; float4 a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float m2 = -1e30f, l2 = 0.0f; float4 a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float m3 = -1e30f, l3 = 0.0f; float4 a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    uint end_cache_t = is_shared ? (pos + 1u) : pos;

    for (uint t = stripe; t < end_cache_t; t += 32u) {
        ulong kv_base = ulong(t) * ulong(D_KV_GLOBAL) + kv_h * 512u;
        float4 k0 = float4(*(device const half4 *)(k_cache_layer + kv_base + lane * 4u));
        float4 k1 = float4(*(device const half4 *)(k_cache_layer + kv_base + 128u + lane * 4u));
        float4 k2 = float4(*(device const half4 *)(k_cache_layer + kv_base + 256u + lane * 4u));
        float4 k3 = float4(*(device const half4 *)(k_cache_layer + kv_base + 384u + lane * 4u));

        float sc0 = simd_sum(dot(float4(q00), k0) + dot(float4(q01), k1) + dot(float4(q02), k2) + dot(float4(q03), k3));
        float sc1 = simd_sum(dot(float4(q10), k0) + dot(float4(q11), k1) + dot(float4(q12), k2) + dot(float4(q13), k3));
        float sc2 = simd_sum(dot(float4(q20), k0) + dot(float4(q21), k1) + dot(float4(q22), k2) + dot(float4(q23), k3));
        float sc3 = simd_sum(dot(float4(q30), k0) + dot(float4(q31), k1) + dot(float4(q32), k2) + dot(float4(q33), k3));

        float4 v0 = float4(*(device const half4 *)(v_cache_layer + kv_base + lane * 4u));
        float4 v1 = float4(*(device const half4 *)(v_cache_layer + kv_base + 128u + lane * 4u));
        float4 v2 = float4(*(device const half4 *)(v_cache_layer + kv_base + 256u + lane * 4u));
        float4 v3 = float4(*(device const half4 *)(v_cache_layer + kv_base + 384u + lane * 4u));

        #define UPD_H(M, L, SC, A0, A1, A2, A3) { \
            float mn = max(M, SC); \
            float al = (L == 0.0f) ? 0.0f : fast::exp(M - mn); \
            float bt = fast::exp(SC - mn); \
            L  = L * al + bt; \
            A0 = A0 * al + bt * v0; A1 = A1 * al + bt * v1; \
            A2 = A2 * al + bt * v2; A3 = A3 * al + bt * v3; \
            M  = mn; \
        }
        UPD_H(m0, l0, sc0, a00, a01, a02, a03)
        UPD_H(m1, l1, sc1, a10, a11, a12, a13)
        UPD_H(m2, l2, sc2, a20, a21, a22, a23)
        UPD_H(m3, l3, sc3, a30, a31, a32, a33)
        #undef UPD_H
    }

    if (!is_shared && split_id == 0u && sg_id == 0u) {
        float4 k0 = *(threadgroup const float4 *)(k_pos_sram + lane * 4u);
        float4 k1 = *(threadgroup const float4 *)(k_pos_sram + 128u + lane * 4u);
        float4 k2 = *(threadgroup const float4 *)(k_pos_sram + 256u + lane * 4u);
        float4 k3 = *(threadgroup const float4 *)(k_pos_sram + 384u + lane * 4u);

        float sc0 = simd_sum(dot(float4(q00), k0) + dot(float4(q01), k1) + dot(float4(q02), k2) + dot(float4(q03), k3));
        float sc1 = simd_sum(dot(float4(q10), k0) + dot(float4(q11), k1) + dot(float4(q12), k2) + dot(float4(q13), k3));
        float sc2 = simd_sum(dot(float4(q20), k0) + dot(float4(q21), k1) + dot(float4(q22), k2) + dot(float4(q23), k3));
        float sc3 = simd_sum(dot(float4(q30), k0) + dot(float4(q31), k1) + dot(float4(q32), k2) + dot(float4(q33), k3));

        float4 v0 = *(threadgroup const float4 *)(v_pos_sram + lane * 4u);
        float4 v1 = *(threadgroup const float4 *)(v_pos_sram + 128u + lane * 4u);
        float4 v2 = *(threadgroup const float4 *)(v_pos_sram + 256u + lane * 4u);
        float4 v3 = *(threadgroup const float4 *)(v_pos_sram + 384u + lane * 4u);

        #define UPD_H(M, L, SC, A0, A1, A2, A3) { \
            float mn = max(M, SC); \
            float al = (L == 0.0f) ? 0.0f : fast::exp(M - mn); \
            float bt = fast::exp(SC - mn); \
            L  = L * al + bt; \
            A0 = A0 * al + bt * v0; A1 = A1 * al + bt * v1; \
            A2 = A2 * al + bt * v2; A3 = A3 * al + bt * v3; \
            M  = mn; \
        }
        UPD_H(m0, l0, sc0, a00, a01, a02, a03)
        UPD_H(m1, l1, sc1, a10, a11, a12, a13)
        UPD_H(m2, l2, sc2, a20, a21, a22, a23)
        UPD_H(m3, l3, sc3, a30, a31, a32, a33)
        #undef UPD_H
    }

    if (lane == 0u) {
        pm[0][sg_id] = m0; pl[0][sg_id] = l0;
        pm[1][sg_id] = m1; pl[1][sg_id] = l1;
        pm[2][sg_id] = m2; pl[2][sg_id] = l2;
        pm[3][sg_id] = m3; pl[3][sg_id] = l3;
    }

    device float  *split_ml  = work_buf + 6144u;
    device float4 *split_acc = (device float4 *)(work_buf + 6272u);

    float4 ha0[4] = { a00, a10, a20, a30 };
    float4 ha1[4] = { a01, a11, a21, a31 };
    float4 ha2[4] = { a02, a12, a22, a32 };
    float4 ha3[4] = { a03, a13, a23, a33 };

    for (uint hh = 0u; hh < 4u; ++hh) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup float4 *)(q_sram + sg_id * 512u + lane * 4u)        = ha0[hh];
        *(threadgroup float4 *)(q_sram + sg_id * 512u + 128u + lane * 4u) = ha1[hh];
        *(threadgroup float4 *)(q_sram + sg_id * 512u + 256u + lane * 4u) = ha2[hh];
        *(threadgroup float4 *)(q_sram + sg_id * 512u + 384u + lane * 4u) = ha3[hh];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float m_all = -1e30f;
            for (uint s = 0u; s < 4u; ++s) {
                if (pl[hh][s] > 0.0f) m_all = max(m_all, pm[hh][s]);
            }
            float l_all = 0.0f;
            float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                float ls = pl[hh][s];
                if (ls > 0.0f) {
                    float ws = fast::exp(pm[hh][s] - m_all);
                    l_all += ls * ws;
                    o0 += (*(threadgroup const float4 *)(q_sram + s * 512u + lane * 4u)) * ws;
                    o1 += (*(threadgroup const float4 *)(q_sram + s * 512u + 128u + lane * 4u)) * ws;
                    o2 += (*(threadgroup const float4 *)(q_sram + s * 512u + 256u + lane * 4u)) * ws;
                    o3 += (*(threadgroup const float4 *)(q_sram + s * 512u + 384u + lane * 4u)) * ws;
                }
            }
            uint idx = (h_base + hh) * 8u + split_id;
            if (lane == 0u) {
                split_ml[idx * 2u + 0u] = m_all;
                split_ml[idx * 2u + 1u] = l_all;
            }
            split_acc[idx * 128u + 0u  + lane] = o0;
            split_acc[idx * 128u + 32u + lane] = o1;
            split_acc[idx * 128u + 64u + lane] = o2;
            split_acc[idx * 128u + 96u + lane] = o3;
        }
    }
}

kernel void k_dec_attn_gqa_reduce(
    device uchar      *scratch [[buffer(1)]],
    device const uint *il_ptr  [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *norm_buf        = (device float *)(scratch + OFF_NORM);
    device const float *work_buf  = (device const float *)(scratch + OFF_WORK);
    device const float *split_ml  = work_buf + 6144u;
    device const float4 *split_acc = (device const float4 *)(work_buf + 6272u);

    const uint il = *il_ptr;
    const bool is_global = (ctrl->layers[il].flags & FLAG_GLOBAL) != 0u;
    const uint hd  = is_global ? HEAD_DIM_GLOBAL : HEAD_DIM_SWA;
    const uint d_q = is_global ? D_Q_GLOBAL : D_Q_SWA;

    uint qh = tgid;
    threadgroup float hs[512];

    float m_all = -1e30f;
    for (uint sp = 0u; sp < 8u; ++sp) {
        uint idx = qh * 8u + sp;
        if (split_ml[idx * 2u + 1u] > 0.0f) m_all = max(m_all, split_ml[idx * 2u + 0u]);
    }
    float l_all = 0.0f;
    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint sp = 0u; sp < 8u; ++sp) {
        uint idx = qh * 8u + sp;
        float ls = split_ml[idx * 2u + 1u];
        if (ls > 0.0f) {
            float ws = fast::exp(split_ml[idx * 2u + 0u] - m_all);
            l_all += ls * ws;
            o0 += split_acc[idx * 128u + 0u  + lane] * ws;
            o1 += split_acc[idx * 128u + 32u + lane] * ws;
            if (is_global) {
                o2 += split_acc[idx * 128u + 64u + lane] * ws;
                o3 += split_acc[idx * 128u + 96u + lane] * ws;
            }
        }
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    *(threadgroup float4 *)(hs + lane * 4u)        = o0 * inv_l;
    *(threadgroup float4 *)(hs + 128u + lane * 4u) = o1 * inv_l;
    if (is_global) {
        *(threadgroup float4 *)(hs + 256u + lane * 4u) = o2 * inv_l;
        *(threadgroup float4 *)(hs + 384u + lane * 4u) = o3 * inv_l;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = lane; d < hd; d += 32u) {
        uint gd = qh * hd + d;
        norm_buf[gd] = hs[d] * q4_prescale_factor(gd & 31u);
    }
    uint n_sub = hd >> 4u;
    if (lane < n_sub) {
        uint blk_local = lane >> 1u;
        uint sub       = lane & 1u;
        uint b0 = blk_local * 32u + sub * 8u;
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) s += hs[b0 + j] + hs[b0 + 16u + j];
        norm_buf[d_q + qh * n_sub + lane] = -8.0f * s;
    }
}

kernel void k_dec_attn_out(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const float *norm_buf  = (device const float *)(scratch + OFF_NORM);
    device float *work_buf        = (device float *)(scratch + OFF_WORK);

    uint r = (tgid * 2u + uint(sg_id)) * 4u;
    if (r >= D_MODEL) return;
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    bool is_global = (ld.flags & FLAG_GLOBAL) != 0u;

    float4 v;
    if (!is_global) {
        device const BlockQ4_0 *wo = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.attn_out_off32)) + ulong(r) * 64ul;
        v = q4_mv_4rows<64u>(wo, norm_buf, norm_buf + D_Q_SWA, lane);
    } else {
        device const BlockQ4_0 *wo = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.attn_out_off32)) + ulong(r) * 128ul;
        v = q4_mv_4rows<128u>(wo, norm_buf, norm_buf + D_Q_GLOBAL, lane);
    }
    if (lane == 0u) {
        *(device float4 *)(work_buf + r) = v;
    }
}

kernel void k_dec_post_attn_prenorm(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *res_a           = (device float *)(scratch + OFF_RES);
    device float *norm_buf        = (device float *)(scratch + OFF_NORM);
    device const float *work_buf  = (device const float *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float *pw = (device const float *)(gguf_base + off_bytes(ld.post_attn_norm_off32));
    device const float *fw = (device const float *)(gguf_base + off_bytes(ld.ffn_norm_off32));
    float eps = ctrl->rms_eps;

    threadgroup float red[10];

    uint base = lid * 8u;
    float4 w0 = *(device const float4 *)(work_buf + base + 0u);
    float4 w1 = *(device const float4 *)(work_buf + base + 4u);
    float sq1 = simd_sum(dot(w0, w0) + dot(w1, w1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 r0  = *(device const float4 *)(res_a + base + 0u);
    float4 r1  = *(device const float4 *)(res_a + base + 4u);
    float4 pw0 = *(device const float4 *)(pw + base + 0u);
    float4 pw1 = *(device const float4 *)(pw + base + 4u);
    float4 xn0 = r0 + w0 * inv1 * pw0;
    float4 xn1 = r1 + w1 * inv1 * pw1;
    *(device float4 *)(res_a + base + 0u) = xn0;
    *(device float4 *)(res_a + base + 4u) = xn1;

    float sq2 = simd_sum(dot(xn0, xn0) + dot(xn1, xn1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = red[0];

    float4 fw0 = *(device const float4 *)(fw + base + 0u);
    float4 fw1 = *(device const float4 *)(fw + base + 4u);
    write_prescaled_reg8_2560(xn0 * inv2 * fw0, xn1 * inv2 * fw1, norm_buf, lid);
}

kernel void k_dec_geglu_gate_up(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const float *norm_buf  = (device const float *)(scratch + OFF_NORM);
    device half *hb_half          = (device half *)(scratch + OFF_WORK);

    uint r = (tgid * 2u + uint(sg_id)) * 4u;
    if (r >= D_FFN) return;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const BlockQ4_0 *wg_base = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.ffn_gate_off32)) + ulong(r) * 80ul;
    device const BlockQ4_0 *wu_base = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.ffn_up_off32))   + ulong(r) * 80ul;

    const uint ix  = uint(lane) >> 1u;
    const uint sub = uint(lane) & 1u;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    device const float *x_pre  = norm_buf;
    device const float *x_bsum = norm_buf + D_MODEL;

    for (uint ib = ix; ib < 80u; ib += 16u) {
        device const float *yb = x_pre + ib * 32u + sub * 8u;
        float4 yl0 = *(device const float4 *)(yb + 0u);
        float4 yl1 = *(device const float4 *)(yb + 4u);
        float4 yh0 = *(device const float4 *)(yb + 16u);
        float4 yh1 = *(device const float4 *)(yb + 20u);
        float bsum = x_bsum[ib * 2u + sub];

        #define GE_DOT(WP, SUMF) { \
            device const BlockQ4_0 &blk = WP[ib]; \
            ushort4 q = *(device const packed_ushort4 *)(&blk.qs[4u * sub]); \
            float acc = bsum \
                + yl0.x * float(q.x & 0x000Fu) + yl0.y * float(q.x & 0x0F00u) \
                + yl0.z * float(q.y & 0x000Fu) + yl0.w * float(q.y & 0x0F00u) \
                + yl1.x * float(q.z & 0x000Fu) + yl1.y * float(q.z & 0x0F00u) \
                + yl1.z * float(q.w & 0x000Fu) + yl1.w * float(q.w & 0x0F00u) \
                + yh0.x * float(q.x & 0x00F0u) + yh0.y * float(q.x & 0xF000u) \
                + yh0.z * float(q.y & 0x00F0u) + yh0.w * float(q.y & 0xF000u) \
                + yh1.x * float(q.z & 0x00F0u) + yh1.y * float(q.z & 0xF000u) \
                + yh1.z * float(q.w & 0x00F0u) + yh1.w * float(q.w & 0xF000u); \
            SUMF += float(blk.d) * acc; \
        }
        GE_DOT((wg_base + 0ul * 80ul), g0) GE_DOT((wg_base + 1ul * 80ul), g1)
        GE_DOT((wg_base + 2ul * 80ul), g2) GE_DOT((wg_base + 3ul * 80ul), g3)
        GE_DOT((wu_base + 0ul * 80ul), u0) GE_DOT((wu_base + 1ul * 80ul), u1)
        GE_DOT((wu_base + 2ul * 80ul), u2) GE_DOT((wu_base + 3ul * 80ul), u3)
        #undef GE_DOT
    }
    float4 gv = float4(simd_sum(g0), simd_sum(g1), simd_sum(g2), simd_sum(g3));
    float4 uv = float4(simd_sum(u0), simd_sum(u1), simd_sum(u2), simd_sum(u3));
    if (lane == 0u) {
        *(device half4 *)(hb_half + r) = half4(
            gelu_tanh(gv.x) * uv.x, gelu_tanh(gv.y) * uv.y,
            gelu_tanh(gv.z) * uv.z, gelu_tanh(gv.w) * uv.w
        );
    }
}

kernel void k_dec_ffn_down(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *norm_buf        = (device float *)(scratch + OFF_NORM);
    device const half *hb_half    = (device const half *)(scratch + OFF_WORK);

    uint r = (tgid * 2u + uint(sg_id)) * 8u;
    if (r >= D_MODEL) return;

    const uint il = *il_ptr;
    device const BlockQ4_0 *wd = (device const BlockQ4_0 *)(gguf_base + off_bytes(ctrl->layers[il].ffn_down_off32)) + ulong(r) * 320ul;
    device const BlockQ4_0 *w0 = wd + 0ul * 320ul, *w1 = wd + 1ul * 320ul;
    device const BlockQ4_0 *w2 = wd + 2ul * 320ul, *w3 = wd + 3ul * 320ul;
    device const BlockQ4_0 *w4 = wd + 4ul * 320ul, *w5 = wd + 5ul * 320ul;
    device const BlockQ4_0 *w6 = wd + 6ul * 320ul, *w7 = wd + 7ul * 320ul;

    const uint ix  = uint(lane) >> 1u;
    const uint sub = uint(lane) & 1u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    for (uint ib = ix; ib < 320u; ib += 16u) {
        device const half *hb_p = hb_half + ib * 32u + sub * 8u;
        float4 rl0 = float4(*(device const half4 *)(hb_p + 0u));
        float4 rl1 = float4(*(device const half4 *)(hb_p + 4u));
        float4 rh0 = float4(*(device const half4 *)(hb_p + 16u));
        float4 rh1 = float4(*(device const half4 *)(hb_p + 20u));

        float bsum = -8.0f * (
            (rl0.x + rl0.y + rl0.z + rl0.w) + (rl1.x + rl1.y + rl1.z + rl1.w) +
            (rh0.x + rh0.y + rh0.z + rh0.w) + (rh1.x + rh1.y + rh1.z + rh1.w)
        );
        float4 yl0 = float4(rl0.x, rl0.y * (1.0f / 256.0f), rl0.z, rl0.w * (1.0f / 256.0f));
        float4 yl1 = float4(rl1.x, rl1.y * (1.0f / 256.0f), rl1.z, rl1.w * (1.0f / 256.0f));
        float4 yh0 = float4(rh0.x * (1.0f / 16.0f), rh0.y * (1.0f / 4096.0f), rh0.z * (1.0f / 16.0f), rh0.w * (1.0f / 4096.0f));
        float4 yh1 = float4(rh1.x * (1.0f / 16.0f), rh1.y * (1.0f / 4096.0f), rh1.z * (1.0f / 16.0f), rh1.w * (1.0f / 4096.0f));

        #define DOWN8_DOT(WP, SUMF) { \
            device const BlockQ4_0 &blk = WP[ib]; \
            ushort4 q = *(device const packed_ushort4 *)(&blk.qs[4u * sub]); \
            float acc = bsum \
                + yl0.x * float(q.x & 0x000Fu) + yl0.y * float(q.x & 0x0F00u) \
                + yl0.z * float(q.y & 0x000Fu) + yl0.w * float(q.y & 0x0F00u) \
                + yl1.x * float(q.z & 0x000Fu) + yl1.y * float(q.z & 0x0F00u) \
                + yl1.z * float(q.w & 0x000Fu) + yl1.w * float(q.w & 0x0F00u) \
                + yh0.x * float(q.x & 0x00F0u) + yh0.y * float(q.x & 0xF000u) \
                + yh0.z * float(q.y & 0x00F0u) + yh0.w * float(q.y & 0xF000u) \
                + yh1.x * float(q.z & 0x00F0u) + yh1.y * float(q.z & 0xF000u) \
                + yh1.z * float(q.w & 0x00F0u) + yh1.w * float(q.w & 0xF000u); \
            SUMF += float(blk.d) * acc; \
        }
        DOWN8_DOT(w0, s0) DOWN8_DOT(w1, s1) DOWN8_DOT(w2, s2) DOWN8_DOT(w3, s3)
        DOWN8_DOT(w4, s4) DOWN8_DOT(w5, s5) DOWN8_DOT(w6, s6) DOWN8_DOT(w7, s7)
        #undef DOWN8_DOT
    }
    float4 lo = float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
    float4 hi = float4(simd_sum(s4), simd_sum(s5), simd_sum(s6), simd_sum(s7));
    if (lane == 0u) {
        *(device float4 *)(norm_buf + r + 0u) = lo;
        *(device float4 *)(norm_buf + r + 4u) = hi;
    }
}

kernel void k_dec_post_ffn_prescale(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *res_a           = (device float *)(scratch + OFF_RES);
    device float *norm_buf        = (device float *)(scratch + OFF_NORM);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float *pfw = (device const float *)(gguf_base + off_bytes(ld.post_ffn_norm_off32));
    float eps = ctrl->rms_eps;

    threadgroup float red[10];

    uint base = lid * 8u;
    float4 f0 = *(device const float4 *)(norm_buf + base + 0u);
    float4 f1 = *(device const float4 *)(norm_buf + base + 4u);
    float sq1 = simd_sum(dot(f0, f0) + dot(f1, f1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 r0   = *(device const float4 *)(res_a + base + 0u);
    float4 r1   = *(device const float4 *)(res_a + base + 4u);
    float4 pfw0 = *(device const float4 *)(pfw + base + 0u);
    float4 pfw1 = *(device const float4 *)(pfw + base + 4u);
    float4 xn0  = r0 + f0 * inv1 * pfw0;
    float4 xn1  = r1 + f1 * inv1 * pfw1;
    *(device float4 *)(res_a + base + 0u) = xn0;
    *(device float4 *)(res_a + base + 4u) = xn1;
    write_prescaled_reg8_2560(xn0, xn1, norm_buf, lid);
}

// High-occupancy PLE inp_gate (64 TGs x 64 threads = 128 simdgroups x 2 rows = 256 rows -> saturates all 20 GPU cores!)
kernel void k_dec_ple_gate(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const float *norm_buf  = (device const float *)(scratch + OFF_NORM);
    device const half  *ple_all   = (device const half  *)(scratch + OFF_DEC_PLE);
    device float *pg_buf          = (device float *)(scratch + OFF_WORK) + 4096u;

    uint r = (tgid * 2u + uint(sg_id)) * 2u;
    if (r >= D_PLE) return;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const BlockQ4_0 *w0 = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.inp_gate_off32)) + ulong(r + 0u) * 80ul;
    device const BlockQ4_0 *w1 = w0 + 80ul;

    const uint ix  = uint(lane) >> 1u;
    const uint sub = uint(lane) & 1u;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint ib = ix; ib < 80u; ib += 16u) {
        device const float *yb = norm_buf + ib * 32u + sub * 8u;
        float4 yl0 = *(device const float4 *)(yb + 0u);
        float4 yl1 = *(device const float4 *)(yb + 4u);
        float4 yh0 = *(device const float4 *)(yb + 16u);
        float4 yh1 = *(device const float4 *)(yb + 20u);
        float bsum = norm_buf[D_MODEL + ib * 2u + sub];
        #define PG_DOT(WP, SUMF) { \
            device const BlockQ4_0 &blk = WP[ib]; \
            ushort4 q = *(device const packed_ushort4 *)(&blk.qs[4u * sub]); \
            float acc = bsum \
                + yl0.x * float(q.x & 0x000Fu) + yl0.y * float(q.x & 0x0F00u) \
                + yl0.z * float(q.y & 0x000Fu) + yl0.w * float(q.y & 0x0F00u) \
                + yl1.x * float(q.z & 0x000Fu) + yl1.y * float(q.z & 0x0F00u) \
                + yl1.z * float(q.w & 0x000Fu) + yl1.w * float(q.w & 0x0F00u) \
                + yh0.x * float(q.x & 0x00F0u) + yh0.y * float(q.x & 0xF000u) \
                + yh0.z * float(q.y & 0x00F0u) + yh0.w * float(q.y & 0xF000u) \
                + yh1.x * float(q.z & 0x00F0u) + yh1.y * float(q.z & 0xF000u) \
                + yh1.z * float(q.w & 0x00F0u) + yh1.w * float(q.w & 0xF000u); \
            SUMF += float(blk.d) * acc; \
        }
        PG_DOT(w0, s0) PG_DOT(w1, s1)
        #undef PG_DOT
    }
    float v0 = simd_sum(s0), v1 = simd_sum(s1);
    if (lane == 0u) {
        float2 p = float2(*(device const half2 *)(ple_all + il * 256u + r));
        *(device float2 *)(pg_buf + r) = float2(gelu_tanh(v0) * p.x, gelu_tanh(v1) * p.y);
    }
}

kernel void k_dec_ple_proj(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const float *pg_raw    = (device const float *)(scratch + OFF_WORK) + 4096u;
    device float *work_buf        = (device float *)(scratch + OFF_WORK);

    uint r = (tgid * 2u + uint(sg_id)) * 8u;
    if (r >= D_MODEL) return;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const BlockQ4_0 *wp = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.proj_off32)) + ulong(r) * 8ul;

    const uint ib = uint(lane) >> 2u;
    const uint q4 = uint(lane) & 3u;
    float4 xl = *(device const float4 *)(pg_raw + ib * 32u + q4 * 4u);
    float4 xh = *(device const float4 *)(pg_raw + ib * 32u + 16u + q4 * 4u);
    float bsum = -8.0f * (xl.x + xl.y + xl.z + xl.w + xh.x + xh.y + xh.z + xh.w);
    float4 yl = float4(xl.x, xl.y * (1.0f / 256.0f), xl.z, xl.w * (1.0f / 256.0f));
    float4 yh = float4(xh.x * (1.0f / 16.0f), xh.y * (1.0f / 4096.0f), xh.z * (1.0f / 16.0f), xh.w * (1.0f / 4096.0f));

    float s[8];
    #pragma clang loop unroll(full)
    for (uint rr = 0u; rr < 8u; ++rr) {
        device const BlockQ4_0 &blk = wp[ulong(rr) * 8ul + ib];
        ushort2 q = *(device const packed_ushort2 *)(&blk.qs[q4 * 2u]);
        float acc = bsum
            + yl.x * float(q.x & 0x000Fu) + yl.y * float(q.x & 0x0F00u)
            + yl.z * float(q.y & 0x000Fu) + yl.w * float(q.y & 0x0F00u)
            + yh.x * float(q.x & 0x00F0u) + yh.y * float(q.x & 0xF000u)
            + yh.z * float(q.y & 0x00F0u) + yh.w * float(q.y & 0xF000u);
        s[rr] = simd_sum(float(blk.d) * acc);
    }
    if (lane == 0u) {
        *(device float4 *)(work_buf + r + 0u) = float4(s[0], s[1], s[2], s[3]);
        *(device float4 *)(work_buf + r + 4u) = float4(s[4], s[5], s[6], s[7]);
    }
}

kernel void k_dec_post_ple_prenorm(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *res_a           = (device float *)(scratch + OFF_RES);
    device float *norm_buf        = (device float *)(scratch + OFF_NORM);
    device const float *work_buf  = (device const float *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    uint next_off32 = (il + 1u < N_LAYERS) ? ctrl->layers[il + 1u].attn_norm_off32 : ctrl->out_norm_off32;
    device const float *pnw = (device const float *)(gguf_base + off_bytes(ld.post_norm_off32));
    device const float *nxw = (device const float *)(gguf_base + off_bytes(next_off32));
    float eps = ctrl->rms_eps;
    float lscale = ld.layer_scale;

    threadgroup float red[10];

    uint base = lid * 8u;
    float4 p0 = *(device const float4 *)(work_buf + base + 0u);
    float4 p1 = *(device const float4 *)(work_buf + base + 4u);
    float sq1 = simd_sum(dot(p0, p0) + dot(p1, p1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 r0   = *(device const float4 *)(res_a + base + 0u);
    float4 r1   = *(device const float4 *)(res_a + base + 4u);
    float4 pnw0 = *(device const float4 *)(pnw + base + 0u);
    float4 pnw1 = *(device const float4 *)(pnw + base + 4u);
    float4 xn0  = (r0 + p0 * inv1 * pnw0) * lscale;
    float4 xn1  = (r1 + p1 * inv1 * pnw1) * lscale;
    *(device float4 *)(res_a + base + 0u) = xn0;
    *(device float4 *)(res_a + base + 4u) = xn1;

    float sq2 = simd_sum(dot(xn0, xn0) + dot(xn1, xn1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = red[0];

    float4 nxw0 = *(device const float4 *)(nxw + base + 0u);
    float4 nxw1 = *(device const float4 *)(nxw + base + 4u);
    float4 y0   = xn0 * inv2 * nxw0;
    float4 y1   = xn1 * inv2 * nxw1;

    if (il + 1u < N_LAYERS) {
        write_prescaled_reg8_2560(y0, y1, norm_buf, lid);
    } else {
        device half *sx_h = (device half *)(scratch + OFF_LM_SXH);
        *(device half4 *)(sx_h + base + 0u) = half4(y0);
        *(device half4 *)(sx_h + base + 4u) = half4(y1);
    }
}

// Exact min-heap insertion for Top-K (K <= 64) in threadgroup SRAM (at most log2(64) = 6 steps, NaN-safe!)
inline void topk_heap_push(
    threadgroup TopKPair *heap,
    uint K,
    float val,
    uint id,
    thread float &kth_val
) {
    if (!(val > kth_val)) return;
    uint cur = 0u;
    while (true) {
        uint left = (cur << 1u) + 1u;
        if (left >= K) break;
        uint right = left + 1u;
        uint sm = (right < K && heap[right].val < heap[left].val) ? right : left;
        if (val <= heap[sm].val) break;
        heap[cur] = heap[sm];
        cur = sm;
    }
    heap[cur] = { val, id };
    kth_val = heap[0].val;
}

// 1024-SIMDgroup (256 TGs x 128 thr) L1/SRAM-Cached Q6_K LM-Head with Zero-Shadowing Exact Top-K!
// - Greedy (temp <= 1e-6 || top_k <= 1): fast 1-winner/TG path (256 candidates, 0% overhead).
// - Sampling (temp > 1e-6 && top_k > 1): exact per-SG -> per-TG min-heap emits ALL K <= 64 winners/TG
//   (256 * K * 8 B <= 128 KiB, fits inside existing 148 KiB OFF_WORK with 0 extra bytes overhead!).
kernel void k_dec_q6k_lmhead(
    device const uchar    *gguf_base [[buffer(0)]],
    device uchar          *scratch   [[buffer(1)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *sx_h       = (device const half *)(scratch + OFF_LM_SXH);
    device TopKPair *cand_buf     = (device TopKPair *)(scratch + OFF_WORK);

    threadgroup half     sx_sram[D_MODEL];
    threadgroup TopKPair sg_topk[4][64];

    // 128 threads/TG cooperatively load 2560 halfs = 20 halfs/thread (5 half4 loads) into SRAM!
    for (uint i = lid * 4u; i < D_MODEL; i += 512u) {
        *(threadgroup half4 *)(sx_sram + i) = *(device const half4 *)(sx_h + i);
    }

    const uint K = (ctrl->temp > 1e-6f && ctrl->top_k > 1u) ? min(ctrl->top_k, 64u) : 1u;
    if (K > 1u) {
        for (uint j = uint(lane); j < K; j += 32u) {
            sg_topk[sg_id][j] = { -1e30f, 106u };
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_global  = tgid * 4u + uint(sg_id);
    const uint n_sg_total = 1024u;

    device const uchar *emb_base = gguf_base + off_bytes(ctrl->tok_embd_off32);
    const uint  n_rec    = min(ctrl->n_recent, 64u);
    const float rep_pen  = ctrl->repeat_penalty;
    const float softcap  = ctrl->final_softcap;
    const float inv_cap  = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    float b0v = -1e30f;
    uint  b0i = 106u;
    float kth_val = -1e30f;

    const uint half_idx = uint(lane) >> 4u;
    const uint l16      = uint(lane) & 15u;
    const uint is_idx   = l16 >> 3u;
    const uint n_quads  = N_VOCAB_TOTAL >> 2u;

    for (uint quad_idx = sg_global; quad_idx < n_quads; quad_idx += n_sg_total) {
        uint vid0 = quad_idx * 4u;
        device const BlockQ6_K *r0 = (device const BlockQ6_K *)(emb_base + ulong(vid0 + 0u) * 2100ul);
        device const BlockQ6_K *r1 = (device const BlockQ6_K *)(emb_base + ulong(vid0 + 1u) * 2100ul);
        device const BlockQ6_K *r2 = (device const BlockQ6_K *)(emb_base + ulong(vid0 + 2u) * 2100ul);
        device const BlockQ6_K *r3 = (device const BlockQ6_K *)(emb_base + ulong(vid0 + 3u) * 2100ul);

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        for (uint sb = 0u; sb < 10u; ++sb) {
            uint base = sb * 256u + half_idx * 128u + l16 * 2u;
            float2 xg0 = float2(*(threadgroup const half2 *)(sx_sram + base + 0u));
            float2 xg1 = float2(*(threadgroup const half2 *)(sx_sram + base + 32u));
            float2 xg2 = float2(*(threadgroup const half2 *)(sx_sram + base + 64u));
            float2 xg3 = float2(*(threadgroup const half2 *)(sx_sram + base + 96u));
            float bias0 = -32.0f * (xg0.x + xg0.y);
            float bias1 = -32.0f * (xg1.x + xg1.y);
            float bias2 = -32.0f * (xg2.x + xg2.y);
            float bias3 = -32.0f * (xg3.x + xg3.y);

            #define Q6_LM_DOT(ROW_BLK, ACC) { \
                device const BlockQ6_K &b = ROW_BLK[sb]; \
                uint ql0 = uint(*(device const ushort *)(b.ql + half_idx * 64u + l16 * 2u)); \
                uint ql1 = uint(*(device const ushort *)(b.ql + half_idx * 64u + 32u + l16 * 2u)); \
                uint qh  = uint(*(device const ushort *)(b.qh + half_idx * 32u + l16 * 2u)); \
                ushort4 scw = *(device const packed_ushort4 *)(b.scales + half_idx * 8u); \
                uint sc_sh = is_idx * 8u; \
                float sc0 = float(char((scw.x >> sc_sh) & 0xFFu)); \
                float sc2 = float(char((scw.y >> sc_sh) & 0xFFu)); \
                float sc4 = float(char((scw.z >> sc_sh) & 0xFFu)); \
                float sc6 = float(char((scw.w >> sc_sh) & 0xFFu)); \
                uint u0_0 = (ql0 & 0x000Fu)        | ((qh & 0x0003u) << 4u); \
                uint u0_1 = ((ql0 >> 8u)  & 0x0Fu) | ((qh >> 4u)     & 0x30u); \
                uint u1_0 = (ql1 & 0x000Fu)        | ((qh << 2u)     & 0x30u); \
                uint u1_1 = ((ql1 >> 8u)  & 0x0Fu) | ((qh >> 6u)     & 0x30u); \
                uint u2_0 = ((ql0 >> 4u)  & 0x0Fu) | (qh             & 0x30u); \
                uint u2_1 = (ql0 >> 12u)           | ((qh >> 8u)     & 0x30u); \
                uint u3_0 = ((ql1 >> 4u)  & 0x0Fu) | ((qh >> 2u)     & 0x30u); \
                uint u3_1 = (ql1 >> 12u)           | ((qh >> 10u)    & 0x30u); \
                ACC += float(b.d) * ( \
                    sc0 * (float(u0_0) * xg0.x + float(u0_1) * xg0.y + bias0) + \
                    sc2 * (float(u1_0) * xg1.x + float(u1_1) * xg1.y + bias1) + \
                    sc4 * (float(u2_0) * xg2.x + float(u2_1) * xg2.y + bias2) + \
                    sc6 * (float(u3_0) * xg3.x + float(u3_1) * xg3.y + bias3)); \
            }
            Q6_LM_DOT(r0, sum0)
            Q6_LM_DOT(r1, sum1)
            Q6_LM_DOT(r2, sum2)
            Q6_LM_DOT(r3, sum3)
            #undef Q6_LM_DOT
        }

        float lg0 = simd_sum(sum0), lg1 = simd_sum(sum1), lg2 = simd_sum(sum2), lg3 = simd_sum(sum3);
        if (lane == 0u) {
            if (inv_cap > 0.0f) {
                lg0 = softcap * fast::tanh(lg0 * inv_cap);
                lg1 = softcap * fast::tanh(lg1 * inv_cap);
                lg2 = softcap * fast::tanh(lg2 * inv_cap);
                lg3 = softcap * fast::tanh(lg3 * inv_cap);
            }
            if (rep_pen != 1.0f && n_rec > 0u) {
                uint vid1 = vid0 + 1u, vid2 = vid0 + 2u, vid3 = vid0 + 3u;
                bool s0 = false, s1 = false, s2 = false, s3 = false;
                for (uint ri = 0u; ri < n_rec; ++ri) {
                    uint rt = ctrl->recent_tokens[ri];
                    if (rt == vid0) s0 = true;
                    if (rt == vid1) s1 = true;
                    if (rt == vid2) s2 = true;
                    if (rt == vid3) s3 = true;
                }
                if (s0) lg0 = (lg0 > 0.0f) ? (lg0 / rep_pen) : (lg0 * rep_pen);
                if (s1) lg1 = (lg1 > 0.0f) ? (lg1 / rep_pen) : (lg1 * rep_pen);
                if (s2) lg2 = (lg2 > 0.0f) ? (lg2 / rep_pen) : (lg2 * rep_pen);
                if (s3) lg3 = (lg3 > 0.0f) ? (lg3 / rep_pen) : (lg3 * rep_pen);
            }
            if (K == 1u) {
                if (lg0 > b0v) { b0v = lg0; b0i = vid0 + 0u; }
                if (lg1 > b0v) { b0v = lg1; b0i = vid0 + 1u; }
                if (lg2 > b0v) { b0v = lg2; b0i = vid0 + 2u; }
                if (lg3 > b0v) { b0v = lg3; b0i = vid0 + 3u; }
            } else {
                topk_heap_push(sg_topk[sg_id], K, lg0, vid0 + 0u, kth_val);
                topk_heap_push(sg_topk[sg_id], K, lg1, vid0 + 1u, kth_val);
                topk_heap_push(sg_topk[sg_id], K, lg2, vid0 + 2u, kth_val);
                topk_heap_push(sg_topk[sg_id], K, lg3, vid0 + 3u, kth_val);
            }
        }
    }

    if (K == 1u) {
        if (lane == 0u) sg_topk[sg_id][0] = { b0v, b0i };
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            TopKPair best = sg_topk[0][0];
            for (uint s = 1u; s < 4u; ++s) {
                if (sg_topk[s][0].val > best.val) best = sg_topk[s][0];
            }
            cand_buf[tgid] = best;
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            float tg_kth = sg_topk[0][0].val;
            for (uint s = 1u; s < 4u; ++s) {
                for (uint j = 0u; j < K; ++j) {
                    TopKPair p = sg_topk[s][j];
                    topk_heap_push(sg_topk[0], K, p.val, p.id, tg_kth);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < K) {
            cand_buf[tgid * K + lid] = sg_topk[0][lid];
        }
    }
}

// 256-Thread (8-SIMDgroup Parallel) Exact Top-K Reducer & High-Temp Sampler (1 TG x 256 threads)
kernel void k_dec_sample_topk(
    device uchar *scratch [[buffer(1)]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device KernelCtrl *ctrl      = (device KernelCtrl *)(scratch);
    device const TopKPair *cands = (device const TopKPair *)(scratch + OFF_WORK);

    threadgroup TopKPair sg_topk[8][64];
    threadgroup float    sram_probs[64];

    if (ctrl->temp <= 1e-6f || ctrl->top_k <= 1u) {
        // 256 threads each read 1 TG winner directly!
        sg_topk[sg_id][lane] = cands[lid];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            TopKPair best = sg_topk[sg_id][0];
            for (uint i = 1u; i < 32u; ++i) {
                if (sg_topk[sg_id][i].val > best.val) best = sg_topk[sg_id][i];
            }
            sg_topk[sg_id][0] = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid == 0u) {
            TopKPair best = sg_topk[0][0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_topk[s][0].val > best.val) best = sg_topk[s][0];
            }
            ctrl->out_token = best.id;
        }
        return;
    }

    const uint K = min(ctrl->top_k, 64u);
    for (uint j = uint(lane); j < K; j += 32u) {
        sg_topk[sg_id][j] = { -1e30f, 106u };
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 8 independent simdgroups (zero intra-warp divergence) each reduce 32 TGs -> exact K-heap!
    if (lane == 0u) {
        float kth_val = -1e30f;
        for (uint tg = uint(sg_id); tg < 256u; tg += 8u) {
            uint base = tg * K;
            for (uint j = 0u; j < K; ++j) {
                TopKPair p = cands[base + j];
                topk_heap_push(sg_topk[sg_id], K, p.val, p.id, kth_val);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float g_kth = sg_topk[0][0].val;
        for (uint s = 1u; s < 8u; ++s) {
            for (uint j = 0u; j < K; ++j) {
                TopKPair p = sg_topk[s][j];
                topk_heap_push(sg_topk[0], K, p.val, p.id, g_kth);
            }
        }

        // In-place min-heap -> descending sorted exact global Top-K[0..K-1]
        for (uint end = K; end > 1u; --end) {
            TopKPair sm   = sg_topk[0][0];
            TopKPair last = sg_topk[0][end - 1u];
            sg_topk[0][end - 1u] = sm;
            uint hsz = end - 1u;
            uint cur = 0u;
            while (true) {
                uint left = (cur << 1u) + 1u;
                if (left >= hsz) break;
                uint right = left + 1u;
                uint ch = (right < hsz && sg_topk[0][right].val < sg_topk[0][left].val) ? right : left;
                if (last.val <= sg_topk[0][ch].val) break;
                sg_topk[0][cur] = sg_topk[0][ch];
                cur = ch;
            }
            sg_topk[0][cur] = last;
        }

        float inv_temp = 1.0f / ctrl->temp;
        float max_l    = sg_topk[0][0].val;
        float p_sum    = 0.0f;
        for (uint j = 0u; j < K; ++j) {
            float pr = (sg_topk[0][j].val > -1e25f) ? precise::exp((sg_topk[0][j].val - max_l) * inv_temp) : 0.0f;
            sram_probs[j] = pr;
            p_sum += pr;
        }
        uint state = ctrl->rng_seed * 747796405u + 2891336453u;
        uint word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        uint rnd   = (word >> 22u) ^ word;
        float thresh = (float(rnd >> 8u) * (1.0f / 16777216.0f)) * p_sum;
        uint chosen = sg_topk[0][0].id;
        float csum = 0.0f;
        for (uint j = 0u; j < K; ++j) {
            csum += sram_probs[j];
            if (thresh <= csum) { chosen = sg_topk[0][j].id; break; }
        }
        ctrl->out_token = chosen;
    }
}

// ============================================================================
// PART 2: Ephemeral 2D-Tiled `B <= 256` Long-Prefill Tensor-Core MMA Pipeline
// AND Static `B <= 4` Zero-Syscall Prefill (uses the exact same 64x32 MMA core!)
// ============================================================================

constant uint PRE_SBT_STRIDE = 40u;

struct PrefQ4 {
    half   d;
    ushort q_lo;
    ushort q_hi;
};

inline PrefQ4 load_pref_q4(device const BlockQ4_0 *wb, uint qpair) {
    return { wb->d, wb->qs[qpair], wb->qs[4u + qpair] };
}

inline void set_mw_h2(thread simdgroup_half8x8 &mw, half2 v) {
    mw.thread_elements()[0] = v.x;
    mw.thread_elements()[1] = v.y;
}

inline void unpack_pref_h2(
    PrefQ4 p,
    thread simdgroup_half8x8 &mw0,
    thread simdgroup_half8x8 &mw1,
    thread simdgroup_half8x8 &mw2,
    thread simdgroup_half8x8 &mw3
) {
    half2 vd(p.d);
    half2 vd_hi(p.d * 0.0625h);
    half2 mb(-8.0h * p.d);
    uchar2 lo = as_type<uchar2>(p.q_lo);
    uchar2 hi = as_type<uchar2>(p.q_hi);
    set_mw_h2(mw0, fma(half2(ushort2(lo.x & 0x0Fu, lo.y & 0x0Fu)), vd,    mb));
    set_mw_h2(mw1, fma(half2(ushort2(hi.x & 0x0Fu, hi.y & 0x0Fu)), vd,    mb));
    set_mw_h2(mw2, fma(half2(ushort2(lo.x & 0xF0u, lo.y & 0xF0u)), vd_hi, mb));
    set_mw_h2(mw3, fma(half2(ushort2(hi.x & 0xF0u, hi.y & 0xF0u)), vd_hi, mb));
}

// Ephemeral workspace layout (per token stride S):
//   [0 .. 4096)          : tok_ids[2][256] (2048 B)
//   off_res  = 4096      : bfloat[S, 2560]  (S * 5120 B)
//   off_emb0 = +S*5120   : half[2560, S]    (S * 5120 B) transposed x_0
//   off_norm = +S*5120   : half[4096, S]    (S * 8192 B) transposed norm_T / attn_T
//   off_work = +S*8192   : max(bfloat[S, 6144], half[10240, S]) = S * 20480 B
//   off_ff   = +S*20480  : bfloat[S, 2560]  (S * 5120 B)
//   off_ple  = +S*5120   : half[256, S] ple_T + half[256, S] pg_T = S * 1024 B
inline void eph_offsets(
    ulong S,
    thread ulong &off_res,
    thread ulong &off_emb0,
    thread ulong &off_norm,
    thread ulong &off_work,
    thread ulong &off_ff,
    thread ulong &off_ple
) {
    off_res  = 4096ul;
    off_emb0 = off_res  + S * 5120ul;
    off_norm = off_emb0 + S * 5120ul;
    off_work = off_norm + S * 8192ul;
    off_ff   = off_work + S * 20480ul;
    off_ple  = off_ff   + S * 5120ul;
}

// 2D `[64 rows x 32 tokens]` `2-blk` (`Split-K = 1`, register-direct Q4_0 Tensor-Core MMA!)
template <uint NT>
inline void run_eph_mm_64x32_nt(
    device const BlockQ4_0 *w_base,
    uint r0,
    uint r_limit,
    uint K_blks,
    device const half *src_T,
    ulong S,
    device bfloat *dst_bf,
    uint dst_stride,
    uint t0,
    uint B,
    threadgroup half *sb_T,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    if (r0 >= r_limit || t0 >= B) return;

    const uint r_warp = r0 + uint(sgitg) * 16u;
    const uint r_in_8 = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair  = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);

    const bool act0 = (r_warp + 0u < r_limit);
    const bool act1 = (r_warp + 8u < r_limit);
    device const BlockQ4_0 *wb0 = act0 ? (w_base + ulong(r_warp + 0u + r_in_8) * ulong(K_blks)) : w_base;
    device const BlockQ4_0 *wb1 = act1 ? (w_base + ulong(r_warp + 8u + r_in_8) * ulong(K_blks)) : w_base;

    simdgroup_float8x8 mc0[NT], mc1[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        mc0[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        mc1[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    const uint ld_k   = uint(tiitg) >> 1u;
    const uint ld_c16 = (uint(tiitg) & 1u) * 16u;

    PrefQ4 pw0 = act0 ? load_pref_q4(wb0, qpair) : PrefQ4{ 0.0h, 0u, 0u };
    PrefQ4 pw1 = act1 ? load_pref_q4(wb1, qpair) : PrefQ4{ 0.0h, 0u, 0u };

    for (uint blk2 = 0u; blk2 < K_blks; blk2 += 2u) {
        device const half *sp = src_T + ulong(blk2 * 32u + ld_k) * S + t0 + ld_c16;
        threadgroup half  *st = sb_T + ld_k * PRE_SBT_STRIDE + ld_c16;
        if (t0 + 32u <= B && NT == 4u) {
            *(threadgroup half4 *)(st + 0u)  = *(device const half4 *)(sp + 0u);
            *(threadgroup half4 *)(st + 4u)  = *(device const half4 *)(sp + 4u);
            *(threadgroup half4 *)(st + 8u)  = *(device const half4 *)(sp + 8u);
            *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
        } else {
            uint max_c = NT * 8u;
            for (uint j = 0u; j < 16u; ++j) {
                uint c = ld_c16 + j;
                st[j] = (c < max_c && t0 + c < B) ? sp[j] : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (act0) {
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 2u; ++b) {
                uint k_off = b * 32u, next_blk = blk2 + b + 1u;
                PrefQ4 nw0 = (next_blk < K_blks) ? load_pref_q4(wb0 + next_blk, qpair) : pw0;
                PrefQ4 nw1 = (act1 && next_blk < K_blks) ? load_pref_q4(wb1 + next_blk, qpair) : pw1;

                simdgroup_half8x8 mw00, mw01, mw02, mw03, mw10, mw11, mw12, mw13;
                unpack_pref_h2(pw0, mw00, mw01, mw02, mw03);
                if (act1) unpack_pref_h2(pw1, mw10, mw11, mw12, mw13);

                #pragma clang loop unroll(full)
                for (uint t = 0u; t < NT; ++t) {
                    simdgroup_half8x8 x0, x1, x2, x3;
                    simdgroup_load(x0, sb_T + (k_off + 0u)  * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                    simdgroup_load(x1, sb_T + (k_off + 8u)  * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                    simdgroup_load(x2, sb_T + (k_off + 16u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                    simdgroup_load(x3, sb_T + (k_off + 24u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);

                    simdgroup_multiply_accumulate(mc0[t], mw00, x0, mc0[t]);
                    simdgroup_multiply_accumulate(mc0[t], mw01, x1, mc0[t]);
                    simdgroup_multiply_accumulate(mc0[t], mw02, x2, mc0[t]);
                    simdgroup_multiply_accumulate(mc0[t], mw03, x3, mc0[t]);

                    if (act1) {
                        simdgroup_multiply_accumulate(mc1[t], mw10, x0, mc1[t]);
                        simdgroup_multiply_accumulate(mc1[t], mw11, x1, mc1[t]);
                        simdgroup_multiply_accumulate(mc1[t], mw12, x2, mc1[t]);
                        simdgroup_multiply_accumulate(mc1[t], mw13, x3, mc1[t]);
                    }
                }
                pw0 = nw0; pw1 = nw1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!act0) return;
    const uint c0 = qpair * 2u;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        uint tok0 = t0 + t * 8u + c0;
        auto e0 = mc0[t].thread_elements(), e1 = mc1[t].thread_elements();
        if (tok0 + 0u < B) {
            dst_bf[ulong(tok0 + 0u) * ulong(dst_stride) + r_warp + 0u + r_in_8] = bfloat(e0[0]);
            if (act1) dst_bf[ulong(tok0 + 0u) * ulong(dst_stride) + r_warp + 8u + r_in_8] = bfloat(e1[0]);
        }
        if (tok0 + 1u < B) {
            dst_bf[ulong(tok0 + 1u) * ulong(dst_stride) + r_warp + 0u + r_in_8] = bfloat(e0[1]);
            if (act1) dst_bf[ulong(tok0 + 1u) * ulong(dst_stride) + r_warp + 8u + r_in_8] = bfloat(e1[1]);
        }
    }
}

inline void run_eph_mm_64x32(
    device const BlockQ4_0 *w_base,
    uint r0,
    uint r_limit,
    uint K_blks,
    device const half *src_T,
    ulong S,
    device bfloat *dst_bf,
    uint dst_stride,
    uint t0,
    uint B,
    threadgroup half *sb_T,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    uint rem = (B > t0) ? (B - t0) : 0u;
    if (rem <= 8u)       run_eph_mm_64x32_nt<1u>(w_base, r0, r_limit, K_blks, src_T, S, dst_bf, dst_stride, t0, B, sb_T, tiitg, sgitg, lane);
    else if (rem <= 16u) run_eph_mm_64x32_nt<2u>(w_base, r0, r_limit, K_blks, src_T, S, dst_bf, dst_stride, t0, B, sb_T, tiitg, sgitg, lane);
    else if (rem <= 24u) run_eph_mm_64x32_nt<3u>(w_base, r0, r_limit, K_blks, src_T, S, dst_bf, dst_stride, t0, B, sb_T, tiitg, sgitg, lane);
    else                 run_eph_mm_64x32_nt<4u>(w_base, r0, r_limit, K_blks, src_T, S, dst_bf, dst_stride, t0, B, sb_T, tiitg, sgitg, lane);
}

kernel void k_eph_embed_prenorm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint  B    = ch->batch_len;
    ulong S    = ulong(ch->eph_info & 0xFFFFu);
    uint  slot = ch->eph_info >> 16u;
    if (tgid >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const uint *tok_ids    = (device const uint *)(eph + ulong(slot) * 1024ul);
    device bfloat *res_buf        = (device bfloat *)(eph + off_res);
    device half   *emb0_T         = (device half   *)(eph + off_emb0);
    device half   *norm_T         = (device half   *)(eph + off_norm);

    threadgroup float red[10];
    uint tok = tok_ids[tgid];
    device const BlockQ6_K *emb_row = (device const BlockQ6_K *)(gguf_base + off_bytes(ctrl->tok_embd_off32) + ulong(tok) * 2100ul);
    device const float *nw          = (device const float *)(gguf_base + off_bytes(ctrl->layers[0].attn_norm_off32));

    device bfloat *r_dst = res_buf + ulong(tgid) * ulong(D_MODEL);
    uint base = lid * 8u;
    float4 v0 = float4(
        dequant_q6k_elem(emb_row, base + 0u), dequant_q6k_elem(emb_row, base + 1u),
        dequant_q6k_elem(emb_row, base + 2u), dequant_q6k_elem(emb_row, base + 3u)
    ) * EMBED_SCALE;
    float4 v1 = float4(
        dequant_q6k_elem(emb_row, base + 4u), dequant_q6k_elem(emb_row, base + 5u),
        dequant_q6k_elem(emb_row, base + 6u), dequant_q6k_elem(emb_row, base + 7u)
    ) * EMBED_SCALE;
    *(device bfloat4 *)(r_dst + base + 0u) = bfloat4(v0);
    *(device bfloat4 *)(r_dst + base + 4u) = bfloat4(v1);
    emb0_T[ulong(base + 0u) * S + tgid] = half(v0.x); emb0_T[ulong(base + 1u) * S + tgid] = half(v0.y);
    emb0_T[ulong(base + 2u) * S + tgid] = half(v0.z); emb0_T[ulong(base + 3u) * S + tgid] = half(v0.w);
    emb0_T[ulong(base + 4u) * S + tgid] = half(v1.x); emb0_T[ulong(base + 5u) * S + tgid] = half(v1.y);
    emb0_T[ulong(base + 6u) * S + tgid] = half(v1.z); emb0_T[ulong(base + 7u) * S + tgid] = half(v1.w);

    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    float4 n0 = v0 * inv * (*(device const float4 *)(nw + base + 0u));
    float4 n1 = v1 * inv * (*(device const float4 *)(nw + base + 4u));
    norm_T[ulong(base + 0u) * S + tgid] = half(n0.x); norm_T[ulong(base + 1u) * S + tgid] = half(n0.y);
    norm_T[ulong(base + 2u) * S + tgid] = half(n0.z); norm_T[ulong(base + 3u) * S + tgid] = half(n0.w);
    norm_T[ulong(base + 4u) * S + tgid] = half(n1.x); norm_T[ulong(base + 5u) * S + tgid] = half(n1.y);
    norm_T[ulong(base + 6u) * S + tgid] = half(n1.z); norm_T[ulong(base + 7u) * S + tgid] = half(n1.w);
}

kernel void k_eph_attn_qkv_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B  = ch->batch_len;
    ulong S  = ulong(ch->eph_info & 0xFFFFu);
    uint  t0 = tgid.y * 32u;
    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *norm_T     = (device const half *)(eph + off_norm);
    device bfloat     *work_bf    = (device bfloat *)(eph + off_work);
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    bool is_global = (ld.flags & FLAG_GLOBAL) != 0u;
    bool is_shared = (ld.flags & FLAG_SHARED_KV) != 0u;
    uint d_q  = is_global ? D_Q_GLOBAL  : D_Q_SWA;
    uint d_kv = is_global ? D_KV_GLOBAL : D_KV_SWA;
    uint q_tgs  = d_q  >> 6u; // 32 (SWA) or 64 (Global)
    uint kv_tgs = d_kv >> 6u; // 8 (SWA)  or 16 (Global)

    if (tgid.x < q_tgs) {
        run_eph_mm_64x32((device const BlockQ4_0 *)(gguf_base + off_bytes(ld.attn_q_off32)), tgid.x * 64u, d_q, 80u, norm_T, S, work_bf, 6144u, t0, B, sb_T, tiitg, sgitg, lane);
    } else if (!is_shared && tgid.x < q_tgs + kv_tgs) {
        run_eph_mm_64x32((device const BlockQ4_0 *)(gguf_base + off_bytes(ld.attn_k_off32)), (tgid.x - q_tgs) * 64u, d_kv, 80u, norm_T, S, work_bf + 4096u, 6144u, t0, B, sb_T, tiitg, sgitg, lane);
    } else if (!is_shared && tgid.x < q_tgs + 2u * kv_tgs) {
        run_eph_mm_64x32((device const BlockQ4_0 *)(gguf_base + off_bytes(ld.attn_v_off32)), (tgid.x - q_tgs - kv_tgs) * 64u, d_kv, 80u, norm_T, S, work_bf + 5120u, 6144u, t0, B, sb_T, tiitg, sgitg, lane);
    }
}

// Prefill Q-Norm + RoPE + (if !is_shared: K-Norm + RoPE -> K-cache, V-Norm -> V-cache), B TGs x 256 threads
kernel void k_eph_attn_qkvnorm_rope(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device half            *kv_cache  [[buffer(2)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    if (tgid >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device bfloat *t_base         = (device bfloat *)(eph + off_work) + ulong(tgid) * 6144ul;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const bool is_global = (ld.flags & FLAG_GLOBAL) != 0u;
    const bool is_shared = (ld.flags & FLAG_SHARED_KV) != 0u;
    const uint hd   = is_global ? HEAD_DIM_GLOBAL : HEAD_DIM_SWA;
    const uint d_kv = is_global ? D_KV_GLOBAL     : D_KV_SWA;
    const uint p    = ch->base_pos + tgid;
    const float eps = ctrl->rms_eps;

    ulong global_stride = ulong(ctrl->max_seq) * ulong(D_KV_GLOBAL);
    device half *swa_kv_base = kv_cache + ulong(N_GLOBAL_KV * 2u) * global_stride;
    device half *k_cache_layer = is_global
        ? (kv_cache    + (ulong(ld.kv_slot) * 2ul + 0ul) * global_stride)
        : (swa_kv_base + (ulong(ld.kv_slot) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA)));
    device half *v_cache_layer = is_global
        ? (kv_cache    + (ulong(ld.kv_slot) * 2ul + 1ul) * global_stride)
        : (swa_kv_base + (ulong(ld.kv_slot) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA)));
    ulong p_slot = is_global ? ulong(p) : ulong(p & SWA_RING_MASK);

    // 8 Q heads (sg_id = 0..7)
    {
        device bfloat *qh = t_base + sg_id * hd;
        device const float *qnw = (device const float *)(gguf_base + off_bytes(ld.attn_q_norm_off32));
        if (!is_global) {
            float a[4], b[4], sq = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                uint i = lane + k * 32u;
                a[k] = float(qh[i]); b[k] = float(qh[i + 128u]);
                sq += a[k]*a[k] + b[k]*b[k];
            }
            float inv = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + eps);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                uint i = lane + k * 32u;
                float xa = a[k] * inv * qnw[i], xb = b[k] * inv * qnw[i + 128u];
                float ang = float(p) * ctrl->inv_freq_swa[i];
                float c = precise::cos(ang), s = precise::sin(ang);
                qh[i] = bfloat(xa * c - xb * s); qh[i + 128u] = bfloat(xb * c + xa * s);
            }
        } else {
            float a[8], b[8], sq = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                uint i = lane + k * 32u;
                a[k] = float(qh[i]); b[k] = float(qh[i + 256u]);
                sq += a[k]*a[k] + b[k]*b[k];
            }
            float inv = rsqrt(simd_sum(sq) * (1.0f / 512.0f) + eps);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                uint i = lane + k * 32u;
                float xa = a[k] * inv * qnw[i], xb = b[k] * inv * qnw[i + 256u];
                if (k < 2u) {
                    float ang = float(p) * ctrl->inv_freq_global[i];
                    float c = precise::cos(ang), s = precise::sin(ang);
                    float ra = xa * c - xb * s, rb = xb * c + xa * s;
                    xa = ra; xb = rb;
                }
                qh[i] = bfloat(xa); qh[i + 256u] = bfloat(xb);
            }
        }
    }

    if (!is_shared && sg_id < 4u) {
        if (sg_id < 2u) {
            uint kvh = sg_id;
            device bfloat *kh = t_base + 4096u + kvh * hd;
            device const float *knw = (device const float *)(gguf_base + off_bytes(ld.attn_k_norm_off32));
            device half *k_dst = k_cache_layer + p_slot * ulong(d_kv) + kvh * hd;
            if (!is_global) {
                float a[4], b[4], sq = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    uint i = lane + k * 32u;
                    a[k] = float(kh[i]); b[k] = float(kh[i + 128u]);
                    sq += a[k]*a[k] + b[k]*b[k];
                }
                float inv = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + eps);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 4u; ++k) {
                    uint i = lane + k * 32u;
                    float xa = a[k] * inv * knw[i], xb = b[k] * inv * knw[i + 128u];
                    float ang = float(p) * ctrl->inv_freq_swa[i];
                    float c = precise::cos(ang), s = precise::sin(ang);
                    k_dst[i] = half(xa * c - xb * s); k_dst[i + 128u] = half(xb * c + xa * s);
                }
            } else {
                float a[8], b[8], sq = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                    uint i = lane + k * 32u;
                    a[k] = float(kh[i]); b[k] = float(kh[i + 256u]);
                    sq += a[k]*a[k] + b[k]*b[k];
                }
                float inv = rsqrt(simd_sum(sq) * (1.0f / 512.0f) + eps);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                    uint i = lane + k * 32u;
                    float xa = a[k] * inv * knw[i], xb = b[k] * inv * knw[i + 256u];
                    if (k < 2u) {
                        float ang = float(p) * ctrl->inv_freq_global[i];
                        float c = precise::cos(ang), s = precise::sin(ang);
                        float ra = xa * c - xb * s, rb = xb * c + xa * s;
                        xa = ra; xb = rb;
                    }
                    k_dst[i] = half(xa); k_dst[i + 256u] = half(xb);
                }
            }
        } else {
            uint kvh = sg_id - 2u;
            device bfloat *vh = t_base + 5120u + kvh * hd;
            device half *v_dst = v_cache_layer + p_slot * ulong(d_kv) + kvh * hd;
            uint n_it = is_global ? 16u : 8u;
            float inv_n = is_global ? (1.0f / 512.0f) : (1.0f / 256.0f);
            float v[16], sq = 0.0f;
            for (uint k = 0u; k < n_it; ++k) {
                float x = float(vh[lane + k * 32u]);
                v[k] = x; sq += x * x;
            }
            float inv = rsqrt(simd_sum(sq) * inv_n + eps);
            for (uint k = 0u; k < n_it; ++k) {
                v_dst[lane + k * 32u] = half(v[k] * inv);
            }
        }
    }
}

// Dedicated High-Occupancy SWA (head_dim = 256) 4-Token Cooperative GQA Tensor-Core FlashAttention-2!
// Half the SRAM (20 KB) and half the accumulator registers (mo0[8], mo1[8]) vs global d=512 -> 2x occupancy across 35/42 layers!
kernel void k_eph_attn_causal_swa(
    device uchar           *scratch  [[buffer(1)]],
    device half            *kv_cache [[buffer(2)]],
    device const uint      *il_ptr   [[buffer(4)]],
    device const ChunkCtrl *ch       [[buffer(5)]],
    device uchar           *eph      [[buffer(6)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B     = ch->batch_len;
    ulong S     = ulong(ch->eph_info & 0xFFFFu);
    uint  kv_h  = tgid & 1u;
    uint  t_grp = (tgid >> 1u) * 4u;
    if (t_grp >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device half         *attn_T   = (device half *)(eph + off_norm);
    device const bfloat *work_bf  = (device const bfloat *)(eph + off_work);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint base_pos = ch->base_pos;

    ulong global_stride = ulong(ctrl->max_seq) * ulong(D_KV_GLOBAL);
    device const half *swa_kv_base   = kv_cache + ulong(N_GLOBAL_KV * 2u) * global_stride;
    device const half *k_cache_layer = swa_kv_base + (ulong(ld.kv_slot) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA));
    device const half *v_cache_layer = swa_kv_base + (ulong(ld.kv_slot) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA));

    constexpr uint KV_STRIDE = 136u;
    constexpr uint Q_STRIDE  = 264u;
    threadgroup half  s_q[16 * Q_STRIDE];   // 8,448 B
    threadgroup half  s_kv[32 * KV_STRIDE]; // 8,704 B
    threadgroup float s_sc[16 * 32];        // 2,048 B
    threadgroup half  s_p[16 * 32];         // 1,024 B (Total = 20.2 KB!)
    threadgroup float s_m[16];
    threadgroup float s_l[16];
    threadgroup float s_alpha[16];

    if (tiitg < 16u) {
        s_m[tiitg] = -1e30f;
        s_l[tiitg] = 0.0f;
        s_alpha[tiitg] = 0.0f;
    }

    {
        const uint q_r  = uint(tiitg) >> 3u;
        const uint q_d  = (uint(tiitg) & 7u) * 16u;
        const uint qt_l = t_grp + (q_r >> 2u);
        const uint qh_l = kv_h * 4u + (q_r & 3u);
        #pragma clang loop unroll(full)
        for (uint ch_d = 0u; ch_d < 2u; ++ch_d) {
            uint d_off = ch_d * 128u;
            threadgroup half *qd = s_q + q_r * Q_STRIDE + d_off + q_d;
            if (qt_l < B) {
                device const bfloat *qp = work_bf + ulong(qt_l) * 6144ul + qh_l * 256u + d_off + q_d;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; j += 4u) {
                    *(threadgroup half4 *)(qd + j) = half4(float4(*(device const bfloat4 *)(qp + j)));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; j += 4u) *(threadgroup half4 *)(qd + j) = half4(0.0h);
            }
        }
    }

    simdgroup_float8x8 mo0[8], mo1[8];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < 8u; ++d) {
        mo0[d] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        mo1[d] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    const uint r_in_8   = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair    = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint col_base = uint(sg_id) * 32u + qpair * 2u;

    uint p_first   = base_pos + t_grp;
    uint p_last    = base_pos + min(t_grp + 3u, B - 1u);
    uint min_start = (p_first >= SWA_WINDOW) ? (p_first - (SWA_WINDOW - 1u)) : 0u;

    const uint ld_k = uint(tiitg) >> 2u;
    const uint ld_d = (uint(tiitg) & 3u) * 32u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kp0 = min_start; kp0 <= p_last; kp0 += 32u) {
        uint kp_cur = kp0 + ld_k;
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);

        #pragma clang loop unroll(full)
        for (uint ch_d = 0u; ch_d < 2u; ++ch_d) {
            uint d_off = ch_d * 128u;
            threadgroup half *kd = s_kv + ld_k * KV_STRIDE + ld_d;
            if (kp_cur <= p_last) {
                ulong kslot = ulong(kp_cur & SWA_RING_MASK);
                device const half *kp_ptr = k_cache_layer + kslot * ulong(D_KV_SWA) + kv_h * 256u + d_off + ld_d;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = *(device const half4 *)(kp_ptr + j);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint ik = 0u; ik < 16u; ++ik) {
                simdgroup_half8x8 mq0, mq1, mk;
                simdgroup_load(mq0, s_q  + 0u * Q_STRIDE + d_off + ik * 8u, Q_STRIDE, ulong2(0,0), false);
                simdgroup_load(mq1, s_q  + 8u * Q_STRIDE + d_off + ik * 8u, Q_STRIDE, ulong2(0,0), false);
                simdgroup_load(mk,  s_kv + (uint(sg_id) * 8u) * KV_STRIDE + ik * 8u, KV_STRIDE, ulong2(0,0), true);
                simdgroup_multiply_accumulate(ms0, mq0, mk, ms0);
                simdgroup_multiply_accumulate(ms1, mq1, mk, ms1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(ms0, s_sc + 0u * 32u + uint(sg_id) * 8u, 32u, ulong2(0,0), false);
        simdgroup_store(ms1, s_sc + 8u * 32u + uint(sg_id) * 8u, 32u, ulong2(0,0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r4 = 0u; r4 < 4u; ++r4) {
            uint qr = uint(sg_id) * 4u + r4;
            uint qt = t_grp + (qr >> 2u);
            uint q_pos = base_pos + qt;
            uint q_min = (q_pos >= SWA_WINDOW) ? (q_pos - (SWA_WINDOW - 1u)) : 0u;
            uint kp_lane = kp0 + uint(lane);
            bool valid = (qt < B) && (kp_lane >= q_min) && (kp_lane <= q_pos);
            float sc = valid ? s_sc[qr * 32u + uint(lane)] : -1e30f;
            float m_old = s_m[qr];
            float m_new = max(m_old, simd_max(sc));
            float alpha = (s_l[qr] == 0.0f) ? 0.0f : fast::exp(m_old - m_new);
            float beta  = valid ? fast::exp(sc - m_new) : 0.0f;
            float l_new = s_l[qr] * alpha + simd_sum(beta);
            s_p[qr * 32u + uint(lane)] = half(beta);
            if (lane == 0u) {
                s_alpha[qr] = alpha;
                s_m[qr]     = m_new;
                s_l[qr]     = l_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float al0 = s_alpha[r_in_8], al1 = s_alpha[8u + r_in_8];
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) {
            mo0[d].thread_elements()[0] *= al0; mo0[d].thread_elements()[1] *= al0;
            mo1[d].thread_elements()[0] *= al1; mo1[d].thread_elements()[1] *= al1;
        }

        #pragma clang loop unroll(full)
        for (uint ch_d = 0u; ch_d < 2u; ++ch_d) {
            uint d_off = ch_d * 128u;
            threadgroup half *vd = s_kv + ld_k * KV_STRIDE + ld_d;
            if (kp_cur <= p_last) {
                ulong vslot = ulong(kp_cur & SWA_RING_MASK);
                device const half *vp_ptr = v_cache_layer + vslot * ulong(D_KV_SWA) + kv_h * 256u + d_off + ld_d;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(vd + j) = *(device const half4 *)(vp_ptr + j);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(vd + j) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint mb = ch_d * 4u;
            #pragma clang loop unroll(full)
            for (uint ik = 0u; ik < 4u; ++ik) {
                simdgroup_half8x8 mp0, mp1, mv0, mv1, mv2, mv3;
                simdgroup_load(mp0, s_p + 0u * 32u + ik * 8u, 32u, ulong2(0,0), false);
                simdgroup_load(mp1, s_p + 8u * 32u + ik * 8u, 32u, ulong2(0,0), false);
                simdgroup_load(mv0, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 0u,  KV_STRIDE, ulong2(0,0), false);
                simdgroup_load(mv1, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 8u,  KV_STRIDE, ulong2(0,0), false);
                simdgroup_load(mv2, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 16u, KV_STRIDE, ulong2(0,0), false);
                simdgroup_load(mv3, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 24u, KV_STRIDE, ulong2(0,0), false);
                simdgroup_multiply_accumulate(mo0[mb + 0u], mp0, mv0, mo0[mb + 0u]);
                simdgroup_multiply_accumulate(mo0[mb + 1u], mp0, mv1, mo0[mb + 1u]);
                simdgroup_multiply_accumulate(mo0[mb + 2u], mp0, mv2, mo0[mb + 2u]);
                simdgroup_multiply_accumulate(mo0[mb + 3u], mp0, mv3, mo0[mb + 3u]);
                simdgroup_multiply_accumulate(mo1[mb + 0u], mp1, mv0, mo1[mb + 0u]);
                simdgroup_multiply_accumulate(mo1[mb + 1u], mp1, mv1, mo1[mb + 1u]);
                simdgroup_multiply_accumulate(mo1[mb + 2u], mp1, mv2, mo1[mb + 2u]);
                simdgroup_multiply_accumulate(mo1[mb + 3u], mp1, mv3, mo1[mb + 3u]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    {
        uint qr0 = r_in_8;
        uint qt0 = t_grp + (qr0 >> 2u);
        if (qt0 < B) {
            uint qh0 = kv_h * 4u + (qr0 & 3u);
            float lr0 = s_l[qr0];
            float inv0 = (lr0 > 0.0f) ? (1.0f / lr0) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint ch_d = 0u; ch_d < 2u; ++ch_d) {
                uint row_base0 = qh0 * 256u + ch_d * 128u + col_base;
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 4u; ++d) {
                    auto eo = mo0[ch_d * 4u + d].thread_elements();
                    attn_T[ulong(row_base0 + d * 8u + 0u) * S + qt0] = half(eo[0] * inv0);
                    attn_T[ulong(row_base0 + d * 8u + 1u) * S + qt0] = half(eo[1] * inv0);
                }
            }
        }
    }
    {
        uint qr1 = 8u + r_in_8;
        uint qt1 = t_grp + (qr1 >> 2u);
        if (qt1 < B) {
            uint qh1 = kv_h * 4u + (qr1 & 3u);
            float lr1 = s_l[qr1];
            float inv1 = (lr1 > 0.0f) ? (1.0f / lr1) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint ch_d = 0u; ch_d < 2u; ++ch_d) {
                uint row_base1 = qh1 * 256u + ch_d * 128u + col_base;
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 4u; ++d) {
                    auto eo = mo1[ch_d * 4u + d].thread_elements();
                    attn_T[ulong(row_base1 + d * 8u + 0u) * S + qt1] = half(eo[0] * inv1);
                    attn_T[ulong(row_base1 + d * 8u + 1u) * S + qt1] = half(eo[1] * inv1);
                }
            }
        }
    }
}

// Global (head_dim = 512) 4-Token Cooperative GQA Tensor-Core FlashAttention-2!
kernel void k_eph_attn_causal(
    device uchar           *scratch  [[buffer(1)]],
    device half            *kv_cache [[buffer(2)]],
    device const uint      *il_ptr   [[buffer(4)]],
    device const ChunkCtrl *ch       [[buffer(5)]],
    device uchar           *eph      [[buffer(6)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B     = ch->batch_len;
    ulong S     = ulong(ch->eph_info & 0xFFFFu);
    uint  kv_h  = tgid & 1u; // 0..1
    uint  t_grp = (tgid >> 1u) * 4u;
    if (t_grp >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device half         *attn_T   = (device half *)(eph + off_norm);
    device const bfloat *work_bf  = (device const bfloat *)(eph + off_work);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const bool is_global = (ld.flags & FLAG_GLOBAL) != 0u;
    const uint hd        = is_global ? HEAD_DIM_GLOBAL : HEAD_DIM_SWA;
    const uint d_kv      = is_global ? D_KV_GLOBAL     : D_KV_SWA;
    const uint n_chunks  = is_global ? 4u : 2u; // 128-dim chunks
    const uint base_pos  = ch->base_pos;

    ulong global_stride = ulong(ctrl->max_seq) * ulong(D_KV_GLOBAL);
    device const half *swa_kv_base = kv_cache + ulong(N_GLOBAL_KV * 2u) * global_stride;
    device const half *k_cache_layer = is_global
        ? (kv_cache    + (ulong(ld.kv_slot) * 2ul + 0ul) * global_stride)
        : (swa_kv_base + (ulong(ld.kv_slot) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA)));
    device const half *v_cache_layer = is_global
        ? (kv_cache    + (ulong(ld.kv_slot) * 2ul + 1ul) * global_stride)
        : (swa_kv_base + (ulong(ld.kv_slot) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV_SWA)));

    constexpr uint KV_STRIDE = 136u;
    constexpr uint Q_STRIDE  = 520u;
    threadgroup half  s_q[16 * Q_STRIDE];   // 16,640 B (holds ALL 16 queries x up to 512 dims ONCE -> 0 Q DRAM reloads!)
    threadgroup half  s_kv[32 * KV_STRIDE]; // 8,704 B
    threadgroup float s_sc[16 * 32];        // 2,048 B
    threadgroup half  s_p[16 * 32];         // 1,024 B  (Total = 28.4 KB <= 32 KB SRAM!)
    threadgroup float s_m[16];
    threadgroup float s_l[16];
    threadgroup float s_alpha[16];

    if (tiitg < 16u) {
        s_m[tiitg] = -1e30f;
        s_l[tiitg] = 0.0f;
        s_alpha[tiitg] = 0.0f;
    }

    // Load Q[16, hd] ONCE before the kp0 loop!
    {
        const uint q_r  = uint(tiitg) >> 3u;
        const uint q_d  = (uint(tiitg) & 7u) * 16u;
        const uint qt_l = t_grp + (q_r >> 2u);
        const uint qh_l = kv_h * 4u + (q_r & 3u);
        for (uint ch_d = 0u; ch_d < n_chunks; ++ch_d) {
            uint d_off = ch_d * 128u;
            threadgroup half *qd = s_q + q_r * Q_STRIDE + d_off + q_d;
            if (qt_l < B) {
                device const bfloat *qp = work_bf + ulong(qt_l) * 6144ul + qh_l * hd + d_off + q_d;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; j += 4u) {
                    *(threadgroup half4 *)(qd + j) = half4(float4(*(device const bfloat4 *)(qp + j)));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; j += 4u) *(threadgroup half4 *)(qd + j) = half4(0.0h);
            }
        }
    }

    simdgroup_float8x8 mo0[16], mo1[16];
    for (uint d = 0u; d < n_chunks * 4u; ++d) {
        mo0[d] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        mo1[d] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    const uint r_in_8   = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair    = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint col_base = uint(sg_id) * 32u + qpair * 2u;

    uint p_first   = base_pos + t_grp;
    uint p_last    = base_pos + min(t_grp + 3u, B - 1u);
    uint min_start = (!is_global && p_first >= SWA_WINDOW) ? (p_first - (SWA_WINDOW - 1u)) : 0u;

    const uint ld_k = uint(tiitg) >> 2u;
    const uint ld_d = (uint(tiitg) & 3u) * 32u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kp0 = min_start; kp0 <= p_last; kp0 += 32u) {
        uint kp_cur = kp0 + ld_k;
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);

        for (uint ch_d = 0u; ch_d < n_chunks; ++ch_d) {
            uint d_off = ch_d * 128u;
            threadgroup half *kd = s_kv + ld_k * KV_STRIDE + ld_d;
            if (kp_cur <= p_last) {
                ulong kslot = is_global ? ulong(kp_cur) : ulong(kp_cur & SWA_RING_MASK);
                device const half *kp_ptr = k_cache_layer + kslot * ulong(d_kv) + kv_h * hd + d_off + ld_d;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = *(device const half4 *)(kp_ptr + j);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint ik = 0u; ik < 16u; ++ik) {
                simdgroup_half8x8 mq0, mq1, mk;
                simdgroup_load(mq0, s_q  + 0u * Q_STRIDE + d_off + ik * 8u, Q_STRIDE, ulong2(0,0), false);
                simdgroup_load(mq1, s_q  + 8u * Q_STRIDE + d_off + ik * 8u, Q_STRIDE, ulong2(0,0), false);
                simdgroup_load(mk,  s_kv + (uint(sg_id) * 8u) * KV_STRIDE + ik * 8u, KV_STRIDE, ulong2(0,0), true);
                simdgroup_multiply_accumulate(ms0, mq0, mk, ms0);
                simdgroup_multiply_accumulate(ms1, mq1, mk, ms1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(ms0, s_sc + 0u * 32u + uint(sg_id) * 8u, 32u, ulong2(0,0), false);
        simdgroup_store(ms1, s_sc + 8u * 32u + uint(sg_id) * 8u, 32u, ulong2(0,0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r4 = 0u; r4 < 4u; ++r4) {
            uint qr = uint(sg_id) * 4u + r4;
            uint qt = t_grp + (qr >> 2u);
            uint q_pos = base_pos + qt;
            uint q_min = (!is_global && q_pos >= SWA_WINDOW) ? (q_pos - (SWA_WINDOW - 1u)) : 0u;
            uint kp_lane = kp0 + uint(lane);
            bool valid = (qt < B) && (kp_lane >= q_min) && (kp_lane <= q_pos);
            float sc = valid ? s_sc[qr * 32u + uint(lane)] : -1e30f;
            float m_old = s_m[qr];
            float m_new = max(m_old, simd_max(sc));
            float alpha = (s_l[qr] == 0.0f) ? 0.0f : fast::exp(m_old - m_new);
            float beta  = valid ? fast::exp(sc - m_new) : 0.0f;
            float l_new = s_l[qr] * alpha + simd_sum(beta);
            s_p[qr * 32u + uint(lane)] = half(beta);
            if (lane == 0u) {
                s_alpha[qr] = alpha;
                s_m[qr]     = m_new;
                s_l[qr]     = l_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float al0 = s_alpha[r_in_8], al1 = s_alpha[8u + r_in_8];
        for (uint d = 0u; d < n_chunks * 4u; ++d) {
            mo0[d].thread_elements()[0] *= al0; mo0[d].thread_elements()[1] *= al0;
            mo1[d].thread_elements()[0] *= al1; mo1[d].thread_elements()[1] *= al1;
        }

        // Accumulate P @ V across 128-dim chunks
        for (uint ch_d = 0u; ch_d < n_chunks; ++ch_d) {
            uint d_off = ch_d * 128u;
            threadgroup half *vd = s_kv + ld_k * KV_STRIDE + ld_d;
            if (kp_cur <= p_last) {
                ulong vslot = is_global ? ulong(kp_cur) : ulong(kp_cur & SWA_RING_MASK);
                device const half *vp_ptr = v_cache_layer + vslot * ulong(d_kv) + kv_h * hd + d_off + ld_d;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(vd + j) = *(device const half4 *)(vp_ptr + j);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(vd + j) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint mb = ch_d * 4u;
            #pragma clang loop unroll(full)
            for (uint ik = 0u; ik < 4u; ++ik) {
                simdgroup_half8x8 mp0, mp1, mv0, mv1, mv2, mv3;
                simdgroup_load(mp0, s_p + 0u * 32u + ik * 8u, 32u, ulong2(0,0), false);
                simdgroup_load(mp1, s_p + 8u * 32u + ik * 8u, 32u, ulong2(0,0), false);
                simdgroup_load(mv0, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 0u,  KV_STRIDE, ulong2(0,0), false);
                simdgroup_load(mv1, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 8u,  KV_STRIDE, ulong2(0,0), false);
                simdgroup_load(mv2, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 16u, KV_STRIDE, ulong2(0,0), false);
                simdgroup_load(mv3, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 24u, KV_STRIDE, ulong2(0,0), false);
                simdgroup_multiply_accumulate(mo0[mb + 0u], mp0, mv0, mo0[mb + 0u]);
                simdgroup_multiply_accumulate(mo0[mb + 1u], mp0, mv1, mo0[mb + 1u]);
                simdgroup_multiply_accumulate(mo0[mb + 2u], mp0, mv2, mo0[mb + 2u]);
                simdgroup_multiply_accumulate(mo0[mb + 3u], mp0, mv3, mo0[mb + 3u]);
                simdgroup_multiply_accumulate(mo1[mb + 0u], mp1, mv0, mo1[mb + 0u]);
                simdgroup_multiply_accumulate(mo1[mb + 1u], mp1, mv1, mo1[mb + 1u]);
                simdgroup_multiply_accumulate(mo1[mb + 2u], mp1, mv2, mo1[mb + 2u]);
                simdgroup_multiply_accumulate(mo1[mb + 3u], mp1, mv3, mo1[mb + 3u]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Write transposed attn_T[hd * 8, S]
    {
        uint qr0 = r_in_8;
        uint qt0 = t_grp + (qr0 >> 2u);
        if (qt0 < B) {
            uint qh0 = kv_h * 4u + (qr0 & 3u);
            float lr0 = s_l[qr0];
            float inv0 = (lr0 > 0.0f) ? (1.0f / lr0) : 0.0f;
            for (uint ch_d = 0u; ch_d < n_chunks; ++ch_d) {
                uint row_base0 = qh0 * hd + ch_d * 128u + col_base;
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 4u; ++d) {
                    auto eo = mo0[ch_d * 4u + d].thread_elements();
                    attn_T[ulong(row_base0 + d * 8u + 0u) * S + qt0] = half(eo[0] * inv0);
                    attn_T[ulong(row_base0 + d * 8u + 1u) * S + qt0] = half(eo[1] * inv0);
                }
            }
        }
    }
    {
        uint qr1 = 8u + r_in_8;
        uint qt1 = t_grp + (qr1 >> 2u);
        if (qt1 < B) {
            uint qh1 = kv_h * 4u + (qr1 & 3u);
            float lr1 = s_l[qr1];
            float inv1 = (lr1 > 0.0f) ? (1.0f / lr1) : 0.0f;
            for (uint ch_d = 0u; ch_d < n_chunks; ++ch_d) {
                uint row_base1 = qh1 * hd + ch_d * 128u + col_base;
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 4u; ++d) {
                    auto eo = mo1[ch_d * 4u + d].thread_elements();
                    attn_T[ulong(row_base1 + d * 8u + 0u) * S + qt1] = half(eo[0] * inv1);
                    attn_T[ulong(row_base1 + d * 8u + 1u) * S + qt1] = half(eo[1] * inv1);
                }
            }
        }
    }
}

kernel void k_eph_attn_out_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    uint K_blks = ((ld.flags & FLAG_GLOBAL) != 0u) ? 128u : 64u;
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    run_eph_mm_64x32(
        (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.attn_out_off32)),
        tgid.x * 64u, D_MODEL, K_blks,
        (device const half *)(eph + off_norm), S,
        (device bfloat *)(eph + off_work), D_MODEL,
        tgid.y * 32u, B, sb_T, tiitg, sgitg, lane
    );
}

kernel void k_eph_post_attn_prenorm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    if (tgid >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float *pw = (device const float *)(gguf_base + off_bytes(ld.post_attn_norm_off32));
    device const float *fw = (device const float *)(gguf_base + off_bytes(ld.ffn_norm_off32));
    float eps = ctrl->rms_eps;

    device const bfloat *op_o = (device const bfloat *)(eph + off_work) + ulong(tgid) * ulong(D_MODEL);
    device bfloat       *r_io = (device bfloat *)(eph + off_res)        + ulong(tgid) * ulong(D_MODEL);
    device half       *norm_T = (device half *)(eph + off_norm);
    threadgroup float red[10];

    uint base = lid * 8u;
    float4 o0 = float4(*(device const bfloat4 *)(op_o + base + 0u));
    float4 o1 = float4(*(device const bfloat4 *)(op_o + base + 4u));
    float sq1 = simd_sum(dot(o0, o0) + dot(o1, o1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 x0 = float4(*(device const bfloat4 *)(r_io + base + 0u)) + o0 * inv1 * (*(device const float4 *)(pw + base + 0u));
    float4 x1 = float4(*(device const bfloat4 *)(r_io + base + 4u)) + o1 * inv1 * (*(device const float4 *)(pw + base + 4u));
    *(device bfloat4 *)(r_io + base + 0u) = bfloat4(x0);
    *(device bfloat4 *)(r_io + base + 4u) = bfloat4(x1);

    float sq2 = simd_sum(dot(x0, x0) + dot(x1, x1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = red[0];

    float4 n0 = x0 * inv2 * (*(device const float4 *)(fw + base + 0u));
    float4 n1 = x1 * inv2 * (*(device const float4 *)(fw + base + 4u));
    norm_T[ulong(base + 0u) * S + tgid] = half(n0.x); norm_T[ulong(base + 1u) * S + tgid] = half(n0.y);
    norm_T[ulong(base + 2u) * S + tgid] = half(n0.z); norm_T[ulong(base + 3u) * S + tgid] = half(n0.w);
    norm_T[ulong(base + 4u) * S + tgid] = half(n1.x); norm_T[ulong(base + 5u) * S + tgid] = half(n1.y);
    norm_T[ulong(base + 6u) * S + tgid] = half(n1.z); norm_T[ulong(base + 7u) * S + tgid] = half(n1.w);
}

template <uint NT>
inline void run_eph_geglu_nt(
    device const BlockQ4_0 *w_gate,
    device const BlockQ4_0 *w_up,
    device const half      *norm_T,
    device half            *hb_T,
    uint r0,
    uint t0,
    uint B,
    ulong S,
    threadgroup half *sb_T,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    const uint r_warp = r0 + uint(sgitg) * 8u;
    const uint r_in_8 = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair  = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);

    device const BlockQ4_0 *wg = w_gate + ulong(r_warp + r_in_8) * 80ul;
    device const BlockQ4_0 *wu = w_up   + ulong(r_warp + r_in_8) * 80ul;

    simdgroup_float8x8 g[NT], u[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        g[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        u[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    const uint ld_k   = uint(tiitg) >> 1u;
    const uint ld_c16 = (uint(tiitg) & 1u) * 16u;

    PrefQ4 pg = load_pref_q4(wg, qpair);
    PrefQ4 pu = load_pref_q4(wu, qpair);

    for (uint blk2 = 0u; blk2 < 80u; blk2 += 2u) {
        device const half *sp = norm_T + ulong(blk2 * 32u + ld_k) * S + t0 + ld_c16;
        threadgroup half  *st = sb_T + ld_k * PRE_SBT_STRIDE + ld_c16;
        if (t0 + 32u <= B && NT == 4u) {
            *(threadgroup half4 *)(st + 0u)  = *(device const half4 *)(sp + 0u);
            *(threadgroup half4 *)(st + 4u)  = *(device const half4 *)(sp + 4u);
            *(threadgroup half4 *)(st + 8u)  = *(device const half4 *)(sp + 8u);
            *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
        } else {
            uint max_c = NT * 8u;
            for (uint j = 0u; j < 16u; ++j) {
                uint c = ld_c16 + j;
                st[j] = (c < max_c && t0 + c < B) ? sp[j] : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            uint k_off = b * 32u, next_blk = blk2 + b + 1u;
            PrefQ4 ng = (next_blk < 80u) ? load_pref_q4(wg + next_blk, qpair) : pg;
            PrefQ4 nu = (next_blk < 80u) ? load_pref_q4(wu + next_blk, qpair) : pu;

            simdgroup_half8x8 mwg0, mwg1, mwg2, mwg3, mwu0, mwu1, mwu2, mwu3;
            unpack_pref_h2(pg, mwg0, mwg1, mwg2, mwg3);
            unpack_pref_h2(pu, mwu0, mwu1, mwu2, mwu3);

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 x0, x1, x2, x3;
                simdgroup_load(x0, sb_T + (k_off + 0u)  * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x1, sb_T + (k_off + 8u)  * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x2, sb_T + (k_off + 16u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x3, sb_T + (k_off + 24u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);

                simdgroup_multiply_accumulate(g[t], mwg0, x0, g[t]);
                simdgroup_multiply_accumulate(g[t], mwg1, x1, g[t]);
                simdgroup_multiply_accumulate(g[t], mwg2, x2, g[t]);
                simdgroup_multiply_accumulate(g[t], mwg3, x3, g[t]);

                simdgroup_multiply_accumulate(u[t], mwu0, x0, u[t]);
                simdgroup_multiply_accumulate(u[t], mwu1, x1, u[t]);
                simdgroup_multiply_accumulate(u[t], mwu2, x2, u[t]);
                simdgroup_multiply_accumulate(u[t], mwu3, x3, u[t]);
            }
            pg = ng; pu = nu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint row = r_warp + r_in_8;
    const uint tok_w = t0 + qpair * 2u;
    device half *dst_row = hb_T + ulong(row) * S;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        uint tok0 = tok_w + t * 8u;
        auto eg = g[t].thread_elements(), eu = u[t].thread_elements();
        float v0 = gelu_tanh(eg[0]) * eu[0];
        float v1 = gelu_tanh(eg[1]) * eu[1];
        if (tok0 + 1u < B) {
            *(device half2 *)(dst_row + tok0) = half2(half(v0), half(v1));
        } else if (tok0 < B) {
            dst_row[tok0] = half(v0);
        }
    }
}

kernel void k_eph_geglu_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B  = ch->batch_len;
    ulong S  = ulong(ch->eph_info & 0xFFFFu);
    uint  r0 = tgid.x * 32u;
    uint  t0 = tgid.y * 32u;
    if (r0 >= D_FFN || t0 >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const BlockQ4_0 *w_gate = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.ffn_gate_off32));
    device const BlockQ4_0 *w_up   = (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.ffn_up_off32));
    device const half      *norm_T = (device const half *)(eph + off_norm);
    device half            *hb_T   = (device half *)(eph + off_work);
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    uint rem = B - t0;
    if (rem <= 8u)       run_eph_geglu_nt<1u>(w_gate, w_up, norm_T, hb_T, r0, t0, B, S, sb_T, tiitg, sgitg, lane);
    else if (rem <= 16u) run_eph_geglu_nt<2u>(w_gate, w_up, norm_T, hb_T, r0, t0, B, S, sb_T, tiitg, sgitg, lane);
    else if (rem <= 24u) run_eph_geglu_nt<3u>(w_gate, w_up, norm_T, hb_T, r0, t0, B, S, sb_T, tiitg, sgitg, lane);
    else                 run_eph_geglu_nt<4u>(w_gate, w_up, norm_T, hb_T, r0, t0, B, S, sb_T, tiitg, sgitg, lane);
}

kernel void k_eph_ffn_down_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    run_eph_mm_64x32(
        (device const BlockQ4_0 *)(gguf_base + off_bytes(ctrl->layers[il].ffn_down_off32)),
        tgid.x * 64u, D_MODEL, 320u,
        (device const half *)(eph + off_work), S,
        (device bfloat *)(eph + off_ff), D_MODEL,
        tgid.y * 32u, B, sb_T, tiitg, sgitg, lane
    );
}

// Post-FFN RMSNorm + residual add -> writes un-normalized `res_T` into `norm_T` for `inp_gate`!
kernel void k_eph_post_ffn_res_t(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    if (tgid >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float  *pfw   = (device const float *)(gguf_base + off_bytes(ld.post_ffn_norm_off32));
    device const bfloat *ff_o  = (device const bfloat *)(eph + off_ff)  + ulong(tgid) * ulong(D_MODEL);
    device bfloat       *r_io  = (device bfloat *)(eph + off_res)       + ulong(tgid) * ulong(D_MODEL);
    device half         *res_T = (device half *)(eph + off_norm);
    float eps = ctrl->rms_eps;
    threadgroup float red[10];

    uint base = lid * 8u;
    float4 f0 = float4(*(device const bfloat4 *)(ff_o + base + 0u));
    float4 f1 = float4(*(device const bfloat4 *)(ff_o + base + 4u));
    float sq1 = simd_sum(dot(f0, f0) + dot(f1, f1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 x0 = float4(*(device const bfloat4 *)(r_io + base + 0u)) + f0 * inv1 * (*(device const float4 *)(pfw + base + 0u));
    float4 x1 = float4(*(device const bfloat4 *)(r_io + base + 4u)) + f1 * inv1 * (*(device const float4 *)(pfw + base + 4u));
    *(device bfloat4 *)(r_io + base + 0u) = bfloat4(x0);
    *(device bfloat4 *)(r_io + base + 4u) = bfloat4(x1);
    res_T[ulong(base + 0u) * S + tgid] = half(x0.x); res_T[ulong(base + 1u) * S + tgid] = half(x0.y);
    res_T[ulong(base + 2u) * S + tgid] = half(x0.z); res_T[ulong(base + 3u) * S + tgid] = half(x0.w);
    res_T[ulong(base + 4u) * S + tgid] = half(x1.x); res_T[ulong(base + 5u) * S + tgid] = half(x1.y);
    res_T[ulong(base + 6u) * S + tgid] = half(x1.z); res_T[ulong(base + 7u) * S + tgid] = half(x1.w);
}

// Compute F16 per_layer_model_proj[il] (8 TGs x 32 rows/TG = 256 rows -> 2x occupancy!) & Q4_0 inp_gate (4 TGs x 64 rows/TG)
template <uint NT>
inline void run_eph_f16_ple_proj_32x32_nt(
    device const half *w_proj,
    uint r0,
    device const half *emb0_T,
    ulong S,
    device bfloat *work_bf,
    uint t0,
    uint B,
    threadgroup half *sb_T,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    const uint r_warp = r0 + uint(sgitg) * 8u;
    simdgroup_float8x8 mc[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) mc[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);

    const uint ld_k   = uint(tiitg) >> 1u;
    const uint ld_c16 = (uint(tiitg) & 1u) * 16u;

    for (uint k0 = 0u; k0 < D_MODEL; k0 += 64u) {
        device const half *sp = emb0_T + ulong(k0 + ld_k) * S + t0 + ld_c16;
        threadgroup half  *st = sb_T + ld_k * PRE_SBT_STRIDE + ld_c16;
        if (t0 + 32u <= B && NT == 4u) {
            *(threadgroup half4 *)(st + 0u)  = *(device const half4 *)(sp + 0u);
            *(threadgroup half4 *)(st + 4u)  = *(device const half4 *)(sp + 4u);
            *(threadgroup half4 *)(st + 8u)  = *(device const half4 *)(sp + 8u);
            *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
        } else {
            uint max_c = NT * 8u;
            for (uint j = 0u; j < 16u; ++j) {
                uint c = ld_c16 + j;
                st[j] = (c < max_c && t0 + c < B) ? sp[j] : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint bk = 0u; bk < 64u; bk += 8u) {
            simdgroup_half8x8 mw;
            simdgroup_load(mw, w_proj + ulong(r_warp) * ulong(D_MODEL) + k0 + bk, D_MODEL, ulong2(0,0), false);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 x;
                simdgroup_load(x, sb_T + bk * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_multiply_accumulate(mc[t], mw, x, mc[t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint r_in_8 = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair  = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint c0     = qpair * 2u;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        uint tok0 = t0 + t * 8u + c0;
        auto e = mc[t].thread_elements();
        if (tok0 + 0u < B) work_bf[ulong(tok0 + 0u) * 512ul + r_warp + r_in_8] = bfloat(e[0]);
        if (tok0 + 1u < B) work_bf[ulong(tok0 + 1u) * 512ul + r_warp + r_in_8] = bfloat(e[1]);
    }
}

kernel void k_eph_ple_proj_and_gate_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B  = ch->batch_len;
    ulong S  = ulong(ch->eph_info & 0xFFFFu);
    uint  t0 = tgid.y * 32u;
    if (t0 >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device bfloat *work_bf = (device bfloat *)(eph + off_work);
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    if (tgid.x < 4u) {
        run_eph_mm_64x32(
            (device const BlockQ4_0 *)(gguf_base + off_bytes(ld.inp_gate_off32)),
            tgid.x * 64u, D_PLE, 80u,
            (device const half *)(eph + off_norm), S,
            work_bf + 256u, 512u,
            t0, B, sb_T, tiitg, sgitg, lane
        );
    } else if (tgid.x < 12u) {
        uint r0 = (tgid.x - 4u) * 32u;
        device const half *w_proj = (device const half *)(gguf_base + off_bytes(ctrl->ple_model_proj_off32)) + ulong(il) * (256ul * ulong(D_MODEL));
        device const half *emb0_T = (device const half *)(eph + off_emb0);
        uint rem = B - t0;
        if (rem <= 8u)       run_eph_f16_ple_proj_32x32_nt<1u>(w_proj, r0, emb0_T, S, work_bf, t0, B, sb_T, tiitg, sgitg, lane);
        else if (rem <= 16u) run_eph_f16_ple_proj_32x32_nt<2u>(w_proj, r0, emb0_T, S, work_bf, t0, B, sb_T, tiitg, sgitg, lane);
        else if (rem <= 24u) run_eph_f16_ple_proj_32x32_nt<3u>(w_proj, r0, emb0_T, S, work_bf, t0, B, sb_T, tiitg, sgitg, lane);
        else                 run_eph_f16_ple_proj_32x32_nt<4u>(w_proj, r0, emb0_T, S, work_bf, t0, B, sb_T, tiitg, sgitg, lane);
    }
}

// Combine per_layer_proj_norm + per_layer_token_embd * 16 * inv_sqrt2 with gelu(inp_gate) -> pg_T[256, S]
kernel void k_eph_ple_combine(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint  B    = ch->batch_len;
    ulong S    = ulong(ch->eph_info & 0xFFFFu);
    uint  slot = ch->eph_info >> 16u;
    if (tgid >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    device const uint *tok_ids    = (device const uint *)(eph + ulong(slot) * 1024ul);
    device const bfloat *row      = (device const bfloat *)(eph + off_work) + ulong(tgid) * 512ul;
    device half *pg_T             = (device half *)(eph + off_ple);

    threadgroup float red[8];
    float p = float(row[lid]);
    float sq = simd_sum(p * p);
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / 256.0f) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *pnw = (device const float *)(gguf_base + off_bytes(ctrl->ple_proj_norm_off32));
    uint tok = tok_ids[tgid];
    device const BlockQ6_K *ple_blk = (device const BlockQ6_K *)(gguf_base + off_bytes(ctrl->ple_tok_embd_off32) + ulong(tok) * 8820ul + ulong(il) * 210ul);
    float tok_ple = dequant_q6k_elem(ple_blk, lid) * PLE_EMB_SCALE;
    float ple     = (p * red[0] * pnw[lid] + tok_ple) * INV_SQRT2;
    float gate    = gelu_tanh(float(row[256u + lid]));
    pg_T[ulong(lid) * S + tgid] = half(gate * ple);
}

// PLE proj (256 -> 2560, K_blks = 8) -> off_ff
kernel void k_eph_ple_proj_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    run_eph_mm_64x32(
        (device const BlockQ4_0 *)(gguf_base + off_bytes(ctrl->layers[il].proj_off32)),
        tgid.x * 64u, D_MODEL, 8u,
        (device const half *)(eph + off_ple), S,
        (device bfloat *)(eph + off_ff), D_MODEL,
        tgid.y * 32u, B, sb_T, tiitg, sgitg, lane
    );
}

// Post-PLE RMSNorm + residual add + layer_output_scale + pre-norm for next layer (or output_norm -> sx_h!)
kernel void k_eph_post_ple_prenorm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    if (tgid >= B) return;

    ulong off_res, off_emb0, off_norm, off_work, off_ff, off_ple;
    eph_offsets(S, off_res, off_emb0, off_norm, off_work, off_ff, off_ple);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float  *pnw   = (device const float *)(gguf_base + off_bytes(ld.post_norm_off32));
    device const bfloat *p_o   = (device const bfloat *)(eph + off_ff)  + ulong(tgid) * ulong(D_MODEL);
    device bfloat       *r_io  = (device bfloat *)(eph + off_res)       + ulong(tgid) * ulong(D_MODEL);
    device half       *norm_T  = (device half *)(eph + off_norm);
    float eps    = ctrl->rms_eps;
    float lscale = ld.layer_scale;
    threadgroup float red[10];

    uint base = lid * 8u;
    float4 p0 = float4(*(device const bfloat4 *)(p_o + base + 0u));
    float4 p1 = float4(*(device const bfloat4 *)(p_o + base + 4u));
    float sq1 = simd_sum(dot(p0, p0) + dot(p1, p1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 x0 = (float4(*(device const bfloat4 *)(r_io + base + 0u)) + p0 * inv1 * (*(device const float4 *)(pnw + base + 0u))) * lscale;
    float4 x1 = (float4(*(device const bfloat4 *)(r_io + base + 4u)) + p1 * inv1 * (*(device const float4 *)(pnw + base + 4u))) * lscale;
    *(device bfloat4 *)(r_io + base + 0u) = bfloat4(x0);
    *(device bfloat4 *)(r_io + base + 4u) = bfloat4(x1);

    if (il + 1u < N_LAYERS) {
        float sq2 = simd_sum(dot(x0, x0) + dot(x1, x1));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) red[sg_id] = sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
            if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = red[0];
        device const float *nxw = (device const float *)(gguf_base + off_bytes(ctrl->layers[il + 1u].attn_norm_off32));
        float4 n0 = x0 * inv2 * (*(device const float4 *)(nxw + base + 0u));
        float4 n1 = x1 * inv2 * (*(device const float4 *)(nxw + base + 4u));
        norm_T[ulong(base + 0u) * S + tgid] = half(n0.x); norm_T[ulong(base + 1u) * S + tgid] = half(n0.y);
        norm_T[ulong(base + 2u) * S + tgid] = half(n0.z); norm_T[ulong(base + 3u) * S + tgid] = half(n0.w);
        norm_T[ulong(base + 4u) * S + tgid] = half(n1.x); norm_T[ulong(base + 5u) * S + tgid] = half(n1.y);
        norm_T[ulong(base + 6u) * S + tgid] = half(n1.z); norm_T[ulong(base + 7u) * S + tgid] = half(n1.w);
    } else if (ch->sample_last != 0u && tgid == (B - 1u)) {
        float sq2 = simd_sum(dot(x0, x0) + dot(x1, x1));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) red[sg_id] = sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float s = simd_sum((lane < 10u) ? red[lane] : 0.0f);
            if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = red[0];
        device const float *ow = (device const float *)(gguf_base + off_bytes(ctrl->out_norm_off32));
        device half *sx_h      = (device half *)(scratch + OFF_LM_SXH);
        *(device half4 *)(sx_h + base + 0u) = half4(x0 * inv2 * (*(device const float4 *)(ow + base + 0u)));
        *(device half4 *)(sx_h + base + 4u) = half4(x1 * inv2 * (*(device const float4 *)(ow + base + 4u)));
    }
}
