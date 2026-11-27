#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint N_LAYERS        = 24u;
constant uint D_MODEL         = 2048u;
constant uint D_KV            = 512u;
constant uint D_FFN           = 7680u;
constant uint SWA_WINDOW      = 256u;
constant uint SWA_RING_CAP    = 512u;
constant uint SWA_RING_MASK   = 511u;
constant uint N_VOCAB_ACTIVE  = 125033u;

constant uint LAYER_SHORTCONV   = 0u;
constant uint LAYER_ATTN_GLOBAL = 1u;
constant uint LAYER_ATTN_SWA    = 2u;

// Scratch Layout (528,384 B = 516.0 KiB total):
//   [0      .. 4096)   : KernelCtrl (2360 B) + 24x 16B-aligned layer_ids @ 2560
//   [4096   .. 135168) : res_buf  (128 KiB: float[2048] decode | bfloat[32, 2048] prefill)
//   [135168 .. 266240) : norm_buf (128 KiB: float[2176] decode | half/bfloat[32, 2048] prefill)
//   [266240 .. 528384) : work_buf (256 KiB: intermediates + lmhead sx_h @ 520192)
constant ulong OFF_RES    = 4096ul;
constant ulong OFF_NORM   = 135168ul;
constant ulong OFF_WORK   = 266240ul;
constant ulong OFF_LM_SXH = 520192ul;

struct LayerDesc {
    uint kind;
    uint state_idx;
    uint attn_norm_off;
    uint post_attn_norm_off;
    uint ffn_norm_off;
    uint post_ffn_norm_off;
    uint ffn_gate_off;
    uint ffn_up_off;
    uint ffn_down_off;
    uint op0_off;
    uint op1_off;
    uint op2_off;
    uint op3_off;
    uint op4_off;
    uint op5_off;
    uint op6_off;
};

struct KernelCtrl {
    uint token_ids[4];
    uint base_pos;
    uint batch_len;
    uint max_seq;
    uint top_k;
    float temp;
    float repeat_penalty;
    float rms_eps;
    uint rng_seed;
    uint n_recent;
    uint sample_last;
    uint out_token;
    uint tok_embd_off;
    uint out_norm_off;
    uint _pad0;
    uint recent_tokens[64];
    float inv_freq_global[32];
    float inv_freq_swa[64];
    LayerDesc layers[24];
};

struct ChunkCtrl {
    uint token_ids[32];
    uint base_pos;
    uint batch_len;
    uint sample_last;
    uint eph_info;
};

struct __attribute__((packed)) BlockQ4_0 {
    half d;
    ushort qs[8];
};

struct __attribute__((packed)) BlockQ8_0 {
    half   d;
    ushort qs[16]; // 32 signed int8 values (2-byte aligned for 64-bit `ushort4` loads!)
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

inline float pick8_lane(Float8 v, ushort lane) {
    return (lane < 4u)
        ? ((lane < 2u) ? ((lane == 0u) ? v.lo.x : v.lo.y) : ((lane == 2u) ? v.lo.z : v.lo.w))
        : ((lane < 6u) ? ((lane == 4u) ? v.hi.x : v.hi.y) : ((lane == 6u) ? v.hi.z : v.hi.w));
}

inline void write_prescaled_reg8(
    float4 x0,
    float4 x1,
    coherent device float *dst_norm,
    uint lid
) {
    uint base = lid * 8u;
    bool hi = ((lid & 2u) != 0u);
    float s_even = hi ? (1.0f / 16.0f)   : 1.0f;
    float s_odd  = hi ? (1.0f / 4096.0f) : (1.0f / 256.0f);
    float4 scale4 = float4(s_even, s_odd, s_even, s_odd);
    *(coherent device float4 *)(dst_norm + base + 0u) = x0 * scale4;
    *(coherent device float4 *)(dst_norm + base + 4u) = x1 * scale4;
    float s8  = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    float s16 = s8 + simd_shuffle_xor(s8, 2u);
    if (!hi) {
        dst_norm[2048u + (lid >> 2u) * 2u + (lid & 1u)] = -8.0f * s16;
    }
}

// ============================================================================
// PART 1: Decode (`B = 1`) Zero-SRAM 64-Thread 8-Row Shift-Free Kernels
// ============================================================================

inline Float8 q4_mv_8rows_k2048(
    device const BlockQ4_0 *w_base,
    coherent device const float *x_pre,
    coherent device const float *x_bsum,
    ushort lane
) {
    const uint ix  = uint(lane) >> 1u;
    const uint sub = uint(lane) & 1u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    device const BlockQ4_0 *w0 = w_base + 0ul * 64ul, *w1 = w_base + 1ul * 64ul;
    device const BlockQ4_0 *w2 = w_base + 2ul * 64ul, *w3 = w_base + 3ul * 64ul;
    device const BlockQ4_0 *w4 = w_base + 4ul * 64ul, *w5 = w_base + 5ul * 64ul;
    device const BlockQ4_0 *w6 = w_base + 6ul * 64ul, *w7 = w_base + 7ul * 64ul;

    #pragma clang loop unroll(full)
    for (uint ib = ix; ib < 64u; ib += 16u) {
        coherent device const float *yb = x_pre + ib * 32u + sub * 8u;
        float4 yl0 = *(coherent device const float4 *)(yb + 0u);
        float4 yl1 = *(coherent device const float4 *)(yb + 4u);
        float4 yh0 = *(coherent device const float4 *)(yb + 16u);
        float4 yh1 = *(coherent device const float4 *)(yb + 20u);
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

kernel void k_dec_embed_prenorm(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    coherent device KernelCtrl *ctrl = (coherent device KernelCtrl *)(scratch);
    coherent device float *res_a     = (coherent device float *)(scratch + OFF_RES);
    coherent device float *norm_buf  = (coherent device float *)(scratch + OFF_NORM);

    threadgroup float red[8];

    uint tok = ctrl->token_ids[0];
    device const BlockQ6_K *emb_row = (device const BlockQ6_K *)(gguf_base + ulong(ctrl->tok_embd_off) + ulong(tok) * 1680ul);
    device const float *nw = (device const float *)(gguf_base + ulong(ctrl->layers[0].attn_norm_off));

    uint base = lid * 8u;
    float4 v0 = float4(
        dequant_q6k_elem(emb_row, base + 0u), dequant_q6k_elem(emb_row, base + 1u),
        dequant_q6k_elem(emb_row, base + 2u), dequant_q6k_elem(emb_row, base + 3u)
    );
    float4 v1 = float4(
        dequant_q6k_elem(emb_row, base + 4u), dequant_q6k_elem(emb_row, base + 5u),
        dequant_q6k_elem(emb_row, base + 6u), dequant_q6k_elem(emb_row, base + 7u)
    );
    *(coherent device float4 *)(res_a + base + 0u) = v0;
    *(coherent device float4 *)(res_a + base + 4u) = v1;

    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    float4 nw0 = *(device const float4 *)(nw + base + 0u);
    float4 nw1 = *(device const float4 *)(nw + base + 4u);
    write_prescaled_reg8(v0 * inv * nw0, v1 * inv * nw1, norm_buf, lid);
}

kernel void k_dec_shortconv_in(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    device const uint     *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device const float *norm_buf  = (coherent device const float *)(scratch + OFF_NORM);
    coherent device float *work_buf        = (coherent device float *)(scratch + OFF_WORK);

    uint r = (tgid * 2u + uint(sg_id)) * 8u;
    if (r >= 3u * D_MODEL) return;
    const uint il = *il_ptr;
    device const BlockQ4_0 *w_in = (device const BlockQ4_0 *)(gguf_base + ulong(ctrl->layers[il].op0_off)) + ulong(r) * 64ul;
    Float8 v = q4_mv_8rows_k2048(w_in, norm_buf, norm_buf + 2048u, lane);
    if (lane == 0u) {
        *(coherent device float4 *)(work_buf + r + 0u) = v.lo;
        *(coherent device float4 *)(work_buf + r + 4u) = v.hi;
    }
}

kernel void k_dec_shortconv_state(
    device const uchar    *gguf_base  [[buffer(0)]],
    coherent device uchar *scratch    [[buffer(1)]],
    coherent device float *conv_cache [[buffer(3)]],
    device const uint     *il_ptr     [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device float *norm_buf        = (coherent device float *)(scratch + OFF_NORM);
    coherent device const float *work_buf  = (coherent device const float *)(scratch + OFF_WORK);

    const uint blk = tgid * 2u + uint(sg_id);
    if (blk >= 64u) return;
    const uint d = blk * 32u + uint(lane);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float *cw        = (device const float *)(gguf_base + ulong(ld.op1_off)) + d * 7u;
    coherent device float *cstate = conv_cache + ulong(ld.state_idx) * (6ul * D_MODEL);

    float u = work_buf[d] * work_buf[2u * D_MODEL + d];
    float s0 = cstate[0u * D_MODEL + d], s1 = cstate[1u * D_MODEL + d];
    float s2 = cstate[2u * D_MODEL + d], s3 = cstate[3u * D_MODEL + d];
    float s4 = cstate[4u * D_MODEL + d], s5 = cstate[5u * D_MODEL + d];
    float z = s0*cw[0] + s1*cw[1] + s2*cw[2] + s3*cw[3] + s4*cw[4] + s5*cw[5] + u*cw[6];
    cstate[0u * D_MODEL + d] = s1; cstate[1u * D_MODEL + d] = s2;
    cstate[2u * D_MODEL + d] = s3; cstate[3u * D_MODEL + d] = s4;
    cstate[4u * D_MODEL + d] = s5; cstate[5u * D_MODEL + d] = u;

    float out = work_buf[D_MODEL + d] * z;
    norm_buf[d] = out * q4_prescale_factor(uint(lane));

    float bsum0 = simd_sum(((lane & 8u) == 0u) ? out : 0.0f);
    float bsum1 = simd_sum(((lane & 8u) != 0u) ? out : 0.0f);
    if (lane == 0u) {
        *(coherent device float2 *)(norm_buf + 2048u + blk * 2u) = float2(-8.0f * bsum0, -8.0f * bsum1);
    }
}

kernel void k_dec_linear_out(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    device const uint     *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device const float *norm_buf  = (coherent device const float *)(scratch + OFF_NORM);
    coherent device float *work_buf        = (coherent device float *)(scratch + OFF_WORK);

    uint r = (tgid * 2u + uint(sg_id)) * 8u;
    if (r >= D_MODEL) return;
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    uint w_off = (ld.kind == LAYER_SHORTCONV) ? ld.op2_off : ld.op3_off;
    device const BlockQ4_0 *wo = (device const BlockQ4_0 *)(gguf_base + ulong(w_off)) + ulong(r) * 64ul;
    Float8 v = q4_mv_8rows_k2048(wo, norm_buf, norm_buf + 2048u, lane);
    if (lane == 0u) {
        *(coherent device float4 *)(work_buf + r + 0u) = v.lo;
        *(coherent device float4 *)(work_buf + r + 4u) = v.hi;
    }
}

kernel void k_dec_attn_qkvg(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    coherent device half  *kv_cache  [[buffer(2)]],
    device const uint     *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device const float *norm_buf  = (coherent device const float *)(scratch + OFF_NORM);
    coherent device float *work_buf        = (coherent device float *)(scratch + OFF_WORK);

    uint tile = tgid * 2u + uint(sg_id);
    if (tile >= 386u) return;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    coherent device const float *xp = norm_buf;
    coherent device const float *xb = norm_buf + 2048u;

    if (tile < 256u) {
        uint r = tile * 8u;
        device const BlockQ4_0 *wq = (device const BlockQ4_0 *)(gguf_base + ulong(ld.op0_off)) + ulong(r) * 64ul;
        Float8 v = q4_mv_8rows_k2048(wq, xp, xb, lane);
        if (lane == 0u) {
            *(coherent device float4 *)(work_buf + r + 0u) = v.lo;
            *(coherent device float4 *)(work_buf + r + 4u) = v.hi;
        }
    } else if (tile < 320u) {
        uint r = (tile - 256u) * 8u;
        device const BlockQ4_0 *wk = (device const BlockQ4_0 *)(gguf_base + ulong(ld.op1_off)) + ulong(r) * 64ul;
        Float8 v = q4_mv_8rows_k2048(wk, xp, xb, lane);
        if (lane == 0u) {
            *(coherent device float4 *)(work_buf + 2048u + r + 0u) = v.lo;
            *(coherent device float4 *)(work_buf + 2048u + r + 4u) = v.hi;
        }
    } else if (tile < 384u) {
        uint r = (tile - 320u) * 8u;
        device const BlockQ4_0 *wv = (device const BlockQ4_0 *)(gguf_base + ulong(ld.op2_off)) + ulong(r) * 64ul;
        Float8 v = q4_mv_8rows_k2048(wv, xp, xb, lane);
        if (lane == 0u) {
            bool is_swa = (ld.kind == LAYER_ATTN_SWA);
            uint pos = ctrl->base_pos;
            ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
            coherent device half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
            coherent device half *v_cache_layer = is_swa
                ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
                : (kv_cache    + (ulong(ld.state_idx) * 2ul + 1ul) * kv_layer_stride);
            ulong wslot = is_swa ? ulong(pos & SWA_RING_MASK) : ulong(pos);
            *(coherent device half4 *)(v_cache_layer + wslot * ulong(D_KV) + r + 0u) = half4(v.lo);
            *(coherent device half4 *)(v_cache_layer + wslot * ulong(D_KV) + r + 4u) = half4(v.hi);
        }
    } else {
        uint r = (tile - 384u) * 8u;
        device const BlockQ4_0 *wg = (device const BlockQ4_0 *)(gguf_base + ulong(ld.op4_off)) + ulong(r) * 64ul;
        Float8 v = q4_mv_8rows_k2048(wg, xp, xb, lane);
        if (lane == 0u) {
            *(coherent device float4 *)(work_buf + 2560u + r + 0u) = 1.0f / (1.0f + fast::exp(-v.lo));
            *(coherent device float4 *)(work_buf + 2560u + r + 4u) = 1.0f / (1.0f + fast::exp(-v.hi));
        }
    }
}

kernel void k_dec_attn_fused(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    coherent device half  *kv_cache  [[buffer(2)]],
    device const uint     *il_ptr    [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device float *norm_buf        = (coherent device float *)(scratch + OFF_NORM);
    coherent device const float *work_buf  = (coherent device const float *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint h     = tgid;
    const uint kv_h  = h >> 2u;
    const uint pos   = ctrl->base_pos;
    const float eps  = ctrl->rms_eps;
    const bool is_swa = (ld.kind == LAYER_ATTN_SWA);

    ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
    coherent device half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
    coherent device half *k_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 0ul) * kv_layer_stride);
    coherent device const half *v_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 1ul) * kv_layer_stride);
    ulong wslot = is_swa ? ulong(pos & SWA_RING_MASK) : ulong(pos);

    threadgroup float q_sram[128];
    threadgroup half  k_pos_sram[128];
    threadgroup float part_m[8];
    threadgroup float part_l[8];
    threadgroup float4 part_acc[8 * 32];

    if (sg_id < 2u) {
        bool is_q = (sg_id == 0u);
        uint src_off = is_q ? (h * 128u) : (2048u + kv_h * 128u);
        device const float *nw = (device const float *)(gguf_base + ulong(is_q ? ld.op5_off : ld.op6_off));

        uint i0 = lane, i1 = lane + 32u;
        float a0 = work_buf[src_off + i0], a1 = work_buf[src_off + i1];
        float b0 = work_buf[src_off + i0 + 64u], b1 = work_buf[src_off + i1 + 64u];
        float inv_rms = rsqrt(simd_sum(a0*a0 + a1*a1 + b0*b0 + b1*b1) * (1.0f / 128.0f) + eps);
        a0 = a0 * inv_rms * nw[i0]; a1 = a1 * inv_rms * nw[i1];
        b0 = b0 * inv_rms * nw[i0 + 64u]; b1 = b1 * inv_rms * nw[i1 + 64u];

        if (is_swa) {
            float ang0 = float(pos) * ctrl->inv_freq_swa[i0], ang1 = float(pos) * ctrl->inv_freq_swa[i1];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0), c1 = precise::cos(ang1), s1 = precise::sin(ang1);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0, ra1 = a1*c1 - b1*s1, rb1 = b1*c1 + a1*s1;
            a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
        } else {
            float ang0 = float(pos) * ctrl->inv_freq_global[i0];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0;
            a0 = ra0; b0 = rb0;
        }

        if (is_q) {
            q_sram[i0] = a0; q_sram[i1] = a1;
            q_sram[i0 + 64u] = b0; q_sram[i1 + 64u] = b1;
        } else {
            k_pos_sram[i0] = half(a0); k_pos_sram[i1] = half(a1);
            k_pos_sram[i0 + 64u] = half(b0); k_pos_sram[i1 + 64u] = half(b1);
            if ((h & 3u) == 0u) {
                coherent device half *k_dst = k_cache_layer + wslot * ulong(D_KV) + kv_h * 128u;
                k_dst[i0] = half(a0); k_dst[i1] = half(a1);
                k_dst[i0 + 64u] = half(b0); k_dst[i1 + 64u] = half(b1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint start_t = (is_swa && pos >= SWA_WINDOW) ? (pos - (SWA_WINDOW - 1u)) : 0u;
    float4 q4 = (*(threadgroup const float4 *)(q_sram + lane * 4u)) * 0.08838834764831845f;
    float m_i = -1e30f, l_i = 0.0f;
    float4 acc4 = float4(0.0f);

    for (uint t = start_t + sg_id; t < pos; t += 8u) {
        ulong t_slot = is_swa ? ulong(t & SWA_RING_MASK) : ulong(t);
        ulong kv_off = t_slot * ulong(D_KV) + kv_h * 128u + lane * 4u;
        float score = simd_sum(dot(q4, float4(*(coherent device const half4 *)(k_cache_layer + kv_off))));
        float m_new = max(m_i, score);
        float alpha = (l_i == 0.0f) ? 0.0f : fast::exp(m_i - m_new);
        float beta  = fast::exp(score - m_new);
        l_i = l_i * alpha + beta;
        acc4 = acc4 * alpha + beta * float4(*(coherent device const half4 *)(v_cache_layer + kv_off));
        m_i = m_new;
    }
    if (sg_id == 0u) {
        float score = simd_sum(dot(q4, float4(*(threadgroup const half4 *)(k_pos_sram + lane * 4u))));
        float m_new = max(m_i, score);
        float alpha = (l_i == 0.0f) ? 0.0f : fast::exp(m_i - m_new);
        float beta  = fast::exp(score - m_new);
        l_i = l_i * alpha + beta;
        ulong v_off = wslot * ulong(D_KV) + kv_h * 128u + lane * 4u;
        acc4 = acc4 * alpha + beta * float4(*(coherent device const half4 *)(v_cache_layer + v_off));
        m_i = m_new;
    }

    if (lane == 0u) { part_m[sg_id] = m_i; part_l[sg_id] = l_i; }
    part_acc[sg_id * 32u + lane] = acc4;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_all = -1e30f;
        for (uint s = 0u; s < 8u; ++s) {
            if (part_l[s] > 0.0f) m_all = max(m_all, part_m[s]);
        }
        float l_all = 0.0f;
        float4 out4 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            float ls = part_l[s];
            if (ls > 0.0f) {
                float ws = fast::exp(part_m[s] - m_all);
                l_all += ls * ws;
                out4 += part_acc[s * 32u + lane] * ws;
            }
        }
        float scale_g = (l_all > 0.0f) ? (work_buf[2560u + h] / l_all) : 0.0f;
        *(threadgroup float4 *)(q_sram + lane * 4u) = out4 * scale_g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 128u) {
        uint gd = h * 128u + lid;
        norm_buf[gd] = q_sram[lid] * q4_prescale_factor(gd & 31u);
    }
    if (lid < 8u) {
        uint blk_local = lid >> 1u;
        uint sub       = lid & 1u;
        uint b0 = blk_local * 32u + sub * 8u;
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) s += q_sram[b0 + j] + q_sram[b0 + 16u + j];
        norm_buf[2048u + h * 8u + lid] = -8.0f * s;
    }
}

kernel void k_dec_attn_gqa_split(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    coherent device half  *kv_cache  [[buffer(2)]],
    device const uint     *il_ptr    [[buffer(4)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device float *work_buf        = (coherent device float *)(scratch + OFF_WORK);

    const uint kv_h     = tgid >> 4u;
    const uint split_id = tgid & 15u;
    const uint stripe   = split_id * 4u + sg_id;
    const uint h_base   = kv_h * 4u;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint pos    = ctrl->base_pos;
    const float eps   = ctrl->rms_eps;
    const bool is_swa = (ld.kind == LAYER_ATTN_SWA);
    const uint start_t = (is_swa && pos >= SWA_WINDOW) ? (pos - (SWA_WINDOW - 1u)) : 0u;

    ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
    coherent device half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
    coherent device half *k_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 0ul) * kv_layer_stride);
    coherent device const half *v_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 1ul) * kv_layer_stride);
    ulong wslot = is_swa ? ulong(pos & SWA_RING_MASK) : ulong(pos);

    threadgroup float  pm[4][4];
    threadgroup float  pl[4][4];
    threadgroup float4 pacc[4][4 * 32];

    threadgroup float *q_sram_sg  = (threadgroup float *)(&pacc[sg_id][0]);
    threadgroup float *k_pos_sram = (threadgroup float *)(&pacc[0][32]);

    {
        uint qh = h_base + sg_id;
        uint q_off = qh * 128u;
        device const float *qnw = (device const float *)(gguf_base + ulong(ld.op5_off));
        uint i0 = lane, i1 = lane + 32u;
        float a0 = work_buf[q_off + i0],       a1 = work_buf[q_off + i1];
        float b0 = work_buf[q_off + i0 + 64u], b1 = work_buf[q_off + i1 + 64u];
        float inv_rms = rsqrt(simd_sum(a0*a0 + a1*a1 + b0*b0 + b1*b1) * (1.0f / 128.0f) + eps);
        a0 = a0 * inv_rms * qnw[i0];       a1 = a1 * inv_rms * qnw[i1];
        b0 = b0 * inv_rms * qnw[i0 + 64u]; b1 = b1 * inv_rms * qnw[i1 + 64u];

        if (is_swa) {
            float ang0 = float(pos) * ctrl->inv_freq_swa[i0], ang1 = float(pos) * ctrl->inv_freq_swa[i1];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0), c1 = precise::cos(ang1), s1 = precise::sin(ang1);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0, ra1 = a1*c1 - b1*s1, rb1 = b1*c1 + a1*s1;
            a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
        } else {
            float ang0 = float(pos) * ctrl->inv_freq_global[i0];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0;
            a0 = ra0; b0 = rb0;
        }
        const float q_scale = 0.08838834764831845f;
        q_sram_sg[i0]       = a0 * q_scale;
        q_sram_sg[i1]       = a1 * q_scale;
        q_sram_sg[i0 + 64u] = b0 * q_scale;
        q_sram_sg[i1 + 64u] = b1 * q_scale;
    }

    if (split_id == 0u && sg_id == 0u) {
        uint k_off = 2048u + kv_h * 128u;
        device const float *knw = (device const float *)(gguf_base + ulong(ld.op6_off));
        uint i0 = lane, i1 = lane + 32u;
        float a0 = work_buf[k_off + i0],       a1 = work_buf[k_off + i1];
        float b0 = work_buf[k_off + i0 + 64u], b1 = work_buf[k_off + i1 + 64u];
        float inv_rms = rsqrt(simd_sum(a0*a0 + a1*a1 + b0*b0 + b1*b1) * (1.0f / 128.0f) + eps);
        a0 = a0 * inv_rms * knw[i0];       a1 = a1 * inv_rms * knw[i1];
        b0 = b0 * inv_rms * knw[i0 + 64u]; b1 = b1 * inv_rms * knw[i1 + 64u];

        if (is_swa) {
            float ang0 = float(pos) * ctrl->inv_freq_swa[i0], ang1 = float(pos) * ctrl->inv_freq_swa[i1];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0), c1 = precise::cos(ang1), s1 = precise::sin(ang1);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0, ra1 = a1*c1 - b1*s1, rb1 = b1*c1 + a1*s1;
            a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
        } else {
            float ang0 = float(pos) * ctrl->inv_freq_global[i0];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0;
            a0 = ra0; b0 = rb0;
        }
        coherent device half *k_dst = k_cache_layer + wslot * ulong(D_KV) + kv_h * 128u;
        half ha0 = half(a0), ha1 = half(a1), hb0 = half(b0), hb1 = half(b1);
        k_dst[i0] = ha0;       k_dst[i1] = ha1;
        k_dst[i0 + 64u] = hb0; k_dst[i1 + 64u] = hb1;
        k_pos_sram[i0]       = float(ha0);
        k_pos_sram[i1]       = float(ha1);
        k_pos_sram[i0 + 64u] = float(hb0);
        k_pos_sram[i1 + 64u] = float(hb1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 q0 = *((threadgroup const float4 *)(&pacc[0][0]) + lane);
    float4 q1 = *((threadgroup const float4 *)(&pacc[1][0]) + lane);
    float4 q2 = *((threadgroup const float4 *)(&pacc[2][0]) + lane);
    float4 q3 = *((threadgroup const float4 *)(&pacc[3][0]) + lane);

    float m0 = -1e30f, l0 = 0.0f; float4 acc0 = float4(0.0f);
    float m1 = -1e30f, l1 = 0.0f; float4 acc1 = float4(0.0f);
    float m2 = -1e30f, l2 = 0.0f; float4 acc2 = float4(0.0f);
    float m3 = -1e30f, l3 = 0.0f; float4 acc3 = float4(0.0f);

    for (uint t = start_t + stripe; t < pos; t += 64u) {
        ulong t_slot = is_swa ? ulong(t & SWA_RING_MASK) : ulong(t);
        ulong kv_off = t_slot * ulong(D_KV) + kv_h * 128u + lane * 4u;
        float4 k4 = float4(*(coherent device const half4 *)(k_cache_layer + kv_off));
        float4 v4 = float4(*(coherent device const half4 *)(v_cache_layer + kv_off));

        float sc0 = simd_sum(dot(q0, k4));
        float sc1 = simd_sum(dot(q1, k4));
        float sc2 = simd_sum(dot(q2, k4));
        float sc3 = simd_sum(dot(q3, k4));

        float mn0 = max(m0, sc0); float al0 = (l0 == 0.0f) ? 0.0f : fast::exp(m0 - mn0); float bt0 = fast::exp(sc0 - mn0);
        l0 = l0 * al0 + bt0; acc0 = acc0 * al0 + bt0 * v4; m0 = mn0;

        float mn1 = max(m1, sc1); float al1 = (l1 == 0.0f) ? 0.0f : fast::exp(m1 - mn1); float bt1 = fast::exp(sc1 - mn1);
        l1 = l1 * al1 + bt1; acc1 = acc1 * al1 + bt1 * v4; m1 = mn1;

        float mn2 = max(m2, sc2); float al2 = (l2 == 0.0f) ? 0.0f : fast::exp(m2 - mn2); float bt2 = fast::exp(sc2 - mn2);
        l2 = l2 * al2 + bt2; acc2 = acc2 * al2 + bt2 * v4; m2 = mn2;

        float mn3 = max(m3, sc3); float al3 = (l3 == 0.0f) ? 0.0f : fast::exp(m3 - mn3); float bt3 = fast::exp(sc3 - mn3);
        l3 = l3 * al3 + bt3; acc3 = acc3 * al3 + bt3 * v4; m3 = mn3;
    }

    if (split_id == 0u && sg_id == 0u) {
        float4 k4 = *(threadgroup const float4 *)(k_pos_sram + lane * 4u);
        float4 v4 = float4(*(coherent device const half4 *)(v_cache_layer + wslot * ulong(D_KV) + kv_h * 128u + lane * 4u));

        float sc0 = simd_sum(dot(q0, k4));
        float sc1 = simd_sum(dot(q1, k4));
        float sc2 = simd_sum(dot(q2, k4));
        float sc3 = simd_sum(dot(q3, k4));

        float mn0 = max(m0, sc0); float al0 = (l0 == 0.0f) ? 0.0f : fast::exp(m0 - mn0); float bt0 = fast::exp(sc0 - mn0);
        l0 = l0 * al0 + bt0; acc0 = acc0 * al0 + bt0 * v4; m0 = mn0;

        float mn1 = max(m1, sc1); float al1 = (l1 == 0.0f) ? 0.0f : fast::exp(m1 - mn1); float bt1 = fast::exp(sc1 - mn1);
        l1 = l1 * al1 + bt1; acc1 = acc1 * al1 + bt1 * v4; m1 = mn1;

        float mn2 = max(m2, sc2); float al2 = (l2 == 0.0f) ? 0.0f : fast::exp(m2 - mn2); float bt2 = fast::exp(sc2 - mn2);
        l2 = l2 * al2 + bt2; acc2 = acc2 * al2 + bt2 * v4; m2 = mn2;

        float mn3 = max(m3, sc3); float al3 = (l3 == 0.0f) ? 0.0f : fast::exp(m3 - mn3); float bt3 = fast::exp(sc3 - mn3);
        l3 = l3 * al3 + bt3; acc3 = acc3 * al3 + bt3 * v4; m3 = mn3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        pm[0][sg_id] = m0; pl[0][sg_id] = l0;
        pm[1][sg_id] = m1; pl[1][sg_id] = l1;
        pm[2][sg_id] = m2; pl[2][sg_id] = l2;
        pm[3][sg_id] = m3; pl[3][sg_id] = l3;
    }
    pacc[0][sg_id * 32u + lane] = acc0;
    pacc[1][sg_id * 32u + lane] = acc1;
    pacc[2][sg_id * 32u + lane] = acc2;
    pacc[3][sg_id * 32u + lane] = acc3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint qh = h_base + sg_id;
    float m_all = -1e30f;
    for (uint s = 0u; s < 4u; ++s) {
        if (pl[sg_id][s] > 0.0f) m_all = max(m_all, pm[sg_id][s]);
    }
    float l_all = 0.0f;
    float4 out4 = float4(0.0f);
    for (uint s = 0u; s < 4u; ++s) {
        float ls = pl[sg_id][s];
        if (ls > 0.0f) {
            float ws = fast::exp(pm[sg_id][s] - m_all);
            l_all += ls * ws;
            out4  += pacc[sg_id][s * 32u + lane] * ws;
        }
    }

    coherent device float  *split_ml  = work_buf + 4096u;
    coherent device float4 *split_acc = (coherent device float4 *)(work_buf + 4608u);
    uint idx = qh * 16u + split_id;
    if (lane == 0u) {
        split_ml[idx * 2u + 0u] = m_all;
        split_ml[idx * 2u + 1u] = l_all;
    }
    split_acc[idx * 32u + lane] = out4;
}

kernel void k_dec_attn_gqa_reduce(
    coherent device uchar *scratch [[buffer(1)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    coherent device float *norm_buf          = (coherent device float *)(scratch + OFF_NORM);
    coherent device const float *work_buf    = (coherent device const float *)(scratch + OFF_WORK);
    coherent device const float *split_ml    = work_buf + 4096u;
    coherent device const float4 *split_acc  = (coherent device const float4 *)(work_buf + 4608u);

    uint qh = tgid * 8u + sg_id;
    threadgroup float q_sram[8 * 128];
    threadgroup float *hs = q_sram + sg_id * 128u;

    float m_all = -1e30f;
    for (uint sp = 0u; sp < 16u; ++sp) {
        uint idx = qh * 16u + sp;
        if (split_ml[idx * 2u + 1u] > 0.0f) m_all = max(m_all, split_ml[idx * 2u + 0u]);
    }
    float l_all = 0.0f;
    float4 out4 = float4(0.0f);
    for (uint sp = 0u; sp < 16u; ++sp) {
        uint idx = qh * 16u + sp;
        float ls = split_ml[idx * 2u + 1u];
        if (ls > 0.0f) {
            float ws = fast::exp(split_ml[idx * 2u + 0u] - m_all);
            l_all += ls * ws;
            out4  += split_acc[idx * 32u + lane] * ws;
        }
    }
    float scale_g = (l_all > 0.0f) ? (work_buf[2560u + qh] / l_all) : 0.0f;
    *(threadgroup float4 *)(hs + lane * 4u) = out4 * scale_g;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = lane; d < 128u; d += 32u) {
        uint gd = qh * 128u + d;
        norm_buf[gd] = hs[d] * q4_prescale_factor(gd & 31u);
    }
    if (lane < 8u) {
        uint blk_local = lane >> 1u;
        uint sub       = lane & 1u;
        uint b0 = blk_local * 32u + sub * 8u;
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) s += hs[b0 + j] + hs[b0 + 16u + j];
        norm_buf[2048u + qh * 8u + lane] = -8.0f * s;
    }
}

kernel void k_dec_post_attn_prenorm(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    device const uint     *il_ptr    [[buffer(4)]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device float *res_a           = (coherent device float *)(scratch + OFF_RES);
    coherent device float *norm_buf        = (coherent device float *)(scratch + OFF_NORM);
    coherent device const float *work_buf  = (coherent device const float *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float *pw = (device const float *)(gguf_base + ulong(ld.post_attn_norm_off));
    device const float *fw = (device const float *)(gguf_base + ulong(ld.ffn_norm_off));
    float eps = ctrl->rms_eps;

    threadgroup float red[8];

    uint base = lid * 8u;
    float4 w0 = *(coherent device const float4 *)(work_buf + base + 0u);
    float4 w1 = *(coherent device const float4 *)(work_buf + base + 4u);
    float sq1 = simd_sum(dot(w0, w0) + dot(w1, w1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 r0  = *(coherent device const float4 *)(res_a + base + 0u);
    float4 r1  = *(coherent device const float4 *)(res_a + base + 4u);
    float4 pw0 = *(device const float4 *)(pw + base + 0u);
    float4 pw1 = *(device const float4 *)(pw + base + 4u);
    float4 xn0 = r0 + w0 * inv1 * pw0;
    float4 xn1 = r1 + w1 * inv1 * pw1;
    *(coherent device float4 *)(res_a + base + 0u) = xn0;
    *(coherent device float4 *)(res_a + base + 4u) = xn1;

    float sq2 = simd_sum(dot(xn0, xn0) + dot(xn1, xn1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = red[0];

    float4 fw0 = *(device const float4 *)(fw + base + 0u);
    float4 fw1 = *(device const float4 *)(fw + base + 4u);
    write_prescaled_reg8(xn0 * inv2 * fw0, xn1 * inv2 * fw1, norm_buf, lid);
}

kernel void k_dec_swiglu_gate_up(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    device const uint     *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device const float *norm_buf  = (coherent device const float *)(scratch + OFF_NORM);
    coherent device half *hb_half          = (coherent device half *)(scratch + OFF_WORK);

    uint r = (tgid * 2u + uint(sg_id)) * 4u;
    if (r >= D_FFN) return;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const BlockQ4_0 *wg_base = (device const BlockQ4_0 *)(gguf_base + ulong(ld.ffn_gate_off)) + ulong(r) * 64ul;
    device const BlockQ4_0 *wu_base = (device const BlockQ4_0 *)(gguf_base + ulong(ld.ffn_up_off))   + ulong(r) * 64ul;

    const uint ix  = uint(lane) >> 1u;
    const uint sub = uint(lane) & 1u;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    coherent device const float *x_pre  = norm_buf;
    coherent device const float *x_bsum = norm_buf + 2048u;

    #pragma clang loop unroll(full)
    for (uint ib = ix; ib < 64u; ib += 16u) {
        coherent device const float *yb = x_pre + ib * 32u + sub * 8u;
        float4 yl0 = *(coherent device const float4 *)(yb + 0u);
        float4 yl1 = *(coherent device const float4 *)(yb + 4u);
        float4 yh0 = *(coherent device const float4 *)(yb + 16u);
        float4 yh1 = *(coherent device const float4 *)(yb + 20u);
        float bsum = x_bsum[ib * 2u + sub];

        #define SW_DOT(WP, SUMF) { \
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
        SW_DOT((wg_base + 0ul * 64ul), g0) SW_DOT((wg_base + 1ul * 64ul), g1)
        SW_DOT((wg_base + 2ul * 64ul), g2) SW_DOT((wg_base + 3ul * 64ul), g3)
        SW_DOT((wu_base + 0ul * 64ul), u0) SW_DOT((wu_base + 1ul * 64ul), u1)
        SW_DOT((wu_base + 2ul * 64ul), u2) SW_DOT((wu_base + 3ul * 64ul), u3)
        #undef SW_DOT
    }
    float4 gv = float4(simd_sum(g0), simd_sum(g1), simd_sum(g2), simd_sum(g3));
    float4 uv = float4(simd_sum(u0), simd_sum(u1), simd_sum(u2), simd_sum(u3));
    if (lane == 0u) {
        *(coherent device half4 *)(hb_half + r) = half4((gv / (1.0f + fast::exp(-gv))) * uv);
    }
}

kernel void k_dec_ffn_down(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    device const uint     *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device float *norm_buf        = (coherent device float *)(scratch + OFF_NORM);
    coherent device const half *hb_half    = (coherent device const half *)(scratch + OFF_WORK);

    uint r = (tgid * 2u + uint(sg_id)) * 8u;
    if (r >= D_MODEL) return;

    const uint il = *il_ptr;
    device const BlockQ4_0 *wd = (device const BlockQ4_0 *)(gguf_base + ulong(ctrl->layers[il].ffn_down_off)) + ulong(r) * 240ul;
    device const BlockQ4_0 *w0 = wd + 0ul * 240ul, *w1 = wd + 1ul * 240ul;
    device const BlockQ4_0 *w2 = wd + 2ul * 240ul, *w3 = wd + 3ul * 240ul;
    device const BlockQ4_0 *w4 = wd + 4ul * 240ul, *w5 = wd + 5ul * 240ul;
    device const BlockQ4_0 *w6 = wd + 6ul * 240ul, *w7 = wd + 7ul * 240ul;

    const uint ix  = uint(lane) >> 1u;
    const uint sub = uint(lane) & 1u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    for (uint ib = ix; ib < 240u; ib += 16u) {
        coherent device const half *hb_p = hb_half + ib * 32u + sub * 8u;
        float4 rl0 = float4(*(coherent device const half4 *)(hb_p + 0u));
        float4 rl1 = float4(*(coherent device const half4 *)(hb_p + 4u));
        float4 rh0 = float4(*(coherent device const half4 *)(hb_p + 16u));
        float4 rh1 = float4(*(coherent device const half4 *)(hb_p + 20u));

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
        *(coherent device float4 *)(norm_buf + r + 0u) = lo;
        *(coherent device float4 *)(norm_buf + r + 4u) = hi;
    }
}

kernel void k_dec_post_ffn_prenorm(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    device const uint     *il_ptr    [[buffer(4)]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device float *res_a           = (coherent device float *)(scratch + OFF_RES);
    coherent device float *norm_buf        = (coherent device float *)(scratch + OFF_NORM);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    uint next_off = (il + 1u < N_LAYERS) ? ctrl->layers[il + 1u].attn_norm_off : ctrl->out_norm_off;
    device const float *pfw = (device const float *)(gguf_base + ulong(ld.post_ffn_norm_off));
    device const float *nxw = (device const float *)(gguf_base + ulong(next_off));
    float eps = ctrl->rms_eps;

    threadgroup float red[8];

    uint base = lid * 8u;
    float4 n0 = *(coherent device const float4 *)(norm_buf + base + 0u);
    float4 n1 = *(coherent device const float4 *)(norm_buf + base + 4u);
    float sq1 = simd_sum(dot(n0, n0) + dot(n1, n1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 r0   = *(coherent device const float4 *)(res_a + base + 0u);
    float4 r1   = *(coherent device const float4 *)(res_a + base + 4u);
    float4 pfw0 = *(device const float4 *)(pfw + base + 0u);
    float4 pfw1 = *(device const float4 *)(pfw + base + 4u);
    float4 xn0  = r0 + n0 * inv1 * pfw0;
    float4 xn1  = r1 + n1 * inv1 * pfw1;
    *(coherent device float4 *)(res_a + base + 0u) = xn0;
    *(coherent device float4 *)(res_a + base + 4u) = xn1;

    float sq2 = simd_sum(dot(xn0, xn0) + dot(xn1, xn1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = red[0];

    float4 nxw0 = *(device const float4 *)(nxw + base + 0u);
    float4 nxw1 = *(device const float4 *)(nxw + base + 4u);
    float4 y0   = xn0 * inv2 * nxw0;
    float4 y1   = xn1 * inv2 * nxw1;

    if (il + 1u < N_LAYERS) {
        write_prescaled_reg8(y0, y1, norm_buf, lid);
    } else {
        coherent device half *sx_h = (coherent device half *)(scratch + OFF_LM_SXH);
        *(coherent device half4 *)(sx_h + base + 0u) = half4(y0);
        *(coherent device half4 *)(sx_h + base + 4u) = half4(y1);
    }
}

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

// 1024-SIMDgroup (256 TGs x 128 thr) SRAM-Cached Q6_K LM-Head with Zero-Shadowing Exact Top-K!
kernel void k_dec_q6k_lmhead(
    device const uchar    *gguf_base [[buffer(0)]],
    coherent device uchar *scratch   [[buffer(1)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    coherent device const KernelCtrl *ctrl = (coherent device const KernelCtrl *)(scratch);
    coherent device const half *sx_h       = (coherent device const half *)(scratch + OFF_LM_SXH);
    coherent device TopKPair *cand_buf     = (coherent device TopKPair *)(scratch + OFF_WORK);

    threadgroup half     sx_sram[D_MODEL];
    threadgroup TopKPair sg_topk[4][64];

    for (uint i = lid * 4u; i < D_MODEL; i += 512u) {
        *(threadgroup half4 *)(sx_sram + i) = *(coherent device const half4 *)(sx_h + i);
    }

    const uint K = (ctrl->temp > 1e-6f && ctrl->top_k > 1u) ? min(ctrl->top_k, 64u) : 1u;
    if (K > 1u) {
        for (uint j = uint(lane); j < K; j += 32u) {
            sg_topk[sg_id][j] = { -1e30f, 124900u };
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_global  = tgid * 4u + uint(sg_id);
    const uint n_sg_total = 1024u;

    device const uchar *emb_base = gguf_base + ulong(ctrl->tok_embd_off);
    const uint n_rec    = min(ctrl->n_recent, 64u);
    const float rep_pen = ctrl->repeat_penalty;

    float b0v = -1e30f;
    uint  b0i = 124900u;
    float kth_val = -1e30f;

    const uint half_idx = uint(lane) >> 4u;
    const uint l16      = uint(lane) & 15u;
    const uint is_idx   = l16 >> 3u;
    const uint n_quads  = (N_VOCAB_ACTIVE + 3u) >> 2u;

    for (uint quad_idx = sg_global; quad_idx < n_quads; quad_idx += n_sg_total) {
        uint vid0 = quad_idx * 4u;
        uint vid1 = min(vid0 + 1u, N_VOCAB_ACTIVE - 1u);
        uint vid2 = min(vid0 + 2u, N_VOCAB_ACTIVE - 1u);
        uint vid3 = min(vid0 + 3u, N_VOCAB_ACTIVE - 1u);

        device const BlockQ6_K *r0 = (device const BlockQ6_K *)(emb_base + ulong(vid0) * 1680ul);
        device const BlockQ6_K *r1 = (device const BlockQ6_K *)(emb_base + ulong(vid1) * 1680ul);
        device const BlockQ6_K *r2 = (device const BlockQ6_K *)(emb_base + ulong(vid2) * 1680ul);
        device const BlockQ6_K *r3 = (device const BlockQ6_K *)(emb_base + ulong(vid3) * 1680ul);

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        for (uint sb = 0u; sb < 8u; ++sb) {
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
                device const char *sc = b.scales + half_idx * 8u + is_idx; \
                uint u0_0 = (ql0 & 0x000Fu)        | ((qh & 0x0003u) << 4u); \
                uint u0_1 = ((ql0 >> 8u)  & 0x0Fu) | ((qh >> 4u)     & 0x30u); \
                uint u1_0 = (ql1 & 0x000Fu)        | ((qh << 2u)     & 0x30u); \
                uint u1_1 = ((ql1 >> 8u)  & 0x0Fu) | ((qh >> 6u)     & 0x30u); \
                uint u2_0 = ((ql0 >> 4u)  & 0x0Fu) | (qh             & 0x30u); \
                uint u2_1 = (ql0 >> 12u)           | ((qh >> 8u)     & 0x30u); \
                uint u3_0 = ((ql1 >> 4u)  & 0x0Fu) | ((qh >> 2u)     & 0x30u); \
                uint u3_1 = (ql1 >> 12u)           | ((qh >> 10u)    & 0x30u); \
                ACC += float(b.d) * ( \
                    float(sc[0]) * (float(u0_0) * xg0.x + float(u0_1) * xg0.y + bias0) + \
                    float(sc[2]) * (float(u1_0) * xg1.x + float(u1_1) * xg1.y + bias1) + \
                    float(sc[4]) * (float(u2_0) * xg2.x + float(u2_1) * xg2.y + bias2) + \
                    float(sc[6]) * (float(u3_0) * xg3.x + float(u3_1) * xg3.y + bias3)); \
            }
            Q6_LM_DOT(r0, sum0)
            Q6_LM_DOT(r1, sum1)
            Q6_LM_DOT(r2, sum2)
            Q6_LM_DOT(r3, sum3)
            #undef Q6_LM_DOT
        }

        float lg0 = simd_sum(sum0), lg1 = simd_sum(sum1), lg2 = simd_sum(sum2), lg3 = simd_sum(sum3);
        if (lane == 0u) {
            if (rep_pen != 1.0f && n_rec > 0u) {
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
                if (lg0 > b0v) { b0v = lg0; b0i = vid0; }
                if (vid1 != vid0 && lg1 > b0v) { b0v = lg1; b0i = vid1; }
                if (vid2 != vid1 && lg2 > b0v) { b0v = lg2; b0i = vid2; }
                if (vid3 != vid2 && lg3 > b0v) { b0v = lg3; b0i = vid3; }
            } else {
                topk_heap_push(sg_topk[sg_id], K, lg0, vid0, kth_val);
                if (vid1 != vid0) topk_heap_push(sg_topk[sg_id], K, lg1, vid1, kth_val);
                if (vid2 != vid1) topk_heap_push(sg_topk[sg_id], K, lg2, vid2, kth_val);
                if (vid3 != vid2) topk_heap_push(sg_topk[sg_id], K, lg3, vid3, kth_val);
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
        sg_topk[sg_id][j] = { -1e30f, 124900u };
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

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
// PART 2: Prefill (`B <= 32`) uzu-Style Register-Direct `sgr4` MMA (`1x` Weight Load!)
// + L1D-Cached `device` Loads + Pre-Transposed `sb_T` SRAM (`transpose = FALSE`)
// + Zero-Spill Compile-Time `Split-K = 4` `simdgroup_barrier` (`128` TGs, 5.0 KB = 6 TGs/core)
// + 4-Token Cooperative GQA FlashAttention-2 (`2x` Less KV DRAM Traffic)!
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

inline void load_sbt_128thr_pad40(
    device const half *src_h,
    uint src_stride,
    uint k_base,
    uint B,
    threadgroup half *sb_T,
    ushort tiitg
) {
    uint tok = uint(tiitg) >> 2u;        // 0..31
    uint k16 = (uint(tiitg) & 3u) * 16u; // 0, 16, 32, 48
    threadgroup half *st = sb_T + k16 * PRE_SBT_STRIDE + tok;
    if (tok < B) {
        device const half *sp = src_h + tok * src_stride + k_base + k16;
        half4 v0 = *(device const half4 *)(sp + 0u);
        half4 v1 = *(device const half4 *)(sp + 4u);
        half4 v2 = *(device const half4 *)(sp + 8u);
        half4 v3 = *(device const half4 *)(sp + 12u);
        st[0u  * PRE_SBT_STRIDE] = v0.x; st[1u  * PRE_SBT_STRIDE] = v0.y; st[2u  * PRE_SBT_STRIDE] = v0.z; st[3u  * PRE_SBT_STRIDE] = v0.w;
        st[4u  * PRE_SBT_STRIDE] = v1.x; st[5u  * PRE_SBT_STRIDE] = v1.y; st[6u  * PRE_SBT_STRIDE] = v1.z; st[7u  * PRE_SBT_STRIDE] = v1.w;
        st[8u  * PRE_SBT_STRIDE] = v2.x; st[9u  * PRE_SBT_STRIDE] = v2.y; st[10u * PRE_SBT_STRIDE] = v2.z; st[11u * PRE_SBT_STRIDE] = v2.w;
        st[12u * PRE_SBT_STRIDE] = v3.x; st[13u * PRE_SBT_STRIDE] = v3.y; st[14u * PRE_SBT_STRIDE] = v3.z; st[15u * PRE_SBT_STRIDE] = v3.w;
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            st[j * PRE_SBT_STRIDE] = 0.0h;
        }
    }
}

// Coalesced `Split-K = 2` 32-Row MMA (`97` TGs = `4.85` waves = 97% wave utilization for `k_pre_attn_qkvg_mm`!)
template <uint NT>
inline void run_q4_mm_32x32_sgr4_nt(
    device const BlockQ4_0 *w_base,
    uint r0,
    uint r_limit,
    device const half *src_h,
    uint src_stride,
    device bfloat *dst_bf,
    uint dst_stride,
    device half *v_cache_layer,
    uint base_pos,
    bool is_swa,
    uint B,
    threadgroup half *sb_all,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    const uint k_half = uint(sgitg) >> 1u;
    const uint sg_sub = uint(sgitg) & 1u;
    const uint r_warp = r0 + sg_sub * 16u;
    const bool active = (r_warp < r_limit);
    const uint r_in_8 = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair  = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);

    threadgroup half *sb_T = sb_all + k_half * (32u * PRE_SBT_STRIDE);
    const uint blk_start = k_half * 32u;
    const uint blk_end   = blk_start + 32u;

    device const BlockQ4_0 *wb0 = active ? (w_base + ulong(r_warp + 0u + r_in_8) * 64ul) : nullptr;
    device const BlockQ4_0 *wb1 = active ? (w_base + ulong(r_warp + 8u + r_in_8) * 64ul) : nullptr;

    simdgroup_float8x8 mc0[NT], mc1[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        mc0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mc1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    PrefQ4 pw0 = active ? load_pref_q4(wb0 + blk_start, qpair) : PrefQ4{ 0.0h, 0u, 0u };
    PrefQ4 pw1 = active ? load_pref_q4(wb1 + blk_start, qpair) : PrefQ4{ 0.0h, 0u, 0u };

    const uint sub_tid = uint(tiitg) & 63u;
    const uint a_tok   = sub_tid >> 1u;
    const uint a_k16   = (sub_tid & 1u) * 16u;

    for (uint blk = blk_start; blk < blk_end; ++blk) {
        threadgroup half *st = sb_T + a_k16 * PRE_SBT_STRIDE + a_tok;
        if (a_tok < B) {
            device const half *sp = src_h + a_tok * src_stride + blk * 32u + a_k16;
            half4 v0 = *(device const half4 *)(sp + 0u);
            half4 v1 = *(device const half4 *)(sp + 4u);
            half4 v2 = *(device const half4 *)(sp + 8u);
            half4 v3 = *(device const half4 *)(sp + 12u);
            st[0u  * PRE_SBT_STRIDE] = v0.x; st[1u  * PRE_SBT_STRIDE] = v0.y; st[2u  * PRE_SBT_STRIDE] = v0.z; st[3u  * PRE_SBT_STRIDE] = v0.w;
            st[4u  * PRE_SBT_STRIDE] = v1.x; st[5u  * PRE_SBT_STRIDE] = v1.y; st[6u  * PRE_SBT_STRIDE] = v1.z; st[7u  * PRE_SBT_STRIDE] = v1.w;
            st[8u  * PRE_SBT_STRIDE] = v2.x; st[9u  * PRE_SBT_STRIDE] = v2.y; st[10u * PRE_SBT_STRIDE] = v2.z; st[11u * PRE_SBT_STRIDE] = v2.w;
            st[12u * PRE_SBT_STRIDE] = v3.x; st[13u * PRE_SBT_STRIDE] = v3.y; st[14u * PRE_SBT_STRIDE] = v3.z; st[15u * PRE_SBT_STRIDE] = v3.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) st[j * PRE_SBT_STRIDE] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            PrefQ4 nw0 = (blk + 1u < blk_end) ? load_pref_q4(wb0 + blk + 1u, qpair) : pw0;
            PrefQ4 nw1 = (blk + 1u < blk_end) ? load_pref_q4(wb1 + blk + 1u, qpair) : pw1;

            simdgroup_half8x8 mw00, mw01, mw02, mw03, mw10, mw11, mw12, mw13;
            unpack_pref_h2(pw0, mw00, mw01, mw02, mw03);
            unpack_pref_h2(pw1, mw10, mw11, mw12, mw13);

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 x0, x1, x2, x3;
                simdgroup_load(x0, sb_T + 0u  * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x1, sb_T + 8u  * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x2, sb_T + 16u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x3, sb_T + 24u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);

                simdgroup_multiply_accumulate(mc0[t], mw00, x0, mc0[t]);
                simdgroup_multiply_accumulate(mc0[t], mw01, x1, mc0[t]);
                simdgroup_multiply_accumulate(mc0[t], mw02, x2, mc0[t]);
                simdgroup_multiply_accumulate(mc0[t], mw03, x3, mc0[t]);

                simdgroup_multiply_accumulate(mc1[t], mw10, x0, mc1[t]);
                simdgroup_multiply_accumulate(mc1[t], mw11, x1, mc1[t]);
                simdgroup_multiply_accumulate(mc1[t], mw12, x2, mc1[t]);
                simdgroup_multiply_accumulate(mc1[t], mw13, x3, mc1[t]);
            }
            pw0 = nw0; pw1 = nw1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *red_f = (threadgroup float *)sb_all;
    uint col0 = sg_sub * 16u + 0u + r_in_8;
    uint col1 = sg_sub * 16u + 8u + r_in_8;
    uint c0   = qpair * 2u;
    if (active && k_half == 1u) {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < NT; ++t) {
            uint tok0 = t * 8u + c0;
            auto e0 = mc0[t].thread_elements(), e1 = mc1[t].thread_elements();
            red_f[(tok0 + 0u) * 32u + col0] = e0[0]; red_f[(tok0 + 1u) * 32u + col0] = e0[1];
            red_f[(tok0 + 0u) * 32u + col1] = e1[0]; red_f[(tok0 + 1u) * 32u + col1] = e1[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!active || k_half != 0u) return;
    if (v_cache_layer == nullptr) {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < NT; ++t) {
            uint tok0 = t * 8u + c0;
            auto e0 = mc0[t].thread_elements(), e1 = mc1[t].thread_elements();
            if (tok0 + 0u < B) {
                dst_bf[(tok0 + 0u) * dst_stride + r_warp + 0u + r_in_8] = bfloat(e0[0] + red_f[(tok0 + 0u) * 32u + col0]);
                dst_bf[(tok0 + 0u) * dst_stride + r_warp + 8u + r_in_8] = bfloat(e1[0] + red_f[(tok0 + 0u) * 32u + col1]);
            }
            if (tok0 + 1u < B) {
                dst_bf[(tok0 + 1u) * dst_stride + r_warp + 0u + r_in_8] = bfloat(e0[1] + red_f[(tok0 + 1u) * 32u + col0]);
                dst_bf[(tok0 + 1u) * dst_stride + r_warp + 8u + r_in_8] = bfloat(e1[1] + red_f[(tok0 + 1u) * 32u + col1]);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < NT; ++t) {
            uint tok0 = t * 8u + c0;
            auto e0 = mc0[t].thread_elements(), e1 = mc1[t].thread_elements();
            if (tok0 + 0u < B) {
                uint p0 = base_pos + tok0 + 0u;
                ulong s0 = is_swa ? ulong(p0 & SWA_RING_MASK) : ulong(p0);
                v_cache_layer[s0 * ulong(D_KV) + r_warp + 0u + r_in_8] = half(e0[0] + red_f[(tok0 + 0u) * 32u + col0]);
                v_cache_layer[s0 * ulong(D_KV) + r_warp + 8u + r_in_8] = half(e1[0] + red_f[(tok0 + 0u) * 32u + col1]);
            }
            if (tok0 + 1u < B) {
                uint p1 = base_pos + tok0 + 1u;
                ulong s1 = is_swa ? ulong(p1 & SWA_RING_MASK) : ulong(p1);
                v_cache_layer[s1 * ulong(D_KV) + r_warp + 0u + r_in_8] = half(e0[1] + red_f[(tok0 + 1u) * 32u + col0]);
                v_cache_layer[s1 * ulong(D_KV) + r_warp + 8u + r_in_8] = half(e1[1] + red_f[(tok0 + 1u) * 32u + col1]);
            }
        }
    }
}

inline void run_q4_mm_32x32_sgr4(
    device const BlockQ4_0 *w_base,
    uint r0,
    uint r_limit,
    device const half *src_h,
    uint src_stride,
    device bfloat *dst_bf,
    uint dst_stride,
    device half *v_cache_layer,
    uint base_pos,
    bool is_swa,
    uint B,
    threadgroup half *sb_T,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    if (B <= 8u)       run_q4_mm_32x32_sgr4_nt<1u>(w_base, r0, r_limit, src_h, src_stride, dst_bf, dst_stride, v_cache_layer, base_pos, is_swa, B, sb_T, tiitg, sgitg, lane);
    else if (B <= 16u) run_q4_mm_32x32_sgr4_nt<2u>(w_base, r0, r_limit, src_h, src_stride, dst_bf, dst_stride, v_cache_layer, base_pos, is_swa, B, sb_T, tiitg, sgitg, lane);
    else if (B <= 24u) run_q4_mm_32x32_sgr4_nt<3u>(w_base, r0, r_limit, src_h, src_stride, dst_bf, dst_stride, v_cache_layer, base_pos, is_swa, B, sb_T, tiitg, sgitg, lane);
    else               run_q4_mm_32x32_sgr4_nt<4u>(w_base, r0, r_limit, src_h, src_stride, dst_bf, dst_stride, v_cache_layer, base_pos, is_swa, B, sb_T, tiitg, sgitg, lane);
}

inline void write_sk4_tile_bf(
    uint tok0,
    uint tr,
    float e0_0,
    float e0_1,
    float e1_0,
    float e1_1,
    uint r_warp,
    uint r_in_8,
    uint B,
    uint dst_stride,
    device bfloat *dst_bf,
    threadgroup const float *red_f
) {
    float s00 = e0_0 + red_f[0u*256u + (tr+0u)*16u + r_in_8] + red_f[1u*256u + (tr+0u)*16u + r_in_8] + red_f[2u*256u + (tr+0u)*16u + r_in_8];
    float s01 = e0_1 + red_f[0u*256u + (tr+1u)*16u + r_in_8] + red_f[1u*256u + (tr+1u)*16u + r_in_8] + red_f[2u*256u + (tr+1u)*16u + r_in_8];
    float s10 = e1_0 + red_f[0u*256u + (tr+0u)*16u + 8u + r_in_8] + red_f[1u*256u + (tr+0u)*16u + 8u + r_in_8] + red_f[2u*256u + (tr+0u)*16u + 8u + r_in_8];
    float s11 = e1_1 + red_f[0u*256u + (tr+1u)*16u + 8u + r_in_8] + red_f[1u*256u + (tr+1u)*16u + 8u + r_in_8] + red_f[2u*256u + (tr+1u)*16u + 8u + r_in_8];
    uint row0 = r_warp + 0u + r_in_8;
    uint row1 = r_warp + 8u + r_in_8;
    if (tok0 + 0u < B) {
        dst_bf[(tok0 + 0u) * dst_stride + row0] = bfloat(s00);
        dst_bf[(tok0 + 0u) * dst_stride + row1] = bfloat(s10);
    }
    if (tok0 + 1u < B) {
        dst_bf[(tok0 + 1u) * dst_stride + row0] = bfloat(s01);
        dst_bf[(tok0 + 1u) * dst_stride + row1] = bfloat(s11);
    }
}

// Zero-Spill Software-Pipelined 16-Row `Split-K = 4` `simdgroup_barrier` MMA (`128` TGs x `128` threads, 5.0 KB = 6 TGs/core!)
template <uint NT>
inline void run_q4_mm_16r_sk4_sbt_nt(
    device const BlockQ4_0 *w_base,
    uint r0,
    device const half *src_h,
    device bfloat *dst_bf,
    uint B,
    threadgroup half *sb_all,
    ushort sgitg,
    ushort lane
) {
    const uint r_warp    = r0;
    const uint r_in_8    = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair     = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint blk_start = uint(sgitg) * 16u;
    const uint blk_end   = blk_start + 16u;

    threadgroup half *sb_T = sb_all + uint(sgitg) * (16u * PRE_SBT_STRIDE);

    device const BlockQ4_0 *wb0 = w_base + ulong(r_warp + 0u + r_in_8) * 64ul;
    device const BlockQ4_0 *wb1 = w_base + ulong(r_warp + 8u + r_in_8) * 64ul;

    simdgroup_float8x8 mc0[NT], mc1[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        mc0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mc1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    PrefQ4 pw0 = load_pref_q4(wb0 + blk_start, qpair);
    PrefQ4 pw1 = load_pref_q4(wb1 + blk_start, qpair);
    const bool valid_tok = (uint(lane) < B);

    half4 v0 = half4(0.0h), v1 = half4(0.0h), v2 = half4(0.0h), v3 = half4(0.0h);
    half4 v4 = half4(0.0h), v5 = half4(0.0h), v6 = half4(0.0h), v7 = half4(0.0h);
    if (valid_tok) {
        device const half *sp0 = src_h + uint(lane) * D_MODEL + blk_start * 32u;
        v0 = *(device const half4 *)(sp0 + 0u);  v1 = *(device const half4 *)(sp0 + 4u);
        v2 = *(device const half4 *)(sp0 + 8u);  v3 = *(device const half4 *)(sp0 + 12u);
        v4 = *(device const half4 *)(sp0 + 16u); v5 = *(device const half4 *)(sp0 + 20u);
        v6 = *(device const half4 *)(sp0 + 24u); v7 = *(device const half4 *)(sp0 + 28u);
    }

    for (uint blk = blk_start; blk < blk_end; ++blk) {
        simdgroup_half8x8 mw00, mw01, mw02, mw03, mw10, mw11, mw12, mw13;
        unpack_pref_h2(pw0, mw00, mw01, mw02, mw03);
        unpack_pref_h2(pw1, mw10, mw11, mw12, mw13);

        threadgroup half *st = sb_T + uint(lane);
        {
            st[0u  * PRE_SBT_STRIDE] = v0.x; st[1u  * PRE_SBT_STRIDE] = v0.y; st[2u  * PRE_SBT_STRIDE] = v0.z; st[3u  * PRE_SBT_STRIDE] = v0.w;
            st[4u  * PRE_SBT_STRIDE] = v1.x; st[5u  * PRE_SBT_STRIDE] = v1.y; st[6u  * PRE_SBT_STRIDE] = v1.z; st[7u  * PRE_SBT_STRIDE] = v1.w;
            st[8u  * PRE_SBT_STRIDE] = v2.x; st[9u  * PRE_SBT_STRIDE] = v2.y; st[10u * PRE_SBT_STRIDE] = v2.z; st[11u * PRE_SBT_STRIDE] = v2.w;
            st[12u * PRE_SBT_STRIDE] = v3.x; st[13u * PRE_SBT_STRIDE] = v3.y; st[14u * PRE_SBT_STRIDE] = v3.z; st[15u * PRE_SBT_STRIDE] = v3.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (blk + 1u < blk_end && valid_tok) {
                device const half *nsp = src_h + uint(lane) * D_MODEL + (blk + 1u) * 32u;
                v0 = *(device const half4 *)(nsp + 0u);  v1 = *(device const half4 *)(nsp + 4u);
                v2 = *(device const half4 *)(nsp + 8u);  v3 = *(device const half4 *)(nsp + 12u);
            }
            PrefQ4 nw0 = (blk + 1u < blk_end) ? load_pref_q4(wb0 + blk + 1u, qpair) : pw0;
            PrefQ4 nw1 = (blk + 1u < blk_end) ? load_pref_q4(wb1 + blk + 1u, qpair) : pw1;

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 x0, x1;
                simdgroup_load(x0, sb_T + 0u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x1, sb_T + 8u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_multiply_accumulate(mc0[t], mw00, x0, mc0[t]);
                simdgroup_multiply_accumulate(mc0[t], mw01, x1, mc0[t]);
                simdgroup_multiply_accumulate(mc1[t], mw10, x0, mc1[t]);
                simdgroup_multiply_accumulate(mc1[t], mw11, x1, mc1[t]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            pw0 = nw0; pw1 = nw1;
        }
        {
            st[0u  * PRE_SBT_STRIDE] = v4.x; st[1u  * PRE_SBT_STRIDE] = v4.y; st[2u  * PRE_SBT_STRIDE] = v4.z; st[3u  * PRE_SBT_STRIDE] = v4.w;
            st[4u  * PRE_SBT_STRIDE] = v5.x; st[5u  * PRE_SBT_STRIDE] = v5.y; st[6u  * PRE_SBT_STRIDE] = v5.z; st[7u  * PRE_SBT_STRIDE] = v5.w;
            st[8u  * PRE_SBT_STRIDE] = v6.x; st[9u  * PRE_SBT_STRIDE] = v6.y; st[10u * PRE_SBT_STRIDE] = v6.z; st[11u * PRE_SBT_STRIDE] = v6.w;
            st[12u * PRE_SBT_STRIDE] = v7.x; st[13u * PRE_SBT_STRIDE] = v7.y; st[14u * PRE_SBT_STRIDE] = v7.z; st[15u * PRE_SBT_STRIDE] = v7.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (blk + 1u < blk_end && valid_tok) {
                device const half *nsp = src_h + uint(lane) * D_MODEL + (blk + 1u) * 32u;
                v4 = *(device const half4 *)(nsp + 16u); v5 = *(device const half4 *)(nsp + 20u);
                v6 = *(device const half4 *)(nsp + 24u); v7 = *(device const half4 *)(nsp + 28u);
            }

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 x2, x3;
                simdgroup_load(x2, sb_T + 0u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x3, sb_T + 8u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_multiply_accumulate(mc0[t], mw02, x2, mc0[t]);
                simdgroup_multiply_accumulate(mc0[t], mw03, x3, mc0[t]);
                simdgroup_multiply_accumulate(mc1[t], mw12, x2, mc1[t]);
                simdgroup_multiply_accumulate(mc1[t], mw13, x3, mc1[t]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    constexpr uint I1 = (NT >= 2u) ? 1u : 0u;
    constexpr uint I2 = (NT >= 3u) ? 2u : 0u;
    constexpr uint I3 = (NT >= 4u) ? 3u : 0u;
    threadgroup float *red_f = (threadgroup float *)sb_all;
    const uint c0 = qpair * 2u;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg > 0u) {
        threadgroup float *mr = red_f + (uint(sgitg) - 1u) * 256u;
        auto e00 = mc0[0].thread_elements(), e10 = mc1[0].thread_elements();
        mr[(c0 + 0u) * 16u + 0u + r_in_8] = e00[0]; mr[(c0 + 1u) * 16u + 0u + r_in_8] = e00[1];
        mr[(c0 + 0u) * 16u + 8u + r_in_8] = e10[0]; mr[(c0 + 1u) * 16u + 8u + r_in_8] = e10[1];
        if (NT >= 2u) {
            auto e01 = mc0[I1].thread_elements(), e11 = mc1[I1].thread_elements();
            mr[(8u + c0 + 0u) * 16u + 0u + r_in_8] = e01[0]; mr[(8u + c0 + 1u) * 16u + 0u + r_in_8] = e01[1];
            mr[(8u + c0 + 0u) * 16u + 8u + r_in_8] = e11[0]; mr[(8u + c0 + 1u) * 16u + 8u + r_in_8] = e11[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        auto e00 = mc0[0].thread_elements(), e10 = mc1[0].thread_elements();
        write_sk4_tile_bf(c0, c0, e00[0], e00[1], e10[0], e10[1], r_warp, r_in_8, B, D_MODEL, dst_bf, red_f);
        if (NT >= 2u) {
            auto e01 = mc0[I1].thread_elements(), e11 = mc1[I1].thread_elements();
            write_sk4_tile_bf(8u + c0, 8u + c0, e01[0], e01[1], e11[0], e11[1], r_warp, r_in_8, B, D_MODEL, dst_bf, red_f);
        }
    }

    if (NT >= 3u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0u) {
            threadgroup float *mr = red_f + (uint(sgitg) - 1u) * 256u;
            auto e02 = mc0[I2].thread_elements(), e12 = mc1[I2].thread_elements();
            mr[(c0 + 0u) * 16u + 0u + r_in_8] = e02[0]; mr[(c0 + 1u) * 16u + 0u + r_in_8] = e02[1];
            mr[(c0 + 0u) * 16u + 8u + r_in_8] = e12[0]; mr[(c0 + 1u) * 16u + 8u + r_in_8] = e12[1];
            if (NT >= 4u) {
                auto e03 = mc0[I3].thread_elements(), e13 = mc1[I3].thread_elements();
                mr[(8u + c0 + 0u) * 16u + 0u + r_in_8] = e03[0]; mr[(8u + c0 + 1u) * 16u + 0u + r_in_8] = e03[1];
                mr[(8u + c0 + 0u) * 16u + 8u + r_in_8] = e13[0]; mr[(8u + c0 + 1u) * 16u + 8u + r_in_8] = e13[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            auto e02 = mc0[I2].thread_elements(), e12 = mc1[I2].thread_elements();
            write_sk4_tile_bf(16u + c0, c0, e02[0], e02[1], e12[0], e12[1], r_warp, r_in_8, B, D_MODEL, dst_bf, red_f);
            if (NT >= 4u) {
                auto e03 = mc0[I3].thread_elements(), e13 = mc1[I3].thread_elements();
                write_sk4_tile_bf(24u + c0, 8u + c0, e03[0], e03[1], e13[0], e13[1], r_warp, r_in_8, B, D_MODEL, dst_bf, red_f);
            }
        }
    }
}

kernel void k_pre_embed_prenorm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device bfloat *res_buf        = (device bfloat *)(scratch + OFF_RES);
    device half   *norm_h         = (device half   *)(scratch + OFF_NORM);

    uint B = min(ch->batch_len, 32u);
    if (tgid >= B) return;

    threadgroup float red[8];
    uint tok = ch->token_ids[tgid];
    device const BlockQ6_K *emb_row = (device const BlockQ6_K *)(gguf_base + ulong(ctrl->tok_embd_off) + ulong(tok) * 1680ul);
    device const float *nw = (device const float *)(gguf_base + ulong(ctrl->layers[0].attn_norm_off));

    device bfloat *r_dst = res_buf + tgid * D_MODEL;
    device half   *n_dst = norm_h  + tgid * D_MODEL;

    uint base = lid * 8u;
    float4 v0 = float4(
        dequant_q6k_elem(emb_row, base + 0u), dequant_q6k_elem(emb_row, base + 1u),
        dequant_q6k_elem(emb_row, base + 2u), dequant_q6k_elem(emb_row, base + 3u)
    );
    float4 v1 = float4(
        dequant_q6k_elem(emb_row, base + 4u), dequant_q6k_elem(emb_row, base + 5u),
        dequant_q6k_elem(emb_row, base + 6u), dequant_q6k_elem(emb_row, base + 7u)
    );
    *(device bfloat4 *)(r_dst + base + 0u) = bfloat4(v0);
    *(device bfloat4 *)(r_dst + base + 4u) = bfloat4(v1);

    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];
    float4 nw0 = *(device const float4 *)(nw + base + 0u);
    float4 nw1 = *(device const float4 *)(nw + base + 4u);
    *(device half4 *)(n_dst + base + 0u) = half4(v0 * inv * nw0);
    *(device half4 *)(n_dst + base + 4u) = half4(v1 * inv * nw1);
}

template <uint NT>
inline void run_shortconv_in_sk2_sbt_nt(
    device const uchar *gguf_base,
    device const half  *norm_h,
    device half        *sc_out,
    device float       *conv_cache,
    LayerDesc ld,
    uint r0,
    uint B,
    threadgroup half *sb_all,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    device const BlockQ4_0 *w_in = (device const BlockQ4_0 *)(gguf_base + ulong(ld.op0_off));
    const uint k_half    = uint(sgitg) >> 1u;
    const uint sg_sub    = uint(sgitg) & 1u;
    const uint r_warp    = r0 + sg_sub * 8u;
    const uint r_in_8    = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair     = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint blk_start = k_half * 32u;
    const uint blk_end   = blk_start + 32u;

    threadgroup half *sb_T = sb_all + k_half * (32u * PRE_SBT_STRIDE);
    const uint sub_tid = uint(tiitg) & 63u;
    const uint a_tok   = sub_tid >> 1u;
    const uint a_k16   = (sub_tid & 1u) * 16u;

    device const BlockQ4_0 *wb = w_in + ulong(r_warp + r_in_8) * 64ul;
    device const BlockQ4_0 *wc = w_in + ulong(D_MODEL + r_warp + r_in_8) * 64ul;
    device const BlockQ4_0 *wx = w_in + ulong(2u * D_MODEL + r_warp + r_in_8) * 64ul;

    simdgroup_float8x8 mb[NT], mc[NT], mx[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        mb[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        mc[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        mx[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    PrefQ4 pb = load_pref_q4(wb + blk_start, qpair);
    PrefQ4 pc = load_pref_q4(wc + blk_start, qpair);
    PrefQ4 px = load_pref_q4(wx + blk_start, qpair);

    for (uint blk = blk_start; blk < blk_end; ++blk) {
        threadgroup half *st = sb_T + a_k16 * PRE_SBT_STRIDE + a_tok;
        if (a_tok < B) {
            device const half *sp = norm_h + a_tok * D_MODEL + blk * 32u + a_k16;
            half4 v0 = *(device const half4 *)(sp + 0u);
            half4 v1 = *(device const half4 *)(sp + 4u);
            half4 v2 = *(device const half4 *)(sp + 8u);
            half4 v3 = *(device const half4 *)(sp + 12u);
            st[0u  * PRE_SBT_STRIDE] = v0.x; st[1u  * PRE_SBT_STRIDE] = v0.y; st[2u  * PRE_SBT_STRIDE] = v0.z; st[3u  * PRE_SBT_STRIDE] = v0.w;
            st[4u  * PRE_SBT_STRIDE] = v1.x; st[5u  * PRE_SBT_STRIDE] = v1.y; st[6u  * PRE_SBT_STRIDE] = v1.z; st[7u  * PRE_SBT_STRIDE] = v1.w;
            st[8u  * PRE_SBT_STRIDE] = v2.x; st[9u  * PRE_SBT_STRIDE] = v2.y; st[10u * PRE_SBT_STRIDE] = v2.z; st[11u * PRE_SBT_STRIDE] = v2.w;
            st[12u * PRE_SBT_STRIDE] = v3.x; st[13u * PRE_SBT_STRIDE] = v3.y; st[14u * PRE_SBT_STRIDE] = v3.z; st[15u * PRE_SBT_STRIDE] = v3.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) st[j * PRE_SBT_STRIDE] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        PrefQ4 nb = pb, nc = pc, nx = px;
        if (blk + 1u < blk_end) {
            nb = load_pref_q4(wb + blk + 1u, qpair);
            nc = load_pref_q4(wc + blk + 1u, qpair);
            nx = load_pref_q4(wx + blk + 1u, qpair);
        }

        simdgroup_half8x8 mwb0, mwb1, mwb2, mwb3;
        simdgroup_half8x8 mwc0, mwc1, mwc2, mwc3;
        simdgroup_half8x8 mwx0, mwx1, mwx2, mwx3;
        unpack_pref_h2(pb, mwb0, mwb1, mwb2, mwb3);
        unpack_pref_h2(pc, mwc0, mwc1, mwc2, mwc3);
        unpack_pref_h2(px, mwx0, mwx1, mwx2, mwx3);

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < NT; ++t) {
            simdgroup_half8x8 x0, x1, x2, x3;
            simdgroup_load(x0, sb_T + 0u  * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
            simdgroup_load(x1, sb_T + 8u  * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
            simdgroup_load(x2, sb_T + 16u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
            simdgroup_load(x3, sb_T + 24u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);

            simdgroup_multiply_accumulate(mb[t], mwb0, x0, mb[t]);
            simdgroup_multiply_accumulate(mb[t], mwb1, x1, mb[t]);
            simdgroup_multiply_accumulate(mb[t], mwb2, x2, mb[t]);
            simdgroup_multiply_accumulate(mb[t], mwb3, x3, mb[t]);

            simdgroup_multiply_accumulate(mc[t], mwc0, x0, mc[t]);
            simdgroup_multiply_accumulate(mc[t], mwc1, x1, mc[t]);
            simdgroup_multiply_accumulate(mc[t], mwc2, x2, mc[t]);
            simdgroup_multiply_accumulate(mc[t], mwc3, x3, mc[t]);

            simdgroup_multiply_accumulate(mx[t], mwx0, x0, mx[t]);
            simdgroup_multiply_accumulate(mx[t], mwx1, x1, mx[t]);
            simdgroup_multiply_accumulate(mx[t], mwx2, x2, mx[t]);
            simdgroup_multiply_accumulate(mx[t], mwx3, x3, mx[t]);
        }
        pb = nb; pc = nc; px = nx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr uint I1 = (NT >= 2u) ? 1u : 0u;
    constexpr uint I2 = (NT >= 3u) ? 2u : 0u;
    constexpr uint I3 = (NT >= 4u) ? 3u : 0u;

    threadgroup float *s_red = (threadgroup float *)sb_all;
    threadgroup float *rb = s_red;
    threadgroup float *rc = s_red + 256u;
    threadgroup float *rx = s_red + 512u;

    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
    float w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0;
    uint tid = r0 + uint(tiitg);
    device float *cstate = conv_cache + ulong(ld.state_idx) * (6ul * D_MODEL);
    if (tiitg < 16u) {
        device const float *cw = (device const float *)(gguf_base + ulong(ld.op1_off)) + tid * 7u;
        s0 = cstate[0u * D_MODEL + tid]; s1 = cstate[1u * D_MODEL + tid];
        s2 = cstate[2u * D_MODEL + tid]; s3 = cstate[3u * D_MODEL + tid];
        s4 = cstate[4u * D_MODEL + tid]; s5 = cstate[5u * D_MODEL + tid];
        w0 = cw[0]; w1 = cw[1]; w2 = cw[2]; w3 = cw[3]; w4 = cw[4]; w5 = cw[5]; w6 = cw[6];
    }

    const uint col = sg_sub * 8u + r_in_8;
    const uint c0  = qpair * 2u;

    {
        if (k_half == 1u) {
            auto eb0 = mb[0].thread_elements(), ec0 = mc[0].thread_elements(), ex0 = mx[0].thread_elements();
            rb[(c0 + 0u) * 16u + col] = eb0[0]; rb[(c0 + 1u) * 16u + col] = eb0[1];
            rc[(c0 + 0u) * 16u + col] = ec0[0]; rc[(c0 + 1u) * 16u + col] = ec0[1];
            rx[(c0 + 0u) * 16u + col] = ex0[0]; rx[(c0 + 1u) * 16u + col] = ex0[1];
            if (NT >= 2u) {
                auto eb1 = mb[I1].thread_elements(), ec1 = mc[I1].thread_elements(), ex1 = mx[I1].thread_elements();
                rb[(8u + c0 + 0u) * 16u + col] = eb1[0]; rb[(8u + c0 + 1u) * 16u + col] = eb1[1];
                rc[(8u + c0 + 0u) * 16u + col] = ec1[0]; rc[(8u + c0 + 1u) * 16u + col] = ec1[1];
                rx[(8u + c0 + 0u) * 16u + col] = ex1[0]; rx[(8u + c0 + 1u) * 16u + col] = ex1[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_half == 0u) {
            auto eb0 = mb[0].thread_elements(), ec0 = mc[0].thread_elements(), ex0 = mx[0].thread_elements();
            rb[(c0 + 0u) * 16u + col] = (eb0[0] + rb[(c0 + 0u) * 16u + col]) * (ex0[0] + rx[(c0 + 0u) * 16u + col]);
            rb[(c0 + 1u) * 16u + col] = (eb0[1] + rb[(c0 + 1u) * 16u + col]) * (ex0[1] + rx[(c0 + 1u) * 16u + col]);
            rc[(c0 + 0u) * 16u + col] = ec0[0] + rc[(c0 + 0u) * 16u + col];
            rc[(c0 + 1u) * 16u + col] = ec0[1] + rc[(c0 + 1u) * 16u + col];
            if (NT >= 2u) {
                auto eb1 = mb[I1].thread_elements(), ec1 = mc[I1].thread_elements(), ex1 = mx[I1].thread_elements();
                rb[(8u + c0 + 0u) * 16u + col] = (eb1[0] + rb[(8u + c0 + 0u) * 16u + col]) * (ex1[0] + rx[(8u + c0 + 0u) * 16u + col]);
                rb[(8u + c0 + 1u) * 16u + col] = (eb1[1] + rb[(8u + c0 + 1u) * 16u + col]) * (ex1[1] + rx[(8u + c0 + 1u) * 16u + col]);
                rc[(8u + c0 + 0u) * 16u + col] = ec1[0] + rc[(8u + c0 + 0u) * 16u + col];
                rc[(8u + c0 + 1u) * 16u + col] = ec1[1] + rc[(8u + c0 + 1u) * 16u + col];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg < 16u) {
            uint cnt = min(B, 16u);
            for (uint i = 0u; i < cnt; ++i) {
                float u = rb[i * 16u + uint(tiitg)];
                float z = s0*w0 + s1*w1 + s2*w2 + s3*w3 + s4*w4 + s5*w5 + u*w6;
                sc_out[i * D_MODEL + tid] = half(rc[i * 16u + uint(tiitg)] * z);
                s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = u;
            }
        }
    }

    if (NT >= 3u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_half == 1u) {
            auto eb2 = mb[I2].thread_elements(), ec2 = mc[I2].thread_elements(), ex2 = mx[I2].thread_elements();
            rb[(c0 + 0u) * 16u + col] = eb2[0]; rb[(c0 + 1u) * 16u + col] = eb2[1];
            rc[(c0 + 0u) * 16u + col] = ec2[0]; rc[(c0 + 1u) * 16u + col] = ec2[1];
            rx[(c0 + 0u) * 16u + col] = ex2[0]; rx[(c0 + 1u) * 16u + col] = ex2[1];
            if (NT >= 4u) {
                auto eb3 = mb[I3].thread_elements(), ec3 = mc[I3].thread_elements(), ex3 = mx[I3].thread_elements();
                rb[(8u + c0 + 0u) * 16u + col] = eb3[0]; rb[(8u + c0 + 1u) * 16u + col] = eb3[1];
                rc[(8u + c0 + 0u) * 16u + col] = ec3[0]; rc[(8u + c0 + 1u) * 16u + col] = ec3[1];
                rx[(8u + c0 + 0u) * 16u + col] = ex3[0]; rx[(8u + c0 + 1u) * 16u + col] = ex3[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_half == 0u) {
            auto eb2 = mb[I2].thread_elements(), ec2 = mc[I2].thread_elements(), ex2 = mx[I2].thread_elements();
            rb[(c0 + 0u) * 16u + col] = (eb2[0] + rb[(c0 + 0u) * 16u + col]) * (ex2[0] + rx[(c0 + 0u) * 16u + col]);
            rb[(c0 + 1u) * 16u + col] = (eb2[1] + rb[(c0 + 1u) * 16u + col]) * (ex2[1] + rx[(c0 + 1u) * 16u + col]);
            rc[(c0 + 0u) * 16u + col] = ec2[0] + rc[(c0 + 0u) * 16u + col];
            rc[(c0 + 1u) * 16u + col] = ec2[1] + rc[(c0 + 1u) * 16u + col];
            if (NT >= 4u) {
                auto eb3 = mb[I3].thread_elements(), ec3 = mc[I3].thread_elements(), ex3 = mx[I3].thread_elements();
                rb[(8u + c0 + 0u) * 16u + col] = (eb3[0] + rb[(8u + c0 + 0u) * 16u + col]) * (ex3[0] + rx[(8u + c0 + 0u) * 16u + col]);
                rb[(8u + c0 + 1u) * 16u + col] = (eb3[1] + rb[(8u + c0 + 1u) * 16u + col]) * (ex3[1] + rx[(8u + c0 + 1u) * 16u + col]);
                rc[(8u + c0 + 0u) * 16u + col] = ec3[0] + rc[(8u + c0 + 0u) * 16u + col];
                rc[(8u + c0 + 1u) * 16u + col] = ec3[1] + rc[(8u + c0 + 1u) * 16u + col];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg < 16u) {
            uint cnt = B - 16u;
            for (uint i = 0u; i < cnt; ++i) {
                float u = rb[i * 16u + uint(tiitg)];
                float z = s0*w0 + s1*w1 + s2*w2 + s3*w3 + s4*w4 + s5*w5 + u*w6;
                sc_out[(16u + i) * D_MODEL + tid] = half(rc[i * 16u + uint(tiitg)] * z);
                s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = u;
            }
        }
    }

    if (tiitg < 16u) {
        cstate[0u * D_MODEL + tid] = s0; cstate[1u * D_MODEL + tid] = s1;
        cstate[2u * D_MODEL + tid] = s2; cstate[3u * D_MODEL + tid] = s3;
        cstate[4u * D_MODEL + tid] = s4; cstate[5u * D_MODEL + tid] = s5;
    }
}

kernel void k_pre_shortconv_in_mm(
    device const uchar     *gguf_base  [[buffer(0)]],
    device uchar           *scratch    [[buffer(1)]],
    device float           *conv_cache [[buffer(3)]],
    device const uint      *il_ptr     [[buffer(4)]],
    device const ChunkCtrl *ch         [[buffer(5)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint r0 = tgid * 16u;
    if (r0 >= D_MODEL) return;

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *norm_h     = (device const half *)(scratch + OFF_NORM);
    device half *sc_out           = (device half *)(scratch + OFF_WORK + 131072ul);

    const uint il = *il_ptr;
    uint B = min(ch->batch_len, 32u);
    LayerDesc ld = ctrl->layers[il];
    threadgroup half sb_all[2 * 32 * PRE_SBT_STRIDE];

    if (B <= 8u)       run_shortconv_in_sk2_sbt_nt<1u>(gguf_base, norm_h, sc_out, conv_cache, ld, r0, B, sb_all, tiitg, sgitg, lane);
    else if (B <= 16u) run_shortconv_in_sk2_sbt_nt<2u>(gguf_base, norm_h, sc_out, conv_cache, ld, r0, B, sb_all, tiitg, sgitg, lane);
    else if (B <= 24u) run_shortconv_in_sk2_sbt_nt<3u>(gguf_base, norm_h, sc_out, conv_cache, ld, r0, B, sb_all, tiitg, sgitg, lane);
    else               run_shortconv_in_sk2_sbt_nt<4u>(gguf_base, norm_h, sc_out, conv_cache, ld, r0, B, sb_all, tiitg, sgitg, lane);
}

kernel void k_pre_linear_out_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint r0 = tgid * 16u;
    if (r0 >= D_MODEL) return;

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    bool is_sc = (ld.kind == LAYER_SHORTCONV);
    device const half *src_h = is_sc
        ? (device const half *)(scratch + OFF_WORK + 131072ul)
        : (device const half *)(scratch + OFF_NORM);
    device bfloat *out_bf = (device bfloat *)(scratch + OFF_WORK);
    threadgroup half sb_all[4 * 16 * PRE_SBT_STRIDE];

    device const BlockQ4_0 *w_base = (device const BlockQ4_0 *)(gguf_base + ulong(is_sc ? ld.op2_off : ld.op3_off));
    uint B = min(ch->batch_len, 32u);

    if (B <= 8u)       run_q4_mm_16r_sk4_sbt_nt<1u>(w_base, r0, src_h, out_bf, B, sb_all, sgitg, lane);
    else if (B <= 16u) run_q4_mm_16r_sk4_sbt_nt<2u>(w_base, r0, src_h, out_bf, B, sb_all, sgitg, lane);
    else if (B <= 24u) run_q4_mm_16r_sk4_sbt_nt<3u>(w_base, r0, src_h, out_bf, B, sb_all, sgitg, lane);
    else               run_q4_mm_16r_sk4_sbt_nt<4u>(w_base, r0, src_h, out_bf, B, sb_all, sgitg, lane);
}

kernel void k_pre_attn_qkvg_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device half            *kv_cache  [[buffer(2)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *norm_h     = (device const half *)(scratch + OFF_NORM);
    device bfloat *work_bf        = (device bfloat *)(scratch + OFF_WORK);
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    uint B = min(ch->batch_len, 32u);

    if (tgid < 64u) {
        run_q4_mm_32x32_sgr4((device const BlockQ4_0 *)(gguf_base + ulong(ld.op0_off)), tgid * 32u, D_MODEL, norm_h, D_MODEL, work_bf, 2576u, nullptr, 0u, false, B, sb_T, tiitg, sgitg, lane);
    } else if (tgid < 80u) {
        run_q4_mm_32x32_sgr4((device const BlockQ4_0 *)(gguf_base + ulong(ld.op1_off)), (tgid - 64u) * 32u, D_KV, norm_h, D_MODEL, work_bf + 2048u, 2576u, nullptr, 0u, false, B, sb_T, tiitg, sgitg, lane);
    } else if (tgid < 96u) {
        bool is_swa = (ld.kind == LAYER_ATTN_SWA);
        ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
        device half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
        device half *v_cache_layer = is_swa
            ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
            : (kv_cache    + (ulong(ld.state_idx) * 2ul + 1ul) * kv_layer_stride);
        run_q4_mm_32x32_sgr4((device const BlockQ4_0 *)(gguf_base + ulong(ld.op2_off)), (tgid - 80u) * 32u, D_KV, norm_h, D_MODEL, nullptr, 0u, v_cache_layer, ch->base_pos, is_swa, B, sb_T, tiitg, sgitg, lane);
    } else if (tgid == 96u) {
        run_q4_mm_32x32_sgr4((device const BlockQ4_0 *)(gguf_base + ulong(ld.op4_off)), 0u, 16u, norm_h, D_MODEL, work_bf + 2560u, 2576u, nullptr, 0u, false, B, sb_T, tiitg, sgitg, lane);
    }
}

kernel void k_pre_attn_qknorm_rope_kv(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device half            *kv_cache  [[buffer(2)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device bfloat *work_bf        = (device bfloat *)(scratch + OFF_WORK);

    uint B = min(ch->batch_len, 32u);
    if (tgid >= B) return;

    uint t = tgid;
    uint p = ch->base_pos + t;
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    bool is_swa = (ld.kind == LAYER_ATTN_SWA);
    float eps = ctrl->rms_eps;

    ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
    device half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
    device half *k_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 0ul) * kv_layer_stride);
    ulong p_slot = is_swa ? ulong(p & SWA_RING_MASK) : ulong(p);

    device bfloat *t_base = work_bf + t * 2576u;
    if (lid < 16u) {
        float g = float(t_base[2560u + lid]);
        t_base[2560u + lid] = bfloat(1.0f / (1.0f + fast::exp(-g)));
    }

    for (uint h20 = sg_id; h20 < 20u; h20 += 8u) {
        bool is_q = (h20 < 16u);
        uint h_off = is_q ? (h20 * 128u) : (2048u + (h20 - 16u) * 128u);
        device const float *nw = (device const float *)(gguf_base + ulong(is_q ? ld.op5_off : ld.op6_off));

        uint i0 = lane, i1 = lane + 32u;
        float a0 = float(t_base[h_off + i0]),       a1 = float(t_base[h_off + i1]);
        float b0 = float(t_base[h_off + i0 + 64u]), b1 = float(t_base[h_off + i1 + 64u]);
        float inv_rms = rsqrt(simd_sum(a0*a0 + a1*a1 + b0*b0 + b1*b1) * (1.0f / 128.0f) + eps);
        a0 = a0 * inv_rms * nw[i0]; a1 = a1 * inv_rms * nw[i1];
        b0 = b0 * inv_rms * nw[i0 + 64u]; b1 = b1 * inv_rms * nw[i1 + 64u];

        if (is_swa) {
            float ang0 = float(p) * ctrl->inv_freq_swa[i0], ang1 = float(p) * ctrl->inv_freq_swa[i1];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0), c1 = precise::cos(ang1), s1 = precise::sin(ang1);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0, ra1 = a1*c1 - b1*s1, rb1 = b1*c1 + a1*s1;
            a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
        } else {
            float ang0 = float(p) * ctrl->inv_freq_global[i0];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0;
            a0 = ra0; b0 = rb0;
        }

        if (is_q) {
            t_base[h_off + i0] = bfloat(a0); t_base[h_off + i1] = bfloat(a1);
            t_base[h_off + i0 + 64u] = bfloat(b0); t_base[h_off + i1 + 64u] = bfloat(b1);
        } else {
            device half *k_dst = k_cache_layer + p_slot * ulong(D_KV) + (h20 - 16u) * 128u;
            k_dst[i0] = half(a0); k_dst[i1] = half(a1);
            k_dst[i0 + 64u] = half(b0); k_dst[i1 + 64u] = half(b1);
        }
    }
}

kernel void k_pre_attn_short(
    device uchar           *scratch  [[buffer(1)]],
    device half            *kv_cache [[buffer(2)]],
    device const uint      *il_ptr   [[buffer(4)]],
    device const ChunkCtrl *ch       [[buffer(5)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device half *norm_h           = (device half *)(scratch + OFF_NORM);
    device const bfloat *work_bf  = (device const bfloat *)(scratch + OFF_WORK);

    uint B = min(ch->batch_len, 32u);
    uint q_idx = tgid * 8u + sg_id;
    uint t = q_idx >> 4u;
    uint h = q_idx & 15u;
    if (t >= B) return;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    bool is_swa = (ld.kind == LAYER_ATTN_SWA);
    uint p      = ch->base_pos + t;
    uint kv_h   = h >> 2u;
    uint start_p = (is_swa && p >= SWA_WINDOW) ? (p - (SWA_WINDOW - 1u)) : 0u;

    ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
    device const half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
    device const half *k_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 0ul) * kv_layer_stride);
    device const half *v_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 1ul) * kv_layer_stride);

    device const bfloat *t_base = work_bf + t * 2576u;
    float4 q4 = float4(*(device const bfloat4 *)(t_base + h * 128u + lane * 4u)) * 0.08838834764831845f;
    float m_i = -1e30f, l_i = 0.0f;
    float4 acc4 = float4(0.0f);

    for (uint kp = start_p; kp <= p; ++kp) {
        ulong kp_slot = is_swa ? ulong(kp & SWA_RING_MASK) : ulong(kp);
        ulong kv_off  = kp_slot * ulong(D_KV) + kv_h * 128u + lane * 4u;
        float score = simd_sum(dot(q4, float4(*(device const half4 *)(k_cache_layer + kv_off))));
        float m_new = max(m_i, score);
        float alpha = (l_i == 0.0f) ? 0.0f : fast::exp(m_i - m_new);
        float beta  = fast::exp(score - m_new);
        l_i = l_i * alpha + beta;
        acc4 = acc4 * alpha + beta * float4(*(device const half4 *)(v_cache_layer + kv_off));
        m_i = m_new;
    }
    float scale_g = (l_i > 0.0f) ? (float(t_base[2560u + h]) / l_i) : 0.0f;
    *(device half4 *)(norm_h + t * D_MODEL + h * 128u + lane * 4u) = half4(acc4 * scale_g);
}

// 4-Token Cooperative GQA Tensor-Core FlashAttention-2 (`ceil(B/4) * 4` TGs x `128` threads = `16` queries/TG = `2x` less KV DRAM traffic!)
kernel void k_pre_attn_causal(
    device uchar           *scratch  [[buffer(1)]],
    device half            *kv_cache [[buffer(2)]],
    device const uint      *il_ptr   [[buffer(4)]],
    device const ChunkCtrl *ch       [[buffer(5)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device half *norm_h           = (device half *)(scratch + OFF_NORM);
    device const bfloat *work_bf  = (device const bfloat *)(scratch + OFF_WORK);

    uint B     = min(ch->batch_len, 32u);
    uint kv_h  = tgid & 3u;
    uint t_grp = (tgid >> 2u) * 4u;
    if (t_grp >= B) return;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    bool is_swa   = (ld.kind == LAYER_ATTN_SWA);
    uint base_pos = ch->base_pos;

    ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
    device const half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
    device const half *k_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 0ul) * kv_layer_stride);
    device const half *v_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 1ul) * kv_layer_stride);

    constexpr uint KV_STRIDE = 136u;
    threadgroup half  s_kv[32 * KV_STRIDE];
    threadgroup float s_sc[16 * 32];
    threadgroup half  s_p[16 * 32];
    threadgroup float s_m[16];
    threadgroup float s_l[16];
    threadgroup float s_alpha[16];

    {
        uint qr  = uint(tiitg) >> 3u;
        uint d16 = (uint(tiitg) & 7u) * 16u;
        uint qt  = t_grp + (qr >> 2u);
        uint qh  = kv_h * 4u + (qr & 3u);
        threadgroup half *qd = s_kv + qr * KV_STRIDE + d16;
        if (qt < B) {
            device const bfloat *qp = work_bf + qt * 2576u + qh * 128u + d16;
            const float qs = 0.08838834764831845f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4 *)(qd + j) = half4(float4(*(device const bfloat4 *)(qp + j)) * qs);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; j += 4u) *(threadgroup half4 *)(qd + j) = half4(0.0h);
        }
        if (tiitg < 16u) {
            s_m[tiitg] = -1e30f;
            s_l[tiitg] = 0.0f;
            s_alpha[tiitg] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 mq0[16], mq1[16];
    #pragma clang loop unroll(full)
    for (uint ik = 0u; ik < 16u; ++ik) {
        simdgroup_load(mq0[ik], s_kv + 0u * KV_STRIDE + ik * 8u, KV_STRIDE, ulong2(0,0), false);
        simdgroup_load(mq1[ik], s_kv + 8u * KV_STRIDE + ik * 8u, KV_STRIDE, ulong2(0,0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mo0[4], mo1[4];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < 4u; ++d) {
        mo0[d] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        mo1[d] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    const uint r_in_8   = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair    = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint col_base = uint(sg_id) * 32u + qpair * 2u;

    uint p_first   = base_pos + t_grp;
    uint p_last    = base_pos + min(t_grp + 3u, B - 1u);
    uint min_start = (is_swa && p_first >= SWA_WINDOW) ? (p_first - (SWA_WINDOW - 1u)) : 0u;

    const uint ld_k = uint(tiitg) >> 2u;
    const uint ld_d = (uint(tiitg) & 3u) * 32u;

    for (uint kp0 = min_start; kp0 <= p_last; kp0 += 32u) {
        uint kp_cur = kp0 + ld_k;
        threadgroup half *kd = s_kv + ld_k * KV_STRIDE + ld_d;
        if (kp_cur <= p_last) {
            ulong kslot = is_swa ? ulong(kp_cur & SWA_RING_MASK) : ulong(kp_cur);
            device const half *kp_ptr = k_cache_layer + kslot * ulong(D_KV) + kv_h * 128u + ld_d;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = *(device const half4 *)(kp_ptr + j);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 16u; ++ik) {
            simdgroup_half8x8 mk;
            simdgroup_load(mk, s_kv + (uint(sg_id) * 8u) * KV_STRIDE + ik * 8u, KV_STRIDE, ulong2(0,0), true);
            simdgroup_multiply_accumulate(ms0, mq0[ik], mk, ms0);
            simdgroup_multiply_accumulate(ms1, mq1[ik], mk, ms1);
        }
        simdgroup_store(ms0, s_sc + 0u * 32u + uint(sg_id) * 8u, 32u, ulong2(0,0), false);
        simdgroup_store(ms1, s_sc + 8u * 32u + uint(sg_id) * 8u, 32u, ulong2(0,0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r4 = 0u; r4 < 4u; ++r4) {
            uint qr = uint(sg_id) * 4u + r4;
            uint qt = t_grp + (qr >> 2u);
            uint q_pos = base_pos + qt;
            uint q_min = (is_swa && q_pos >= SWA_WINDOW) ? (q_pos - (SWA_WINDOW - 1u)) : 0u;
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

        if (kp_cur <= p_last) {
            ulong vslot = is_swa ? ulong(kp_cur & SWA_RING_MASK) : ulong(kp_cur);
            device const half *vp_ptr = v_cache_layer + vslot * ulong(D_KV) + kv_h * 128u + ld_d;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = *(device const half4 *)(vp_ptr + j);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float al0 = s_alpha[r_in_8], al1 = s_alpha[8u + r_in_8];
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 4u; ++d) {
            mo0[d].thread_elements()[0] *= al0; mo0[d].thread_elements()[1] *= al0;
            mo1[d].thread_elements()[0] *= al1; mo1[d].thread_elements()[1] *= al1;
        }
        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 mp0, mp1, mv0, mv1, mv2, mv3;
            simdgroup_load(mp0, s_p + 0u * 32u + ik * 8u, 32u, ulong2(0,0), false);
            simdgroup_load(mp1, s_p + 8u * 32u + ik * 8u, 32u, ulong2(0,0), false);
            simdgroup_load(mv0, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 0u,  KV_STRIDE, ulong2(0,0), false);
            simdgroup_load(mv1, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 8u,  KV_STRIDE, ulong2(0,0), false);
            simdgroup_load(mv2, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 16u, KV_STRIDE, ulong2(0,0), false);
            simdgroup_load(mv3, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 24u, KV_STRIDE, ulong2(0,0), false);
            simdgroup_multiply_accumulate(mo0[0], mp0, mv0, mo0[0]);
            simdgroup_multiply_accumulate(mo0[1], mp0, mv1, mo0[1]);
            simdgroup_multiply_accumulate(mo0[2], mp0, mv2, mo0[2]);
            simdgroup_multiply_accumulate(mo0[3], mp0, mv3, mo0[3]);
            simdgroup_multiply_accumulate(mo1[0], mp1, mv0, mo1[0]);
            simdgroup_multiply_accumulate(mo1[1], mp1, mv1, mo1[1]);
            simdgroup_multiply_accumulate(mo1[2], mp1, mv2, mo1[2]);
            simdgroup_multiply_accumulate(mo1[3], mp1, mv3, mo1[3]);
        }
        if (kp0 + 32u <= p_last) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    {
        uint qr0 = r_in_8;
        uint qt0 = t_grp + (qr0 >> 2u);
        if (qt0 < B) {
            uint qh0 = kv_h * 4u + (qr0 & 3u);
            float lr0 = s_l[qr0];
            float scale_g0 = (lr0 > 0.0f) ? (float(work_bf[qt0 * 2576u + 2560u + qh0]) / lr0) : 0.0f;
            device half *dst0 = norm_h + qt0 * D_MODEL + qh0 * 128u + col_base;
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < 4u; ++d) {
                auto eo = mo0[d].thread_elements();
                *(device half2 *)(dst0 + d * 8u) = half2(eo[0] * scale_g0, eo[1] * scale_g0);
            }
        }
    }
    {
        uint qr1 = 8u + r_in_8;
        uint qt1 = t_grp + (qr1 >> 2u);
        if (qt1 < B) {
            uint qh1 = kv_h * 4u + (qr1 & 3u);
            float lr1 = s_l[qr1];
            float scale_g1 = (lr1 > 0.0f) ? (float(work_bf[qt1 * 2576u + 2560u + qh1]) / lr1) : 0.0f;
            device half *dst1 = norm_h + qt1 * D_MODEL + qh1 * 128u + col_base;
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < 4u; ++d) {
                auto eo = mo1[d].thread_elements();
                *(device half2 *)(dst1 + d * 8u) = half2(eo[0] * scale_g1, eo[1] * scale_g1);
            }
        }
    }
}

kernel void k_pre_post_attn_prenorm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device bfloat *res_buf        = (device bfloat *)(scratch + OFF_RES);
    device half   *norm_h         = (device half   *)(scratch + OFF_NORM);
    device const bfloat *work_bf  = (device const bfloat *)(scratch + OFF_WORK);

    uint B = min(ch->batch_len, 32u);
    if (tgid >= B) return;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float *pw = (device const float *)(gguf_base + ulong(ld.post_attn_norm_off));
    device const float *fw = (device const float *)(gguf_base + ulong(ld.ffn_norm_off));
    float eps = ctrl->rms_eps;

    device const bfloat *op_o = work_bf + tgid * D_MODEL;
    device bfloat *r_io       = res_buf + tgid * D_MODEL;
    device half   *n_out      = norm_h  + tgid * D_MODEL;
    threadgroup float red[8];

    uint base = lid * 8u;
    float4 ov0 = float4(*(device const bfloat4 *)(op_o + base + 0u));
    float4 ov1 = float4(*(device const bfloat4 *)(op_o + base + 4u));
    float sq1 = simd_sum(dot(ov0, ov0) + dot(ov1, ov1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 r0  = float4(*(device const bfloat4 *)(r_io + base + 0u));
    float4 r1  = float4(*(device const bfloat4 *)(r_io + base + 4u));
    float4 pw0 = *(device const float4 *)(pw + base + 0u);
    float4 pw1 = *(device const float4 *)(pw + base + 4u);
    float4 xn0 = r0 + ov0 * inv1 * pw0;
    float4 xn1 = r1 + ov1 * inv1 * pw1;
    *(device bfloat4 *)(r_io + base + 0u) = bfloat4(xn0);
    *(device bfloat4 *)(r_io + base + 4u) = bfloat4(xn1);

    float sq2 = simd_sum(dot(xn0, xn0) + dot(xn1, xn1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = red[0];
    float4 fw0 = *(device const float4 *)(fw + base + 0u);
    float4 fw1 = *(device const float4 *)(fw + base + 4u);
    *(device half4 *)(n_out + base + 0u) = half4(xn0 * inv2 * fw0);
    *(device half4 *)(n_out + base + 4u) = half4(xn1 * inv2 * fw1);
}

template <uint NT>
inline void run_swiglu_sgr4_nt(
    device const BlockQ4_0 *w_gate,
    device const BlockQ4_0 *w_up,
    device const half      *norm_h,
    device BlockQ8_0       *wq8,
    uint tgid,
    uint r0,
    uint B,
    threadgroup half *sb_T,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    const uint r_warp = r0 + uint(sgitg) * 8u;
    const uint r_in_8 = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair  = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);

    device const BlockQ4_0 *wg = w_gate + ulong(r_warp + r_in_8) * 64ul;
    device const BlockQ4_0 *wu = w_up   + ulong(r_warp + r_in_8) * 64ul;

    simdgroup_float8x8 g[NT], u[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        g[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        u[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    PrefQ4 pg = load_pref_q4(wg, qpair);
    PrefQ4 pu = load_pref_q4(wu, qpair);

    for (uint blk2 = 0u; blk2 < 64u; blk2 += 2u) {
        load_sbt_128thr_pad40(norm_h, D_MODEL, blk2 * 32u, B, sb_T, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            uint k_off = b * 32u, next_blk = blk2 + b + 1u;
            PrefQ4 ng = pg, nu = pu;
            if (next_blk < 64u) {
                ng = load_pref_q4(wg + next_blk, qpair);
                nu = load_pref_q4(wu + next_blk, qpair);
            }

            simdgroup_half8x8 mwg0, mwg1, mwg2, mwg3;
            simdgroup_half8x8 mwu0, mwu1, mwu2, mwu3;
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

    threadgroup float *tg_sw = (threadgroup float *)sb_T;
    const uint col = uint(sgitg) * 8u + r_in_8;
    const uint c0  = qpair * 2u;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        uint tok0 = t * 8u + c0;
        auto eg = g[t].thread_elements(), eu = u[t].thread_elements();
        tg_sw[(tok0 + 0u) * 32u + col] = (eg[0] / (1.0f + fast::exp(-eg[0]))) * eu[0];
        tg_sw[(tok0 + 1u) * 32u + col] = (eg[1] / (1.0f + fast::exp(-eg[1]))) * eu[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t_rel = uint(tiitg) >> 3u;
    const uint sub8  = uint(tiitg) & 7u;
    const uint c4    = sub8 * 4u;
    for (uint t_abs = t_rel; t_abs < B; t_abs += 16u) {
        float4 hv = *(threadgroup const float4 *)(tg_sw + t_abs * 32u + c4);
        float amax = max(max(fabs(hv.x), fabs(hv.y)), max(fabs(hv.z), fabs(hv.w)));
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        amax = max(amax, simd_shuffle_xor(amax, 4u));
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char4 q4 = char4(rint(hv * id));
        device BlockQ8_0 &bq = wq8[tgid * 32u + t_abs];
        if (sub8 == 0u) bq.d = half(amax * (1.0f / 127.0f));
        *(device packed_ushort2 *)(&bq.qs[sub8 * 2u]) = as_type<ushort2>(q4);
    }
}

kernel void k_pre_swiglu_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint r0 = tgid * 32u;
    if (r0 >= D_FFN) return;

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *norm_h     = (device const half *)(scratch + OFF_NORM);
    device BlockQ8_0 *wq8         = (device BlockQ8_0 *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    uint B = min(ch->batch_len, 32u);
    LayerDesc ld = ctrl->layers[il];
    device const BlockQ4_0 *w_gate = (device const BlockQ4_0 *)(gguf_base + ulong(ld.ffn_gate_off));
    device const BlockQ4_0 *w_up   = (device const BlockQ4_0 *)(gguf_base + ulong(ld.ffn_up_off));
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    if (B <= 8u)       run_swiglu_sgr4_nt<1u>(w_gate, w_up, norm_h, wq8, tgid, r0, B, sb_T, tiitg, sgitg, lane);
    else if (B <= 16u) run_swiglu_sgr4_nt<2u>(w_gate, w_up, norm_h, wq8, tgid, r0, B, sb_T, tiitg, sgitg, lane);
    else if (B <= 24u) run_swiglu_sgr4_nt<3u>(w_gate, w_up, norm_h, wq8, tgid, r0, B, sb_T, tiitg, sgitg, lane);
    else               run_swiglu_sgr4_nt<4u>(w_gate, w_up, norm_h, wq8, tgid, r0, B, sb_T, tiitg, sgitg, lane);
}

// Zero-Spill Software-Pipelined `Split-K = 4` `simdgroup_barrier` `ffn_down` (`128` TGs x `128` threads, 5.0 KB = 6 TGs/core!)
template <uint NT>
inline void run_ffn_down_sk4_nt(
    device const BlockQ4_0 *w_down,
    device const BlockQ8_0 *wq8,
    device bfloat          *ff_bf,
    uint r0,
    uint B,
    threadgroup half *sb_all,
    ushort sgitg,
    ushort lane
) {
    const uint r_warp    = r0;
    const uint r_in_8    = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair     = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint blk_start = uint(sgitg) * 60u;
    const uint blk_end   = blk_start + 60u;

    threadgroup half *sb_T = sb_all + uint(sgitg) * (16u * PRE_SBT_STRIDE);

    device const BlockQ4_0 *wd0 = w_down + ulong(r_warp + 0u + r_in_8) * 240ul;
    device const BlockQ4_0 *wd1 = w_down + ulong(r_warp + 8u + r_in_8) * 240ul;

    simdgroup_float8x8 mc0[NT], mc1[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        mc0[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        mc1[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    PrefQ4 pw0 = load_pref_q4(wd0 + blk_start, qpair);
    PrefQ4 pw1 = load_pref_q4(wd1 + blk_start, qpair);
    const bool valid_tok = (uint(lane) < B);

    half  qd  = 0.0h;
    uint2 qu0 = uint2(0u), qu1 = uint2(0u), qu2 = uint2(0u), qu3 = uint2(0u);
    if (valid_tok) {
        device const BlockQ8_0 &bq0 = wq8[blk_start * 32u + uint(lane)];
        qd  = bq0.d;
        qu0 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(&bq0.qs[0u])));
        qu1 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(&bq0.qs[4u])));
        qu2 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(&bq0.qs[8u])));
        qu3 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(&bq0.qs[12u])));
    }

    for (uint blk = blk_start; blk < blk_end; ++blk) {
        simdgroup_half8x8 mw00, mw01, mw02, mw03, mw10, mw11, mw12, mw13;
        unpack_pref_h2(pw0, mw00, mw01, mw02, mw03);
        unpack_pref_h2(pw1, mw10, mw11, mw12, mw13);

        threadgroup half *st = sb_T + uint(lane);
        half nqd = qd;
        {
            half4 h0 = half4(as_type<char4>(qu0.x)) * qd, h1 = half4(as_type<char4>(qu0.y)) * qd;
            half4 h2 = half4(as_type<char4>(qu1.x)) * qd, h3 = half4(as_type<char4>(qu1.y)) * qd;
            st[0u  * PRE_SBT_STRIDE] = h0.x; st[1u  * PRE_SBT_STRIDE] = h0.y; st[2u  * PRE_SBT_STRIDE] = h0.z; st[3u  * PRE_SBT_STRIDE] = h0.w;
            st[4u  * PRE_SBT_STRIDE] = h1.x; st[5u  * PRE_SBT_STRIDE] = h1.y; st[6u  * PRE_SBT_STRIDE] = h1.z; st[7u  * PRE_SBT_STRIDE] = h1.w;
            st[8u  * PRE_SBT_STRIDE] = h2.x; st[9u  * PRE_SBT_STRIDE] = h2.y; st[10u * PRE_SBT_STRIDE] = h2.z; st[11u * PRE_SBT_STRIDE] = h2.w;
            st[12u * PRE_SBT_STRIDE] = h3.x; st[13u * PRE_SBT_STRIDE] = h3.y; st[14u * PRE_SBT_STRIDE] = h3.z; st[15u * PRE_SBT_STRIDE] = h3.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (blk + 1u < blk_end && valid_tok) {
                device const BlockQ8_0 &nbq = wq8[(blk + 1u) * 32u + uint(lane)];
                nqd = nbq.d;
                qu0 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(&nbq.qs[0u])));
                qu1 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(&nbq.qs[4u])));
            }
            PrefQ4 nw0 = (blk + 1u < blk_end) ? load_pref_q4(wd0 + blk + 1u, qpair) : pw0;
            PrefQ4 nw1 = (blk + 1u < blk_end) ? load_pref_q4(wd1 + blk + 1u, qpair) : pw1;

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 x0, x1;
                simdgroup_load(x0, sb_T + 0u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x1, sb_T + 8u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_multiply_accumulate(mc0[t], mw00, x0, mc0[t]);
                simdgroup_multiply_accumulate(mc0[t], mw01, x1, mc0[t]);
                simdgroup_multiply_accumulate(mc1[t], mw10, x0, mc1[t]);
                simdgroup_multiply_accumulate(mc1[t], mw11, x1, mc1[t]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            pw0 = nw0; pw1 = nw1;
        }
        {
            half4 h0 = half4(as_type<char4>(qu2.x)) * qd, h1 = half4(as_type<char4>(qu2.y)) * qd;
            half4 h2 = half4(as_type<char4>(qu3.x)) * qd, h3 = half4(as_type<char4>(qu3.y)) * qd;
            st[0u  * PRE_SBT_STRIDE] = h0.x; st[1u  * PRE_SBT_STRIDE] = h0.y; st[2u  * PRE_SBT_STRIDE] = h0.z; st[3u  * PRE_SBT_STRIDE] = h0.w;
            st[4u  * PRE_SBT_STRIDE] = h1.x; st[5u  * PRE_SBT_STRIDE] = h1.y; st[6u  * PRE_SBT_STRIDE] = h1.z; st[7u  * PRE_SBT_STRIDE] = h1.w;
            st[8u  * PRE_SBT_STRIDE] = h2.x; st[9u  * PRE_SBT_STRIDE] = h2.y; st[10u * PRE_SBT_STRIDE] = h2.z; st[11u * PRE_SBT_STRIDE] = h2.w;
            st[12u * PRE_SBT_STRIDE] = h3.x; st[13u * PRE_SBT_STRIDE] = h3.y; st[14u * PRE_SBT_STRIDE] = h3.z; st[15u * PRE_SBT_STRIDE] = h3.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (blk + 1u < blk_end && valid_tok) {
                device const BlockQ8_0 &nbq = wq8[(blk + 1u) * 32u + uint(lane)];
                qu2 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(&nbq.qs[8u])));
                qu3 = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(&nbq.qs[12u])));
            }

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < NT; ++t) {
                simdgroup_half8x8 x2, x3;
                simdgroup_load(x2, sb_T + 0u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_load(x3, sb_T + 8u * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0,0), false);
                simdgroup_multiply_accumulate(mc0[t], mw02, x2, mc0[t]);
                simdgroup_multiply_accumulate(mc0[t], mw03, x3, mc0[t]);
                simdgroup_multiply_accumulate(mc1[t], mw12, x2, mc1[t]);
                simdgroup_multiply_accumulate(mc1[t], mw13, x3, mc1[t]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        qd = nqd;
    }

    constexpr uint I1 = (NT >= 2u) ? 1u : 0u;
    constexpr uint I2 = (NT >= 3u) ? 2u : 0u;
    constexpr uint I3 = (NT >= 4u) ? 3u : 0u;
    threadgroup float *red_f = (threadgroup float *)sb_all;
    const uint c0 = qpair * 2u;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg > 0u) {
        threadgroup float *mr = red_f + (uint(sgitg) - 1u) * 256u;
        auto e00 = mc0[0].thread_elements(), e10 = mc1[0].thread_elements();
        mr[(c0 + 0u) * 16u + 0u + r_in_8] = e00[0]; mr[(c0 + 1u) * 16u + 0u + r_in_8] = e00[1];
        mr[(c0 + 0u) * 16u + 8u + r_in_8] = e10[0]; mr[(c0 + 1u) * 16u + 8u + r_in_8] = e10[1];
        if (NT >= 2u) {
            auto e01 = mc0[I1].thread_elements(), e11 = mc1[I1].thread_elements();
            mr[(8u + c0 + 0u) * 16u + 0u + r_in_8] = e01[0]; mr[(8u + c0 + 1u) * 16u + 0u + r_in_8] = e01[1];
            mr[(8u + c0 + 0u) * 16u + 8u + r_in_8] = e11[0]; mr[(8u + c0 + 1u) * 16u + 8u + r_in_8] = e11[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        auto e00 = mc0[0].thread_elements(), e10 = mc1[0].thread_elements();
        write_sk4_tile_bf(c0, c0, e00[0], e00[1], e10[0], e10[1], r_warp, r_in_8, B, D_MODEL, ff_bf, red_f);
        if (NT >= 2u) {
            auto e01 = mc0[I1].thread_elements(), e11 = mc1[I1].thread_elements();
            write_sk4_tile_bf(8u + c0, 8u + c0, e01[0], e01[1], e11[0], e11[1], r_warp, r_in_8, B, D_MODEL, ff_bf, red_f);
        }
    }

    if (NT >= 3u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg > 0u) {
            threadgroup float *mr = red_f + (uint(sgitg) - 1u) * 256u;
            auto e02 = mc0[I2].thread_elements(), e12 = mc1[I2].thread_elements();
            mr[(c0 + 0u) * 16u + 0u + r_in_8] = e02[0]; mr[(c0 + 1u) * 16u + 0u + r_in_8] = e02[1];
            mr[(c0 + 0u) * 16u + 8u + r_in_8] = e12[0]; mr[(c0 + 1u) * 16u + 8u + r_in_8] = e12[1];
            if (NT >= 4u) {
                auto e03 = mc0[I3].thread_elements(), e13 = mc1[I3].thread_elements();
                mr[(8u + c0 + 0u) * 16u + 0u + r_in_8] = e03[0]; mr[(8u + c0 + 1u) * 16u + 0u + r_in_8] = e03[1];
                mr[(8u + c0 + 0u) * 16u + 8u + r_in_8] = e13[0]; mr[(8u + c0 + 1u) * 16u + 8u + r_in_8] = e13[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            auto e02 = mc0[I2].thread_elements(), e12 = mc1[I2].thread_elements();
            write_sk4_tile_bf(16u + c0, c0, e02[0], e02[1], e12[0], e12[1], r_warp, r_in_8, B, D_MODEL, ff_bf, red_f);
            if (NT >= 4u) {
                auto e03 = mc0[I3].thread_elements(), e13 = mc1[I3].thread_elements();
                write_sk4_tile_bf(24u + c0, 8u + c0, e03[0], e03[1], e13[0], e13[1], r_warp, r_in_8, B, D_MODEL, ff_bf, red_f);
            }
        }
    }
}

kernel void k_pre_ffn_down_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint r0 = tgid * 16u;
    if (r0 >= D_MODEL) return;

    device const KernelCtrl *ctrl  = (device const KernelCtrl *)(scratch);
    device bfloat *ff_bf           = (device bfloat *)(scratch + OFF_NORM);
    device const BlockQ8_0 *wq8    = (device const BlockQ8_0 *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    uint B = min(ch->batch_len, 32u);
    device const BlockQ4_0 *w_down = (device const BlockQ4_0 *)(gguf_base + ulong(ctrl->layers[il].ffn_down_off));
    threadgroup half sb_all[4 * 16 * PRE_SBT_STRIDE];

    if (B <= 8u)       run_ffn_down_sk4_nt<1u>(w_down, wq8, ff_bf, r0, B, sb_all, sgitg, lane);
    else if (B <= 16u) run_ffn_down_sk4_nt<2u>(w_down, wq8, ff_bf, r0, B, sb_all, sgitg, lane);
    else if (B <= 24u) run_ffn_down_sk4_nt<3u>(w_down, wq8, ff_bf, r0, B, sb_all, sgitg, lane);
    else               run_ffn_down_sk4_nt<4u>(w_down, wq8, ff_bf, r0, B, sb_all, sgitg, lane);
}

kernel void k_pre_post_ffn_prenorm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint lid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device bfloat *res_buf        = (device bfloat *)(scratch + OFF_RES);
    device const bfloat *ff_bf    = (device const bfloat *)(scratch + OFF_NORM);
    device half *norm_h           = (device half *)(scratch + OFF_NORM);

    uint B = min(ch->batch_len, 32u);
    if (tgid >= B) return;

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float *pfw     = (device const float *)(gguf_base + ulong(ld.post_ffn_norm_off));
    device const bfloat *ff_o   = ff_bf   + tgid * D_MODEL;
    device bfloat *r_io         = res_buf + tgid * D_MODEL;
    float eps = ctrl->rms_eps;
    threadgroup float red[8];

    uint base = lid * 8u;
    float4 fv0 = float4(*(device const bfloat4 *)(ff_o + base + 0u));
    float4 fv1 = float4(*(device const bfloat4 *)(ff_o + base + 4u));
    float sq1 = simd_sum(dot(fv0, fv0) + dot(fv1, fv1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 r0   = float4(*(device const bfloat4 *)(r_io + base + 0u));
    float4 r1   = float4(*(device const bfloat4 *)(r_io + base + 4u));
    float4 pfw0 = *(device const float4 *)(pfw + base + 0u);
    float4 pfw1 = *(device const float4 *)(pfw + base + 4u);
    float4 xn0  = r0 + fv0 * inv1 * pfw0;
    float4 xn1  = r1 + fv1 * inv1 * pfw1;
    *(device bfloat4 *)(r_io + base + 0u) = bfloat4(xn0);
    *(device bfloat4 *)(r_io + base + 4u) = bfloat4(xn1);
    float sq2 = dot(xn0, xn0) + dot(xn1, xn1);

    if (il + 1u < N_LAYERS) {
        sq2 = simd_sum(sq2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) red[sg_id] = sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
            if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = red[0];
        device const float *nxw = (device const float *)(gguf_base + ulong(ctrl->layers[il + 1u].attn_norm_off));
        device half *n_out      = norm_h + tgid * D_MODEL;
        float4 nxw0 = *(device const float4 *)(nxw + base + 0u);
        float4 nxw1 = *(device const float4 *)(nxw + base + 4u);
        *(device half4 *)(n_out + base + 0u) = half4(xn0 * inv2 * nxw0);
        *(device half4 *)(n_out + base + 4u) = half4(xn1 * inv2 * nxw1);
    } else if (ch->sample_last != 0u && tgid == (B - 1u)) {
        sq2 = simd_sum(sq2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) red[sg_id] = sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
            if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = red[0];
        device const float *out_w = (device const float *)(gguf_base + ulong(ctrl->out_norm_off));
        device half *sx_h         = (device half *)(scratch + OFF_LM_SXH);
        float4 ow0 = *(device const float4 *)(out_w + base + 0u);
        float4 ow1 = *(device const float4 *)(out_w + base + 4u);
        *(device half4 *)(sx_h + base + 0u) = half4(xn0 * inv2 * ow0);
        *(device half4 *)(sx_h + base + 4u) = half4(xn1 * inv2 * ow1);
    }
}

// ============================================================================
// PART 3: Ephemeral 2D-Tiled `B <= 256` Long-Prefill Pipeline (`Split-K = 1`!)
// Mapped transiently via `mmap(MAP_ANON)` + `newBufferWithBytesNoCopy:` only during
// long cold prefills (`uncached > 64`), then unmapped immediately via `munmap`!
// ============================================================================

inline void eph_offsets(
    ulong S,
    thread ulong &off_res,
    thread ulong &off_norm,
    thread ulong &off_work,
    thread ulong &off_ff
) {
    off_res  = 4096ul;
    off_norm = off_res  + S * 4096ul;
    off_work = off_norm + S * 4096ul;
    off_ff   = off_work + S * 15360ul;
}

// 2D `[64 rows x 32 tokens]` `2-blk` (`64` K/barrier, `5.0 KB` SRAM = 6 TGs/core, `Split-K = 1`, coalesced `half4` `src_T` loads!)
inline void run_eph_mm_64x32_2blk(
    device const BlockQ4_0 *w_base,
    uint r0,
    uint r_limit,
    uint K_blks,
    device const half *src_T,
    ulong S,
    device bfloat *dst_bf,
    uint dst_stride,
    device half *v_cache_layer,
    uint base_pos,
    bool is_swa,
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

    simdgroup_float8x8 mc0[4], mc1[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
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
        if (t0 + 32u <= B) {
            *(threadgroup half4 *)(st + 0u)  = *(device const half4 *)(sp + 0u);
            *(threadgroup half4 *)(st + 4u)  = *(device const half4 *)(sp + 4u);
            *(threadgroup half4 *)(st + 8u)  = *(device const half4 *)(sp + 8u);
            *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) st[j] = (t0 + ld_c16 + j < B) ? sp[j] : 0.0h;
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
                for (uint t = 0u; t < 4u; ++t) {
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
    if (v_cache_layer == nullptr) {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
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
    } else {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < 4u; ++t) {
            uint tok0 = t0 + t * 8u + c0;
            auto e0 = mc0[t].thread_elements(), e1 = mc1[t].thread_elements();
            if (tok0 + 0u < B) {
                uint p0 = base_pos + tok0 + 0u;
                ulong sl0 = is_swa ? ulong(p0 & SWA_RING_MASK) : ulong(p0);
                v_cache_layer[sl0 * ulong(D_KV) + r_warp + 0u + r_in_8] = half(e0[0]);
                if (act1) v_cache_layer[sl0 * ulong(D_KV) + r_warp + 8u + r_in_8] = half(e1[0]);
            }
            if (tok0 + 1u < B) {
                uint p1 = base_pos + tok0 + 1u;
                ulong sl1 = is_swa ? ulong(p1 & SWA_RING_MASK) : ulong(p1);
                v_cache_layer[sl1 * ulong(D_KV) + r_warp + 0u + r_in_8] = half(e0[1]);
                if (act1) v_cache_layer[sl1 * ulong(D_KV) + r_warp + 8u + r_in_8] = half(e1[1]);
            }
        }
    }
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
    uint B    = ch->batch_len;
    ulong S   = ulong(ch->eph_info & 0xFFFFu);
    uint slot = ch->eph_info >> 16u;
    if (tgid >= B) return;

    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const uint *tok_ids    = (device const uint *)(eph + ulong(slot) * 1024ul);
    device bfloat *res_buf        = (device bfloat *)(eph + off_res);
    device half   *norm_T         = (device half   *)(eph + off_norm);

    threadgroup float red[8];
    uint tok = tok_ids[tgid];
    device const BlockQ6_K *emb_row = (device const BlockQ6_K *)(gguf_base + ulong(ctrl->tok_embd_off) + ulong(tok) * 1680ul);
    device const float *nw          = (device const float *)(gguf_base + ulong(ctrl->layers[0].attn_norm_off));

    device bfloat *r_dst = res_buf + ulong(tgid) * ulong(D_MODEL);
    uint base = lid * 8u;
    float4 v0 = float4(
        dequant_q6k_elem(emb_row, base + 0u), dequant_q6k_elem(emb_row, base + 1u),
        dequant_q6k_elem(emb_row, base + 2u), dequant_q6k_elem(emb_row, base + 3u)
    );
    float4 v1 = float4(
        dequant_q6k_elem(emb_row, base + 4u), dequant_q6k_elem(emb_row, base + 5u),
        dequant_q6k_elem(emb_row, base + 6u), dequant_q6k_elem(emb_row, base + 7u)
    );
    *(device bfloat4 *)(r_dst + base + 0u) = bfloat4(v0);
    *(device bfloat4 *)(r_dst + base + 4u) = bfloat4(v1);

    float sq = simd_sum(dot(v0, v0) + dot(v1, v1));
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    half4 h0 = half4(v0 * inv * (*(device const float4 *)(nw + base + 0u)));
    half4 h1 = half4(v1 * inv * (*(device const float4 *)(nw + base + 4u)));
    norm_T[ulong(base + 0u) * S + tgid] = h0.x; norm_T[ulong(base + 1u) * S + tgid] = h0.y;
    norm_T[ulong(base + 2u) * S + tgid] = h0.z; norm_T[ulong(base + 3u) * S + tgid] = h0.w;
    norm_T[ulong(base + 4u) * S + tgid] = h1.x; norm_T[ulong(base + 5u) * S + tgid] = h1.y;
    norm_T[ulong(base + 6u) * S + tgid] = h1.z; norm_T[ulong(base + 7u) * S + tgid] = h1.w;
}

kernel void k_eph_shortconv_in_mm(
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
    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    run_eph_mm_64x32_2blk(
        (device const BlockQ4_0 *)(gguf_base + ulong(ld.op0_off)),
        tgid.x * 64u, 6144u, 64u,
        (device const half *)(eph + off_norm), S,
        (device bfloat *)(eph + off_work), 6144u,
        nullptr, 0u, false,
        tgid.y * 32u, B, sb_T, tiitg, sgitg, lane
    );
}

kernel void k_eph_shortconv_state(
    device const uchar     *gguf_base  [[buffer(0)]],
    device uchar           *scratch    [[buffer(1)]],
    device float           *conv_cache [[buffer(3)]],
    device const uint      *il_ptr     [[buffer(4)]],
    device const ChunkCtrl *ch         [[buffer(5)]],
    device uchar           *eph        [[buffer(6)]],
    uint   tgid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    uint d = tgid * 32u + uint(lane);
    if (d >= D_MODEL) return;

    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];

    device const bfloat *bcx_bf = (device const bfloat *)(eph + off_work);
    device half         *sc_T   = (device half *)(eph + off_norm) + ulong(d) * S;
    device const float  *cw     = (device const float *)(gguf_base + ulong(ld.op1_off)) + d * 7u;
    device float        *cstate = conv_cache + ulong(ld.state_idx) * (6ul * D_MODEL);

    float s0 = cstate[0u * D_MODEL + d], s1 = cstate[1u * D_MODEL + d];
    float s2 = cstate[2u * D_MODEL + d], s3 = cstate[3u * D_MODEL + d];
    float s4 = cstate[4u * D_MODEL + d], s5 = cstate[5u * D_MODEL + d];
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3], w4 = cw[4], w5 = cw[5], w6 = cw[6];

    for (uint i = 0u; i < B; ++i) {
        device const bfloat *row = bcx_bf + ulong(i) * 6144ul;
        float u = float(row[d]) * float(row[4096u + d]);
        float z = s0*w0 + s1*w1 + s2*w2 + s3*w3 + s4*w4 + s5*w5 + u*w6;
        sc_T[i] = half(float(row[2048u + d]) * z);
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = u;
    }

    cstate[0u * D_MODEL + d] = s0; cstate[1u * D_MODEL + d] = s1;
    cstate[2u * D_MODEL + d] = s2; cstate[3u * D_MODEL + d] = s3;
    cstate[4u * D_MODEL + d] = s4; cstate[5u * D_MODEL + d] = s5;
}

kernel void k_eph_attn_qkvg_mm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device half            *kv_cache  [[buffer(2)]],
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
    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *norm_T     = (device const half *)(eph + off_norm);
    device bfloat     *work_bf    = (device bfloat *)(eph + off_work);
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];

    if (tgid.x < 32u) {
        run_eph_mm_64x32_2blk((device const BlockQ4_0 *)(gguf_base + ulong(ld.op0_off)), tgid.x * 64u, D_MODEL, 64u, norm_T, S, work_bf, 2576u, nullptr, 0u, false, t0, B, sb_T, tiitg, sgitg, lane);
    } else if (tgid.x < 40u) {
        run_eph_mm_64x32_2blk((device const BlockQ4_0 *)(gguf_base + ulong(ld.op1_off)), (tgid.x - 32u) * 64u, D_KV, 64u, norm_T, S, work_bf + 2048u, 2576u, nullptr, 0u, false, t0, B, sb_T, tiitg, sgitg, lane);
    } else if (tgid.x < 48u) {
        bool is_swa = (ld.kind == LAYER_ATTN_SWA);
        ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
        device half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
        device half *v_cache_layer = is_swa
            ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
            : (kv_cache    + (ulong(ld.state_idx) * 2ul + 1ul) * kv_layer_stride);
        run_eph_mm_64x32_2blk((device const BlockQ4_0 *)(gguf_base + ulong(ld.op2_off)), (tgid.x - 40u) * 64u, D_KV, 64u, norm_T, S, nullptr, 0u, v_cache_layer, ch->base_pos, is_swa, t0, B, sb_T, tiitg, sgitg, lane);
    } else if (tgid.x == 48u) {
        run_eph_mm_64x32_2blk((device const BlockQ4_0 *)(gguf_base + ulong(ld.op4_off)), 0u, 16u, 64u, norm_T, S, work_bf + 2560u, 2576u, nullptr, 0u, false, t0, B, sb_T, tiitg, sgitg, lane);
    }
}

kernel void k_eph_attn_qknorm_rope_kv(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device half            *kv_cache  [[buffer(2)]],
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

    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device bfloat *work_bf        = (device bfloat *)(eph + off_work);

    uint t = tgid;
    uint p = ch->base_pos + t;
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    bool is_swa = (ld.kind == LAYER_ATTN_SWA);
    float eps = ctrl->rms_eps;

    ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
    device half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
    device half *k_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 0ul) * kv_layer_stride);
    ulong p_slot = is_swa ? ulong(p & SWA_RING_MASK) : ulong(p);

    device bfloat *t_base = work_bf + ulong(t) * 2576ul;
    if (lid < 16u) {
        float g = float(t_base[2560u + lid]);
        t_base[2560u + lid] = bfloat(1.0f / (1.0f + fast::exp(-g)));
    }

    for (uint h20 = sg_id; h20 < 20u; h20 += 8u) {
        bool is_q = (h20 < 16u);
        uint h_off = is_q ? (h20 * 128u) : (2048u + (h20 - 16u) * 128u);
        device const float *nw = (device const float *)(gguf_base + ulong(is_q ? ld.op5_off : ld.op6_off));

        uint i0 = lane, i1 = lane + 32u;
        float a0 = float(t_base[h_off + i0]),       a1 = float(t_base[h_off + i1]);
        float b0 = float(t_base[h_off + i0 + 64u]), b1 = float(t_base[h_off + i1 + 64u]);
        float inv_rms = rsqrt(simd_sum(a0*a0 + a1*a1 + b0*b0 + b1*b1) * (1.0f / 128.0f) + eps);
        a0 = a0 * inv_rms * nw[i0]; a1 = a1 * inv_rms * nw[i1];
        b0 = b0 * inv_rms * nw[i0 + 64u]; b1 = b1 * inv_rms * nw[i1 + 64u];

        if (is_swa) {
            float ang0 = float(p) * ctrl->inv_freq_swa[i0], ang1 = float(p) * ctrl->inv_freq_swa[i1];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0), c1 = precise::cos(ang1), s1 = precise::sin(ang1);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0, ra1 = a1*c1 - b1*s1, rb1 = b1*c1 + a1*s1;
            a0 = ra0; b0 = rb0; a1 = ra1; b1 = rb1;
        } else {
            float ang0 = float(p) * ctrl->inv_freq_global[i0];
            float c0 = precise::cos(ang0), s0 = precise::sin(ang0);
            float ra0 = a0*c0 - b0*s0, rb0 = b0*c0 + a0*s0;
            a0 = ra0; b0 = rb0;
        }

        if (is_q) {
            t_base[h_off + i0] = bfloat(a0); t_base[h_off + i1] = bfloat(a1);
            t_base[h_off + i0 + 64u] = bfloat(b0); t_base[h_off + i1 + 64u] = bfloat(b1);
        } else {
            device half *k_dst = k_cache_layer + p_slot * ulong(D_KV) + (h20 - 16u) * 128u;
            k_dst[i0] = half(a0); k_dst[i1] = half(a1);
            k_dst[i0 + 64u] = half(b0); k_dst[i1 + 64u] = half(b1);
        }
    }
}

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
    uint  kv_h  = tgid & 3u;
    uint  t_grp = (tgid >> 2u) * 4u;
    if (t_grp >= B) return;

    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device half         *attn_T   = (device half *)(eph + off_norm);
    device const bfloat *work_bf  = (device const bfloat *)(eph + off_work);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    bool is_swa   = (ld.kind == LAYER_ATTN_SWA);
    uint base_pos = ch->base_pos;

    ulong kv_layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
    device const half *swa_kv_base = kv_cache + 12ul * kv_layer_stride;
    device const half *k_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 0ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 0ul) * kv_layer_stride);
    device const half *v_cache_layer = is_swa
        ? (swa_kv_base + (ulong(ld.state_idx) * 2ul + 1ul) * (ulong(SWA_RING_CAP) * ulong(D_KV)))
        : (kv_cache    + (ulong(ld.state_idx) * 2ul + 1ul) * kv_layer_stride);

    constexpr uint KV_STRIDE = 136u;
    threadgroup half  s_kv[32 * KV_STRIDE];
    threadgroup float s_sc[16 * 32];
    threadgroup half  s_p[16 * 32];
    threadgroup float s_m[16];
    threadgroup float s_l[16];
    threadgroup float s_alpha[16];

    {
        uint qr  = uint(tiitg) >> 3u;
        uint d16 = (uint(tiitg) & 7u) * 16u;
        uint qt  = t_grp + (qr >> 2u);
        uint qh  = kv_h * 4u + (qr & 3u);
        threadgroup half *qd = s_kv + qr * KV_STRIDE + d16;
        if (qt < B) {
            device const bfloat *qp = work_bf + ulong(qt) * 2576ul + qh * 128u + d16;
            const float qs = 0.08838834764831845f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; j += 4u) {
                *(threadgroup half4 *)(qd + j) = half4(float4(*(device const bfloat4 *)(qp + j)) * qs);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; j += 4u) *(threadgroup half4 *)(qd + j) = half4(0.0h);
        }
        if (tiitg < 16u) {
            s_m[tiitg] = -1e30f;
            s_l[tiitg] = 0.0f;
            s_alpha[tiitg] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 mq0[16], mq1[16];
    #pragma clang loop unroll(full)
    for (uint ik = 0u; ik < 16u; ++ik) {
        simdgroup_load(mq0[ik], s_kv + 0u * KV_STRIDE + ik * 8u, KV_STRIDE, ulong2(0,0), false);
        simdgroup_load(mq1[ik], s_kv + 8u * KV_STRIDE + ik * 8u, KV_STRIDE, ulong2(0,0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mo0[4], mo1[4];
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < 4u; ++d) {
        mo0[d] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        mo1[d] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    const uint r_in_8   = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair    = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint col_base = uint(sg_id) * 32u + qpair * 2u;

    uint p_first   = base_pos + t_grp;
    uint p_last    = base_pos + min(t_grp + 3u, B - 1u);
    uint min_start = (is_swa && p_first >= SWA_WINDOW) ? (p_first - (SWA_WINDOW - 1u)) : 0u;

    const uint ld_k = uint(tiitg) >> 2u;
    const uint ld_d = (uint(tiitg) & 3u) * 32u;

    for (uint kp0 = min_start; kp0 <= p_last; kp0 += 32u) {
        uint kp_cur = kp0 + ld_k;
        threadgroup half *kd = s_kv + ld_k * KV_STRIDE + ld_d;
        if (kp_cur <= p_last) {
            ulong kslot = is_swa ? ulong(kp_cur & SWA_RING_MASK) : ulong(kp_cur);
            device const half *kp_ptr = k_cache_layer + kslot * ulong(D_KV) + kv_h * 128u + ld_d;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = *(device const half4 *)(kp_ptr + j);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 16u; ++ik) {
            simdgroup_half8x8 mk;
            simdgroup_load(mk, s_kv + (uint(sg_id) * 8u) * KV_STRIDE + ik * 8u, KV_STRIDE, ulong2(0,0), true);
            simdgroup_multiply_accumulate(ms0, mq0[ik], mk, ms0);
            simdgroup_multiply_accumulate(ms1, mq1[ik], mk, ms1);
        }
        simdgroup_store(ms0, s_sc + 0u * 32u + uint(sg_id) * 8u, 32u, ulong2(0,0), false);
        simdgroup_store(ms1, s_sc + 8u * 32u + uint(sg_id) * 8u, 32u, ulong2(0,0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r4 = 0u; r4 < 4u; ++r4) {
            uint qr = uint(sg_id) * 4u + r4;
            uint qt = t_grp + (qr >> 2u);
            uint q_pos = base_pos + qt;
            uint q_min = (is_swa && q_pos >= SWA_WINDOW) ? (q_pos - (SWA_WINDOW - 1u)) : 0u;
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

        if (kp_cur <= p_last) {
            ulong vslot = is_swa ? ulong(kp_cur & SWA_RING_MASK) : ulong(kp_cur);
            device const half *vp_ptr = v_cache_layer + vslot * ulong(D_KV) + kv_h * 128u + ld_d;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = *(device const half4 *)(vp_ptr + j);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 32u; j += 4u) *(threadgroup half4 *)(kd + j) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float al0 = s_alpha[r_in_8], al1 = s_alpha[8u + r_in_8];
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 4u; ++d) {
            mo0[d].thread_elements()[0] *= al0; mo0[d].thread_elements()[1] *= al0;
            mo1[d].thread_elements()[0] *= al1; mo1[d].thread_elements()[1] *= al1;
        }
        #pragma clang loop unroll(full)
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 mp0, mp1, mv0, mv1, mv2, mv3;
            simdgroup_load(mp0, s_p + 0u * 32u + ik * 8u, 32u, ulong2(0,0), false);
            simdgroup_load(mp1, s_p + 8u * 32u + ik * 8u, 32u, ulong2(0,0), false);
            simdgroup_load(mv0, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 0u,  KV_STRIDE, ulong2(0,0), false);
            simdgroup_load(mv1, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 8u,  KV_STRIDE, ulong2(0,0), false);
            simdgroup_load(mv2, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 16u, KV_STRIDE, ulong2(0,0), false);
            simdgroup_load(mv3, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 24u, KV_STRIDE, ulong2(0,0), false);
            simdgroup_multiply_accumulate(mo0[0], mp0, mv0, mo0[0]);
            simdgroup_multiply_accumulate(mo0[1], mp0, mv1, mo0[1]);
            simdgroup_multiply_accumulate(mo0[2], mp0, mv2, mo0[2]);
            simdgroup_multiply_accumulate(mo0[3], mp0, mv3, mo0[3]);
            simdgroup_multiply_accumulate(mo1[0], mp1, mv0, mo1[0]);
            simdgroup_multiply_accumulate(mo1[1], mp1, mv1, mo1[1]);
            simdgroup_multiply_accumulate(mo1[2], mp1, mv2, mo1[2]);
            simdgroup_multiply_accumulate(mo1[3], mp1, mv3, mo1[3]);
        }
        if (kp0 + 32u <= p_last) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    {
        uint qr0 = r_in_8;
        uint qt0 = t_grp + (qr0 >> 2u);
        if (qt0 < B) {
            uint qh0 = kv_h * 4u + (qr0 & 3u);
            float lr0 = s_l[qr0];
            float scale_g0 = (lr0 > 0.0f) ? (float(work_bf[ulong(qt0) * 2576ul + 2560u + qh0]) / lr0) : 0.0f;
            uint row_base0 = qh0 * 128u + col_base;
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < 4u; ++d) {
                auto eo = mo0[d].thread_elements();
                attn_T[ulong(row_base0 + d * 8u + 0u) * S + qt0] = half(eo[0] * scale_g0);
                attn_T[ulong(row_base0 + d * 8u + 1u) * S + qt0] = half(eo[1] * scale_g0);
            }
        }
    }
    {
        uint qr1 = 8u + r_in_8;
        uint qt1 = t_grp + (qr1 >> 2u);
        if (qt1 < B) {
            uint qh1 = kv_h * 4u + (qr1 & 3u);
            float lr1 = s_l[qr1];
            float scale_g1 = (lr1 > 0.0f) ? (float(work_bf[ulong(qt1) * 2576ul + 2560u + qh1]) / lr1) : 0.0f;
            uint row_base1 = qh1 * 128u + col_base;
            #pragma clang loop unroll(full)
            for (uint d = 0u; d < 4u; ++d) {
                auto eo = mo1[d].thread_elements();
                attn_T[ulong(row_base1 + d * 8u + 0u) * S + qt1] = half(eo[0] * scale_g1);
                attn_T[ulong(row_base1 + d * 8u + 1u) * S + qt1] = half(eo[1] * scale_g1);
            }
        }
    }
}

kernel void k_eph_linear_out_mm(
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
    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    uint w_off = (ld.kind == LAYER_SHORTCONV) ? ld.op2_off : ld.op3_off;
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    run_eph_mm_64x32_2blk(
        (device const BlockQ4_0 *)(gguf_base + ulong(w_off)),
        tgid.x * 64u, D_MODEL, 64u,
        (device const half *)(eph + off_norm), S,
        (device bfloat *)(eph + off_work), D_MODEL,
        nullptr, 0u, false,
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

    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float *pw = (device const float *)(gguf_base + ulong(ld.post_attn_norm_off));
    device const float *fw = (device const float *)(gguf_base + ulong(ld.ffn_norm_off));
    float eps = ctrl->rms_eps;

    device const bfloat *op_o = (device const bfloat *)(eph + off_work) + ulong(tgid) * ulong(D_MODEL);
    device bfloat       *r_io = (device bfloat *)(eph + off_res)        + ulong(tgid) * ulong(D_MODEL);
    device half         *norm_T = (device half *)(eph + off_norm);
    threadgroup float red[8];

    uint base = lid * 8u;
    float4 ov0 = float4(*(device const bfloat4 *)(op_o + base + 0u));
    float4 ov1 = float4(*(device const bfloat4 *)(op_o + base + 4u));
    float sq1 = simd_sum(dot(ov0, ov0) + dot(ov1, ov1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 r0  = float4(*(device const bfloat4 *)(r_io + base + 0u));
    float4 r1  = float4(*(device const bfloat4 *)(r_io + base + 4u));
    float4 pw0 = *(device const float4 *)(pw + base + 0u);
    float4 pw1 = *(device const float4 *)(pw + base + 4u);
    float4 xn0 = r0 + ov0 * inv1 * pw0;
    float4 xn1 = r1 + ov1 * inv1 * pw1;
    *(device bfloat4 *)(r_io + base + 0u) = bfloat4(xn0);
    *(device bfloat4 *)(r_io + base + 4u) = bfloat4(xn1);

    float sq2 = simd_sum(dot(xn0, xn0) + dot(xn1, xn1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) red[sg_id] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = red[0];

    half4 h0 = half4(xn0 * inv2 * (*(device const float4 *)(fw + base + 0u)));
    half4 h1 = half4(xn1 * inv2 * (*(device const float4 *)(fw + base + 4u)));
    norm_T[ulong(base + 0u) * S + tgid] = h0.x; norm_T[ulong(base + 1u) * S + tgid] = h0.y;
    norm_T[ulong(base + 2u) * S + tgid] = h0.z; norm_T[ulong(base + 3u) * S + tgid] = h0.w;
    norm_T[ulong(base + 4u) * S + tgid] = h1.x; norm_T[ulong(base + 5u) * S + tgid] = h1.y;
    norm_T[ulong(base + 6u) * S + tgid] = h1.z; norm_T[ulong(base + 7u) * S + tgid] = h1.w;
}

kernel void k_eph_swiglu_mm(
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

    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const BlockQ4_0 *w_gate = (device const BlockQ4_0 *)(gguf_base + ulong(ld.ffn_gate_off));
    device const BlockQ4_0 *w_up   = (device const BlockQ4_0 *)(gguf_base + ulong(ld.ffn_up_off));
    device const half      *norm_T = (device const half *)(eph + off_norm);
    device half            *hb_T   = (device half *)(eph + off_work);

    const uint r_warp = r0 + uint(sgitg) * 8u;
    const uint r_in_8 = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair  = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);

    device const BlockQ4_0 *wg = w_gate + ulong(r_warp + r_in_8) * 64ul;
    device const BlockQ4_0 *wu = w_up   + ulong(r_warp + r_in_8) * 64ul;

    simdgroup_float8x8 g[4], u[4];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < 4u; ++t) {
        g[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        u[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    }

    threadgroup half sb_T[64 * PRE_SBT_STRIDE];
    const uint ld_k   = uint(tiitg) >> 1u;
    const uint ld_c16 = (uint(tiitg) & 1u) * 16u;

    PrefQ4 pg = load_pref_q4(wg, qpair);
    PrefQ4 pu = load_pref_q4(wu, qpair);

    for (uint blk2 = 0u; blk2 < 64u; blk2 += 2u) {
        device const half *sp = norm_T + ulong(blk2 * 32u + ld_k) * S + t0 + ld_c16;
        threadgroup half  *st = sb_T + ld_k * PRE_SBT_STRIDE + ld_c16;
        if (t0 + 32u <= B) {
            *(threadgroup half4 *)(st + 0u)  = *(device const half4 *)(sp + 0u);
            *(threadgroup half4 *)(st + 4u)  = *(device const half4 *)(sp + 4u);
            *(threadgroup half4 *)(st + 8u)  = *(device const half4 *)(sp + 8u);
            *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) st[j] = (t0 + ld_c16 + j < B) ? sp[j] : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 2u; ++b) {
            uint k_off = b * 32u, next_blk = blk2 + b + 1u;
            PrefQ4 ng = (next_blk < 64u) ? load_pref_q4(wg + next_blk, qpair) : pg;
            PrefQ4 nu = (next_blk < 64u) ? load_pref_q4(wu + next_blk, qpair) : pu;

            simdgroup_half8x8 mwg0, mwg1, mwg2, mwg3, mwu0, mwu1, mwu2, mwu3;
            unpack_pref_h2(pg, mwg0, mwg1, mwg2, mwg3);
            unpack_pref_h2(pu, mwu0, mwu1, mwu2, mwu3);

            #pragma clang loop unroll(full)
            for (uint t = 0u; t < 4u; ++t) {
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
    for (uint t = 0u; t < 4u; ++t) {
        uint tok0 = tok_w + t * 8u;
        auto eg = g[t].thread_elements(), eu = u[t].thread_elements();
        float v0 = (eg[0] / (1.0f + fast::exp(-eg[0]))) * eu[0];
        float v1 = (eg[1] / (1.0f + fast::exp(-eg[1]))) * eu[1];
        if (tok0 + 1u < B) {
            *(device half2 *)(dst_row + tok0) = half2(half(v0), half(v1));
        } else if (tok0 < B) {
            dst_row[tok0] = half(v0);
        }
    }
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
    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    threadgroup half sb_T[64 * PRE_SBT_STRIDE];

    run_eph_mm_64x32_2blk(
        (device const BlockQ4_0 *)(gguf_base + ulong(ctrl->layers[il].ffn_down_off)),
        tgid.x * 64u, D_MODEL, 240u,
        (device const half *)(eph + off_work), S,
        (device bfloat *)(eph + off_ff), D_MODEL,
        nullptr, 0u, false,
        tgid.y * 32u, B, sb_T, tiitg, sgitg, lane
    );
}

kernel void k_eph_post_ffn_prenorm(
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

    ulong off_res, off_norm, off_work, off_ff;
    eph_offsets(S, off_res, off_norm, off_work, off_ff);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float  *pfw  = (device const float *)(gguf_base + ulong(ld.post_ffn_norm_off));
    device const bfloat *ff_o = (device const bfloat *)(eph + off_ff)  + ulong(tgid) * ulong(D_MODEL);
    device bfloat       *r_io = (device bfloat *)(eph + off_res)       + ulong(tgid) * ulong(D_MODEL);
    device half         *norm_T = (device half *)(eph + off_norm);
    float eps = ctrl->rms_eps;
    threadgroup float red[8];

    uint base = lid * 8u;
    float4 fv0 = float4(*(device const bfloat4 *)(ff_o + base + 0u));
    float4 fv1 = float4(*(device const bfloat4 *)(ff_o + base + 4u));
    float sq1 = simd_sum(dot(fv0, fv0) + dot(fv1, fv1));
    if (lane == 0u) red[sg_id] = sq1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv1 = red[0];

    float4 r0   = float4(*(device const bfloat4 *)(r_io + base + 0u));
    float4 r1   = float4(*(device const bfloat4 *)(r_io + base + 4u));
    float4 pfw0 = *(device const float4 *)(pfw + base + 0u);
    float4 pfw1 = *(device const float4 *)(pfw + base + 4u);
    float4 xn0  = r0 + fv0 * inv1 * pfw0;
    float4 xn1  = r1 + fv1 * inv1 * pfw1;
    *(device bfloat4 *)(r_io + base + 0u) = bfloat4(xn0);
    *(device bfloat4 *)(r_io + base + 4u) = bfloat4(xn1);
    float sq2 = dot(xn0, xn0) + dot(xn1, xn1);

    if (il + 1u < N_LAYERS) {
        sq2 = simd_sum(sq2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) red[sg_id] = sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
            if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = red[0];
        device const float *nxw = (device const float *)(gguf_base + ulong(ctrl->layers[il + 1u].attn_norm_off));
        half4 h0 = half4(xn0 * inv2 * (*(device const float4 *)(nxw + base + 0u)));
        half4 h1 = half4(xn1 * inv2 * (*(device const float4 *)(nxw + base + 4u)));
        norm_T[ulong(base + 0u) * S + tgid] = h0.x; norm_T[ulong(base + 1u) * S + tgid] = h0.y;
        norm_T[ulong(base + 2u) * S + tgid] = h0.z; norm_T[ulong(base + 3u) * S + tgid] = h0.w;
        norm_T[ulong(base + 4u) * S + tgid] = h1.x; norm_T[ulong(base + 5u) * S + tgid] = h1.y;
        norm_T[ulong(base + 6u) * S + tgid] = h1.z; norm_T[ulong(base + 7u) * S + tgid] = h1.w;
    } else if (ch->sample_last != 0u && tgid == (B - 1u)) {
        sq2 = simd_sum(sq2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) red[sg_id] = sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float s = simd_sum((lane < 8u) ? red[lane] : 0.0f);
            if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv2 = red[0];
        device const float *out_w = (device const float *)(gguf_base + ulong(ctrl->out_norm_off));
        device half *sx_h         = (device half *)(scratch + OFF_LM_SXH);
        float4 ow0 = *(device const float4 *)(out_w + base + 0u);
        float4 ow1 = *(device const float4 *)(out_w + base + 4u);
        *(device half4 *)(sx_h + base + 0u) = half4(xn0 * inv2 * ow0);
        *(device half4 *)(sx_h + base + 4u) = half4(xn1 * inv2 * ow1);
    }
}
