#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint N_LAYERS        = 64u;
constant uint N_GDN_LAYERS    = 48u;
constant uint N_ATTN_LAYERS   = 16u;
constant uint D_MODEL         = 5120u;
constant uint D_FFN           = 17408u;
constant uint N_HEAD          = 24u;
constant uint N_HEAD_KV       = 4u;
constant uint HEAD_DIM        = 256u;
constant uint ROPE_DIM        = 64u;
constant uint D_Q_OUT         = 6144u;
constant uint D_QG            = 12288u;
constant uint D_KV            = 1024u;

constant uint SSM_STATE_SIZE  = 128u;
constant uint SSM_N_K_HEADS   = 16u;
constant uint SSM_N_V_HEADS   = 48u;
constant uint SSM_INNER_SIZE  = 6144u;
constant uint SSM_CONV_DIM    = 10240u;

constant uint N_VOCAB_TOTAL   = 248320u;

constant uint LAYER_GDN       = 0u;
constant uint LAYER_FULL_ATTN = 1u;

constant uint WTYPE_Q2_0      = 42u;
constant uint WTYPE_PQ2_0     = 142u;
constant uint WTYPE_PTQ1_0    = 143u;

constant ulong GDN_SSM_LAYER_F32  = 48ul * 128ul * 128ul; // 786,432 floats / layer
constant ulong GDN_CONV_BASE_F32  = 48ul * GDN_SSM_LAYER_F32;
constant ulong GDN_CONV_LAYER_F32 = 3ul * 10240ul;        // 30,720 floats / layer

// Scratch & ephemeral offsets are prepended by Zig's compile-time arena planner in metal4.zig.

struct LayerDesc {
    uint kind;
    uint state_idx;
    uint attn_norm_off32;
    uint post_attn_norm_off32;
    uint ffn_gate_off32;
    uint ffn_up_off32;
    uint ffn_down_off32;
    uint op0_off32;
    uint op1_off32;
    uint op2_off32;
    uint op3_off32;
    uint op4_off32;
    uint op5_off32;
    uint op6_off32;
    uint op7_off32;
    uint op8_off32;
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
    uint  rng_seed;
    uint  n_recent;
    uint  sample_last;
    uint  out_token;
    uint  weight_type;
    uint  tok_embd_off32;
    uint  output_norm_off32;
    uint  output_off32;
    uint  gdn_v_grouped;
    uint  inv_token_embd;
    uint  sign_5120_off;
    uint  sign_6144_off;
    uint  sign_17408_off;
    uint  recent_tokens[64];
    float inv_freq[32];
    uint  signs_bits[896];
    LayerDesc layers[64];
};

struct ChunkCtrl {
    uint token_ids[8];
    uint base_pos;
    uint batch_len;
    uint sample_last;
    uint eph_info;
};

struct __attribute__((packed)) BlockPQ2_0 {
    half   d;
    ushort qs[16]; // 128 x 2-bit trits {0,1,2} -> {-1,0,+1}
};

struct __attribute__((packed)) BlockQ2_0 {
    half   d;
    ushort qs[8];  // 64 x 2-bit trits {0,1,2} -> {-1,0,+1}
};

struct __attribute__((packed)) BlockPTQ1_0 {
    uchar qs[26];  // base-3 packed 128 trits (16*5 + 8*5 + 2*4)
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

inline float silu(float x) {
    return x / (1.0f + fast::exp(-x));
}

inline float sign_bit_f32(device const uint *signs_bits, uint idx) {
    return ((signs_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u ? -1.0f : 1.0f;
}

inline float4 sign_bit_f32x4(device const uint *signs_bits, uint idx4) {
    uint word = signs_bits[idx4 >> 5u] >> (idx4 & 31u);
    return float4(
        (word & 1u) != 0u ? -1.0f : 1.0f,
        (word & 2u) != 0u ? -1.0f : 1.0f,
        (word & 4u) != 0u ? -1.0f : 1.0f,
        (word & 8u) != 0u ? -1.0f : 1.0f
    );
}

// ============================================================================
// 1-Barrier Register+SIMD 1024-Point Normalized Sylvester FWHT Helpers
// ============================================================================

inline void fwht8_inplace(thread float4 &lo, thread float4 &hi) {
    // Stage 0 (stride 1)
    float4 t0 = float4(lo.x + lo.y, lo.x - lo.y, lo.z + lo.w, lo.z - lo.w);
    float4 t1 = float4(hi.x + hi.y, hi.x - hi.y, hi.z + hi.w, hi.z - hi.w);
    // Stage 1 (stride 2)
    float4 u0 = float4(t0.x + t0.z, t0.y + t0.w, t0.x - t0.z, t0.y - t0.w);
    float4 u1 = float4(t1.x + t1.z, t1.y + t1.w, t1.x - t1.z, t1.y - t1.w);
    // Stage 2 (stride 4)
    lo = u0 + u1;
    hi = u0 - u1;
}

inline void fwht256_simd_inplace(thread float4 &lo, thread float4 &hi, ushort lane) {
    fwht8_inplace(lo, hi);
    #pragma clang loop unroll(full)
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        float4 o_lo = simd_shuffle_xor(lo, ushort(mask));
        float4 o_hi = simd_shuffle_xor(hi, ushort(mask));
        bool is_hi = (uint(lane) & mask) != 0u;
        lo = is_hi ? (o_lo - lo) : (lo + o_lo);
        hi = is_hi ? (o_hi - hi) : (hi + o_hi);
    }
}

// Completes a 1024-pt FWHT across 128 threads (`lid128` in 0..127) using `smem[1024]` and 1 barrier.
// Outputs 4 float2 results per thread for indices `0+2*lid128`, `256+2*lid128`, `512+2*lid128`, `768+2*lid128`.
inline void fwht1024_finish_128t(
    float4 lo,
    float4 hi,
    uint lid128,
    ushort lane,
    threadgroup float *smem,
    thread float2 &r0,
    thread float2 &r1,
    thread float2 &r2,
    thread float2 &r3
) {
    fwht256_simd_inplace(lo, hi, lane);
    *(threadgroup float4 *)(smem + lid128 * 8u + 0u) = lo;
    *(threadgroup float4 *)(smem + lid128 * 8u + 4u) = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint j = lid128 * 2u;
    float2 a0 = *(threadgroup const float2 *)(smem +   0u + j);
    float2 a1 = *(threadgroup const float2 *)(smem + 256u + j);
    float2 a2 = *(threadgroup const float2 *)(smem + 512u + j);
    float2 a3 = *(threadgroup const float2 *)(smem + 768u + j);
    float2 b0 = a0 + a1, b1 = a0 - a1;
    float2 b2 = a2 + a3, b3 = a2 - a3;
    r0 = (b0 + b2) * 0.03125f;
    r1 = (b1 + b3) * 0.03125f;
    r2 = (b0 - b2) * 0.03125f;
    r3 = (b1 - b3) * 0.03125f;
}

// ============================================================================
// Quantized Dequantization & Decode MatVec Cores (PQ2_0, PTQ1_0, Q2_0)
// ============================================================================

inline void init_ptq1_lut(threadgroup half4 *lut0, threadgroup half *lut1, uint lid, uint tg_size) {
    for (uint idx = lid; idx < 256u; idx += tg_size) {
        uint b = idx;
        uint q = b * 3u; half t0 = half(int(q >> 8u) - 1); b = q & 255u;
        q = b * 3u;      half t1 = half(int(q >> 8u) - 1); b = q & 255u;
        q = b * 3u;      half t2 = half(int(q >> 8u) - 1); b = q & 255u;
        q = b * 3u;      half t3 = half(int(q >> 8u) - 1); b = q & 255u;
        q = b * 3u;      half t4 = half(int(q >> 8u) - 1);
        lut0[idx] = half4(t0, t1, t2, t3);
        lut1[idx] = t4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Dequantize 8 consecutive elements [base_k .. base_k + 7] of a quantized row (base_k % 8 == 0).
inline void dequant_row8(
    device const uchar *w_base,
    uint wtype,
    uint row,
    uint K,
    uint base_k,
    thread float4 &lo,
    thread float4 &hi
) {
    if (wtype == WTYPE_PQ2_0) {
        uint n_blks = K >> 7u;
        uint b = base_k >> 7u;
        uint in_blk = base_k & 127u;
        device const BlockPQ2_0 &blk = ((device const BlockPQ2_0 *)w_base)[ulong(row) * ulong(n_blks) + b];
        float d = float(blk.d);
        ushort w = blk.qs[in_blk >> 3u];
        lo = float4(
            float(int(w & 3u) - 1),
            float(int((w >> 2u) & 3u) - 1),
            float(int((w >> 4u) & 3u) - 1),
            float(int((w >> 6u) & 3u) - 1)
        ) * d;
        hi = float4(
            float(int((w >> 8u) & 3u) - 1),
            float(int((w >> 10u) & 3u) - 1),
            float(int((w >> 12u) & 3u) - 1),
            float(int((w >> 14u) & 3u) - 1)
        ) * d;
    } else if (wtype == WTYPE_Q2_0) {
        uint n_blks = K >> 6u;
        uint b = base_k >> 6u;
        uint in_blk = base_k & 63u;
        device const BlockQ2_0 &blk = ((device const BlockQ2_0 *)w_base)[ulong(row) * ulong(n_blks) + b];
        float d = float(blk.d);
        ushort w = blk.qs[in_blk >> 3u];
        lo = float4(
            float(int(w & 3u) - 1),
            float(int((w >> 2u) & 3u) - 1),
            float(int((w >> 4u) & 3u) - 1),
            float(int((w >> 6u) & 3u) - 1)
        ) * d;
        hi = float4(
            float(int((w >> 8u) & 3u) - 1),
            float(int((w >> 10u) & 3u) - 1),
            float(int((w >> 12u) & 3u) - 1),
            float(int((w >> 14u) & 3u) - 1)
        ) * d;
    } else {
        // PTQ1_0: dequantize arbitrary 8 elements within the 128-weight block
        uint n_blks = K >> 7u;
        uint b = base_k >> 7u;
        uint in_blk = base_k & 127u;
        device const BlockPTQ1_0 &blk = ((device const BlockPTQ1_0 *)w_base)[ulong(row) * ulong(n_blks) + b];
        float d = float(blk.d);
        float out[8];
        const uchar pow3[5] = { 1u, 3u, 9u, 27u, 81u };
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint k = in_blk + i;
            uchar bv;
            uint n;
            if (k < 80u) {
                n = k >> 4u;
                bv = blk.qs[k & 15u];
            } else if (k < 120u) {
                uint r = k - 80u;
                n = r >> 3u;
                bv = blk.qs[16u + (r & 7u)];
            } else {
                uint r = k - 120u;
                n = r >> 1u;
                bv = blk.qs[24u + (r & 1u)];
            }
            uchar q = uchar(bv * pow3[n]);
            int xi = int((uint(q) * 3u) >> 8u) - 1;
            out[i] = float(xi) * d;
        }
        lo = float4(out[0], out[1], out[2], out[3]);
        hi = float4(out[4], out[5], out[6], out[7]);
    }
}

// ============================================================================
// Peak-Roofline Constant-LUT FP16 PQ2_0 Decode MatVec (200+ GB/s on M4 Pro!)
// File-scope 2 KiB constant half4 PQ2_CLUT[256] (L1 constant cache):
// Zero threadgroup SRAM, zero barriers, zero bit-ops, zero I2H conversions,
// zero bsum, 100% bit-exact {-1.0h, 0.0h, +1.0h} into half4 FMA!
// ============================================================================

constant half4 PQ2_CLUT[256] = {
    half4(-1,-1,-1,-1), half4(0,-1,-1,-1), half4(1,-1,-1,-1), half4(2,-1,-1,-1),
    half4(-1, 0,-1,-1), half4(0, 0,-1,-1), half4(1, 0,-1,-1), half4(2, 0,-1,-1),
    half4(-1, 1,-1,-1), half4(0, 1,-1,-1), half4(1, 1,-1,-1), half4(2, 1,-1,-1),
    half4(-1, 2,-1,-1), half4(0, 2,-1,-1), half4(1, 2,-1,-1), half4(2, 2,-1,-1),
    half4(-1,-1, 0,-1), half4(0,-1, 0,-1), half4(1,-1, 0,-1), half4(2,-1, 0,-1),
    half4(-1, 0, 0,-1), half4(0, 0, 0,-1), half4(1, 0, 0,-1), half4(2, 0, 0,-1),
    half4(-1, 1, 0,-1), half4(0, 1, 0,-1), half4(1, 1, 0,-1), half4(2, 1, 0,-1),
    half4(-1, 2, 0,-1), half4(0, 2, 0,-1), half4(1, 2, 0,-1), half4(2, 2, 0,-1),
    half4(-1,-1, 1,-1), half4(0,-1, 1,-1), half4(1,-1, 1,-1), half4(2,-1, 1,-1),
    half4(-1, 0, 1,-1), half4(0, 0, 1,-1), half4(1, 0, 1,-1), half4(2, 0, 1,-1),
    half4(-1, 1, 1,-1), half4(0, 1, 1,-1), half4(1, 1, 1,-1), half4(2, 1, 1,-1),
    half4(-1, 2, 1,-1), half4(0, 2, 1,-1), half4(1, 2, 1,-1), half4(2, 2, 1,-1),
    half4(-1,-1, 2,-1), half4(0,-1, 2,-1), half4(1,-1, 2,-1), half4(2,-1, 2,-1),
    half4(-1, 0, 2,-1), half4(0, 0, 2,-1), half4(1, 0, 2,-1), half4(2, 0, 2,-1),
    half4(-1, 1, 2,-1), half4(0, 1, 2,-1), half4(1, 1, 2,-1), half4(2, 1, 2,-1),
    half4(-1, 2, 2,-1), half4(0, 2, 2,-1), half4(1, 2, 2,-1), half4(2, 2, 2,-1),
    half4(-1,-1,-1, 0), half4(0,-1,-1, 0), half4(1,-1,-1, 0), half4(2,-1,-1, 0),
    half4(-1, 0,-1, 0), half4(0, 0,-1, 0), half4(1, 0,-1, 0), half4(2, 0,-1, 0),
    half4(-1, 1,-1, 0), half4(0, 1,-1, 0), half4(1, 1,-1, 0), half4(2, 1,-1, 0),
    half4(-1, 2,-1, 0), half4(0, 2,-1, 0), half4(1, 2,-1, 0), half4(2, 2,-1, 0),
    half4(-1,-1, 0, 0), half4(0,-1, 0, 0), half4(1,-1, 0, 0), half4(2,-1, 0, 0),
    half4(-1, 0, 0, 0), half4(0, 0, 0, 0), half4(1, 0, 0, 0), half4(2, 0, 0, 0),
    half4(-1, 1, 0, 0), half4(0, 1, 0, 0), half4(1, 1, 0, 0), half4(2, 1, 0, 0),
    half4(-1, 2, 0, 0), half4(0, 2, 0, 0), half4(1, 2, 0, 0), half4(2, 2, 0, 0),
    half4(-1,-1, 1, 0), half4(0,-1, 1, 0), half4(1,-1, 1, 0), half4(2,-1, 1, 0),
    half4(-1, 0, 1, 0), half4(0, 0, 1, 0), half4(1, 0, 1, 0), half4(2, 0, 1, 0),
    half4(-1, 1, 1, 0), half4(0, 1, 1, 0), half4(1, 1, 1, 0), half4(2, 1, 1, 0),
    half4(-1, 2, 1, 0), half4(0, 2, 1, 0), half4(1, 2, 1, 0), half4(2, 2, 1, 0),
    half4(-1,-1, 2, 0), half4(0,-1, 2, 0), half4(1,-1, 2, 0), half4(2,-1, 2, 0),
    half4(-1, 0, 2, 0), half4(0, 0, 2, 0), half4(1, 0, 2, 0), half4(2, 0, 2, 0),
    half4(-1, 1, 2, 0), half4(0, 1, 2, 0), half4(1, 1, 2, 0), half4(2, 1, 2, 0),
    half4(-1, 2, 2, 0), half4(0, 2, 2, 0), half4(1, 2, 2, 0), half4(2, 2, 2, 0),
    half4(-1,-1,-1, 1), half4(0,-1,-1, 1), half4(1,-1,-1, 1), half4(2,-1,-1, 1),
    half4(-1, 0,-1, 1), half4(0, 0,-1, 1), half4(1, 0,-1, 1), half4(2, 0,-1, 1),
    half4(-1, 1,-1, 1), half4(0, 1,-1, 1), half4(1, 1,-1, 1), half4(2, 1,-1, 1),
    half4(-1, 2,-1, 1), half4(0, 2,-1, 1), half4(1, 2,-1, 1), half4(2, 2,-1, 1),
    half4(-1,-1, 0, 1), half4(0,-1, 0, 1), half4(1,-1, 0, 1), half4(2,-1, 0, 1),
    half4(-1, 0, 0, 1), half4(0, 0, 0, 1), half4(1, 0, 0, 1), half4(2, 0, 0, 1),
    half4(-1, 1, 0, 1), half4(0, 1, 0, 1), half4(1, 1, 0, 1), half4(2, 1, 0, 1),
    half4(-1, 2, 0, 1), half4(0, 2, 0, 1), half4(1, 2, 0, 1), half4(2, 2, 0, 1),
    half4(-1,-1, 1, 1), half4(0,-1, 1, 1), half4(1,-1, 1, 1), half4(2,-1, 1, 1),
    half4(-1, 0, 1, 1), half4(0, 0, 1, 1), half4(1, 0, 1, 1), half4(2, 0, 1, 1),
    half4(-1, 1, 1, 1), half4(0, 1, 1, 1), half4(1, 1, 1, 1), half4(2, 1, 1, 1),
    half4(-1, 2, 1, 1), half4(0, 2, 1, 1), half4(1, 2, 1, 1), half4(2, 2, 1, 1),
    half4(-1,-1, 2, 1), half4(0,-1, 2, 1), half4(1,-1, 2, 1), half4(2,-1, 2, 1),
    half4(-1, 0, 2, 1), half4(0, 0, 2, 1), half4(1, 0, 2, 1), half4(2, 0, 2, 1),
    half4(-1, 1, 2, 1), half4(0, 1, 2, 1), half4(1, 1, 2, 1), half4(2, 1, 2, 1),
    half4(-1, 2, 2, 1), half4(0, 2, 2, 1), half4(1, 2, 2, 1), half4(2, 2, 2, 1),
    half4(-1,-1,-1, 2), half4(0,-1,-1, 2), half4(1,-1,-1, 2), half4(2,-1,-1, 2),
    half4(-1, 0,-1, 2), half4(0, 0,-1, 2), half4(1, 0,-1, 2), half4(2, 0,-1, 2),
    half4(-1, 1,-1, 2), half4(0, 1,-1, 2), half4(1, 1,-1, 2), half4(2, 1,-1, 2),
    half4(-1, 2,-1, 2), half4(0, 2,-1, 2), half4(1, 2,-1, 2), half4(2, 2,-1, 2),
    half4(-1,-1, 0, 2), half4(0,-1, 0, 2), half4(1,-1, 0, 2), half4(2,-1, 0, 2),
    half4(-1, 0, 0, 2), half4(0, 0, 0, 2), half4(1, 0, 0, 2), half4(2, 0, 0, 2),
    half4(-1, 1, 0, 2), half4(0, 1, 0, 2), half4(1, 1, 0, 2), half4(2, 1, 0, 2),
    half4(-1, 2, 0, 2), half4(0, 2, 0, 2), half4(1, 2, 0, 2), half4(2, 2, 0, 2),
    half4(-1,-1, 1, 2), half4(0,-1, 1, 2), half4(1,-1, 1, 2), half4(2,-1, 1, 2),
    half4(-1, 0, 1, 2), half4(0, 0, 1, 2), half4(1, 0, 1, 2), half4(2, 0, 1, 2),
    half4(-1, 1, 1, 2), half4(0, 1, 1, 2), half4(1, 1, 1, 2), half4(2, 1, 1, 2),
    half4(-1, 2, 1, 2), half4(0, 2, 1, 2), half4(1, 2, 1, 2), half4(2, 2, 1, 2),
    half4(-1,-1, 2, 2), half4(0,-1, 2, 2), half4(1,-1, 2, 2), half4(2,-1, 2, 2),
    half4(-1, 0, 2, 2), half4(0, 0, 2, 2), half4(1, 0, 2, 2), half4(2, 0, 2, 2),
    half4(-1, 1, 2, 2), half4(0, 1, 2, 2), half4(1, 1, 2, 2), half4(2, 1, 2, 2),
    half4(-1, 2, 2, 2), half4(0, 2, 2, 2), half4(1, 2, 2, 2), half4(2, 2, 2, 2),
};

template <uint K_BLKS>
inline float4 pq2_mv_4rows_6400(
    device const BlockPQ2_0 *w_base,
    device const half *x,
    ushort lane
) {
    const uint ix  = uint(lane) >> 2u; // 0..7 (8 blocks = 1024 weights/step)
    const uint sub = uint(lane) & 3u;  // 0..3 (32 weights = ushort4/lane)

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (uint ib = ix; ib < K_BLKS; ib += 8u) {
        device const half *xb = x + ib * 128u + sub * 32u;
        half4 x0 = *(device const half4 *)(xb +  0u);
        half4 x1 = *(device const half4 *)(xb +  4u);
        half4 x2 = *(device const half4 *)(xb +  8u);
        half4 x3 = *(device const half4 *)(xb + 12u);
        half4 x4 = *(device const half4 *)(xb + 16u);
        half4 x5 = *(device const half4 *)(xb + 20u);
        half4 x6 = *(device const half4 *)(xb + 24u);
        half4 x7 = *(device const half4 *)(xb + 28u);

        // Issue all 4 row loads up-front for 4x memory-level parallelism!
        float d0 = float(w_base[0ul * K_BLKS + ib].d);
        float d1 = float(w_base[1ul * K_BLKS + ib].d);
        float d2 = float(w_base[2ul * K_BLKS + ib].d);
        float d3 = float(w_base[3ul * K_BLKS + ib].d);
        ushort4 qw0 = *(device const packed_ushort4 *)(&w_base[0ul * K_BLKS + ib].qs[4u * sub]);
        ushort4 qw1 = *(device const packed_ushort4 *)(&w_base[1ul * K_BLKS + ib].qs[4u * sub]);
        ushort4 qw2 = *(device const packed_ushort4 *)(&w_base[2ul * K_BLKS + ib].qs[4u * sub]);
        ushort4 qw3 = *(device const packed_ushort4 *)(&w_base[3ul * K_BLKS + ib].qs[4u * sub]);

        #define PQ2_CLUT_DOT(QW, D, ACC) { \
            uchar2 b0 = as_type<uchar2>((QW).x); \
            uchar2 b1 = as_type<uchar2>((QW).y); \
            uchar2 b2 = as_type<uchar2>((QW).z); \
            uchar2 b3 = as_type<uchar2>((QW).w); \
            half4 a = PQ2_CLUT[b0.x] * x0; \
            a = fma(PQ2_CLUT[b0.y], x1, a); \
            a = fma(PQ2_CLUT[b1.x], x2, a); \
            a = fma(PQ2_CLUT[b1.y], x3, a); \
            a = fma(PQ2_CLUT[b2.x], x4, a); \
            a = fma(PQ2_CLUT[b2.y], x5, a); \
            a = fma(PQ2_CLUT[b3.x], x6, a); \
            a = fma(PQ2_CLUT[b3.y], x7, a); \
            ACC += (D) * ((float(a.x) + float(a.y)) + (float(a.z) + float(a.w))); \
        }
        PQ2_CLUT_DOT(qw0, d0, s0)
        PQ2_CLUT_DOT(qw1, d1, s1)
        PQ2_CLUT_DOT(qw2, d2, s2)
        PQ2_CLUT_DOT(qw3, d3, s3)
        #undef PQ2_CLUT_DOT
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

template <uint K_BLKS>
inline float4 pq2_mv_4rows(
    device const BlockPQ2_0 *w_base,
    device const half *x,
    ushort lane
) {
    const uint ix  = uint(lane) >> 2u;
    const uint sub = uint(lane) & 3u;
    const half4 sc = half4(1.0h, 0.25h, 0.0625h, 0.015625h);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    device const BlockPQ2_0 *w0 = w_base + 0ul * K_BLKS, *w1 = w_base + 1ul * K_BLKS;
    device const BlockPQ2_0 *w2 = w_base + 2ul * K_BLKS, *w3 = w_base + 3ul * K_BLKS;

    for (uint ib = ix; ib < K_BLKS; ib += 8u) {
        device const half *xb = x + ib * 128u + sub * 32u;
        half4 x0 = *(device const half4 *)(xb +  0u);
        half4 x1 = *(device const half4 *)(xb +  4u);
        half4 x2 = *(device const half4 *)(xb +  8u);
        half4 x3 = *(device const half4 *)(xb + 12u);
        half4 x4 = *(device const half4 *)(xb + 16u);
        half4 x5 = *(device const half4 *)(xb + 20u);
        half4 x6 = *(device const half4 *)(xb + 24u);
        half4 x7 = *(device const half4 *)(xb + 28u);
        half4 ssum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float bsum = -float(ssum.x + ssum.y + ssum.z + ssum.w);
        x0 *= sc; x1 *= sc; x2 *= sc; x3 *= sc;
        x4 *= sc; x5 *= sc; x6 *= sc; x7 *= sc;

        #define PQ2_DOT4(WP, ACC) { \
            device const BlockPQ2_0 &blk = WP[ib]; \
            ushort4 qw = *(device const packed_ushort4 *)(&blk.qs[4u * sub]); \
            uchar2 b0 = as_type<uchar2>(qw.x); \
            uchar2 b1 = as_type<uchar2>(qw.y); \
            uchar2 b2 = as_type<uchar2>(qw.z); \
            uchar2 b3 = as_type<uchar2>(qw.w); \
            half h = dot(half4(ushort4(b0.x & 3u, b0.x & 12u, b0.x & 48u, b0.x & 192u)), x0) \
                   + dot(half4(ushort4(b0.y & 3u, b0.y & 12u, b0.y & 48u, b0.y & 192u)), x1) \
                   + dot(half4(ushort4(b1.x & 3u, b1.x & 12u, b1.x & 48u, b1.x & 192u)), x2) \
                   + dot(half4(ushort4(b1.y & 3u, b1.y & 12u, b1.y & 48u, b1.y & 192u)), x3) \
                   + dot(half4(ushort4(b2.x & 3u, b2.x & 12u, b2.x & 48u, b2.x & 192u)), x4) \
                   + dot(half4(ushort4(b2.y & 3u, b2.y & 12u, b2.y & 48u, b2.y & 192u)), x5) \
                   + dot(half4(ushort4(b3.x & 3u, b3.x & 12u, b3.x & 48u, b3.x & 192u)), x6) \
                   + dot(half4(ushort4(b3.y & 3u, b3.y & 12u, b3.y & 48u, b3.y & 192u)), x7); \
            ACC += float(blk.d) * (float(h) + bsum); \
        }
        PQ2_DOT4(w0, s0) PQ2_DOT4(w1, s1) PQ2_DOT4(w2, s2) PQ2_DOT4(w3, s3)
        #undef PQ2_DOT4
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

template <uint K_BLKS_64>
inline float4 q2_mv_4rows(
    device const BlockQ2_0 *w_base,
    device const half *x,
    ushort lane
) {
    const uint ix  = uint(lane) >> 1u; // 0..15 (16 blocks = 1024 weights/step)
    const uint sub = uint(lane) & 1u;  // 0..1 (32 weights = ushort4/lane)
    const half4 sc = half4(1.0h, 0.25h, 0.0625h, 0.015625h);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    device const BlockQ2_0 *w0 = w_base + 0ul * K_BLKS_64, *w1 = w_base + 1ul * K_BLKS_64;
    device const BlockQ2_0 *w2 = w_base + 2ul * K_BLKS_64, *w3 = w_base + 3ul * K_BLKS_64;

    for (uint ib = ix; ib < K_BLKS_64; ib += 16u) {
        device const half *xb = x + ib * 64u + sub * 32u;
        half4 x0 = *(device const half4 *)(xb +  0u);
        half4 x1 = *(device const half4 *)(xb +  4u);
        half4 x2 = *(device const half4 *)(xb +  8u);
        half4 x3 = *(device const half4 *)(xb + 12u);
        half4 x4 = *(device const half4 *)(xb + 16u);
        half4 x5 = *(device const half4 *)(xb + 20u);
        half4 x6 = *(device const half4 *)(xb + 24u);
        half4 x7 = *(device const half4 *)(xb + 28u);
        half4 ssum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        float bsum = -float(ssum.x + ssum.y + ssum.z + ssum.w);
        x0 *= sc; x1 *= sc; x2 *= sc; x3 *= sc;
        x4 *= sc; x5 *= sc; x6 *= sc; x7 *= sc;

        #define Q2_DOT4(WP, ACC) { \
            device const BlockQ2_0 &blk = WP[ib]; \
            ushort4 qw = *(device const packed_ushort4 *)(&blk.qs[4u * sub]); \
            uchar2 b0 = as_type<uchar2>(qw.x); \
            uchar2 b1 = as_type<uchar2>(qw.y); \
            uchar2 b2 = as_type<uchar2>(qw.z); \
            uchar2 b3 = as_type<uchar2>(qw.w); \
            half h = dot(half4(ushort4(b0.x & 3u, b0.x & 12u, b0.x & 48u, b0.x & 192u)), x0) \
                   + dot(half4(ushort4(b0.y & 3u, b0.y & 12u, b0.y & 48u, b0.y & 192u)), x1) \
                   + dot(half4(ushort4(b1.x & 3u, b1.x & 12u, b1.x & 48u, b1.x & 192u)), x2) \
                   + dot(half4(ushort4(b1.y & 3u, b1.y & 12u, b1.y & 48u, b1.y & 192u)), x3) \
                   + dot(half4(ushort4(b2.x & 3u, b2.x & 12u, b2.x & 48u, b2.x & 192u)), x4) \
                   + dot(half4(ushort4(b2.y & 3u, b2.y & 12u, b2.y & 48u, b2.y & 192u)), x5) \
                   + dot(half4(ushort4(b3.x & 3u, b3.x & 12u, b3.x & 48u, b3.x & 192u)), x6) \
                   + dot(half4(ushort4(b3.y & 3u, b3.y & 12u, b3.y & 48u, b3.y & 192u)), x7); \
            ACC += float(blk.d) * (float(h) + bsum); \
        }
        Q2_DOT4(w0, s0) Q2_DOT4(w1, s1) Q2_DOT4(w2, s2) Q2_DOT4(w3, s3)
        #undef Q2_DOT4
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

template <uint K_BLKS>
inline float4 ptq1_mv_4rows(
    device const BlockPTQ1_0 *w_base,
    device const half *x,
    threadgroup const half4 *lut0,
    threadgroup const half  *lut1,
    ushort lane
) {
    const uint sub = uint(lane) & 7u;  // 0..7
    const uint ix  = uint(lane) >> 3u; // 0..3 (4 blocks = 512 weights/step)

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    device const BlockPTQ1_0 *w0 = w_base + 0ul * K_BLKS, *w1 = w_base + 1ul * K_BLKS;
    device const BlockPTQ1_0 *w2 = w_base + 2ul * K_BLKS, *w3 = w_base + 3ul * K_BLKS;

    for (uint ib = ix; ib < K_BLKS; ib += 4u) {
        device const half *xb = x + ib * 128u;
        half4 xa_v = half4(xb[sub], xb[sub + 16u], xb[sub + 32u], xb[sub + 48u]);
        half  xa4  = xb[sub + 64u];
        half4 xb_v = half4(xb[sub + 8u], xb[sub + 24u], xb[sub + 40u], xb[sub + 56u]);
        half  xb4  = xb[sub + 72u];
        half4 xc_v = half4(xb[80u + sub], xb[88u + sub], xb[96u + sub], xb[104u + sub]);
        half  xc4  = xb[112u + sub];
        half4 xh_v = (sub < 2u) ? half4(xb[120u + sub], xb[122u + sub], xb[124u + sub], xb[126u + sub]) : half4(0.0h);

        #define PTQ1_DOT(WP, ACC) { \
            device const BlockPTQ1_0 &blk = WP[ib]; \
            uchar ba = blk.qs[sub]; \
            uchar bb = blk.qs[8u + sub]; \
            uchar bc = blk.qs[16u + sub]; \
            half h = dot(lut0[ba], xa_v) + lut1[ba] * xa4 \
                   + dot(lut0[bb], xb_v) + lut1[bb] * xb4 \
                   + dot(lut0[bc], xc_v) + lut1[bc] * xc4; \
            if (sub < 2u) h += dot(lut0[blk.qs[24u + sub]], xh_v); \
            ACC += float(h) * float(blk.d); \
        }
        PTQ1_DOT(w0, s0) PTQ1_DOT(w1, s1) PTQ1_DOT(w2, s2) PTQ1_DOT(w3, s3)
        #undef PTQ1_DOT
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

template <uint K_BLKS_128>
inline float4 quant_mv_4rows(
    device const uchar *w_base,
    uint row0,
    uint wtype,
    device const half *x,
    threadgroup const half4 *lut0,
    threadgroup const half  *lut1,
    ushort lane
) {
    if (wtype == WTYPE_PQ2_0) {
        return pq2_mv_4rows<K_BLKS_128>((device const BlockPQ2_0 *)w_base + ulong(row0) * K_BLKS_128, x, lane);
    } else if (wtype == WTYPE_Q2_0) {
        return q2_mv_4rows<K_BLKS_128 * 2u>((device const BlockQ2_0 *)w_base + ulong(row0) * (K_BLKS_128 * 2ul), x, lane);
    } else {
        return ptq1_mv_4rows<K_BLKS_128>((device const BlockPTQ1_0 *)w_base + ulong(row0) * K_BLKS_128, x, lut0, lut1, lane);
    }
}

// ============================================================================
// PART 1: Decode (`B = 1`) Fused Kernels for Ternary-Bonsai-2.5-27B
// ============================================================================

// Fused Embedding Lookup + Inverse Hadamard + Layer-0 RMSNorm + Forward Hadamard!
// Dispatch: 1 TG x 640 threads (5 blocks of 128 threads, 20 KiB SRAM).
kernel void k_dec_embed_prenorm(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *res_buf         = (device float *)(scratch + OFF_RES);
    device float *xnorm_buf       = (device float *)(scratch + OFF_XNORM);
    device half  *rot_buf         = (device half  *)(scratch + OFF_ROT);

    threadgroup float smem[5 * 1024]; // 20 KiB
    threadgroup float red[20];

    const uint blk    = lid >> 7u;   // 0..4
    const uint lid128 = lid & 127u;  // 0..127
    const uint tok    = ctrl->token_ids[0];
    const uint wtype  = ctrl->weight_type;
    device const uchar *emb_base = gguf_base + off_bytes(ctrl->tok_embd_off32);
    threadgroup float *bsmem = smem + blk * 1024u;

    // 1. Dequantize 8 elements per thread -> optional Inverse FWHT-1024 + D_5120 -> res_buf
    float4 lo, hi;
    dequant_row8(emb_base, wtype, tok, D_MODEL, lid * 8u, lo, hi);

    if (ctrl->inv_token_embd != 0u) {
        float2 r0, r1, r2, r3;
        fwht1024_finish_128t(lo, hi, lid128, lane, bsmem, r0, r1, r2, r3);
        uint j = lid128 * 2u;
        uint s0 = ctrl->sign_5120_off + blk * 1024u;
        r0 *= float2(sign_bit_f32(ctrl->signs_bits, s0 +   0u + j), sign_bit_f32(ctrl->signs_bits, s0 +   0u + j + 1u));
        r1 *= float2(sign_bit_f32(ctrl->signs_bits, s0 + 256u + j), sign_bit_f32(ctrl->signs_bits, s0 + 256u + j + 1u));
        r2 *= float2(sign_bit_f32(ctrl->signs_bits, s0 + 512u + j), sign_bit_f32(ctrl->signs_bits, s0 + 512u + j + 1u));
        r3 *= float2(sign_bit_f32(ctrl->signs_bits, s0 + 768u + j), sign_bit_f32(ctrl->signs_bits, s0 + 768u + j + 1u));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup float2 *)(bsmem +   0u + j) = r0;
        *(threadgroup float2 *)(bsmem + 256u + j) = r1;
        *(threadgroup float2 *)(bsmem + 512u + j) = r2;
        *(threadgroup float2 *)(bsmem + 768u + j) = r3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lo = *(threadgroup const float4 *)(bsmem + lid128 * 8u + 0u);
        hi = *(threadgroup const float4 *)(bsmem + lid128 * 8u + 4u);
    }

    *(device float4 *)(res_buf + lid * 8u + 0u) = lo;
    *(device float4 *)(res_buf + lid * 8u + 4u) = hi;

    // 2. RMSNorm across all 5120 elements for Layer 0 attn_norm
    float sq = simd_sum(dot(lo, lo) + dot(hi, hi));
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((uint(lane) < 20u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    device const float *nw = (device const float *)(gguf_base + off_bytes(ctrl->layers[0].attn_norm_off32));
    float4 xn0 = lo * inv * (*(device const float4 *)(nw + lid * 8u + 0u));
    float4 xn1 = hi * inv * (*(device const float4 *)(nw + lid * 8u + 4u));
    // Layer 0 is GDN -> save unrotated x_norm for ssm_alpha / ssm_beta!
    *(device float4 *)(xnorm_buf + lid * 8u + 0u) = xn0;
    *(device float4 *)(xnorm_buf + lid * 8u + 4u) = xn1;

    // 3. Forward D_5120 + FWHT-1024 -> rot_buf[5120]
    xn0 *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_5120_off + lid * 8u + 0u);
    xn1 *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_5120_off + lid * 8u + 4u);
    float2 r0, r1, r2, r3;
    fwht1024_finish_128t(xn0, xn1, lid128, lane, bsmem, r0, r1, r2, r3);
    uint j = lid128 * 2u;
    *(device half2 *)(rot_buf + blk * 1024u +   0u + j) = half2(r0);
    *(device half2 *)(rot_buf + blk * 1024u + 256u + j) = half2(r1);
    *(device half2 *)(rot_buf + blk * 1024u + 512u + j) = half2(r2);
    *(device half2 *)(rot_buf + blk * 1024u + 768u + j) = half2(r3);
}

// Fused Residual Add + RMSNorm + (optional x_norm) + D_5120 + FWHT-1024!
// mode == 0: post_attn_norm -> rot_buf (FFN input)
// mode == 1: next layer attn_norm (or output_norm -> OFF_LM_SXH on layer 63!)
// Dispatch: 1 TG x 640 threads.
template <uint MODE>
inline void run_dec_res_rmsnorm_fwht(
    device const uchar *gguf_base,
    device uchar       *scratch,
    uint   il,
    threadgroup float  *smem,
    threadgroup float  *red,
    uint   lid,
    ushort sg_id,
    ushort lane
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float       *res_buf   = (device float *)(scratch + OFF_RES);
    device float       *xnorm_buf = (device float *)(scratch + OFF_XNORM);
    device const float *delta_buf = (device const float *)(scratch + OFF_WORK);
    device half        *rot_buf   = (device half  *)(scratch + OFF_ROT);

    const uint blk    = lid >> 7u;
    const uint lid128 = lid & 127u;
    threadgroup float *bsmem = smem + blk * 1024u;

    uint base = lid * 8u;
    float4 r0 = *(device const float4 *)(res_buf   + base + 0u) + *(device const float4 *)(delta_buf + base + 0u);
    float4 r1 = *(device const float4 *)(res_buf   + base + 4u) + *(device const float4 *)(delta_buf + base + 4u);
    *(device float4 *)(res_buf + base + 0u) = r0;
    *(device float4 *)(res_buf + base + 4u) = r1;

    float sq = simd_sum(dot(r0, r0) + dot(r1, r1));
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((uint(lane) < 20u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    uint nw_off32;
    bool write_xnorm = false;
    bool is_final = false;
    if (MODE == 0u) {
        nw_off32 = ctrl->layers[il].post_attn_norm_off32;
    } else if (il + 1u < N_LAYERS) {
        nw_off32 = ctrl->layers[il + 1u].attn_norm_off32;
        write_xnorm = (ctrl->layers[il + 1u].kind == LAYER_GDN);
    } else {
        nw_off32 = ctrl->output_norm_off32;
        is_final = true;
    }

    device const float *nw = (device const float *)(gguf_base + off_bytes(nw_off32));
    float4 xn0 = r0 * inv * (*(device const float4 *)(nw + base + 0u));
    float4 xn1 = r1 * inv * (*(device const float4 *)(nw + base + 4u));
    if (write_xnorm) {
        *(device float4 *)(xnorm_buf + base + 0u) = xn0;
        *(device float4 *)(xnorm_buf + base + 4u) = xn1;
    }

    xn0 *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_5120_off + base + 0u);
    xn1 *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_5120_off + base + 4u);

    float2 o0, o1, o2, o3;
    fwht1024_finish_128t(xn0, xn1, lid128, lane, bsmem, o0, o1, o2, o3);
    device half *dst = is_final ? (device half *)(scratch + OFF_LM_SXH) : rot_buf;
    uint j = lid128 * 2u;
    *(device half2 *)(dst + blk * 1024u +   0u + j) = half2(o0);
    *(device half2 *)(dst + blk * 1024u + 256u + j) = half2(o1);
    *(device half2 *)(dst + blk * 1024u + 512u + j) = half2(o2);
    *(device half2 *)(dst + blk * 1024u + 768u + j) = half2(o3);
}

kernel void k_dec_post_attn_prenorm(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[5 * 1024];
    threadgroup float red[20];
    run_dec_res_rmsnorm_fwht<0u>(gguf_base, scratch, *il_ptr, smem, red, lid, sg_id, lane);
}

kernel void k_dec_post_ffn_prenorm(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[5 * 1024];
    threadgroup float red[20];
    run_dec_res_rmsnorm_fwht<1u>(gguf_base, scratch, *il_ptr, smem, red, lid, sg_id, lane);
}

// ----------------------------------------------------------------------------
// GDN Decode Kernels (48 of 64 layers)
// ----------------------------------------------------------------------------

// Pure PQ2_0 GDN QKV (10240) + Gate Z (6144): 4 rows/SG x 4 SGs/TG (128 thr) -> 1024 TGs!
// Zero extra branches/transcendentals -> matches peak 235+ GB/s SwiGLU register footprint!
kernel void k_dec_gdn_qkvz_pq2(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half  *rot5120   = (device const half  *)(scratch + OFF_ROT);
    device float *work_f          = (device float *)(scratch + OFF_WORK);
    device half  *z_h             = (device half  *)(scratch + OFF_WORK + 40960u);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint tile = tgid * 4u + uint(sg_id); // 0..4095
    const bool is_qkv = (tile < 2560u);
    const uint r = is_qkv ? (tile * 4u) : ((tile - 2560u) * 4u);
    const uint w_off32 = is_qkv ? ld.op0_off32 : ld.op1_off32;
    device const BlockPQ2_0 *w = (device const BlockPQ2_0 *)(gguf_base + off_bytes(w_off32)) + ulong(r) * 40ul;
    float4 v = pq2_mv_4rows_6400<40u>(w, rot5120, lane);
    if (lane == 0u) {
        if (is_qkv) {
            *(device float4 *)(work_f + r) = v;
        } else {
            *(device half4 *)(z_h + r) = half4(v);
        }
    }
}

// Concurrent Decode GDN Alpha/Beta F32 Gates: 48 TGs x 128 threads (4 SGs cooperate per V-head h!)
// Launched concurrently with k_dec_gdn_qkvz_pq2 BEFORE the single barrier!
kernel void k_dec_gdn_gates(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const float *x_norm    = (device const float *)(scratch + OFF_XNORM);
    device float *work_f          = (device float *)(scratch + OFF_WORK);

    const uint h = tgid; // 0..47
    LayerDesc ld = ctrl->layers[*il_ptr];
    device const float *wa = (device const float *)(gguf_base + off_bytes(ld.op5_off32)) + ulong(h) * ulong(D_MODEL);
    device const float *wb = (device const float *)(gguf_base + off_bytes(ld.op6_off32)) + ulong(h) * ulong(D_MODEL);

    float sa = 0.0f, sb = 0.0f;
    for (uint k = (uint(sg_id) * 32u + uint(lane)) * 4u; k < D_MODEL; k += 512u) {
        float4 xv = *(device const float4 *)(x_norm + k);
        sa += dot(xv, *(device const float4 *)(wa + k));
        sb += dot(xv, *(device const float4 *)(wb + k));
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    threadgroup float ra[4], rb[4];
    if (lane == 0u) { ra[sg_id] = sa; rb[sg_id] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane == 0u) {
        float tot_a = (ra[0] + ra[1]) + (ra[2] + ra[3]);
        float tot_b = (rb[0] + rb[1]) + (rb[2] + rb[3]);
        device const float *dt_bias = (device const float *)(gguf_base + off_bytes(ld.op3_off32));
        device const float *ssm_a   = (device const float *)(gguf_base + off_bytes(ld.op4_off32));
        float a_raw = tot_a + dt_bias[h];
        float sp = (a_raw > 20.0f) ? a_raw : log(1.0f + fast::exp(a_raw));
        work_f[13312u + h] = ssm_a[h] * sp;
        work_f[13360u + h] = 1.0f / (1.0f + fast::exp(-tot_b));
    }
}

// Generic (PTQ1_0 / Q2_0) fused attn_qkv + attn_gate + ssm_alpha/beta: 4 rows/SG -> 2048 + 1536 + 48 -> 1816 TGs x 64 thr
kernel void k_dec_gdn_qkvz_gates_gen(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half  *rot5120   = (device const half  *)(scratch + OFF_ROT);
    device const float *x_norm    = (device const float *)(scratch + OFF_XNORM);
    device float *work_f          = (device float *)(scratch + OFF_WORK);
    device half  *z_h             = (device half  *)(scratch + OFF_WORK + 40960u);

    threadgroup half4 lut0[256];
    threadgroup half  lut1[256];
    const uint wtype = ctrl->weight_type;
    if (wtype == WTYPE_PTQ1_0) init_ptq1_lut(lut0, lut1, lid, 64u);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint tile = tgid * 2u + uint(sg_id);

    if (tile < 2560u) {
        uint r = tile * 4u;
        float4 v = quant_mv_4rows<40u>(gguf_base + off_bytes(ld.op0_off32), r, wtype, rot5120, lut0, lut1, lane);
        if (lane == 0u) *(device float4 *)(work_f + r) = v;
    } else if (tile < 4096u) {
        uint r = (tile - 2560u) * 4u;
        float4 v = quant_mv_4rows<40u>(gguf_base + off_bytes(ld.op1_off32), r, wtype, rot5120, lut0, lut1, lane);
        if (lane == 0u) *(device half4 *)(z_h + r) = half4(v);
    } else if (tile < 4144u) {
        uint h = tile - 4096u;
        device const float *wa = (device const float *)(gguf_base + off_bytes(ld.op5_off32)) + ulong(h) * ulong(D_MODEL);
        device const float *wb = (device const float *)(gguf_base + off_bytes(ld.op6_off32)) + ulong(h) * ulong(D_MODEL);
        float sa = 0.0f, sb = 0.0f;
        for (uint k = uint(lane) * 4u; k < D_MODEL; k += 128u) {
            float4 xv = *(device const float4 *)(x_norm + k);
            sa += dot(xv, *(device const float4 *)(wa + k));
            sb += dot(xv, *(device const float4 *)(wb + k));
        }
        sa = simd_sum(sa);
        sb = simd_sum(sb);
        if (lane == 0u) {
            device const float *dt_bias = (device const float *)(gguf_base + off_bytes(ld.op3_off32));
            device const float *ssm_a   = (device const float *)(gguf_base + off_bytes(ld.op4_off32));
            float a_raw = sa + dt_bias[h];
            float sp = (a_raw > 20.0f) ? a_raw : log(1.0f + fast::exp(a_raw));
            work_f[13312u + h] = ssm_a[h] * sp;
            work_f[13360u + h] = 1.0f / (1.0f + fast::exp(-sb));
        }
    }
}

// Fused Causal Depthwise Conv1D (k=4, C=10240) + State Shift + SiLU + Q/K L2-Norm!
// Dispatch: 80 TGs x 128 threads (1 TG per 128-dim head; TGs 0..31 are Q/K and apply L2-norm in-register!).
kernel void k_dec_gdn_conv_l2(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device float       *gdn_state [[buffer(3)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device float *qkv_io          = (device float *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint c = tgid * 128u + lid;

    device const float *cw = (device const float *)(gguf_base + off_bytes(ld.op2_off32)) + ulong(c) * 4ul;
    device float *cstate   = gdn_state + GDN_CONV_BASE_F32 + ulong(ld.state_idx) * GDN_CONV_LAYER_F32;

    float s0 = cstate[0u * SSM_CONV_DIM + c];
    float s1 = cstate[1u * SSM_CONV_DIM + c];
    float s2 = cstate[2u * SSM_CONV_DIM + c];
    float xc = qkv_io[c];

    cstate[0u * SSM_CONV_DIM + c] = s1;
    cstate[1u * SSM_CONV_DIM + c] = s2;
    cstate[2u * SSM_CONV_DIM + c] = xc;

    float4 w4 = *(device const float4 *)cw;
    float acc = w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * xc;
    float val = silu(acc);

    if (tgid < 32u) {
        threadgroup float red[4];
        float sq = simd_sum(val * val);
        if (lane == 0u) red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = red[0] + red[1] + red[2] + red[3];
        val *= 1.0f / max(sqrt(tot), ctrl->rms_eps);
    }
    qkv_io[c] = val;
}

// Single-Read Single-Write Register-Resident Gated DeltaNet Recurrence!
// Dispatch: (32, 48, 1) TGs x 128 threads (4 value rows j per TG, 32 lanes = float4 per lane -> 128 key dims).
// Zero shared memory, zero barriers, 128-bit coalesced state reads & writes!
kernel void k_dec_gdn_recurrence(
    device uchar      *scratch   [[buffer(1)]],
    device float      *gdn_state [[buffer(3)]],
    device const uint *il_ptr    [[buffer(4)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const float4 *qkv4     = (device const float4 *)(scratch + OFF_WORK);
    device const float  *work_f   = (device const float  *)(scratch + OFF_WORK);
    device float        *gdn_out  = (device float *)(scratch + OFF_WORK + 53760u);

    const uint il = *il_ptr;
    const uint state_idx = ctrl->layers[il].state_idx;
    const uint h  = tgid.y;                 // 0..47
    const uint j  = tgid.x * 4u + uint(sg_id); // 0..127
    const uint iq = h & 15u;                // h % 16

    const float decay = fast::exp(work_f[13312u + h]);
    const float beta  = work_f[13360u + h];

    device float4 *s_ptr = (device float4 *)(gdn_state + ulong(state_idx) * GDN_SSM_LAYER_F32)
                         + ulong(h * 128u + j) * 32ul + uint(lane);
    float4 s  = (*s_ptr) * decay;
    float4 qv = qkv4[iq * 32u + uint(lane)];
    float4 kv = qkv4[(16u + iq) * 32u + uint(lane)];
    float  vj = work_f[4096u + h * 128u + j];

    float sk = simd_sum(dot(s, kv));
    float delta_j = (vj - sk) * beta;
    float4 s_new = fma(kv, float4(delta_j), s);
    *s_ptr = s_new;

    float out_val = simd_sum(dot(s_new, qv)) * 0.08838834764831845f; // 1 / sqrt(128)
    if (lane == 0u) {
        gdn_out[h * 128u + j] = out_val;
    }
}

// Fused GDN Gated RMSNorm (`ssm_norm` + `silu(z)`) + `gdn_v_grouped` Perm + D_6144 + 1-Barrier FWHT-1024!
// Dispatch: 6 TGs x 256 threads (1 TG per 1024-block = 8 destination heads/TG, 4 KiB SRAM, 1 barrier!).
kernel void k_dec_gdn_norm_perm_fwht(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half  *z_h       = (device const half  *)(scratch + OFF_WORK + 40960u);
    device const float *gdn_out   = (device const float *)(scratch + OFF_WORK + 53760u);
    device half        *rot6144   = (device half  *)(scratch + OFF_ROT);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    device const float *ssm_nw = (device const float *)(gguf_base + off_bytes(ld.op7_off32));

    const uint blk   = tgid; // 0..5
    const uint h_dst = blk * 8u + uint(sg_id); // 0..47
    uint h_src = h_dst;
    if (ctrl->gdn_v_grouped != 0u) {
        // Inverse of h_dst = (h_src % 16)*3 + (h_src / 16): k = h_dst / 3, r = h_dst % 3 -> h_src = r*16 + k
        uint k = h_dst / 3u;
        uint r = h_dst - k * 3u;
        h_src = r * 16u + k;
    }

    uint d0 = uint(lane) * 4u;
    float4 x = *(device const float4 *)(gdn_out + h_src * 128u + d0);
    float inv_rms = rsqrt(simd_sum(dot(x, x)) * (1.0f / 128.0f) + ctrl->rms_eps);
    float4 nw = *(device const float4 *)(ssm_nw + d0);
    float4 zv = float4(*(device const half4 *)(z_h + h_src * 128u + d0));
    float4 zg = float4(silu(zv.x), silu(zv.y), silu(zv.z), silu(zv.w));
    float4 v  = x * inv_rms * nw * zg;

    uint g_idx = blk * 1024u + uint(sg_id) * 128u + d0;
    v *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_6144_off + g_idx);

    // 128-point FWHT in registers (stages 0..6)
    float4 t0 = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(t0.x + t0.z, t0.y + t0.w, t0.x - t0.z, t0.y - t0.w);
    #pragma clang loop unroll(full)
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        float4 o = simd_shuffle_xor(v, ushort(mask));
        v = ((uint(lane) & mask) != 0u) ? (o - v) : (v + o);
    }

    threadgroup float smem[1024];
    *(threadgroup float4 *)(smem + uint(sg_id) * 128u + d0) = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stages 7, 8, 9 (8-point FWHT across the 8 simdgroups) + scale 0.03125f
    if (lid < 128u) {
        float a0 = smem[0u * 128u + lid], a1 = smem[1u * 128u + lid];
        float a2 = smem[2u * 128u + lid], a3 = smem[3u * 128u + lid];
        float a4 = smem[4u * 128u + lid], a5 = smem[5u * 128u + lid];
        float a6 = smem[6u * 128u + lid], a7 = smem[7u * 128u + lid];
        float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
        float b4 = a4 + a5, b5 = a4 - a5, b6 = a6 + a7, b7 = a6 - a7;
        float c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3;
        float c4 = b4 + b6, c6 = b4 - b6, c5 = b5 + b7, c7 = b5 - b7;
        device half *dst = rot6144 + blk * 1024u;
        dst[0u * 128u + lid] = half((c0 + c4) * 0.03125f);
        dst[1u * 128u + lid] = half((c1 + c5) * 0.03125f);
        dst[2u * 128u + lid] = half((c2 + c6) * 0.03125f);
        dst[3u * 128u + lid] = half((c3 + c7) * 0.03125f);
        dst[4u * 128u + lid] = half((c0 - c4) * 0.03125f);
        dst[5u * 128u + lid] = half((c1 - c5) * 0.03125f);
        dst[6u * 128u + lid] = half((c2 - c6) * 0.03125f);
        dst[7u * 128u + lid] = half((c3 - c7) * 0.03125f);
    }
}

// ----------------------------------------------------------------------------
// Full Attention Decode Kernels (16 of 64 layers)
// ----------------------------------------------------------------------------

// Fused attn_q (12288) + attn_k (1024) + attn_v (1024) in ONE dispatch!
// Layout in scratch + OFF_WORK:
//   qg[12288] f32 at +0 B     (49,152 B)
//   k[1024]   f32 at +49152 B (4,096 B)
//   v[1024]   f32 at +53248 B (4,096 B)
//   split_ml[24*8*2] f32 at +57344 B (1,536 B)
//   split_acc[24*8*256] f16 at +59392 B (98,304 B -> ends at 157,696 B <= 163,840 B!)
// Dispatch (PQ2_0, 4 rows/SG x 4 SGs/TG = 16 rows/TG): 14336 / 16 = 896 TGs x 128 threads!
kernel void k_dec_attn_qkv_pq2(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *rot5120    = (device const half *)(scratch + OFF_ROT);
    device float      *work_f     = (device float *)(scratch + OFF_WORK);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint tile = tgid * 4u + uint(sg_id); // 0..3583
    if (tile >= 3584u) return;

    uint r, w_off32, dst_off;
    if (tile < 3072u) {
        r = tile * 4u;
        w_off32 = ld.op0_off32;
        dst_off = r;
    } else if (tile < 3328u) {
        r = (tile - 3072u) * 4u;
        w_off32 = ld.op1_off32;
        dst_off = 12288u + r;
    } else {
        r = (tile - 3328u) * 4u;
        w_off32 = ld.op2_off32;
        dst_off = 13312u + r;
    }
    device const BlockPQ2_0 *w = (device const BlockPQ2_0 *)(gguf_base + off_bytes(w_off32)) + ulong(r) * 40ul;
    float4 v = pq2_mv_4rows_6400<40u>(w, rot5120, lane);
    if (lane == 0u) *(device float4 *)(work_f + dst_off) = v;
}

// Generic (PTQ1_0 / Q2_0) attn_qkv: 4 rows/SG -> (3072 + 256 + 256) = 3584 tiles -> 1792 TGs x 64 thr
kernel void k_dec_attn_qkv_gen(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *rot5120    = (device const half *)(scratch + OFF_ROT);
    device float      *work_f     = (device float *)(scratch + OFF_WORK);

    threadgroup half4 lut0[256];
    threadgroup half  lut1[256];
    const uint wtype = ctrl->weight_type;
    if (wtype == WTYPE_PTQ1_0) init_ptq1_lut(lut0, lut1, lid, 64u);

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint tile = tgid * 2u + uint(sg_id);

    if (tile < 3072u) {
        uint r = tile * 4u;
        float4 v = quant_mv_4rows<40u>(gguf_base + off_bytes(ld.op0_off32), r, wtype, rot5120, lut0, lut1, lane);
        if (lane == 0u) *(device float4 *)(work_f + r) = v;
    } else if (tile < 3328u) {
        uint r = (tile - 3072u) * 4u;
        float4 v = quant_mv_4rows<40u>(gguf_base + off_bytes(ld.op1_off32), r, wtype, rot5120, lut0, lut1, lane);
        if (lane == 0u) *(device float4 *)(work_f + 12288u + r) = v;
    } else if (tile < 3584u) {
        uint r = (tile - 3328u) * 4u;
        float4 v = quant_mv_4rows<40u>(gguf_base + off_bytes(ld.op2_off32), r, wtype, rot5120, lut0, lut1, lane);
        if (lane == 0u) *(device float4 *)(work_f + 13312u + r) = v;
    }
}

// Helper: Q/K RMSNorm (head_dim=256) + Partial NeoX RoPE (rope_dim=64, pairs (i, i+32) for i=0..31)
inline void bonsai_qk_norm_rope(
    device const float *src,
    device const float *nw,
    device const KernelCtrl *ctrl,
    uint pos,
    float scale,
    uint lane,
    threadgroup float *dst_f,
    device half *dst_h
) {
    float v[8];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        float x = src[lane + k * 32u];
        v[k] = x;
        sq += x * x;
    }
    float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + ctrl->rms_eps);

    // Partial NeoX RoPE on dims [0..63]: pair (lane, lane + 32)
    float x0 = v[0] * inv_rms * nw[lane];
    float x1 = v[1] * inv_rms * nw[lane + 32u];
    float ang = float(pos) * ctrl->inv_freq[lane];
    float c = precise::cos(ang), s = precise::sin(ang);
    float r0 = (x0 * c - x1 * s) * scale;
    float r1 = (x0 * s + x1 * c) * scale;
    if (dst_f != nullptr) { dst_f[lane] = r0; dst_f[lane + 32u] = r1; }
    if (dst_h != nullptr) { dst_h[lane] = half(r0); dst_h[lane + 32u] = half(r1); }

    #pragma clang loop unroll(full)
    for (uint k = 2u; k < 8u; ++k) {
        uint idx = lane + k * 32u;
        float val = v[k] * inv_rms * nw[idx] * scale;
        if (dst_f != nullptr) dst_f[idx] = val;
        if (dst_h != nullptr) dst_h[idx] = half(val);
    }
}

// Cooperative 6:1 GQA Split-K=8 Flash-Decoding (for ALL decode positions!)
// 4 KV heads x 8 splits = 32 TGs x 128 threads (4 SGs per TG).
// All 6 Q heads sharing a KV head load K & V ONCE from DRAM (6x KV cache bandwidth reduction!).
// Stores normalized half(acc / l) in split_acc so zero overflow up to 262K ctx!
kernel void k_dec_attn_gqa_split(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device half        *kv_cache  [[buffer(2)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const float *work_f    = (device const float *)(scratch + OFF_WORK);

    const uint kv_h     = tgid >> 3u; // 0..3
    const uint split_id = tgid & 7u;  // 0..7
    const uint stripe   = split_id * 4u + uint(sg_id); // 0..31
    const uint h_base   = kv_h * 6u;  // 6 Q heads per KV head

    const uint il = *il_ptr;
    LayerDesc ld = ctrl->layers[il];
    const uint pos = ctrl->base_pos;

    ulong layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
    device half *k_cache = kv_cache + (ulong(ld.state_idx) * 2ul + 0ul) * layer_stride;
    device half *v_cache = kv_cache + (ulong(ld.state_idx) * 2ul + 1ul) * layer_stride;

    threadgroup float q_sram[6 * 256]; // 6 KiB
    threadgroup float k_pos_sram[256]; // 1 KiB
    threadgroup float v_pos_sram[256]; // 1 KiB
    threadgroup float pm[6][4];
    threadgroup float pl[6][4];
    threadgroup float4 pacc0[4 * 32];  // reused per head during SG merge (2 KiB)
    threadgroup float4 pacc1[4 * 32];  // (2 KiB)

    // Normalize & RoPE all 6 Q heads (4 SGs handle 6 heads: sg 0..3 do h 0..3, sg 0..1 do h 4..5)
    device const float *qnw = (device const float *)(gguf_base + off_bytes(ld.op4_off32));
    bonsai_qk_norm_rope(work_f + (h_base + uint(sg_id)) * 512u, qnw, ctrl, pos, 0.0625f, lane, q_sram + uint(sg_id) * 256u, nullptr);
    if (sg_id < 2u) {
        bonsai_qk_norm_rope(work_f + (h_base + 4u + uint(sg_id)) * 512u, qnw, ctrl, pos, 0.0625f, lane, q_sram + (4u + uint(sg_id)) * 256u, nullptr);
    }

    // Split 0 writes current token's K & V into KV cache and keeps them in SRAM
    if (split_id == 0u) {
        if (sg_id == 0u) {
            device const float *knw = (device const float *)(gguf_base + off_bytes(ld.op5_off32));
            device half *k_dst = k_cache + ulong(pos) * ulong(D_KV) + kv_h * 256u;
            bonsai_qk_norm_rope(work_f + 12288u + kv_h * 256u, knw, ctrl, pos, 1.0f, lane, k_pos_sram, k_dst);
        } else if (sg_id == 1u) {
            device const float *v_src = work_f + 13312u + kv_h * 256u;
            device half *v_dst = v_cache + ulong(pos) * ulong(D_KV) + kv_h * 256u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                uint idx = uint(lane) + k * 32u;
                float vv = v_src[idx];
                v_pos_sram[idx] = vv;
                v_dst[idx] = half(vv);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load all 6 Q heads into registers (each lane owns 8 dims: lane*4 + {0..3} and 128 + lane*4 + {0..3})
    float4 q00 = *(threadgroup const float4 *)(q_sram + 0u * 256u + uint(lane) * 4u);
    float4 q01 = *(threadgroup const float4 *)(q_sram + 0u * 256u + 128u + uint(lane) * 4u);
    float4 q10 = *(threadgroup const float4 *)(q_sram + 1u * 256u + uint(lane) * 4u);
    float4 q11 = *(threadgroup const float4 *)(q_sram + 1u * 256u + 128u + uint(lane) * 4u);
    float4 q20 = *(threadgroup const float4 *)(q_sram + 2u * 256u + uint(lane) * 4u);
    float4 q21 = *(threadgroup const float4 *)(q_sram + 2u * 256u + 128u + uint(lane) * 4u);
    float4 q30 = *(threadgroup const float4 *)(q_sram + 3u * 256u + uint(lane) * 4u);
    float4 q31 = *(threadgroup const float4 *)(q_sram + 3u * 256u + 128u + uint(lane) * 4u);
    float4 q40 = *(threadgroup const float4 *)(q_sram + 4u * 256u + uint(lane) * 4u);
    float4 q41 = *(threadgroup const float4 *)(q_sram + 4u * 256u + 128u + uint(lane) * 4u);
    float4 q50 = *(threadgroup const float4 *)(q_sram + 5u * 256u + uint(lane) * 4u);
    float4 q51 = *(threadgroup const float4 *)(q_sram + 5u * 256u + 128u + uint(lane) * 4u);

    float m0 = -1e30f, l0 = 0.0f; float4 a00 = 0.0f, a01 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f; float4 a10 = 0.0f, a11 = 0.0f;
    float m2 = -1e30f, l2 = 0.0f; float4 a20 = 0.0f, a21 = 0.0f;
    float m3 = -1e30f, l3 = 0.0f; float4 a30 = 0.0f, a31 = 0.0f;
    float m4 = -1e30f, l4 = 0.0f; float4 a40 = 0.0f, a41 = 0.0f;
    float m5 = -1e30f, l5 = 0.0f; float4 a50 = 0.0f, a51 = 0.0f;

    #define UPD_GQA(M, L, SC, A0, A1) { \
        float mn = max(M, SC); \
        float al = (L == 0.0f) ? 0.0f : fast::exp(M - mn); \
        float bt = fast::exp(SC - mn); \
        L  = L * al + bt; \
        A0 = A0 * al + bt * v0; \
        A1 = A1 * al + bt * v1; \
        M  = mn; \
    }

    for (uint t = stripe; t < pos; t += 32u) {
        ulong kv_base = ulong(t) * ulong(D_KV) + kv_h * 256u;
        float4 k0 = float4(*(device const half4 *)(k_cache + kv_base + uint(lane) * 4u));
        float4 k1 = float4(*(device const half4 *)(k_cache + kv_base + 128u + uint(lane) * 4u));

        float sc0 = simd_sum(dot(q00, k0) + dot(q01, k1));
        float sc1 = simd_sum(dot(q10, k0) + dot(q11, k1));
        float sc2 = simd_sum(dot(q20, k0) + dot(q21, k1));
        float sc3 = simd_sum(dot(q30, k0) + dot(q31, k1));
        float sc4 = simd_sum(dot(q40, k0) + dot(q41, k1));
        float sc5 = simd_sum(dot(q50, k0) + dot(q51, k1));

        float4 v0 = float4(*(device const half4 *)(v_cache + kv_base + uint(lane) * 4u));
        float4 v1 = float4(*(device const half4 *)(v_cache + kv_base + 128u + uint(lane) * 4u));

        UPD_GQA(m0, l0, sc0, a00, a01)
        UPD_GQA(m1, l1, sc1, a10, a11)
        UPD_GQA(m2, l2, sc2, a20, a21)
        UPD_GQA(m3, l3, sc3, a30, a31)
        UPD_GQA(m4, l4, sc4, a40, a41)
        UPD_GQA(m5, l5, sc5, a50, a51)
    }

    if (split_id == 0u && sg_id == 0u) {
        float4 k0 = *(threadgroup const float4 *)(k_pos_sram + uint(lane) * 4u);
        float4 k1 = *(threadgroup const float4 *)(k_pos_sram + 128u + uint(lane) * 4u);
        float sc0 = simd_sum(dot(q00, k0) + dot(q01, k1));
        float sc1 = simd_sum(dot(q10, k0) + dot(q11, k1));
        float sc2 = simd_sum(dot(q20, k0) + dot(q21, k1));
        float sc3 = simd_sum(dot(q30, k0) + dot(q31, k1));
        float sc4 = simd_sum(dot(q40, k0) + dot(q41, k1));
        float sc5 = simd_sum(dot(q50, k0) + dot(q51, k1));
        float4 v0 = *(threadgroup const float4 *)(v_pos_sram + uint(lane) * 4u);
        float4 v1 = *(threadgroup const float4 *)(v_pos_sram + 128u + uint(lane) * 4u);
        UPD_GQA(m0, l0, sc0, a00, a01)
        UPD_GQA(m1, l1, sc1, a10, a11)
        UPD_GQA(m2, l2, sc2, a20, a21)
        UPD_GQA(m3, l3, sc3, a30, a31)
        UPD_GQA(m4, l4, sc4, a40, a41)
        UPD_GQA(m5, l5, sc5, a50, a51)
    }
    #undef UPD_GQA

    if (lane == 0u) {
        pm[0][sg_id] = m0; pl[0][sg_id] = l0;
        pm[1][sg_id] = m1; pl[1][sg_id] = l1;
        pm[2][sg_id] = m2; pl[2][sg_id] = l2;
        pm[3][sg_id] = m3; pl[3][sg_id] = l3;
        pm[4][sg_id] = m4; pl[4][sg_id] = l4;
        pm[5][sg_id] = m5; pl[5][sg_id] = l5;
    }

    device float *split_ml  = (device float *)(scratch + OFF_WORK + 57344u);
    device half  *split_acc = (device half  *)(scratch + OFF_WORK + 59392u);

    float4 ha0[6] = { a00, a10, a20, a30, a40, a50 };
    float4 ha1[6] = { a01, a11, a21, a31, a41, a51 };

    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 6u; ++g) {
        pacc0[uint(sg_id) * 32u + uint(lane)] = ha0[g];
        pacc1[uint(sg_id) * 32u + uint(lane)] = ha1[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float m_all = -1e30f;
            for (uint s = 0u; s < 4u; ++s) {
                if (pl[g][s] > 0.0f) m_all = max(m_all, pm[g][s]);
            }
            float l_all = 0.0f;
            float4 o0 = 0.0f, o1 = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                float ls = pl[g][s];
                if (ls > 0.0f) {
                    float ws = fast::exp(pm[g][s] - m_all);
                    l_all += ls * ws;
                    o0 += pacc0[s * 32u + uint(lane)] * ws;
                    o1 += pacc1[s * 32u + uint(lane)] * ws;
                }
            }
            uint idx = (h_base + g) * 8u + split_id;
            float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            if (lane == 0u) {
                split_ml[idx * 2u + 0u] = m_all;
                split_ml[idx * 2u + 1u] = l_all;
            }
            device half *dst = split_acc + idx * 256u;
            *(device half4 *)(dst + uint(lane) * 4u)        = half4(o0 * inv_l);
            *(device half4 *)(dst + 128u + uint(lane) * 4u) = half4(o1 * inv_l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused Split-K=8 Reduce + Output Sigmoid Gate + D_6144 + 1-Barrier FWHT-1024!
// Dispatch: 6 TGs x 128 threads (1 TG per 1024-block = 4 Q heads per TG, 1 SG per Q head!).
kernel void k_dec_attn_gqa_reduce_fwht(
    device uchar *scratch [[buffer(1)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const float *qg_buf    = (device const float *)(scratch + OFF_WORK);
    device const float *split_ml  = (device const float *)(scratch + OFF_WORK + 57344u);
    device const half  *split_acc = (device const half  *)(scratch + OFF_WORK + 59392u);
    device half        *rot6144   = (device half  *)(scratch + OFF_ROT);

    const uint blk = tgid;                     // 0..5
    const uint qh  = blk * 4u + uint(sg_id);   // 0..23

    float m_all = -1e30f;
    for (uint sp = 0u; sp < 8u; ++sp) {
        uint idx = qh * 8u + sp;
        if (split_ml[idx * 2u + 1u] > 0.0f) m_all = max(m_all, split_ml[idx * 2u + 0u]);
    }
    float l_all = 0.0f;
    float4 o0 = 0.0f, o1 = 0.0f;
    uint d0 = uint(lane) * 8u;
    for (uint sp = 0u; sp < 8u; ++sp) {
        uint idx = qh * 8u + sp;
        float ls = split_ml[idx * 2u + 1u];
        if (ls > 0.0f) {
            float w = ls * fast::exp(split_ml[idx * 2u + 0u] - m_all);
            l_all += w;
            device const half *sp_ptr = split_acc + idx * 256u + d0;
            o0 += float4(*(device const half4 *)(sp_ptr + 0u)) * w;
            o1 += float4(*(device const half4 *)(sp_ptr + 4u)) * w;
        }
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    // Apply Qwen3.5 output sigmoid gate from second half of qg_buf[qh]
    device const float *gate_ptr = qg_buf + qh * 512u + 256u + d0;
    float4 g0 = *(device const float4 *)(gate_ptr + 0u);
    float4 g1 = *(device const float4 *)(gate_ptr + 4u);
    float4 s0 = 1.0f / (1.0f + fast::exp(-g0));
    float4 s1 = 1.0f / (1.0f + fast::exp(-g1));
    float4 lo = (o0 * inv_l) * s0 * sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_6144_off + blk * 1024u + lid * 8u + 0u);
    float4 hi = (o1 * inv_l) * s1 * sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_6144_off + blk * 1024u + lid * 8u + 4u);

    threadgroup float smem[1024];
    float2 r0, r1, r2, r3;
    fwht1024_finish_128t(lo, hi, lid, lane, smem, r0, r1, r2, r3);
    uint j = lid * 2u;
    *(device half2 *)(rot6144 + blk * 1024u +   0u + j) = half2(r0);
    *(device half2 *)(rot6144 + blk * 1024u + 256u + j) = half2(r1);
    *(device half2 *)(rot6144 + blk * 1024u + 512u + j) = half2(r2);
    *(device half2 *)(rot6144 + blk * 1024u + 768u + j) = half2(r3);
}

// ----------------------------------------------------------------------------
// Shared Projection & FFN Decode Kernels
// ----------------------------------------------------------------------------

// Output projection: ssm_out (GDN) or attn_output (FULL_ATTN): 6144 -> 5120
// PQ2_0: 4 rows/SG x 4 SGs/TG (128 threads) -> 320 TGs!
kernel void k_dec_proj_out_pq2(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *rot6144    = (device const half *)(scratch + OFF_ROT);
    device float      *work_f     = (device float *)(scratch + OFF_WORK);

    uint r = (tgid * 4u + uint(sg_id)) * 4u;
    if (r >= D_MODEL) return;
    LayerDesc ld = ctrl->layers[*il_ptr];
    uint w_off32 = (ld.kind == LAYER_GDN) ? ld.op8_off32 : ld.op3_off32;
    device const BlockPQ2_0 *w = (device const BlockPQ2_0 *)(gguf_base + off_bytes(w_off32)) + ulong(r) * 48ul;
    float4 v = pq2_mv_4rows_6400<48u>(w, rot6144, lane);
    if (lane == 0u) *(device float4 *)(work_f + r) = v;
}

kernel void k_dec_proj_out_gen(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *rot6144    = (device const half *)(scratch + OFF_ROT);
    device float      *work_f     = (device float *)(scratch + OFF_WORK);

    threadgroup half4 lut0[256];
    threadgroup half  lut1[256];
    const uint wtype = ctrl->weight_type;
    if (wtype == WTYPE_PTQ1_0) init_ptq1_lut(lut0, lut1, lid, 64u);

    uint r = (tgid * 2u + uint(sg_id)) * 4u;
    if (r >= D_MODEL) return;
    LayerDesc ld = ctrl->layers[*il_ptr];
    uint w_off32 = (ld.kind == LAYER_GDN) ? ld.op8_off32 : ld.op3_off32;
    float4 v = quant_mv_4rows<48u>(gguf_base + off_bytes(w_off32), r, wtype, rot6144, lut0, lut1, lane);
    if (lane == 0u) *(device float4 *)(work_f + r) = v;
}

// Fused FFN Gate + Up + SwiGLU + D_17408 Sign Flip!
// PQ2_0: 2 rows/SG (2 gate + 2 up = 4 weight rows/SG!) x 4 SGs/TG (128 thr) -> 2176 TGs!
kernel void k_dec_swiglu_pq2(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *rot5120    = (device const half *)(scratch + OFF_ROT);
    device float      *work_f     = (device float *)(scratch + OFF_WORK);

    uint r = (tgid * 4u + uint(sg_id)) * 2u;
    if (r >= D_FFN) return;
    LayerDesc ld = ctrl->layers[*il_ptr];

    device const BlockPQ2_0 *wg = (device const BlockPQ2_0 *)(gguf_base + off_bytes(ld.ffn_gate_off32)) + ulong(r) * 40ul;
    device const BlockPQ2_0 *wu = (device const BlockPQ2_0 *)(gguf_base + off_bytes(ld.ffn_up_off32))   + ulong(r) * 40ul;

    const uint ix  = uint(lane) >> 2u;
    const uint sub = uint(lane) & 3u;

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;

    for (uint ib = ix; ib < 40u; ib += 8u) {
        device const half *xb = rot5120 + ib * 128u + sub * 32u;
        half4 x0 = *(device const half4 *)(xb +  0u);
        half4 x1 = *(device const half4 *)(xb +  4u);
        half4 x2 = *(device const half4 *)(xb +  8u);
        half4 x3 = *(device const half4 *)(xb + 12u);
        half4 x4 = *(device const half4 *)(xb + 16u);
        half4 x5 = *(device const half4 *)(xb + 20u);
        half4 x6 = *(device const half4 *)(xb + 24u);
        half4 x7 = *(device const half4 *)(xb + 28u);

        // Issue all 4 weight loads (2 gate + 2 up) up-front for 4x MLP!
        float dg0 = float(wg[ib].d), du0 = float(wu[ib].d);
        float dg1 = float(wg[40ul + ib].d), du1 = float(wu[40ul + ib].d);
        ushort4 qg0 = *(device const packed_ushort4 *)(&wg[ib].qs[4u * sub]);
        ushort4 qu0 = *(device const packed_ushort4 *)(&wu[ib].qs[4u * sub]);
        ushort4 qg1 = *(device const packed_ushort4 *)(&wg[40ul + ib].qs[4u * sub]);
        ushort4 qu1 = *(device const packed_ushort4 *)(&wu[40ul + ib].qs[4u * sub]);

        #define SWIGLU_CLUT_DOT(QW, D, ACC) { \
            uchar2 b0 = as_type<uchar2>((QW).x); \
            uchar2 b1 = as_type<uchar2>((QW).y); \
            uchar2 b2 = as_type<uchar2>((QW).z); \
            uchar2 b3 = as_type<uchar2>((QW).w); \
            half4 a = PQ2_CLUT[b0.x] * x0; \
            a = fma(PQ2_CLUT[b0.y], x1, a); \
            a = fma(PQ2_CLUT[b1.x], x2, a); \
            a = fma(PQ2_CLUT[b1.y], x3, a); \
            a = fma(PQ2_CLUT[b2.x], x4, a); \
            a = fma(PQ2_CLUT[b2.y], x5, a); \
            a = fma(PQ2_CLUT[b3.x], x6, a); \
            a = fma(PQ2_CLUT[b3.y], x7, a); \
            ACC += (D) * ((float(a.x) + float(a.y)) + (float(a.z) + float(a.w))); \
        }
        SWIGLU_CLUT_DOT(qg0, dg0, g0) SWIGLU_CLUT_DOT(qu0, du0, u0)
        SWIGLU_CLUT_DOT(qg1, dg1, g1) SWIGLU_CLUT_DOT(qu1, du1, u1)
        #undef SWIGLU_CLUT_DOT
    }

    float gv0 = simd_sum(g0), gv1 = simd_sum(g1);
    float uv0 = simd_sum(u0), uv1 = simd_sum(u1);
    if (lane == 0u) {
        float a0 = silu(gv0) * uv0 * sign_bit_f32(ctrl->signs_bits, ctrl->sign_17408_off + r + 0u);
        float a1 = silu(gv1) * uv1 * sign_bit_f32(ctrl->signs_bits, ctrl->sign_17408_off + r + 1u);
        *(device float2 *)(work_f + r) = float2(a0, a1);
    }
}

kernel void k_dec_swiglu_gen(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *rot5120    = (device const half *)(scratch + OFF_ROT);
    device float      *work_f     = (device float *)(scratch + OFF_WORK);

    threadgroup half4 lut0[256];
    threadgroup half  lut1[256];
    const uint wtype = ctrl->weight_type;
    if (wtype == WTYPE_PTQ1_0) init_ptq1_lut(lut0, lut1, lid, 64u);

    uint r = (tgid * 2u + uint(sg_id)) * 4u;
    if (r >= D_FFN) return;
    LayerDesc ld = ctrl->layers[*il_ptr];

    float4 gv = quant_mv_4rows<40u>(gguf_base + off_bytes(ld.ffn_gate_off32), r, wtype, rot5120, lut0, lut1, lane);
    float4 uv = quant_mv_4rows<40u>(gguf_base + off_bytes(ld.ffn_up_off32),   r, wtype, rot5120, lut0, lut1, lane);
    if (lane == 0u) {
        float4 act = float4(silu(gv.x) * uv.x, silu(gv.y) * uv.y, silu(gv.z) * uv.z, silu(gv.w) * uv.w);
        act *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_17408_off + r);
        *(device float4 *)(work_f + r) = act;
    }
}

// 1-Barrier FWHT-1024 on D_FFN = 17408 (sign already applied in k_dec_swiglu!)
// Dispatch: 17 TGs x 128 threads.
kernel void k_dec_fwht_17408(
    device uchar *scratch [[buffer(1)]],
    uint   tgid [[threadgroup_position_in_grid]],
    uint   lid  [[thread_position_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    device const float *src = (device const float *)(scratch + OFF_WORK) + tgid * 1024u;
    device half        *dst = (device half        *)(scratch + OFF_ROT)  + tgid * 1024u;
    threadgroup float smem[1024];

    float4 lo = *(device const float4 *)(src + lid * 8u + 0u);
    float4 hi = *(device const float4 *)(src + lid * 8u + 4u);
    float2 r0, r1, r2, r3;
    fwht1024_finish_128t(lo, hi, lid, lane, smem, r0, r1, r2, r3);
    uint j = lid * 2u;
    *(device half2 *)(dst +   0u + j) = half2(r0);
    *(device half2 *)(dst + 256u + j) = half2(r1);
    *(device half2 *)(dst + 512u + j) = half2(r2);
    *(device half2 *)(dst + 768u + j) = half2(r3);
}

// FFN Down projection: 17408 -> 5120 (K_BLKS = 136)
// PQ2_0: 8 rows/SG -> 640 tiles -> 320 TGs x 64 thr
kernel void k_dec_ffn_down_pq2(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *rot17408   = (device const half *)(scratch + OFF_ROT);
    device float      *work_f     = (device float *)(scratch + OFF_WORK);

    uint r = (tgid * 4u + uint(sg_id)) * 4u;
    if (r >= D_MODEL) return;
    device const BlockPQ2_0 *w = (device const BlockPQ2_0 *)(gguf_base + off_bytes(ctrl->layers[*il_ptr].ffn_down_off32)) + ulong(r) * 136ul;
    float4 v = pq2_mv_4rows_6400<136u>(w, rot17408, lane);
    if (lane == 0u) *(device float4 *)(work_f + r) = v;
}

kernel void k_dec_ffn_down_gen(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    device const uint  *il_ptr    [[buffer(4)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *rot17408   = (device const half *)(scratch + OFF_ROT);
    device float      *work_f     = (device float *)(scratch + OFF_WORK);

    threadgroup half4 lut0[256];
    threadgroup half  lut1[256];
    const uint wtype = ctrl->weight_type;
    if (wtype == WTYPE_PTQ1_0) init_ptq1_lut(lut0, lut1, lid, 64u);

    uint r = (tgid * 2u + uint(sg_id)) * 4u;
    if (r >= D_MODEL) return;
    float4 v = quant_mv_4rows<136u>(gguf_base + off_bytes(ctrl->layers[*il_ptr].ffn_down_off32), r, wtype, rot17408, lut0, lut1, lane);
    if (lane == 0u) *(device float4 *)(work_f + r) = v;
}

// ----------------------------------------------------------------------------
// Zero-Shadowing Exact Top-K LM-Head & Sampler (248,320 vocab!)
// ----------------------------------------------------------------------------

inline void topk_heap_push(
    threadgroup TopKPair *heap,
    uint K,
    float val,
    uint id,
    thread float &kth_val
) {
    if (val <= kth_val) return;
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

// Dedicated High-Occupancy PQ2_0 LM-Head (256 TGs x 128 thr, ONLY 2 KiB SRAM -> 100% occupancy!)
// Reads L1-cached rot5120 directly + IEEE-754 0x6400 FP16 -> exact Top-K min-heap!
kernel void k_dec_lmhead_pq2(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *sx_h       = (device const half *)(scratch + OFF_LM_SXH);
    device TopKPair *cand_buf     = (device TopKPair *)(scratch + OFF_WORK);

    threadgroup TopKPair sg_topk[4][64]; // ONLY 2 KiB SRAM!

    const uint K = (ctrl->temp > 1e-6f && ctrl->top_k > 1u) ? min(ctrl->top_k, 64u) : 1u;
    if (K > 1u) {
        for (uint j = uint(lane); j < K; j += 32u) {
            sg_topk[sg_id][j] = { -1e30f, 248046u };
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sg_global  = tgid * 4u + uint(sg_id);
    const uint n_sg_total = 1024u;
    device const BlockPQ2_0 *w_all = (device const BlockPQ2_0 *)(gguf_base + off_bytes(ctrl->output_off32));
    const uint  n_rec   = min(ctrl->n_recent, 64u);
    const float rep_pen = ctrl->repeat_penalty;

    float b0v = -1e30f;
    uint  b0i = 248046u;
    float kth_val = -1e30f;

    const uint n_quads = N_VOCAB_TOTAL >> 2u; // 62,080 quads
    for (uint quad_idx = sg_global; quad_idx < n_quads; quad_idx += n_sg_total) {
        uint vid0 = quad_idx * 4u;
        float4 lg = pq2_mv_4rows_6400<40u>(w_all + ulong(vid0) * 40ul, sx_h, lane);
        if (lane == 0u) {
            float lg0 = lg.x, lg1 = lg.y, lg2 = lg.z, lg3 = lg.w;
            if (rep_pen != 1.0f && n_rec > 0u) {
                uint vid1 = vid0 + 1u, vid2 = vid0 + 2u, vid3 = vid0 + 3u;
                bool f0 = false, f1 = false, f2 = false, f3 = false;
                for (uint ri = 0u; ri < n_rec; ++ri) {
                    uint rt = ctrl->recent_tokens[ri];
                    if (rt == vid0) f0 = true;
                    if (rt == vid1) f1 = true;
                    if (rt == vid2) f2 = true;
                    if (rt == vid3) f3 = true;
                }
                if (f0) lg0 = (lg0 > 0.0f) ? (lg0 / rep_pen) : (lg0 * rep_pen);
                if (f1) lg1 = (lg1 > 0.0f) ? (lg1 / rep_pen) : (lg1 * rep_pen);
                if (f2) lg2 = (lg2 > 0.0f) ? (lg2 / rep_pen) : (lg2 * rep_pen);
                if (f3) lg3 = (lg3 > 0.0f) ? (lg3 / rep_pen) : (lg3 * rep_pen);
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

// Generic (PTQ1_0 / Q2_0) SRAM-Cached LM-Head with Exact Top-K
kernel void k_dec_lmhead(
    device const uchar *gguf_base [[buffer(0)]],
    device uchar       *scratch   [[buffer(1)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *sx_h       = (device const half *)(scratch + OFF_LM_SXH);
    device TopKPair *cand_buf     = (device TopKPair *)(scratch + OFF_WORK);

    threadgroup half     sx_sram[D_MODEL]; // 10 KiB
    threadgroup TopKPair sg_topk[4][64];   // 2 KiB
    threadgroup half4    lut0[256];        // 2 KiB
    threadgroup half     lut1[256];        // 0.5 KiB (Total = 14.5 KiB!)

    for (uint i = lid * 4u; i < D_MODEL; i += 512u) {
        *(threadgroup half4 *)(sx_sram + i) = *(device const half4 *)(sx_h + i);
    }
    const uint wtype = ctrl->weight_type;
    if (wtype == WTYPE_PTQ1_0) init_ptq1_lut(lut0, lut1, lid, 128u);

    const uint K = (ctrl->temp > 1e-6f && ctrl->top_k > 1u) ? min(ctrl->top_k, 64u) : 1u;
    if (K > 1u) {
        for (uint j = uint(lane); j < K; j += 32u) {
            sg_topk[sg_id][j] = { -1e30f, 248046u };
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_global  = tgid * 4u + uint(sg_id);
    const uint n_sg_total = 1024u;
    device const uchar *out_base = gguf_base + off_bytes(ctrl->output_off32);
    const uint  n_rec   = min(ctrl->n_recent, 64u);
    const float rep_pen = ctrl->repeat_penalty;

    float b0v = -1e30f;
    uint  b0i = 248046u;
    float kth_val = -1e30f;

    const uint n_quads = N_VOCAB_TOTAL >> 2u; // 62,080 quads (exact multiple of 4!)

    if (wtype == WTYPE_PQ2_0) {
        const uint ix  = uint(lane) >> 2u;
        const uint sub = uint(lane) & 3u;
        const ushort4 sh4   = ushort4(0u, 2u, 4u, 6u);
        const ushort4 bias  = ushort4(0x6400u);
        const half4   m1025 = half4(-1025.0h);
        device const BlockPQ2_0 *w_all = (device const BlockPQ2_0 *)out_base;

        for (uint quad_idx = sg_global; quad_idx < n_quads; quad_idx += n_sg_total) {
            uint vid0 = quad_idx * 4u;
            device const BlockPQ2_0 *w_base = w_all + ulong(vid0) * 40ul;

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint ib = ix; ib < 40u; ib += 8u) {
                threadgroup const half *xb = sx_sram + ib * 128u + sub * 32u;
                half4 x0 = *(threadgroup const half4 *)(xb +  0u);
                half4 x1 = *(threadgroup const half4 *)(xb +  4u);
                half4 x2 = *(threadgroup const half4 *)(xb +  8u);
                half4 x3 = *(threadgroup const half4 *)(xb + 12u);
                half4 x4 = *(threadgroup const half4 *)(xb + 16u);
                half4 x5 = *(threadgroup const half4 *)(xb + 20u);
                half4 x6 = *(threadgroup const half4 *)(xb + 24u);
                half4 x7 = *(threadgroup const half4 *)(xb + 28u);

                #define LM_PQ2(ROW_OFF, ACC) { \
                    device const BlockPQ2_0 &blk = w_base[(ROW_OFF) + ib]; \
                    ushort4 qw = *(device const packed_ushort4 *)(&blk.qs[4u * sub]); \
                    uchar2 b0 = as_type<uchar2>(qw.x); \
                    uchar2 b1 = as_type<uchar2>(qw.y); \
                    uchar2 b2 = as_type<uchar2>(qw.z); \
                    uchar2 b3 = as_type<uchar2>(qw.w); \
                    half4 a = (as_type<half4>(((ushort4(b0.x) >> sh4) & 3u) | bias) + m1025) * x0; \
                    a = fma(as_type<half4>(((ushort4(b0.y) >> sh4) & 3u) | bias) + m1025, x1, a); \
                    a = fma(as_type<half4>(((ushort4(b1.x) >> sh4) & 3u) | bias) + m1025, x2, a); \
                    a = fma(as_type<half4>(((ushort4(b1.y) >> sh4) & 3u) | bias) + m1025, x3, a); \
                    a = fma(as_type<half4>(((ushort4(b2.x) >> sh4) & 3u) | bias) + m1025, x4, a); \
                    a = fma(as_type<half4>(((ushort4(b2.y) >> sh4) & 3u) | bias) + m1025, x5, a); \
                    a = fma(as_type<half4>(((ushort4(b3.x) >> sh4) & 3u) | bias) + m1025, x6, a); \
                    a = fma(as_type<half4>(((ushort4(b3.y) >> sh4) & 3u) | bias) + m1025, x7, a); \
                    ACC += float(blk.d) * ((float(a.x) + float(a.y)) + (float(a.z) + float(a.w))); \
                }
                LM_PQ2(  0ul, s0)
                LM_PQ2( 40ul, s1)
                LM_PQ2( 80ul, s2)
                LM_PQ2(120ul, s3)
                #undef LM_PQ2
            }

            float lg0 = simd_sum(s0), lg1 = simd_sum(s1), lg2 = simd_sum(s2), lg3 = simd_sum(s3);
            if (lane == 0u) {
                if (rep_pen != 1.0f && n_rec > 0u) {
                    uint vid1 = vid0 + 1u, vid2 = vid0 + 2u, vid3 = vid0 + 3u;
                    bool f0 = false, f1 = false, f2 = false, f3 = false;
                    for (uint ri = 0u; ri < n_rec; ++ri) {
                        uint rt = ctrl->recent_tokens[ri];
                        if (rt == vid0) f0 = true;
                        if (rt == vid1) f1 = true;
                        if (rt == vid2) f2 = true;
                        if (rt == vid3) f3 = true;
                    }
                    if (f0) lg0 = (lg0 > 0.0f) ? (lg0 / rep_pen) : (lg0 * rep_pen);
                    if (f1) lg1 = (lg1 > 0.0f) ? (lg1 / rep_pen) : (lg1 * rep_pen);
                    if (f2) lg2 = (lg2 > 0.0f) ? (lg2 / rep_pen) : (lg2 * rep_pen);
                    if (f3) lg3 = (lg3 > 0.0f) ? (lg3 / rep_pen) : (lg3 * rep_pen);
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
    } else {
        for (uint quad_idx = sg_global; quad_idx < n_quads; quad_idx += n_sg_total) {
            uint vid0 = quad_idx * 4u;
            float4 lg = quant_mv_4rows<40u>(out_base, vid0, wtype, sx_h, lut0, lut1, lane);
            if (lane == 0u) {
                float lg0 = lg.x, lg1 = lg.y, lg2 = lg.z, lg3 = lg.w;
                if (rep_pen != 1.0f && n_rec > 0u) {
                    uint vid1 = vid0 + 1u, vid2 = vid0 + 2u, vid3 = vid0 + 3u;
                    bool f0 = false, f1 = false, f2 = false, f3 = false;
                    for (uint ri = 0u; ri < n_rec; ++ri) {
                        uint rt = ctrl->recent_tokens[ri];
                        if (rt == vid0) f0 = true;
                        if (rt == vid1) f1 = true;
                        if (rt == vid2) f2 = true;
                        if (rt == vid3) f3 = true;
                    }
                    if (f0) lg0 = (lg0 > 0.0f) ? (lg0 / rep_pen) : (lg0 * rep_pen);
                    if (f1) lg1 = (lg1 > 0.0f) ? (lg1 / rep_pen) : (lg1 * rep_pen);
                    if (f2) lg2 = (lg2 > 0.0f) ? (lg2 / rep_pen) : (lg2 * rep_pen);
                    if (f3) lg3 = (lg3 > 0.0f) ? (lg3 / rep_pen) : (lg3 * rep_pen);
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
        sg_topk[sg_id][j] = { -1e30f, 248046u };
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
// PART 2: Ephemeral 2D-Tiled `B <= 256` Tensor-Core MMA Prefill Pipeline
// + Register-Resident Multi-Token GDN Recurrence + FlashAttention-2!
// ============================================================================

constant uint PRE_SBT_STRIDE = 40u;

inline void eph_offsets(
    ulong S,
    thread ulong &off_res,
    thread ulong &off_xnorm,
    thread ulong &off_norm_t,
    thread ulong &off_work,
    thread ulong &off_qkv_conv,
    thread ulong &off_gdn_out,
    thread ulong &off_gdn_gb
) {
    off_res      = EPH_HEADER + S * EPH_RES;
    off_xnorm    = EPH_HEADER + S * EPH_XNORM;
    off_norm_t   = EPH_HEADER + S * EPH_NORM_T;
    off_work     = EPH_HEADER + S * EPH_WORK;
    off_qkv_conv = EPH_HEADER + S * EPH_QKV_CONV;
    off_gdn_out  = EPH_HEADER + S * EPH_GDN_OUT;
    off_gdn_gb   = EPH_HEADER + S * EPH_GDN_GB;
}

inline void set_mw_h2(thread simdgroup_half8x8 &mw, half2 v) {
    mw.thread_elements()[0] = v.x;
    mw.thread_elements()[1] = v.y;
}

// Unpack 4 consecutive 8x8 tiles (32 K-cols) from ushort4 `q` of BlockPQ2_0/Q2_0 at lane shift `sh = qpair * 4`!
inline void unpack_q2_32k(
    ushort4 q,
    half2 vd,
    half2 mb,
    uint sh,
    thread simdgroup_half8x8 &mw0,
    thread simdgroup_half8x8 &mw1,
    thread simdgroup_half8x8 &mw2,
    thread simdgroup_half8x8 &mw3
) {
    uint b0 = uint(q.x) >> sh;
    uint b1 = uint(q.y) >> sh;
    uint b2 = uint(q.z) >> sh;
    uint b3 = uint(q.w) >> sh;
    set_mw_h2(mw0, fma(half2(ushort2(b0 & 3u, (b0 >> 2u) & 3u)), vd, mb));
    set_mw_h2(mw1, fma(half2(ushort2(b1 & 3u, (b1 >> 2u) & 3u)), vd, mb));
    set_mw_h2(mw2, fma(half2(ushort2(b2 & 3u, (b2 >> 2u) & 3u)), vd, mb));
    set_mw_h2(mw3, fma(half2(ushort2(b3 & 3u, (b3 >> 2u) & 3u)), vd, mb));
}

// Unpack 1 8x8 tile (8 K-cols) from BlockPTQ1_0 at block-local k0 (0..120 step 8) for lane (r_in_8, qpair)
inline simdgroup_half8x8 unpack_ptq1_8k(
    device const BlockPTQ1_0 &blk,
    uint k0,
    uint qpair
) {
    const uchar pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    float d = float(blk.d);
    half2 v;
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 2u; ++e) {
        uint k = k0 + qpair * 2u + e;
        uchar bv;
        uint n;
        if (k < 80u) {
            n = k >> 4u;
            bv = blk.qs[k & 15u];
        } else if (k < 120u) {
            uint r = k - 80u;
            n = r >> 3u;
            bv = blk.qs[16u + (r & 7u)];
        } else {
            uint r = k - 120u;
            n = r >> 1u;
            bv = blk.qs[24u + (r & 1u)];
        }
        uchar q = uchar(bv * pow3[n]);
        int xi = int((uint(q) * 3u) >> 8u) - 1;
        v[e] = half(float(xi) * d);
    }
    simdgroup_half8x8 mw;
    set_mw_h2(mw, v);
    return mw;
}

// Peak-Roofline 2D `[128 rows x 32 tokens]` PQ2_0 Tensor-Core MMA!
// 4 SGs x 32 rows/SG (4 strips -> 1:4 simdgroup_load:MMA ratio!), double-buffered sb_T (1 barrier/step!),
// L2-swizzled `(nt32, row_tile)` grid, and zero-I2H 0x6400 register-direct unpacking!
template <uint NT>
inline void run_eph_pq2_mm_128x32_nt(
    device const BlockPQ2_0 *w_base,
    uint r0,
    uint r_limit,
    uint K_blks,
    device const half *src_T,
    ulong S,
    device bfloat *dst_bf,
    uint dst_off,
    uint dst_stride,
    uint t0,
    uint B,
    threadgroup half *sb_T2,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    if (r0 >= r_limit || t0 >= B) return;

    const uint r_warp = r0 + uint(sgitg) * 32u;
    const uint r_in_8 = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair  = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint sh     = qpair * 4u;

    device const BlockPQ2_0 *wb0 = w_base + ulong(r_warp +  0u + r_in_8) * ulong(K_blks);
    device const BlockPQ2_0 *wb1 = w_base + ulong(r_warp +  8u + r_in_8) * ulong(K_blks);
    device const BlockPQ2_0 *wb2 = w_base + ulong(r_warp + 16u + r_in_8) * ulong(K_blks);
    device const BlockPQ2_0 *wb3 = w_base + ulong(r_warp + 24u + r_in_8) * ulong(K_blks);

    simdgroup_float8x8 mc0[NT], mc1[NT], mc2[NT], mc3[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        mc0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mc1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mc2[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mc3[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_k   = uint(tiitg) >> 1u;        // 0..63
    const uint ld_c16 = (uint(tiitg) & 1u) * 16u; // 0 or 16
    const uint SBT_PLANE = 64u * PRE_SBT_STRIDE;
    const uint n_steps = K_blks * 2u;
    const bool full32 = (t0 + 32u <= B && NT == 4u);

    // Preload step 0 into plane 0
    {
        device const half *sp = src_T + ulong(ld_k) * S + t0 + ld_c16;
        threadgroup half  *st = sb_T2 + ld_k * PRE_SBT_STRIDE + ld_c16;
        if (full32) {
            *(threadgroup half4 *)(st +  0u) = *(device const half4 *)(sp +  0u);
            *(threadgroup half4 *)(st +  4u) = *(device const half4 *)(sp +  4u);
            *(threadgroup half4 *)(st +  8u) = *(device const half4 *)(sp +  8u);
            *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
        } else {
            uint max_c = NT * 8u;
            for (uint j = 0u; j < 16u; ++j) {
                uint c = ld_c16 + j;
                st[j] = (c < max_c && t0 + c < B) ? sp[j] : 0.0h;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < n_steps; ++step) {
        uint cur = step & 1u;
        uint nxt = cur ^ 1u;
        uint ib  = step >> 1u;
        uint hb  = step & 1u;

        // Stage next 64 K-cols into alternate plane (1 barrier per step instead of 2!)
        if (step + 1u < n_steps) {
            uint k_next = (step + 1u) * 64u;
            device const half *sp = src_T + ulong(k_next + ld_k) * S + t0 + ld_c16;
            threadgroup half  *st = sb_T2 + nxt * SBT_PLANE + ld_k * PRE_SBT_STRIDE + ld_c16;
            if (full32) {
                *(threadgroup half4 *)(st +  0u) = *(device const half4 *)(sp +  0u);
                *(threadgroup half4 *)(st +  4u) = *(device const half4 *)(sp +  4u);
                *(threadgroup half4 *)(st +  8u) = *(device const half4 *)(sp +  8u);
                *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
            } else {
                uint max_c = NT * 8u;
                for (uint j = 0u; j < 16u; ++j) {
                    uint c = ld_c16 + j;
                    st[j] = (c < max_c && t0 + c < B) ? sp[j] : 0.0h;
                }
            }
        }

        half2 vd0(wb0[ib].d), vd1(wb1[ib].d), vd2(wb2[ib].d), vd3(wb3[ib].d);
        half2 mb0(-vd0), mb1(-vd1), mb2(-vd2), mb3(-vd3);
        threadgroup const half *sb_cur = sb_T2 + cur * SBT_PLANE;

        #pragma clang loop unroll(full)
        for (uint q32 = 0u; q32 < 2u; ++q32) {
            uint q_idx = hb * 8u + q32 * 4u;
            uint k_off = q32 * 32u;
            ushort4 qw0 = *(device const packed_ushort4 *)(&wb0[ib].qs[q_idx]);
            ushort4 qw1 = *(device const packed_ushort4 *)(&wb1[ib].qs[q_idx]);
            ushort4 qw2 = *(device const packed_ushort4 *)(&wb2[ib].qs[q_idx]);
            ushort4 qw3 = *(device const packed_ushort4 *)(&wb3[ib].qs[q_idx]);

            #pragma clang loop unroll(full)
            for (uint k8 = 0u; k8 < 4u; ++k8) {
                simdgroup_half8x8 xk[NT];
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < NT; ++t) {
                    simdgroup_load(xk[t], sb_cur + (k_off + k8 * 8u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                }
                uint b0 = uint(qw0[k8]) >> sh, b1 = uint(qw1[k8]) >> sh;
                uint b2 = uint(qw2[k8]) >> sh, b3 = uint(qw3[k8]) >> sh;
                simdgroup_half8x8 mw0, mw1, mw2, mw3;
                set_mw_h2(mw0, fma(half2(ushort2(b0 & 3u, (b0 >> 2u) & 3u)), vd0, mb0));
                set_mw_h2(mw1, fma(half2(ushort2(b1 & 3u, (b1 >> 2u) & 3u)), vd1, mb1));
                set_mw_h2(mw2, fma(half2(ushort2(b2 & 3u, (b2 >> 2u) & 3u)), vd2, mb2));
                set_mw_h2(mw3, fma(half2(ushort2(b3 & 3u, (b3 >> 2u) & 3u)), vd3, mb3));
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < NT; ++t) {
                    simdgroup_multiply_accumulate(mc0[t], mw0, xk[t], mc0[t]);
                    simdgroup_multiply_accumulate(mc1[t], mw1, xk[t], mc1[t]);
                    simdgroup_multiply_accumulate(mc2[t], mw2, xk[t], mc2[t]);
                    simdgroup_multiply_accumulate(mc3[t], mw3, xk[t], mc3[t]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint c0 = qpair * 2u;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        uint tok0 = t0 + t * 8u + c0;
        auto e0 = mc0[t].thread_elements(), e1 = mc1[t].thread_elements();
        auto e2 = mc2[t].thread_elements(), e3 = mc3[t].thread_elements();
        if (tok0 + 0u < B) {
            device bfloat *d = dst_bf + ulong(tok0 + 0u) * ulong(dst_stride) + dst_off + r_warp + r_in_8;
            d[ 0u] = bfloat(e0[0]);
            d[ 8u] = bfloat(e1[0]);
            d[16u] = bfloat(e2[0]);
            d[24u] = bfloat(e3[0]);
        }
        if (tok0 + 1u < B) {
            device bfloat *d = dst_bf + ulong(tok0 + 1u) * ulong(dst_stride) + dst_off + r_warp + r_in_8;
            d[ 0u] = bfloat(e0[1]);
            d[ 8u] = bfloat(e1[1]);
            d[16u] = bfloat(e2[1]);
            d[24u] = bfloat(e3[1]);
        }
    }
}

// Generic (PTQ1_0 / Q2_0) 64x32 MMA fallback
template <uint NT>
inline void run_eph_gen_mm_64x32_nt(
    device const uchar *w_base,
    uint wtype,
    uint r0,
    uint r_limit,
    uint K_blks_128,
    device const half *src_T,
    ulong S,
    device bfloat *dst_bf,
    uint dst_off,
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
    const uint sh     = qpair * 4u;

    const bool act0 = (r_warp + 0u < r_limit);
    const bool act1 = (r_warp + 8u < r_limit);

    simdgroup_float8x8 mc0[NT], mc1[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        mc0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mc1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_k   = uint(tiitg) >> 1u;
    const uint ld_c16 = (uint(tiitg) & 1u) * 16u;

    for (uint ib = 0u; ib < K_blks_128; ++ib) {
        #pragma clang loop unroll(full)
        for (uint half_blk = 0u; half_blk < 2u; ++half_blk) {
            uint k_base = ib * 128u + half_blk * 64u;
            device const half *sp = src_T + ulong(k_base + ld_k) * S + t0 + ld_c16;
            threadgroup half  *st = sb_T + ld_k * PRE_SBT_STRIDE + ld_c16;
            if (t0 + 32u <= B && NT == 4u) {
                *(threadgroup half4 *)(st +  0u) = *(device const half4 *)(sp +  0u);
                *(threadgroup half4 *)(st +  4u) = *(device const half4 *)(sp +  4u);
                *(threadgroup half4 *)(st +  8u) = *(device const half4 *)(sp +  8u);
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
                if (wtype == WTYPE_Q2_0) {
                    uint b64 = ib * 2u + half_blk;
                    device const BlockQ2_0 &bk0 = ((device const BlockQ2_0 *)w_base)[ulong(r_warp + r_in_8) * ulong(K_blks_128 * 2u) + b64];
                    device const BlockQ2_0 &bk1 = ((device const BlockQ2_0 *)w_base)[ulong(act1 ? (r_warp + 8u + r_in_8) : 0u) * ulong(K_blks_128 * 2u) + b64];
                    half2 vd0(bk0.d), mb0(-bk0.d), vd1(bk1.d), mb1(-bk1.d);
                    for (uint q32 = 0u; q32 < 2u; ++q32) {
                        uint k_off = q32 * 32u;
                        simdgroup_half8x8 mw00, mw01, mw02, mw03, mw10, mw11, mw12, mw13;
                        unpack_q2_32k(*(device const packed_ushort4 *)(&bk0.qs[q32 * 4u]), vd0, mb0, sh, mw00, mw01, mw02, mw03);
                        if (act1) unpack_q2_32k(*(device const packed_ushort4 *)(&bk1.qs[q32 * 4u]), vd1, mb1, sh, mw10, mw11, mw12, mw13);
                        for (uint t = 0u; t < NT; ++t) {
                            simdgroup_half8x8 x0, x1, x2, x3;
                            simdgroup_load(x0, sb_T + (k_off +  0u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                            simdgroup_load(x1, sb_T + (k_off +  8u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                            simdgroup_load(x2, sb_T + (k_off + 16u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                            simdgroup_load(x3, sb_T + (k_off + 24u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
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
                    }
                } else {
                    device const BlockPTQ1_0 &bk0 = ((device const BlockPTQ1_0 *)w_base)[ulong(r_warp + r_in_8) * ulong(K_blks_128) + ib];
                    device const BlockPTQ1_0 &bk1 = ((device const BlockPTQ1_0 *)w_base)[ulong(act1 ? (r_warp + 8u + r_in_8) : 0u) * ulong(K_blks_128) + ib];
                    for (uint s8 = 0u; s8 < 8u; ++s8) {
                        uint k_in = half_blk * 64u + s8 * 8u;
                        simdgroup_half8x8 mw0 = unpack_ptq1_8k(bk0, k_in, qpair);
                        simdgroup_half8x8 mw1;
                        if (act1) mw1 = unpack_ptq1_8k(bk1, k_in, qpair);
                        for (uint t = 0u; t < NT; ++t) {
                            simdgroup_half8x8 x;
                            simdgroup_load(x, sb_T + (s8 * 8u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(mc0[t], mw0, x, mc0[t]);
                            if (act1) simdgroup_multiply_accumulate(mc1[t], mw1, x, mc1[t]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!act0) return;
    const uint c0 = qpair * 2u;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        uint tok0 = t0 + t * 8u + c0;
        auto e0 = mc0[t].thread_elements(), e1 = mc1[t].thread_elements();
        if (tok0 + 0u < B) {
            dst_bf[ulong(tok0 + 0u) * ulong(dst_stride) + dst_off + r_warp + 0u + r_in_8] = bfloat(e0[0]);
            if (act1) dst_bf[ulong(tok0 + 0u) * ulong(dst_stride) + dst_off + r_warp + 8u + r_in_8] = bfloat(e1[0]);
        }
        if (tok0 + 1u < B) {
            dst_bf[ulong(tok0 + 1u) * ulong(dst_stride) + dst_off + r_warp + 0u + r_in_8] = bfloat(e0[1]);
            if (act1) dst_bf[ulong(tok0 + 1u) * ulong(dst_stride) + dst_off + r_warp + 8u + r_in_8] = bfloat(e1[1]);
        }
    }
}

inline void run_eph_mm_128x32(
    device const uchar *w_base,
    uint wtype,
    uint r0,
    uint r_limit,
    uint K_blks,
    device const half *src_T,
    ulong S,
    device bfloat *dst_bf,
    uint dst_off,
    uint dst_stride,
    uint t0,
    uint B,
    threadgroup half *sb_T2,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    uint rem = (B > t0) ? (B - t0) : 0u;
    if (wtype == WTYPE_PQ2_0) {
        device const BlockPQ2_0 *wb = (device const BlockPQ2_0 *)w_base;
        if (rem <= 8u)       run_eph_pq2_mm_128x32_nt<1u>(wb, r0, r_limit, K_blks, src_T, S, dst_bf, dst_off, dst_stride, t0, B, sb_T2, tiitg, sgitg, lane);
        else if (rem <= 16u) run_eph_pq2_mm_128x32_nt<2u>(wb, r0, r_limit, K_blks, src_T, S, dst_bf, dst_off, dst_stride, t0, B, sb_T2, tiitg, sgitg, lane);
        else if (rem <= 24u) run_eph_pq2_mm_128x32_nt<3u>(wb, r0, r_limit, K_blks, src_T, S, dst_bf, dst_off, dst_stride, t0, B, sb_T2, tiitg, sgitg, lane);
        else                 run_eph_pq2_mm_128x32_nt<4u>(wb, r0, r_limit, K_blks, src_T, S, dst_bf, dst_off, dst_stride, t0, B, sb_T2, tiitg, sgitg, lane);
    } else {
        for (uint sub_r = 0u; sub_r < 128u; sub_r += 64u) {
            if (rem <= 8u)       run_eph_gen_mm_64x32_nt<1u>(w_base, wtype, r0 + sub_r, r_limit, K_blks, src_T, S, dst_bf, dst_off, dst_stride, t0, B, sb_T2, tiitg, sgitg, lane);
            else if (rem <= 16u) run_eph_gen_mm_64x32_nt<2u>(w_base, wtype, r0 + sub_r, r_limit, K_blks, src_T, S, dst_bf, dst_off, dst_stride, t0, B, sb_T2, tiitg, sgitg, lane);
            else if (rem <= 24u) run_eph_gen_mm_64x32_nt<3u>(w_base, wtype, r0 + sub_r, r_limit, K_blks, src_T, S, dst_bf, dst_off, dst_stride, t0, B, sb_T2, tiitg, sgitg, lane);
            else                 run_eph_gen_mm_64x32_nt<4u>(w_base, wtype, r0 + sub_r, r_limit, K_blks, src_T, S, dst_bf, dst_off, dst_stride, t0, B, sb_T2, tiitg, sgitg, lane);
        }
    }
}

// Prefill Embedding + Inverse Hadamard + Layer 0 RMSNorm + Forward Hadamard -> transposed norm_T[5120, S]!
// Dispatch: B TGs x 640 threads.
kernel void k_eph_embed_prenorm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B    = ch->batch_len;
    ulong S    = ulong(ch->eph_info & 0xFFFFu);
    uint  slot = ch->eph_info >> 16u;
    if (tgid >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const uint *tok_ids    = (device const uint *)(eph + ulong(slot) * EPH_TOKEN_SLOT);
    device bfloat     *res_buf    = (device bfloat *)(eph + off_res) + ulong(tgid) * ulong(D_MODEL);
    device half       *xnorm_buf  = (device half   *)(eph + off_xnorm) + ulong(tgid) * ulong(D_MODEL);
    device half       *norm_T     = (device half   *)(eph + off_norm_t);

    threadgroup float smem[5 * 1024];
    threadgroup float red[20];

    const uint blk    = lid >> 7u;
    const uint lid128 = lid & 127u;
    const uint tok    = tok_ids[tgid];
    threadgroup float *bsmem = smem + blk * 1024u;

    float4 lo, hi;
    dequant_row8(gguf_base + off_bytes(ctrl->tok_embd_off32), ctrl->weight_type, tok, D_MODEL, lid * 8u, lo, hi);

    if (ctrl->inv_token_embd != 0u) {
        float2 r0, r1, r2, r3;
        fwht1024_finish_128t(lo, hi, lid128, lane, bsmem, r0, r1, r2, r3);
        uint j = lid128 * 2u;
        uint s0 = ctrl->sign_5120_off + blk * 1024u;
        r0 *= float2(sign_bit_f32(ctrl->signs_bits, s0 +   0u + j), sign_bit_f32(ctrl->signs_bits, s0 +   0u + j + 1u));
        r1 *= float2(sign_bit_f32(ctrl->signs_bits, s0 + 256u + j), sign_bit_f32(ctrl->signs_bits, s0 + 256u + j + 1u));
        r2 *= float2(sign_bit_f32(ctrl->signs_bits, s0 + 512u + j), sign_bit_f32(ctrl->signs_bits, s0 + 512u + j + 1u));
        r3 *= float2(sign_bit_f32(ctrl->signs_bits, s0 + 768u + j), sign_bit_f32(ctrl->signs_bits, s0 + 768u + j + 1u));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *(threadgroup float2 *)(bsmem +   0u + j) = r0;
        *(threadgroup float2 *)(bsmem + 256u + j) = r1;
        *(threadgroup float2 *)(bsmem + 512u + j) = r2;
        *(threadgroup float2 *)(bsmem + 768u + j) = r3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lo = *(threadgroup const float4 *)(bsmem + lid128 * 8u + 0u);
        hi = *(threadgroup const float4 *)(bsmem + lid128 * 8u + 4u);
    }

    *(device bfloat4 *)(res_buf + lid * 8u + 0u) = bfloat4(lo);
    *(device bfloat4 *)(res_buf + lid * 8u + 4u) = bfloat4(hi);

    float sq = simd_sum(dot(lo, lo) + dot(hi, hi));
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((uint(lane) < 20u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    device const float *nw = (device const float *)(gguf_base + off_bytes(ctrl->layers[0].attn_norm_off32));
    float4 xn0 = lo * inv * (*(device const float4 *)(nw + lid * 8u + 0u));
    float4 xn1 = hi * inv * (*(device const float4 *)(nw + lid * 8u + 4u));
    *(device half4 *)(xnorm_buf + lid * 8u + 0u) = half4(xn0);
    *(device half4 *)(xnorm_buf + lid * 8u + 4u) = half4(xn1);

    xn0 *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_5120_off + lid * 8u + 0u);
    xn1 *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_5120_off + lid * 8u + 4u);
    float2 o0, o1, o2, o3;
    fwht1024_finish_128t(xn0, xn1, lid128, lane, bsmem, o0, o1, o2, o3);
    uint j = lid128 * 2u;
    uint b0 = blk * 1024u;
    norm_T[ulong(b0 +   0u + j + 0u) * S + tgid] = half(o0.x); norm_T[ulong(b0 +   0u + j + 1u) * S + tgid] = half(o0.y);
    norm_T[ulong(b0 + 256u + j + 0u) * S + tgid] = half(o1.x); norm_T[ulong(b0 + 256u + j + 1u) * S + tgid] = half(o1.y);
    norm_T[ulong(b0 + 512u + j + 0u) * S + tgid] = half(o2.x); norm_T[ulong(b0 + 512u + j + 1u) * S + tgid] = half(o2.y);
    norm_T[ulong(b0 + 768u + j + 0u) * S + tgid] = half(o3.x); norm_T[ulong(b0 + 768u + j + 1u) * S + tgid] = half(o3.y);
}

// Prefill GDN QKV (10240) + Gate Z (6144) fused 128x32 Swizzled MMA!
// Dispatch: (nt32, 128) TGs x 128 threads -> writes EPH_WORK[B, 16384] bfloat.
kernel void k_eph_gdn_qkvz_mm(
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
    uint  t0 = tgid.x * 32u;
    uint  ry = tgid.y;
    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *norm_T     = (device const half *)(eph + off_norm_t);
    device bfloat     *work_bf    = (device bfloat *)(eph + off_work);
    threadgroup half sb_T2[2 * 64 * PRE_SBT_STRIDE];

    LayerDesc ld = ctrl->layers[*il_ptr];
    if (ry < 80u) {
        run_eph_mm_128x32(gguf_base + off_bytes(ld.op0_off32), ctrl->weight_type, ry * 128u, SSM_CONV_DIM, 40u, norm_T, S, work_bf, 0u, 16384u, t0, B, sb_T2, tiitg, sgitg, lane);
    } else if (ry < 128u) {
        run_eph_mm_128x32(gguf_base + off_bytes(ld.op1_off32), ctrl->weight_type, (ry - 80u) * 128u, SSM_INNER_SIZE, 40u, norm_T, S, work_bf, SSM_CONV_DIM, 16384u, t0, B, sb_T2, tiitg, sgitg, lane);
    }
}

// Batched Prefill GDN Alpha/Beta Gates across ALL B tokens!
// Each TG processes 1 V-head h (tgid.x in 0..47) x 8 tokens (t0 = tgid.y * 8), reading F32 weights ONCE per 8 tokens!
// Dispatch: (48, ceil(B/8)) TGs x 128 threads (4 SGs x 2 tokens/SG or 4 SGs cooperate via 4 tokens?).
// Simpler & faster: 1 SG per token -> 4 tokens/TG -> (48, ceil(B/4)) TGs x 128 thr!
// Wait: even better, 1 SG processes 4 consecutive tokens simultaneously (reuses each float4 weight 4x in registers!),
// 4 SGs per TG -> 16 tokens/TG! Dispatch: (48, ceil(B/16)) TGs x 128 threads!
kernel void k_eph_gdn_gates(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B  = ch->batch_len;
    ulong S  = ulong(ch->eph_info & 0xFFFFu);
    uint  h  = tgid.x;
    uint  t0 = tgid.y * 16u + uint(sg_id) * 4u;
    if (h >= SSM_N_V_HEADS || t0 >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    LayerDesc ld = ctrl->layers[*il_ptr];
    device const float *wa = (device const float *)(gguf_base + off_bytes(ld.op5_off32)) + ulong(h) * ulong(D_MODEL);
    device const float *wb = (device const float *)(gguf_base + off_bytes(ld.op6_off32)) + ulong(h) * ulong(D_MODEL);
    device const half  *xn = (device const half  *)(eph + off_xnorm);
    device float *gb_out   = (device float *)(eph + off_gdn_gb); // [B, 96]: g[0..47], beta[48..95]

    bool v1 = (t0 + 1u < B), v2 = (t0 + 2u < B), v3 = (t0 + 3u < B);
    device const half *x0 = xn + ulong(t0 + 0u) * ulong(D_MODEL);
    device const half *x1 = xn + ulong(v1 ? t0 + 1u : t0) * ulong(D_MODEL);
    device const half *x2 = xn + ulong(v2 ? t0 + 2u : t0) * ulong(D_MODEL);
    device const half *x3 = xn + ulong(v3 ? t0 + 3u : t0) * ulong(D_MODEL);

    float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
    float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;

    for (uint k = uint(lane) * 4u; k < D_MODEL; k += 128u) {
        float4 a4 = *(device const float4 *)(wa + k);
        float4 b4 = *(device const float4 *)(wb + k);
        float4 xv0 = float4(*(device const half4 *)(x0 + k));
        sa0 += dot(xv0, a4); sb0 += dot(xv0, b4);
        if (v1) { float4 xv1 = float4(*(device const half4 *)(x1 + k)); sa1 += dot(xv1, a4); sb1 += dot(xv1, b4); }
        if (v2) { float4 xv2 = float4(*(device const half4 *)(x2 + k)); sa2 += dot(xv2, a4); sb2 += dot(xv2, b4); }
        if (v3) { float4 xv3 = float4(*(device const half4 *)(x3 + k)); sa3 += dot(xv3, a4); sb3 += dot(xv3, b4); }
    }
    sa0 = simd_sum(sa0); sb0 = simd_sum(sb0);
    sa1 = simd_sum(sa1); sb1 = simd_sum(sb1);
    sa2 = simd_sum(sa2); sb2 = simd_sum(sb2);
    sa3 = simd_sum(sa3); sb3 = simd_sum(sb3);

    if (lane == 0u) {
        float dtb = ((device const float *)(gguf_base + off_bytes(ld.op3_off32)))[h];
        float s_a = ((device const float *)(gguf_base + off_bytes(ld.op4_off32)))[h];
        float sas[4] = { sa0, sa1, sa2, sa3 };
        float sbs[4] = { sb0, sb1, sb2, sb3 };
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            if (t0 + i < B) {
                float a_raw = sas[i] + dtb;
                float sp = (a_raw > 20.0f) ? a_raw : log(1.0f + fast::exp(a_raw));
                gb_out[ulong(t0 + i) * 96ul + h]       = s_a * sp;
                gb_out[ulong(t0 + i) * 96ul + 48u + h] = 1.0f / (1.0f + fast::exp(-sbs[i]));
            }
        }
    }
}

// 100% Parallel Causal Depthwise Conv1D (k=4, C=10240) + SiLU + Q/K L2-Norm across ALL B tokens!
// Dispatch: (80, B) TGs x 128 threads. Does NOT modify conv_state (shift happens in tiny follow-up kernel).
kernel void k_eph_gdn_conv_l2(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const float     *gdn_state [[buffer(3)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    uint2  lid2  [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint lid = lid2.x;
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    uint  t = tgid.y;
    if (t >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    LayerDesc ld = ctrl->layers[*il_ptr];
    const uint c = tgid.x * 128u + lid;

    device const bfloat *qkv_in   = (device const bfloat *)(eph + off_work);
    device float        *qkv_conv = (device float *)(eph + off_qkv_conv);
    device const float  *cstate   = gdn_state + GDN_CONV_BASE_F32 + ulong(ld.state_idx) * GDN_CONV_LAYER_F32;
    device const float  *cw       = (device const float *)(gguf_base + off_bytes(ld.op2_off32)) + ulong(c) * 4ul;

    float s0 = (t >= 3u) ? float(qkv_in[ulong(t - 3u) * 16384ul + c]) : cstate[t * SSM_CONV_DIM + c];
    float s1 = (t >= 2u) ? float(qkv_in[ulong(t - 2u) * 16384ul + c]) : cstate[(t + 1u) * SSM_CONV_DIM + c];
    float s2 = (t >= 1u) ? float(qkv_in[ulong(t - 1u) * 16384ul + c]) : cstate[2u * SSM_CONV_DIM + c];
    float xc = float(qkv_in[ulong(t) * 16384ul + c]);

    float4 w4 = *(device const float4 *)cw;
    float val = silu(w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * xc);

    if (tgid.x < 32u) {
        threadgroup float red[4];
        float sq = simd_sum(val * val);
        if (lane == 0u) red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = red[0] + red[1] + red[2] + red[3];
        val *= 1.0f / max(sqrt(tot), ctrl->rms_eps);
    }
    qkv_conv[ulong(t) * ulong(SSM_CONV_DIM) + c] = val;
}

// Shift conv_state by B tokens at end of chunk (40 TGs x 256 threads = ~2 us!)
kernel void k_eph_gdn_conv_shift(
    device uchar           *scratch   [[buffer(1)]],
    device float           *gdn_state [[buffer(3)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= SSM_CONV_DIM) return;
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const bfloat *qkv_in   = (device const bfloat *)(eph + off_work);
    device float        *cstate   = gdn_state + GDN_CONV_BASE_F32 + ulong(ctrl->layers[*il_ptr].state_idx) * GDN_CONV_LAYER_F32;

    float n0, n1, n2;
    if (B >= 3u) {
        n0 = float(qkv_in[ulong(B - 3u) * 16384ul + gid]);
        n1 = float(qkv_in[ulong(B - 2u) * 16384ul + gid]);
        n2 = float(qkv_in[ulong(B - 1u) * 16384ul + gid]);
    } else if (B == 2u) {
        n0 = cstate[2u * SSM_CONV_DIM + gid];
        n1 = float(qkv_in[0ul * 16384ul + gid]);
        n2 = float(qkv_in[1ul * 16384ul + gid]);
    } else {
        n0 = cstate[1u * SSM_CONV_DIM + gid];
        n1 = cstate[2u * SSM_CONV_DIM + gid];
        n2 = float(qkv_in[0ul * 16384ul + gid]);
    }
    cstate[0u * SSM_CONV_DIM + gid] = n0;
    cstate[1u * SSM_CONV_DIM + gid] = n1;
    cstate[2u * SSM_CONV_DIM + gid] = n2;
}

// Register-Resident Multi-Token Gated DeltaNet Recurrence!
// Loads S[h][j][0..127] ONCE from DRAM into float4 registers, loops across ALL B tokens with ZERO state
// DRAM traffic and ZERO barriers, and writes S[h][j][0..127] ONCE back to DRAM!
// Dispatch: (32, 48) TGs x 128 threads (4 value rows j per TG, 32 lanes/row).
kernel void k_eph_gdn_recurrence(
    device uchar           *scratch   [[buffer(1)]],
    device float           *gdn_state [[buffer(3)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    const uint state_idx = ctrl->layers[*il_ptr].state_idx;
    const uint h  = tgid.y;
    const uint j  = tgid.x * 4u + uint(sg_id);
    const uint iq = h & 15u;

    device const float4 *qkv_conv4 = (device const float4 *)(eph + off_qkv_conv);
    device const float  *qkv_conv  = (device const float  *)(eph + off_qkv_conv);
    device const float  *gb_buf    = (device const float  *)(eph + off_gdn_gb);
    device float        *gdn_out   = (device float *)(eph + off_gdn_out);

    device float4 *s_ptr = (device float4 *)(gdn_state + ulong(state_idx) * GDN_SSM_LAYER_F32)
                         + ulong(h * 128u + j) * 32ul + uint(lane);
    float4 s = *s_ptr;

    for (uint t = 0u; t < B; ++t) {
        ulong t_qkv4 = ulong(t) * 2560ul; // 10240 / 4
        float decay = fast::exp(gb_buf[ulong(t) * 96ul + h]);
        float beta  = gb_buf[ulong(t) * 96ul + 48u + h];

        float4 qv = qkv_conv4[t_qkv4 + iq * 32u + uint(lane)];
        float4 kv = qkv_conv4[t_qkv4 + (16u + iq) * 32u + uint(lane)];
        float  vj = qkv_conv[ulong(t) * ulong(SSM_CONV_DIM) + 4096u + h * 128u + j];

        s *= decay;
        float sk = simd_sum(dot(s, kv));
        float delta_j = (vj - sk) * beta;
        s = fma(kv, float4(delta_j), s);

        float out_val = simd_sum(dot(s, qv)) * 0.08838834764831845f;
        if (lane == 0u) {
            gdn_out[ulong(t) * ulong(SSM_INNER_SIZE) + h * 128u + j] = out_val;
        }
    }

    *s_ptr = s;
}

// Prefill Fused GDN Gated RMSNorm + V-head Perm + D_6144 + 1-Barrier FWHT-1024 -> transposed norm_T[6144, S]!
// Dispatch: (6, B) TGs x 256 threads.
kernel void k_eph_gdn_norm_perm_fwht_T(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    uint2  lid2  [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    const uint lid = lid2.x;
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    uint  t = tgid.y;
    if (t >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    LayerDesc ld = ctrl->layers[*il_ptr];
    device const float  *ssm_nw  = (device const float  *)(gguf_base + off_bytes(ld.op7_off32));
    device const bfloat *z_row   = (device const bfloat *)(eph + off_work) + ulong(t) * 16384ul + SSM_CONV_DIM;
    device const float  *gdn_row = (device const float  *)(eph + off_gdn_out) + ulong(t) * ulong(SSM_INNER_SIZE);
    device half         *norm_T  = (device half *)(eph + off_norm_t);

    const uint blk   = tgid.x; // 0..5
    const uint h_dst = blk * 8u + uint(sg_id);
    uint h_src = h_dst;
    if (ctrl->gdn_v_grouped != 0u) {
        uint k = h_dst / 3u;
        uint r = h_dst - k * 3u;
        h_src = r * 16u + k;
    }

    uint d0 = uint(lane) * 4u;
    float4 x = *(device const float4 *)(gdn_row + h_src * 128u + d0);
    float inv_rms = rsqrt(simd_sum(dot(x, x)) * (1.0f / 128.0f) + ctrl->rms_eps);
    float4 nw = *(device const float4 *)(ssm_nw + d0);
    float4 zv = float4(*(device const bfloat4 *)(z_row + h_src * 128u + d0));
    float4 zg = float4(silu(zv.x), silu(zv.y), silu(zv.z), silu(zv.w));
    float4 v  = x * inv_rms * nw * zg;

    uint g_idx = blk * 1024u + uint(sg_id) * 128u + d0;
    v *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_6144_off + g_idx);

    float4 t0 = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(t0.x + t0.z, t0.y + t0.w, t0.x - t0.z, t0.y - t0.w);
    #pragma clang loop unroll(full)
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        float4 o = simd_shuffle_xor(v, ushort(mask));
        v = ((uint(lane) & mask) != 0u) ? (o - v) : (v + o);
    }

    threadgroup float smem[1024];
    *(threadgroup float4 *)(smem + uint(sg_id) * 128u + d0) = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 128u) {
        float a0 = smem[0u * 128u + lid], a1 = smem[1u * 128u + lid];
        float a2 = smem[2u * 128u + lid], a3 = smem[3u * 128u + lid];
        float a4 = smem[4u * 128u + lid], a5 = smem[5u * 128u + lid];
        float a6 = smem[6u * 128u + lid], a7 = smem[7u * 128u + lid];
        float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
        float b4 = a4 + a5, b5 = a4 - a5, b6 = a6 + a7, b7 = a6 - a7;
        float c0 = b0 + b2, c2 = b0 - b2, c1 = b1 + b3, c3 = b1 - b3;
        float c4 = b4 + b6, c6 = b4 - b6, c5 = b5 + b7, c7 = b5 - b7;
        uint b0_idx = blk * 1024u + lid;
        norm_T[ulong(b0_idx + 0u * 128u) * S + t] = half((c0 + c4) * 0.03125f);
        norm_T[ulong(b0_idx + 1u * 128u) * S + t] = half((c1 + c5) * 0.03125f);
        norm_T[ulong(b0_idx + 2u * 128u) * S + t] = half((c2 + c6) * 0.03125f);
        norm_T[ulong(b0_idx + 3u * 128u) * S + t] = half((c3 + c7) * 0.03125f);
        norm_T[ulong(b0_idx + 4u * 128u) * S + t] = half((c0 - c4) * 0.03125f);
        norm_T[ulong(b0_idx + 5u * 128u) * S + t] = half((c1 - c5) * 0.03125f);
        norm_T[ulong(b0_idx + 6u * 128u) * S + t] = half((c2 - c6) * 0.03125f);
        norm_T[ulong(b0_idx + 7u * 128u) * S + t] = half((c3 - c7) * 0.03125f);
    }
}

// ----------------------------------------------------------------------------
// Full Attention Prefill Kernels (16 of 64 layers)
// ----------------------------------------------------------------------------

// Prefill Attn Q (12288) + K (1024) + V (1024) fused 128x32 Swizzled MMA!
// Dispatch: (nt32, 112) TGs x 128 threads -> writes EPH_WORK[B, 14336] bfloat.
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
    uint  t0 = tgid.x * 32u;
    uint  ry = tgid.y;
    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const half *norm_T     = (device const half *)(eph + off_norm_t);
    device bfloat     *work_bf    = (device bfloat *)(eph + off_work);
    threadgroup half sb_T2[2 * 64 * PRE_SBT_STRIDE];

    LayerDesc ld = ctrl->layers[*il_ptr];
    if (ry < 96u) {
        run_eph_mm_128x32(gguf_base + off_bytes(ld.op0_off32), ctrl->weight_type, ry * 128u, D_QG, 40u, norm_T, S, work_bf, 0u, 14336u, t0, B, sb_T2, tiitg, sgitg, lane);
    } else if (ry < 104u) {
        run_eph_mm_128x32(gguf_base + off_bytes(ld.op1_off32), ctrl->weight_type, (ry - 96u) * 128u, D_KV, 40u, norm_T, S, work_bf, D_QG, 14336u, t0, B, sb_T2, tiitg, sgitg, lane);
    } else if (ry < 112u) {
        run_eph_mm_128x32(gguf_base + off_bytes(ld.op2_off32), ctrl->weight_type, (ry - 104u) * 128u, D_KV, 40u, norm_T, S, work_bf, D_QG + D_KV, 14336u, t0, B, sb_T2, tiitg, sgitg, lane);
    }
}

// Prefill Q/K RMSNorm + Partial NeoX RoPE + FP16 KV-Cache Write!
// Dispatch: (28, B) TGs? Or (B, 1) TGs x 256 thr? Better: (7, B) TGs x 128 threads (4 heads per TG -> 28 heads/token!).
kernel void k_eph_attn_qknorm_rope(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device half            *kv_cache  [[buffer(2)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint2  tgid  [[threadgroup_position_in_grid]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    uint  t = tgid.y;
    if (t >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    LayerDesc ld = ctrl->layers[*il_ptr];
    device bfloat *t_base = (device bfloat *)(eph + off_work) + ulong(t) * 14336ul;
    const uint pos = ch->base_pos + t;
    const uint hd_idx = tgid.x * 4u + uint(sg_id); // 0..27

    if (hd_idx < N_HEAD) {
        device bfloat *qh = t_base + hd_idx * 512u;
        device const float *qnw = (device const float *)(gguf_base + off_bytes(ld.op4_off32));
        float v[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            float x = float(qh[uint(lane) + k * 32u]);
            v[k] = x; sq += x * x;
        }
        float inv = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + ctrl->rms_eps);
        float x0 = v[0] * inv * qnw[lane], x1 = v[1] * inv * qnw[uint(lane) + 32u];
        float ang = float(pos) * ctrl->inv_freq[lane];
        float c = precise::cos(ang), s = precise::sin(ang);
        qh[lane]               = bfloat((x0 * c - x1 * s) * 0.0625f);
        qh[uint(lane) + 32u]   = bfloat((x0 * s + x1 * c) * 0.0625f);
        #pragma clang loop unroll(full)
        for (uint k = 2u; k < 8u; ++k) {
            uint idx = uint(lane) + k * 32u;
            qh[idx] = bfloat(v[k] * inv * qnw[idx] * 0.0625f);
        }
    } else if (hd_idx < N_HEAD + N_HEAD_KV) {
        uint hk = hd_idx - N_HEAD;
        ulong layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
        device half *k_dst = kv_cache + (ulong(ld.state_idx) * 2ul + 0ul) * layer_stride + ulong(pos) * ulong(D_KV) + hk * 256u;
        device half *v_dst = kv_cache + (ulong(ld.state_idx) * 2ul + 1ul) * layer_stride + ulong(pos) * ulong(D_KV) + hk * 256u;

        device const bfloat *kh = t_base + D_QG + hk * 256u;
        device const bfloat *vh = t_base + D_QG + D_KV + hk * 256u;
        device const float *knw = (device const float *)(gguf_base + off_bytes(ld.op5_off32));

        float v[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            uint idx = uint(lane) + k * 32u;
            float x = float(kh[idx]);
            v[k] = x; sq += x * x;
            v_dst[idx] = half(float(vh[idx]));
        }
        float inv = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + ctrl->rms_eps);
        float x0 = v[0] * inv * knw[lane], x1 = v[1] * inv * knw[uint(lane) + 32u];
        float ang = float(pos) * ctrl->inv_freq[lane];
        float c = precise::cos(ang), s = precise::sin(ang);
        k_dst[lane]             = half(x0 * c - x1 * s);
        k_dst[uint(lane) + 32u] = half(x0 * s + x1 * c);
        #pragma clang loop unroll(full)
        for (uint k = 2u; k < 8u; ++k) {
            uint idx = uint(lane) + k * 32u;
            k_dst[idx] = half(v[k] * inv * knw[idx]);
        }
    }
}

// 2-Token Cooperative 6:1 GQA Tensor-Core FlashAttention-2 (head_dim = 256) + Output Sigmoid Gate!
// 2 tokens x 6 Q heads = 12 query rows (padded to 16 = two 8x8 MMA tiles, 20.2 KiB SRAM -> 2x occupancy!).
// Writes gated output to EPH_GDN_OUT[B, 6144] f32 -> followed by 1-barrier FWHT-1024 to EPH_NORM_T!
// Dispatch: (ceil(B/2) * 4) TGs x 128 threads.
kernel void k_eph_attn_causal(
    device uchar           *scratch  [[buffer(1)]],
    device const half      *kv_cache [[buffer(2)]],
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
    uint  kv_h  = tgid & 3u;           // 0..3
    uint  t_grp = (tgid >> 2u) * 2u;   // 2 tokens/TG
    if (t_grp >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device const bfloat *work_bf  = (device const bfloat *)(eph + off_work);
    device float        *attn_out = (device float *)(eph + off_gdn_out);

    LayerDesc ld = ctrl->layers[*il_ptr];
    const uint base_pos = ch->base_pos;

    ulong layer_stride = ulong(ctrl->max_seq) * ulong(D_KV);
    device const half *k_cache = kv_cache + (ulong(ld.state_idx) * 2ul + 0ul) * layer_stride;
    device const half *v_cache = kv_cache + (ulong(ld.state_idx) * 2ul + 1ul) * layer_stride;

    constexpr uint KV_STRIDE = 136u;
    constexpr uint Q_STRIDE  = 264u;
    threadgroup half  s_q[16 * Q_STRIDE];   // 8,448 B
    threadgroup half  s_kv[32 * KV_STRIDE]; // 8,704 B
    threadgroup float s_sc[16 * 32];        // 2,048 B
    threadgroup half  s_p[16 * 32];         // 1,024 B (Total = 20.2 KiB!)
    threadgroup float s_m[16];
    threadgroup float s_l[16];
    threadgroup float s_alpha[16];

    if (tiitg < 16u) {
        s_m[tiitg] = -1e30f;
        s_l[tiitg] = 0.0f;
        s_alpha[tiitg] = 0.0f;
    }

    // Load 12 query rows (rows 0..5 = token t_grp+0 heads 0..5; rows 6..11 = token t_grp+1 heads 0..5; 12..15 = 0)
    {
        const uint q_r = uint(tiitg) >> 3u;      // 0..15
        const uint q_d = (uint(tiitg) & 7u) * 16u;
        const bool active_row = (q_r < 12u);
        const uint qt_l = t_grp + (q_r >= 6u ? 1u : 0u);
        const uint qh_l = kv_h * 6u + (q_r >= 6u ? (q_r - 6u) : q_r);
        #pragma clang loop unroll(full)
        for (uint ch_d = 0u; ch_d < 2u; ++ch_d) {
            uint d_off = ch_d * 128u;
            threadgroup half *qd = s_q + q_r * Q_STRIDE + d_off + q_d;
            if (active_row && qt_l < B) {
                device const bfloat *qp = work_bf + ulong(qt_l) * 14336ul + qh_l * 512u + d_off + q_d;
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
        mo0[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        mo1[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint r_in_8   = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair    = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint col_base = uint(sg_id) * 32u + qpair * 2u;
    const uint p_last   = base_pos + min(t_grp + 1u, B - 1u);
    const uint ld_k     = uint(tiitg) >> 2u;
    const uint ld_d     = (uint(tiitg) & 3u) * 32u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kp0 = 0u; kp0 <= p_last; kp0 += 32u) {
        uint kp_cur = kp0 + ld_k;
        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma clang loop unroll(full)
        for (uint ch_d = 0u; ch_d < 2u; ++ch_d) {
            uint d_off = ch_d * 128u;
            threadgroup half *kd = s_kv + ld_k * KV_STRIDE + ld_d;
            if (kp_cur <= p_last) {
                device const half *kp_ptr = k_cache + ulong(kp_cur) * ulong(D_KV) + kv_h * 256u + d_off + ld_d;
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
                simdgroup_load(mq0, s_q  + 0u * Q_STRIDE + d_off + ik * 8u, Q_STRIDE, ulong2(0, 0), false);
                simdgroup_load(mq1, s_q  + 8u * Q_STRIDE + d_off + ik * 8u, Q_STRIDE, ulong2(0, 0), false);
                simdgroup_load(mk,  s_kv + (uint(sg_id) * 8u) * KV_STRIDE + ik * 8u, KV_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ms0, mq0, mk, ms0);
                simdgroup_multiply_accumulate(ms1, mq1, mk, ms1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(ms0, s_sc + 0u * 32u + uint(sg_id) * 8u, 32u, ulong2(0, 0), false);
        simdgroup_store(ms1, s_sc + 8u * 32u + uint(sg_id) * 8u, 32u, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r4 = 0u; r4 < 4u; ++r4) {
            uint qr = uint(sg_id) * 4u + r4;
            uint qt = t_grp + (qr >= 6u ? 1u : 0u);
            uint q_pos = base_pos + qt;
            uint kp_lane = kp0 + uint(lane);
            bool valid = (qr < 12u) && (qt < B) && (kp_lane <= q_pos);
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
                device const half *vp_ptr = v_cache + ulong(kp_cur) * ulong(D_KV) + kv_h * 256u + d_off + ld_d;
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
                simdgroup_load(mp0, s_p + 0u * 32u + ik * 8u, 32u, ulong2(0, 0), false);
                simdgroup_load(mp1, s_p + 8u * 32u + ik * 8u, 32u, ulong2(0, 0), false);
                simdgroup_load(mv0, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u +  0u, KV_STRIDE, ulong2(0, 0), false);
                simdgroup_load(mv1, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u +  8u, KV_STRIDE, ulong2(0, 0), false);
                simdgroup_load(mv2, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 16u, KV_STRIDE, ulong2(0, 0), false);
                simdgroup_load(mv3, s_kv + (ik * 8u) * KV_STRIDE + uint(sg_id) * 32u + 24u, KV_STRIDE, ulong2(0, 0), false);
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

    // Write sigmoid-gated attention output into EPH_GDN_OUT[B, 6144]
    #define WRITE_GQA_ROW(QR, MO) { \
        if ((QR) < 12u) { \
            uint qt = t_grp + ((QR) >= 6u ? 1u : 0u); \
            if (qt < B) { \
                uint qh = kv_h * 6u + ((QR) >= 6u ? ((QR) - 6u) : (QR)); \
                float lr = s_l[QR]; \
                float inv = (lr > 0.0f) ? (1.0f / lr) : 0.0f; \
                device const bfloat *gate_base = work_bf + ulong(qt) * 14336ul + qh * 512u + 256u; \
                device float *dst_row = attn_out + ulong(qt) * ulong(D_Q_OUT) + qh * 256u; \
                for (uint ch_d = 0u; ch_d < 2u; ++ch_d) { \
                    uint d0 = ch_d * 128u + col_base; \
                    for (uint d = 0u; d < 4u; ++d) { \
                        auto eo = (MO)[ch_d * 4u + d].thread_elements(); \
                        uint di = d0 + d * 8u; \
                        float g0 = float(gate_base[di + 0u]); \
                        float g1 = float(gate_base[di + 1u]); \
                        dst_row[di + 0u] = (eo[0] * inv) / (1.0f + fast::exp(-g0)); \
                        dst_row[di + 1u] = (eo[1] * inv) / (1.0f + fast::exp(-g1)); \
                    } \
                } \
            } \
        } \
    }
    WRITE_GQA_ROW(r_in_8, mo0)
    WRITE_GQA_ROW(8u + r_in_8, mo1)
    #undef WRITE_GQA_ROW
}

// Prefill D_6144 + 1-Barrier FWHT-1024 on EPH_GDN_OUT[B, 6144] -> transposed EPH_NORM_T[6144, S]!
// Dispatch: (6, B) TGs x 128 threads.
kernel void k_eph_fwht_6144_T(
    device uchar           *scratch [[buffer(1)]],
    device const ChunkCtrl *ch      [[buffer(5)]],
    device uchar           *eph     [[buffer(6)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  lid2 [[thread_position_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint lid = lid2.x;
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    uint  t = tgid.y;
    if (t >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    uint blk = tgid.x;
    uint g0 = blk * 1024u + lid * 8u;
    device const float *src = (device const float *)(eph + off_gdn_out) + ulong(t) * ulong(D_Q_OUT) + g0;
    device half *norm_T     = (device half *)(eph + off_norm_t);

    float4 lo = (*(device const float4 *)(src + 0u)) * sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_6144_off + g0 + 0u);
    float4 hi = (*(device const float4 *)(src + 4u)) * sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_6144_off + g0 + 4u);

    threadgroup float smem[1024];
    float2 o0, o1, o2, o3;
    fwht1024_finish_128t(lo, hi, lid, lane, smem, o0, o1, o2, o3);
    uint j = lid * 2u;
    uint b0 = blk * 1024u;
    norm_T[ulong(b0 +   0u + j + 0u) * S + t] = half(o0.x); norm_T[ulong(b0 +   0u + j + 1u) * S + t] = half(o0.y);
    norm_T[ulong(b0 + 256u + j + 0u) * S + t] = half(o1.x); norm_T[ulong(b0 + 256u + j + 1u) * S + t] = half(o1.y);
    norm_T[ulong(b0 + 512u + j + 0u) * S + t] = half(o2.x); norm_T[ulong(b0 + 512u + j + 1u) * S + t] = half(o2.y);
    norm_T[ulong(b0 + 768u + j + 0u) * S + t] = half(o3.x); norm_T[ulong(b0 + 768u + j + 1u) * S + t] = half(o3.y);
}

// ----------------------------------------------------------------------------
// Shared Output Projection & FFN Prefill Kernels
// ----------------------------------------------------------------------------

// Prefill ssm_out / attn_output (6144 -> 5120): Dispatch (nt32, 40) TGs x 128 thr -> EPH_WORK[B, 5120] bfloat
kernel void k_eph_proj_out_mm(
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
    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    LayerDesc ld = ctrl->layers[*il_ptr];
    uint w_off32 = (ld.kind == LAYER_GDN) ? ld.op8_off32 : ld.op3_off32;
    threadgroup half sb_T2[2 * 64 * PRE_SBT_STRIDE];

    run_eph_mm_128x32(
        gguf_base + off_bytes(w_off32), ctrl->weight_type,
        tgid.y * 128u, D_MODEL, 48u,
        (device const half *)(eph + off_norm_t), S,
        (device bfloat *)(eph + off_work), 0u, D_MODEL,
        tgid.x * 32u, B, sb_T2, tiitg, sgitg, lane
    );
}

// Fused Prefill Residual Add + RMSNorm + (optional x_norm) + D_5120 + 5x FWHT-1024 -> norm_T[5120, S] (or OFF_LM_SXH)!
// Dispatch: B TGs x 640 threads.
template <uint MODE>
inline void run_eph_res_rmsnorm_fwht_T(
    device const uchar     *gguf_base,
    device uchar           *scratch,
    uint   il,
    device const ChunkCtrl *ch,
    device uchar           *eph,
    threadgroup float      *smem,
    threadgroup float      *red,
    uint   tgid,
    uint   lid,
    ushort sg_id,
    ushort lane
) {
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    if (tgid >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    device bfloat       *res_io   = (device bfloat *)(eph + off_res)  + ulong(tgid) * ulong(D_MODEL);
    device const bfloat *delta_in = (device const bfloat *)(eph + off_work) + ulong(tgid) * ulong(D_MODEL);
    device half         *xnorm_o  = (device half   *)(eph + off_xnorm) + ulong(tgid) * ulong(D_MODEL);
    device half         *norm_T   = (device half   *)(eph + off_norm_t);

    const uint blk    = lid >> 7u;
    const uint lid128 = lid & 127u;
    threadgroup float *bsmem = smem + blk * 1024u;

    uint base = lid * 8u;
    float4 r0 = float4(*(device const bfloat4 *)(res_io + base + 0u)) + float4(*(device const bfloat4 *)(delta_in + base + 0u));
    float4 r1 = float4(*(device const bfloat4 *)(res_io + base + 4u)) + float4(*(device const bfloat4 *)(delta_in + base + 4u));
    *(device bfloat4 *)(res_io + base + 0u) = bfloat4(r0);
    *(device bfloat4 *)(res_io + base + 4u) = bfloat4(r1);

    // On final layer (il == 63, MODE == 1), skip non-last tokens if not needed!
    if (MODE == 1u && il + 1u == N_LAYERS) {
        if (ch->sample_last == 0u || tgid != B - 1u) return;
    }

    float sq = simd_sum(dot(r0, r0) + dot(r1, r1));
    if (lane == 0u) red[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float s = simd_sum((uint(lane) < 20u) ? red[lane] : 0.0f);
        if (lane == 0u) red[0] = rsqrt(s * (1.0f / float(D_MODEL)) + ctrl->rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = red[0];

    uint nw_off32;
    bool write_xnorm = false;
    bool is_final = false;
    if (MODE == 0u) {
        nw_off32 = ctrl->layers[il].post_attn_norm_off32;
    } else if (il + 1u < N_LAYERS) {
        nw_off32 = ctrl->layers[il + 1u].attn_norm_off32;
        write_xnorm = (ctrl->layers[il + 1u].kind == LAYER_GDN);
    } else {
        nw_off32 = ctrl->output_norm_off32;
        is_final = true;
    }

    device const float *nw = (device const float *)(gguf_base + off_bytes(nw_off32));
    float4 xn0 = r0 * inv * (*(device const float4 *)(nw + base + 0u));
    float4 xn1 = r1 * inv * (*(device const float4 *)(nw + base + 4u));
    if (write_xnorm) {
        *(device half4 *)(xnorm_o + base + 0u) = half4(xn0);
        *(device half4 *)(xnorm_o + base + 4u) = half4(xn1);
    }

    xn0 *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_5120_off + base + 0u);
    xn1 *= sign_bit_f32x4(ctrl->signs_bits, ctrl->sign_5120_off + base + 4u);

    float2 o0, o1, o2, o3;
    fwht1024_finish_128t(xn0, xn1, lid128, lane, bsmem, o0, o1, o2, o3);
    uint j = lid128 * 2u;
    uint b0 = blk * 1024u;
    if (is_final) {
        device half *dst = (device half *)(scratch + OFF_LM_SXH);
        *(device half2 *)(dst + b0 +   0u + j) = half2(o0);
        *(device half2 *)(dst + b0 + 256u + j) = half2(o1);
        *(device half2 *)(dst + b0 + 512u + j) = half2(o2);
        *(device half2 *)(dst + b0 + 768u + j) = half2(o3);
    } else {
        norm_T[ulong(b0 +   0u + j + 0u) * S + tgid] = half(o0.x); norm_T[ulong(b0 +   0u + j + 1u) * S + tgid] = half(o0.y);
        norm_T[ulong(b0 + 256u + j + 0u) * S + tgid] = half(o1.x); norm_T[ulong(b0 + 256u + j + 1u) * S + tgid] = half(o1.y);
        norm_T[ulong(b0 + 512u + j + 0u) * S + tgid] = half(o2.x); norm_T[ulong(b0 + 512u + j + 1u) * S + tgid] = half(o2.y);
        norm_T[ulong(b0 + 768u + j + 0u) * S + tgid] = half(o3.x); norm_T[ulong(b0 + 768u + j + 1u) * S + tgid] = half(o3.y);
    }
}

kernel void k_eph_post_attn_prenorm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[5 * 1024];
    threadgroup float red[20];
    run_eph_res_rmsnorm_fwht_T<0u>(gguf_base, scratch, *il_ptr, ch, eph, smem, red, tgid, lid, sg_id, lane);
}

kernel void k_eph_post_ffn_prenorm(
    device const uchar     *gguf_base [[buffer(0)]],
    device uchar           *scratch   [[buffer(1)]],
    device const uint      *il_ptr    [[buffer(4)]],
    device const ChunkCtrl *ch        [[buffer(5)]],
    device uchar           *eph       [[buffer(6)]],
    uint   tgid  [[threadgroup_position_in_grid]],
    uint   lid   [[thread_position_in_threadgroup]],
    ushort sg_id [[simdgroup_index_in_threadgroup]],
    ushort lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[5 * 1024];
    threadgroup float red[20];
    run_eph_res_rmsnorm_fwht_T<1u>(gguf_base, scratch, *il_ptr, ch, eph, smem, red, tgid, lid, sg_id, lane);
}

// Fused Prefill SwiGLU (ffn_gate + ffn_up + silu(g)*u * sign_17408) 64x32 4-Strip Swizzled MMA!
// 64 rows x 32 tokens per TG (4 SGs x 16 rows/SG = 2 gate + 2 up = 4 strips -> 1:4 simdgroup_load:MMA!),
// double-buffered sb_T2 (1 barrier/step!), L2-swizzled `(nt32, 272)` grid!
template <uint NT>
inline void run_eph_pq2_swiglu_64x32_nt(
    device const BlockPQ2_0 *w_gate,
    device const BlockPQ2_0 *w_up,
    device const uint       *signs_bits,
    uint sign_off,
    device const half *norm_T,
    device bfloat     *dst_bf,
    uint r0,
    uint t0,
    uint B,
    ulong S,
    threadgroup half *sb_T2,
    ushort tiitg,
    ushort sgitg,
    ushort lane
) {
    const uint r_warp = r0 + uint(sgitg) * 16u;
    const uint r_in_8 = ((uint(lane) >> 1u) & 3u) | ((uint(lane) >> 4u) << 2u);
    const uint qpair  = (uint(lane) & 1u) | (((uint(lane) >> 3u) & 1u) << 1u);
    const uint sh     = qpair * 4u;
    const uint row0   = r_warp + 0u + r_in_8;
    const uint row1   = r_warp + 8u + r_in_8;

    device const BlockPQ2_0 *wg0 = w_gate + ulong(row0) * 40ul;
    device const BlockPQ2_0 *wg1 = w_gate + ulong(row1) * 40ul;
    device const BlockPQ2_0 *wu0 = w_up   + ulong(row0) * 40ul;
    device const BlockPQ2_0 *wu1 = w_up   + ulong(row1) * 40ul;

    simdgroup_float8x8 g0[NT], g1[NT], u0[NT], u1[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        g0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        g1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        u0[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        u1[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_k   = uint(tiitg) >> 1u;
    const uint ld_c16 = (uint(tiitg) & 1u) * 16u;
    const uint SBT_PLANE = 64u * PRE_SBT_STRIDE;
    const bool full32 = (t0 + 32u <= B && NT == 4u);

    // Preload step 0 into plane 0
    {
        device const half *sp = norm_T + ulong(ld_k) * S + t0 + ld_c16;
        threadgroup half  *st = sb_T2 + ld_k * PRE_SBT_STRIDE + ld_c16;
        if (full32) {
            *(threadgroup half4 *)(st +  0u) = *(device const half4 *)(sp +  0u);
            *(threadgroup half4 *)(st +  4u) = *(device const half4 *)(sp +  4u);
            *(threadgroup half4 *)(st +  8u) = *(device const half4 *)(sp +  8u);
            *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
        } else {
            uint max_c = NT * 8u;
            for (uint j = 0u; j < 16u; ++j) {
                uint c = ld_c16 + j;
                st[j] = (c < max_c && t0 + c < B) ? sp[j] : 0.0h;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < 80u; ++step) {
        uint cur = step & 1u;
        uint nxt = cur ^ 1u;
        uint ib  = step >> 1u;
        uint hb  = step & 1u;

        if (step + 1u < 80u) {
            uint k_next = (step + 1u) * 64u;
            device const half *sp = norm_T + ulong(k_next + ld_k) * S + t0 + ld_c16;
            threadgroup half  *st = sb_T2 + nxt * SBT_PLANE + ld_k * PRE_SBT_STRIDE + ld_c16;
            if (full32) {
                *(threadgroup half4 *)(st +  0u) = *(device const half4 *)(sp +  0u);
                *(threadgroup half4 *)(st +  4u) = *(device const half4 *)(sp +  4u);
                *(threadgroup half4 *)(st +  8u) = *(device const half4 *)(sp +  8u);
                *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
            } else {
                uint max_c = NT * 8u;
                for (uint j = 0u; j < 16u; ++j) {
                    uint c = ld_c16 + j;
                    st[j] = (c < max_c && t0 + c < B) ? sp[j] : 0.0h;
                }
            }
        }

        half2 vdg0(wg0[ib].d), vdg1(wg1[ib].d), vdu0(wu0[ib].d), vdu1(wu1[ib].d);
        half2 mbg0(-vdg0), mbg1(-vdg1), mbu0(-vdu0), mbu1(-vdu1);
        threadgroup const half *sb_cur = sb_T2 + cur * SBT_PLANE;

        #pragma clang loop unroll(full)
        for (uint q32 = 0u; q32 < 2u; ++q32) {
            uint q_idx = hb * 8u + q32 * 4u;
            uint k_off = q32 * 32u;
            ushort4 qwg0 = *(device const packed_ushort4 *)(&wg0[ib].qs[q_idx]);
            ushort4 qwu0 = *(device const packed_ushort4 *)(&wu0[ib].qs[q_idx]);
            ushort4 qwg1 = *(device const packed_ushort4 *)(&wg1[ib].qs[q_idx]);
            ushort4 qwu1 = *(device const packed_ushort4 *)(&wu1[ib].qs[q_idx]);

            #pragma clang loop unroll(full)
            for (uint k8 = 0u; k8 < 4u; ++k8) {
                simdgroup_half8x8 xk[NT];
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < NT; ++t) {
                    simdgroup_load(xk[t], sb_cur + (k_off + k8 * 8u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                }
                uint bg0 = uint(qwg0[k8]) >> sh, bu0 = uint(qwu0[k8]) >> sh;
                uint bg1 = uint(qwg1[k8]) >> sh, bu1 = uint(qwu1[k8]) >> sh;
                simdgroup_half8x8 mwg0, mwu0, mwg1, mwu1;
                set_mw_h2(mwg0, fma(half2(ushort2(bg0 & 3u, (bg0 >> 2u) & 3u)), vdg0, mbg0));
                set_mw_h2(mwu0, fma(half2(ushort2(bu0 & 3u, (bu0 >> 2u) & 3u)), vdu0, mbu0));
                set_mw_h2(mwg1, fma(half2(ushort2(bg1 & 3u, (bg1 >> 2u) & 3u)), vdg1, mbg1));
                set_mw_h2(mwu1, fma(half2(ushort2(bu1 & 3u, (bu1 >> 2u) & 3u)), vdu1, mbu1));
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < NT; ++t) {
                    simdgroup_multiply_accumulate(g0[t], mwg0, xk[t], g0[t]);
                    simdgroup_multiply_accumulate(u0[t], mwu0, xk[t], u0[t]);
                    simdgroup_multiply_accumulate(g1[t], mwg1, xk[t], g1[t]);
                    simdgroup_multiply_accumulate(u1[t], mwu1, xk[t], u1[t]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sgn0 = sign_bit_f32(signs_bits, sign_off + row0);
    const float sgn1 = sign_bit_f32(signs_bits, sign_off + row1);
    const uint c0 = qpair * 2u;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        uint tok0 = t0 + t * 8u + c0;
        auto eg0 = g0[t].thread_elements(), eu0 = u0[t].thread_elements();
        auto eg1 = g1[t].thread_elements(), eu1 = u1[t].thread_elements();
        if (tok0 + 0u < B) {
            device bfloat *d = dst_bf + ulong(tok0 + 0u) * ulong(D_FFN);
            d[row0] = bfloat(silu(eg0[0]) * eu0[0] * sgn0);
            d[row1] = bfloat(silu(eg1[0]) * eu1[0] * sgn1);
        }
        if (tok0 + 1u < B) {
            device bfloat *d = dst_bf + ulong(tok0 + 1u) * ulong(D_FFN);
            d[row0] = bfloat(silu(eg0[1]) * eu0[1] * sgn0);
            d[row1] = bfloat(silu(eg1[1]) * eu1[1] * sgn1);
        }
    }
}

template <uint NT>
inline void run_eph_gen_swiglu_nt(
    device const uchar *w_gate,
    device const uchar *w_up,
    uint wtype,
    device const uint *signs_bits,
    uint sign_off,
    device const half *norm_T,
    device bfloat     *dst_bf,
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
    const uint sh     = qpair * 4u;
    const uint row    = r_warp + r_in_8;

    simdgroup_float8x8 g[NT], u[NT];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        g[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        u[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_k   = uint(tiitg) >> 1u;
    const uint ld_c16 = (uint(tiitg) & 1u) * 16u;

    for (uint ib = 0u; ib < 40u; ++ib) {
        #pragma clang loop unroll(full)
        for (uint half_blk = 0u; half_blk < 2u; ++half_blk) {
            uint k_base = ib * 128u + half_blk * 64u;
            device const half *sp = norm_T + ulong(k_base + ld_k) * S + t0 + ld_c16;
            threadgroup half  *st = sb_T + ld_k * PRE_SBT_STRIDE + ld_c16;
            if (t0 + 32u <= B && NT == 4u) {
                *(threadgroup half4 *)(st +  0u) = *(device const half4 *)(sp +  0u);
                *(threadgroup half4 *)(st +  4u) = *(device const half4 *)(sp +  4u);
                *(threadgroup half4 *)(st +  8u) = *(device const half4 *)(sp +  8u);
                *(threadgroup half4 *)(st + 12u) = *(device const half4 *)(sp + 12u);
            } else {
                uint max_c = NT * 8u;
                for (uint j = 0u; j < 16u; ++j) {
                    uint c = ld_c16 + j;
                    st[j] = (c < max_c && t0 + c < B) ? sp[j] : 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (wtype == WTYPE_Q2_0) {
                uint b64 = ib * 2u + half_blk;
                device const BlockQ2_0 &bkg = ((device const BlockQ2_0 *)w_gate)[ulong(row) * 80ul + b64];
                device const BlockQ2_0 &bku = ((device const BlockQ2_0 *)w_up)[ulong(row) * 80ul + b64];
                half2 vdg(bkg.d), mbg(-bkg.d), vdu(bku.d), mbu(-bku.d);
                for (uint q32 = 0u; q32 < 2u; ++q32) {
                    uint k_off = q32 * 32u;
                    simdgroup_half8x8 mwg0, mwg1, mwg2, mwg3, mwu0, mwu1, mwu2, mwu3;
                    unpack_q2_32k(*(device const packed_ushort4 *)(&bkg.qs[q32 * 4u]), vdg, mbg, sh, mwg0, mwg1, mwg2, mwg3);
                    unpack_q2_32k(*(device const packed_ushort4 *)(&bku.qs[q32 * 4u]), vdu, mbu, sh, mwu0, mwu1, mwu2, mwu3);
                    for (uint t = 0u; t < NT; ++t) {
                        simdgroup_half8x8 x0, x1, x2, x3;
                        simdgroup_load(x0, sb_T + (k_off +  0u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                        simdgroup_load(x1, sb_T + (k_off +  8u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                        simdgroup_load(x2, sb_T + (k_off + 16u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                        simdgroup_load(x3, sb_T + (k_off + 24u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(g[t], mwg0, x0, g[t]);
                        simdgroup_multiply_accumulate(g[t], mwg1, x1, g[t]);
                        simdgroup_multiply_accumulate(g[t], mwg2, x2, g[t]);
                        simdgroup_multiply_accumulate(g[t], mwg3, x3, g[t]);
                        simdgroup_multiply_accumulate(u[t], mwu0, x0, u[t]);
                        simdgroup_multiply_accumulate(u[t], mwu1, x1, u[t]);
                        simdgroup_multiply_accumulate(u[t], mwu2, x2, u[t]);
                        simdgroup_multiply_accumulate(u[t], mwu3, x3, u[t]);
                    }
                }
            } else {
                device const BlockPTQ1_0 &bkg = ((device const BlockPTQ1_0 *)w_gate)[ulong(row) * 40ul + ib];
                device const BlockPTQ1_0 &bku = ((device const BlockPTQ1_0 *)w_up)[ulong(row) * 40ul + ib];
                for (uint s8 = 0u; s8 < 8u; ++s8) {
                    uint k_in = half_blk * 64u + s8 * 8u;
                    simdgroup_half8x8 mwg = unpack_ptq1_8k(bkg, k_in, qpair);
                    simdgroup_half8x8 mwu = unpack_ptq1_8k(bku, k_in, qpair);
                    for (uint t = 0u; t < NT; ++t) {
                        simdgroup_half8x8 x;
                        simdgroup_load(x, sb_T + (s8 * 8u) * PRE_SBT_STRIDE + t * 8u, PRE_SBT_STRIDE, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(g[t], mwg, x, g[t]);
                        simdgroup_multiply_accumulate(u[t], mwu, x, u[t]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float sgn = sign_bit_f32(signs_bits, sign_off + row);
    const uint c0 = qpair * 2u;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < NT; ++t) {
        uint tok0 = t0 + t * 8u + c0;
        auto eg = g[t].thread_elements(), eu = u[t].thread_elements();
        if (tok0 + 0u < B) dst_bf[ulong(tok0 + 0u) * ulong(D_FFN) + row] = bfloat(silu(eg[0]) * eu[0] * sgn);
        if (tok0 + 1u < B) dst_bf[ulong(tok0 + 1u) * ulong(D_FFN) + row] = bfloat(silu(eg[1]) * eu[1] * sgn);
    }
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
    uint  t0 = tgid.x * 32u;
    uint  r0 = tgid.y * 64u;
    if (r0 >= D_FFN || t0 >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    LayerDesc ld = ctrl->layers[*il_ptr];
    device const uchar *wg = gguf_base + off_bytes(ld.ffn_gate_off32);
    device const uchar *wu = gguf_base + off_bytes(ld.ffn_up_off32);
    device const half  *norm_T = (device const half *)(eph + off_norm_t);
    device bfloat      *dst_bf = (device bfloat *)(eph + off_work);
    threadgroup half sb_T2[2 * 64 * PRE_SBT_STRIDE];

    uint rem = B - t0;
    if (ctrl->weight_type == WTYPE_PQ2_0) {
        if (rem <= 8u)       run_eph_pq2_swiglu_64x32_nt<1u>((device const BlockPQ2_0 *)wg, (device const BlockPQ2_0 *)wu, ctrl->signs_bits, ctrl->sign_17408_off, norm_T, dst_bf, r0, t0, B, S, sb_T2, tiitg, sgitg, lane);
        else if (rem <= 16u) run_eph_pq2_swiglu_64x32_nt<2u>((device const BlockPQ2_0 *)wg, (device const BlockPQ2_0 *)wu, ctrl->signs_bits, ctrl->sign_17408_off, norm_T, dst_bf, r0, t0, B, S, sb_T2, tiitg, sgitg, lane);
        else if (rem <= 24u) run_eph_pq2_swiglu_64x32_nt<3u>((device const BlockPQ2_0 *)wg, (device const BlockPQ2_0 *)wu, ctrl->signs_bits, ctrl->sign_17408_off, norm_T, dst_bf, r0, t0, B, S, sb_T2, tiitg, sgitg, lane);
        else                 run_eph_pq2_swiglu_64x32_nt<4u>((device const BlockPQ2_0 *)wg, (device const BlockPQ2_0 *)wu, ctrl->signs_bits, ctrl->sign_17408_off, norm_T, dst_bf, r0, t0, B, S, sb_T2, tiitg, sgitg, lane);
    } else {
        for (uint sub_r = 0u; sub_r < 64u; sub_r += 32u) {
            if (rem <= 8u)       run_eph_gen_swiglu_nt<1u>(wg, wu, ctrl->weight_type, ctrl->signs_bits, ctrl->sign_17408_off, norm_T, dst_bf, r0 + sub_r, t0, B, S, sb_T2, tiitg, sgitg, lane);
            else if (rem <= 16u) run_eph_gen_swiglu_nt<2u>(wg, wu, ctrl->weight_type, ctrl->signs_bits, ctrl->sign_17408_off, norm_T, dst_bf, r0 + sub_r, t0, B, S, sb_T2, tiitg, sgitg, lane);
            else if (rem <= 24u) run_eph_gen_swiglu_nt<3u>(wg, wu, ctrl->weight_type, ctrl->signs_bits, ctrl->sign_17408_off, norm_T, dst_bf, r0 + sub_r, t0, B, S, sb_T2, tiitg, sgitg, lane);
            else                 run_eph_gen_swiglu_nt<4u>(wg, wu, ctrl->weight_type, ctrl->signs_bits, ctrl->sign_17408_off, norm_T, dst_bf, r0 + sub_r, t0, B, S, sb_T2, tiitg, sgitg, lane);
        }
    }
}

// Prefill 1-Barrier FWHT-1024 on EPH_WORK[B, 17408] bfloat -> transposed EPH_NORM_T[17408, S] half!
// Dispatch: (17, B) TGs x 128 threads.
kernel void k_eph_fwht_17408_T(
    device const ChunkCtrl *ch  [[buffer(5)]],
    device uchar           *eph [[buffer(6)]],
    uint2  tgid [[threadgroup_position_in_grid]],
    uint2  lid2 [[thread_position_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint lid = lid2.x;
    uint  B = ch->batch_len;
    ulong S = ulong(ch->eph_info & 0xFFFFu);
    uint  t = tgid.y;
    if (t >= B) return;

    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    uint blk = tgid.x;
    uint g0  = blk * 1024u + lid * 8u;
    device const bfloat *src = (device const bfloat *)(eph + off_work) + ulong(t) * ulong(D_FFN) + g0;
    device half *norm_T      = (device half *)(eph + off_norm_t);

    float4 lo = float4(*(device const bfloat4 *)(src + 0u));
    float4 hi = float4(*(device const bfloat4 *)(src + 4u));

    threadgroup float smem[1024];
    float2 o0, o1, o2, o3;
    fwht1024_finish_128t(lo, hi, lid, lane, smem, o0, o1, o2, o3);
    uint j = lid * 2u;
    uint b0 = blk * 1024u;
    norm_T[ulong(b0 +   0u + j + 0u) * S + t] = half(o0.x); norm_T[ulong(b0 +   0u + j + 1u) * S + t] = half(o0.y);
    norm_T[ulong(b0 + 256u + j + 0u) * S + t] = half(o1.x); norm_T[ulong(b0 + 256u + j + 1u) * S + t] = half(o1.y);
    norm_T[ulong(b0 + 512u + j + 0u) * S + t] = half(o2.x); norm_T[ulong(b0 + 512u + j + 1u) * S + t] = half(o2.y);
    norm_T[ulong(b0 + 768u + j + 0u) * S + t] = half(o3.x); norm_T[ulong(b0 + 768u + j + 1u) * S + t] = half(o3.y);
}

// Prefill FFN Down (17408 -> 5120): Dispatch (nt32, 40) TGs x 128 thr -> EPH_WORK[B, 5120] bfloat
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
    ulong off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb;
    eph_offsets(S, off_res, off_xnorm, off_norm_t, off_work, off_qkv_conv, off_gdn_out, off_gdn_gb);

    device const KernelCtrl *ctrl = (device const KernelCtrl *)(scratch);
    threadgroup half sb_T2[2 * 64 * PRE_SBT_STRIDE];

    run_eph_mm_128x32(
        gguf_base + off_bytes(ctrl->layers[*il_ptr].ffn_down_off32), ctrl->weight_type,
        tgid.y * 128u, D_MODEL, 136u,
        (device const half *)(eph + off_norm_t), S,
        (device bfloat *)(eph + off_work), 0u, D_MODEL,
        tgid.x * 32u, B, sb_T2, tiitg, sgitg, lane
    );
}

