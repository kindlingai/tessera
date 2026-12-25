#include <tessera/1/core>
#include "fp4_codec.kernel"
#include "self_copy.cuh"
#include "arx_wire.cuh"
#include "split.cuh"

using namespace tessera;

#define ARX_DEF(NAME, BODY, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, \
        u64* state, u32* blocks, u64 from_p, u64 to_p, u32 n, u32 me, u32 nr, u32 lanes, \
        u64 timeout) { TESSERA_PDL_WAIT(); arx::BODY<arx::Wire::WIRE, LOCAL_BF16>(send_p, recv_p, \
        flag_p, ctl_p, state, blocks, from_p, to_p, n, me, nr, lanes, timeout); }

#define ARX_SEND1_DEF(NAME, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 ctl_p, u64* state, u32* blocks, \
        u64 from_p, u32 n, u32 lanes) { TESSERA_PDL_WAIT(); \
        arx::one_send_body<arx::Wire::WIRE, LOCAL_BF16>(send_p, ctl_p, state, blocks, from_p, n, \
        lanes); }

ARX_SEND1_DEF(tessera_arx_one_send_bf16, Bf16, false)
ARX_SEND1_DEF(tessera_arx_one_send_f32, F32, false)
ARX_SEND1_DEF(tessera_arx_one_send_fp8, Fp8, false)
ARX_SEND1_DEF(tessera_arx_one_send_bf16io_bf16, Bf16, true)
ARX_SEND1_DEF(tessera_arx_one_send_bf16io_f32, F32, true)
ARX_SEND1_DEF(tessera_arx_one_send_bf16io_fp8, Fp8, true)

ARX_DEF(tessera_arx_one_wait_bf16, one_wait_body, Bf16, false)
ARX_DEF(tessera_arx_one_wait_f32, one_wait_body, F32, false)
ARX_DEF(tessera_arx_one_wait_fp8, one_wait_body, Fp8, false)
ARX_DEF(tessera_arx_one_wait_bf16io_bf16, one_wait_body, Bf16, true)
ARX_DEF(tessera_arx_one_wait_bf16io_f32, one_wait_body, F32, true)
ARX_DEF(tessera_arx_one_wait_bf16io_fp8, one_wait_body, Fp8, true)

ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16, one_wait_norm_body, Bf16, false)
ARX_NORM_DEF(tessera_arx_one_wait_norm_f32, one_wait_norm_body, F32, false)
ARX_NORM_DEF(tessera_arx_one_wait_norm_fp8, one_wait_norm_body, Fp8, false)
ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16io_bf16, one_wait_norm_body, Bf16, true)
ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16io_f32, one_wait_norm_body, F32, true)
ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16io_fp8, one_wait_norm_body, Fp8, true)

namespace arx {

// Stages and publishes one pipelined gather_rows piece.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void stage_gr_piece(ctl* c, u32* blocks, u64* state, u8* send,
                               const typename Local<LOCAL_BF16>::type* src, u64 seq, u64 slice,
                               u64 slice_chunks, u32 p, u32 blk_base, bool finish_send = false) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    u64 lo, hi, p_lo, p_hi;
    piece_span<W>(slice, slice_chunks, p, false, lo, hi, p_lo, p_hi);
    pack_slice_piece<W, LOCAL_BF16>(src, send, lo, hi, p_lo, p_hi, tid, stride, true, true);
    publish_piece(c, blocks, state, blk_base + p, MODE_GATHER_PIECE, seq, p, slice, lo, hi,
                  finish_send);
}

// Split gather_rows send: publishes one-shot or chunk 0.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void gr_send_body(u64 send_p, u64 ctl_p, u64* state, u32* blocks, u64 from_p, u32 n,
                             u32 max_part, u32 lanes_arg) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    u64 seq = state[ST_SEQ] + 1ull;
    u64 par = seq & 1ull;
    u8* send = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
    if (max_part == 0u) {
        bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
        u64 bytes = stage_in<W, LOCAL_BF16>(src, send, n);
        u64 op = single_lane ? MODE_FULL_SINGLE : MODE_GATHER;
        publish_piece(c, blocks, state, BLK_ONE, op, seq, PIECES - 1u, 0ull, 0ull, bytes, true);
        return;
    }
    u32 cn = n < max_part ? n : max_part;
    u64 slice_chunks = u64(cn >> 10);
    u64 slice = (W == Wire::Fp8) ? (slice_chunks * FP8_CHUNK_BYTES)
                                 : (u64(cn) * (W == Wire::Bf16 ? 2ull : 4ull));
    u32 blk_base = u32(par) * PIECES;
    for (u32 p = 0u; p < PIECES; p++) {
        stage_gr_piece<W, LOCAL_BF16>(c, blocks, state, send, src, seq, slice, slice_chunks, p,
                                      blk_base, p == PIECES - 1u);
    }
}

// Split gather_rows wait: finishes chunk 0 and pipelines remaining chunks.
template <Wire W, bool LOCAL_BF16 = false>
TESSERA_FN void gr_wait_body(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, u64* state,
                             u32* blocks, u64 from_p, u64 to_p, u32 part_stride, u32 n,
                             u32 max_part, u32 me, u32 nr, u32 lanes_arg, u64 timeout) {
    using Elem = typename Local<LOCAL_BF16>::type;
    if (prim::leader()) prim::timing_begin(timing_of(state));
    const u8* recv = reinterpret_cast<const u8*>(recv_p);
    const u64* flag = reinterpret_cast<const u64*>(flag_p);
    ctl* c = reinterpret_cast<ctl*>(ctl_p);
    const Elem* src = reinterpret_cast<const Elem*>(from_p);
    Elem* out = reinterpret_cast<Elem*>(to_p);
    u64 dst_bytes = u64(nr) * u64(part_stride) * Local<LOCAL_BF16>::BYTES;
    u64 src_bytes = u64(n) * Local<LOCAL_BF16>::BYTES;
    bool direct_self = ranges_disjoint(to_p, dst_bytes, from_p, src_bytes);
    if (max_part == 0u) {
        bool single_lane = (lanes_arg & LANES_SINGLE_BIT) != 0u;
        u32 lanes = lanes_arg & 0xFFFFu;
        u64 seq = state[ST_SEQ] + 1ull;
        u64 par = seq & 1ull;
        const u8* mine_b = reinterpret_cast<const u8*>(send_p) + par * SEND_BYTES;
        u64 bytes = wire_bytes_dev<W>(n);
        u64 tail_off = (bytes + 7ull) & ~7ull;
        u32 align_mask = LOCAL_BF16 ? 7u : 3u;
        bool aligned = (part_stride & align_mask) == 0u && (to_p & 15ull) == 0ull;
        if (direct_self) {
            copy_self_one<W, LOCAL_BF16>(src, out + u64(me) * part_stride, n,
                                         (from_p & 15ull) == 0ull, aligned);
        }
        if (!wait_flags(c, flag, state, flag_of(seq, PIECES - 1u), me, nr, lanes, timeout,
                        single_lane, recv, par, tail_off))
            return;
        for (u32 r = 0u; r < nr; r++) {
            if (r == me && direct_self) continue;
            bool is_me = (r == me);
            const u8* rp = is_me ? mine_b : recv + recv_off(par, r, nr);
            unpack_one_rank<W, LOCAL_BF16>(rp, out + u64(r) * part_stride, n, is_me, aligned);
        }
        finish_seq(blocks, state, seq);
        return;
    }
    u32 lanes = lanes_arg & 0xFFFFu;
    u64 seq = state[ST_SEQ];
    bool prev_pre = false;
    for (u32 off = 0u; off < n;) {
        u32 cn = (n - off) < max_part ? (n - off) : max_part;
        seq += 1ull;
        u64 par = seq & 1ull;
        u8* send = reinterpret_cast<u8*>(send_p) + par * SEND_BYTES;
        u64 sc = u64(cn >> 10);
        u64 slice = (W == Wire::Fp8) ? (sc * FP8_CHUNK_BYTES)
                                     : (u64(cn) * (W == Wire::Bf16 ? 2ull : 4ull));
        u32 next_off = off + cn;
        u32 next_cn = next_off < n ? ((n - next_off) < max_part ? (n - next_off) : max_part) : 0u;
        bool pre_ok = direct_self && next_cn > 0u;
        if (off > 0u) {
            u32 stage_from = prev_pre ? PRE_PIECES : 0u;
            for (u32 p = stage_from; p < PIECES; p++) {
                stage_gr_piece<W, LOCAL_BF16>(c, blocks, state, send, src + off, seq, slice, sc, p,
                                              u32(par) * PIECES);
            }
        }
        if (direct_self) {
            copy_self_one<W, LOCAL_BF16>(src + off, out + u64(me) * part_stride + off, cn, true,
                                         true);
        }
        u32 gate = prev_pre ? PRE_PIECES : 0u;
        u64 next_seq = seq + 1ull;
        u64 next_par = next_seq & 1ull;
        u8* next_send = reinterpret_cast<u8*>(send_p) + next_par * SEND_BYTES;
        u64 next_sc = u64(next_cn >> 10);
        u64 next_slice = (W == Wire::Fp8) ? (next_sc * FP8_CHUNK_BYTES)
                                          : (u64(next_cn) * (W == Wire::Bf16 ? 2ull : 4ull));
        for (u32 p = 0u; p < PIECES; p++) {
            if (!finish_gather_piece<W, LOCAL_BF16>(c, flag, state, send, recv, out + off, seq, par,
                                                    slice, sc, part_stride, p, me, nr, lanes,
                                                    timeout, direct_self, false, true))
                return;
            if (pre_ok && p >= gate && p < gate + PRE_PIECES) {
                stage_gr_piece<W, LOCAL_BF16>(c, blocks, state, next_send, src + next_off, next_seq,
                                              next_slice, next_sc, p - gate,
                                              u32(next_par) * PIECES);
            }
        }
        prev_pre = pre_ok;
        off = next_off;
    }
    finish_seq(blocks, state, seq);
}

}  // namespace arx

#define ARX_GR_SPLIT(SUF, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void tessera_arx_gr_send_##SUF(u64 send_p, u64 ctl_p, \
        u64* state, u32* blocks, u64 from_p, u32 n, u32 max_part, u32 lanes) { \
        TESSERA_PDL_WAIT(); \
        arx::gr_send_body<arx::Wire::WIRE, LOCAL_BF16>(send_p, ctl_p, state, blocks, from_p, n, \
        max_part, lanes); } \
    extern "C" __global__ ARX_BOUNDS void tessera_arx_gr_wait_##SUF(ARX_ARENA_P, u64 from_p, \
        u64 to_p, u32 part_stride, u32 n, u32 max_part, u32 me, u32 nr, u32 lanes, u64 timeout) { \
        TESSERA_PDL_WAIT(); \
        arx::gr_wait_body<arx::Wire::WIRE, LOCAL_BF16>(ARX_ARENA_A, from_p, to_p, part_stride, n, \
        max_part, me, nr, lanes, timeout); }

ARX_GR_SPLIT(bf16, Bf16, false)
ARX_GR_SPLIT(f32, F32, false)
ARX_GR_SPLIT(fp8, Fp8, false)
ARX_GR_SPLIT(bf16io_bf16, Bf16, true)
ARX_GR_SPLIT(bf16io_f32, F32, true)
ARX_GR_SPLIT(bf16io_fp8, Fp8, true)
