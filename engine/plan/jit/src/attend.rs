//! Native JIT entrypoint for GEMM-tiled CPU FlashAttention.

use crate::runtime::{Ctx, within};
use tessera_host::attend_tiled::{AttendTiledArgs, attend_tiled_raw};

/// Native host entry for `cpu_attend_tiled`.
pub(crate) unsafe extern "C" fn cpu_attend_tiled(ctx: *const Ctx, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    // SAFETY: `ctx` holds buffers and launch args for this call.
    let (bufs, args) = unsafe { ((*ctx).bufs, (*ctx).args) };
    // SAFETY: `cpu_attend_tiled` always passes 15 args.
    let a = unsafe { std::slice::from_raw_parts(args, 15) };
    let scale = f32::from_bits(a[4].bits);
    let seqs = a[5].bits as usize;
    let queries = a[6].bits as usize;
    let keys = a[7].bits as usize;
    let heads = a[8].bits as usize;
    let kv_heads = a[9].bits as usize;
    let width = a[10].bits as usize;
    let before = a[11].bits as usize;
    let after = a[12].bits as usize;
    let q_tile = (a[13].bits as usize).max(1);
    let k_tile = (a[14].bits as usize).max(32);
    if seqs == 0 || queries == 0 || heads == 0 || kv_heads == 0 || width == 0 {
        return;
    }
    // SAFETY: launch planner validates buffer indices.
    let (qb, kb, vb, ob) = unsafe {
        (
            &*bufs.add(a[0].buf),
            &*bufs.add(a[1].buf),
            &*bufs.add(a[2].buf),
            &*bufs.add(a[3].buf),
        )
    };
    let q_elems = seqs * queries * heads * width;
    let kv_elems = seqs * keys * kv_heads * width;
    let o_off = a[3].skip * 4;
    let o_bytes = q_elems * 4;
    let (Some(q_buf), Some(k_buf), Some(v_buf), Some(_)) = (
        unsafe { within(qb.ptr, qb.len, (a[0].skip + q_elems) * 4) },
        unsafe { within(kb.ptr, kb.len, (a[1].skip + kv_elems) * 4) },
        unsafe { within(vb.ptr, vb.len, (a[2].skip + kv_elems) * 4) },
        unsafe { within(ob.ptr, ob.len, o_off + o_bytes) },
    ) else {
        return;
    };
    let cfg = AttendTiledArgs {
        q_skip: a[0].skip,
        k_skip: a[1].skip,
        v_skip: a[2].skip,
        seqs,
        queries,
        keys,
        heads,
        kv_heads,
        width,
        before,
        after,
        scale,
        q_tile,
        k_tile,
        t0: lo,
        take: hi - lo,
    };
    // SAFETY: tiles write disjoint output rows within bounds-checked `ob`.
    unsafe {
        attend_tiled_raw(ob.ptr.add(o_off), o_bytes, q_buf, k_buf, v_buf, &cfg);
    }
}
