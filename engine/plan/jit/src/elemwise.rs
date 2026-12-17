//! Native JIT entrypoint for `cpu_elemwise`.

use crate::runtime::{Ctx, within};
use tessera_host::elemwise::{
    ElemwiseArgs, MODE_ADD, MODE_ADD_MUL_SCALAR, MODE_MUL_SCALAR, elemwise_slice,
};

/// Native host entry for `cpu_elemwise`.
pub(crate) unsafe extern "C" fn cpu_elemwise(ctx: *const Ctx, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    // SAFETY: `ctx` holds buffers and launch args for this call.
    let (bufs, args) = unsafe { ((*ctx).bufs, (*ctx).args) };
    // SAFETY: `cpu_elemwise` always passes 8 args.
    let a = unsafe { std::slice::from_raw_parts(args, 8) };
    let len = a[4].bits as usize;
    let strip = (a[5].bits as usize).max(1);
    let scale = f32::from_bits(a[6].bits);
    let mode = a[7].bits;
    let start = lo.saturating_mul(strip);
    if start >= len {
        return;
    }
    let end = hi.saturating_mul(strip).min(len);
    let take = end - start;
    // SAFETY: launch planner validates buffer indices.
    let (ab, bb, sb, ob) = unsafe {
        (
            &*bufs.add(a[0].buf),
            &*bufs.add(a[1].buf),
            &*bufs.add(a[2].buf),
            &*bufs.add(a[3].buf),
        )
    };
    let o_off = (a[3].skip + start) * 4;
    let o_bytes = take * 4;
    let (Some(a_buf), Some(_)) = (
        unsafe { within(ab.ptr, ab.len, (a[0].skip + end) * 4) },
        unsafe { within(ob.ptr, ob.len, o_off + o_bytes) },
    ) else {
        return;
    };
    let b_buf: &[u8] = if matches!(mode, MODE_ADD | MODE_ADD_MUL_SCALAR) {
        let Some(bs) = (unsafe { within(bb.ptr, bb.len, (a[1].skip + end) * 4) }) else {
            return;
        };
        bs
    } else {
        &[]
    };
    let s_buf: &[u8] = if matches!(mode, MODE_MUL_SCALAR | MODE_ADD_MUL_SCALAR) {
        let Some(ss) = (unsafe { within(sb.ptr, sb.len, (a[2].skip + 1) * 4) }) else {
            return;
        };
        ss
    } else {
        &[]
    };
    // SAFETY: disjoint element slice within bounds-checked `ob`.
    let out_dst = unsafe { std::slice::from_raw_parts_mut(ob.ptr.add(o_off), o_bytes) };
    let cfg = ElemwiseArgs {
        a_skip: a[0].skip,
        b_skip: a[1].skip,
        s_skip: a[2].skip,
        start,
        take,
        scale,
        mode,
    };
    elemwise_slice(out_dst, a_buf, b_buf, s_buf, &cfg);
}
