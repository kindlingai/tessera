//! Fused QSA indexer Q norm + RoPE and K paged scatter.

use super::{KvNormScatter, Tune, WIDE, match_norm, match_rope, peel_reshapes, resolve_rope};
use tessera_graph::{DType, Op, View};
use tessera_lower::form::{F32_FORM, plain, writable};
use tessera_lower::{Draft, Read, T, Term, Tree};

fn slice_parts(tree: &Tree, raw: T) -> Option<(T, usize, usize, usize)> {
    let t = peel_reshapes(tree, raw);
    if tree.leaf(t) {
        return None;
    }
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(t).term else {
        return None;
    };
    let src = tree.node(t).args[0];
    let src_shape = &tree.node(src).shape;
    if (*axis as usize) + 1 != src_shape.len() {
        return None;
    }
    let stride = *src_shape.last()?;
    let offset = usize::try_from(tree.eval(start)?).ok()?;
    let width = *tree.node(t).shape.last()?;
    Some((peel_reshapes(tree, src), stride, offset, width))
}

pub(super) fn find_qsa_qk_site(tree: &Tree, at: T) -> Option<Draft> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(index)?;
    let [k_raw, slots, positions] = node.args[..] else {
        return None;
    };
    if tree.node(slots).form.dtype() != DType::U32
        || tree.node(positions).form.dtype() != DType::U32
    {
        return None;
    }
    let tok_rows = tree.elements(slots);
    if tok_rows == 0 || tree.elements(positions) != tok_rows {
        return None;
    }
    let end = (at.0 + 64).min(tree.len() as u32);
    let q_out = ((at.0 + 1)..end).map(T).find_map(|u| {
        let n = tree.node(u);
        matches!(n.term, Term::Op(Op::Qsa(_)))
            .then(|| (n.args.len() >= 2 && n.args[1] == at).then_some(n.args[0]))
            .flatten()
    })?;
    if q_out.0 >= at.0 {
        return None;
    }
    let (qk, in_stride, v_offset, k_slice_w) = slice_parts(tree, k_raw)?;
    let total_width: usize = node.shape[2..].iter().product();
    if k_slice_w != total_width
        || v_offset.checked_add(total_width)? > in_stride
        || tree.elements(qk) != tok_rows * in_stride
    {
        return None;
    }
    let (q_norm_id, rope) = match_rope(tree, q_out, positions, tok_rows);
    let q_nm = match_norm(tree, q_norm_id, false)?;
    let head_width = q_nm.head_width;
    if head_width == 0
        || !head_width.is_multiple_of(WIDE as usize)
        || !in_stride.is_multiple_of(WIDE as usize)
        || !v_offset.is_multiple_of(WIDE as usize)
        || total_width == 0
        || !total_width.is_multiple_of(head_width)
    {
        return None;
    }
    let heads = total_width / head_width;
    let q_elems = tree.elements(q_out);
    let unit = tok_rows * head_width;
    if q_elems == 0 || !q_elems.is_multiple_of(unit) {
        return None;
    }
    let q_heads = q_elems / unit;
    let (q_src, q_row_stride, q_off, q_slice_w) = slice_parts(tree, q_nm.input)?;
    if q_src != qk || q_row_stride != in_stride || q_off != 0 || q_slice_w != q_heads * head_width {
        return None;
    }
    let qk_node = tree.node(qk);
    let q_node = tree.node(q_out);
    let float_ok = |d: DType| matches!(d, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8);
    if !float_ok(qk_node.form.dtype())
        || !float_ok(node.form.dtype())
        || !matches!(q_node.form.dtype(), DType::F32 | DType::Bf16 | DType::F16)
    {
        return None;
    }
    let w_form = match q_nm.weight {
        Some(w_id) => {
            let wn = tree.node(w_id);
            if tree.elements(w_id) != head_width || !float_ok(wn.form.dtype()) {
                return None;
            }
            plain(wn.form)
        }
        None => F32_FORM,
    };
    let target = tessera_lower::module::Target {
        rows: tok_rows as u64,
        chip: &tree.chip,
    };
    if Tune::at(&tree.knobs, target).vec() < WIDE as usize {
        return None;
    }
    let lane_cap = tree.lanes * WIDE as usize;
    let chunks = if head_width <= lane_cap {
        1u32
    } else if head_width <= lane_cap * 2 {
        2
    } else {
        return None;
    };
    let rr = resolve_rope(rope, head_width, lane_cap, chunks, tree.lanes)?;
    let (mrope_id, mrope_s1, mrope_s2) = match rr.mrope {
        Some((id, s1, s2)) => (Some(id), s1, s2),
        None => (None, 0, 0),
    };
    let k = KvNormScatter {
        vec: WIDE,
        lanes: tree.lanes,
        tok_rows,
        heads,
        q_heads,
        q_stride: head_width,
        q_row_stride: in_stride,
        v_row_stride: in_stride,
        v_offset,
        k_plain: true,
        head_width,
        total_width,
        slots: node.shape[0],
        context,
        is_clip: false,
        weighted: q_nm.weight.is_some(),
        zero_centered: q_nm.zero_centered,
        mrope_s1,
        mrope_s2,
        rope_mode: rr.mode,
        rope_xor: rr.xor,
        rotary_width: rr.rotary_width,
        turned: rr.turned,
        threshold: 1.0,
        eps: q_nm.eps,
        theta: rr.theta,
        kept,
        sparse: tree.is_sparse_kept(index),
        x_form: plain(qk_node.form),
        w_form,
        out_form: writable(node.form),
        q_form: writable(q_node.form),
    };
    let mut reads = vec![Read::Node(qk), Read::Node(slots), Read::Node(positions)];
    if let Some(mr_id) = mrope_id {
        reads.push(Read::Node(mr_id));
    }
    if let Some(w_id) = q_nm.weight {
        reads.push(Read::Node(w_id));
    }
    let k_elems = tok_rows * total_width;
    Some(Draft::new(k, reads, k_elems).also(q_out, q_elems))
}
