//! Gated delta rule typing, including multi-Householder updates.

use super::{
    ErrorKind, TypeError, dim_max, front, groups, heads_fit, need, row_ids, same, same_shape, side,
    tree_ids,
};
use crate::dims::{Dim, DimExpr, Shape};
use crate::types::{DType, Placement, TensorType};

/// Value heads group over query and key heads.
pub(crate) fn delta(dims: &[Dim], hh: u32, a: &[&TensorType]) -> Result<TensorType, TypeError> {
    let (q, k, v) = (a[0], a[1], a[2]);
    let (out_ty, kv_rank) = if hh == 1 {
        let fits = [q, k, v].iter().all(|t| t.rank() == 4)
            && same_shape(dims, &q.shape, &k.shape)?
            && same_shape(dims, &front(&q.shape, 2), &front(&v.shape, 2))?;
        need(fits, ErrorKind::Shape, || {
            format!(
                "the delta rule takes [Seqs, Context, Heads, HeadDim] rows, got {}, {} and {}",
                q.shape, k.shape, v.shape
            )
        })?;
        (v.clone(), 4)
    } else {
        let hh_dim = DimExpr::Const(u64::from(hh));
        let fits = q.rank() == 4
            && k.rank() == 5
            && v.rank() == 5
            && same_shape(dims, &front(&q.shape, 3), &front(&k.shape, 3))?
            && same(dims, &k.shape.0[3], &hh_dim)?
            && same(dims, &k.shape.0[4], &q.shape.0[3])?
            && same_shape(dims, &front(&q.shape, 2), &front(&v.shape, 2))?
            && same(dims, &v.shape.0[3], &hh_dim)?;
        need(fits, ErrorKind::Shape, || {
            format!(
                "householder({hh}) delta takes q[B,T,Kh,Dk], k[B,T,Kh,R,Dk], v[B,T,H,R,Dv], got {}, {} and {}",
                q.shape, k.shape, v.shape
            )
        })?;
        let out_shape = Shape(vec![
            v.shape.0[0].clone(),
            v.shape.0[1].clone(),
            v.shape.0[2].clone(),
            v.shape.0[4].clone(),
        ]);
        (
            TensorType {
                shape: out_shape,
                dtype: v.dtype,
                placement: v.placement,
            },
            5,
        )
    };
    let _ = kv_rank;
    heads_fit(dims, [v, q, k], 2, 2, false)?;
    delta_gates(dims, q, v, &a[3..5], 3, hh)?;
    Ok(out_ty)
}

/// Ragged delta rule with kept per-slot state.
pub(crate) fn delta_rows(
    dims: &[Dim],
    kept: &TensorType,
    tree: bool,
    hh: u32,
    a: &[&TensorType],
) -> Result<TensorType, TypeError> {
    let (q, k, v) = (a[0], a[1], a[2]);
    let out_ty = if hh == 1 {
        let fits = [q, k, v].iter().all(|t| t.rank() == 3)
            && kept.rank() == 4
            && same_shape(dims, &q.shape, &k.shape)?
            && same(dims, &q.shape.0[0], &v.shape.0[0])?
            && same(dims, &kept.shape.0[1], &v.shape.0[1])?
            && same(dims, &kept.shape.0[2], &q.shape.0[2])?
            && same(dims, &kept.shape.0[3], &v.shape.0[2])?;
        need(fits, ErrorKind::Shape, || {
            format!(
                "ragged delta takes [Rows, Heads, Dim] and state [Seqs, Heads, Dk, Dv], got {}, {}, {}, {}",
                q.shape, k.shape, v.shape, kept.shape
            )
        })?;
        v.clone()
    } else {
        let hh_dim = DimExpr::Const(u64::from(hh));
        let fits = q.rank() == 3
            && k.rank() == 4
            && v.rank() == 4
            && kept.rank() == 4
            && same_shape(dims, &front(&q.shape, 2), &front(&k.shape, 2))?
            && same(dims, &k.shape.0[2], &hh_dim)?
            && same(dims, &k.shape.0[3], &q.shape.0[2])?
            && same(dims, &q.shape.0[0], &v.shape.0[0])?
            && same(dims, &kept.shape.0[1], &v.shape.0[1])?
            && same(dims, &v.shape.0[2], &hh_dim)?
            && same(dims, &kept.shape.0[2], &q.shape.0[2])?
            && same(dims, &kept.shape.0[3], &v.shape.0[3])?;
        need(fits, ErrorKind::Shape, || {
            format!(
                "ragged householder({hh}) delta takes q[R,Kh,Dk], k[R,Kh,H,Dk], v[R,Vh,H,Dv], st[S,Vh,Dk,Dv], got {}, {}, {}, {}",
                q.shape, k.shape, v.shape, kept.shape
            )
        })?;
        TensorType {
            shape: Shape(vec![
                v.shape.0[0].clone(),
                v.shape.0[1].clone(),
                v.shape.0[3].clone(),
            ]),
            dtype: v.dtype,
            placement: v.placement,
        }
    };
    groups(dims, &v.shape.0[1], &q.shape.0[1], "value", "key")?;
    need(
        q.dtype.is_float() && q.dtype == k.dtype && k.dtype == v.dtype && kept.dtype == DType::F32,
        ErrorKind::DType,
        || "ragged delta needs matching floats and f32 state".into(),
    )?;
    let p = [v.placement, q.placement, k.placement, kept.placement];
    let split = matches!(
        v.placement,
        Placement::Split { axis: 1, groups } if p == [Placement::Split { axis: 1, groups }; 4]
    );
    need(
        p == [Placement::Replicated; 4] || split,
        ErrorKind::Placement,
        || format!("ragged delta needs whole or head-split tensors, got {p:?}"),
    )?;
    delta_gates(dims, q, v, &a[3..5], 2, hh)?;
    row_ids(dims, &out_ty.shape, a[5], a[6])?;
    if tree {
        need(
            matches!(q.dtype, DType::F32 | DType::Bf16),
            ErrorKind::DType,
            || format!("tree delta requires f32 or bf16, got {:?}", q.dtype),
        )?;
        tree_ids(dims, &out_ty.shape, "delta", [a[5], a[6], a[7]])?;
        need(
            dim_max(dims, &q.shape.0[2]).is_some_and(|n| n <= 128),
            ErrorKind::Value,
            || format!("tree delta key dim {} exceeds 128", q.shape.0[2]),
        )?;
    }
    Ok(out_ty)
}

fn delta_gates(
    dims: &[Dim],
    q: &TensorType,
    v: &TensorType,
    gates: &[&TensorType],
    lead: usize,
    hh: u32,
) -> Result<(), TypeError> {
    let base = front(&v.shape, lead);
    let (decay, rate) = (gates[0], gates[1]);
    let mut vec_decay = base.0.clone();
    vec_decay.push(q.shape.0[lead].clone());
    let decay_fits = same_shape(dims, &decay.shape, &base)?
        || (hh == 1 && same_shape(dims, &decay.shape, &Shape(vec_decay))?);
    need(decay_fits, ErrorKind::Shape, || {
        format!(
            "decay {} does not match values {} or key dim {}",
            decay.shape, v.shape, q.shape.0[lead]
        )
    })?;
    side("gates", decay, v.dtype, v.placement)?;
    let rate_expected = if hh == 1 {
        base
    } else {
        front(&v.shape, lead + 1)
    };
    let rate_fits = same_shape(dims, &rate.shape, &rate_expected)?;
    need(rate_fits, ErrorKind::Shape, || {
        format!("gates {} do not match values {}", rate.shape, v.shape)
    })?;
    side("gates", rate, v.dtype, v.placement)?;
    Ok(())
}
