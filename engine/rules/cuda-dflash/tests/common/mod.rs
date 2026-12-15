//! Graph-building helpers shared by the DSpark rule tests.

use tessera_graph::{DType, DimExpr, PathSeg, TensorType};
use tessera_trace::{Model, Port, Role, Tensor};

pub fn de(d: &[u64]) -> Vec<DimExpr> {
    d.iter().map(|&x| x.into()).collect()
}

pub fn pt(d: &[u64], dt: DType) -> Port {
    let ty = TensorType::new(de(d), dt);
    Port {
        role: Role::Tokens,
        ty,
    }
}

pub fn wt(m: &Model, k: &str, d: &[u64]) -> Tensor {
    let p = [PathSeg::Field(k.into())];
    m.weight(&p, TensorType::new(de(d), DType::F32))
}

pub fn rs(t: &Tensor, d: &[u64]) -> Tensor {
    t.reshape(de(d))
}
