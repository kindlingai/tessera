//! Hyper-connection down, inject and up-mix matmul chains.

use crate::graphs::push_node;
use serde::Deserialize;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Entry, EntryKind, Graph, Named, NodeId, Op, Output, Port,
    Region, Role, Row, Shape, Stage, TensorType, View, Weight,
};

/// The part of the chain in the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HcPart {
    /// Down and inject matmuls with their row stages.
    DownInject,
    /// The up matmul, sigmoid gate and mean of four.
    UpMix,
    /// Down and inject, then up-mix.
    Pre,
}

/// One hyper-connection mix graph.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HcMix {
    pub part: HcPart,
    /// Four times this is the input width.
    pub hidden: u64,
    /// Width of the down matmul.
    pub rank: u64,
    /// Width of the inject matmul. `up_mix` needs zero.
    pub inject: u64,
    /// A leading batch dim. Zero adds none.
    pub batch: u64,
    pub bf16_down: bool,
    pub bf16_hn: bool,
    pub bf16_weights: bool,
    pub max_rows: u64,
    /// Whether the inject chain precedes the down chain.
    #[serde(default)]
    pub inject_first: bool,
}

fn dt(bf16: bool) -> DType {
    if bf16 { DType::Bf16 } else { DType::F32 }
}

/// Graph state while the chain builds.
struct Build {
    g: Graph,
    batch: Vec<DimExpr>,
    ports: Vec<Port>,
}

impl Build {
    fn with(&self, last: u64) -> Vec<DimExpr> {
        let mut dims = self.batch.clone();
        dims.push(last.into());
        dims
    }

    fn push(&mut self, op: Op, args: Vec<NodeId>, dims: Vec<DimExpr>) -> NodeId {
        push_node(&mut self.g, op, args, TensorType::new(dims, DType::F32))
    }

    fn input(&mut self, dims: Vec<DimExpr>, dt: DType) -> NodeId {
        let port = self.ports.len() as u32;
        let ty = TensorType::new(dims, dt);
        self.ports.push(Port {
            role: Role::Tokens,
            ty: ty.clone(),
        });
        push_node(&mut self.g, Op::Input { entry: 0, port }, vec![], ty)
    }

    fn weight(&mut self, dims: [u64; 2], dt: DType) -> NodeId {
        let i = self.g.weights.len() as u32;
        let ty = TensorType::new(dims.map(DimExpr::from).to_vec(), dt);
        self.g.weights.push(Weight {
            path: vec![],
            ty: ty.clone(),
        });
        push_node(&mut self.g, Op::Weight(i), vec![], ty)
    }

    fn stage(&mut self, stage: Stage, arg: NodeId, dims: &[DimExpr]) -> NodeId {
        self.push(Op::Row(Row(vec![stage])), vec![arg], dims.to_vec())
    }

    fn down(&mut self, hn: NodeId, w: NodeId, width: u64) -> NodeId {
        let dd = self.with(width);
        let dn = self.push(Op::Matmul, vec![hn, w], dd.clone());
        let dn = self.stage(Stage::Scale(0.25), dn, &dd);
        self.stage(Stage::Act(Act::Silu), dn, &dd)
    }

    fn inject(&mut self, hn: NodeId, w: NodeId, width: u64) -> NodeId {
        let id = self.with(width);
        let inj = self.push(Op::Matmul, vec![hn, w], id.clone());
        let inj = self.stage(Stage::Scale(0.25), inj, &id);
        let inj = self.stage(Stage::Act(Act::Sigmoid), inj, &id);
        self.stage(Stage::Scale(2.0), inj, &id)
    }

    /// Down and inject outputs of `hn`, in either build order.
    fn down_inject(
        &mut self,
        hn: NodeId,
        w: [NodeId; 2],
        widths: [u64; 2],
        inject_first: bool,
    ) -> [NodeId; 2] {
        let start = NodeId(self.g.nodes.len() as u32);
        let outs = if inject_first {
            let inj = self.inject(hn, w[1], widths[1]);
            [self.down(hn, w[0], widths[0]), inj]
        } else {
            let down = self.down(hn, w[0], widths[0]);
            [down, self.inject(hn, w[1], widths[1])]
        };
        let end = NodeId(self.g.nodes.len() as u32);
        let inputs = self.g.reads(start, end);
        let ports = [(hn, "x"), (w[0], "down"), (w[1], "inject")];
        let port = |id: &NodeId| {
            let found = ports.iter().find(|(p, _)| p == id);
            found.expect("a named port").1.to_string()
        };
        let values = [
            ("down_scale", 0.25),
            ("inject_scale", 0.25),
            ("inject_gain", 2.0),
        ];
        self.g.regions.push(Region {
            kind: Composite::Named,
            start,
            end,
            named: Some(Named {
                name: "hc_down_inject".into(),
                inputs: inputs.iter().map(port).collect(),
                outputs: vec!["down".into(), "inject".into()],
                values: values.map(|(v, x)| (v.to_string(), x)).to_vec(),
            }),
            inputs,
            outputs: outs.to_vec(),
        });
        outs
    }

    /// The mean of four gated up rows.
    fn up_mix(&mut self, down: NodeId, hn: NodeId, w_up: NodeId, hidden: u64) -> NodeId {
        let hd = self.with(4 * hidden);
        let mat = self.push(Op::Matmul, vec![down, w_up], hd.clone());
        let sig = self.stage(Stage::Act(Act::Sigmoid), mat, &hd);
        let mul = self.push(Op::Row(Row(vec![Stage::Mul])), vec![hn, sig], hd);
        let mut split = self.with(4);
        split.push(hidden.into());
        let view = Op::View(View::Reshape(Shape(split.clone())));
        let rsh = self.push(view, vec![mul], split);
        let axis = self.batch.len() as u32;
        let out = self.with(hidden);
        self.push(Op::Mean(axis), vec![rsh], out)
    }
}

/// The graph `spec` names.
pub fn hc_mix(spec: &HcMix) -> Graph {
    let mut batch: Vec<DimExpr> = Vec::new();
    if spec.batch > 0 {
        batch.push(spec.batch.into());
    }
    batch.push(Rows.into());
    let mut b = Build {
        g: Graph::new(vec![Dim::bounded(Rows, spec.max_rows)]),
        batch,
        ports: Vec::new(),
    };
    let (k, rank, wt) = (4 * spec.hidden, spec.rank, dt(spec.bf16_weights));
    let outs = match spec.part {
        HcPart::UpMix => {
            assert_eq!(spec.inject, 0, "up_mix has no inject matmul");
            let down = b.input(b.with(rank), dt(spec.bf16_down));
            let hn = b.input(b.with(k), dt(spec.bf16_hn));
            let w_up = b.weight([k, rank], wt);
            vec![b.up_mix(down, hn, w_up, spec.hidden)]
        }
        HcPart::Pre => {
            assert!(!spec.bf16_down, "pre computes its down rows");
            let hn = b.input(b.with(k), dt(spec.bf16_hn));
            let w = [b.weight([rank, k], wt), b.weight([spec.inject, k], wt)];
            let w_up = b.weight([k, rank], wt);
            let [down, inj] = b.down_inject(hn, w, [rank, spec.inject], spec.inject_first);
            vec![b.up_mix(down, hn, w_up, spec.hidden), inj]
        }
        HcPart::DownInject => {
            assert!(
                !spec.bf16_down && spec.batch == 0,
                "down_inject reads one row"
            );
            let hn = b.input(b.with(k), dt(spec.bf16_hn));
            let w = [b.weight([rank, k], wt), b.weight([spec.inject, k], wt)];
            let [down, inj] = b.down_inject(hn, w, [rank, spec.inject], spec.inject_first);
            // The earlier chain's rows go through one more stage.
            match spec.inject_first {
                true => {
                    let id = b.with(spec.inject);
                    vec![down, b.stage(Stage::Act(Act::Relu), inj, &id)]
                }
                false => {
                    let dd = b.with(rank);
                    vec![b.stage(Stage::Scale(1.0), down, &dd), inj]
                }
            }
        }
    };
    let outputs = outs
        .into_iter()
        .map(|node| Output {
            role: Role::Logits,
            node,
        })
        .collect();
    b.g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: b.ports,
        outputs,
    });
    b.g
}
