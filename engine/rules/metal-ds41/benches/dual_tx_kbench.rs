//! Parity and hot-clock GPU kbench for `metal_ds41_dual_tx` variants.

use std::ops::Range;
use std::time::{Duration, Instant};
use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{
    CacheComp, DType, Dim, DimExpr, DualAttend, Entry, EntryKind, Graph, Op, Output, PathSeg, Port,
    Role, TensorType, Weight,
};
use tessera_hca as _;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend, Device, Pins, Plan, Settings, kept, lower};
use tessera_metal_ds41 as _;
use tessera_rule_cases::testing::{as_f32, diff_cos, gpu_runs, opened, rule_step, to_f32, tuned};
use tessera_run::Run;
use tessera_testkit::graphs::push_node;
use tessera_testkit::x_pair_of;

const RULE: &str = "metal_ds41_dual_tx";
const DIM: usize = 512;
const SCALE: f32 = 0.044_194_174; // 1 / sqrt(512)
const PREHEAT_MS: u64 = 300;

#[derive(Clone, Copy)]
struct ArmSpec<'a> {
    tag: &'a str,
    knobs: &'a [&'a str],
    entry: &'a str,
}

const ARMS: &[ArmSpec<'_>] = &[
    ArmSpec {
        tag: "w3(bk64)",
        knobs: &["bk32_w=3"],
        entry: "dual_tx_32_bk64",
    },
    ArmSpec {
        tag: "w4(u16)",
        knobs: &["bk32_w=4"],
        entry: "dual_tx_64_bk64_u16",
    },
    ArmSpec {
        tag: "sg=1",
        knobs: &["sg=1"],
        entry: "dual_tx_sg",
    },
];

#[derive(Clone, Copy)]
struct ShapeCfg {
    seqs: u64,
    cap: u64,
    max_rows: u64,
    heads: u64,
    window: u32,
    ratio: u32,
    topk: u32,
    q_dt: DType,
}

fn build_graph(cfg: ShapeCfg) -> Graph {
    let c = DimExpr::Const;
    let mut g = Graph::new(vec![
        Dim::fixed(Seqs, cfg.seqs),
        Dim::bounded(Rows, cfg.max_rows),
        Dim::bounded(Context, cfg.cap),
        Dim::fixed(Heads, cfg.heads),
        Dim::fixed(HeadDim, DIM as u64),
    ]);
    let ports = [
        (
            TensorType::new([Rows, Heads, HeadDim], cfg.q_dt),
            Role::Tokens,
        ),
        (
            TensorType::new(vec![Rows.into(), c(1), HeadDim.into()], DType::F32),
            Role::Tokens,
        ),
        (
            TensorType::new(vec![Rows.into(), HeadDim.into()], DType::F32),
            Role::Tokens,
        ),
        (
            TensorType::new(vec![Rows.into(), c(u64::from(cfg.topk))], DType::U32),
            Role::Tokens,
        ),
        (TensorType::new([Rows], DType::U32), Role::Slots),
        (TensorType::new([Rows], DType::U32), Role::FramePositions),
    ];
    let mut ins = Vec::with_capacity(6);
    let mut nds = Vec::with_capacity(6);
    for (p, (ty, role)) in ports.into_iter().enumerate() {
        ins.push(Port {
            role,
            ty: ty.clone(),
        });
        nds.push(push_node(
            &mut g,
            Op::Input {
                entry: 0,
                port: p as u32,
            },
            vec![],
            ty,
        ));
    }
    let sink_ty = TensorType::new([Heads], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("attn_sink".into())],
        ty: sink_ty.clone(),
    });
    let sinks = push_node(&mut g, Op::Weight(0), vec![], sink_ty);
    let cd = DIM as u64 / u64::from(cfg.ratio);
    let k0 = TensorType::new(
        vec![Seqs.into(), Context.into(), c(1), HeadDim.into()],
        DType::F32,
    );
    let k1 = TensorType::new(vec![Seqs.into(), Context.into(), c(cd)], DType::F32);
    g.kept = vec![k0.clone(), k1.clone()];
    let swa = push_node(&mut g, Op::Append(0), vec![nds[1], nds[4], nds[5]], k0);
    let cop = if cfg.ratio > 1 {
        Op::CacheComp(CacheComp {
            kept: 1,
            ratio: cfg.ratio,
        })
    } else {
        Op::Append(1)
    };
    let comp = push_node(&mut g, cop, vec![nds[2], nds[4], nds[5]], k1);
    let args = vec![nds[0], swa, comp, nds[3], sinks, nds[4], nds[5]];
    let node = push_node(
        &mut g,
        Op::DualAttend(DualAttend {
            window: cfg.window,
            ratio: cfg.ratio,
            scale: SCALE,
            topk: cfg.topk,
            ragged: true,
            no_sinks: false,
        }),
        args,
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
    );
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![Output {
            role: Role::Logits,
            node,
        }],
    });
    g
}

fn fast_floats(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.max(1);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn make_sinks(heads: usize, seed: u64) -> Tensor {
    let mut vals = fast_floats(heads, seed, 1.5);
    *vals.last_mut().unwrap() = f32::NEG_INFINITY;
    Tensor::f32(vec![heads], vals)
}

fn make_q(shape: Vec<usize>, seed: u64, bf16: bool) -> (Tensor, Tensor) {
    let n: usize = shape.iter().product();
    let vals = fast_floats(n, seed, 0.25);
    if bf16 {
        x_pair_of(shape, vals, true)
    } else {
        let t = Tensor::f32(shape, vals);
        (t.clone(), t)
    }
}

fn make_ids(positions: &[u32], topk: usize, ratio: u32, sparse_mix: bool, seed: u64) -> Vec<u32> {
    let mut s = seed.max(1);
    let mut out = vec![u32::MAX; positions.len() * topk];
    for (r, &pos) in positions.iter().enumerate() {
        let klen = (pos + 1) / ratio;
        if klen == 0 || (sparse_mix && r % 9 == 0) {
            continue;
        }
        let row = &mut out[r * topk..(r + 1) * topk];
        let limit = if sparse_mix && r % 5 == 0 {
            topk / 3
        } else {
            topk
        };
        for (i, slot) in row.iter_mut().enumerate().take(limit) {
            if sparse_mix && i % 13 == 0 {
                *slot = klen + (i as u32 % 7);
            } else {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *slot = (s as u32) % klen;
            }
        }
    }
    out
}

fn arm_dev(base: &Device, layout: &str, q_bf16: bool, knobs: &[&str]) -> Device {
    let q_form = if q_bf16 { BF16_FORM } else { F32_FORM };
    let mut dev = base
        .clone()
        .pinned(Pins::default().kept(BF16_FORM).activations(q_form));
    dev.kept = kept::named(layout).expect("known kept layout");
    let specs: Vec<String> = knobs.iter().map(|k| format!("{RULE}:{k}")).collect();
    tuned(&dev, &specs)
}

fn da_range(plan: &Plan) -> Range<usize> {
    let start = plan
        .steps
        .iter()
        .position(|s| s.rule == RULE)
        .expect("plan missing dual_tx step");
    start..plan.steps.len()
}

fn check_entry(plan: &Plan, want: &str, tag: &str) {
    let step = rule_step(plan, RULE, Some(RULE));
    assert_eq!(step.kernel.source().entry(), want, "{tag}");
}

fn assert_parity(got: &[f32], want: &[f32], max_tol: f32, tag: &str) {
    assert!(got.iter().all(|v| v.is_finite()), "{tag}: non-finite");
    let (mad, cos) = diff_cos(got, want);
    assert!(
        cos >= 0.9995 && mad < max_tol,
        "{tag}: mad={mad:.3e} cos={cos:.6}"
    );
    println!("  PASS {tag:<48} mad={mad:.3e} cos={cos:.6}");
}

/// Runs continuous GPU work for `PREHEAT_MS` to lock boost clocks.
fn preheat_gpu(r: &mut dyn Run, range: &Range<usize>) {
    let target = Duration::from_millis(PREHEAT_MS);
    let t0 = Instant::now();
    while t0.elapsed() < target {
        if range.len() == 1 {
            let _ = r.repeat(range.start, 2).unwrap();
        } else {
            let _ = r.clocked(range.clone()).unwrap();
        }
    }
}

fn check_quick_parity(settings: &Settings, base: &Device) {
    println!("=== Quick CPU parity (bk32_w=3,4 & sg=1 x bf16/f32 Q) ===");
    for q_dt in [DType::Bf16, DType::F32] {
        let q_bf16 = q_dt == DType::Bf16;
        let qt = if q_bf16 { "bf16q" } else { "f32q" };
        let cfg = ShapeCfg {
            seqs: 1,
            cap: 320,
            max_rows: 64,
            heads: 64,
            window: 128,
            ratio: 8,
            topk: 128,
            q_dt,
        };
        let g = build_graph(cfg);
        let mut cpu_cfg = cfg;
        cpu_cfg.q_dt = DType::F32;
        let g_cpu = build_graph(cpu_cfg);
        let sinks = make_sinks(64, 0x5eed_0010);
        let mut store = Store::default();
        let mut cpu_steps = Vec::new();
        let mut gpu_steps = Vec::new();
        for si in 0..4u32 {
            let pos: Vec<u32> = (si * 64..(si + 1) * 64).collect();
            let s = 0x5eed_0020 ^ (u64::from(si + 1) * 0x9e37_79b9);
            let (q_cpu, q_gpu) = make_q(vec![64, 64, DIM], s, q_bf16);
            let swa_v = BF16_FORM.roundtrip(&fast_floats(64 * DIM, s + 1, 0.25));
            let comp_v = BF16_FORM.roundtrip(&fast_floats(64 * DIM, s + 2, 0.25));
            let swa_t = Tensor::f32(vec![64, 1, DIM], swa_v);
            let comp_t = Tensor::f32(vec![64, DIM], comp_v);
            let ids_t = Tensor::u32(vec![64, 128], make_ids(&pos, 128, 8, true, s + 3));
            let sl_t = Tensor::u32(vec![64], vec![0u32; 64]);
            let ps_t = Tensor::u32(vec![64], pos);
            let c_ins = [
                q_cpu,
                swa_t.clone(),
                comp_t.clone(),
                ids_t.clone(),
                sl_t.clone(),
                ps_t.clone(),
            ];
            let want = run_kept(&g_cpu, std::slice::from_ref(&sinks), &mut store, 0, &c_ins)
                .unwrap()
                .remove(0);
            cpu_steps.push(want.floats().unwrap().to_vec());
            gpu_steps.push([q_gpu, swa_t, comp_t, ids_t, sl_t, ps_t]);
        }
        for arm in ARMS {
            let mut knobs: Vec<&str> = arm.knobs.to_vec();
            knobs.push("splits=1");
            let dev = arm_dev(base, "ring", q_bf16, &knobs);
            let mut runner: Option<Box<dyn Run>> = None;
            for (si, (ins, want)) in gpu_steps.iter().zip(&cpu_steps).enumerate() {
                let plan = lower(&g, 0, &[(Rows, 64), (Context, cfg.cap)], &dev).unwrap();
                check_entry(&plan, arm.entry, &format!("ring_{qt}_{}_s{si}", arm.tag));
                let r = match runner.as_mut() {
                    Some(r) => {
                        r.replan(&plan).unwrap();
                        r
                    }
                    None => runner.insert(opened(plan, settings, std::slice::from_ref(&sinks))),
                };
                let views: Vec<_> = ins.iter().map(Tensor::view).collect();
                let got = as_f32(&r.run(&views).unwrap().remove(0));
                if si == 3 {
                    assert_parity(
                        &got,
                        want,
                        2.5e-2,
                        &format!("ring_r8_{qt} {} ({})", arm.tag, arm.entry),
                    );
                }
            }
        }
    }
}

fn fill_kv_runner(r: &mut dyn Run, da_start: usize, cap: usize, chunk: usize, ins: &[Tensor; 6]) {
    let init_views: Vec<_> = ins.iter().map(Tensor::view).collect();
    r.feed(&init_views).unwrap();
    let skip_pos_only = [true, true, true, true, true, false];
    let n_chunks = cap / chunk;
    for ci in 0..n_chunks {
        let base = (ci * chunk) as u32;
        let pos = Tensor::u32(vec![chunk], (base..base + chunk as u32).collect());
        let step_views = [
            ins[0].view(),
            ins[1].view(),
            ins[2].view(),
            ins[3].view(),
            ins[4].view(),
            pos.view(),
        ];
        r.feed_skip(&step_views, &skip_pos_only).unwrap();
        r.submit(0..da_start).unwrap();
    }
}

struct BenchRegime<'a> {
    label: &'a str,
    rows: usize,
    window: u32,
    topk: u32,
    cap: usize,
    pos_start: u32,
    pool_size: usize,
    iters: usize,
    repeat_n: usize,
}

fn time_regime(regime: &BenchRegime<'_>, settings: &Settings, base: &Device) {
    let fill_chunk = 2048usize;
    let cfg = ShapeCfg {
        seqs: 1,
        cap: regime.cap as u64,
        max_rows: fill_chunk.max(regime.rows) as u64,
        heads: 64,
        window: regime.window,
        ratio: 1,
        topk: regime.topk,
        q_dt: DType::Bf16,
    };
    let g = build_graph(cfg);
    let sinks = make_sinks(64, 0xbe11_0001);
    let fill_dev = arm_dev(base, "paged", true, &["bk32_w=3"]);
    let fill_plan = lower(
        &g,
        0,
        &[(Rows, fill_chunk as u64), (Context, cfg.cap)],
        &fill_dev,
    )
    .unwrap();
    let fill_da = da_range(&fill_plan).start;

    let topk_u = regime.topk as usize;
    let win_u = regime.window as usize;
    let mut pool: Vec<Box<dyn Run>> = Vec::with_capacity(regime.pool_size);
    let mut pool_ins: Vec<[Tensor; 6]> = Vec::with_capacity(regime.pool_size);
    let pos_vec: Vec<u32> = (regime.pos_start..regime.pos_start + regime.rows as u32).collect();
    let mut active_keys = 0usize;

    let (_, fill_q) = make_q(vec![fill_chunk, 64, DIM], 0xbe11_1000, true);
    let fill_ids = Tensor::u32(vec![fill_chunk, topk_u], vec![0u32; fill_chunk * topk_u]);
    let fill_sl = Tensor::u32(vec![fill_chunk], vec![0u32; fill_chunk]);
    let fill_ps = Tensor::u32(vec![fill_chunk], (0..fill_chunk as u32).collect());

    for pi in 0..regime.pool_size {
        let seed = 0xbe11_2000 + (pi as u64) * 17;
        let fill_kv = Tensor::f32(
            vec![fill_chunk, DIM],
            BF16_FORM.roundtrip(&fast_floats(fill_chunk * DIM, seed, 0.25)),
        );
        let fill_swa = Tensor::f32(vec![fill_chunk, 1, DIM], fill_kv.floats().unwrap().to_vec());
        let f_ins = [
            fill_q.clone(),
            fill_swa,
            fill_kv,
            fill_ids.clone(),
            fill_sl.clone(),
            fill_ps.clone(),
        ];
        let mut r = opened(fill_plan.clone(), settings, std::slice::from_ref(&sinks));
        fill_kv_runner(r.as_mut(), fill_da, regime.cap, fill_chunk, &f_ins);
        pool.push(r);

        let (_, q_g) = make_q(vec![regime.rows, 64, DIM], seed + 1, true);
        let kv_r = BF16_FORM.roundtrip(&fast_floats(regime.rows * DIM, seed + 2, 0.25));
        let ids_v = make_ids(&pos_vec, topk_u, 1, false, seed + 3);
        if pi == 0 {
            for (r_idx, &p) in pos_vec.iter().enumerate() {
                let klen = p + 1;
                let n_swa = (klen as usize).min(win_u);
                let n_comp = ids_v[r_idx * topk_u..(r_idx + 1) * topk_u]
                    .iter()
                    .filter(|&&j| j < klen)
                    .count();
                active_keys += n_swa + n_comp;
            }
        }
        pool_ins.push([
            q_g,
            Tensor::f32(vec![regime.rows, 1, DIM], kv_r.clone()),
            Tensor::f32(vec![regime.rows, DIM], kv_r),
            Tensor::u32(vec![regime.rows, topk_u], ids_v),
            Tensor::u32(vec![regime.rows], vec![0u32; regime.rows]),
            Tensor::u32(vec![regime.rows], pos_vec.clone()),
        ]);
    }
    let total_flops = (active_keys as f64) * 64.0 * 4.0 * (DIM as f64);
    let kv_mb = (regime.cap * DIM * 2 * 2) as f64 / 1e6;
    let q_mb = (regime.rows * 64 * DIM * 2) as f64 / 1e6;
    let pool_mb = (regime.pool_size as f64) * (kv_mb + q_mb);
    println!(
        "\n=== {} (rows={}, win={}, topk={}, cap={}, pool={} runners, {:.0} MB, {}ms preheat) ===",
        regime.label,
        regime.rows,
        regime.window,
        regime.topk,
        regime.cap,
        regime.pool_size,
        pool_mb,
        PREHEAT_MS
    );

    let (mut w3_ms, mut w4_ms) = (0.0f64, 0.0f64);
    let mut base_out: Option<Vec<f32>> = None;

    for arm in ARMS {
        let dev = arm_dev(base, "paged", true, arm.knobs);
        let plan = lower(
            &g,
            0,
            &[(Rows, regime.rows as u64), (Context, cfg.cap)],
            &dev,
        )
        .unwrap();
        check_entry(&plan, arm.entry, &format!("{} {}", regime.label, arm.tag));
        let da_step_info = rule_step(&plan, RULE, Some(RULE));
        let splits = da_step_info.kernel.sizes()[5];
        let smem = da_step_info.kernel.needs().group_bytes;
        let range = da_range(&plan);
        let out_slot = plan.outputs[0].slot;

        for (r, ins) in pool.iter_mut().zip(&pool_ins) {
            r.replan(&plan).unwrap();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            r.feed(&views).unwrap();
            r.submit(range.clone()).unwrap();
        }
        let occ = pool[0].step_attrs(range.start).map_or(String::new(), |a| {
            format!(" r={} c={}", a.regs, a.ctas_per_sm)
        });
        let got0 = to_f32(&pool[0].read(out_slot).unwrap());
        let p_str = if let Some(ref b) = base_out {
            let (mad, cos) = diff_cos(&got0, b);
            assert!(
                cos >= 0.9995 && mad < 1.0e-2,
                "{} {}: mad={mad:.3e} cos={cos:.6}",
                regime.label,
                arm.tag
            );
            format!("mad={mad:.2e} cos={cos:.6}")
        } else {
            base_out = Some(got0);
            String::from("baseline")
        };

        // Lock GPU boost clocks before measuring this arm.
        preheat_gpu(pool[0].as_mut(), &range);

        let mut times = Vec::with_capacity(regime.iters);
        for it in 0..regime.iters {
            let r = &mut pool[it % regime.pool_size];
            let t0 = Instant::now();
            let gpu_s = r.clocked(range.clone()).unwrap();
            let ms = gpu_s.unwrap_or_else(|| t0.elapsed().as_secs_f64()) * 1e3;
            times.push(ms);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med = times[regime.iters / 2];
        let min = times[0];

        let rep_str = if range.len() == 1 {
            let mut reps = [0.0f64; 3];
            for slot in &mut reps {
                *slot = pool[0].repeat(range.start, regime.repeat_n).unwrap() * 1e3;
            }
            reps.sort_by(|a, b| a.total_cmp(b));
            format!("rep={:6.3}ms", reps[1])
        } else {
            String::from("rep=   n/a")
        };

        if arm.entry == "dual_tx_32_bk64" {
            w3_ms = med;
        } else if arm.entry == "dual_tx_64_bk64_u16" {
            w4_ms = med;
        }
        let tflops = total_flops / (med * 1e9);
        let vs_w3 = if w3_ms > 0.0 { w3_ms / med } else { 1.0 };
        let vs_w4 = if w4_ms > 0.0 { w4_ms / med } else { 1.0 };
        println!(
            "  {:<9} {:<20} sm={smem:5} sp={splits}{occ} clk={med:6.3}ms min={min:6.3}ms {rep_str} {tflops:5.1} TF/s vs_w3={vs_w3:.3}x vs_w4={vs_w4:.3}x {p_str}",
            arm.tag, arm.entry
        );
    }
}

const fn regime<'a>(
    label: &'a str,
    rows: usize,
    attn: (u32, u32),
    cap: usize,
    timing: (usize, usize, usize),
) -> BenchRegime<'a> {
    BenchRegime {
        label,
        rows,
        window: attn.0,
        topk: attn.1,
        cap,
        pos_start: (cap - rows) as u32,
        pool_size: timing.0,
        iters: timing.1,
        repeat_n: timing.2,
    }
}

fn main() {
    let settings = gpu_runs(Backend::Metal).expect("Metal GPU required for dual_tx_kbench");
    let base = Device::guess(&settings);
    assert!(
        base.platform.limits.tensor_ops,
        "Metal 4 tensor ops required on {}",
        base.platform.arch
    );
    check_quick_parity(&settings, &base);
    let regimes = [
        regime("pf128_w512_k512", 128, (512, 512), 32_768, (4, 16, 4)),
        regime("pf256_w512_k2048", 256, (512, 2048), 32_768, (4, 12, 4)),
        regime("pf2048_w512_k2048", 2048, (512, 2048), 65_536, (2, 10, 2)),
        regime("pf2048_w128_k512", 2048, (128, 512), 131_072, (2, 10, 2)),
    ];
    for reg in &regimes {
        time_regime(reg, &settings, &base);
    }
}
