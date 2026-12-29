//! Metal fused sqrt-softplus MoE router rule for DeepSeek-V4.1.

use tessera_composites::sqrt_route::{Ds41Route, match_sqrt_route};
use tessera_lower::module::{Module, included_text};
use tessera_lower::{Backend, Draft, Needs, T, Tree};

const ROUTE_SRC: &str = include_str!("route.metal");
const LACKS: &[Backend] = Backend::Metal.others();

static ROUTE_MODULE: Module = Module {
    krate: "metal-ds41",
    file: "route.metal",
    rule: "metal_ds41_route",
    raw: ROUTE_SRC,
    flat: included_text,
    needs: Needs::NONE,
    defines: &[],
    entries: [&[], &[]],
};

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_sqrt_route(tree, at)?;
    let kernel = Ds41Route {
        rows: m.rows,
        width: m.width,
        k: m.k,
        flags: m.flags,
        bos_token: m.bos_token,
        tok_off: m.tok_off,
        inv_temp: m.inv_temp,
        sqrt_up: m.sqrt_up,
        sqrt_dn: m.sqrt_dn,
        route_scale: m.route_scale,
        metal: true,
        name: "metal_ds41_route",
        src: ROUTE_MODULE.text(),
        entry: "metal_ds41_route",
    };
    let mut draft = Draft::new(kernel, m.reads, m.rows.most() * m.k);
    if m.write_ids {
        draft = draft.also(m.ids, m.rows.most() * m.k);
    }
    Some(vec![draft])
}

tessera_lower::rule!("metal_ds41_route", propose, lacks = LACKS);
