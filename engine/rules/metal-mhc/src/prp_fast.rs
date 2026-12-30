//! Low-M `prp_fast` fused Metal mHC shader registration and source builder.

use tessera_lower::{Backend, Source, prefixed};

mod base {
    use tessera_lower::module::{Target, Tune as RawTune};
    use tessera_lower::{Backend, Draft, Source, T, Tree};

    tessera_lower::kernel_base! {
        kernel "prp_fast";
        abstract {}
        concrete {}
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &[]
    }

    pub(super) fn raw_text(port: &Port, entry: &'static str) -> &'static str {
        match port.source(Tune(RawTune([])), entry) {
            Source::Fixed { text, .. } => text[Backend::Metal],
            _ => unreachable!(),
        }
    }

    pub fn check(tree: &Tree, _: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let _ = port.tune(&tree.knobs, &Target::NONE);
        None
    }
}

tessera_lower::kernel_module! {
    file = "hc_mix_metal/mhc/fuse/prp_fast.metal",
    base = base,
    rule = "metal_mhc_prp_fast",
}

pub(crate) fn source(use_nax: bool, entry: &'static str) -> Source {
    let combined = prefixed(
        crate::mhc_fuse::MODULE.text(),
        prefixed("\n", base::raw_text(&PORT, entry)),
    );
    let text = if use_nax {
        prefixed("// tessera:metal4\n", combined)
    } else {
        combined
    };
    Source::only(Backend::Metal, text, entry)
}
