use crate::{Kernel, KernelRef, Launch, Loaded, Plan, Slot, Source, Step};
use tessera_engine_settings::ByBackend;

#[derive(Debug)]
struct Reads;

impl Kernel for Reads {
    fn name(&self) -> &'static str {
        "reads"
    }

    fn source(&self) -> Source {
        let text = ByBackend::default();
        Source::Fixed {
            text,
            entry: "reads",
        }
    }

    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

/// Weight reads report a mixed weight's exact span.
#[test]
fn weight_reads_exact() {
    let (slot, write) = (Slot::floats(1, 256), Slot::floats(2, 4));
    let step = Step {
        kernel: KernelRef::new(Reads),
        rule: "reads",
        site: None,
        reads: vec![slot],
        write,
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    };
    let mut plan = Plan::default();
    let (share, part) = (None, None);
    let bytes = Some(100);
    plan.weights.push(Loaded {
        weight: 0,
        slot,
        share,
        part,
        bytes,
    });
    assert_eq!(plan.weight_reads(&step), [100]);
}
