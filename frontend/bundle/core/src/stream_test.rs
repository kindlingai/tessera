use crate::stream::{Loaded, Pager, each_parallel};
use crate::{Failure, Stream, Weights};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tessera_engine::form::BF16_FORM;
use tessera_engine::progress::{Event, Progress, Report, State};
use tessera_engine::{Weight, WeightShare};

struct DummyStream(usize);

impl Stream for DummyStream {
    fn stream(
        &self,
        _shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        for i in 0..self.0 {
            take(i as u32, Weight::Packed(BF16_FORM, vec![i as u8; 8]))?;
        }
        Ok(())
    }
}

#[test]
fn parallel_order_and_pager() {
    let mut order = Vec::new();
    each_parallel(
        16,
        4,
        |at| {
            Ok(Loaded::from_weight(Weight::Packed(
                BF16_FORM,
                vec![at as u8; 4],
            )))
        },
        |at, item| {
            let Weight::Packed(_, bytes) = item.into_weight() else {
                panic!("expected packed weight");
            };
            assert_eq!(bytes, vec![at as u8; 4]);
            order.push(at);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(order, (0..16).collect::<Vec<_>>());

    let err = each_parallel(
        8,
        4,
        |at| match at {
            3 => Err("boom".into()),
            _ => Ok(Loaded::from_weight(Weight::Packed(BF16_FORM, vec![0; 4]))),
        },
        |_, _| Ok(()),
    );
    assert!(err.is_err());

    struct Log(Mutex<Vec<(String, State, u64)>>);
    impl Report for Log {
        fn report(&self, e: &Event) {
            self.0
                .lock()
                .unwrap()
                .push((e.name.to_string(), e.state, e.done));
        }
    }
    let log = Arc::new(Log(Mutex::new(Vec::new())));
    let progress = Progress::new(log.clone());
    let weights = Weights::Streamed(Box::new(DummyStream(6)));
    let mut got = Vec::new();
    std::thread::scope(|scope| {
        let mut pager = Pager::spawn(scope, &weights, vec![None; 6], &progress, 6).unwrap();
        let _ = pager
            .step_idle(Duration::from_millis(50), |at, _| -> Result<(), Failure> {
                got.push(at);
                Ok(())
            })
            .unwrap();
        pager
            .drain_all(|at, _| -> Result<(), Failure> {
                got.push(at);
                Ok(())
            })
            .unwrap();
        assert!(pager.is_done());
    });
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5]);
    let events = log.0.lock().unwrap();
    assert!(
        events
            .iter()
            .any(|(n, s, d)| n == "weights" && *s == State::Done && *d == 6)
    );
    assert!(
        events
            .iter()
            .any(|(n, s, _)| n == "read" && *s == State::Done)
    );
}
