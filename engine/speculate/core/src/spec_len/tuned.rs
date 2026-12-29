//! Runtime knob overrides applied to a boot `SpecLen` policy.

use super::length::{ADAPTIVE, FIXED, LENGTHS, SKIP_MAX, SKIP_MIN, ZERO_STREAK_SKIP};
use super::{MAX_K, SpecLen};
use tessera_engine_comm::{Reader, Writer};

/// Default cross-stream row auction fairness exponent in milli (`500` = `sqrt`).
pub const DEFAULT_AUCTION_FAIR: usize = 500;
/// Maximum chained cached-KV draft blocks per round.
pub const MAX_DRAFT_CHAIN: usize = 6;

/// Tunable cooldown thresholds for `k = 0` skip-drafting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkipCfg {
    pub min: usize,
    pub max: usize,
    pub zero_streak: u8,
}

impl Default for SkipCfg {
    fn default() -> Self {
        Self {
            min: SKIP_MIN,
            max: SKIP_MAX,
            zero_streak: ZERO_STREAK_SKIP,
        }
    }
}

impl SpecLen {
    /// Derives a live `SpecLen` from this boot policy and `knob`.
    pub fn tuned(&self, knob: &dyn Fn(&str, &str) -> Option<usize>) -> Self {
        self.tuned_with_cap(knob, None)
    }

    /// Derives live `SpecLen`, raising `max_k` for `draft_chain > 1`.
    pub fn tuned_with_cap(
        &self,
        knob: &dyn Fn(&str, &str) -> Option<usize>,
        block_k: Option<usize>,
    ) -> Self {
        self.tuned_with_wide_cap(knob, block_k, block_k)
    }

    /// Derives live `SpecLen` with wide Pass-1 and narrow chain steps.
    pub fn tuned_with_wide_cap(
        &self,
        knob: &dyn Fn(&str, &str) -> Option<usize>,
        first_k: Option<usize>,
        step_k: Option<usize>,
    ) -> Self {
        let mut out = self.clone();
        let chain = knob("spec", "draft_chain")
            .unwrap_or(1)
            .clamp(1, MAX_DRAFT_CHAIN);
        let upper = if chain > 1 {
            let step = step_k.unwrap_or(self.max_k);
            let first = first_k.unwrap_or(step);
            self.max_k
                .max(first.saturating_add(step.saturating_mul(chain - 1)))
                .min(MAX_K)
        } else {
            self.max_k
        };
        if let Some(k) = knob("spec", "max_k").filter(|&k| k > 0) {
            out.max_k = k.min(upper);
        } else if chain > 1 {
            out.max_k = upper;
        }
        match knob("spec", "draft_mode").unwrap_or(0) {
            2 => {
                out.length = FIXED;
                out.allow_zero = false;
                out.conf_prior = false;
                out.levels = LENGTHS[FIXED].levels(out.max_k);
            }
            3 => {
                out.length = ADAPTIVE;
                out.conf_prior = true;
                out.allow_zero = true;
                out = out.with_fine_levels();
            }
            4 => {
                out.length = ADAPTIVE;
                out.conf_prior = true;
                out.allow_zero = false;
                out = out.with_fine_levels();
            }
            _ => {
                if out.max_k > self.max_k {
                    if out.length == FIXED {
                        out.levels = LENGTHS[FIXED].levels(out.max_k);
                    } else if out.block_draft {
                        out = out.with_fine_levels();
                    } else {
                        out.levels = LENGTHS[ADAPTIVE].levels(out.max_k);
                    }
                } else if out.max_k != self.max_k {
                    let filtered: Vec<usize> = self
                        .levels
                        .iter()
                        .copied()
                        .filter(|&k| k >= 1 && k <= out.max_k)
                        .collect();
                    out.levels = if filtered.is_empty() {
                        vec![out.max_k]
                    } else {
                        filtered
                    };
                }
            }
        }
        out.lp_scale_milli = knob("spec", "lp_scale")
            .unwrap_or(self.lp_scale_milli as usize)
            .clamp(250, 4000) as u32;
        out.marginal_lambda_milli = knob("spec", "marginal_lambda")
            .unwrap_or(self.marginal_lambda_milli as usize)
            .clamp(250, 4000) as u32;
        out.root_skip_conf_milli = knob("spec", "root_skip_conf")
            .unwrap_or(self.root_skip_conf_milli as usize)
            .min(950) as u32;
        out.auction_fair_milli = knob("spec", "auction_fair")
            .unwrap_or(self.auction_fair_milli as usize)
            .min(1000) as u32;
        out.auction_max_rows = knob("spec", "auction_max_rows")
            .unwrap_or(self.auction_max_rows)
            .min(1_048_576);
        if let Some(prior) = knob("spec", "cal_prior") {
            out.prior = prior as f64 / 1000.0;
        }
        if let Some(decay) = knob("spec", "cal_pos_decay") {
            out.pos_decay = decay as f64 / 1000.0;
        }
        let smin = knob("spec", "skip_min")
            .unwrap_or(self.skip.min)
            .clamp(1, 64);
        let smax = knob("spec", "skip_max")
            .unwrap_or(self.skip.max)
            .clamp(smin, 256);
        let streak = knob("spec", "zero_streak")
            .unwrap_or(usize::from(self.skip.zero_streak))
            .clamp(1, 64) as u8;
        out.skip = SkipCfg {
            min: smin,
            max: smax,
            zero_streak: streak,
        };
        out
    }

    /// Marginal-lambda-adjusted expected tokens and tokens per ms.
    pub fn marginal_rate(&self, k: usize, lp: Option<&[f32]>, drafted: usize) -> (f64, f64) {
        if self.marginal_lambda_milli == 1000 {
            return self.ratio(k, lp, drafted);
        }
        let (e, _) = self.ratio(k, lp, drafted);
        let d0 = if drafted == 0 {
            self.zero_draft_ms()
        } else {
            self.draft_ms(drafted)
        };
        let t0 = (self.verify_ms(1) + d0).max(1e-6);
        let extra = (self.verify_ms(k + 1) - self.verify_ms(1)).max(0.0)
            + (self.draft_ms(drafted.max(k)) - d0).max(0.0);
        let lam = self.marginal_lambda_milli as f64 / 1000.0;
        (e, e / (t0 + lam * extra).max(1e-6))
    }

    /// Whether calibrated root confidence falls below `spec:root_skip_conf`.
    pub fn root_uncertain(&self, lp: Option<&[f32]>) -> bool {
        if !self.allow_zero || self.root_skip_conf_milli == 0 {
            return false;
        }
        let Some(&lp0) = lp.and_then(<[f32]>::first) else {
            return false;
        };
        !lp0.is_nan() && self.cond(1, Some(lp0)) < self.root_skip_conf_milli as f64 / 1000.0
    }

    /// Marginal verify cost scale in milli (`1000` = `1.0`).
    pub fn marginal_lambda_milli(&self) -> u32 {
        self.marginal_lambda_milli
    }

    /// Calibrated root confidence floor in milli (`0` = off).
    pub fn root_skip_milli(&self) -> u32 {
        self.root_skip_conf_milli
    }

    /// Cross-stream row auction fairness exponent in milli (`500` = `sqrt`).
    pub fn auction_fair_milli(&self) -> u32 {
        self.auction_fair_milli
    }

    /// Optional verify row budget cap (`0` = uncapped).
    pub fn auction_max_rows(&self) -> usize {
        self.auction_max_rows
    }

    pub(super) fn has_ext(&self) -> bool {
        self.marginal_lambda_milli != 1000
            || self.root_skip_conf_milli != 0
            || self.auction_fair_milli != DEFAULT_AUCTION_FAIR as u32
            || self.auction_max_rows != 0
    }

    pub(super) fn encode_ext(&self, w: &mut Writer) {
        w.u32(self.marginal_lambda_milli)
            .u32(self.root_skip_conf_milli)
            .u32(self.auction_fair_milli)
            .u32(self.auction_max_rows as u32);
    }

    pub(super) fn decode_ext(&mut self, r: &mut Reader) -> bool {
        let (Some(lam), Some(rc), Some(af), Some(mr)) = (r.u32(), r.u32(), r.u32(), r.u32()) else {
            return false;
        };
        if !(250..=4000).contains(&lam) || rc > 950 || af > 1000 || mr > 1_048_576 {
            return false;
        }
        self.marginal_lambda_milli = lam;
        self.root_skip_conf_milli = rc;
        self.auction_fair_milli = af;
        self.auction_max_rows = mr as usize;
        true
    }
}

/// Speculation knobs safe to swap without relowering or reopen.
const LIVE_SPEC: &[&str] = &[
    "headroom_rows",
    "solo_least",
    "tail_answers",
    "depth_probe",
    "suffix_min",
    "suffix_max",
    "suffix_bypass",
    "suffix_self_gap",
    "prefill_slices",
    "gumbel_coupled",
    "exact_sampled",
    "draft_temp_cap",
    "pack_prefill",
    "draft_mode",
    "draft_chain",
    "chain_conf",
    "chain_conf_mode",
    "chain_refill",
    "chain_max_batch",
    "chain_batch_conf",
    "chain_row_cap",
    "wide_conf",
    "max_k",
    "lp_scale",
    "marginal_lambda",
    "root_skip_conf",
    "auction_fair",
    "auction_max_rows",
    "cal_prior",
    "cal_pos_decay",
    "skip_min",
    "skip_max",
    "zero_streak",
];

/// Whether `spec:<name>` applies live without relowering.
pub fn is_live_spec(name: &str) -> bool {
    LIVE_SPEC.contains(&name)
}

/// Caps draft depth by active streams without timing probes.
pub fn batch_cap(policy: usize, streams: usize) -> usize {
    match (policy, streams) {
        (0, _) | (_, 0..=1) => usize::MAX,
        (_, 2) => 2,
        (_, 3) => 1,
        _ => policy - 1,
    }
}
