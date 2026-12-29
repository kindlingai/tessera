# MongrelKV v1/v2 Sparse Global KV & Hybrid Recurrent-State Hydration

## Motivation

Long-context memory systems such as Mindfall precompute compact binary KV and hybrid recurrent-state pages (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2) offline and hydrate them into serving slots at query time with zero document prompt prefill tokens.

This branch integrates the canonical `mongrelkv` Rust crate into Tessera across the engine core, scheduler, HTTP routes, and CLI serving frontend while guaranteeing zero overhead when disabled (the default).

## Architecture

### Canonical Wire Codec (Zero Duplication)
- Depends directly on the canonical `mongrelkv` Rust crate (`Cargo.toml` workspace dependency; local development uses a sibling path dependency `../mongrelkv/rust`, which should be switched to `git = "https://github.com/VisorCraft/MongrelKV"` or a crates.io release before upstream merge).
- Zero duplicated binary parsers, dequantizers, RoPE tables, or manifest/HMAC/salt verification logic inside Tessera.

### Engine Core & Graph Rewrite (`engine/hooks`, `engine/engine/forward`, `engine/engine`)
- **Opt-in `Engine::open_mongrel`:** Inspects the compiled IR graph (`inspect_graph`) to discover global vs sliding-window attention layers, KV-shared layers (`shared_from`), rotary parameters (`Stage::Rope`), GDN `Op::Delta` + 3-way `Op::Conv` layers, Mamba-2 `Op::Ssm` + 3-way `Op::Conv` layers, and unsupported stateful ops (`QSA` indexer, stateful `PLE` conv, `HCA`, `PoolKv`, `GroupIndex`).
- **Exact Empty-SWA `Role::FramePositions` Rewrite (`rewrite_swa`):** For models with sliding-window attention layers (such as Gemma 4), rewrites only SWA `Op::Attend(Mask::Back(_))`, their `Op::Append`s, and their SWA `Stage::Rope`s to read `Role::FramePositions`. Standard requests run with `swa_skip == 0` (bit-identical to `Engine::open`), while sparse global-only MKKV slots advance SWA positions from `0` via `r.position - swa_skip` with zero unpopulated SWA cells and zero backend kernel modifications. When MongrelKV is disabled, `Engine::open` performs no graph rewrite.
- **Two-Phase Atomic Hydration (`hydrate_slot`):**
  - **Phase 1 (Validate & Stage):** Enforces context bounds, complete global-layer coverage, symmetric `is_global`, all-or-zero SWA coverage (`SwaPolicy::CompactSkip` vs `SwaPolicy::Reject`), duplicate-layer rejection, finiteness checks, FP64 `PartialRopeDeltaTable` rebasing (`Gemma4Proportional`, `NeoX`, `Norm`; forbids SWA and M-RoPE rebasing), `MHSP` v1/v2 3-way conv split (`conv_q/k/v`) and `[NV, DV, DK] -> [NV, DK, DV]` GDN state transpose (independent of wire row order), `CHSP` v1/v2 3-way conv split (`conv_x/b/c`), `[H, P, N] -> [H, N, P]` Mamba-2 SSM state transpose, `layer_pattern` schedule check, and pure-NoPE (`rope_dim == 0`) preservation.
  - **Phase 2 (Atomic Commit):** Uploads all staged spans via `kv_bulk(KvBulkOp::Upload)` / `held_mut().upload_at` and updates `swa_skip[slot]` only on success; any error leaves engine slot state untouched.
- **Scheduler & Prefix-Cache Isolation (`engine/engine/batch/`):**
  - Hydrated requests allocate paged KV blocks for `[0..prefix)` before hydration, start at `fed = prefix`, never adopt from `Kept`/`KvStore`, never coalesce (`engine/hooks/src/coalesce`), never save prefix snapshots/marks, never run `Wants::EARLY`, never preempt into partial refeed, re-hydrate on `Batch::park`/`resumed`, clear `swa_skip` on slot release, and pass empty history/snapshots on retire/pause so hydrated rows cannot leak across tenants.

### HTTP Routes & Serve CLI (`frontend/settings`, `frontend/tasks`, `frontend/routes`, `frontend/serve`)
- **Disabled by Default:** Requires explicit `--enable-mongrel-kv-dir <dir>` (repeatable). Setting any `--mongrel-kv-*` policy flag or `MONGREL_KV_HMAC_KEY_HEX` without an allowlist directory, or combining MongrelKV with `--bounded-kv-*`, `--draft`, `--mtp`, `--steering-profile`, `--task live`, `--tune`, or multi-rank serving, fails closed at startup.
- **Security Hardening (`spec/SECURITY.md`):**
  - Descriptor-pinned `openat` (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`) regular-file confinement via `mongrelkv::read_confined_file` for pages, `.manifest.json`, and `.raw` sidecars.
  - `--mongrel-kv-hmac-key-file` enforces `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, regular file, owner UID match, `0600` (zero group/other permission bits), and `<= 4096` bytes; `MONGREL_KV_HMAC_KEY_HEX` is read through `tessera-frontend-settings`.
  - Auto-loads `<model>/mindfall_base_fingerprint.json` (rejecting symlinks and CLI conflicts).
  - Closed-schema `#[serde(deny_unknown_fields)] MongrelAsk` across `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`, with pre-HTTP-200 lock-free `check_page` validation, `pos_offset == 0`, multimodal/image rejection, `prompt_logprobs` rejection, `previous_response_id` rejection, `system_prompt_sha256` binding to leading text system/developer/instructions messages (unconditionally rejecting `system_prompt_sha256`-bound pages on raw `/v1/completions`), server `recall` bypass, and fail-closed rejection of all thinking/reasoning/effort/budget/`output_config`/`chat_template_kwargs` controls (even when `model.strict == false`) while suppressing server `default_effort` and `default_thinking_budget`.
  - Normative `mongrelkv:` cache-salt isolation (`try_compute_prefix_cache_isolation_salt` + `escape_salt` / `escape_cache`).

## Verification & Platform Scope

Verified on **Linux x86_64 (`TESSERA_BACKEND=cpu`, host CPU execution backend)**. CUDA, ROCm, Metal, and Intel GPU backends were **not** hardware-executed in this environment (they share the identical graph-level `Role::FramePositions` rewrite and `kv_bulk(KvBulkOp::Upload)` / `held_mut().upload_at` staging path).

### Commands & Results
- `RUSTUP_TOOLCHAIN=stable cargo fmt -p tessera-engine-hooks -p tessera-engine-forward -p tessera-engine-batch -p tessera-engine -p tessera-frontend-settings -p tessera-tasks -p tessera-routes -p tessera-serve -p tessera-parity -- --check` — PASS
- `RUSTUP_TOOLCHAIN=stable cargo clippy --no-deps -p tessera-engine-hooks -p tessera-engine-forward -p tessera-engine-batch -p tessera-engine -p tessera-frontend-settings -p tessera-tasks -p tessera-routes -p tessera-serve -p tessera-parity --all-targets -- -D warnings` — PASS (0 warnings)
- `TESSERA_BACKEND=cpu RUSTUP_TOOLCHAIN=stable cargo test -p tessera-engine-hooks -p tessera-engine-forward -p tessera-engine-batch -p tessera-frontend-settings -p tessera-tasks -p tessera-routes -p tessera-serve` — PASS (includes `tessera-engine-hooks --test mongrel_test` conformance/security/RoPE/FIFO/key-file tests, `tessera-routes` 4-endpoint HTTP security tests, and `tessera-serve` CLI startup guard tests)
- `TESSERA_BACKEND=cpu RUSTUP_TOOLCHAIN=stable cargo test -p tessera-parity --test mongrel_test` — PASS (3/3 live CPU end-to-end tests: Gemma 4 sparse `MKKV` + SWA `FramePositions` + paged `Batch` non-leakage; Qwen 3.5 `MHSP` v1 FP32 / v2 `Int8Group32` / v2 `Bf16` + reversed layer table parity vs uninterrupted reference; Nemotron-H `CHSP` v1 FP32 / v2 `Int8Group32` / v2 `Bf16` pure-NoPE parity + cross-family fail-closed)
- `TESSERA_BACKEND=cpu RUSTUP_TOOLCHAIN=stable cargo test -p tessera-engine --lib schedule_test` — PASS
- Static `lint.toml` checks (`max_file_lines <= 1000`, `max_comment_words <= 10`, semicolon rule, `crate_test_limits`, `max_module_test_percent <= 25%`, `tools/scripts/reexport-check.sh`) — PASS
