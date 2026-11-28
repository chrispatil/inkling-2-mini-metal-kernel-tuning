# Per-patch results and cumulative milestones

This page is the full numerical ledger for the **39 release patches**—**36 kernel-speed patches** kept by the automated benchmark loop (out of 133 candidate runs across 31 batches) plus **3 correctness and portability fixes** kept by decision after edge-case code reviews—on an **M3 Max MacBook (64 GB)**, single stream, Inkling 2 Mini on Strata v0.2.21 (`strata-inkling` 0.1.67), SQ-20 quantised pack, DSpark off, AC power.

**Important reading rule:** every candidate patch was timed against the build it was added to (its `base` commit), **not** against stock Strata. Per-patch percentages therefore **do not add up**—each builds on a faster base, and some interact. Total gains against unmodified stock come only from the separate 10-pair stock-versus-head runs below.

---

## Cumulative stock-versus-head milestones

Every row below is an independent 10-pair alternating benchmark directly against unmodified stock Strata v0.2.21 (`--bench --prompt-ids`, chunk 512, DSpark off, single stream, AC power). The last two runs also include 1 discarded warm-up pair.

| Milestone | Head commit | Short decode (128 tok) | 10k decode (~10k tok) | 10k prefill |
|---|---|---|---|---|
| Stock baseline (quiet steady state, 2026-11-25) | stock v0.2.21 | 40.92 tok/s | 38.25 tok/s | 802.9 tok/s |
| After 3 keeps (2026-11-25) | `01300bb82` | 40.85 → 43.77 (**+7.13 ± 0.13 %**) | 38.16 → 39.25 (**+2.85 ± 0.23 %**) | 802.36 → 802.53 (+0.02 ± 0.07 %) |
| After 7 keeps | `c0647d29c` | +11.7 % | +12.4 % | flat |
| After 11 keeps | `585b3fe3b` | +18.6 % | +19.2 % | flat |
| After 25 keeps (2026-11-26) | `00c3655d7` | 40.88 → 53.28 (**+30.34 ± 0.16 %**) | 38.26 → 49.81 (**+30.18 ± 0.17 %**) | 801.9 → 875.0 (**+9.12 ± 0.31 %**) |
| After 33 keeps (2026-11-26) | `649e7b143` | 40.95 → 55.48 (**+35.5 ± 0.17 %**) | 38.27 → 51.58 (**+34.8 ± 0.19 %**) | 799.5 → 906.1 (**+13.3 ± 0.27 %**) |
| After 34 keeps (2026-11-27) | `51d8a2544` | 40.95 → 55.59 (**+35.75 ± 0.08 %**) | 38.24 → 51.65 (**+35.07 ± 0.22 %**) | 799.1 → 910.0 (**+13.88 ± 0.22 %**) |
| **Final 36 speed keeps (2026-11-27, quiet Mac)** | **`63e0b8f42`** | **40.80 → 55.40 (+35.79 ± 0.15 %)** | **38.13 → 51.32 (+34.59 ± 0.17 %)** | **800.2 → 923.9 (+15.46 ± 0.25 %)** |

*Note on patches #37–#39 (kept by decision):* `#37` (`fable-023`) and `#38` (`neon-056`) are speed-neutral and byte-identical on this Mac. `#39` (`metal: size the local K/V ring for window plus chunk (fix overwrite)`, squashing `neon-057` and `neon-059b`) has **no measurable speed cost** in a quiet 10-pair + 1 warm-up run vs `#38` (decode −0.08 ± 0.05 % short, −0.48 ± 0.37 % 10k noisy, prefill −0.05 ± 0.04 %), adds **+80 MiB** KV/slot (672 → 752 MiB at 16k, 1 slot), and intentionally changes prefill outputs past 1,024 tokens.

End-to-end through `strata serve` at temperature 1.0 (20 frozen GPQA items, DSpark off; see [How we measure speed and correctness](measurement.md#6-measuring-speculative-decoding-dspark)): **+32.9 ± 0.5 %** per-item paired decode speedup (41.25 → 54.35 tok/s token-weighted).

---

## All 36 kept patches (grouped by idea family)

Ordered by idea family (matching [README.md](../README.md)); `#NN` shows the commit sequence order in the patch series under `patches/strata-0.2.21/`. Bolded gains mark the case(s) that qualified the patch under `program.md`.

Across all 36 keeps, **prefill remained 100 % byte-identical to stock** (`prefill_kl_mean = 0`). On single-token decode, **28 of 36 keeps were bit-exact relative to their base** (including `astra-003` against stock), and **only 8 keeps reordered decode floating-point arithmetic**. At the final head `63e0b8f42`, the accumulated per-visit 99th-percentile relative L2 error against stock is **`7.72e-6`** (and **`7.35e-6`** on the 9,744..9,999 long-context window, state hash `MATCH`)—more than 5× below our `4e-5` gate cutoff.

| Patch ID (order, author) | Idea family | What it does | Paired gain vs base (5 pairs) | Bit-exact? |
|---|---|---|---|---|
| `astra-003-simd-router-selection` (#01, Astra) | Router & selection | Parallelise single-token top-8 expert selection across one SIMD lane group instead of 8 serial scans of 128 scores. | **short +1.83 ± 0.23%**; 10k +1.56 ± 0.45%; prefill -0.20 ± 0.20% (vs `490454ad8` → `c5421d555`) | Bit-exact vs stock |
| `fable-012-topk-in-gate-up` (#26, Fable) | Router & selection | Fold top-8 router selection straight into the SF4 MoE gate/up kernel on all 44 all-SF4 visits, dropping 44 barrier groups/token. | **short +0.89 ± 0.24%**; **10k +1.39 ± 0.39%**; prefill -0.13 ± 0.11% (vs `00c3655d7` → `eeb9f8724`) | Bit-exact vs base (prefill & decode) |
| `astra-034-parallel-plan-count` (#12, Astra) | Router & selection | Count routing pairs once into a 128-bin threadgroup histogram in multi-row prefill MoE planners instead of per-expert scans. | short +0.15 ± 0.17%; 10k +0.23 ± 0.17%; **prefill +1.68 ± 0.25%** (vs `585b3fe3b` → `11ee0f32c`) | Bit-exact vs base (prefill & decode) |
| `neon-012-mpp-plan-parallel-scatter` (#22, Neon) | Router & selection | Replace serial 128×P scatter in the prefill MoE planner with single-pass cooperative atomic scatter. *Quiet 10-pair re-check: +1.71 ± 0.64 % prefill (pooled +1.78 ± 0.37 %).* | short -0.07 ± 0.10%; 10k -0.25 ± 0.20%; **prefill +1.81 ± 0.46%** (vs `d88ef1cd0` → `88de6443a`) | Bit-exact vs base (prefill & decode) |
| `astra-012-bf16-one-row-per-simd` (#03, Astra) | Dense & weight storage | Assign one BF16 dense trunk output row per SIMD group instead of four, 4×ing independent SIMD groups. | **short +0.93 ± 0.11%**; 10k +0.85 ± 0.11%; prefill +0.02 ± 0.03% (vs `a7e38156b` → `01300bb82`) | Bit-exact vs base (prefill & decode) |
| `astra-013r-coop-f32-small-gemv` (#06, Astra) | Dense & weight storage | Use four cooperating SIMD groups per row for small F32 router and controller-down GEMVs (rebased from `astra-013`). *Later superseded at runtime on this pack by `astra-020`'s BF16 views, which keep this cooperative layout.* | **short +2.51 ± 0.08%**; **10k +2.88 ± 0.20%**; prefill +0.04 ± 0.03% (vs `428bf16d0` → `cb6933f11`) | Reorders decode FP32 (prefill bit-exact; head p99 `5.89e-06`) |
| `astra-020-coop-lossless-bf16-views` (#08, Astra) | Dense & weight storage | Pack provably BF16-exact F32 router/controller matrices as lossless BF16 views at load time (~74.6 MB), keeping `013r`'s 128-thread layout (idea from `inky`). | **short +1.13 ± 0.06%**; **10k +1.20 ± 0.12%**; prefill -0.44 ± 0.41% (vs `c0647d29c` → `d2e1d988a`) | Bit-exact vs base (prefill & decode) |
| `neon-003-mpp-gemm-ctrl-dn-tile` (#18, Neon) | Dense & weight storage | Use Strata's 16×64 tile instead of 64×64 for narrow (`N ≤ 64`) prefill controller GEMMs (32 vs 8 threadgroups on 40 cores). | short -0.09 ± 0.09%; 10k +0.12 ± 0.19%; **prefill +0.53 ± 0.06%** (vs `f88008bbb` → `c319a335b`) | Bit-exact vs base (prefill & decode) |
| `astra-008-split-single-row-attn` (#02, Astra) | Attention | Always use 8-way split-K attention for single-row decode below position 256 (64 vs 24 threadgroups). | **short +3.98 ± 0.24%**; 10k -0.06 ± 0.05%; prefill -0.08 ± 0.09% (vs `66db4888b` → `a7e38156b`) | Reorders decode FP32 (prefill bit-exact; head p99 `3.44e-07`) |
| `astra-011r-sixteen-attn-splits` (#04, Astra) | Attention | Double single-row split-K attention partitions from 8 to 16 (128 threadgroups, shorter serial key loops). *Quiet 10-pair re-measure vs `01300bb82`: short +0.09 ± 0.28 %, 10k +4.70 ± 0.09 %, prefill −0.15 ± 0.16 % (initial −1.50 % short was browser noise).* | short -1.50 ± 0.53%; **10k +3.87 ± 0.59%**; prefill -0.40 ± 0.61% (vs `01300bb82` → `fddb1fee7`) | Reorders decode FP32 (prefill bit-exact; head p99 `3.61e-07`) |
| `astra-026-simd-attn-part-merge` (#10, Astra) | Attention | Parallelise the 16-way split-K attention partition merge with SIMD shuffles and `simd_sum`. | short +0.32 ± 0.14%; **10k +0.39 ± 0.12%**; prefill -0.24 ± 0.30% (vs `cb862e415` → `1557303c1`) | Reorders decode FP32 (prefill bit-exact; head p99 `5.88e-06`) |
| `astra-029-register-rel-query` (#11, Astra) | Attention | Keep relative-query coordinates in registers across the split-K key loop instead of reading threadgroup memory. | short +0.06 ± 0.16%; **10k +0.67 ± 0.04%**; prefill -0.12 ± 0.03% (vs `1557303c1` → `585b3fe3b`) | Bit-exact vs base (prefill & decode) |
| `neon-004-mpp-attn-far-relpos-fastpath` (#19, Neon) | Attention | Precompute constant far relative-position bias (~80 % of global prefill K-blocks) and skip no-op softmax rescales. | short +0.13 ± 0.04%; 10k -0.06 ± 0.18%; **prefill +0.77 ± 0.03%** (vs `c319a335b` → `4e2f43469`) | Bit-exact vs base (prefill & decode) |
| `neon-014-mpp-attn-global-bq64` (#23, Neon) | Attention | Add a 64×64 query-tile kernel (`BQ=64`) for global prefill attention, halving K/V staging reads. | short -0.06 ± 0.08%; 10k +0.15 ± 0.31%; **prefill +0.43 ± 0.07%** (vs `88de6443a` → `a2cd773ca`) | Bit-exact vs base (prefill & decode) |
| `neon-043-mpp-attn-local-interior-fast` (#34, Neon) | Attention | Add a branchless unmasked-interior fast path (~88 % of blocks) for local sliding-window prefill attention reading from L1. | short -0.07 ± 0.07%; 10k -0.30 ± 0.28%; **prefill +0.61 ± 0.08%** (vs `649e7b143` → `51d8a2544`) | Bit-exact vs base (prefill & decode) |
| `astra-023-attnres-pair-groups` (#09, Astra) | Depth mixing & wide ops | Split single-row AttnRes mixing into one threadgroup per `(state, query)` pair, adding grid parallelism across all 120 calls/token. | **short +4.59 ± 0.24%**; **10k +3.78 ± 0.04%**; prefill +0.02 ± 0.07% (vs `d2e1d988a` → `cb862e415`) | Bit-exact vs base (prefill & decode) |
| `fable-002-mix-saved-scores-early` (#14, Fable) | Depth mixing & wide ops | Score saved AttnRes states one barrier group earlier and split scratch so mixes overlap, cutting ~136 serial barrier groups/token. | **short +2.72 ± 0.05%**; **10k +2.37 ± 0.11%**; prefill +0.12 ± 0.14% (vs `a7959dd87` → `797ad0453`) | Bit-exact vs base (prefill & decode) |
| `fable-005-wide-rms-norm` (#17, Fable) | Depth mixing & wide ops | Widen single-row RMSNorm from 256 to 1,024 threads (at most 3 elements/thread instead of 9). | **short +0.82 ± 0.07%**; **10k +1.08 ± 0.17%**; prefill +0.24 ± 0.05% (vs `5883e4b92` → `f88008bbb`) | Reorders decode FP32 (prefill bit-exact; head p99 `6.37e-06`) |
| `fable-006-wide-mix-apply` (#21, Fable) | Depth mixing & wide ops | Widen single-row AttnRes mix-apply (97 calls/token) from 256 to 1,024 threads. | **short +2.34 ± 0.48%**; **10k +1.98 ± 0.13%**; prefill -0.05 ± 0.15% (vs `c7aa47b6f` → `d88ef1cd0`) | Reorders decode FP32 (prefill bit-exact; head p99 `8.17e-06`) |
| `fable-010-wide-kernels-simd-partials` (#24, Fable) | Depth mixing & wide ops | Replace 32-step serial threadgroup-memory partial sums in both 1,024-thread kernels with one `simd_sum`. | **short +0.97 ± 0.08%**; **10k +0.57 ± 0.17%**; prefill +0.01 ± 0.18% (vs `a2cd773ca` → `91c2c8460`) | Reorders decode FP32 (prefill bit-exact; head p99 `7.80e-06`) |
| `neon-016-attnres-fused-state-pass` (#27, Neon) | Depth mixing & wide ops | Invert multi-row prefill AttnRes loops so each state vector is read once across all queries (cutting up to 88 barriers to 2–3). | short +0.07 ± 0.09%; 10k -0.30 ± 0.60%; **prefill +0.71 ± 0.15%** (vs `eeb9f8724` → `274f004c6`) | Bit-exact vs base (prefill & decode) |
| `astra-005r2-fuse-sconv-kv-store` (#05, Astra) | Kernel fusion | Fuse single-token K/V short convolutions, normalisation, and KV-cache writes (removes 96 dispatches and 48 barrier groups/token). | **short +0.97 ± 0.07%**; **10k +0.82 ± 0.11%**; prefill +0.62 ± 0.48% (vs `fddb1fee7` → `5035fbc12`) | Bit-exact vs base (prefill & decode) |
| `astra-018-fused-sf4-down-post` (#07, Astra) | Kernel fusion | Fuse SF4 MoE down-projection, 8-expert weighted sum, and post-convolution (removes 44 barrier groups and 72 KiB traffic/visit). | short +1.09 ± 0.98%; **10k +1.02 ± 0.24%**; prefill -0.38 ± 0.70% (vs `cb6933f11` → `c0647d29c`) | Bit-exact vs base (prefill & decode) |
| `fable-003-wo-sconv-res-one-dispatch` (#15, Fable) | Kernel fusion | Fuse attention output projection (`wo`), ShortConv, residual add, and block save (removes 48 dispatches and 48 barrier groups). | **short +0.56 ± 0.08%**; **10k +0.78 ± 0.10%**; prefill -0.10 ± 0.07% (vs `797ad0453` → `a26f93f55`) | Bit-exact vs base (prefill & decode) |
| `fable-004-ctrl-cat-down-one-dispatch` (#16, Fable) | Kernel fusion | Fuse loop-controller concat/RMS and rank-64 down projection (removes 96 dispatches and 48 barrier groups/token). | **short +0.76 ± 0.05%**; **10k +1.61 ± 0.21%**; prefill +0.10 ± 0.06% (vs `a26f93f55` → `5883e4b92`) | Bit-exact vs base (prefill & decode) |
| `fable-011-ctrl-down-rms-from-apply` (#25, Fable) | Kernel fusion | Have unnormed mix-apply write its inverse-RMS scalar to scratch so `fable-004`'s controller-down skips recomputing it. | short +0.21 ± 0.16%; **10k +0.36 ± 0.08%**; prefill +0.14 ± 0.21% (vs `91c2c8460` → `00c3655d7`) | Reorders decode FP32 (prefill bit-exact; head p99 `7.72e-06`) |
| `neon-028-mpp-ctrl-cat-rms-f16` (#31, Neon) | Kernel fusion | Fuse prefill controller concat+RMS directly into FP16 staging (~1.0 GB/chunk traffic and 48 barriers removed). | short +0.01 ± 0.17%; 10k -0.23 ± 0.27%; **prefill +0.70 ± 0.09%** (vs `27aa89870` → `08d4e004b`) | Bit-exact vs base (prefill & decode) |
| `neon-030-mpp-fuse-qrsg-clip-prep` (#32, Neon) | Kernel fusion | Fuse prefill Q/R/sinks/gate split, L2 clip/tau, and attention prep (~680 MB/chunk and 96 barriers removed). | short +0.02 ± 0.10%; 10k -0.67 ± 0.26%; **prefill +0.67 ± 0.01%** (vs `08d4e004b` → `d0f25b1be`) | Bit-exact vs base (prefill & decode) |
| `neon-031-mpp-fuse-sconv-res-add` (#33, Neon) | Kernel fusion | Fuse prefill 4-tap ShortConv with residual add and block save (~900 MB/chunk and ~104 barriers removed). | short -0.23 ± 0.14%; 10k -1.62 ± 0.95%; **prefill +0.57 ± 0.14%** (vs `d0f25b1be` → `649e7b143`) | Bit-exact vs base (prefill & decode) |
| `neon-006-moe-8row-bucket` (#20, Neon) | MoE & weight unpacking | Add native 8-row (`TM=8`) prefill MoE tile bucket so 1–8 token experts stop running half-empty 16-row tiles. | short +0.01 ± 0.13%; 10k -0.64 ± 0.19%; **prefill +2.96 ± 0.18%** (vs `4e2f43469` → `c7aa47b6f`) | Bit-exact vs base (prefill & decode) |
| `neon-018-mpp-mx8-e4m3-lut` (#28, Neon) | MoE & weight unpacking | Replace branchy per-byte E4M3 dequant ALU in prefill with an exact 256-entry constant lookup table. | short +0.11 ± 0.13%; 10k -0.72 ± 0.73%; **prefill +0.50 ± 0.05%** (vs `274f004c6` → `1a65e18e7`) | Bit-exact vs base (prefill & decode) |
| `neon-023-mpp-sf4-2lane-half-decode` (#30, Neon) | MoE & weight unpacking | Use table-free 2-lane FP16 bit-placement for SF4 E2M1 dequant in prefill MoE (verified 0/40,000 diffs). | short +0.22 ± 0.19%; 10k +1.21 ± 0.82%; **prefill +0.71 ± 0.18%** (vs `fec0405d1` → `27aa89870`) | Bit-exact vs base (prefill & decode) |
| `neon-052-moe-small-8-16-sg2` (#35, Neon) | MoE & weight unpacking | Run 8-row and 16-row prefill MoE buckets with 2 SIMD groups (64 threads) instead of 4, doubling MMA tiles/SG and halving barriers. | short +0.02 ± 0.18%; 10k +0.04 ± 0.39%; **prefill +0.74 ± 0.06%** (vs `51d8a2544` → `168648a28`) | Bit-exact vs base (prefill & decode) |
| `neon-053-moe-32row-sg2-64t` (#36, Neon) | MoE & weight unpacking | Extend the same 2-SIMD-group (64-thread) schedule to the 32-row prefill MoE bucket. | short -0.07 ± 0.18%; 10k +0.41 ± 0.40%; **prefill +0.61 ± 0.14%** (vs `168648a28` → `63e0b8f42`) | Bit-exact vs base (prefill & decode) |
| `fable-001-reuse-m1-dispatch-list` (#13, Fable) | Host & submission | Cache and reuse the single-token Metal dispatch list between steps (keyed on 7 step flags; stores work structure, not results). | **short +1.07 ± 0.13%**; 10k +0.41 ± 0.36%; prefill -0.47 ± 0.29% (vs `11ee0f32c` → `a7959dd87`) | Bit-exact vs base (prefill & decode) |
| `fable-017-commit-head-while-encoding` (#29, Fable) | Host & submission | Split single-token Metal submission in `mtl_rt.mm` into two command buffers so the GPU runs the first ~64 dispatches while CPU encodes the rest (ideas from `llama.cpp`, `MLX`, `candle`, Strata `hy4flash`). | **short +2.53 ± 0.18%**; **10k +3.25 ± 0.18%**; prefill +0.10 ± 0.03% (vs `1a65e18e7` → `fec0405d1`) | Bit-exact vs base (prefill & decode) |

---

## Fixes kept by decision (patches #37–#39)

These three patches came out of our post-loop edge-case code reviews rather than the speed keep rule (patches `#37` and `#38` are speed-neutral by design; `#39` fixes a pre-existing stock Strata Metal bug).

| Patch ID (order, author) | Category | What it fixes | Measured speed vs base (5 pairs) | Output identity |
|---|---|---|---|---|
| `fable-023-commit-nil-checks` (#37, Fable) | Robustness fix | Fail loudly if Metal returns a nil command buffer or compute encoder (both `fable-017`'s two-buffer path and stock's one-buffer path) instead of reporting a half-executed token as done. | short −0.08 ± 0.28 %; 10k +0.56 ± 0.47 % (noisy); prefill +0.05 ± 0.14 % (vs `63e0b8f42` → `806498f20` release) | Byte-identical to `#36` (prefill & decode) |
| `neon-056-pf64-max-threads-guard` (#38, Neon) | Portability fix | Guard both `pf64` 64-query global attention dispatch sites with `max_threads >= 256`, falling back to the 32-query kernel on smaller GPUs. | short −0.03 ± 0.05 %; 10k +0.41 ± 0.39 %; prefill +0.25 ± 0.17 % (vs `806498f20` → `138df7880` release) | Byte-identical to `#37` on M3 Max |
| `0039-metal-size-the-local-K-V-ring-for-window-plus-chunk-.patch` (`neon-057` + `neon-059b`, #39, Neon) | Stock bug fix | Fix stock Strata v0.2.21 Metal's local-attention 1,024-row ring overwrite past position 1,024 (issue `#7024`; page-rounded ring sizing and per-slot batch split following upstream PR `#7098` by Grasseed: `1,536` rows at default 512 chunk, ring index hoisted out of hot attention loops, plus DSpark SWA rings). Adds +80 MiB KV/slot (672 → 752 MiB at 16k, 1 slot). | Quiet 10-pair vs `#38`: short −0.08 ± 0.05 %; 10k −0.48 ± 0.37 % (noisy); prefill −0.05 ± 0.04 % — **no measurable cost** | Byte-identical to earlier 2,048-row fix on all dumps; one-token decode & rows 0–1,023 byte-identical to stock; **intentionally fixes prefill > 1,024** |

---

## What did not get kept (97 other candidate runs)

Failed and reverted experiments are first-class results: they tell us where the M3 Max GPU is already at its hardware limit and keep future tuning from repeating dead ends.

Out of 133 real candidate runs (excluding 10 phase-2 calibration patches):
- **36 kept** (14 Neon, 12 Astra, 10 Fable).
- **83 reverted** — 78 passed the correctness gate but were slower, flat, or below the keep floor; 3 failed `git apply` (needed rebasing after an earlier keep); 1 failed C++/Objective-C compilation (`fable-015`, Objective-C `id` keyword clash); 1 failed `msl_check` (`neon-024`, Metal `matmul2d` requires `M` divisible by 8).
- **13 routed to `noisy-revisit`** — flagged by our automated noise detector (`SE > 0.40 %` or base CV `> 1.0 %`) so genuine ideas were not silently discarded during background macOS bursts.
- **1 held (`held-prefill-changed`)** — `neon-005-splitk-4key-block-softmax`, whose decode passed the per-visit check cleanly but touched prefill bytes because Strata's split-K kernel also runs on multi-row chunks (and it ran −0.33 % slower anyway).
- **0 failed the decode per-visit math gate** — every non-bit-exact candidate stayed safely within the `4e-5` p99 / `3e-3` max bounds.

<details>
<summary>Notable failures and regressions that shaped our understanding</summary>

| Candidate | Idea family | Measured vs base | Why it failed / what it taught us |
|---|---|---|---|
| `astra-021-sf4-gate-shuffle-lut` | MoE & weight unpacking | Short **−10.07 ± 0.13 %**, 10k **−9.78 ± 0.04 %** | Replacing constant-table lookups with SIMD shuffle LUTs crushed decode SF4 throughput—decode MoE sits on a tight compute/issue edge. |
| `astra-007-sf4-register-decode` | MoE & weight unpacking | Short **−6.20 ± 0.20 %**, 10k **−6.18 ± 0.08 %** | Table-free bit math hurt decode SF4 sharply, in stark contrast to prefill (`neon-023`, +0.71 %) where ALU latency dominates. |
| `fable-020-unroll-fixed-trip-loops` | MoE & weight unpacking | Short **−5.64 ± 0.06 %**, 10k **−5.39 ± 0.46 %** | Unrolling fixed-trip loops hurt register pressure/occupancy; proved SF4 decode is sensitive to code form, not purely bandwidth-bound. |
| `neon-009-moe-bankfree-coalesced-sf4` | MoE & weight unpacking | Prefill **−3.87 ± 0.06 %** | Swizzled shared-memory layout added more address math than bank-conflict overhead it saved. |
| `fable-013-splitk-kv-clip-one-dispatch` | Kernel fusion | 10k **−1.98 ± 0.26 %** | Folding K/V conv and Q/R clip into split-K attention bloated the hot long-context loop. |
| `neon-020-splitk-m1-8sg-256t` | Attention | Short −0.72 %, 10k **−1.83 ± 0.12 %** | Doubling split-K threadgroup size from 128 to 256 threads lowered occupancy on M3 Max. |
| `neon-021-mpp-attn-local-gqa3` | Attention | Prefill **−1.81 ± 0.11 %** | Packing 3 GQA query heads per tile in local prefill attention increased register pressure and slowed down. |
| `astra-016-lossless-bf16-linear-views` | Dense & weight storage | Short −1.05 %, 10k **−1.62 ± 0.26 %** | First lossless BF16 test dropped `013r`'s 4-SIMD-group cooperation—halving bytes still loses if you give up thread parallelism. Fixing that won +1.13/+1.20 % in `astra-020`. |
| `neon-010-splitk-global-32splits` & `astra-019` (64 splits) | Attention | 10k **−0.90 %** (32) / **−0.89 %** (64) | Going past 16 split-K partitions hurt, and dropping to 8 (`fable-019`, −0.28 % short) also hurt—confirming 16 splits is the M3 Max sweet spot. |
| `neon-005-splitk-4key-block-softmax` | Attention | Short −0.33 %, `held-prefill-changed` | Only candidate held by the prefill lock; caught unintended prefill-path impact automatically. |
| `neon-bundle-032-037-047` (2 runs) | Attention / fusion | Prefill −1.21 % (noisy) / +0.13 ± 0.23 % (noisy) | Bundling three clean sub-floor prefill wins (+0.17, +0.25, +0.18 %) did not clear noise in two attempts; closed. |

The full 122-candidate public scoreboard lives in [results/scoreboard.tsv](../results/scoreboard.tsv) (with column notes in [results/README.md](../results/README.md)).

</details>
