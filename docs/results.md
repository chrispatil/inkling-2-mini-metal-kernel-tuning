# Per-patch results and cumulative milestones

This page is the full numerical ledger for the **39 release patches**—**36 kernel-speed patches** kept by the automated benchmark loop (out of 133 candidate runs across 31 batches) plus **3 correctness and portability fixes** kept by decision after edge-case code reviews—on an **M3 Max MacBook (64 GB)**, single stream, Inkling 2 Mini on Strata v0.2.21 (`strata-inkling` 0.1.67), SQ-20 quantised pack, DSpark off, AC power.

**Important reading rule:** every candidate patch was timed against the build it was added to (its `base` commit), **not** against stock Strata. Per-patch percentages therefore **do not add up**—each builds on a faster base, and some interact. Total gains against unmodified stock come only from the separate 10-pair stock-versus-head runs below.

Measurements that sit outside the patch ledger—the release build at 32,000 tokens and with several request slots, the tuned kernels on Strata's SQ-15 pack, an experimental 8-bit trunk pack, first numbers for a port of the patches to Strata v0.2.23 (never published) and the gate results of the published series for Strata v0.2.24, the oMLX comparison, and our upstream reports—are at the end of this page under [Beyond the release loop](#results-added-since-v100).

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

---

<a id="results-added-since-v100"></a>

## Beyond the release loop: long context, request slots, SQ-15, the 8-bit trunk, oMLX, and upstream reports

The measurements in this section were made between 2026-11-27 and 2026-12-01 on the same M3 Max 64 GB, and each subsection gives its own date. DSpark is off unless a row says otherwise (the upstream `Q8_ROW` fix check deliberately turns it on for one step). None of this changes the patch series. These are separate one-off measurements, each with its own conditions; several ran on a Mac that was in normal use, and each subsection says so.

### Release build at long context (20,000 and 32,000 tokens)

Build: the 39-patch release binary (`SWA KV ring=1536`), SQ-20, `--draft off`, `--max-context 65536`, one slot, 2026-11-28. One long English prompt of 32,000 token ids; the 20,000-token prompt is its first 20,000 ids. The judge in both tests is the same build's own one-token path, which cannot overwrite a ring slot; "passes" below means against that path on this document, not against stock. The 20,000-token results use the 32,000-token one-token reference run (valid because the model only looks backwards).

Upstream `--ring-check 32` with 64-row batches (`INK_RING_CHECK_BATCH=64`), release binary:

| Prompt | Rows compared | KL median / max (all rows) | Rows ≥ 1,024: n, KL median, top-1 | Result |
|---|---:|---|---|---|
| 20,000 ids | 633 | `1.59e-4` / 0.098 | 601, `1.61e-4`, 98.5 % | **ok** |
| 32,000 ids | 1,008 | `5.22e-4` / 0.098 | 976, `5.57e-4`, 98.3 % | **ok** |

Prefill in 512-token chunks against one-token steps, 2,000 positions of the 32,000-token prompt (every 16th position; these dumps came from a build with the release's kernels plus dump hooks in the command-line front end only):

| Positions | n | KL median | KL mean | KL max | Top-1 agreement | `log p(true next token)`, chunked minus one-token |
|---|---:|---:|---:|---:|---:|---:|
| < 1,024 | 64 | `1.10e-4` | `7.9e-4` | `9.4e-3` | 100 % | −0.0017 ± 0.0042 |
| ≥ 1,024 | 1,936 | `5.32e-4` | `2.14e-3` | 0.182 | 98.3 % | −0.0026 ± 0.0020 |
| ≥ 4,096 | 1,744 | `5.73e-4` | `2.19e-3` | 0.182 | 98.4 % | −0.0027 ± 0.0022 |
| ≥ 16,384 | 976 | `1.01e-3` | `2.70e-3` | 0.182 | 98.1 % | −0.0073 ± 0.0027 |
| 20,000-id prompt, ≥ 1,024 | 1,186 | `1.71e-4` | `1.72e-3` | 0.098 | 98.5 % | +0.0004 ± 0.0026 |

- In every 1,024-position block the KL median is between `2e-7` and `2.2e-3` and top-1 agreement between 93.8 % and 100 %; there is no step at 1,024, 2,048, or any other ring boundary, and no next-token advantage for the chunked path was detected. For comparison, stock's ring overwrite measured a KL median of `0.0147` and 89.0 % top-1 in `--ring-check` at 3,072 tokens with 64-row batches (see the ring-fix table in the [README](../README.md)).
- The chunk-512 dumps are byte-identical across repeated runs (3 runs at 32,000 ids, 2 at 20,000).
- **Unexplained:** the KL median rises slowly with position (about `2e-4` below 16,000, about `1e-3` above 20,000). A steady rise is what accumulating rounding differences between two kernel paths would look like, but we have no comparison that separates that from a small remaining effect. At positions ≥ 16,384 (976 sampled positions) the chunked path predicts the next token 0.0073 ± 0.0027 nats worse (2.7 standard errors). The worst single position (20,400; KL 0.18) has the same top-1 token on both paths.
- **Not done:** comparing the last row of each 512-token chunk with the other rows (the one-token reference kept only every 16th position, and chunk-512 last rows are not among them).

### Release build with several request slots

**Correctness** (2026-11-28, SQ-20, `--draft off`). Strata's `--batch-check` on the release binary (`--parallel K --chunk 512`, a 1,500-token prompt, 65 steps; slot 0 alone against slot 0 inside a batch of K):

| K | Mean KL | Max KL | Top-1 flips | Flips where the solo top-1/top-2 gap was > 0.5 |
|---:|---:|---:|---:|---:|
| 2 | 0.001701 | 0.011952 | 3 | 0 |
| 4 | 0.001701 | 0.011952 | 3 | 0 |

The three flips are near-ties (solo gaps 0.12, 0.008, and 0.125), and K = 2 and K = 4 give identical numbers.

Mixed prompt lengths (`--parallel` 2 or 4, `--max-context 16384`, the build with dump hooks described above): a 3,072-token target prompt in slot 0 while other token sequences (300, 1,300, and 3,072 tokens) are fed through the other slots in the same batch steps. The companions are scripted (teacher-forced) token streams, looped when they run out; they do not sample their own continuations, and only slot 0's logits are recorded. This is a different experiment from `--batch-check` above and from the real concurrent requests in the throughput test below. Positions ≥ 1,024 of the target:

| Scenario | Slots | Compared with | n | KL median / mean / max | Top-1 | `log p` difference ± SE |
|---|---:|---|---:|---|---:|---:|
| Alone, chunk 64 | 1 | alone, one-token | 2,047 | `7.2e-4` / `1.9e-3` / 0.054 | 97.3 % | −0.0021 ± 0.0019 |
| Alone, chunk 256 | 1 | alone, one-token | 511 | `7.7e-4` / `1.7e-3` / 0.026 | 98.0 % | +0.0054 ± 0.0037 |
| One-token + a 300-token companion | 2 | alone, one-token | 2,047 | `3.0e-4` / `9.6e-4` / 0.046 | 98.6 % | −0.0002 ± 0.0014 |
| One-token + three companions | 4 | alone, one-token | 2,047 | byte-identical to the row above | | |
| Chunk 64 + three companions | 4 | alone, chunk 64 | 2,047 | `6.9e-4` / `1.6e-3` / 0.069 | 97.7 % | +0.0023 ± 0.0016 |
| Chunk 256 + three companions | 4 | alone, chunk 256 | 511 | `6.9e-4` / `1.7e-3` / 0.069 | 99.0 % | −0.0028 ± 0.0033 |
| 300-token target + a companion that starts 2,900 tokens in (172 tokens left) | 2 | alone, one-token | 300 | 0.0 / `3e-5` / `1.1e-3` | 100 % | +0.0002 ± 0.0004 |

Running next to other sequences changes slot 0's logits by an amount consistent with rounding (a two-row step takes a different kernel path than a one-row step): the size of the ordinary chunked-versus-one-token difference of the same prompt, with no excess detected past token 1,024. No separate reference told rounding apart from every other possible error. **Caveat:** only slot 0 was compared, against the same build alone; the outputs of slots 1–3 were not checked, three slots were not tried, and no prompt longer than 3,072 tokens was put in a multi-slot batch.

**Throughput through `strata serve`** (2026-11-28). Per configuration: start the server, one unmeasured warm-up request, then 3 rounds of N simultaneous streamed requests. Each request is a unique prompt of about 1,890 tokens (1,848 to 2,302; no prefix reuse) with 256 generated tokens at temperature 1.0, top-k 64. Server: SQ-20, `--max-context 65536`, `--draft off`, `parallel` N. Stock engine = the shipped `strata-inkling` 0.1.67 (measured at 1 and 4 only). Every cell is a mean over the 3 rounds; "slowest" and "max" are each round's slowest request, then averaged over rounds:

| Engine | `parallel` | Summed decode (tok/s) | Per request (tok/s; slowest) | Time to first token, mean / max (s) | Prefill (tok/s) | Whole round incl. prefill (tok/s) | KV cache (GiB) | Peak wired memory (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned | 1 | **56.8** | 56.8 (56.8) | 2.0 / 2.0 | 927 | 39.2 | 2.2 | 29.1 |
| Stock | 1 | 42.9 | 42.9 (42.9) | 2.4 / 2.4 | 802 | 30.9 | 2.2 | 29.2 |
| Tuned | 2 | 63.0 | 31.5 (31.5) | 6.1 / 6.2 | 613 | 35.9 | 4.5 | 31.2 |
| Tuned | 4 | **92.9** | 23.2 (21.5) | 11.1 / 11.4 | 665 | 46.3 | 8.9 | 37.8 |
| Stock | 4 | 79.2 | 19.8 (18.3) | 12.7 / 13.2 | 577 | 39.8 | 8.6 | 35.4 |
| Tuned | 8 | 93.3 | 11.7 (8.3) | 24.6 / 27.0 | 591 | 43.4 | 17.9 | 45.2 |

All timings are client-side: decode is the completion tokens minus those in the first non-empty streamed chunk, divided by first-to-last-chunk time (a chunk can hold more than one token); prefill is total prompt tokens divided by the longest time to first token (a lower bound), averaged over rounds. The single slowest first token at 8 requests was 28.5 s.

- Tuned against stock: **+32 %** decode at one request and **+17 %** summed decode at four; prefill 1.15× at both.
- Batched decode scales weakly on this workload: 56.8 → 63.0 → 92.9 → 93.3 tok/s summed for 1 / 2 / 4 / 8 requests. We did not profile why. The prompts were not the same length at every setting (mean 1,886 / 1,890 / 1,898 / 1,992 tokens), so this is the observed workload rather than a pure scaling curve.
- Several prompts prefill together at 591–665 tok/s against 927 for one, so time to first token grows faster than the number of requests. Stock shows the same shape.
- For this workload the best whole-round throughput is at `parallel` 4 (46.3 tok/s, 1.18× `parallel` 1).
- **Noise and limits:** the Mac was not quiet—`corespotlightd` at 150–220 % CPU (Spotlight indexing was on), `mediaanalysisd` around 100 %, Messages at 75–87 %, and a 14 GB download ran throughout. The summed decode rate of the three rounds of each configuration agrees within 3 % (one request: 56.7 / 56.9 / 56.8 tok/s); other figures spread more (at 8 requests the whole-round rate ranged from 42.4 to 44.1 tok/s). We guess that absolute numbers are a few percent below a quiet run; that is not a measured correction. Tuned and stock ran as separately started servers, not as alternating pairs. It is one workload: all requests start together, prompts of about 1,900 tokens, 256 generated tokens; staggered arrivals and long contexts in many slots were not measured. Sampling at temperature 1.0 means the generated text differs between runs; only speed is compared.

### Tuned kernels on Strata's SQ-15 pack

All tuning and all gates used SQ-20. On 2026-11-28 we timed Strata's released SQ-15 pack with the same paired benchmark (5 alternating pairs + 1 warm-up pair, greedy, DSpark off):

| Comparison | Short decode | 10k decode | 10k prefill |
|---|---|---|---|
| Tuned build against a stock-kernel reference build, both on SQ-15 | 48.0 → 59.9 tok/s (**+24.7 ± 0.6 %**) | 43.8 → 54.8 tok/s (**+25.0 ± 1.1 %**) | 745.4 → 832.7 tok/s (**+11.7 ± 0.5 %**) |
| SQ-15 against SQ-20, both on the tuned build | 53.4 → 61.3 tok/s (+14.7 ± 0.4 %) | 50.4 → 57.3 tok/s (+13.5 ± 1.0 %) | 899.3 → 860.4 tok/s (−4.3 ± 0.5 %) |

- The stock arm of the first row is a reference build with stock `v0.2.21` kernels, our measurement hooks, and upstream's ring fix (PR `#7098`), because the shipped engine cannot be driven by this benchmark.
- Both rows were noisier than our usual limit of 1 % run-to-run CV: in the first row the tuned arm had a CV of 1.3–2.2 % (stock arm 0.3–0.5 %), and in the second row the SQ-20 arm had 1.2–1.7 %. Read the standard errors accordingly.
- The gains are smaller than the SQ-20 headline (+35.8 % / +34.6 % / +15.5 %). That headline is a different day, the 36-speed-patch build, and stock without the ring fix, so it is a useful reference but not a controlled comparison of the two packs; we have not analysed the difference.
- Speed only: no per-visit check and no GPQA/IFEval run was made with the tuned kernels on SQ-15.

### The 8-bit trunk pack (SQ-20-T8-U6)

**What it is.** SQ-20 with the 144 dense attention matrices (six per layer: `wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `wo_ud`, `gate_attn`) re-encoded from BF16 to `Q8_ROW`, and the unembed from BF16 to `S6_K`. Experts, embedding, all F32 tensors, and DSpark's tensors are copied byte for byte. `Q8_ROW` per row: `scale = max(max|w| / 127, 1e-12)`, `q = clip(rint(w / scale), −127, 127)`. `S6_K`: the encoder in Strata's `tools/squant/codecs.py`. The source SQ-20 file was checked against Strata's published digest; the output is 18,135,547,904 bytes (SQ-20: 19,346,685,952). For the 9 trunk matrices and 192 unembed rows we fetched from Strata's own SQ-15 pack, our encoder's bytes are identical to Strata's. No engine change is involved, and no weights are published here.

**The rule, and when each part was fixed.** Written before any pack was screened or timed: a first likelihood screen may only reject packs; speed is measured on the survivors; one pack—the fastest that passed the screen, a prefill-path check, and a floor of 5 % more short-decode speed than SQ-20, with ties within 1 % in speed going to the smaller screen ΔNLL—gets a single confirmation run on 40 documents; it is **noninferior** if the upper end of the 95 % interval of the mean-over-documents paired ΔNLL against SQ-20 is at most +0.02 nats, and no kind of text has a mean above +0.05. Added after the screen and before the confirmation run: the same +0.02 bound must also hold for a temperature-matched ΔNLL (each side at the temperature from 0.8 to 1.3 that minimises its own NLL on the first half of every document, compared on the second halves).

**Departure from the rule.** T8-U6 and T8-UQ8 were within 1 % in speed, and the tie-break favoured T8-UQ8 (screen ΔNLL −0.0158 against −0.0152). T8-U6 was confirmed instead, because T8-UQ8's shortened `Q8_ROW` unembed is usable only with DSpark off. The choice and its reason were written to a lock file at 13:38 on 2026-11-28, before the engine was run on any confirmation document; the 40 documents had been assembled on 2026-11-27 for another experiment that did not use them. T8-UQ8 was never run on the confirmation set.

**Engines.** The paired speed runs, the likelihood screen and confirmation, and the generation slices (all 2026-11-28) used one binary for SQ-20 and for every pack: the loop's own build of the tuned kernels with all 39 patches plus measurement hooks (internal build id `f28aa2b13`; it has no public counterpart other than the release patches), `--draft off`. The load-and-addressing check used a separate stock-kernel build with a test hook. The per-visit investigation further down (2026-11-29) used later and earlier builds of the kept patches, as described there.

**Speed** (5 alternating pairs + 1 warm-up pair, greedy bench; tok/s base → candidate, paired gain ± SE):

| Comparison | Short decode | 10k decode | 10k prefill |
|---|---|---|---|
| T8S15 (SQ-15's 60 matrices, BF16 unembed) vs SQ-20 | 53.1 → 59.1 (+11.2 ± 0.2 %) | 49.6 → 55.1 (+11.2 ± 0.5 %) | −0.2 ± 0.2 % |
| T8 (all 144, BF16 unembed) vs SQ-20 | 49.7 → 59.5 (+19.9 ± 0.8 %) | 45.6 → 54.9 (+20.5 ± 1.5 %) | +1.6 ± 1.0 % |
| T8-K (all but the 24 `wr_du`) vs SQ-20 | 53.5 → 63.5 (+18.7 ± 0.2 %) | 50.3 → 59.1 (+17.6 ± 0.4 %) | +0.3 ± 0.2 % |
| T8S15-U6 (SQ-15's 60, `S6_K` unembed) vs SQ-20 | 53.0 → 64.0 (+20.7 ± 0.1 %) | 49.7 → 58.7 (+18.1 ± 1.3 %) | −0.2 ± 0.3 % |
| T8-UQ8 (all 144, shortened `Q8_ROW` unembed; DSpark off only) vs SQ-20 | 51.9 → 66.7 (+28.5 ± 0.5 %) | 49.0 → 61.7 (+25.8 ± 0.3 %) | −0.4 ± 0.2 % |
| **T8-U6 (all 144, `S6_K` unembed) vs SQ-20** | **53.1 → 68.7 (+29.3 ± 0.1 %)** | **49.8 → 63.3 (+27.1 ± 0.3 %)** | **+0.1 ± 0.2 %** |
| T8-U6 vs T8 (the unembed alone) | 63.9 → 69.6 (+8.9 ± 0.1 %) | 59.4 → 63.9 (+7.7 ± 0.3 %) | −0.1 ± 0.1 % |

- The T8-vs-SQ-20 run was disturbed (its SQ-20 arm had a run-to-run CV of 8 %; our limit for a quiet run is 1 %), and the T8-UQ8 run's SQ-20 arm had a CV of 1.2–1.5 %. In the T8-U6 run the SQ-20 arm stayed under 1 % on both decode cases (0.93 % and 0.96 %) and was 1.3 % on prefill.
- The gain matches the bytes: T8-U6 saves 4.27 ms per token at short context (18.83 → 14.56 ms) against a pre-run estimate of 4.4 ms. That is consistent with Strata's stock `Q8_ROW` and `S6_K` kernels being memory-bound on this Mac; whole-token times cannot prove it for each kernel, and no per-kernel profile was taken on these packs.
- Prefill is unchanged for these packs, apart from the disturbed run.
- The SQ-20 arm reads 53 tok/s here against 55.4 in the quiet headline run (which timed the 36-speed-patch build); compare within a pair.
- This pack on the tuned build was not timed directly against stock Strata on SQ-20.
- **On stock kernels (2026-12-01):** T8-U6 against SQ-20 on a build without any of our kernel patches, Strata `v0.2.23` (stock v0.2.23 kernels + PR #7098 ring fix (+ the five kv_stride sites) + inert measurement hooks; our own build, not a Strata release binary), 10 alternating pairs plus a warm-up pair, quiet Mac on its 140 W charger: short decode 40.7 → 50.8 tok/s (**+24.7 ± 0.09 %**), 10k decode 37.9 → 46.4 tok/s (**+22.3 ± 0.06 %**), 10k prefill 797.0 → 797.3 tok/s (+0.05 ± 0.03 %). Run-to-run CV was at most 0.17 % in every arm. Both packs were the older-layout files. That is 4.86 ms saved per token at short context (24.55 → 19.69 ms), against 4.27 ms on the tuned build; the two figures come from different engine versions and days, so the difference between them is not a measurement of anything.

**Likelihood screen on the five gate texts** (4,036 next-token targets): no pack was rejected. For T8-U6 the mean ΔNLL over texts was −0.015 nats and the pooled mean KL 0.035. That pooled KL looks alarming next to the 0.002 below, and it is an artefact worth knowing about: 87 % of it comes from the `tool_call` text, and 80 % of that from 26 positions, 24 of which sit inside the JSON of the tool *declaration* in the prompt, where SQ-20 itself is erratic (it gives the true next token an NLL of up to 16.6 nats there). Those positions are prompt text that is never sampled in serving. Our kernel patches alone show the same pattern (tuned against stock kernels, both on SQ-20: KL 0.046 on `tool_call` against `2e-5` to `1.2e-3` on the other four texts). Without `tool_call`, T8-U6's screen ΔNLL is +0.003. The median position has KL 0.002.

**Confirmation on 40 documents no pack had been run on** (T8-U6 against SQ-20, teacher-forced, 9,445 scored tokens; four kinds of text, ten documents each; interval = paired bootstrap over documents, stratified by kind; ΔNLL is a mean over documents; KL and top-1 agreement are pooled over tokens in the first row and means over documents in the others):

| Documents | ΔNLL (nats per token) | 95 % interval | Worst document | KL mean | Top-1 agreement |
|---|---:|---|---:|---:|---:|
| **All 40 (mean over documents)** | **+0.0021** | **−0.0003 to +0.0045** | | 0.0023 | 98.6 % |
| The model's own GPQA / IFEval responses | +0.0020 | −0.0004 to +0.0042 | +0.007 | 0.0029 | 98.1 % |
| Code | −0.0003 | −0.0037 to +0.0033 | +0.011 | 0.0024 | 98.5 % |
| Dialogue | +0.0041 | +0.0001 to +0.0074 | +0.011 | 0.0014 | 98.7 % |
| Tool-call arguments | +0.0027 | −0.0053 to +0.0108 | +0.023 | 0.0022 | 99.9 % |

- Verdict by the rule: **noninferior**. All three conditions hold: plain upper end +0.0045 ≤ +0.02; temperature-matched ΔNLL +0.0009 (−0.0002 to +0.0021), upper end ≤ +0.02; largest mean for a kind of text +0.0041 ≤ +0.05.
- The pack is not identical to SQ-20: the estimate is positive in three of four kinds and the dialogue interval excludes zero. The point estimate is about 0.2 % in perplexity (the margin is about 2 %).
- Top-1 accuracy on the true next token: 80.29 % (SQ-20) and 80.28 % (pack); 38 decisions fixed, 39 broken.
- Limits: the tool-call documents have only 73–172 scored tokens each; the answers are SQ-20's own sampled text on 10 items that are also in the generation slices below, so the two checks are not fully independent; the temperature control turned out weaker than intended: both sides chose the edge of the grid (1.3), fitted on first halves and compared on second halves only, so it is not a calibrated full-set result.

**Generation slices** (through `strata serve`, temperature 1.0, top-k 64, thinking effort low, DSpark off; two runs in one session on the same binary):

| | SQ-20 | T8-U6 | Discordant items (SQ-20 only / T8-U6 only) | Test statistic |
|---|---:|---:|---|---|
| GPQA Diamond, 50 items | 40 | 39 | 3 / 2 | one-sided exact McNemar p = 0.50 |
| IFEval, 100 prompts (all instructions followed) | 89 | 91 | 4 / 6 | one-sided exact McNemar p = 0.83 |
| IFEval, 154 instructions | 143 | 145 | | 0.79 of prompt-level bootstrap resamples have T8-U6 ≥ SQ-20 |

The McNemar p-value is the chance of a split at least this lopsided against T8-U6 if the two packs were equally good (the check fails below 0.05); it is not the probability that T8-U6 is worse.

Checker verdict: PASS. No truncated responses and no unanswered GPQA item in either run. Served speed over whole responses: 67.2 against 52.6 tok/s (GPQA) and 68.4 against 53.7 (IFEval). This is a tripwire for gross damage, not a test of equality: a drop of several points would pass it.

**The per-visit check on this pack, and a benign router near-tie** (2026-11-29; a later build of the tuned kernels against a stock-kernel reference on T8-U6, then older builds of single kept patches for the bisect and the capture). Against stock kernels on T8-U6, the tuned build's pooled per-visit p99 is `7.9e-6` (limit `4e-5`) and the 10k window gives `MATCH`, but one cell of 32,000 on one prompt (position 501, the output of layer visit 10) reached `5.7e-2`, far above the `3e-3` single-cell limit, with the next three positions at `1e-3` to `3e-3`. Bisecting over the kept patches pointed at `astra-026` (patch 10, the SIMD merge of the 16 attention partitions). A paired capture of the old and new merge at that position, checked against a 64-bit CPU reference, found both correct: attention output within `8.3e-8` and `7.3e-8` relative L2 of the reference, all 16 partitions populated, the sink counted once. What changed is the routing: the first seven selected experts are the same, and the eighth is expert 70 with the old merge and expert 89 with the new one, at a score margin between ranks 8 and 9 estimated on the CPU at `2.9e-9` to `4.1e-8` (not read from the device). Swapping one expert replaces a whole vector in the layer's output; the smaller errors at the next three positions are consistent with the 4-tap short convolution carrying it forward (only position 501 was captured internally). Conclusion: the kernel is right, no fix is needed, and the same kind of flip can occur on SQ-20 at a prompt position we did not test (none was found in the SQ-20 gate runs). For checking, it means the single-cell rule can fire on a correct patch, and such a cell has to be diagnosed rather than waved through.

**What the pack's result does not cover:** tool calls that must execute, code that must run, long-context retrieval, any use with DSpark (no 8-bit pack was run with DSpark on), other Macs. The pack is experimental and is not a Strata release.

### The patches on Strata v0.2.23 (port not published yet)

Measured 2026-12-01 (quiet Mac on its 140 W charger, DSpark off, 10 alternating pairs plus a warm-up pair per comparison, the older-layout SQ-20 file). We have ported the 39 patches to Strata `v0.2.23`. **This port was not published** (when this section was written, the only series in the repository was the one for `v0.2.21`; the series published since, for `v0.2.24`, is described in the next section). **Every binary timed here carries our measurement hooks** (inert in a timing run); the hook-free release builds were not timed. Against the `v0.2.21` release kernels, the port measures the same on both packs: on SQ-20, short decode +0.04 ± 0.10 %, 10k decode +0.24 ± 0.30 %, 10k prefill +0.11 ± 0.07 %; on the 8-bit pack T8-U6, −0.07 ± 0.11 %, +0.05 ± 0.13 %, +0.05 ± 0.07 % (all six within two standard errors; the SQ-20 comparison was noisier than our usual limit, with a run-to-run CV of 1.0–1.5 %). Against stock `v0.2.23` kernels (stock v0.2.23 kernels + PR #7098 ring fix (+ the five kv_stride sites) + inert measurement hooks) on SQ-20, the port gives short decode 40.8 → 55.6 tok/s (**+36.5 ± 0.05 %**), 10k decode 37.9 → 51.6 tok/s (**+36.2 ± 0.19 %**), and 10k prefill 796.9 → 927.9 tok/s (**+16.4 ± 0.02 %**). The same hooked port had passed our correctness gate against those stock kernels on both packs on 2026-11-29. Not done on `v0.2.23`: a quality run, any run on an M5 Max (Strata `v0.2.23` has kernel paths that only that chip takes), and any timing of a build without hooks.

### The patch series for Strata v0.2.24

**Published as [`patches/strata-0.2.24/`](../patches/strata-0.2.24/README.md) in release `v1.3.0`**: 41 patches on tag `v0.2.24` (engine `0.1.72`). It is the 39 patches of the `v0.2.21` series, with patch 39 reduced to two host lines because `v0.2.24` contains upstream's own ring fix, plus two patches kept later (patch 40, the `Q8_ROW` twin of the fused output projection; patch 41, a trim of the last layer visit of a prefill step). The v0.2.23 port of the section above was the step in between; it was never published.

**Correctness gate** (2026-12-02, and 2026-12-03 for the `SQv2-20` row; M3 Max 64 GB, DSpark off, FP16 K/V, one request slot; a build of the same 41 changes with our measurement hooks, against stock `v0.2.24` kernels with the same hooks). The packs are the older-layout SQ-20 file, the 8-bit pack built from it, and `SQv2-20`, the SQ-20 file that Strata 0.2.23 and 0.2.24 download:

| Pack | Prefill dumps against stock `v0.2.24` | Per-visit error, 99th percentile | Largest cell | Near-tie exemptions | Long-context window | Mean change of next-token NLL (decode texts) |
|---|---|---:|---:|---:|---|---:|
| SQ-20 | 3 of 3 byte-identical | `7.7e-6` | `1.1e-4` | 0 | match | −0.0015 nats |
| SQ-20-T8-U6 | 3 of 3 byte-identical | `7.9e-6` | `5.7e-2` | 1 | match | −0.0015 nats |
| `SQv2-20` | 3 of 3 byte-identical | `7.7e-6` | `1.1e-4` | 0 | match | −0.0015 nats |

- The one large cell on the 8-bit pack is the near-tie between the 8th and 9th routed expert described [above](#the-8-bit-trunk-pack-sq-20-t8-u6); the gate recognises it by the router's score margin (`3e-8` here) and exempts it.
- The three prefill dumps per pack: a 2,048-token prompt in chunks of 512, and the last row of each chunk for a 2,048-token and a 10,000-token prompt.
- The exported series builds a binary that is byte-identical to the development build of the same tree, and that tree differs from the gated one only in the hook code (two files).
- The `SQv2-20` row has the same numbers as the SQ-20 row, and that is expected: the two files hold the same model tensors, the stock reference's per-visit data has the same hashes on both, and the three prefill dumps are the same bytes on both.
- The path that reads more than 64 logit rows after a step, which patch 41 has a guard for (2026-12-03, SQ-20 and the 8-bit pack): a 128-row dump of one step from the hooked `v0.2.24` build is byte-identical to the same dump from our v0.2.23 port with 41 patches, and the rows of a 64-row dump that ends at position 127 are byte-identical to the same rows of the 128-row dump. The comparison is with the v0.2.23 port, not with stock `v0.2.24`; on v0.2.23 the 128-row dump had been byte-identical with and without patches 40 and 41.

**Speed** (night of 2026-12-02 to 12-03; quiet Mac on its 140 W charger, DSpark off, the older-layout SQ-20 file, 10 alternating pairs after a 9-minute warm-up of six uncounted pairs). **Both binaries carry our measurement hooks** (inert in a timing run): the build of the 41 changes that passed the gate, against stock `v0.2.24` kernels with the same hooks. On `v0.2.24` the stock side needs no ring fix added; it is upstream's own. The hook-free build that `apply.sh` produces was not timed.

| Case | Stock `v0.2.24` kernels | 41 patches | Gain |
|---|---:|---:|---:|
| Short decode | 40.87 tok/s | 55.65 tok/s | **+36.16 ± 0.05 %** |
| 10k decode | 38.12 tok/s | 51.70 tok/s | **+35.64 ± 0.21 %** |
| 10k prefill | 802.4 tok/s | 948.9 tok/s | **+18.26 ± 0.04 %** |

Run-to-run CV 0.05–0.07 % on the stock side and 0.06–0.48 % on the patched side (the highest is 10k decode); no thermal limit; battery 78 → 77 % on the charger. A compile job was running on the CPU at the start of the first warm-up pair and was gone at its end; none of the process snapshots taken around the counted pairs shows a compiler. On the 8-bit pack the same build was timed against our v0.2.23 port with 41 patches (also hooked, 10 pairs) and measures the same: short decode −0.16 ± 0.17 % (69.9 and 69.8 tok/s), 10k decode +0.03 ± 0.19 % (64.0 tok/s), 10k prefill +0.06 ± 0.08 % (913 tok/s). The 8-bit pack was not timed against stock `v0.2.24` kernels, and no timing used `SQv2-20`.

**Quality check** (2026-12-03; the hooked build of the 41 changes, served through `strata serve` with `--draft off`, one slot, temperature 1.0, on the frozen slice of 50 GPQA Diamond items and 100 IFEval prompts described in [measurement.md](measurement.md#5-end-to-end-quality-checkpoints-gpqa-and-ifeval)). The reference is our older stock baseline of that section (stock kernels, an earlier run), compared item by item. **No stock `v0.2.24` build was served for this check.** The server layer was Strata's Control `0.1.68`, the one of the earlier checkpoints, not the Control `0.1.72` that ships with `v0.2.24`; only the engine binary was the new one.

| Pack on the patched `v0.2.24` build | GPQA, 50 items (older stock baseline 39) | IFEval, 100 prompts (older stock baseline 86) | IFEval, 154 instructions (baseline 140) | Verdict |
|---|---|---|---|---|
| SQ-20 (older-layout file) | 40 (1 item lost, 2 gained; one-sided McNemar p = 0.88) | 89 (3 lost, 6 gained; p = 0.91) | 143 | PASS |
| SQ-20-T8-U6 | 39 (2 lost, 2 gained; p = 0.69) | 90 (3 lost, 7 gained; p = 0.95) | 144 | PASS |

No unanswered GPQA item and no truncated response in either run. Between the two packs on this one binary: GPQA 39 for the 8-bit pack against 40 for SQ-20 (3 items only SQ-20 got right, 2 only the 8-bit pack; p = 0.50), IFEval 90 against 89 (4 and 5; p = 0.75). As before, this is a tripwire for gross damage (a drop of several points would pass it), on prompts below 1,024 tokens.

**Not checked for `v1.3.0` on `v0.2.24`:** an M5 Max (default mode, and the opt-in fast and exact modes), FP8 K/V, DFlash 2, anything with DSpark on, more than one request slot, and the hook-free build itself in the gate, the timing or the quality check. *(Hook-free timing, multi-slot checks up to 4 slots, and 20k/32k ring checks were added in `v1.4.0` below.)* The series has guards that keep upstream's code for those hardware and format paths where our patches would have replaced it; the guards were written by reading the code, and other patches of the series still run in those modes. The list is in the [series README](../patches/strata-0.2.24/README.md).

### Batch-invariant parity switch (v1.4.0, Strata v0.2.24)

**Published in `v1.4.0` as patches `0042`–`0051` in [`patches/strata-0.2.24/`](../patches/strata-0.2.24/README.md)** (51 patches total on tag `v0.2.24`, engine `0.1.72`, reproducible tree `d2561d3a42…`). All 10 new commits are gated behind `STRATA_INK_M_INVARIANT=1` (switch name from upstream [PR #7639](https://github.com/Niko1221/Strata/pull/7639) by HundredBillion). With the switch off, the build matched the 41-patch `v1.3.0` control on all six `--spec-check` cases we ran.

#### Why outputs drifted with batching, and what the 10 patches cover

When two or more rows share one GPU step (several requests decoding together, a request decoding while another reads a prompt, or a verify window), multi-row kernels sum floating-point values in a different order than the one-row (`M = 1`) kernels. On **stock Strata `v0.2.24`**, every row of every tested 2-, 3-, 4-, and 8-row verify window differed from its one-row run on both packs (up to `0.0068` in a logit). On **our tuned build with the switch off** (an earlier pre-R4 build on a 43-patch base, `SQ-20-T8-U6` pack, live `strata serve` with two overlapping requests, 20 prompt pairs ≤ 58 tokens, greedy temperature 0, 512-token cap), **only 10 of 40 visible answers** matched running each prompt alone; with the switch on, **40 of 40 matched byte for byte**. (Stock Strata was not run through that live two-request test.)

The 10 patches behind `STRATA_INK_M_INVARIANT=1` cover the batch-dependent paths that 2 to 8 rows and mixed steps take on our two packs (SQ-20 and `SQ-20-T8-U6`):
- **Patch 42 (`#7639`):** HundredBillion's opt-in Metal BF16 batch-invariant verify windows (fixes SQ-20 `M = 2..8` BF16 projections and BF16 unembed).
- **Patch 43 (`U2`):** keeps the `S6_K` output head on its GEMV order for 5–16 requested logit rows ([Starwaves1](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7369630728) pointed to this as a guess for the `M >= 5` jump).
- **Patches 44–49 (`T1`–`T5` + `T5` guard):** multi-row (`M = 2..8`) invariant twins of our five tuned one-row kernels whose reduction order differs from stock—`T1` (patch 44: 16-part split-K attention at every position), `T2` (patch 45: cooperative small F32/BF16 projections), `T5` (patch 46: wide 1,024-thread RMSNorm) plus patch 49 (rejects the step if single-token decode uses the 1,024-thread RMSNorm but the invariant pipeline cannot dispatch 1,024 threads), `T3` (patch 47: per-pair depth mixes), and `T4` (patch 48: fused controller down projection). Because `T1` uses 16-part split-K at every position, verify windows crossing position 256 are exact on our build, whereas stock + `#7639` still diverges there.
- **Patch 50 (`U7`):** splits leading singleton decode slots out of mixed prefill/decode batches so a decoding request does not share a GPU call with another request's prompt rows.
- **Patch 51 (`R4`):** register-blocks four output rows at once in the invariant `Q8_ROW` multi-row kernel (`M = 2..8`) while preserving exact `mv1` per-row lane order. Replacing our first naive `Q8_ROW` twin (`U1`, which re-read activations per output row and lost −9.6 % at 4 slots, with `U1`+`U2` together at −13.5 % at 8 slots) with `R4` turned the switch into a **net multi-slot speedup** on top of parity in our checks.

**Paths not covered by these patches:** steps of more than 8 rows; prompts longer than one chunk (~500 tokens) read beside a decoding request, or two prompts read in the same step; live DSpark drafting (by reading the code, verify trees use their own attention kernel and top-token-only output path; with the switch on, measured 7/20 exact in tree mode and 13/20 in block mode on stock + `#7639` + `U1` + `U2`); and temperature-sampled runs (all parity checks were greedy only).

#### Sampled correctness checks on the `v1.4.0` publication build (2026-12-05)

These are finite sampled checks (greedy only), not a proof for all prompts, slot counts, or shapes. Hook-free 51-patch binary (reproducible tree `d2561d3a42…`, SHA-256 `98c0cd72…`), M3 Max 64 GB, FP16 K/V, `--draft off`:
- **`--spec-check 32` (300-token, 254-token crossing position 256, and 3,072-token prompts) on SQ-20 and T8-U6:** switch ON returned `identical` across all M2/M3/M4/M8 windows in **6 of 6** cases (including the 254-token boundary prompt, where stock + `#7639` + `R4` + `U2` still differs at M3/M4/M8 with max |Δlogit| `3.6e-4`–`7.2e-4`). Switch OFF matched the 41-patch `v1.3.0` control (`5c73938b…` tree) on plain/speculative fingerprints and all four window lines in **6 of 6** cases.
- **Bytewise multi-slot parity (separate build of tree `d2561d3a42…` plus the test harness in `ink_main.cpp`):** **7/7** fixed-prompt slot cases (`decode2`, `decode3`, `decode4`, `decode4rev`, `stagger4` spanning position 256, `low4`, `mixed`—a 1,200-token prompt read in chunks of 511 beside a decoder, compared with reading it alone in the same chunk sizes) matched each slot's solo reference byte for byte on **both** SQ-20 and T8-U6. **5 to 8 simultaneous requests were not byte-checked** (multi-slot byte checks stop at 4 slots).
- **Long-context ring check (`--ring-check 32`, batch 64, context 65,536, T8-U6, hook-free build):** 20k `ok` (633 rows, KL median `1.5e-4`, max `0.074`, top-1 `98.9 %`); 32k `ok` (1,008 rows, KL median `5.6e-4`, max `0.075`, top-1 `98.2 %`).
- **Live `strata serve` parallel-2 check (2026-12-03, earlier pre-R4 build on a 43-patch base, T8-U6, 20 overlapping distinct prompt pairs ≤ 58 tokens, greedy temperature 0, 512-token cap, Control `0.1.72`, visible answer text):** switch ON **40/40** answers matched solo byte for byte; switch OFF **10/40** matched (30/40 diverged). On the later `R4` diverse-prompt `strata serve` timing run (T8-U6), switch ON matched same-server ON solos **30/30** (though timed groups had zero prefix-cache reuse while later solos reused 43–57 cached prompt tokens, so it is not a same-prefill isolation test).

#### Native benchmark: official shipped stock `v0.2.24` (SQ-20) vs `v1.4.0` publication build (switch on)

Measured 2026-12-05 on M3 Max 64 GB, 140 W AC, `caffeinate -i`, daemon-pause wrapper, 5 alternating AB/BA pairs after a ~10-minute uncounted soak, fresh process per invocation. Stock arm = official installed Strata `v0.2.24` engine `0.1.72` (`a65a964a…`) with stock SQ-20; publication arm = hook-free 51-patch binary (`98c0cd72…`, tree `d2561d3a42…`) with `STRATA_INK_M_INVARIANT=1`. Same native command on both arms (`--bench --prompt-len N --gen 256 --parallel P --chunk 512 --max-context 16384 --kv fp16 --draft off`). Every row uses Strata's synthetic prompt IDs (matching generation inside the installed `0.1.72` binary is inferred from `v0.2.24` source, not independently verified), not natural prompts or live `strata serve`. Multi-request rows are **aggregate (summed) decode across all requests** (for example, 133.9 tok/s at 8 requests ≈ 16.7 tok/s per request); the 8-request rows are speed only (5–8 slots were not byte-checked).

**Run-level noise caveat (both tables):** both whole runs are **conservatively flagged noisy** because non-loopback network interface counters rose 6.4–17.4 MB per pair (SQ-20 run) and 7.0–22.1 MB per pair (T8-U6 run); no causation was established, and per-case checks do not clear the run-level flag—treat **every** row as indicative. Additional per-case flags are marked in the tables.

**(a) Publication build + SQ-20 (kernel + switch only) vs official stock SQ-20:**

| Case | Stock `0.1.72` SQ-20 | Publication SQ-20 (`M_INVARIANT=1`) | Paired gain ± SE |
|---|---:|---:|---:|
| 1 request, 128-tok decode | 40.82 tok/s | 55.28 tok/s | **+35.42 ± 0.34 %** |
| 1 request, 10k decode | 38.06 tok/s | 51.88 tok/s | **+36.31 ± 0.12 %** |
| 1 request, 10k prefill | 831.86 tok/s | 981.92 tok/s | **+18.04 ± 0.04 %** |
| 2 requests, 128-tok aggregate decode | 64.42 tok/s | 77.86 tok/s | **+20.86 ± 0.07 %** |
| 4 requests, 128-tok aggregate decode | 92.78 tok/s | 111.48 tok/s | **+20.16 ± 0.004 %** *(0.1 tok/s output resolution)* |
| 8 requests, 128-tok aggregate decode *(speed only)* | 111.34 tok/s | 127.98 tok/s | **+14.95 ± 0.41 %** *(noisy SE > 0.4 %)* |

**(b) Publication build + `SQ-20-T8-U6` (changes both engine and pack; does not establish equal quality) vs official stock SQ-20:**

| Case | Stock `0.1.72` SQ-20 | Publication T8-U6 (`M_INVARIANT=1`) | Paired gain ± SE |
|---|---:|---:|---:|
| 1 request, 128-tok decode | 40.80 tok/s | 73.90 tok/s | **+81.13 ± 0.21 %** |
| 1 request, 10k decode | 38.08 tok/s | 67.24 tok/s | **+76.58 ± 0.71 %** *(noisy SE > 0.4 %)* |
| 1 request, 10k prefill | 831.68 tok/s | 982.38 tok/s | **+18.12 ± 0.03 %** |
| 2 requests, 128-tok aggregate decode | 64.26 tok/s | 91.62 tok/s | **+42.58 ± 0.05 %** |
| 4 requests, 128-tok aggregate decode | 92.86 tok/s | 124.58 tok/s | **+34.16 ± 0.29 %** |
| 8 requests, 128-tok aggregate decode *(speed only)* | 111.52 tok/s | 133.88 tok/s | **+20.08 ± 1.01 %** *(noisy SE & unsteady: halves shift −3.30 %)* |

*(An earlier 2026-12-04 native run on an earlier 53-patch parity build with T8-U6 gave almost identical rates: 73.8 / 67.4 / 982.4 at P1 and 91.7 / 124.5 / 133.7 at P2/P4/P8, also flagged noisy for 5–10 MB network deltas.)*

#### Switch on vs off attribution and live server timing

In our checkpoint-by-checkpoint attribution on T8-U6 (5 alternating pairs per checkpoint, switch on vs off, `--bench` sending **the same prompt IDs in every slot**—not diverse independent requests—on an idle Mac, 2026-12-03/04):
- First `Q8_ROW` twin + `S6_K` output head (`U1`/`U2`, before `R4`) slowed multi-slot decode: P2 −0.02 ± 0.11 %, P4 **−9.62 ± 0.10 %** (`U1`), P8 **−13.51 ± 0.08 %** (`U1`/`U2` together).
- Adding our tuned multi-row twins (`T1`–`T5` + guard + `U7`) recovered P2 to **+17.49 ± 0.10 %** and P4 to **+2.46 ± 0.08 %** (P8 still −8.79 ± 0.24 %).
- Replacing `U1` with register-blocked `R4` turned switch-on into a clean win at every slot count (same-ID multi-slot `--bench`): on T8-U6, **P2 +30.20 ± 0.08 %**, **P4 +35.90 ± 0.07 %**, **P8 +14.28 ± 0.07 %**; on SQ-20 (clean rerun), **P2 +19.39 ± 0.05 %**, **P4 +22.17 ± 0.03 %**, **P8 +11.79 ± 0.06 %**.
- On **diverse prompts through `strata serve`** (R4 build, T8-U6, greedy 512-token cap, 5 pairs, **whole run conservatively marked noisy** for network deltas and one nonzero `backupd` sample): aggregate throughput with switch ON vs OFF rose **+25.64 ± 0.22 %** at P2 (69.3 → 87.1 tok/s; per-request decode 35.3 → 44.6) and **+28.27 ± 0.30 %** at P4 (89.5 → 114.8 tok/s; per-request 23.0 → 29.6, P4 per-request SE 0.50 %).
- On **stock `v0.2.24` + `#7639` + `R4` + `U2`** alone (no other tuned kernels, T8-U6, native synthetic `--bench`, **conservatively flagged noisy** for 4.3–4.6 MB network deltas in 4 of 5 pairs), switch ON vs OFF still gained **+8.88 ± 0.18 %** at P2, **+13.38 ± 0.10 %** at P4, and **+7.69 ± 0.39 %** at P8.
- With the switch **off** vs the pre-parity base (measured on the earlier `U7` build against an earlier 43-patch hooked head, not the published 51-patch binary, T8-U6, 10 pairs), single-token decode and prefill showed no measurable overhead: short −0.08 ± 0.34 %, 10k −0.29 ± 0.31 %, prefill +0.02 ± 0.06 %.

#### Why loop candidates `fable-025` and `astra-044r` are not in `v1.4.0`

Two later T8-loop candidates (`fable-025`, four-row fused `Q8_ROW` `Wo`; `astra-044r`, four-row 64-thread small `Q8_ROW`) were re-measured on quiet 10-pair runs against their `v0.2.24` parents on T8-U6 (2026-12-03/04):
- **`fable-025`:** first run +0.16 ± 0.18 % short / −0.17 ± 0.25 % 10k / +0.01 ± 0.31 % prefill; authorized rerun +0.31 ± 0.35 % short / −0.58 ± 0.47 % 10k (noisy) / −0.07 ± 0.36 % prefill. Neither met the keep rule.
- **`astra-044r`:** +0.05 ± 0.40 % short (noisy) / −0.83 ± 1.39 % 10k (noisy) / +0.12 ± 0.26 % prefill (a Time Machine backup started during the run). Gain not confirmed.

Both were therefore omitted from the `v1.4.0` publication series.

### Multi-request serving, long-context headline, and 6-bit trunk probe (v1.5.0, Strata v0.2.24)

All measurements below were taken on the same **M3 Max 64 GB** on Strata `v0.2.24` (`strata-inkling` `0.1.72`) with FP16 K/V and `--draft off` (2026-12-06 to 2026-12-08). **Which build ran:** all `v1.5.0` timings and checks below ran on development builds from the same branch on our internal 53-patch base (which differs from the published 56-patch series only by two unpublished `Q8_ROW` kernel candidates); the final tested build has the exact same serve and backend source as patches `0052`–`0056`. The published 56-patch binary (tree `6307f46b45…`) built cleanly and passed its 7 CPU tests; on 2026-12-08 it also passed a GPU correctness-only check (under normal use, not quiet; no timing was taken on that binary): native prefix-share exactness accepted, short-read agent turn accepted, and decode-priority answers accepted (`k = 36` matched `k = 0` on 10/10, and capped matched `k = 0` on 10/10 with the cap exercised).

#### Two ~20,000-token requests through `strata serve` (`--parallel 2`)

Non-quiet daytime block (2026-12-06; WindowServer 21–30 % CPU, Spotlight/BiomeAgent bursts; two cold ~20,050-token prompts sent together or 3 s apart, `max_tokens` 48, thinking off, `T8-U6` unless marked `SQ-20`, 2 runs each). Seconds from send: *first read done (earliest first token) / first answer complete / last answer complete*.

| Case | Run 1 (s) | Run 2 (s) | What happened |
|---|---|---|---|
| M0 (1 request alone, T8-U6) | 22.1 / 22.7 / — | 23.3 / 23.9 / — | Solo baseline (~36 output tokens) |
| M1 (2 together, switch on, default `MIN_SLOT=0`) | 108.1 / 109.2 / 109.3 | 119.5 / 120.7 / 120.8 | Both slots read jointly (256 rows each), losing fast single-slot prefill |
| M4 (2 together, switch off, `MIN_SLOT=0`) | 120.1 / 121.8 / 122.0 | 120.4 / 122.0 / 122.0 | Same; parity switch plays no part in two-slot prefill |
| M1-sq (2 together, SQ-20, `MIN_SLOT=0`) | 25.0 / 147.2 / 147.2 | 118.4 / 119.7 / 119.8 | Run 1 hit the solo-promotion re-read bug (Control moved slot 0 → slot 1 with 0 reused) |
| M3-on (`MIN_SLOT=512`, switch on, T8-U6) | 24.1 / 64.5 / 73.9 | **24.9 / 46.3 / 52.0** | Run 2: one prompt per step (24.9 s first read, 26.4 s second read); run 1 hit promotion re-read |
| M3-off (`MIN_SLOT=512`, switch off, T8-U6) | 26.1 / 97.6 / 104.2 | 25.9 / 72.5 / 78.2 | Without `U7` (switch off), second read beside a decoder takes ~51.5 s (~2×) |
| M3-sq (`MIN_SLOT=512`, switch on, SQ-20) | 23.6 / 66.1 / 73.0 | **24.4 / 46.2 / 51.4** | Same pattern on SQ-20 (26.2 s second read) |

With `STRATA_INK_PREFILL_MIN_SLOT=512`, run 2 finished in **46.2–52.0 s** (while run 1 took **64.5–73.9 s** because Strata Control's solo-promotion re-read bug `#8524` struck on the fresh server). Even on run 2, the first request gets its first token after ~24–25 s, then crawls at ~1.5–1.6 tok/s (one token per ~0.62 s read step) while the second prompt reads. As `althere-am` independently found and measured on stock `v0.2.28` in `#7584` before our comment (cutting two 30k prompts' first answer from 469 s to 135 s with `MIN_SLOT=512`), setting `MIN_SLOT=128` changes nothing for two slots at the default 512-row chunk (confirmed here by reading `ink_serve.h`, not run): an even split already gives each slot 256 rows, so `per_slot < min_slot_chunk` never fires.

#### Prefill cap sweep (negative result, 2026-12-06)

Two ~20k prompts sent together on `T8-U6`, switch on, `MIN_SLOT=512`, 384-token answers (`max_tokens` 384), testing upstream's `STRATA_INK_PREFILL_CAP` (`C` prompt rows/step while a slot decodes; run 1 hit the fresh-server promotion re-read, so step rates use run 2):

| Cap `C` (rows/step) | First completion, run 1 / run 2 (s) | Last completion, run 1 / run 2 (s) | Decoder while other reads (run 2) | Second read, run 2 (s) |
|---|---:|---:|---:|---:|
| None (511) | 81.0 / **58.5** | 81.7 / **59.2** | 1.61 tok/s (0.621 s/tok) | **24.4** |
| 256 | 95.1 / 72.4 | 96.9 / 74.1 | 2.28 tok/s (0.438 s/tok) | 34.3 |
| 128 | 103.9 / 77.2 | 107.0 / 80.2 | 3.66 tok/s (0.273 s/tok) | 42.7 |
| 64 | 117.0 / 90.4 | 123.3 / 96.4 | 5.00 tok/s (0.200 s/tok) | 62.8 |

Every smaller cap made both completions slower. Fitting the four single run-2 points gives `T(C) ≈ 0.158 s + 0.94 ms × C` (residuals −40 to +18 ms; a fitted fixed cost of about 110–140 ms per prompt call after subtracting ~16 ms decode, probably the pass over the weights), so shrinking prompt chunks pays that fixed cost far more often.

#### Decode priority with a token cap (quiet interleaved comparison, 2026-12-07)

Instead of shrinking prompt chunks, `STRATA_INK_DECODE_PRIORITY=k` runs up to `k` fast decode-only steps per full 511-row read chunk, and `STRATA_INK_DECODE_PRIORITY_MAX=M` caps how many overlap tokens each decoder gets priority for so long replies cannot starve a waiting prompt (`STRATA_INK_PREFILL_CAP` must stay unset). Quiet block (Spotlight and photo daemons paused, AC power, 18 pairs across 6 alternating server starts in ABCCBA order, gated with a long held-slot warm-up and contamination check to exclude Control's `#8524` promotion re-read, two ~20k prompts sent together, `T8-U6`, switch on, `MIN_SLOT=512`, `parallel: 2`, thinking off, greedy; mean of 2 runs, seconds from send, as *first completion / second first token / last completion*):

| Answer length | `k = 0` (s) | `k = 36` uncapped (s) | `k = 36, M = 512` (s) | `k = 36, M = 512` vs `k = 0` |
|---:|---|---|---|---|
| 128 tokens | 50.6 / 48.0 / 51.4 | 30.6 / 54.2 / 56.6 | **29.1 / 51.8 / 54.0** | First **−21.5 s**; second first token +3.8 s; last +2.6 s |
| 384 tokens | 62.0 / 50.1 / 62.8 | 39.9 / 59.0 / 66.3 | **38.3 / 56.8 / 63.7** | First **−23.7 s**; second first token +6.7 s; last +0.9 s |
| 1,500 tokens | 93.3 / 48.4 / 94.0 | 80.3 / 79.7 / 107.7 | **91.7 / 59.9 / 101.4** | First −1.6 s; second first token +11.5 s (vs +31.3 s uncapped); last +7.4 s (vs +13.7 s) |

*Note:* the `k = 0`, 1,500-token second run decoded 10.6 s slower than its first run (unexplained in snapshots), giving roughly ±5 s noise on the 1,500-token row. **Answer check (5 admission-sequenced pairs of 3k–6k prompts, greedy, 128 tokens):** `k = 36` matched `k = 0` on **10/10** answers, `k = 36` with `M = 8` (exercising the cap) matched `k = 0` on **10/10** answers, and `k = 0` matched our prior internal parity binary byte for byte on **20/20** answers (10 solo, 10 paired). First-read answers matched solo 5/5; second-read answers differed from solo at both `k = 0` and `k = 36` (the known 511-row chunk rounding difference beside a decoder).

#### Short-read priority for tool follow-ups (2026-12-08)

`STRATA_INK_SHORT_READ=512` lets a short follow-up prompt (≤ 512 uncached tokens) read ahead of a waiting long prompt. ABBA over 4 fresh server starts (gated to exclude Control's `#8524` promotion re-read; `k = 36`, `M = 512`, `MIN_SLOT=512`, `T8-U6`, switch on, `parallel: 2`, greedy; agent A sends a 68-token follow-up on 20,105 reused tokens while agent B reads a ~20k prompt):

| Run | Follow-up wait to first token (s) | Follow-up done (s) | B's first token (s) | B done (s) |
|---|---:|---:|---:|---:|
| `S = 0` (off), run 1 / run 2 | 21.95 / 23.44 | 46.82 / 49.69 | 45.21 / 47.93 | 46.73 / 49.59 |
| **`S = 512` (on), run 1 / run 2** | **0.73 / 0.74** | **25.80 / 25.88** | 46.27 / 46.69 | 47.28 / 47.71 |

Follow-up answers matched across `S = 0` and `S = 512` and matched solo replays in **4/4** runs; B's answer differed between settings (known 511-row chunk boundary once A decodes beside B's read).

#### Cross-slot shared-prefix caching on Metal (2026-12-08)

- **Native exactness check (`--parallel 2`, `--draft off`, switch on, `MIN_SLOT=512`, logit hashes enabled):** **33/33** checks passed; every logit hash row matched a cold read **64/64** across admission copy (17,920 tokens copied in 27.9 ms), late copy at first read step (19.4 ms), slot reuse (pin preserved), and unclean-source rejection (a prompt read beside a decoder in 511-row chunks is never copied as a shared source). Copy + tail read took **2.86 s** (admission copy) and **2.97 s** (late copy) vs **22.4 s** cold (**7.6–7.8× faster**).
- **Real two-agent prompt check through `strata serve` (one run per arm, counts and timings only—no answer text was compared with cold in this run; exactness rests on the native 64/64 hash check above; ~20k tokens per request, ~18k shared; gated to exclude `#8524`):** two requests were sent together. Setting `STRATA_INKLING_SHARED_PREFIX=1` in the JSON config's `"env"` block did nothing because Control reads it from its own environment (`os.environ`), not from the engine child environment; that earlier failed attempt serves as the "without" arm below (not a separately planned control). Passing `STRATA_INKLING_SHARED_PREFIX=1` to the `strata serve` process itself produced 1 clean late GPU copy (~18k shared tokens in 29.9 ms):

| Metric (one run per arm) | Earlier attempt (`SHARED_PREFIX` not on `strata serve`) | With `STRATA_INKLING_SHARED_PREFIX=1` on `strata serve` |
|---|---:|---:|
| First agent: first token | 22.6 s | 22.8 s |
| Second agent: first token | 45.8 s | **26.1 s** |
| Cross-slot copy | none | 1 clean copy, ~18k shared tokens, 29.9 ms |
| First agent's short follow-up wait | 1.3 s | 2.0 s *(see caveat below)* |
| Second agent done | 46.6 s | **27.1 s** |

*(Caveat on the 2.0 s follow-up wait: the follow-up arrived while the second agent had ≤ 512 tokens left, so both readers were short—no short/long contest—and then decode priority ran its bounded steps before the lone short read.)*

#### Long-context headline at 20k and 40k tokens (native bench, 2026-12-07)

Official installed Strata `v0.2.24` (`0.1.72`) with `SQ-20` vs our internal development build of these kernels (`STRATA_INK_M_INVARIANT=1`, decode priority unset) with `SQ-20-T8-U6` (**engine + pack, synthetic prompts**; 1 request, native `--bench`, 10 alternating pairs after a 665 s / 3-pair soak, AC power, Spotlight and photo daemons paused). **Whole run conservatively flagged noisy** because external network counters rose 11.7–58.2 MB during every counted pair (per-case checks do not clear the run-level flag; treat every row as a measured estimate). No case was unsteady (ratio half-shifts ≤ 1.3 %).

| Case (1 request, synthetic native bench) | Stock `0.1.72` SQ-20 | Tuned T8-U6 (`M_INVARIANT=1`) | Paired gain ± SE | CV stock / tuned |
|---|---:|---:|---:|---:|
| 20,000-token prompt: decode | 35.39 tok/s | **57.25 tok/s** | **+61.8 ± 1.0 %** | 0.2 / 2.0 % |
| 20,000-token prompt: prefill | 716.63 tok/s | **875.95 tok/s** | **+22.5 ± 2.4 %** | 4.2 / 2.5 % |
| 40,000-token prompt: decode | 30.94 tok/s | **50.65 tok/s** | **+63.7 ± 1.3 %** | 0.7 / 1.9 % |
| 40,000-token prompt: prefill | 670.97 tok/s | **815.28 tok/s** | **+21.5 ± 0.8 %** | 1.5 / 0.8 % |

#### 6-bit attention trunk probe (`SQ-20-T6xWo-U6`, negative result, 2026-12-06)

We tested encoding all 120 non-`Wo` attention matrices in `S6_K` while keeping all 24 `wo_ud` in `Q8_ROW` (preserving fused Q8 `Wo`) and the `S6_K` unembed unchanged (~216.5 MB/token saved vs `T8-U6`), built from pinned `SQ-20`. Pre-set promotion rule: run quality checks only if **both** short and 10k decode gain **≥ +3.00 %** and **> 3 SE**. Measured on our internal development parity engine (`STRATA_INK_M_INVARIANT=0`, `--draft off`, FP16 K/V, 10 alternating pairs after 7 soak pairs; **daytime non-quiet block** with external network traffic in 9 of 10 counted pairs and one Time Machine `backupd` busy sample in pair 4):
- Short decode (128 tok): 73.66 → 75.52 tok/s (**+2.53 ± 0.06 %**)
- 10k decode: 67.38 → 68.84 tok/s (**+2.17 ± 0.09 %**)
- 10k prefill: means 789.4 → 791.4 tok/s (noisy, per-pair ratio scatter +13.0 ± 17.4 %)

**Verdict: STOP.** Even at `gain + 3 SE`, neither decode case cleared the +3.00 % floor, so we ran no quality phase and did not ship a 6-bit trunk pack.

### The patch series for Strata v0.2.29 (v1.6.0)

In `v1.6.0` we ported all 56 patches onto unmodified **Strata `v0.2.29`** (tag `v0.2.29`, commit `3f72fa282604d2405e00a73c928c5076bc0c0df0`, engine `strata-inkling` `0.1.77`) in [`patches/strata-0.2.29/`](../patches/strata-0.2.29/README.md), keeping `patches/strata-0.2.24/` and `patches/strata-0.2.21/` unchanged.

- **What changed from `v0.2.24`:** Strata's Inkling Metal kernel directory (`engine/src/inkling2/metal/`) is unchanged between `v0.2.24` and `v0.2.29`; `ink_serve.h` gained picture-aware and parked-RAM/disk prefix caching (upstream `#7620`, CUDA backend only). Patches `0001`–`0051` and `0053` applied cleanly, `0052` took a header include merge, and `0054`–`0055` integrate Metal cross-slot prefix copying with `v0.2.29`'s prefix ranking: with opt-in enabled, the longest usable matching prefix wins (ties prefer same slot → clean GPU copy → parked RAM → disk; pinned copies exclude picture rows).
- **New env requirement on `v0.2.29`:** to turn on `v1.5`-style shared-prefix caching on this base, set **`STRATA_INK_PREFIX_COPY=1`** in the engine `"env"` block (off by default, so that without it prompt reuse works as in stock `v0.2.29`, by code review and CPU tests; one-token decode output is still not bit-identical to stock because patches 1–41 reorder arithmetic and pass an accuracy gate instead) **and** **`STRATA_INKLING_SHARED_PREFIX=1`** in Control's own process environment (for automatic pins).
- **Reproducibility & CPU checks:** `git am` of `0001`–`0056` onto `v0.2.29` reproduces tree `51abbef049e6d2d634abd7253c5198e3e8fcb7c6`, and two independent builds of the patched tree gave the exact same `0.1.77` binary (`sha256` `e8632c6f7d351a9bd9030e64ae71fe1245153d5a527793c27df775358c655433`; our own patched build, not Strata's shipped engine). On that tree, CPU CTest passed 10/10, upstream prefix tests 52/52 (copying off and on), expanded copy tests 54/54, Metal static checks 18/18, and both standalone unit tests passed.
- **GPU correctness check of the published `v0.2.29` binary** (our build, `sha256` `e8632c6f…`, 2026-12-11, normal use, not timed):
  - **Frozen windows:** identical to our `v0.2.24` publication build in all 6 sampled cells (16 records each), with the switch off and on; the switch-on output equals one-token decoding.
  - **Slots:** 7 of 7 identical on both the `SQ-20` and `T8-U6` packs (instrumented build).
  - **Long-context rings (`T8-U6`):** 20k (633 rows) and 32k (1,008 rows) pass on the release binary.
  - **Prefix sharing (`STRATA_INK_PREFIX_COPY=1`, `T8-U6`):** 5 × 64 row hashes identical to cold reads; two clean cross-slot copies of 17,920 tokens.
  - **Agent-turn short-read and decode-priority answers (`T8-U6`):** accepted (decode priority `k = 36` matched `k = 0` on 10 of 10).
  - Not bit-identical to stock Strata `v0.2.29`: patches 1–41 reorder arithmetic and pass an accuracy gate instead (the strict comparison with stock is recorded for information); the accuracy gate against stock and GPQA/IFEval quality slice carry over from our `v0.2.24` series by this sampled equality and were not re-run. Three first attempts were stopped by our own test tooling, not by the build (a start-up guard refused one before any GPU job ran, one compared against the wrong baseline—stock instead of our `v0.2.24` release—and one parser didn't know a new log line); all three were fixed, reviewed, and recorded in our notes, and the saved prefix-sharing run was re-judged offline.

#### Engine + pack headline on Strata v0.2.29 (`T8-U6`, 2026-12-11)

Measured 2026-12-11 (22:29–22:49 UTC, all our agents on hold) on the same **M3 Max 64 GB**: pristine source-built Strata `v0.2.29` (`0.1.77`, `49594e0e…`, switch off) with stock `SQ-20` (`v0.2.21`/`v0.2.22` file) vs our published 56-patch `v0.2.29` binary (`e8632c6f…`, `STRATA_INK_M_INVARIANT=1`) with the 8-bit `SQ-20-T8-U6` pack (**engine + pack, synthetic prompts**; 10 alternating AB/BA pairs after a 507 s / 7-pair soak, FP16 K/V, `--draft off`, AC power, Spotlight and photo daemons paused). *(Baseline note: `v1.4.0`'s headline baseline was the installed official Strata `0.1.72` binary, while these `v0.2.29` runs compare against our own pristine `0.1.77` source build of `v0.2.29`; each gain is against its own stock. Note that a Mac Terminal install of Strata `v0.2.29` or `v0.2.30` ships Inkling engine `0.1.73`—upstream has not rebuilt the Mac Inkling engine since `v0.2.25`—whereas both our baseline and patched builds come from the `v0.2.29` source and report `0.1.77`.)*

**Noise flag:** flagged noisy by our strict >1 MB outside-network rule even with all our agents on hold (soak pairs 1, 3, 5: 1.2–8.0 MB; counted pairs 2, 3, 7: 7.1, **37.7**, and 4.4 MB; most likely scheduled background jobs on this Mac (a regular ~3–6 MB upload every 5 minutes and a 37–43 MB download about every 30 minutes, matching no benchmark activity); not yet confirmed). All three cases passed their own precision checks (`unsteady`, `noisy_se`, and `noisy_cv` are all `false`, ratio half-shifts ≤ 0.06 %; per-case checks do not clear the run-level noise flag).

| Case (engine + pack, synthetic native bench, 10 pairs) | Pristine `v0.2.29` `SQ-20` | Patched `v0.2.29` + `T8-U6` (`M_INVARIANT=1`) | Paired gain ± SE | CV stock / tuned |
|---|---:|---:|---:|---:|
| Short decode (128 tok, 1 req) | 40.86 tok/s | **73.90 tok/s** | **+80.86 ± 0.23 %** | 0.13 / 0.36 % |
| 10k decode (1 req) | 38.08 tok/s | **67.59 tok/s** | **+77.50 ± 0.10 %** | 0.11 / 0.11 % |
| 10k prefill (1 req) | 831.89 tok/s | **982.26 tok/s** | **+18.08 ± 0.03 %** | 0.05 / 0.06 % |

#### Kernels/engine-only native speed on Strata v0.2.29 (two 10-pair runs, same `SQ-20` pack, 2026-12-11)

Two independent 10-pair AB/BA runs on the same **M3 Max 64 GB**, comparing pristine source-built Strata `v0.2.29` (`0.1.77`, `49594e0e…`, switch off) vs our published 56-patch `v0.2.29` binary (`e8632c6f…`, `STRATA_INK_M_INVARIANT=1`), **kernels/engine only, same `SQ-20` pack** (`v0.2.21`/`v0.2.22` file; 2-, 4-, and 8-request rows include the parity switch's own effect; FP16 K/V, `--draft off`, native synthetic `--bench`, AC power, Spotlight and photo daemons paused):
- **Run 1 (08:27–09:02 UTC, 610 s / 4-pair soak):** measured on an otherwise idle Mac, flagged noisy by our strict >1 MB outside-network rule (4.3–42.0 MB in 3 soak pairs; 4.4–6.6 MB in counted pairs 2, 4, 6, 8, 10). All 6 cases passed their own precision checks (`unsteady`, `noisy_se`, `noisy_cv` all `false`).
- **Run 2 (22:49–23:25 UTC repeat, all agents on hold, 616 s / 4-pair soak):** also flagged noisy by the same >1 MB outside-network rule (3.5–14.1 MB in 3 soak pairs; 7.2–8.0 MB in 5 counted pairs and **43.6 MB** in counted pair 5; most likely scheduled background jobs on this Mac (a regular ~3–6 MB upload every 5 minutes and a 37–43 MB download about every 30 minutes, matching no benchmark activity); not yet confirmed). Five of six cases passed their own precision checks and matched Run 1 within 0.03–0.17 percentage points; **8 requests at once failed its own SE/CV/halves checks** (`noisy_se: true`, `noisy_cv: true`, ratio half-shift −1.42 %, CV 1.47 / 0.87 %) and is labeled **unstable**.

| Case (kernels/engine only, same `SQ-20` pack) | Run 1 rates (stock → tuned) | Run 1 gain ± SE (CV) | Run 2 rates (stock → tuned) | Run 2 gain ± SE (CV) |
|---|---:|---:|---:|---:|
| Short decode (128 tok, 1 req) | 40.83 → **55.42** tok/s | **+35.73 ± 0.06 %** (0.17 / 0.11 %) | 40.81 → **55.46** tok/s | **+35.90 ± 0.07 %** (0.14 / 0.09 %) |
| 10k decode (1 req) | 38.13 → **51.97** tok/s | **+36.30 ± 0.12 %** (0.22 / 0.09 %) | 38.10 → **51.95** tok/s | **+36.35 ± 0.10 %** (0.17 / 0.10 %) |
| 10k prefill (1 req) | 831.82 → **981.67** tok/s | **+18.01 ± 0.02 %** (0.08 / 0.06 %) | 831.67 → **981.72** tok/s | **+18.04 ± 0.02 %** (0.07 / 0.07 %) |
| 2 requests, 128-tok aggregate decode | 64.47 → **77.94** tok/s | **+20.89 ± 0.04 %** (0.10 / 0.07 %) | 64.35 → **77.89** tok/s | **+21.04 ± 0.04 %** (0.08 / 0.09 %) |
| 4 requests, 128-tok aggregate decode | 92.93 → **111.72** tok/s | **+20.22 ± 0.09 %** (0.22 / 0.06 %) | 92.82 → **111.70** tok/s | **+20.34 ± 0.09 %** (0.21 / 0.13 %) |
| 8 requests, 128-tok aggregate decode *(speed only)* | 110.13 → **129.14** tok/s | **+17.26 ± 0.15 %** (0.35 / 0.32 %) | 111.01 → **128.07** tok/s | **+15.39 ± 0.50 %** *(unstable; CV 1.47 / 0.87 %)* |

### oMLX 0.8.2 through each server's API

Measured 2026-11-27 on the same Mac: oMLX 0.8.2 (MLX, with its own Inkling 2 model code) against Strata stock and our tuned build, each through its own OpenAI-compatible HTTP API, one server at a time. **The tuned build here is not the released binary:** it is an earlier build of the 39 patches (internal build id `642c02ca5`) in which patch 39 still used a 2,048-row ring instead of the released 1,536-row one. The two rings gave byte-identical logit dumps in separate checks, but the released binary itself was not timed against oMLX. Same streamed chat request on every server within a comparison (a short and a roughly 10,000-token prompt: 49 and 10,071 tokens in the main rows, one or two tokens more in the later sessions because of a different nonce line; 256 generated tokens, no prefix reuse, `reasoning effort low`), 3 blocks per server in rotated order, 3 requests per cell per block; mean of block means ± SE across blocks. oMLX's drafter (MTP) is on by default for this model and was turned off for the main rows.

| Measure (temperature 1.0) | Strata stock | Strata tuned (earlier 39-patch build) | oMLX, original checkpoint | oMLX, its own `oQ4e` checkpoint |
|---|---:|---:|---:|---:|
| Decode, short prompt (tok/s) | 42.5 ± 0.2 | 55.6 ± 1.0 | 36.4 ± 0.3 | 43.0 ± 0.2 |
| Decode, 10k prompt (tok/s) | 40.0 ± 0.1 | 52.1 ± 0.6 | 34.5 ± 0.1 | 40.1 ± 0.2 |
| Prefill at 10k (tok/s) | 767 ± 15 | 883 ± 10 | 639 ± 6 | 684 ± 2 |
| Time to first token, 10k prompt (s) | 13.14 ± 0.26 | 11.40 ± 0.13 | 15.76 ± 0.15 | 14.72 ± 0.04 |

The `oQ4e` column was measured in a later session the same day, alternating with the same tuned build, which read higher in that session (57.8 ± 0.7 and 54.2 ± 0.5 tok/s decode, 922 ± 2 tok/s prefill). Compared within its own session at temperature 1.0, the tuned build is **1.5×** oMLX on the original checkpoint for decode (1.38× for prefill) and **1.34–1.35×** oMLX on `oQ4e` for decode and prefill. Stock Strata is 17 % faster than oMLX on the original checkpoint for decode at the short prompt (16 % at 10k), and about level with oMLX on `oQ4e` (42.5 against 43.0 tok/s at the short prompt, from different sessions).

- **This is not a like-for-like kernel comparison.** Strata serves its own SQ-20 pack with hand-written Metal kernels; oMLX runs MLX on the original checkpoint or on its own `oQ4e` quantisation, which reads fewer bytes per token than SQ-20. The numbers say what each server does for the same chat request on this Mac, and nothing about which quantisation is more accurate.
- With oMLX's drafter on: +7 % decode at the short prompt and −7 % at 10k on the original checkpoint; −2 % and −7 % on `oQ4e`.
- Peak wired memory above idle (mean of the per-block peaks): Strata 24.6–25.1 GB (with its KV cache allocated for 65,536 tokens), oMLX 28.4 GB on the original checkpoint and 24.1 GB on `oQ4e`.
- A 20-item GPQA sanity pass at temperature 1.0 gave oMLX 16/20 (both checkpoints) and stock Strata 14/20; with 20 items and one pass that difference is not significant.
- The Mac was not quiet during these blocks (browser, `corespotlightd`, compile jobs); block-to-block spread stayed small next to the differences between servers. One prompt per length, one reasoning level, one generation length. oMLX's continuous batching and its SSD prefix cache were not used. Later oMLX versions were not measured.

### Upstream reports

- **`Q8_ROW` unembed offset (latent):** draft PR [`#7505`](https://github.com/Niko1221/Strata/pull/7505) against Strata `main` (opened 2026-11-29), with the reproduction kit, the fix as a patch, and our run's full output in [tools/strata-q8row-check](../tools/strata-q8row-check/README.md). On `main` at `8db8753d5`, 26 of 26 expectations of the kit's check held, including a step that turns DSpark on. Earlier runs with our internal scripts passed on `main` (where no drafter loaded, so that run says nothing about DSpark) and on `v0.2.21`. None of this is a DSpark quality test of the release or of the 8-bit pack. Not run: the DFlash 2 path (needs an M5 Max) and every non-Metal backend.
- **Local-attention ring overwrite (patch 39): fixed upstream in Strata `v0.2.24`.** Upstream issue [`#7024`](https://github.com/Niko1221/Strata/issues/7024) was closed and fix PR [`#7098`](https://github.com/Niko1221/Strata/pull/7098) by Grasseed was merged on 2026-12-02, and `v0.2.24` was released with it the same day. Our validation (2026-11-27) covered the engine part of the PR's original revision `b2496f1d3`, applied to the `v0.2.21` sources, and is in [this comment](https://github.com/Niko1221/Strata/pull/7098#issuecomment-7231012594), which also suggested hoisting the ring index out of the attention loops. Grasseed added that in a follow-up commit (`727394894`) and later extended the fix to the ring sites that were new in `v0.2.23`; all of it is in the merged PR. We did not test the PR's later revisions on their own. What we have for the merged code is our gate on `v0.2.24`: with stock `v0.2.24` as the reference, our series leaves prefill byte-identical. Our `v0.2.24` series therefore drops the fix (see the section on that series above).
- **Batch-invariant Metal parity (PR `#7639`):** we posted two comments on HundredBillion's [PR #7639](https://github.com/Niko1221/Strata/pull/7639): our M3 Max validation with `U1`+`U2` for `Q8_ROW` trunks and `S6_K` output heads ([comment 1](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7392555341), building on [Starwaves1's analysis](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7369630728)), and our register-blocked `R4` replacement showing +8.9 % / +13.4 % / +7.7 % multi-row aggregate decode on stock + `#7639` (native synthetic bench, conservatively flagged noisy for network traffic in 4 of 5 pairs; [comment 2](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7430828472)). Upstream closed `#7639` on 2026-12-08 for merge-conflict housekeeping with rebase invited (the Metal directory itself is unchanged through `v0.2.29`).
- **Kernel-tuning findings:** shared upstream as [issue #7528](https://github.com/Niko1221/Strata/issues/7528) (six standalone kernel ideas + 8-bit trunk results, inviting maintainer scope feedback before opening focused PRs).
- **Solo-promotion prompt re-read bug:** reported as [issue #8524](https://github.com/Niko1221/Strata/issues/8524) (reproduced twice on unmodified stock Strata `v0.2.24` / `0.1.72` with `STRATA_BATCH_TRACE=1`, finishing at 138 and 149 s: when a second request arrives while a solo request is reading a 20,045-token prompt, Control promotes the first request into an empty slot with `0` tokens reused and re-reads the entire prompt).
- **Multi-request prefill scheduling on Metal (`#7584`):** posted [this comment](https://github.com/Niko1221/Strata/issues/7584#issuecomment-7467435681) on `althere-am`'s [issue #7584](https://github.com/Niko1221/Strata/issues/7584); `althere-am` reported the problem, asked for these remedies first, and independently found (`128` vs `512`) and measured `STRATA_INK_PREFILL_MIN_SLOT=512` on stock `v0.2.28` (two 30k prompts: first answer 135 s vs 469 s) before our comment, which shared our M3 Max measurements on our tuned build (including why a first-read decoder still crawls without decode priority).
