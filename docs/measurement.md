# How we measure speed and correctness

An automated tuning loop is only as honest as its ruler. If the speed timer wobbles, the loop will chase noise and keep useless patches. If the correctness check is too loose, it will trade accuracy for speed; if it is too strict, it will throw away every valid GPU rewrite that changes the order numbers are added.

Sections 1–7 describe the release-loop baseline; section 8 uses other context lengths, slot counts and weight packs. Every measurement in sections 1–7 runs on the same machine and baseline setup: my M3 Max MacBook (64 GB unified memory), single-stream serving of Inkling 2 Mini on Strata v0.2.21 (`strata-inkling` 0.1.67) with the SQ-20 quantised weight pack (weights shrunk to fewer bits so they read faster) and DSpark (Strata's speculative drafter, a small model that guesses tokens ahead) turned off unless a test specifically measures DSpark. All runs sit under `caffeinate -i` (to stop macOS from sleeping), on AC power or guarded by a battery check (pause below 10 %, resume above 50 %), with one GPU job running at a time.

---

## 1. Measuring speed: the paired, alternating benchmark

Raw tokens-per-second numbers on a laptop cannot be compared across different times of day. During calibration (2026-11-24/25), the exact same unmodified Strata binary ran 3 to 9 % slower right after a heavy compile or idle period than it did once warmed up (rising from 39.6 to 40.92 tok/s on short decode, and from 729 to 802.9 tok/s on 10k prefill). Worse, in our first test of a no-op patch—a single comment added to a shader file—running the baseline first and the candidate second on a warming chip turned a ~2 % session drift into a fake +0.66 % speedup.

To cancel that drift, every speed test is a **paired, alternating benchmark** driven directly on the production `strata-inkling` binary (skipping HTTP and server overhead):

- Each candidate runs against the current kept build in **5 pairs per test case** (10 pairs for cumulative stock-versus-head runs), flipping the order on every pair (A then B, then B then A, and so on) so a steady warm-up or thermal drift hits both builds equally.
- Each process runs one unreported warm-up pass before timing starts, and after our noise audit (below) we also added **one discarded warm-up pair** at the start of every benchmark.
- We measure three cases: **short decode** (generating 256 tokens—word pieces—one at a time after a 128-token prompt), **10k decode** (generating 128 tokens after a ~10,000-token prompt), and **10k prefill** (reading that ~10,000-token prompt in 512-token chunks).

On a quiet Mac, this setup is very repeatable: stock-versus-stock paired noise sits at 0.19 to 0.28 % standard deviation (up to 0.48 % on a no-op candidate), giving a **standard error** (our measure of timing uncertainty) of roughly 0.1 to 0.2 % at 5 pairs. Under our keep rules (`program.md` v0.5), a patch is kept only if at least one of the three cases improves by more than **0.3 %** and more than **3 standard errors**, with no other case slowing down by more than **1 %** and **3 standard errors**.

One accounting rule matters when reading our results: each candidate is timed against the build it sits on, not against stock, so per-patch percentages do not simply add up. Total progress is always measured separately in a **10-pair stock-versus-head run**.

### The noise audit, the warm-up pair, and what disturbs laptop runs

The runner checks before and during every run for power-source changes or competing inference processes (`strata-inkling`, `strata serve`, or MLX); any pair interrupted by a power switch or competing engine is discarded and rerun. Even so, everyday Mac activity shares unified memory bandwidth with the GPU.

Mid-project (2026-11-26), after daytime runs started showing erratic standard errors, we ran a full **noise audit** over all 86 benchmarked rows completed up to that point. We flagged any case as noisy if its paired standard error exceeded **0.40 %** (~2× worst calibrated SE) or its base-arm coefficient of variation (run-to-run spread divided by the mean) exceeded **1.0 %** (4–8× calibrated CV). The audit found **35 of 86 rows (41 %) were noisy** and pinned down four clear causes:

- **Daytime Mac use (strongest factor):** 53 % of daytime rows (26 of 49, 08:00–23:00) were noisy versus 24 % at night (9 of 37, Fisher `p = 0.008`). Playing chess on lichess.org (Stockfish in the browser) dropped head decode speed from ~43.7 to 36.8–42.9 tok/s and inflated SEs 3 to 10×—turning a real +0.97 % patch (`astra-005r`) into a noisy +3.66 ± 2.03 % revert and making a clean 10k win (`astra-011r`) look like a −1.50 % short-context regression. Working with images in the ChatGPT app and Chrome pushed macOS WindowServer to 78 % CPU and cut prefill from ~800 down to 264–588 tok/s.
- **Pair 0 (the first pair of a benchmark):** Pair 0 was more than twice as likely to sit >1 % off the row median as pairs 1–4 (23 % vs ~10 %), and worst on 10k prefill (34 % vs ~10 %; dropping pair 0 cut median prefill SE from 0.148 % to 0.078 %).
- **First candidate after an idle gap:** The first row after a >25-minute gap was noisy 73 % of the time (8 of 11) versus 36 % (27 of 75) for back-to-back runs (`p = 0.044`).
- **Background macOS bursts and 68 W charger pauses:** Even with all user apps closed—and even after disabling Spotlight volume indexing (`sudo mdutil -a -i off`)—macOS still launched bursts of CoreSpotlight app-content indexing (`corespotlightd` at 160–280 % CPU), `mediaanalysisd`, and lingering browser tabs (WebKit web-content processes at 65–100 %). On our 68 W travel adapter, sustained GPU load slowly drained the battery until the guard paused at 9 % and waited ~40 minutes to recharge past 50 %.

That audit drove three concrete upgrades to the harness: (1) adding **one discarded warm-up pair** at the start of every benchmark; (2) recording a **per-pair environment snapshot** (battery %, charging state, thermal warning, and busiest CPU process) and automatically routing noisy reverts to a **`noisy-revisit`** list instead of silently discarding good ideas; and (3) turning Spotlight indexing off during long GPU runs (and remembering to turn it back on afterward with `sudo mdutil -a -i on`).

<details>
<summary>Stock-versus-stock noise table, benchmark flags, cycle timings, and profiling note</summary>

Measured 2026-11-24/25 on unmodified stock v0.2.21 (`harness` 490454ad8) against itself, 10 alternating pairs per case, AC power, `--bench --prompt-ids @file --chunk 512 --draft off`:

| Case | Stock steady mean (tok/s) | Run SD (CV) | Paired ratio SD | SE at 5 pairs | SE at 10 pairs |
|---|---|---|---|---|---|
| Short decode (128 → +256) | 40.92 | 0.092 (0.23 %) | 0.251 % | 0.112 % | 0.079 % |
| 10k decode (~10k → +128) | 38.25 | 0.074 (0.19 %) | 0.277 % | 0.124 % | 0.088 % |
| 10k prefill (~10k prompt) | 802.92 | 1.023 (0.13 %) | 0.190 % | 0.085 % | 0.060 % |

- **No-op drift proof (`n01`):** Fixed A-then-B order gave +0.66 ± 0.32 % on short decode; a 10-pair rerun of the same binary gave −0.34 ± 0.15 % (short), +0.08 ± 0.07 % (10k), and −0.16 ± 0.14 % (prefill), with paired ratio SD up to 0.48 %.
- **Contaminated vs quiet re-measure (`astra-005r`/`005r2` and `astra-011r`):** `astra-005r` ran +3.66 ± 2.03 % during browser use and measured +0.97 ± 0.07 % (short) / +0.82 ± 0.11 % (10k) quietly. `astra-011r` ran −1.50 ± 0.53 % (short) during browser use and +0.09 ± 0.28 % (short) / +4.70 ± 0.09 % (10k) over 10 quiet pairs.
- **Wall-clock budget per candidate (5 measured pairs):** ~15–17 minutes when passing—shader lint (`msl_check`) ~1 s, CMake incremental build 6.5–8.3 s (budget 2 min), correctness gate ~5.3–6.5 min depending on per-visit checks (budget 10 min), paired benchmark ~9.3–11 min at ~111 s/pair plus warm-up pair (budget 20 min).
- **A note on GPU profiling:** Apple GPUs do not expose per-dispatch hardware counters inside a single command buffer. Our first profiler submitted each of ~1,303 dispatches as its own command buffer (`GPUEndTime - GPUStartTime`), which inflated the serial sum to 2.7× real step time (58.6 vs 21.9 ms) because every command buffer paid a ~7 µs floor and lost overlap. Later **in-situ prefix sweeps** (running the first *k* barrier groups in one real command buffer and taking differences) summed to 98.8 % of true GPU time, and a `run_graph` host split separated CPU encoding (0.47 ms before `fable-017`, hidden down to 0.03 ms + 1 µs inter-buffer stall afterward) from Metal launch/wake overhead (0.36 ms total GPU idle).

</details>

---

## 2. Correctness checking: why end-to-end output checks failed

Every candidate patch is always judged against **unmodified stock Strata v0.2.21**, never against the previous kept build, so tiny numerical errors cannot compound from one patch to the next.

Before any fine-grained check runs, every candidate must pass three fast rules:

1. **Build and shader lint:** Shader edits must pass a standalone Metal syntax check (`msl_check`) and compile within 2 minutes. Only allowlisted Metal shader, dispatch, and (from 2026-11-26) Metal runtime (`mtl_rt.{mm,h}`) files may change; edits to timing hooks, samplers, weights, or precision are rejected before building.
2. **Determinism:** Every decode test prompt runs twice, and both outputs must be byte-for-byte identical. This catches GPU race conditions immediately.
3. **Bit-exact fast path (and prefill lock):** If every decode and prefill dump is **bit-exact** (identical down to the last bit) against stock, the candidate clears the gate immediately. If a candidate changes prefill bytes at all, it is benchmarked for data and **held aside** (`held-prefill-changed`) rather than kept, because our fine-grained check below only verifies decode. (One real candidate—`neon-005`—triggered this lock automatically.)

The hard problem is **valid GPU rewrites that are not bit-exact**. Faster GPU kernels often add floating-point numbers in a different order (for example, splitting a sum across parallel threads). Because computer arithmetic has finite precision, adding the same numbers in a different order causes tiny last-digit shifts called **floating-point rounding**.

Our first gate tried to catch bugs by comparing **end-to-end logits**—the final raw score the model gives every word in its 200,058-word vocabulary before picking the next token—and **greedy parity** (always picking the top-scoring token and requiring the first 64 generated tokens to match stock). Calibration on real kernels (2026-11-24/25) proved that approach does not work for Inkling 2 Mini.

Inkling 2 Mini runs 12 of its 24 layers three times per token, for **48 layer visits** in total. Across 48 visits, tiny harmless rounding shifts amplify and snowball into big swings in the final logits—especially on structured text like JSON tool calls, where plain prose barely moves. In calibration over 4,041 prompt positions:

- Harmless changes in addition order pushed the output distribution difference (**KL divergence**, a standard distance measure between two probability distributions) up to `9.9e-3` and broke the 64-token greedy match as early as token 11 or 12.
- Meanwhile, a deliberately planted **0.1 % math bug** in a normalisation kernel landed at `2.0e-2`—barely twice as large as a harmless reorder.
- Worse, truncating a normalisation layer's output down to half precision (`2.0e-2` KL) passed both 64-token greedy matches untouched.
- Even **mean ΔNLL** (change in negative log-likelihood, measuring how surprised the model is by the true next token) stayed flat for every bug up to 1 % and only moved at a 10 % error.

In short, end-to-end logits had no safe threshold: any tight limit rejected harmless GPU rewrites, while any loose limit admitted real bugs. Today, end-to-end KL, top-1 agreement, and the greedy check are logged for context only (alongside coarse sanity guards: no non-finite logits and `|mean ΔNLL| ≤ 0.02` nats).

<details>
<summary>Calibration numbers: harmless reorders vs planted bugs on end-to-end logits</summary>

Measured 2026-11-24/25 across 4,041 decode positions (`factual` 301, `code` 772, `tool_call` 569, `poetry` 399, `long_head` 2,000; `INK_DUMP_CHUNK=1`) and 256 sampled prefill rows (`long_2048`, four 512-token chunks). All patches were deterministic across repeated runs.

| Patch | Class | Decode mean KL | Decode max KL | Decode top-1 | Mean ΔNLL (nats) | 64-tok greedy (`code` / `long`) |
|---|---|---:|---:|---:|---:|---|
| `n01` comment only | no-op | `0` | `0` | `1.0000` | `0` | match / match |
| `n09` split-K merge reversed | benign | `6.3e-4` | `0.10` | `0.9946` | — | match / match |
| `n02` split-K 8 → 4 parts | benign | `1.0e-3` | `0.42` | `0.9926` | `-0.0002` | match / match |
| `n03` rmsnorm add order | benign | `5.0e-3` | `4.62` | `0.9854` | `+0.0003` | **diff at 12** / match |
| `n07` split-K 8 → 2 parts | benign | `6.5e-3` | `5.84` | `0.9896` | — | match / match |
| `n08` `tg_sum` reversed | benign | `9.9e-3` | `11.5` | `0.9839` | — | **diff at 22 / 11** |
| `n04` rmsnorm × 1.001 | **wrong (0.1 %)** | `2.0e-2` | `8.14` | `0.9762` | `-0.0024` | diff at 12 / match |
| `n05` rmsnorm via half | **wrong (fp16)** | `2.0e-2` | `9.68` | `0.9787` | `-0.0060` | **match / match** |
| `n06` rmsnorm × 1.01 | **wrong (1 %)** | `3.2e-2` | `14.2` | `0.9698` | `-0.0025` | diff at 22 / 11 |
| `n10` rmsnorm × 1.10 | **wrong (10 %)** | `8.9e-2` | `13.2` | `0.9097` | `+0.0718` | not run |

Note: `n05` (half-precision output) also produced `0` prefill KL, showing why prefill checks alone cannot catch decode precision bugs. Worst KL spikes sat in `tool_call` (JSON and special tokens); `factual` and `poetry` barely moved (`~1e-7` on split-K changes).

</details>

---

## 3. The per-visit check: stopping rounding from snowballing

If rounding only looks big because it compounds across 48 layer visits, the cleanest way to measure a kernel is to **stop errors from passing from one visit to the next**.

During reference setup, we run unmodified stock once and record its **hidden state**—the vector of numbers passing between layers—at the entry and exit of every one of the 48 visits (plus the embedding and final normalisation stages). When a non-bit-exact candidate runs, our harness overwrites the candidate's input at the start of every single visit with stock's exact recorded hidden state, runs one visit of the candidate's kernels, and measures the **relative L2 error** (the size of the difference between candidate and stock outputs divided by the size of stock's output).

Because each visit starts clean, harmless floating-point rounding stays tiny while any real math bug stands out locally. We tested this across **14 calibration patches** (7 harmless reorders and 7 deliberately planted bugs from 0.1 % to 10 %) over up to 1,140 prompt positions (`code` 300, `tool_call` 200, and—for the second calibration round—`long` 640, reaching past position 256 where Strata switches to **split-K attention**, splitting the attention scan across parallel GPU groups).

Calibration also caught a subtle trap in how we summarised those errors:

- On **normalisation** kernels (which rescale layer outputs so numbers stay in a healthy range), even a 0.1 % bug spiked individual `(position, visit)` cells up to `1e-1`, so a simple single-cell ceiling (`3e-3`) separated benign from wrong by ~30× on both sides.
- On **Mixture-of-Experts (MoE)** kernels (where only 8 of 128 expert sub-networks run for each token) and weight-unpacking kernels, however, a 0.1 % error only reached `1.0e-3` to `1.1e-3` at its worst cell—sneaking right under `3e-3`.

Switching to the **pooled 99th percentile (p99)** across all `(position, visit)` cells solved both at once. Across all 14 calibration patches:

- Every harmless reorder stayed at or below **`8.4e-6`** at p99.
- Every planted bug (0.1 % to 10 %, across norms, attention, MoE, and dequant) was at least **`2.0e-4`** (`1.99e-4`) at p99.

Our gate fails a candidate if its pooled p99 exceeds **`4e-5`** (leaving roughly a **4.8× to 5× safety margin** on both sides) **or** if any single cell exceeds **`3e-3`**. When the recording/injection flags are unset, the hook is proven inert: its logit dumps are byte-identical to the shipped Strata binary, and injecting stock's own recording produces exact zero error at every position and visit. At our final 36-keep head (`63e0b8f42`), the accumulated pooled p99 against stock is **`7.72e-6`**—below even the worst benign reorder (`8.4e-6`) from calibration.

<details>
<summary>All 14 calibration patches and how the per-visit hook works</summary>

Pooled relative L2 errors over visits 1..48 (`n02`–`n10` on `code` 300 + `tool_call` 200 = 500 positions; `n11`–`n15` on `code` 300 + `tool_call` 200 + `long` 640 = 1,140 positions; SQ-20 pack, DSpark off, 2026-11-25):

| Patch | Area & change | Class | Median | p99 | Max |
|---|---|---|---:|---:|---:|
| `n11` | MoE combine reversed | benign | `3.8e-8` | `8.0e-8` | `1.7e-7` |
| `n12` | MoE GEMV reduction reversed | benign | `8.8e-8` | `1.8e-7` | `3.7e-7` |
| `n09` | Split-K merge reversed | benign | `0` | `2.2e-7` | `4.8e-7` |
| `n02` | Split-K 8 → 4 parts | benign | `0` | `2.3e-7` | `4.2e-7` |
| `n07` | Split-K 8 → 2 parts | benign | `0` | `2.3e-7` | `4.0e-7` |
| `n03` | RMSNorm add order | benign | `1.2e-7` | `3.7e-6` | `2.9e-5` |
| `n08` | `tg_sum` reversed (every norm) | benign | `8.5e-7` | **`8.4e-6`** | `1.1e-4` |
| `n05` | RMSNorm output via half | **wrong** | `5.1e-5` | **`2.0e-4`** | `9.6e-2` |
| `n13` | MoE one expert × 1.001 | **wrong** | `1.8e-4` | `5.4e-4` | `1.0e-3` |
| `n14` | MoE gate dequant × 1.001 | **wrong** | `3.3e-4` | `6.9e-4` | `1.1e-3` |
| `n15` | MoE all experts × 1.001 | **wrong** | `3.8e-4` | `7.4e-4` | `1.0e-3` |
| `n04` | RMSNorm × 1.001 | **wrong** | `4.6e-4` | `1.9e-3` | `1.8e-1` |
| `n06` | RMSNorm × 1.01 | **wrong** | `4.6e-3` | `4.2e-2` | `2.4e-1` |
| `n10` | RMSNorm × 1.10 | **wrong** | `4.9e-2` | `2.1e-1` | `3.6e-1` |

- **Mechanism:** Hook commit `6f070b4e9` (`ink_metal_runner.h`, +129/−1 lines) splits the Metal command graph at visit boundaries using Strata's existing `run_graph_seg` callback. Env vars: `INK_VISIT_MODE=record|inject`, `INK_VISIT_FILE`, `INK_VISIT_OUT`. In inject mode it overwrites `b_cur` (and `b_bank_out` on loop passes 1 and 2) at each visit entry, plus `b_cur` after visit 47 so the final norm stays local too.
- **Cost:** ~53 s wall time per non-bit-exact candidate for 1,140 positions (~25–30 ms/position plus process start). Stock recordings are 0.46 MB per position, written once during `--make-ref`.

</details>

---

## 4. The long-context window: checking attention near 10,000 tokens

The standard decode dumps stop at 2,000 tokens and the base per-visit check stops at 640 tokens. That leaves a gap for kernels whose behaviour changes at long context—especially split-K attention, which divides the saved **KV cache** (the memory of earlier tokens in the conversation) across parallel GPU threadgroups. When `astra-011r` doubled attention splits from 8 to 16 and won +4.7 % at 10,000 tokens, we needed proof that its math stayed clean out at 10k, not just at 640 tokens.

Recording every hidden state across 10,000 single-token steps would take too long, so we built a **long-context window check** (`program.md` v0.5 addendum):

1. Prefill the first **9,744 tokens** of the 10,000-token document normally using 512-token chunks (fast, no recording).
2. Hash the entire cached state at position 9,744—all global K/V cache rows, sliding-window rings, and short-convolution histories—and compare that hash against stock's.
3. Run the per-visit state-injection check on the final **256 tokens** (positions 9,744..9,999) using the same `4e-5` p99 and `3e-3` max limits.

The state hash acts as a strict guard: `MATCH` proves the candidate's prefill left bit-identical memory up to token 9,744, so any error in the 256-token window is strictly local. `MISMATCH` means prefill diverged, so the candidate is held (`held-prefill-changed`) rather than cleared. Running the window adds only about 30 seconds per non-bit-exact candidate. At our final 36-keep head (`63e0b8f42`), the window returns `MATCH` with pooled p99 **`7.35e-6`**.

<details>
<summary>Long-context window validation numbers (positions 9,744..9,999)</summary>

Validated 2026-11-25 on hook commit `e006ac694` (`INK_DUMP_SKIP=9744 INK_VISIT_FROM=9744 INK_DUMP_CHUNK=1 --max-context 16384 --draft off`). Stock recording: 25.8 s once (118 MB). Candidate runtime: ~27–29 s.

| Build tested | Start-state hash | Visit median | Visit p99 | Visit max | Plain decode KL (256 pos) |
|---|---|---:|---:|---:|---|
| Stock self-check | `MATCH` | `0` | `0` | `0` | `0` (byte-identical) |
| `n04` norm × 1.001 (guard test) | **`MISMATCH`** | `6.1e-3` | `1.1e-1` | `3.6e-1` | — |
| Batch-3 head `01300bb82` | `MATCH` | `0` | `0` | `0` | `0` (byte-identical) |
| `+ astra-011r` (16 splits, `fddb1fee7`) | `MATCH` | `1.5e-7` | `3.6e-7` | `5.0e-7` | mean `3.4e-5`, max `1.4e-3`, top-1 256/256 |
| Final 36-keep head `63e0b8f42` | `MATCH` | — | `7.35e-6` | — | — |

The hook is inert when env vars are unset (byte-identical `--dump-ref` against the previous reference binary).

</details>

---

## 5. End-to-end quality checkpoints: GPQA and IFEval

Engine-level checks verify numerical closeness on fixed prompts, but once per working session we also serve the tuned binary through the real `strata serve` server (pointing its `exe` path at our build) and run real benchmark tasks at normal **temperature 1.0** sampling:

- **50 GPQA Diamond items** (hard graduate-level science multiple-choice questions).
- **100 IFEval prompts** (verifiable instruction-following tasks covering 154 individual instructions).

Both slices are frozen once with a fixed random seed (`20261125`) so every checkpoint runs the exact same questions.

We judge the tuned build item-by-item against a **fresh stock run** made on the same server version and settings (our older stock baseline is kept only as a sanity check). That precaution paid off immediately: Strata's server layer (`Control 0.1.68`) had introduced a default 2,048-token thinking cap at effort `low`, whereas our earlier baseline had used 24,576 tokens. Pinning `"inkling_thinking_budget": 24576` on both runs let our fresh stock run reproduce the older baseline cleanly (identical 39/50 on GPQA with zero flips, and 87 vs 86/100 on IFEval).

**Tip for unforced benchmarks on Strata (`answer_room`):** Strata's default `answer_room` ends an Inkling reply's thinking early—keeping a quarter of `max_tokens` (at least 512 tokens, at most half) for the answer—when the request sets no thinking budget (for Inkling 2 Mini, from `max_tokens` 16 up). For any benchmark that should not be cut this way, set `"answer_room": false` or an explicit thinking budget in your serve config.

We score each test with a one-sided **exact McNemar's test** (a paired statistical test looking only at items where the two builds disagree): a checkpoint **FAILs** if either GPQA or prompt-level IFEval drops with `p < 0.05` (one-sided, tuned worse), or if the tuned build produces more than 2 extra non-answers or truncated replies.

Across the project, **all four quality checkpoints PASSED** against the fresh stock run (39/50 GPQA, 87/100 IFEval prompt):

- **5 keeps (`5035fbc12`, 2026-11-25):** GPQA 39/50 vs 39/50 (`p = 0.656`), IFEval prompt 87/100 vs 87/100 (`p = 0.623`).
- **11 keeps (`585b3fe3b`, 2026-11-26):** GPQA 40/50 vs 39/50 (`p = 0.813`), IFEval prompt 89/100 vs 87/100 (`p = 0.856`).
- **28 keeps (`1a65e18e7`, 2026-11-26):** GPQA 40/50 vs 39/50 (`p = 0.875`), IFEval prompt 89/100 vs 87/100 (`p = 0.828`).
- **34 keeps (`51d8a2544`, 2026-11-27):** GPQA 40/50 vs 39/50 (`p = 0.875`), IFEval prompt 89/100 vs 87/100 (`p = 0.828`)—identical item-for-item to the 28-keep run, as expected because all six intervening keeps were bit-exact and Strata's serving sampler is seeded.

The final two keeps (`neon-052` and `neon-053`) landed after the 34-keep checkpoint; both are bit-exact on prefill and do not touch decode, so served outputs are identical and a new quality run is not needed.

<details>
<summary>Quality checkpoint rules, slice details, and full run table</summary>

- **Frozen slice (seed `20261125`, stored in the quality harness):** 50 of 198 GPQA Diamond items (22 Chemistry, 18 Physics, 10 Biology; full-set stock 156/198 = 78.8 %, slice 39/50 = 78.0 %) and 100 of 541 IFEval prompts / 154 instructions (full-set stock 480/541 = 88.7 %, slice 86/100 in old cell / 87/100 fresh stock).
- **Serving config:** `strata serve` on port 8082, SQ-20 pack, `--max-context 65536`, `--draft off`, `"drafting": "off"`, `"inkling_thinking_budget": 24576`, T 1.0, top-p 1.0, top-k 64, `parallel` 1, effort `low`, Metal. Runtime ~70 min per build (~140 min for stock + head).
- **Verdict rules:** Exact one-sided McNemar on GPQA and prompt-level IFEval (FAIL `p < 0.05`, WARN `p < 0.20`); 10,000-draw prompt bootstrap on instruction-level IFEval (reported, WARN `p < 0.05`); FAIL on > 2 excess GPQA non-answers or > 2 excess IFEval token-ceiling truncations; any missing/errored item is `INVALID`.

| Run (UTC) | Build (keeps) | GPQA vs fresh stock | IFEval prompt vs fresh stock | IFEval instr diff (95 % CI) | Verdict |
|---|---|---|---|---|---|
| `20261125T163759Z` | Fresh stock (`0`) | 39/50 (vs old 39/50, 0 flips) | 87/100 (vs old 86/100, +1) | +0.6 pts (0.0..+2.0) | PASS (ref) |
| `20261125T191213Z` | `5035fbc12` (5) | 39/50 (3/3 flips, `p=0.656`) | 87/100 (5/5 flips, `p=0.623`) | −0.6 pts (−5.3..+3.9) | **PASS** |
| `20261126T012958Z` | `585b3fe3b` (11) | 40/50 (2/3 flips, `p=0.813`) | 89/100 (3/5 flips, `p=0.856`) | +1.3 pts (−2.1..+5.1) | **PASS** |
| `20261126T154807Z` | `1a65e18e7` (28) | 40/50 (1/2 flips, `p=0.875`) | 89/100 (4/6 flips, `p=0.828`) | +1.3 pts (−2.6..+5.4) | **PASS** |
| `20261127T063921Z` | `51d8a2544` (34) | 40/50 (1/2 flips, `p=0.875`) | 89/100 (4/6 flips, `p=0.828`) | +1.3 pts (−2.6..+5.4) | **PASS** |

</details>

---

## 6. Measuring speculative decoding (DSpark)

Once the kernel loop rested at 36 keeps (`63e0b8f42`), we ran a dedicated **2×2 experiment** (2026-11-27) comparing stock vs tuned with **DSpark off vs on** in two modes:

1. **Greedy engine bench (best case for DSpark):** 6 rotating/reversing rounds (round 0 warm-up excluded) on short code (128 → +256) and 10k long text (~10k → +128), with no adaptive governor so drafting always stays on.
2. **Real serving through `strata serve` at temperature 1.0:** the first 20 frozen GPQA items run in an ABBA layout across two 10-item passes (`--draft-adapt` adaptive governor enabled, matching default `strata serve`). Because our tuned build is not bit-exact, its sampled continuations diverge from stock after a few hundred tokens and have different output lengths, so we compare **per-item decode rates (tok/s)** rather than raw wall seconds.

The two measurements told a sharp, practical story:

- **At real settings (T 1.0 through `strata serve`), DSpark makes *both* builds slower:** stock loses **13.0 ± 1.3 %** per-item paired (−16.9 % token-weighted) and tuned loses **24.3 ± 1.4 %** (−27.1 % token-weighted), because only **17.5–18.7 %** of drafted tokens are accepted while break-even sits at ~32 % (stock) and ~47 % (tuned). Tuned with DSpark off ran **+32.9 ± 0.5 %** faster end-to-end than stock off (54.35 vs 41.25 tok/s token-weighted); turning DSpark on wiped out the entire gain (+0.6 ± 1.9 % vs stock off).
- **Even at greedy T 0 (DSpark's best case, 55–58 % acceptance), tuning and DSpark do not stack:** DSpark lifts stock (+26.4 % short, +35.3 % 10k), but on our tuned build it actually **slows short decode by −5.5 ± 0.18 %** and ties at 10k (+1.2 ± 0.83 %). A speculative verify step runs multiple rows (`M ≥ 2`), which still execute stock kernels (~49 ms short / ~60 ms 10k on both builds), while our patches made plain single-token steps 26–27 % faster (18.0 vs 24.5 ms), raising break-even past measured acceptance.

Hence our serving recommendation: **always run the tuned build with `--draft off`**.

<details>
<summary>Full 2×2 DSpark numbers (greedy bench and T 1.0 serve)</summary>

**Part (a) — Greedy engine bench** (5 measured rounds after warm-up, M3 Max 64 GB, Spotlight indexing active in background):

| Cell | Short decode (256 tok) | 10k decode (128 tok) | Acceptance (short / 10k) | Spec step vs plain step |
|---|---:|---:|---|---|
| Stock, DSpark off | 40.86 ± 0.03 tok/s | 38.23 ± 0.02 tok/s | n/a | 24.5 / 26.2 ms plain |
| Stock, DSpark on | 51.67 ± 0.03 tok/s (+26.4 %) | 51.75 ± 0.03 tok/s (+35.3 %) | 54.9 % / 58.4 % | 49.5 / 60.3 ms (2.02× / 2.31× plain) |
| **Tuned, DSpark off** | **55.48 ± 0.06 tok/s (+35.8 %)** | **51.63 ± 0.18 tok/s (+35.1 %)** | n/a | 18.0 / 19.4 ms plain |
| Tuned, DSpark on | 52.45 ± 0.06 tok/s (−5.5 % vs off) | 52.23 ± 0.28 tok/s (+1.2 % vs off) | 54.9 % / 58.4 % | 48.8 / 59.8 ms (2.71× / 3.09× plain) |

At 10k greedy, DSpark on broke exact parity with DSpark off at token 11 in all 6 rounds on **both** stock and tuned (known upstream verify-vs-plain difference).

**Part (b) — End-to-end `strata serve` at T 1.0** (20 GPQA items, ABBA, `--draft-adapt`, thinking budget 24,576):

| Config | Output tokens | Token-weighted decode | Per-item mean ± SE | Paired vs off | Acceptance |
|---|---:|---:|---:|---:|---:|
| Stock, off | 21,505 | 41.25 tok/s | 41.33 ± 0.08 | — | n/a |
| Stock, DSpark | 21,069 | 34.28 tok/s | 35.95 ± 0.55 | **−13.0 ± 1.3 %** | 18.7 % |
| **Tuned, off** | 29,993 | **54.35 tok/s** | **54.91 ± 0.14** | **+32.9 ± 0.5 %** (vs stock off) | n/a |
| Tuned, DSpark | 22,890 | 39.60 tok/s | 41.59 ± 0.78 | **−24.3 ± 1.4 %** | 17.5 % |

Caveats: 20 thinking-heavy GPQA items (one run per config; quality of tuned+DSpark outputs was not separately scored); greedy bench used one prompt per context (41–100 speculative steps).

</details>

---

## 7. Known blind spots (what our checks do not prove)

None of these gates is a formal mathematical proof. Here is every gap we know about:

- **Errors well below 0.1 % can slip through.** Linearly extrapolating from our MoE/dequant calibration (`n13`–`n15`), a systematic bug around 0.01 % sits below our `4e-5` p99 noise floor and would pass the per-visit check.
- **Prefill math rewrites are not verified.** The per-visit check only runs on single-token decode (`M = 1`), never on multi-token prefill kernels. Any speed patch that changes prefill bytes is held aside (`held-prefill-changed`) rather than cleared; all 36 speed patches leave prefill 100 % byte-identical to stock (verified across 24 chunk sizes from 2 to 511 tokens and deterministic across repeated runs). Patch 39 (`metal: size the local K/V ring for window plus chunk (fix overwrite)`, using upstream PR `#7098`'s 1,536-row page-rounded sizing with hoisted ring index) then intentionally changes prefill past token 1,024 to fix stock Strata's local-attention ring overwrite (`#7024`), validated separately against the one-token path and upstream's `--ring-check` (+80 MiB KV/slot; quiet 10-pair speed vs `#38`: −0.08 ± 0.05 % short, −0.48 ± 0.37 % 10k noisy, −0.05 ± 0.04 % prefill—no measurable cost; gate reference updated to stock + ring fix).
- **Several real-world serving paths are never exercised by the release-loop gate.** The gate every candidate went through ran SQ-20 with one slot, DSpark off and a 16,384-token context limit: single-token decode dumps on prompts up to 2,000 tokens, chunk-512 prefill dumps at 2,048 tokens and last-row prefill dumps at 2,048 and 10,000 tokens, and, for decode patches that were not byte-identical, the per-visit check (640 positions deep on the long prompt) plus one 256-token window at 9,744–9,999 on one document. It did not run multi-user (multi-slot) serving, full DSpark-on serving, or contexts past 16,384 tokens. Checked separately, not per candidate: a sweep of 24 chunk sizes up to 2,304 tokens, the ring-fix validation up to 4,352 tokens including the forced batch-split path, and on 2026-11-28 ([section 8](#8-checks-outside-the-release-loop-gate)) a 32,000-token prompt (upstream's `--ring-check` and chunked prefill against one-token steps) and the first slot at 2 and 4 request slots. Those passed, but they are one-off checks of the release build against itself on one prompt set, not gates that each patch passed, and full DSpark-on serving quality remains unchecked. **All 36 speed patches have now completed edge-case code reviews** (first 11 by Claude, Fable's 10 by GPT-6.2 Astra, remaining 15 by Claude Fable 5.2): zero serving-breaking bugs were found in our kernel patches, and the reviews yielded three kept-by-decision fixes (`fable-023` nil-encoder checks, `neon-056` `pf64` max-threads guard, and patch 39 fixing stock Strata's Metal ring overwrite).
- **Subnormal half-precision assumption (`neon-023`).** Prefill SF4 weight decoding relies on exact FP16 subnormal conversion—verified bit-identical on M3 Max, though a GPU or compiler setting that flushes subnormal halves to zero would break prefill silently.
- **Quality checkpoints have low statistical power—and stay below 1,024 prompt tokens.** With 50 GPQA items and 100 IFEval prompts, the checkpoint only reliably catches large regressions (~5 or more net missed items), not a subtle 1-point drift, and because those prompts stay under 1,024 tokens they do not measure how much stock's ring bug affected long-prompt answers. The final two speed keeps after the 34-keep pass (`neon-052`, `neon-053`) and fixes `#37`–`#39` are bit-exact on decode and below-1,024 prefill, so served outputs on the quality slices are identical and no new quality run is needed.
- **The single-cell rule can fire on a correct patch.** The per-visit check injects stock's state at every visit, but inside a visit the router still picks its top 8 experts from freshly computed scores. When ranks 8 and 9 are nearly tied, a last-digit rounding difference can swap one expert and move that one cell by several percent. We met this once, on the 8-bit trunk pack (one cell of 32,000 at `5.7e-2`; the diagnosis is in [results.md](results.md#the-8-bit-trunk-pack-sq-20-t8-u6)); the kernel involved was correct. It did not occur in any SQ-20 gate run, but nothing rules it out at an untested position, and such a cell has to be diagnosed by hand.
- **Conservative cutoff on aggressive rounding, and unmeasured long-horizon drift.** We have not calibrated benign half-precision intermediate rewrites (our `4e-5` p99 limit intentionally errs toward rejecting them), cross-day absolute speed drift, or multi-hour thermal throttling on battery.

---

## 8. Checks outside the release-loop gate

This section covers three kinds of check that the release-loop gate does not make, run on 2026-11-28 and 2026-11-29. The numbers are in [results.md](results.md#results-added-since-v100); this section says how each was done and what it can and cannot show.

**Long context** (2026-11-28). One long English prompt of 32,000 token ids (its first 20,000 ids serve as a second prompt, judged against the same reference run), release build, one slot, `--max-context 65536`. Two tests, both judged against the same build's one-token path, which writes one ring slot per step and so cannot overwrite a slot it still needs: (1) upstream's `--ring-check 32` with 64-row batches; (2) full prefill in 512-token chunks against one-token steps at every 16th position (2,000 positions), comparing KL, top-1 agreement, and the difference in `log p(true next token)`. That last number is the sharp one for a ring overwrite: a chunked path that reads keys written by later tokens predicts the next token *better* than the one-token path, which is how the stock bug was found. This check compares a build with itself, so it would not see an error that both paths share, and it is not a comparison with stock.

**Several request slots** (2026-11-28). Correctness, two separate tests: Strata's `--batch-check` at 2 and 4 slots (the same prompt alone and inside a batch); and logit dumps of a 3,072-token target in slot 0 while scripted (teacher-forced) token streams of 300, 1,300, and 3,072 tokens are fed through the other slots in the same batch steps. The companions do not generate their own text and their outputs are not checked; only slot 0 is compared, against the same build alone. A step with two or more rows takes a different kernel path than a one-row step, so the yardstick is the ordinary chunked-versus-one-token difference of the same prompt: a difference of that size is consistent with rounding, though no separate reference rules out every other error. Throughput is a third test with real concurrent requests: N simultaneous streamed requests with unique ~1,900-token prompts through `strata serve`, 3 rounds after a warm-up request, timed on the client (decode rate = completion tokens after the first non-empty chunk, divided by first-to-last-chunk time). Tuned and stock ran as separately started servers, so those percentages are plain ratios, not our paired alternating benchmark, and the Mac was in use during the runs.

**A re-encoded weight pack (the 8-bit trunk)** (2026-11-28). A change to the weights cannot go through the kernel gate: the gate asks "same arithmetic, different order?", and a pack with fewer bits is different arithmetic on purpose. So the question becomes how much worse the model predicts. The procedure was written down before any pack was screened or timed, with two exceptions that are named below:

1. **Load and addressing:** every pack must load, generate valid tokens, and pass an unembed check on known input vectors (the same check later confirmed the `Q8_ROW` offset bug we reported upstream).
2. **Screen:** teacher-forced next-token likelihood on the five gate texts, used only to *reject* a pack. It cannot approve one, and its pooled KL turned out to be driven by a small group of prompt positions, most of them inside a tool declaration.
3. **Speed** on the survivors, with the usual paired alternating benchmark, the same binary on both packs; a pack must be at least 5 % faster than SQ-20 at short decode to go on. The finalists' prefill path is also checked.
4. **One confirmation run of one pack** on 40 documents that no pack had been run on (the model's own answers, code from open-source projects, human dialogue, and tool calls; 9,445 scored tokens). The pack is the fastest one still eligible; if two are within 1 % in speed, the one with the smaller screen ΔNLL. It is **noninferior** if three things hold: the upper end of the 95 % interval of the mean-over-documents paired ΔNLL against SQ-20 is at most **+0.02 nats per token**; the same bound holds for a temperature-matched ΔNLL (each side at the temperature, from 0.8 to 1.3, that fits its own first halves best, compared on the second halves); and no kind of text has a mean above +0.05. The interval is a paired bootstrap over documents, stratified by kind of text. The margin is a judgment about acceptable loss, not a statistical fact.
5. **Generation tripwire:** the same GPQA and IFEval slices and McNemar rule as in section 5, with SQ-20 and the new pack served by the same binary in one session.

**The two exceptions.** The temperature-matched condition in step 4 was added after the screen (step 2) and before the confirmation run. And the pack that was confirmed, T8-U6, was not the tie-break winner: T8-UQ8 was within 1 % in speed and had the smaller screen ΔNLL, but its shortened unembed works only with DSpark off, so T8-U6 was chosen instead. That choice was recorded with its reason before the engine was run on any confirmation document (the documents had been assembled a day earlier for another experiment that never used them).

What this procedure does not establish: equality of generation quality (the slices only catch gross damage), behaviour on tasks where an exact token matters (tool calls that execute, code that runs), anything with DSpark on, or anything at long context. The likelihood test is teacher-forced, so it never sees the pack's own mistakes compound over a long generation.
