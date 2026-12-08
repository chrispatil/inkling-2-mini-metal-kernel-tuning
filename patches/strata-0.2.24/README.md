# Inkling Metal kernel patches for Strata v0.2.24

A series of **56 patches** to [Strata](https://github.com/Niko1221/Strata) v0.2.24 that make the Inkling 2 Mini Metal engine (`strata-inkling`, engine version 0.1.72) faster on Apple Silicon—and add an **opt-in batch-invariant parity switch** (`STRATA_INK_M_INVARIANT=1`) plus **opt-in multi-request serving scheduling and cross-slot shared-prefix caching**—with the model, the weight pack and the sampler unchanged.

- **Patches 1–41 (kernel speed, always active):** the [39-patch series for v0.2.21](../strata-0.2.21/README.md) carried over to v0.2.24 (with patch 39 reduced because v0.2.24 merged upstream's ring fix), plus two patches kept later by the loop:
  - **Patch 40, `fable-024-q8row-wo-sconv-res`:** fused attention output projection for packs that store that matrix as `Q8_ROW` (such as the experimental pack built by [tools/strata-t8-pack](../../tools/strata-t8-pack/README.md)). No path changes on SQ-20.
  - **Patch 41, `neon-t8-001-last-visit-tail-trim`:** skips unread work on the last layer visit of a multi-row prefill step.
- **Patches 42–51 (opt-in parity switch, new in `v1.4.0`):** all gated behind `STRATA_INK_M_INVARIANT=1` (switch name from upstream [PR #7639](https://github.com/Niko1221/Strata/pull/7639) by HundredBillion). With the switch off, outputs matched the 41-patch `v1.3.0` control in all six `--spec-check` cases we ran. With the switch on, in our sampled checks (greedy, 2–4 requests decoding together, mixed steps reading a 1,200-token prompt in chunks of 511 beside a decoder compared with reading it alone in the same chunk sizes, and 2–8 row `--spec-check` windows), each row runs the exact arithmetic of a solo one-token step:
  - **Patch 42 (`#7639`):** ports HundredBillion's opt-in Metal BF16 batch-invariant verify windows.
  - **Patch 43 (`U2`):** keeps the `S6_K` output head on its GEMV order for 5–16 requested logit rows (discrepancy pointed to as a guess by [Starwaves1](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7369630728)).
  - **Patches 44–48 (`T1`–`T5`):** multi-row (`M = 2..8`) invariant twins of our five tuned one-row kernels (`T1` patch 44: 16-part split-K attention at every position; `T2` patch 45: cooperative small F32/BF16 projections; `T5` patch 46: wide 1,024-thread RMSNorm; `T3` patch 47: per-pair depth mixes; `T4` patch 48: fused controller down projection).
  - **Patch 49 (`T5` guard):** rejects the step if single-token decode uses the 1,024-thread wide RMSNorm (`T5`) but the row-indexed invariant pipeline cannot dispatch 1,024 threads (avoiding a silent fallback that would change the arithmetic).
  - **Patch 50 (`U7`):** isolates leading singleton decode slots from mixed prompt batches in invariant mode so a decoding request does not share a GPU call with another request's prompt rows.
  - **Patch 51 (`R4`):** register-blocks four output rows at once in the invariant `Q8_ROW` multi-row kernel (`M = 2..8`) while preserving exact `mv1` per-row lane order (reusing activation loads across four outputs).
- **Patches 52–56 (opt-in multi-request scheduling, shared-prefix caching, and logit-hash check, new in `v1.5.0`):** all opt-in (off by default):
  - **Patch 52:** `STRATA_INK_DECODE_PRIORITY=k` and `STRATA_INK_DECODE_PRIORITY_MAX=M` — interleaves up to `k` decode-only steps per full prompt read chunk, capped at `M` overlap tokens per decoder (`STRATA_INK_PREFILL_CAP` must stay unset).
  - **Patch 53:** `STRATA_INK_SHORT_READ=S` — lets a waiting short follow-up prompt (≤ `S` unread tokens after prefix reuse) read ahead of a waiting long prompt (at most 4 consecutive short reads before servicing the long reader).
  - **Patch 54:** Metal backend support for saving a separate pinned prompt checkpoint (ring + recurrent state) and copying intact global K/V rows across slots on the GPU (refuses cross-slot copy if a drafter needs extra state).
  - **Patch 55:** serve-loop reuse of clean, aligned pinned checkpoints across slots at admission or on the first selected read (activated when `strata serve` runs with `STRATA_INKLING_SHARED_PREFIX=1` in its own environment).
  - **Patch 56:** opt-in `STRATA_INK_LOGIT_HASH=1` diagnostic that logs full-vocabulary pre-sampling logit hashes to stderr for native checkpoint parity checks (off by default, no token-protocol change).

Two later loop candidates (`fable-025` and `astra-044r`) are deliberately **not** in this series because quiet re-measures did not confirm a gain.

All 56 patches carry `Written-by:` trailers; patches 1–51 are unchanged in content from `v1.4.0` (differing only in their `[PATCH nn/56]` header line), and patches 1–41 carry `Candidate:` and `Ported-to:` trailers whose quoted gains are the original measurements on Strata v0.2.21 (each against the build before that patch, not measurements of this series).

- **Base:** tag `v0.2.24` (commit `70ac2f246`).
- **Files touched:** `engine/src/inkling2/metal/ink_metal_{codecs,ops,mpp}.metal`, `ink_metal_runner.h`, `ink_metal_common.h`, `ink_metal_backend.mm` (patches 41, 50, 54), `engine/metal/src/mtl_rt.{h,mm}`, `engine/src/inkling2/ink_serve.h` (patches 52, 53, 55, 56), `ink_backend.h` (patch 54), `ink_decode_priority.h` (patches 52, 53), plus unit/parity tests (`test_decode_priority.cpp`, `ink_prefix_mock.cpp`, `test_shared_prefix_copy.py`). No weight format, sampler, tokenizer, Control server or desktop app code is modified.
- **No benchmark timing hooks** are in the series (only the opt-in, default-off `STRATA_INK_LOGIT_HASH=1` stderr hash diagnostic in patch 56).
- Apply the patches in order (`0001`–`0056`).

## How to turn the parity switch on

Set `STRATA_INK_M_INVARIANT=1` in the engine's environment—either on the command line:

```bash
STRATA_INK_M_INVARIANT=1 ./build-inkling/strata-inkling ...
```

or inside a `strata serve` JSON config (Strata v0.2.24 Control merges `env` over the engine's inherited environment):

```json
"env": {
  "STRATA_INK_M_INVARIANT": "1",
  "STRATA_INK_PREFILL_MIN_SLOT": "512",
  "STRATA_INK_DECODE_PRIORITY": "36",
  "STRATA_INK_DECODE_PRIORITY_MAX": "512",
  "STRATA_INK_SHORT_READ": "512"
}
```

To also enable cross-slot shared-prefix caching, set `STRATA_INKLING_SHARED_PREFIX=1` in **`strata serve`'s own process environment** (for example `STRATA_INKLING_SHARED_PREFIX=1 strata serve --config ...`)—putting it in the JSON config's `"env"` block does nothing, because Control reads it before starting the engine. Leaving all of these unset (or `0`) keeps the `v1.3.0` paths (checked on GPU for `k = 0` on 20/20 `T8-U6` answers against our prior internal build; for patches 53–56 off and `SQ-20`, checked by code review and CPU tests).

## Speed

Measured in the night of 2026-12-02 to 12-03 on an M3 Max (64 GB) on its 140 W charger, DSpark off, the SQ-20 file of Strata 0.2.21 and 0.2.22, 10 alternating pairs after a 9-minute warm-up. **Both binaries carry our measurement hooks** (inert in a timing run): a development build of the same 41 changes, against stock v0.2.24 kernels with the same hooks. The hook-free build that `apply.sh` produces was not timed.

| Case | Stock v0.2.24 kernels | This series | Gain |
|---|---:|---:|---:|
| Short decode | 40.9 tok/s | 55.6 tok/s | +36.2 ± 0.05 % |
| 10k decode | 38.1 tok/s | 51.7 tok/s | +35.6 ± 0.21 % |
| 10k prefill | 802 tok/s | 949 tok/s | +18.3 ± 0.04 % |

On the 8-bit pack SQ-20-T8-U6 the same build measures the same as our unpublished v0.2.23 port with 41 patches (short decode −0.16 ± 0.17 %, 10k decode +0.03 ± 0.19 %, 10k prefill +0.06 ± 0.08 %; about 69.8 and 64.0 tok/s decode, 913 tok/s prefill). That pack was not timed against stock v0.2.24 kernels.

**`v1.4.0` hook-free publication build (all 51 patches, `STRATA_INK_M_INVARIANT=1`) vs official shipped Strata v0.2.24 (`0.1.72`) with SQ-20**, measured 2026-12-05 on the same M3 Max (5 alternating pairs after a ~10-minute warm-up soak, fresh process per invocation, native `--bench --prompt-len N --gen 256 --parallel P --chunk 512 --max-context 16384 --kv fp16 --draft off`; **both runs conservatively flagged noisy** because non-loopback network counters rose 6–22 MB per pair—treat every row as indicative). Every row here uses Strata's synthetic prompt IDs (matching generation in the shipped binary is inferred from `v0.2.24` source, not directly verified), not natural prompts or live `strata serve`; multi-request rows are **aggregate (summed) decode across all requests** (e.g. 133.9 tok/s at 8 requests ≈ 16.7 tok/s per request). Note: stock 10k prefill reads 831.9 tok/s here versus 802 tok/s in the table above because the two tables use different benchmarks (native synthetic `--bench` on the official installed binary vs our prompt-file hook on a hooked build) on different days.

| Case | Shipped stock SQ-20 | 51 patches + SQ-20 (switch on) | 51 patches + T8-U6 (switch on; engine + pack) |
|---|---:|---:|---:|
| 1 req, 128-tok decode | 40.8 tok/s | 55.3 (**+35.4 ± 0.34 %**) | 73.9 (**+81.1 ± 0.21 %**) |
| 1 req, 10k decode | 38.1 tok/s | 51.9 (**+36.3 ± 0.12 %**) | 67.2 (**+76.6 ± 0.71 %**, noisy SE) |
| 1 req, 10k prefill | 831.9 tok/s | 981.9 (**+18.0 ± 0.04 %**) | 982.4 (**+18.1 ± 0.03 %**) |
| 2 reqs, 128-tok aggregate decode | 64.4 / 64.3 | 77.9 (**+20.9 ± 0.07 %**) | 91.6 (**+42.6 ± 0.05 %**) |
| 4 reqs, 128-tok aggregate decode | 92.8 / 92.9 | 111.5 (**+20.2 ± 0.004 %**, 0.1 tok/s resolution) | 124.6 (**+34.2 ± 0.29 %**) |
| 8 reqs, 128-tok aggregate decode | 111.3 / 111.5 | 128.0 (**+15.0 ± 0.41 %**, noisy SE) | 133.9 (**+20.1 ± 1.01 %**, noisy SE & unsteady) |

Full tables and caveats are in [docs/results.md](../../docs/results.md#batch-invariant-parity-switch-v140-strata-v0224).

## What changed against the v0.2.21 series

**The ring fix is upstream now.** Patch 39 of the v0.2.21 series fixed a bug in stock Strata's Metal engine (the 1,024-row local K/V ring was overwritten inside a multi-row prefill step; upstream issue #7024). Strata v0.2.24 contains the fix: PR #7098 by Grasseed, merged on 2026-12-02, with the ring index hoisted out of the attention loops as our test report on that PR suggested. So patch 39 here is reduced to what the merged PR does not cover, two host lines and a comment: the DSpark drafter's own local ring gets window plus batch rows, and the memory budget counts FP8 K/V at its real size. Our own kernels that address the ring (the fused store of patch 5, the fast path of patch 34) use upstream's stride and hoisted index from the patch that introduces them, so every prefix of the series works with upstream's ring.

**Guards for code paths that are new since v0.2.21.** Between v0.2.21 and v0.2.24 upstream added an opt-in M5 Max mode with its own kernels (an int8 trunk, FP8 K/V, a different MoE planner, a single-buffer dispatch tape, candidate rows computed on the GPU), FP8 K/V for any Metal GPU (`--kv fp8`), and the DFlash 2 drafter. We can run none of the M5 Max paths (the development machine is an M3 Max). Where one of our patches would have replaced or bypassed such a path, the patch's author changed it so that the path stays as upstream wrote it:

| Patch | What stays upstream's |
|---:|---|
| 3 | In an M5 Max mode, single-token BF16 projections use upstream's kernel, not our one-row-per-SIMD-group layout. |
| 5 | With FP8 K/V, the K/V store is upstream's; our fused ShortConv-and-store kernel is used for FP16 K/V only. Tree and verify steps keep upstream's path, as before. |
| 7 | In an M5 Max mode with upstream's RCO or shuffle-table expert kernels, the down projection and its post-processing stay upstream's. |
| 8 | In an M5 Max mode, the router and controller matrices use upstream's F32 kernels. |
| 13 | A step that returns candidate rows (only the M5 Max mode asks for them) builds its dispatch list every time, as upstream does; the kept list is not used. |
| 15, 40 | In an M5 Max mode, and with upstream's int8 trunk, the attention output projection is upstream's. Our fused kernels are used otherwise (BF16 in patch 15, `Q8_ROW` in patch 40). |
| 16, 25 | No functional guard: one index expression is written differently so that upstream's static check for a known G13 compiler problem passes. Same arithmetic. |
| 20, 35, 36 | The 8-row MoE bucket and the two-SIMD-group schedule apply to the direct MoE kernels only. Upstream's double-buffered MoE kernels and its second planner (M5 Max mode on GGUF experts) are untouched. |
| 23, 38 | The 64-query prefill attention kernel is used only where its inputs exist: FP16 K/V, global attention, at least 256 threads per threadgroup, and not where upstream's second prefill attention kernel runs (FP8 K/V, or the M5 Max register and intra-chunk paths). One shared decision feeds the dispatch and the padding of patches 23, 32, 38 and 41. |
| 26 | The gate/up kernel selects the top 8 experts itself only when patch 7's fused down kernel really follows it; with upstream's RCO or shuffle-table kernels the router plan is published as upstream does. |
| 29 | The early commit of the first decode dispatches is not used in an M5 Max mode: its dispatch tape, residency commit and untracked scratch buffers rely on one command buffer. |
| 31, 32 | The two prefill fusions run on the FP16 trunk path only; upstream's int8 trunk path is untouched. |
| 37 | The nil checks also cover upstream's new single-buffer dispatch path. (A check added, nothing bypassed.) |
| 39 | Reduced as described above; no kernel and no batch-splitting change is left in it. |
| 41 | The tail trim is not used in an M5 Max mode, with the int8 trunk, with FP8 K/V, with upstream's double-buffered MoE, when taps are captured (DSpark, DFlash 2, host), when candidate rows are asked for, in tree or verify steps, or when more than 64 logit rows are read after the step. |

Patches 2, 4 and 34 needed mechanical changes only (the FP8 variant of the split-K kernel is selected as upstream does; upstream's hoisted ring index is kept). The other patches carry the same change as in the v0.2.21 series.

**This table is not a statement that the series is inactive in those modes.** Patches without a guard (for example the depth-mix, RMSNorm, router and split-K partition changes, and the kept dispatch list) also run in an M5 Max mode and with FP8 K/V. Nothing of the series has been run there; see below.

## What was checked

- **The 56-patch series applies cleanly.** Applying `0001`–`0056` with `git am` onto `v0.2.24` reproduces the exact publication tree (`6307f46b45…`; patches `0001`–`0051` still reproduce `d2561d3a42…` verbatim). The published 56-patch binary built cleanly and passed its 7 CPU tests; on 2026-12-08 it also passed a GPU correctness-only check (under normal use, not quiet; no timing was taken on that binary): native prefix-share exactness accepted, short-read agent turn accepted, and decode-priority answers accepted (`k = 36` matched `k = 0` on 10/10, and capped matched `k = 0` on 10/10 with the cap exercised).
- **v1.5.0 multi-request serving & shared-prefix checks (2026-12-06 to 12-08, M3 Max 64 GB, `T8-U6`, FP16 K/V, `--draft off`, `--parallel 2`, greedy, thinking off):** all `v1.5.0` timings and checks below ran on development builds from the same branch on our internal 53-patch base (which differs from this series only by two unpublished `Q8_ROW` kernel candidates; the final tested build has the exact same serve and backend source as patches 52–56). Every `strata serve` block below was gated to exclude Strata Control's solo-promotion re-read bug (`#8524`; native runs have no Control):
  - Decode priority (`k = 36`, `M = 512`): quiet 18-pair interleaved comparison cut 128- and 384-token first completions by 21.5 s and 23.7 s, moving the second request's first token +3.8 / +6.7 s and last completion +2.6 / +0.9 s; at 1,500 tokens, first −1.6 s, second first token +11.5 s (vs +31.3 s uncapped), last +7.4 s; 10/10 answers matched `k = 0` (and 10/10 with `M = 8` exercising the cap).
  - Short-read priority (`STRATA_INK_SHORT_READ=512`): 4-start ABBA check cut a 68-token tool follow-up's wait from 22.0–23.4 s to 0.73–0.74 s; 4/4 follow-up answers matched solo.
  - Cross-slot shared-prefix caching: 33/33 native checks passed with 64/64 logit hashes matching cold reads (19–28 ms GPU copy; 7.6–7.8× faster); real two-agent serve check (one run per arm, ~20k tokens, ~18k shared, counts and times only; the "without" arm was the earlier attempt before `STRATA_INKLING_SHARED_PREFIX=1` was placed on `strata serve`) cut the second agent's first token from 45.8 s to 26.1 s (both done by 27.1 s vs 46.6 s).
  - Long-context native headline (20k / 40k, 1 request, official stock SQ-20 vs internal development build + `T8-U6`—**engine + pack, synthetic prompts**—10 pairs, conservatively flagged noisy for external network traffic): decode **+61.8 ± 1.0 %** / **+63.7 ± 1.3 %**, prefill **+22.5 ± 2.4 %** / **+21.5 ± 0.8 %** ([details](../../docs/results.md#multi-request-serving-long-context-headline-and-6-bit-trunk-probe-v150-strata-v0224)).
- **v1.4.0 sampled parity checks (2026-12-05, M3 Max 64 GB, FP16 K/V, DSpark off, greedy; fixed samples, not a proof):**
  - `--spec-check 32` on 300-token, 254-token (crossing position 256), and 3,072-token prompts on both SQ-20 and T8-U6 (hook-free publication build): switch ON returned `identical` in all 6 cases (M2/M3/M4/M8); switch OFF matched the 41-patch control's fingerprints and all four window lines in all 6 cases.
  - Bytewise slot parity (via a separate build of tree `d2561d3a42…` plus the test harness in `ink_main.cpp`): 7/7 multi-slot cases (`decode2`, `decode3`, `decode4`, `decode4rev`, `stagger4`, `low4`, `mixed`—a 1,200-token prompt read in chunks of 511 beside a decoder, compared with reading it alone in the same chunk sizes) identical on both SQ-20 and T8-U6.
  - T8-U6 `--ring-check 32` (batch 64, context 65,536, hook-free build): 20k `ok` (KL median `1.5e-4`, top-1 `98.9 %`) and 32k `ok` (KL median `5.6e-4`, top-1 `98.2 %`).
  - Live `strata serve` parallel-2 check (2026-12-03, earlier pre-R4 build on a 43-patch base, 20 overlapping prompt pairs ≤ 58 tokens on T8-U6, greedy 512-token cap, visible answer text): **40/40** answers matched solo byte-for-byte with the switch on, vs **10/40** with it off.
- **Earlier 41-patch `v1.3.0` checks** (2026-12-02/03, hooked build):
- **Correctness gate on an M3 Max (64 GB), 2026-12-02 and 12-03, DSpark off, FP16 K/V, one request slot,** on three packs: SQ-20 (the file of Strata 0.2.21 and 0.2.22), the 8-bit pack SQ-20-T8-U6 built from it, and `Inkling-2-Mini-SQv2-20.strata` (the SQ-20 file that Strata 0.2.23 and 0.2.24 download). The gate ran on a development build of the same 41 changes that also contains our measurement hooks (it differs from this series in two files, `ink_main.cpp` and `ink_metal_runner.h`), against stock v0.2.24 kernels with the same hooks:
  - **Prefill is byte-identical to stock v0.2.24** on all three prefill dumps of each of the three packs (a 2,048-token prompt in chunks of 512; the last row of each chunk for a 2,048-token and for a 10,000-token prompt).
  - **Single-token decode is not bit-identical to stock** (several patches reorder floating-point sums) **and passed the per-visit check**: with stock's state injected at every layer visit, the relative error of each visit's output had a 99th percentile of `7.7e-6` on SQ-20 and on SQv2-20 (largest `1.1e-4`; the two files hold the same model tensors and gave the same numbers) and `7.9e-6` on SQ-20-T8-U6. On SQ-20-T8-U6 one cell was at `5.7e-2`: the known near-tie between the 8th and 9th routed expert at one position (described in the main README), which the gate recognises and exempts. The long-context window (256 single-token steps after a 9,744-token prefill) matched on all three packs. Mean change of the next-token NLL on the decode texts: −0.0015 nats on each.
- **The path for more than 64 logit rows** (patch 41's guard), 2026-12-03, on SQ-20 and SQ-20-T8-U6: a 128-row dump of one step from the hooked v0.2.24 build is byte-identical to the same dump from our v0.2.23 port with 41 patches, and the rows of a 64-row dump ending at position 127 are byte-identical to the same rows of the 128-row dump. The comparison is with the v0.2.23 port, not with stock v0.2.24; on v0.2.23 the 128-row dump had been byte-identical with and without patches 40 and 41.
- **Quality check, 2026-12-03,** the same hooked build served through `strata serve` (drafter off, one slot, temperature 1.0) on our frozen slice of 50 GPQA Diamond items and 100 IFEval prompts: SQ-20 scored 40/50 and 89/100, SQ-20-T8-U6 39/50 and 90/100. The reference is our older stock result, 39/50 and 86/100; both runs pass the paired test against it. No stock v0.2.24 build was served for this check, and the server layer was Strata's Control 0.1.68, not the 0.1.72 of v0.2.24. This check only catches gross damage. The table is in [docs/results.md](../../docs/results.md#the-patch-series-for-strata-v0224).
- Upstream's static check for the G13 index pattern passes on the patched tree.

## What was not checked

- **An M5 Max**, in its default mode or in the opt-in fast and exact modes. The guards above were written by reading the code.
- **FP8 K/V** (`--kv fp8`) on any machine. No numerical run.
- **DFlash 2** (it loads only on an M5 Max) and **DSpark**: every check ran with the drafter off.
- The 51-patch hook-free build was timed (native bench above) and passed `--spec-check` and 20k/32k `--ring-check`, while the full per-visit gate and GPQA/IFEval quality slice ran on the 41-patch hooked build (with switch off, the 51-patch build matched the 41-patch control on all six `--spec-check` fingerprints and windows); bytewise multi-slot checks used a separate build of tree `d2561d3a42…` plus the test harness in `ink_main.cpp`, and the live 40/40 answer-text test ran on an earlier pre-R4 build.
- **Parity scope limits:** 5 to 8 simultaneous requests were not byte-checked (the 8-request table rows are speed only); steps of more than 8 rows are outside the patches; prompts longer than one chunk (~500 tokens) read beside a decoding request, or two prompts read in the same step, are not covered; all parity checks were greedy only (no temperature-sampled parity check).
- Live DSpark drafting is not made batch-invariant on this Mac (by reading the code, verify trees use their own attention kernel; with the switch on, measured 7/20 exact in tree mode and 13/20 in block mode on stock + `#7639` + `U1` + `U2`) and remains off.
- Live multi-slot prompt prefill on long prompts: in one secondhand measurement on my local agent setup (an earlier build), two simultaneous 20k-token prompts took 119 s in total vs ~25–40 s for each alone, probably because Strata's multi-request prompt path is slower and does not share prefixes across slots (cause not directly measured).
- Speed and quality on `Inkling-2-Mini-SQv2-20.strata`: the gate ran on it, the timing and the quality check used the older SQ-20 file. A pack built by tools/strata-t8-pack from the SQv2-20 file was not run on this series.
- **Pinned checkpoint memory & uncovered multi-agent shapes:** shared-prefix checkpoints add ~244 MiB per slot (computed); not tested with prompts sharing less than ~18k, a first agent read beside a decoder (unclean, never copied), images (no pins), thinking on, temperature 1.0, `SQ-20` with decode priority on, held-slot reuse under decode priority, or `parallel ≥ 3`.
- **Releases after `v0.2.24`:** upstream Strata has moved past `v0.2.24` (to `v0.2.28`+); nothing here is ported to or tested on releases after `v0.2.24`.
- Other Macs.

## Apply and build

On a Mac with Apple Silicon, the Xcode command line tools, git and cmake (ninja is optional):

```
./apply.sh [path-to-Strata-checkout] [build-dir]
```

It clones Strata if the path does not exist, creates the branch `inkling-tuned-0.2.24` at `v0.2.24` in a clean checkout, runs `git am` on the series, and builds `strata-inkling` with the release recipe (CMake Release, macOS 15 deployment target, `engine/src/inkling2`). The result is `<build-dir>/strata-inkling` (default `<checkout>/build-inkling`). To use it, point your Strata install at that binary in place of the shipped engine; the model pack is read from the same place as before.

By hand: `git checkout -b inkling-tuned v0.2.24 && git am 0*.patch`.

## Licence

Strata is MIT licensed, Copyright (c) 2026 Niko1221 and the Strata contributors ([LICENSE-STRATA](LICENSE-STRATA)). These patches are modifications of Strata's source and are offered under the same MIT licence; Strata's copyright notice stays with them and with any copy or substantial portion of the result. The series headers carry the maintainer's name and GitHub no-reply address as author and committer; the `Written-by:` trailers record which model wrote each patch. The patches are the same code that was built and checked in the development repository (the trees are identical; only the commit messages and identities were rewritten).
