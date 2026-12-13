# Changelog

Versions follow the scheme in the [README](README.md#versions-and-updates): the patch set's own version, with the Strata base in the build metadata.

## Unreleased (docs)

Docs-only update adding the 2026-12-11 (22:29–23:25 UTC) quiet-block timing runs on Strata `v0.2.29` (no patches changed):

- **Engine + pack headline on `v0.2.29` (`SQ-20-T8-U6` on our published binary `e8632c6f…` with `STRATA_INK_M_INVARIANT=1` vs pristine source-built `v0.2.29` with stock `SQ-20`, 22:29–22:49 UTC, 10 AB/BA pairs, native synthetic `--bench`):** short decode `40.86 → 73.90 tok/s` (**+80.9 ± 0.23 %**), 10k decode `38.08 → 67.59 tok/s` (**+77.5 ± 0.10 %**), 10k prefill `831.9 → 982.3 tok/s` (**+18.1 ± 0.03 %**).
- **Repeat of same-`SQ-20` kernels/engine-only run on `v0.2.29` (22:49–23:25 UTC, 10 AB/BA pairs):** short **+35.9 %**, 10k **+36.4 %**, 10k prefill **+18.0 %**, 2 requests at once **+21.0 %**, 4 requests at once **+20.3 %**, 8 requests at once **+15.4 %** *(8 requests at once failed its own SE/CV/halves checks and is labeled **unstable**)*, confirming the 08:27–09:02 UTC run (+35.7 / +36.3 / +18.0 / +20.9 / +20.2 / +17.3 %) across all five stable cases.
- **Noise & baseline notes:** both 22:29–23:25 UTC runs were again flagged noisy by our strict >1 MB outside-network rule even with all our agents on hold (up to 37.7 MB in a counted pair of the `T8-U6` run and 43.6 MB in the `SQ-20` repeat; most likely scheduled background jobs on this Mac (a regular ~3–6 MB upload every 5 minutes and a 37–43 MB download about every 30 minutes, matching no benchmark activity); not yet confirmed), while every case except 8 requests at once in the 22:49 UTC repeat passed its own precision checks. Noted explicitly that `v1.4.0`'s headline baseline was the installed official Strata `0.1.72` while `v0.2.29`'s is our pristine source build of `v0.2.29` (each gain against its own stock), and updated the `v0.2.29` not-re-run lists now that single-request short/10k `T8-U6` timing is measured.
- **Mac engine version note (`0.1.73` vs `0.1.77`):** noted in [patches/strata-0.2.29/README.md](patches/strata-0.2.29/README.md) and [docs/results.md](docs/results.md#the-patch-series-for-strata-v0229-v160) that a Mac Terminal install of Strata `v0.2.29` (and `v0.2.30`) still ships Inkling engine `0.1.73` (upstream has not rebuilt the Mac Inkling engine since `v0.2.25`), while both our baseline and patched `v0.2.29` builds are built from the `v0.2.29` source (`0.1.77`), and the installed app's serve config works with our binary.

## v1.6.0+strata-0.2.29 (2026-12-11)

**New: 56-patch series ported to Strata `v0.2.29` (`strata-inkling` `0.1.77`) in [`patches/strata-0.2.29/`](patches/strata-0.2.29/README.md).** `patches/strata-0.2.29/` is now the recommended base; `patches/strata-0.2.24/` and `patches/strata-0.2.21/` remain unchanged.

Added:

- **New series [`patches/strata-0.2.29/`](patches/strata-0.2.29/README.md) (56 patches + `apply.sh` + `LICENSE-STRATA`):**
  - Base: unmodified Strata `v0.2.29` (tag `v0.2.29`, commit `3f72fa282604d2405e00a73c928c5076bc0c0df0`), engine `0.1.77`.
  - Clean `git am` of `0001`–`0056` onto `v0.2.29` reproduces tree `51abbef049e6d2d634abd7253c5198e3e8fcb7c6`; two independent builds of the patched tree gave the exact same `0.1.77` binary (`sha256` `e8632c6f7d351a9bd9030e64ae71fe1245153d5a527793c27df775358c655433`; our own patched build, not Strata's shipped engine).
  - Integrates our Metal cross-slot prefix copying (`0054`–`0055`) with upstream `v0.2.29`'s picture-aware and parked-RAM/disk prefix machinery (`#7620`, CUDA backend only): longest usable matching prefix wins (ties prefer same slot → clean GPU copy → parked RAM → disk; pinned copies exclude picture rows).
  - **New env requirement on `v0.2.29`:** to turn on `v1.5`-style shared-prefix caching on this base, set **`STRATA_INK_PREFIX_COPY=1`** in the engine `"env"` block (off by default, so that without it prompt reuse works as in stock `v0.2.29`, by code review and CPU tests; output is not bit-identical to stock because patches 1–41 reorder arithmetic and pass an accuracy gate instead) **and** **`STRATA_INKLING_SHARED_PREFIX=1`** in Control's own process environment.
- **CPU & GPU correctness checks (2026-12-11, `e8632c6f…`, normal use, not timed):** CPU CTest passed 10/10, upstream prefix 52/52 (off and on), expanded copy 54/54, Metal static checks 18/18, and both standalone unit tests passed. GPU correctness passed across all checks: frozen windows identical to our `v0.2.24` publication build in 6/6 cells (16 records each, switch off and on; switch on equals one-token decoding); 7/7 slots identical on `SQ-20` and `T8-U6` (instrumented build); on `T8-U6`, 20k (633 rows) and 32k (1,008 rows) rings passed on the release binary, prefix sharing (`STRATA_INK_PREFIX_COPY=1`) matched cold reads on 5 × 64 row hashes (two clean 17,920-token copies), and agent-turn short-read and decode-priority answers were accepted (`k = 36` matched `k = 0` on 10/10). Not bit-identical to stock `v0.2.29` (patches 1–41 pass an accuracy gate); three first attempts were stopped by our own test tooling (a start-up guard refused one before any GPU job ran, one compared against the wrong baseline, and one parser didn't know a new log line), all three fixed, and the saved prefix-sharing run re-judged offline.
- **Speed on `v0.2.29` (2026-12-11, kernels/engine only, same `SQ-20` pack from `v0.2.21`/`v0.2.22`, our patched binary `e8632c6f…` with `STRATA_INK_M_INVARIANT=1` vs pristine source-built `v0.2.29`, 10 AB/BA pairs on native synthetic `--bench`; measured on a quiet Mac, flagged noisy by our strict >1 MB network rule from 4–7 MB in 5/10 counted pairs and up to 42 MB in warm-up, likely our own agent API traffic, with SE 0.02–0.15 % and stable halves, to be confirmed on a fully quiet re-run; details in [docs/results.md](docs/results.md#the-patch-series-for-strata-v0229-v160)):**
  - Short decode (128 tok): **+35.7 %** (`40.83 → 55.42 tok/s`, SE 0.06 %); 10k decode: **+36.3 %** (`38.13 → 51.97 tok/s`, SE 0.12 %); 10k prefill: **+18.0 %** (`831.82 → 981.67 tok/s`, SE 0.02 %); 2/4/8 requests aggregate decode: **+20.9 % / +20.2 % / +17.3 %** (2/4/8 rows include the parity switch's own effect; 8 requests speed only).
- **Strata `answer_room` benchmarking tip:** documented in [README.md](README.md#how-to-use-it), [docs/measurement.md](docs/measurement.md#5-end-to-end-quality-checkpoints-gpqa-and-ifeval), and [patches/strata-0.2.29/README.md](patches/strata-0.2.29/README.md) that Strata's default `answer_room` ends an Inkling reply's thinking early (keeping a quarter of `max_tokens`, at least 512 tokens and at most half, for the answer) when no thinking budget is set, so any benchmark that should not be cut this way should set `"answer_room": false` or a thinking budget.
- **[CREDITS.md](CREDITS.md):** added Strata `v0.2.29` / `#7620` context, updated `#7639` status, and added `v1.6.0` contributor roles.

Not re-run on `v0.2.29`: accuracy gate against stock, GPQA/IFEval quality slice, 20k/40k and multi-slot `T8-U6` timings, `v1.5` serving timings, cross-slot copy with pictures or parked states on a real GPU backend (CPU mock only), `SQv2-20`, `apply.sh` end to end, DSpark, FP8 K/V, and M5 Max (full list in [patches/strata-0.2.29/README.md](patches/strata-0.2.29/README.md#what-was-not-checked-on-v0229)).

## v1.5.0+strata-0.2.24 (2026-12-08)

**New: opt-in multi-request serving scheduling and cross-slot shared-prefix caching for Strata `v0.2.24`, plus 20k/40k long-context timings and our 6-bit trunk negative result.** All new engine features are off by default; `patches/strata-0.2.21/` is unchanged.

*Which build was measured:* all `v1.5.0` timings and checks below ran on development builds from the same branch on our internal 53-patch base (which differs from this 56-patch series only by two unpublished `Q8_ROW` kernel candidates); the final tested build has the exact same serve and backend source as patches `0052`–`0056`. The published 56-patch binary (tree `6307f46b45…`) built cleanly and passed its 7 CPU tests; on 2026-12-08 it also passed a GPU correctness-only check (under normal use, not quiet; no timing was taken on that binary): native prefix-share exactness accepted, short-read agent turn accepted, and decode-priority answers accepted (`k = 36` matched `k = 0` on 10/10, and capped matched `k = 0` on 10/10 with the cap exercised).

Added:

- **5 new patches (`0052`–`0056`) in [patches/strata-0.2.24/](patches/strata-0.2.24/README.md)** (56 patches total, base `v0.2.24`, engine `0.1.72`, reproducible tree `6307f46b45…`; patches `0001`–`0051` were re-exported so all headers read `[PATCH nn/56]` uniformly and differ from `v1.4.0` only in that single header line):
  - patch 52: opt-in `STRATA_INK_DECODE_PRIORITY=k` and `STRATA_INK_DECODE_PRIORITY_MAX=M` — interleaves up to `k` decode-only steps per full prompt read chunk, capped at `M` overlap tokens per decoder (`STRATA_INK_PREFILL_CAP` must stay unset);
  - patch 53: opt-in `STRATA_INK_SHORT_READ=S` — lets a short unread prompt tail (≤ `S` tokens after reuse) read ahead of a waiting long prompt (at most 4 consecutive short reads before servicing the long reader);
  - patches 54–55: Metal pinned prompt checkpoints and cross-slot GPU K/V + recurrent-state copying for clean, aligned shared prefixes (enabled by setting `STRATA_INKLING_SHARED_PREFIX=1` in `strata serve`'s own process environment, not in the JSON config's `"env"` block);
  - patch 56: opt-in `STRATA_INK_LOGIT_HASH=1` stderr logit-hash diagnostic for native checkpoint parity tests (off by default).
- **Multi-request serving results (`strata serve`, `--parallel 2`, ~20k prompts, `T8-U6`, switch on, greedy, thinking off; details in [docs/results.md](docs/results.md#multi-request-serving-long-context-headline-and-6-bit-trunk-probe-v150-strata-v0224)):**
  - `STRATA_INK_PREFILL_MIN_SLOT=512` (upstream knob; `althere-am` independently found and measured on stock `v0.2.28` in `#7584` that `128` changes nothing for two prompts while `512` cut two 30k prompts' first answer from 469 s to 135 s) cut two simultaneous 20k prompts with short answers on our build from 109–122 s to **46–52 s on run 2** (with `STRATA_INK_M_INVARIANT=1`; 72–78 s without it; non-quiet daytime block, 2 runs per case). Run 1 took **64–74 s** because Strata Control's solo-promotion re-read bug (`#8524`) struck on the fresh server; the cap sweep below also uses run 2, every `strata serve` block after it was gated to exclude runs with a re-read, and native runs have no Control.
  - Negative result: upstream `STRATA_INK_PREFILL_CAP` (`256`/`128`/`64`) made every completion slower on M3 Max (384-token first completion 58.5 → 72.4 / 77.2 / 90.4 s on run 2); fitting the four single runs gives a fixed cost of about 110–140 ms per prompt call (residuals −40 to +18 ms; probably the pass over the weights).
  - Quiet interleaved decode priority (`k = 36`, `M = 512`, 18 pairs, re-read excluded): cut first completion from 50.6 → 29.1 s (128 tokens) and 62.0 → 38.3 s (384 tokens), moving the second request's first token +3.8 / +6.7 s and last completion +2.6 / +0.9 s; at 1,500 tokens, first −1.6 s, second first token +11.5 s (vs +31.3 s uncapped), last +7.4 s; 10/10 answers matched `k = 0` (and 10/10 with `M = 8`).
  - Short-read priority (`STRATA_INK_SHORT_READ=512`, 4-start ABBA, re-read excluded): cut a 68-token tool follow-up's wait from 22.0–23.4 s to 0.73–0.74 s; 4/4 answers matched solo.
  - Shared-prefix caching: 33/33 native checks passed with 64/64 logit hashes matching cold reads (19–28 ms GPU copy; 7.6–7.8× faster); real two-agent serve check (one run per arm, counts and times only: ~20k tokens, ~18k shared; the "without" arm was the earlier attempt before `STRATA_INKLING_SHARED_PREFIX=1` was placed on `strata serve`, re-read excluded) cut the second agent's first token from 45.8 s to 26.1 s (both done by 27.1 s vs 46.6 s).
- **20k and 40k long-context native headline (2026-12-07, official stock SQ-20 vs internal development build + `T8-U6` with switch on—engine + pack, synthetic prompts—1 request, 10 pairs, whole run conservatively flagged noisy for external network traffic):** 20k decode **35.39 → 57.25 tok/s (+61.8 ± 1.0 %)**, prefill **+22.5 ± 2.4 %**; 40k decode **30.94 → 50.65 tok/s (+63.7 ± 1.3 %)**, prefill **+21.5 ± 0.8 %**.
- **6-bit attention trunk negative result (2026-12-06):** `SQ-20-T6xWo-U6` vs `T8-U6` measured **+2.53 ± 0.06 %** short decode and **+2.17 ± 0.09 %** 10k decode (daytime non-quiet block), below our pre-set +3.00 % floor, so we stopped before quality runs and did not ship a 6-bit pack.
- **Upstream reports:** filed [issue #8524](https://github.com/Niko1221/Strata/issues/8524) for the stock Control solo-promotion prompt re-read bug (reproduced twice on stock Strata `v0.2.24`), and posted [our comment on `althere-am`'s issue #7584](https://github.com/Niko1221/Strata/issues/7584#issuecomment-7467435681) sharing our M3 Max measurements on our tuned build (after `althere-am` had already found `128` vs `512` on stock `v0.2.28`).
- **[CREDITS.md](CREDITS.md):** credited `althere-am` (`#7584`, who reported the problem and asked for these remedies first) and added `v1.5.0` contributor roles.

Caveats & not checked:

- **Control bug excluded from serve timings:** the solo-promotion re-read bug (`#8524`) lives in Strata Control, which our engine patches do not change. The cap sweep uses run 2, every `strata serve` block after it used warm-up + gating to exclude it (native runs have no Control); in real use, whenever it strikes it adds about one full prompt read (~22–25 s at 20k; frequency not measured).
- **Not tested:** `--parallel ≥ 3`, thinking on, temperature 1.0, `SQ-20` with decode priority on, conversations reusing a held slot under decode priority, images (no pins), prompts sharing less than ~18k (smaller pin or none), or a first agent read beside a decoder (unclean checkpoint, never copied). Shared-prefix checkpoints add ~244 MiB per slot (computed).
- **Second-read chunk width:** a prompt read second beside a decoder uses 511-row chunks instead of 512 solo, so its greedy wording can differ from solo (same at `k = 0` and `k = 36`).
- **Short-read scope:** short-read priority reorders only a short-vs-long contest (with no long reader left, decode priority still runs its bounded steps first).
- **Upstream has moved on:** Strata has released versions past `v0.2.24` (we read `ink_serve.h` at `v0.2.28` for our `#7584` comment); nothing here is ported to or tested on releases after `v0.2.24`.

## v1.4.0+strata-0.2.24 (2026-12-05)

**New: an opt-in batch-invariant parity switch (`STRATA_INK_M_INVARIANT=1`) for the Strata `v0.2.24` series.** With the switch on, in every sampled case we checked (greedy, 2–4 requests decoding together, mixed steps reading a 1,200-token prompt in chunks of 511 beside a decoder compared with reading it alone in the same chunk sizes, and 2–8 row `--spec-check` windows), each request's logits matched running it alone byte for byte. With the switch off, the build matched the 41-patch `v1.3.0` control in all six `--spec-check` cases we ran. The 39 patches for `v0.2.21` are unchanged.

Added:

- **10 opt-in parity patches (`0042`–`0051`) in [patches/strata-0.2.24/](patches/strata-0.2.24/README.md)** (51 patches total, base `v0.2.24`, engine `0.1.72`, reproducible tree `d2561d3a42…`; patches `0001`–`0041` were re-exported so all headers read `[PATCH nn/51]` uniformly and differ from `v1.3.0` only in that single header line):
  - patch 42: ports the Metal BF16 batch-invariant verify windows and `STRATA_INK_M_INVARIANT` switch from upstream [PR #7639](https://github.com/Niko1221/Strata/pull/7639) by HundredBillion;
  - patch 43 (`U2`): keeps the `S6_K` output layer in GEMV order for 5–16 logit rows (discrepancy pointed to as a guess by [Starwaves1](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7369630728));
  - patches 44–49 (`T1`–`T5` + `T5` pipeline guard): multi-row (`M = 2..8`) invariant twins of our five tuned one-row kernels (`T1` 16-part split-K attention, `T2` cooperative small projections, `T5` wide 1,024-thread RMSNorm + patch 49 thread-limit guard, `T3` per-pair depth mixes, and `T4` fused controller down projection);
  - patch 50 (`U7`): isolates leading singleton decode slots from mixed prompt batches so a decoding request does not share a GPU call with another request's prompt rows;
  - patch 51 (`R4`): register-blocks four output rows at once in the invariant `Q8_ROW` multi-row kernel (`M = 2..8`) while preserving exact `mv1` per-row lane order.
- **Turn it on** via environment variable `STRATA_INK_M_INVARIANT=1`, or `"env": {"STRATA_INK_M_INVARIANT": "1"}` in a `strata serve` JSON config.
- **Publication build checks (2026-12-05, hook-free 51-patch binary vs official shipped Strata `v0.2.24` engine `0.1.72` with SQ-20, M3 Max 64 GB, native synthetic `--bench`, DSpark off, switch on; both whole timing runs conservatively flagged noisy due to background network counter deltas—treat every row as indicative; multi-request rows are aggregate decode across all requests):**
  - **SQ-20, switch on:** 1 request +35.4 % short decode (40.8 → 55.3 tok/s), +36.3 % 10k decode (38.1 → 51.9), +18.0 % 10k prefill (831.9 → 981.9); 2/4/8 requests +20.9 / +20.2 / +15.0 % (P8 SE > 0.4 %, noisy).
  - **T8-U6 pack, switch on (engine + pack):** 1 request 73.9 tok/s short (+81.1 %), 67.2 tok/s 10k (+76.6 %, noisy SE), 982.4 tok/s prefill (+18.1 %); 2/4/8 requests 91.6 / 124.6 / 133.9 tok/s (+42.6 / +34.2 / +20.1 %; P8 noisy SE and unsteady).
  - **Sampled correctness checks (fixed samples, greedy, not a proof):** `--spec-check 32` (300-token, 254-token crossing position 256, and 3,072-token prompts) returned `identical` 6/6 with switch ON on both SQ-20 and T8-U6 and matched the 41-patch control 6/6 with switch OFF; 7/7 bytewise multi-slot cases (`decode2`, `decode3`, `decode4`, `decode4rev`, `stagger4`, `low4`, `mixed`) identical on both packs (separate build of tree `d2561d3a42…` plus the test harness in `ink_main.cpp`); T8-U6 `--ring-check 32` `ok` at 20k and 32k; live `strata serve` parallel-2 check on T8-U6 (20 overlapping pairs ≤ 58 tokens, greedy 512-token cap, earlier pre-R4 build, visible answer text): **40/40** answers matched solo with switch on vs **10/40** with switch off.
- **Upstream contributions on PR `#7639`:** shared our M3 Max `U1`+`U2` findings ([comment 1](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7392555341)) and the register-blocked `R4` replacement ([comment 2](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7430828472)).

Not included:

- Two later loop candidates (`fable-025` and `astra-044r`) were excluded because quiet re-measures did not confirm a gain (details in [docs/results.md](docs/results.md#batch-invariant-parity-switch-v140-strata-v0224)).

Caveats & not checked:

- **Parity scope:** 5 to 8 simultaneous requests were not byte-checked (the 8-request rows are speed only); steps over 8 rows are outside the patches; prompts longer than one chunk (~500 tokens) read beside a decoding request, or two prompts read in the same step, are not covered; greedy only (no temperature-sampled parity check).
- **Synthetic prompts & long-prompt multi-slot serving:** every row of the native bench uses synthetic prompt IDs, not live `strata serve` traffic. In one secondhand measurement on my local agent setup (an earlier build) with two simultaneous 20k-token prompts, total time was slower than running them one after the other (119 s vs ~25–40 s for each alone), probably because Strata's multi-request prompt-reading path is slower and does not share prefixes across slots (cause not directly measured), so I keep my local agent setup at one request (`parallel` 1).
- Live DSpark drafting is not made exact on this Mac (by reading the code, verify trees use their own attention kernel; with the switch on, measured 7/20 exact in tree mode and 13/20 in block mode on stock + `#7639` + `U1` + `U2`) and remains off.
- Verify windows crossing position 256 are exact on our build (our tuned single-row attention uses 16-part split-K at every position), not on stock + `#7639`.
- M5 Max, FP8 K/V, and DFlash 2 remain untested.

## v1.3.0+strata-0.2.24 (2026-12-03)

**New: a patch series for Strata `v0.2.24`.** The 39 patches for `v0.2.21` are unchanged (same files under `patches/strata-0.2.21/`). From this release on, the build metadata names the newest Strata version the release has a series for, so it changes from `strata-0.2.21` to `strata-0.2.24`.

Added:

- **[patches/strata-0.2.24/](patches/strata-0.2.24/README.md): 41 patches for Strata `v0.2.24`** (`strata-inkling` `0.1.72`), with its own `apply.sh`. It is the 39 patches of the `v0.2.21` series carried over, plus two kept later:
  - patch 40, `fable-024-q8row-wo-sconv-res`: the fused attention output projection for packs that store that matrix as `Q8_ROW` (the experimental 8-bit pack). Measured on the `v0.2.21` base with that pack: +1.03 ± 0.11 % short decode, +0.93 ± 0.40 % 10k decode. No path changes on SQ-20.
  - patch 41, `neon-t8-001-last-visit-tail-trim`: the last layer visit of a prefill step runs only on the rows that are read again. Measured on the `v0.2.21` base: +3.18 ± 1.01 % 10k prefill on the 8-bit pack, +2.25 ± 0.06 % on SQ-20.
- **Guards for upstream's newer code paths.** Where a patch would have replaced a path that is new since `v0.2.21` (the M5 Max mode with its int8 trunk and other kernels, FP8 K/V, candidate rows, tree and tap steps), the patch's author changed it so that upstream's path stays as it is. The series README lists them per patch.
- **Checked** (2026-12-02 and 12-03, M3 Max, DSpark off, FP16 K/V, one slot): the series applies to a fresh clone of `v0.2.24` and builds; our correctness gate passed on SQ-20, on `SQv2-20` (the SQ-20 file that Strata 0.2.23 and 0.2.24 download) and on the 8-bit pack, with prefill byte-identical to stock `v0.2.24` on all three; the path for more than 64 logit rows gives the same bytes as on our v0.2.23 port. Details in [docs/results.md](docs/results.md#the-patch-series-for-strata-v0224).
- **Speed of the `v0.2.24` series** against stock `v0.2.24` kernels, SQ-20, 10 alternating pairs, DSpark off: +36.2 ± 0.05 % short decode (40.9 → 55.6 tok/s), +35.6 ± 0.21 % 10k decode (38.1 → 51.7 tok/s) and +18.3 ± 0.04 % 10k prefill (802 → 949 tok/s). Both builds carry our measurement hooks; the hook-free build was not timed. On the 8-bit pack the build measures the same as our unpublished v0.2.23 port (−0.16 / +0.03 / +0.06 %, all within the standard error).
- **Quality check of the `v0.2.24` series** (GPQA 50 items, IFEval 100 prompts, served through `strata serve`, the same hooked build): SQ-20 40/50 and 89/100, the 8-bit pack 39/50 and 90/100, against our older stock result of 39/50 and 86/100. Both pass. No stock `v0.2.24` build was served for this check.
- **Not checked for the `v0.2.24` series:** an M5 Max, FP8 K/V, DFlash 2, anything with DSpark on, more than one request slot, and the hook-free build itself in the gate, the timing or the quality check.

Changed:

- **The ring bug is fixed upstream.** Issue [#7024](https://github.com/Niko1221/Strata/issues/7024) is closed and PR [#7098](https://github.com/Niko1221/Strata/pull/7098) by Grasseed is merged and part of Strata `v0.2.24`, including the hoisted ring index we suggested in our test report on that PR. The README's section on the bug says so, and patch 39 of the `v0.2.24` series is reduced to two host lines the merged PR does not cover. Patch 39 of the `v0.2.21` series is unchanged and still needed on `v0.2.21`.
- The README says which series is for which Strata version and which one we recommend (the one for `v0.2.24`), and its compatibility table has one row per series.
- [CREDITS.md](CREDITS.md): the entry for Grasseed's PR says that it is merged.
- [tools/strata-t8-pack](tools/strata-t8-pack/README.md): a few sentences and one table row updated for the new series (the script is unchanged).

## v1.2.0+strata-0.2.21 (2026-12-02)

**The 39 patches are unchanged from v1.0.0** (same series under `patches/strata-0.2.21/`, same Strata `v0.2.21` / `strata-inkling` `0.1.67` base). This release adds one tool and new measurements.

Added:

- **[tools/strata-t8-pack](tools/strata-t8-pack/README.md): the script that builds the experimental 8-bit pack `SQ-20-T8-U6` from your own SQ-20 file.** It takes either SQ-20 file (the one Strata 0.2.21 and 0.2.22 download, or 0.2.23's `SQv2-20`), checks the source against Strata's published digest, checks each of the 145 re-encoded tensors against the pack we measured, and has a `verify` command that compares a built pack byte by byte. No weights are shipped.
- **What the two SQ-20 files have in common** (compared 2026-11-30): all 646 model tensors and all 3,072 expert bodies are byte-identical; the DSpark drafter's 54 tensors differ, and the newer file has another layout and five more tables. The pack built from the newer file therefore has the measured model weights but is a different file. With DSpark off it gave byte-identical output to the measured pack on two of our own Strata `v0.2.23` builds; its speed was not measured. Details in the tool's README.
- **The 8-bit pack timed on stock Strata kernels** (measured 2026-12-01, Strata `v0.2.23`, none of our kernel patches): short decode **40.7 → 50.8 tok/s (+24.7 ± 0.09 %)**, 10k decode **37.9 → 46.4 tok/s (+22.3 ± 0.06 %)**, 10k prefill unchanged, against SQ-20 on the same binary (stock v0.2.23 kernels + PR #7098 ring fix (+ the five kv_stride sites) + inert measurement hooks). Speed only. The **+29 %** on the tuned `v0.2.21` build (measured 2026-11-28) stands as it was. See [An 8-bit trunk pack](README.md#an-8-bit-trunk-pack-sq-20-t8-u6-more-decode-speed-from-fewer-weight-bytes).
- **First numbers for a port of the patches to Strata `v0.2.23`** (measured 2026-12-01; **the port is not published**, and builds with our measurement hooks were timed): it measures the same as the `v0.2.21` release kernels on both packs, and **+36.5 % / +36.2 % / +16.4 %** (short decode / 10k decode / 10k prefill) over stock `v0.2.23` kernels on SQ-20. In [docs/results.md](docs/results.md#the-patches-on-strata-v0223-port-not-published-yet).

Changed:

- The README's 8-bit pack section no longer says the re-encoding script is missing, and it separates the tuned-build results from the stock-kernel timing.
- The README now says that a port to Strata `v0.2.23` exists but is not published; the published series still targets `v0.2.21`.

## v1.1.0+strata-0.2.21 (2026-11-29)

**The 39 patches are unchanged from v1.0.0** (same series under `patches/strata-0.2.21/`, same Strata `v0.2.21` / `strata-inkling` `0.1.67` base). This release adds results, one tool, and documentation.

Added:

- **The release build checked outside the loop's gate** (measured 2026-11-28): our ring checks on a 32,000-token prompt; the first slot with 2 and 4 request slots; and `strata serve` throughput with 1, 2, 4, and 8 simultaneous requests (**+32 %** decode against stock with one request, **+17 %** summed decode with four, on a Mac that was not quiet). See [Checked outside the gate](README.md#checked-outside-the-gate-long-prompts-several-request-slots-and-the-sq-15-pack).
- **The tuned kernels on Strata's SQ-15 pack** (measured 2026-11-28): **+24.7 %** short decode and **+11.7 %** prefill against stock kernels. Same section.
- **An experimental 8-bit trunk pack, `SQ-20-T8-U6`** (measured 2026-11-28): a re-encoding of the SQ-20 weight pack with no engine change; **+29 %** decode on top of the tuned build; it passed our likelihood and quality checks. The write-up states the pass rule and where the choice of pack departed from it. No weights are shipped. See [An 8-bit trunk pack](README.md#an-8-bit-trunk-pack-sq-20-t8-u6-more-decode-speed-from-fewer-weight-bytes).
- **A router near-tie found in the per-visit check on that pack** (2026-11-29): a harmless rounding change can swap one routed expert; the kernel involved is correct. Added to the known blind spots.
- **An upstream report for a second latent Strata Metal bug** (2026-11-29): a `Q8_ROW` unembed read at the wrong offset (no released pack is affected), filed as [draft PR #7505](https://github.com/Niko1221/Strata/pull/7505), with the reproduction kit [tools/strata-q8row-check](tools/strata-q8row-check/README.md). See [A second latent Strata Metal bug](README.md#a-second-latent-strata-metal-bug-q8_row-unembed-offset-reported-upstream).
- **The oMLX 0.8.2 comparison** (measured 2026-11-27, on an earlier build of the 39 patches) in [docs/results.md](docs/results.md#omlx-082-through-each-servers-api).
- [docs/measurement.md](docs/measurement.md#8-checks-outside-the-release-loop-gate), section 8: how the checks above were done and what they cannot show.
- [CREDITS.md](CREDITS.md): GPQA, IFEval, and the sources of the documents used to check the 8-bit pack.
- This changelog.

Changed:

- **Serving recommendation:** `parallel` 1 stays the recommendation for a single user; `parallel` 2 to 4 is now described as fine for several users (2 and 4 were checked in the first slot; 3 was not tested). `--draft off` is unchanged.
- **Blind-spot statements** in the README and in docs/measurement.md now separate what the release-loop gate covers from what was checked by hand (long prompts, request slots).
- **Upstream status of the ring fix (patch 39):** issue `#7024` and PR `#7098` are still open as of 2026-11-29.
- The README notes that upstream's current release is Strata `v0.2.23`; this series still targets `v0.2.21` and has not been rebased.

## v1.0.0+strata-0.2.21 (2026-11-28)

First release: 39 patches for Strata `v0.2.21` (`strata-inkling` `0.1.67`)—36 kernel-speed patches kept by the automated loop and 3 correctness and portability fixes—with the README, [docs/](docs/results.md), [CREDITS.md](CREDITS.md), and the public [scoreboard](results/scoreboard.tsv). Against stock Strata on an M3 Max 64 GB with the SQ-20 pack and DSpark off: short decode **+35.79 %**, 10k decode **+34.59 %**, 10k prefill **+15.46 %** (measured for the 36 speed patches).
