# Inkling 2 Mini Metal Kernel Tuning

I am a hobbyist, not a GPU programmer. This repository documents an experiment on my M3 Max MacBook (64 GB unified memory): running an automated AI loop to speed up the Metal GPU kernels—the small programs a Mac's graphics chip runs thousands of copies of at once—inside [Strata](https://github.com/Niko1221/Strata) (`v0.2.21`, MIT-licensed, by Niko1221 and contributors) for [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini) (Thinking Machines Lab), without silently changing what the model outputs.

Inkling 2 Mini has 26 billion parameters total (~5.4 billion active per token, or word piece), with 12 of its 24 physical layers looping three times for 48 layer visits per token ([Artificial Analysis](https://artificialanalysis.ai/articles/inkling-2-mini); Thinking Machines). I serve it using Strata's SQ-20 quantised weight pack—weights shrunk to fewer bits per number so they fit in memory and read faster—with **DSpark turned off** (`--draft off`) and **one active request slot**. DSpark is Strata's speculative drafter, a small helper model that guesses tokens ahead for the main model to check at once; as our measurements below show, it makes real temperature-1.0 serving slower on both stock and tuned builds.

The release patch series contains **39 patches**: **36 kernel-speed patches** kept across 31 batches (133 candidate runs) plus **3 correctness and portability fixes** kept by decision after edge-case code reviews (`fable-023` nil-encoder checks, `neon-056` thread-limit guard, and patch 39, `metal: size the local K/V ring for window plus chunk (fix overwrite)`, which fixes a stock Strata Metal ring-overwrite bug we uncovered during review; upstream has since fixed that bug itself, in `v0.2.24`). On the 36 kernel patches, single-stream decode rose from **40.80 to 55.40 tokens per second (+35.79 %)** at short context, **38.13 to 51.32 tok/s (+34.59 %)** at 10,000-token context, and 10k prefill (reading the prompt in one batch) rose from **800.2 to 923.9 tok/s (+15.46 %)**, passing four paired GPQA/IFEval quality checkpoints. Patch 39 (the stock ring fix) has no measurable speed cost on a quiet Mac, adds 80 MiB of KV cache per slot, and intentionally changes prefill outputs past 1,024 tokens to eliminate future-token leakage. The kernel loop is now resting.

The loop's own gate only ran one request at a time on prompts up to about 10,000 tokens, so I also checked the release build by hand on **long prompts and several request slots**: it passed our ring checks on a 32,000-token prompt, showed no excess error in the first slot with 2 and 4 request slots, and through `strata serve` it beats stock with one request (**+32 %** decode) and with four at once (**+17 %** summed decode)—measured on a Mac that was not quiet. The tuned kernels are faster on **Strata's smaller SQ-15 pack** too (**+24.7 %** short decode, **+11.7 %** prefill against stock kernels). Both are in [Checked outside the gate](#checked-outside-the-gate-long-prompts-several-request-slots-and-the-sq-15-pack).

Two more things came out of the project besides the patches. An **experimental 8-bit trunk pack (`SQ-20-T8-U6`)**—re-encoding SQ-20's attention matrices and unembed in fewer bits, a change to the weight pack only, with no engine change—adds **+29 %** decode on top of the tuned build (and **+25 %** on stock Strata `v0.2.23` kernels, with no patches of ours in the kernels) and passed our likelihood and quality checks; no weights are shipped, but the script that builds it from your own SQ-20 file is in [tools/strata-t8-pack](tools/strata-t8-pack/README.md) ([An 8-bit trunk pack](#an-8-bit-trunk-pack-sq-20-t8-u6-more-decode-speed-from-fewer-weight-bytes)). And building it turned up a **second latent Strata Metal bug** (a `Q8_ROW` unembed read at the wrong offset; no released pack is affected), which is reported upstream as [draft PR #7505](https://github.com/Niko1221/Strata/pull/7505) with a reproduction kit in [tools/strata-q8row-check](tools/strata-q8row-check/README.md) ([A second latent Strata Metal bug](#a-second-latent-strata-metal-bug-q8_row-unembed-offset-reported-upstream)). Upstream has since merged the ring fix in Strata `v0.2.24` (PR `#7098`, closing `#7024`). A comparison with oMLX, measured on an earlier build of the 39 patches, is in [docs/results.md](docs/results.md#omlx-082-through-each-servers-api).

**Three patch series are in this repository.** [`patches/strata-0.2.29/`](patches/strata-0.2.29/README.md) (**recommended, added in `v1.6.0`**) holds **56 patches** for Strata `v0.2.29` (`strata-inkling` `0.1.77`): 41 speed/port patches, 10 opt-in batch-invariant parity patches (`STRATA_INK_M_INVARIANT=1`), and 5 opt-in multi-request scheduling and cross-slot shared-prefix caching patches integrated with `v0.2.29`'s parked-prefix ranking. [`patches/strata-0.2.24/`](patches/strata-0.2.24/README.md) holds the 56-patch `v1.5.0` series for Strata `v0.2.24` (unchanged). [`patches/strata-0.2.21/`](patches/strata-0.2.21/README.md) holds the 39 patches for Strata `v0.2.21` (unchanged); everything in this README was developed and measured on it unless a section says otherwise. See [Port to Strata `v0.2.29`](#port-to-strata-v0229-v160), [Two or more requests through `strata serve`](#two-or-more-requests-through-strata-serve-v150), and [How to use it](#how-to-use-it).

---

## Headline results and compatibility

Measured 2026-11-27 for the **36 kernel-speed patches** (`63e0b8f42`) on an **M3 Max 64 GB**, quiet Mac, AC power, single stream, SQ-20 pack, DSpark off (`--draft off`), 10 alternating pairs plus 1 warm-up pair against unmodified stock Strata v0.2.21:

- **Short decode (128-token prompt):** **40.80 → 55.40 tok/s (+35.79 ± 0.15 %)**
- **10k decode (~10,000-token prompt):** **38.13 → 51.32 tok/s (+34.59 ± 0.17 %)**
- **10k prefill:** **800.2 → 923.9 tok/s (+15.46 ± 0.25 %)**
- **End-to-end through `strata serve` (temperature 1.0, 20 GPQA items, DSpark off):** **+32.9 ± 0.5 %** per-item paired decode speedup (41.25 → 54.35 tok/s token-weighted)
- **Quality:** All four session checkpoints on frozen 50-item GPQA Diamond and 100-prompt IFEval slices **PASSED** against a fresh stock run (latest at 34 keeps: GPQA 40/50 vs 39/50, IFEval prompt 89/100 vs 87/100; the two speed keeps after that check, `neon-052` and `neon-053`, are bit-exact on prefill and do not touch decode, so served outputs are identical).

**Note on patches 37–39:** `fable-023` (nil-encoder checks) and `neon-056` (max-threads guard) are speed-neutral and byte-identical to the 36-patch build on this Mac. Patch 39 (`metal: size the local K/V ring for window plus chunk (fix overwrite)`) has **no measurable speed cost** on a quiet 10-pair run (short decode −0.08 ± 0.05 %, 10k decode −0.48 ± 0.37 % noisy, 10k prefill −0.05 ± 0.04 %), adds **+80 MiB** of KV cache per slot, and **intentionally changes prefill outputs for prompts longer than 1,024 tokens** (removing stock's future-token leak; one-token decode and positions 0–1,023 are byte-identical).

### Compatibility table

| Patch series | Strata version | Engine version | Decode gain (short / 10k) | Prefill gain (10k) | Quality check |
|---|---|---|---|---|---|
| `patches/strata-0.2.21/` (39 patches, unchanged since release `v1.0.0`) | `v0.2.21` / `v0.2.21.1` | `strata-inkling` `0.1.67` | +35.79 % / +34.59 % | +15.46 % | PASS (prompts < 1,024 tok; ring fix changes prefill > 1,024) |
| `patches/strata-0.2.24/` (56 patches, `v1.5.0`: 41 speed + 10 opt-in parity + 5 opt-in serving/prefix) | `v0.2.24` | `strata-inkling` `0.1.72` | +35.4 % / +36.3 % (short / 10k SQ-20); 20k/40k engine + pack (T8-U6, synthetic prompts): +61.8 % / +63.7 % (noisy) | +18.0 % (10k SQ-20); +22.5 % / +21.5 % (20k/40k engine + pack, synthetic prompts) | PASS on SQ-20 & T8-U6 (41-patch hooked build); 6/6 `--spec-check`, 7/7 multi-slot parity & 33/33 shared-prefix checks (64/64 logit hashes) passed; 20k/32k `--ring-check` ok |
| `patches/strata-0.2.29/` (**recommended**, 56 patches, `v1.6.0`: 41 speed + 10 opt-in parity + 5 opt-in serving/prefix) | `v0.2.29` | `strata-inkling` `0.1.77` | +35.7–35.9 % / +36.3–36.4 % (short / 10k SQ-20, kernels/engine only, 2×10 pairs; network-flagged) | +18.0 % (10k SQ-20; network-flagged) | Quality slice carried over from our `v0.2.24` series (not re-run); GPU correctness passed (6/6 windows = our `v0.2.24` series, 7/7 slots on instrumented build, plus `T8-U6` 20k/32k rings, 5×64 prefix hashes, agent-turn & 10/10 decode-priority answers) |
| `patches/strata-0.2.29/` + `SQ-20-T8-U6` (**engine + pack**, 10 pairs) | `v0.2.29` | `strata-inkling` `0.1.77` | **+80.9 % / +77.5 %** (short / 10k, vs pristine `v0.2.29` SQ-20; network-flagged) | **+18.1 %** (10k; network-flagged) | Same binary & checks above (`T8-U6` pack checked on 7/7 slots, 20k/32k rings, prefix sharing, agent-turn & decode-priority answers; quality slice carried over from our `v0.2.24` series) |

*(Strata `v0.2.21.1` updated only the Control layer and shipped the exact same `strata-inkling` `0.1.67` engine, so the `v0.2.21` patches apply identically. The gains in the first row are against stock `v0.2.21`. In the second row (`v0.2.24`), the short/10k SQ-20 gains are from the hook-free 51-patch `v1.4.0` build with `STRATA_INK_M_INVARIANT=1` against the **installed official** Strata `v0.2.24` (`0.1.72`) engine on the native synthetic bench (conservatively flagged noisy; earlier quiet 10-pair hooked-build numbers are in [its README](patches/strata-0.2.24/README.md) and [docs/results.md](docs/results.md#the-patch-series-for-strata-v0224)), while the 20k/40k `T8-U6` figures (engine + pack, synthetic prompts) and `v1.5.0` serving/shared-prefix checks ran on development builds from the same branch (the final tested build has the exact same serve and backend source as patches `0052`–`0056`). In the third and fourth rows (`v0.2.29`), each gain is against our **pristine source-built** Strata `v0.2.29` (`0.1.77`) with stock `SQ-20` (`v0.2.21`/`v0.2.22` file; 10 alternating pairs each on native synthetic `--bench`, our patched binary `e8632c6f…` with `STRATA_INK_M_INVARIANT=1`; all runs flagged noisy by our strict >1 MB outside-network rule even with all our agents on hold (most likely scheduled background jobs on this Mac (~3–6 MB every 5 min and 37–43 MB every ~30 min, not yet confirmed))—every case except 8 requests at once in the 22:49 UTC repeat passed its own precision checks; details in [its README](patches/strata-0.2.29/README.md) and [docs/results.md](docs/results.md#the-patch-series-for-strata-v0229-v160)).)*

<details>
<summary>Full 10-pair headline table and where the remaining decode time goes</summary>

Final head `63e0b8f42` (36 kept patches) vs stock Strata v0.2.21 (`--bench --prompt-ids`, chunk 512, `--draft off`, 10 alternating pairs + 1 warm-up pair, 2026-11-27):

| Case | Stock (tok/s, CV) | Tuned `63e0b8f42` (tok/s, CV) | Paired gain ± SE |
|---|---|---|---|
| Short decode (128 → +256) | 40.80 (0.18 %) | **55.40** (0.43 %) | **+35.79 ± 0.15 %** |
| 10k decode (~10k → +128) | 38.13 (0.26 %) | **51.32** (0.55 %) | **+34.59 ± 0.17 %** |
| 10k prefill (~10k prompt) | 800.2 (0.19 %) | **923.9** (0.61 %) | **+15.46 ± 0.25 %** |

**How close is this to the hardware ceiling?** From our 2026-11-27 in-situ profile (`51d8a2544`, 18.07 ms/token short decode), one generated token reads ~5.52 GB of weights and KV cache (~5.99 GB at 10k). On an M3 Max's stated 400 GB/s memory bus (Apple's spec), an estimated pure-bandwidth floor is ~13.8 ms (~72 tok/s) at short context—so 55.40 tok/s reaches roughly **77 % of that theoretical ceiling** (estimated; real bus throughput is below 400 GB/s). The largest kernels already stream near bus speed (unembed at ~397 GB/s, dense trunk at ~378 GB/s, MoE experts at ~323 GB/s). Almost all of the remaining ~3.6 ms over pure bytes sits in fixed overhead across 651 serial barrier groups (~5.6 µs per group) plus 0.36 ms of Metal host launch/wake latency.

</details>

---

## Opt-in batch-invariant parity switch (`v1.4.0`)

When more than one row shares a GPU step—several requests decoding at once, one decoding while another reads a prompt, or a multi-row verify window—Strata switches to multi-row kernels whose floating-point sums run in a different order than the one-row (`M = 1`) kernels. On stock Strata `v0.2.24`, every row of every tested 2-, 3-, 4-, and 8-row verify window differed from its one-row run on both packs (up to `0.0068` in a logit). Tiny last-digit shifts occasionally flip the winning token, and once one token changes the rest of the reply diverges: in a live two-request `strata serve` test on **our tuned build with the switch off** (an earlier pre-R4 build on the 8-bit `T8-U6` pack, 20 overlapping prompt pairs ≤ 58 tokens, greedy temperature 0, 512-token cap), **only 10 of 40 visible answers** matched running each prompt alone.

Release `v1.4.0` adds **10 opt-in parity patches (`0042`–`0051`)** to `patches/strata-0.2.24/` (51 patches total, reproducible tree `d2561d3a42…`), all gated behind **`STRATA_INK_M_INVARIANT=1`** (the switch name from upstream [PR #7639](https://github.com/Niko1221/Strata/pull/7639) by HundredBillion). With the switch off, the build matched the 41-patch `v1.3.0` control on all six `--spec-check` cases we ran. With the switch on, **in every sampled case we checked (greedy only)**, a request's logits were bit-identical to running it alone: 2 to 4 requests decoding together, one request decoding while another reads a 1,200-token prompt in chunks of 511 compared with reading it alone in the same chunk sizes (7 of 7 multi-slot cases—`decode2`, `decode3`, `decode4`, `decode4rev`, `stagger4`, `low4`, `mixed`—on a separate build of that tree plus the test harness in `ink_main.cpp`, on both SQ-20 and T8-U6), and the engine's 2- to 8-row `--spec-check` verify-window test (6 of 6 on the hook-free build). In the same live two-request server test (on the earlier pre-R4 build, comparing visible answer text mostly capped at 512 tokens), **40 of 40 answers** matched solo byte for byte with the switch on. These are fixed samples, not a proof.

Turn it on by setting `STRATA_INK_M_INVARIANT=1` in the environment, or in a `strata serve` JSON config:

```json
"env": { "STRATA_INK_M_INVARIANT": "1" }
```

### Headline speed vs official stock Strata `v0.2.24` (`0.1.72`, SQ-20)

Measured 2026-12-05 on an **M3 Max 64 GB** (hook-free 51-patch publication build with `STRATA_INK_M_INVARIANT=1` vs the official installed `strata-inkling` `0.1.72` with SQ-20, 5 alternating pairs after a ~10-minute warm-up soak, fresh process per invocation, same native `--bench --prompt-len N --gen 256 --parallel P --chunk 512 --max-context 16384 --kv fp16 --draft off`). **Whole-run noise flag on both tables:** non-loopback network interface counters rose 6–22 MB during every counted pair (no causation established; per-case checks do not clear the run-level flag)—treat **every** row as indicative rather than exact. Every row (including the 1-request rows) uses Strata's synthetic prompt IDs, not natural prompts or live `strata serve`; multi-request rows are **aggregate (summed) decode across all requests** (e.g. 133.9 tok/s at 8 requests ≈ 16.7 tok/s per request).

**(a) Our 51-patch build with SQ-20 (switch on) vs official stock SQ-20:**

| Case | Shipped stock SQ-20 | Tuned SQ-20 (switch on) | Paired gain ± SE |
|---|---:|---:|---:|
| 1 request, 128-tok decode | 40.8 tok/s | 55.3 tok/s | **+35.4 ± 0.34 %** |
| 1 request, 10k decode | 38.1 tok/s | 51.9 tok/s | **+36.3 ± 0.12 %** |
| 1 request, 10k prefill | 831.9 tok/s | 981.9 tok/s | **+18.0 ± 0.04 %** |
| 2 requests, 128-tok aggregate decode | 64.4 tok/s | 77.9 tok/s | **+20.9 ± 0.07 %** |
| 4 requests, 128-tok aggregate decode | 92.8 tok/s | 111.5 tok/s | **+20.2 ± 0.004 %** *(0.1 tok/s resolution)* |
| 8 requests, 128-tok aggregate decode *(speed only)* | 111.3 tok/s | 128.0 tok/s | **+15.0 ± 0.41 %** *(noisy SE > 0.4 %)* |

**(b) Our 51-patch build with the 8-bit `SQ-20-T8-U6` pack (switch on; changes both engine and pack) vs official stock SQ-20:**

| Case | Shipped stock SQ-20 | Tuned T8-U6 (switch on) | Paired gain ± SE |
|---|---:|---:|---:|
| 1 request, 128-tok decode | 40.8 tok/s | **73.9 tok/s** | **+81.1 ± 0.21 %** |
| 1 request, 10k decode | 38.1 tok/s | **67.2 tok/s** | **+76.6 ± 0.71 %** *(noisy SE > 0.4 %)* |
| 1 request, 10k prefill | 831.7 tok/s | **982.4 tok/s** | **+18.1 ± 0.03 %** |
| 2 requests, 128-tok aggregate decode | 64.3 tok/s | **91.6 tok/s** | **+42.6 ± 0.05 %** |
| 4 requests, 128-tok aggregate decode | 92.9 tok/s | **124.6 tok/s** | **+34.2 ± 0.29 %** |
| 8 requests, 128-tok aggregate decode *(speed only)* | 111.5 tok/s | **133.9 tok/s** | **+20.1 ± 1.01 %** *(noisy SE & unsteady)* |

### Plain caveats

- **Parity scope limits:** multi-slot byte checks stopped at 4 slots—**5 to 8 simultaneous requests were not byte-checked** (the 8-request rows above are speed only). **Steps over 8 rows** are outside the patches. A **prompt longer than one chunk (~500 tokens) read beside a decoding request**, or **two prompts read in the same step**, is not covered (in the live 40/40 test, prompts were ≤ 58 tokens). All parity checks were **greedy only** (no temperature-sampled parity check).
- **Synthetic native bench vs long-prompt serving:** every row in the two tables above uses Strata's synthetic prompt IDs (matching generation in the shipped binary is inferred from `v0.2.24` source, not directly verified), not live served traffic. In one secondhand measurement on my local agent setup (an earlier build) with two simultaneous **20,000-token** prompts, serving both at once took 119 s in total vs ~25–40 s for each alone—probably because Strata's multi-request prompt-reading path is slower and does not share prefixes across slots (cause not directly measured). With `v1.5.0`'s scheduling and shared-prefix patches below (excluding Control's `#8524` promotion re-read), two simultaneous 20k-token agents finished in ~27 s in a single shared-prefix check (~18k shared, one run per arm) or ~46–54 s cold.
- **DSpark stays off:** live DSpark drafting is not made exact on this Mac (by reading the code, draft verify trees use their own attention kernel and top-token-only output path; with the switch on, measured 7/20 exact in tree mode and 13/20 in block mode on stock + `#7639` + `U1` + `U2`) and DSpark stays off—it was slower on this Mac anyway.
- **Position-256 boundary:** verify windows crossing position 256 are exact on our build (because our tuned single-row attention uses 16-part split-K at every position), whereas stock Strata + `#7639` still diverges at position 256.
- **Not included in `v1.4.0`:** two later T8-loop candidates (`fable-025` and `astra-044r`) were left out because quiet re-measures did not confirm a gain.
- **Upstream sharing:** we shared our M3 Max `Q8_ROW` / `S6_K` findings and our register-blocked `R4` kernel in two comments on PR `#7639` ([comment 1](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7392555341), [comment 2](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7430828472)).

<details>
<summary>How the 10 parity patches fit together (and why switch-on actually speeds up 2–8 slots)</summary>

In stock `v0.2.24`, six places break 2–8 row parity against one-token steps: BF16 projections and BF16 unembed (fixed by HundredBillion's [PR #7639](https://github.com/Niko1221/Strata/pull/7639), **patch 42**), `Q8_ROW` projections (fixed with four-row register blocking in **patch 51 / `R4`**), the `S6_K` unembed from 5 rows (pointed to as a guess by [Starwaves1](https://github.com/Niko1221/Strata/pull/7639#issuecomment-7369630728), fixed in **patch 43 / `U2`**), the attention crossover (position 64 on Starwaves1's M5, 256 on our M3 Max—avoided on our tuned build by `T1`, left unfixed on stock), and the top-token-only output path used by live drafting (left out by decision). Mixed prefill/decode steps also broke parity across slots and are isolated in **patch 50 / `U7`** so a decoding request runs in its own GPU call. Our tuned build also has five one-row kernels with their own reduction order, so **patches 44–49 (`T1`–`T5` + `T5` guard)** add multi-row (`M = 2..8`) twins for 16-part split-K attention (`T1`, 44), cooperative small projections (`T2`, 45), wide 1,024-thread RMSNorm (`T5`, 46, plus thread-capacity rejection guard 49), per-pair depth mixes (`T3`, 47), and fused controller down projection (`T4`, 48).

Our first naive `Q8_ROW` twin (`U1`) slowed 4-slot decode by −9.6 % (and `U1`/`U2` together measured −13.5 % at 8 slots) because each output row re-read all activation rows. Replacing `U1` with register-blocked `R4` (reusing each activation stripe across four output rows while preserving exact `mv1` per-row lane order) flipped the switch into a **net multi-slot speedup**: on T8-U6 using the same-ID multi-slot `--bench` (sending the same prompt IDs in every slot, not diverse requests), switch on vs off gained **+30.2 %** at 2 slots, **+35.9 %** at 4, and **+14.3 %** at 8. On diverse prompts through `strata serve` (conservatively flagged noisy for network traffic and one nonzero `backupd` sample), switch on vs off gained **+25.6 %** aggregate at 2 slots and **+28.3 %** at 4. Full attribution and correctness tables are in [docs/results.md](docs/results.md#batch-invariant-parity-switch-v140-strata-v0224).

</details>
---

## Two or more requests through `strata serve` (`v1.5.0`)

*Which build was measured:* all `v1.5.0` timings and checks in this section ran on development builds from the same branch on our internal 53-patch base (which differs from the published 56-patch series only by two unpublished `Q8_ROW` kernel candidates); the final tested build has the exact same serve and backend source as patches `0052`–`0056`. The published 56-patch binary (tree `6307f46b45…`) built cleanly and passed its 7 CPU tests; on 2026-12-08 it also passed a GPU correctness-only check (under normal use, not quiet; no timing was taken on that binary): native prefix-share exactness accepted, short-read agent turn accepted, and decode-priority answers accepted (`k = 36` matched `k = 0` on 10/10, and capped matched `k = 0` on 10/10 with the cap exercised).

On our internal `v1.4.0`-era parity build, running two simultaneous ~20,000-token prompts through `strata serve` with `--parallel 2` took **109–122 s** for both to finish (versus 23–24 s for one alone, ~45 s one after the other; non-quiet daytime block, 2 runs per case, with an 11 s spread between the two M1 runs: 109.3 vs 120.8 s). That happened for two reasons:
1. **Two-slot prompt steps drop out of single-slot prefill fast paths:** with the default 512-row chunk and two slots reading together, Strata splits the step evenly (256 rows each) into slower multi-slot kernels.
2. **Solo-promotion re-read bug (stock Control):** on a fresh server, if a second request arrives while the first is reading on the solo path, Strata Control's promotion logic picks the empty slot with `0` tokens reused and **re-reads the entire first prompt from scratch** (pushing totals to 147–148 s on our build without `MIN_SLOT`, and 138 / 149 s in two reproductions on unmodified stock Strata `v0.2.24`, reported as [issue #8524](https://github.com/Niko1221/Strata/issues/8524)).

### One prompt per step (`STRATA_INK_PREFILL_MIN_SLOT=512`), first token vs completion, and the cap sweep

`althere-am` reported this two-request Metal prefill slowdown and asked for these remedies first in [issue #7584](https://github.com/Niko1221/Strata/issues/7584) (2026-11-30): read prompts one slot at a time, decode between prefill chunks, and yield to a much shorter prompt. Upstream already has `STRATA_INK_PREFILL_MIN_SLOT`. A few hours before [our comment on `#7584`](https://github.com/Niko1221/Strata/issues/7584#issuecomment-7467435681) (which added our M3 Max measurements on our tuned build), `althere-am` independently found from `ink_serve.h` and measured on stock `v0.2.28` that **`128` changes nothing** for two prompts at the default 512-row chunk (each already gets 256 rows, so `256 < 128` never triggers; not run here) and that **`STRATA_INK_PREFILL_MIN_SLOT=512`** cut two 30k prompts' first answer on stock `v0.2.28` from 469 s to 135 s. On our tuned build, pairing `STRATA_INK_PREFILL_MIN_SLOT=512` with `STRATA_INK_M_INVARIANT=1` (so patch 50 / `U7` gives the second prompt single-slot calls beside the first request's decode) dropped two 20k prompts with short answers from **109–122 s to 46–52 s on run 2** (one run on `T8-U6`, one on `SQ-20`; without the parity switch, run 2 finished at 72–78 s). **Run 1 took 64–74 s** (`64.5–73.9 s` on `T8-U6`, `66.1–73.0 s` on `SQ-20`) because Control's `#8524` promotion re-read struck on the fresh server. Below, the cap sweep also uses run 2, every `strata serve` block after it used a held-slot warm-up and contamination gate to reject runs with a re-read, and native runs have no Control—so the times below are without `#8524`.

Even without a re-read, `MIN_SLOT=512` fixed **first token** (~24–25 s), not **completion**: while the second prompt reads, the first request gets only one token per ~0.62 s read step (**~1.6 tok/s**), so a 384-token answer didn't finish until **58.5 s** (run 2). Trying upstream's `STRATA_INK_PREFILL_CAP` (`256`, `128`, `64` rows/step while decoding) was a **negative result**—it slowed *every* completion (384-token first completion went from **58.5 s** uncapped to **72.4 / 77.2 / 90.4 s** on run 2, and the second read grew from **24.4 s** to **62.8 s**). Fitting those four single run-2 points gives a **fixed cost of about 110–140 ms per prompt call** (residuals −40 to +18 ms; probably the pass over the weights), so shrinking prompt chunks pays that overhead far more often.

### Bounded decode priority (`STRATA_INK_DECODE_PRIORITY=36`, `STRATA_INK_DECODE_PRIORITY_MAX=512`)

Instead of shrinking prompt chunks, **patch 52** implements the second remedy asked for in `#7584` on Inkling Metal: interleaving up to `k = 36` fast decode-only steps per full 511-row read chunk, capped at `M = 512` overlap tokens per decoder so a long thinking reply cannot starve a waiting prompt (`STRATA_INK_PREFILL_CAP` must stay unset). Quiet interleaved comparison (2026-12-07, 18 pairs across 6 alternating server starts, gated to exclude `#8524` re-reads, two ~20k prompts sent together, `T8-U6`, switch on, `MIN_SLOT=512`, `parallel: 2`, greedy, thinking off; mean of 2 runs, seconds from send, as *first completion / second first token / last completion*):

| Answer length | `k = 0` (s) | `k = 36` uncapped (s) | `k = 36, M = 512` (s) | `k = 36, M = 512` vs `k = 0` |
|---:|---|---|---|---|
| 128 tokens | 50.6 / 48.0 / 51.4 | 30.6 / 54.2 / 56.6 | **29.1 / 51.8 / 54.0** | First **−21.5 s**; second first token +3.8 s; last +2.6 s |
| 384 tokens | 62.0 / 50.1 / 62.8 | 39.9 / 59.0 / 66.3 | **38.3 / 56.8 / 63.7** | First **−23.7 s**; second first token +6.7 s; last +0.9 s |
| 1,500 tokens | 93.3 / 48.4 / 94.0 | 80.3 / 79.7 / 107.7 | **91.7 / 59.9 / 101.4** | First −1.6 s; second first token +11.5 s (vs +31.3 s uncapped); last +7.4 s |

In admission-sequenced answer checks (5 pairs of 3k–6k prompts, greedy), `k = 36` and capped `M = 8` matched `k = 0` on **10 of 10** answers, and `k = 0` matched our prior internal parity binary byte for byte on **20 of 20**.

### Short-read priority for tool follow-ups (`STRATA_INK_SHORT_READ=512`)

Implementing the third remedy asked for in `#7584`, **patch 53** lets a waiting short tool-result follow-up (≤ 512 unread tokens after prefix reuse) read ahead of a waiting long prompt (up to 4 consecutive short reads before servicing the long reader). In a 4-start ABBA check (gated to exclude `#8524` re-reads; 68 new tokens on 20,105 reused tokens while a second agent read ~20k), the follow-up's wait to first token dropped from **22.0–23.4 s down to 0.73–0.74 s** (completing at **25.8–25.9 s** vs **46.8–49.7 s**), with the other agent's first token unchanged within noise (46.3–46.7 s vs 45.2–47.9 s) and 4/4 follow-up answers matching solo.

### Shared-prefix caching between slots (`STRATA_INKLING_SHARED_PREFIX=1`)

When two agents share a long system prompt, **patches 54–55** add Metal pinned prompt checkpoints and GPU-side K/V + recurrent-state copying between slots (~0.8 GB in **19–30 ms**):
- **Native exactness check:** **33 of 33** checks passed; every logit hash row matched a cold read **64 of 64** across admission copy, late copy at the first read step, slot reuse, and unclean-source rejection (a prompt read beside a decoder in 511-row chunks is never copied as a shared source). Copy + tail read took **2.86–2.97 s** vs **22.4 s** cold (**7.6–7.8× faster**).
- **Real two-agent prompt check (one run per arm; counts and timings only—no answer text was compared with cold in this run, so exactness rests on the native 64/64 hash check above; ~20k tokens per request, ~18k shared; gated to exclude `#8524`):** two requests were sent together. With **`STRATA_INKLING_SHARED_PREFIX=1` set on the `strata serve` process itself** (important: Control reads it from its own environment, *not* from the JSON config's `"env"` block, which goes only to the engine), the second agent got a clean late GPU copy (~18k shared tokens in 29.9 ms), cutting its first token from **45.8 s down to 26.1 s** and completing both agents by **27.1 s** (vs 46.6 s in the earlier failed attempt where `STRATA_INKLING_SHARED_PREFIX=1` was only in the JSON config and never reached Control; the first agent's short follow-up waited 2.0 s).

### Long-context headline at 20k and 40k tokens (engine + pack, synthetic prompts)

Measured 2026-12-07 on the same M3 Max: official shipped `strata-inkling` `0.1.72` with `SQ-20` vs our internal development build of these kernels (`STRATA_INK_M_INVARIANT=1`) with `SQ-20-T8-U6` (**engine + pack, synthetic prompts**; 1 request, native `--bench`, 10 alternating pairs after a 665 s soak). **Whole-run noise flag:** external network traffic rose 11.7–58.2 MB during every counted pair (treat every row as a measured estimate, not a clean precision benchmark; no case was unsteady, ratio half-shifts ≤ 1.3 %):

| Case (1 request, engine + pack, synthetic prompts) | Shipped stock SQ-20 | Tuned T8-U6 (switch on) | Paired gain ± SE |
|---|---:|---:|---:|
| 20,000-token prompt: decode | 35.39 tok/s | **57.25 tok/s** | **+61.8 ± 1.0 %** |
| 20,000-token prompt: prefill | 716.63 tok/s | **875.95 tok/s** | **+22.5 ± 2.4 %** |
| 40,000-token prompt: decode | 30.94 tok/s | **50.65 tok/s** | **+63.7 ± 1.3 %** |
| 40,000-token prompt: prefill | 670.97 tok/s | **815.28 tok/s** | **+21.5 ± 0.8 %** |

### Plain caveats for `v1.5.0`

- **Control bug stays upstream and was excluded from serve timings:** the solo-promotion re-read ([issue #8524](https://github.com/Niko1221/Strata/issues/8524)) is in Strata Control, which our engine patches do not modify. The cap sweep uses run 2, every `strata serve` block after it used warm-up + gating to exclude it (native runs have no Control); in real use, whenever it strikes it adds about one full prompt read (~22–25 s at 20k; frequency not measured).
- **Test scope and memory cost:** multi-request scheduling checks ran at `--parallel 2`, `T8-U6`, greedy decoding, and thinking off. Not tested: `--parallel ≥ 3`, thinking on, temperature 1.0, `SQ-20` with decode priority on, conversations reusing a held slot under decode priority, images (no pins), prompts sharing less than ~18k (smaller pin or none), or a first agent whose own read ran beside a decoder (unclean checkpoint, never copied). Shared-prefix checkpoints add ~244 MiB of memory per slot (computed). The 1,500-token `k = 0` row had ±5 s scatter between its two runs.
- **Second-read chunk width:** when a second prompt reads beside a decoding request, it reads in 511-row chunks instead of 512 solo, so its greedy wording can differ from solo (same at `k = 0` and `k = 36`); first-read prompts and short tool follow-ups matched solo.
- **Short-read scope:** `STRATA_INK_SHORT_READ` reorders only a short-vs-long prompt contest (when no long reader remains, decode priority still runs its bounded steps before a lone short read—about 1.3 s extra wait in the two-agent shared-prefix check).
- **Base version:** the `v1.5.0` series above targets Strata `v0.2.24`; for Strata `v0.2.29`, use `patches/strata-0.2.29/` below.
- **6-bit trunk negative result (not shipped):** we also probed encoding 120 non-`Wo` attention matrices in `S6_K` (`SQ-20-T6xWo-U6`, ~216.5 MB/token smaller than `T8-U6`) in a 10-pair daytime non-quiet run (network traffic in 9 of 10 counted pairs + one Time Machine `backupd` sample): short decode gained **+2.53 ± 0.06 %** (73.66 → 75.52 tok/s) and 10k decode **+2.17 ± 0.09 %** (67.38 → 68.84 tok/s), both below our pre-set **+3.00 %** promotion floor, so we stopped before quality runs and did not ship a 6-bit pack.

<details>
<summary>Cap sweep numbers, recommended multi-agent config, and full details</summary>

**Prefill cap sweep** (`T8-U6`, switch on, `MIN_SLOT=512`, two ~20k prompts, 384-token answers, run 2): no cap (511 rows) first/last completion **58.5 / 59.2 s** (second read 24.4 s, decoder 1.61 tok/s); cap 256 **72.4 / 74.1 s** (34.3 s, 2.28 tok/s); cap 128 **77.2 / 80.2 s** (42.7 s, 3.66 tok/s); cap 64 **90.4 / 96.4 s** (62.8 s, 5.00 tok/s).

**Recommended multi-agent `strata serve` settings (`v0.2.24` 56-patch build, `--parallel 2`, `--draft off`):** put the engine knobs in the JSON config's `"env"` block (`STRATA_INK_M_INVARIANT=1`, `STRATA_INK_PREFILL_MIN_SLOT=512`, `STRATA_INK_DECODE_PRIORITY=36`, `STRATA_INK_DECODE_PRIORITY_MAX=512`, `STRATA_INK_SHORT_READ=512`, with `STRATA_INK_PREFILL_CAP` unset) and start `strata serve` with `STRATA_INKLING_SHARED_PREFIX=1` in its own shell environment.

Full tables for every run above (including the 6-bit trunk probe and upstream `#8524` / `#7584` reports) are in [docs/results.md](docs/results.md#multi-request-serving-long-context-headline-and-6-bit-trunk-probe-v150-strata-v0224).

</details>

---

## Port to Strata `v0.2.29` (`v1.6.0`)

[`patches/strata-0.2.29/`](patches/strata-0.2.29/README.md) ports all 56 patches onto unmodified **Strata `v0.2.29`** (tag `v0.2.29`, commit `3f72fa28…`, engine `strata-inkling` `0.1.77`) and is now the **recommended base** (`patches/strata-0.2.24/` and `patches/strata-0.2.21/` stay available and unchanged). Applying `0001`–`0056` with `git am` onto `v0.2.29` reproduces tree `51abbef0…`, and two independent builds of that patched tree gave the exact same `0.1.77` binary (`sha256` `e8632c6f…`; our own patched build, not Strata's shipped engine).

- **What changed on `v0.2.29`:** upstream's Inkling Metal kernel directory is unchanged from `v0.2.24`, while `ink_serve.h` added its own parked-RAM/disk prefix machinery (upstream `#7620`, CUDA backend only). Patches `0054`–`0055` add our Metal cross-slot copy alongside it: when enabled, the longest usable matching prefix wins (ties prefer same slot → clean GPU copy → parked RAM → disk; pinned copies exclude picture rows).
- **New env requirement for shared-prefix caching on `v0.2.29`:** to turn on `v1.5`-style shared-prefix caching on this base, you now need **`STRATA_INK_PREFIX_COPY=1`** in the engine `"env"` block (off by default, so that without it prompt reuse works as in stock `v0.2.29`, by code review and CPU tests; output is not bit-identical to stock because patches 1–41 reorder arithmetic and pass an accuracy gate instead) **as well as** **`STRATA_INKLING_SHARED_PREFIX=1`** in Control's own process environment (details in [patches/strata-0.2.29/README.md](patches/strata-0.2.29/README.md)).
- **Speed on `v0.2.29` (2026-12-11, native synthetic `--bench`, 10 alternating AB/BA pairs per run):** all runs compare our patched `v0.2.29` binary (`e8632c6f…`, `STRATA_INK_M_INVARIANT=1`) against our **pristine source-built** Strata `v0.2.29` (`0.1.77`, switch off) with stock `SQ-20` (`v0.2.21`/`v0.2.22` file). *(Baseline note: `v1.4.0`'s headline baseline was the installed official Strata `0.1.72` binary, while these `v0.2.29` numbers compare against our pristine source build of `v0.2.29`; each gain is against its own stock.)* Measured on an otherwise idle Mac, all three runs were flagged noisy by our strict >1 MB outside-network rule—even in the 22:29–23:25 UTC runs with all our agents on hold (up to 37.7 MB in a counted pair of the engine+pack run and 43.6 MB in the kernels repeat; most likely scheduled background jobs on this Mac (a regular ~3–6 MB upload every 5 minutes and a 37–43 MB download about every 30 minutes, matching no benchmark activity); not yet confirmed). Every case except 8 requests at once in the 22:49 UTC repeat passed its own precision checks (SE 0.02–0.23 %, stable halves). Full tables in [docs/results.md](docs/results.md#the-patch-series-for-strata-v0229-v160):
  - **Engine + pack headline (`SQ-20-T8-U6` vs pristine `v0.2.29` `SQ-20`, 22:29–22:49 UTC, 10 pairs):** short decode `40.86 → 73.90 tok/s` (**+80.9 ± 0.23 %**); 10k decode `38.08 → 67.59 tok/s` (**+77.5 ± 0.10 %**); 10k prefill `831.9 → 982.3 tok/s` (**+18.1 ± 0.03 %**).
  - **Kernels/engine only, same `SQ-20` pack (two 10-pair runs, 08:27–09:02 UTC / 22:49–23:25 UTC; 2/4/8-request rows include the parity switch's own effect; 8 requests speed only):** short decode **+35.7 % / +35.9 %**; 10k decode **+36.3 % / +36.4 %**; 10k prefill **+18.0 % / +18.0 %**; 2 requests at once **+20.9 % / +21.0 %**; 4 requests at once **+20.2 % / +20.3 %**; 8 requests at once **+17.3 % / +15.4 %** *(22:49 UTC 8 requests at once **unstable**: failed its own SE/CV/halves checks)*.

### What was and was not checked on `v0.2.29`

- **Checked:** clean `git am` tree reproduction (`51abbef0…`) and byte-identical independent rebuild (`e8632c6f…`); CPU tests (CTest 10/10, upstream prefix 52/52 off and on, expanded copy 54/54, Metal static checks 18/18, both standalone unit tests); three 10-pair native speed runs above (engine+pack `T8-U6` headline + two same-`SQ-20` kernels runs).
- **GPU correctness check of the published `v0.2.29` binary** (our build, `sha256` `e8632c6f…`, 2026-12-11, normal use, not timed):
  - **Frozen windows:** identical to our `v0.2.24` publication build in all 6 sampled cells (16 records each), with the switch off and on; the switch-on output equals one-token decoding.
  - **Slots:** 7 of 7 identical on both the `SQ-20` and `T8-U6` packs (instrumented build).
  - **Long-context rings (`T8-U6`):** 20k (633 rows) and 32k (1,008 rows) pass on the release binary.
  - **Prefix sharing (`STRATA_INK_PREFIX_COPY=1`, `T8-U6`):** 5 × 64 row hashes identical to cold reads; two clean cross-slot copies of 17,920 tokens.
  - **Agent-turn short-read and decode-priority answers (`T8-U6`):** accepted (decode priority `k = 36` matched `k = 0` on 10 of 10).
  - Not bit-identical to stock Strata `v0.2.29`: patches 1–41 reorder arithmetic and pass an accuracy gate instead (the strict comparison with stock is recorded for information); the accuracy gate against stock and GPQA/IFEval quality slice carry over from our `v0.2.24` series by this sampled equality and were not re-run. Three first attempts were stopped by our own test tooling, not by the build (a start-up guard refused one before any GPU job ran, one compared against the wrong baseline—stock instead of our `v0.2.24` release—and one parser didn't know a new log line); all three were fixed, reviewed, and recorded in our notes, and the saved prefix-sharing run was re-judged offline.
- **Not re-run on `v0.2.29`:** the accuracy gate against stock (per-visit check, prefill identity) and the GPQA/IFEval quality slice (carried over from our `v0.2.24` series by sampled equality, not re-run); 20k/40k long-context timings and multi-slot `T8-U6` timings; the `v1.5` serving timings; cross-slot copy with pictures or parked states on a real GPU backend (CPU mock only); the newer `SQv2-20` pack file; `apply.sh` end to end; and DSpark, FP8 K/V, and M5 Max (full list in [patches/strata-0.2.29/README.md](patches/strata-0.2.29/README.md#what-was-not-checked-on-v0229)).

---

## Why I tried this

On November 24, 2026, [Tim Kellogg posted on Bluesky](https://bsky.app/profile/timkellogg.me/post/3n332xc4z2c2s) that he put GPT-6.2 Astra (he calls it "mathstra") in a loop to optimize Inkling's Metal kernels on an M5 Pro (48 GB), lifting decode—generating one token at a time—from ~35 to ~80 tok/s (poetry: 48.9 to 57.5 tok/s between releases 26 and 27 of his build). One catch matters when comparing numbers: Tim ran with speculative decoding turned on, so one read of the model's weights emits several tokens whenever the draft model guesses right, letting predictable text beat single-token limits on an M5 Pro's 307 GB/s bus (Apple's spec).

I wanted to see what an AI loop could win *without* speculation, gated by strict correctness checks. Before writing any code, a read-only audit of Strata v0.2.21 estimated 5.5 to 6.9 GB of weight reads per token—an estimated short-context ceiling around 57 to 72 tok/s on an M3 Max's 400 GB/s bus (Apple's spec). Stock Strata sat at 40.80 tok/s, leaving real room in the GPU code.

---

## How the loop works

The workflow borrows the pattern—not the code—from Andrej Karpathy's [`autoresearch`](https://github.com/karpathy/autoresearch): a written rulebook (`program.md`), one benchmark, and a mechanical keep-or-revert loop inside Prime Agent (Prime Intellect). Different AI models handled separate roles—mapping kernels, building the harness, researching outside engines, writing queued patches without touching the GPU, and helping draft these docs (see [CREDITS.md](CREDITS.md) for the model-by-model list).

One Python runner owns the MacBook's GPU so nothing competes on the memory bus. For every queued patch, it builds onto Strata v0.2.21 in an isolated workspace, runs the correctness gate against unmodified stock, and then runs a **paired benchmark**—alternating the current head and the candidate back-to-back (5 measured pairs per case, plus 1 discarded warm-up pair after our noise audit) so laptop heat and background load hit both equally. Under `program.md` v0.5, a patch is kept only if at least one case (short decode, 10k decode, or 10k prefill) gains more than **0.3 %** and more than **3 standard errors** (our unit of timing noise), with no regression over **1 %** and **3 standard errors** elsewhere.

Midway through the run, we also ran parallel read-only research passes across public Metal engines (`llama.cpp`, `MLX`, `inky`, `oMLX`, `lithos-metal`, `candle`, `tinygrad`) to feed fresh ideas into the loop—taking **ideas only**, never copying GPL code. Full details on how we measure speed, handle noise, and verify math live in [docs/measurement.md](docs/measurement.md).

<details>
<summary>Runner pipeline, allowed files, and cycle timings</summary>

1. **Patch intake:** Rejects any diff touching files outside the allowlist (`engine/src/inkling2/metal/` shaders/host files, plus `engine/metal/src/mtl_rt.{mm,h}` once host submission was opened on 2026-11-26). No edits to samplers, weights, precision, or timing hooks.
2. **Syntax & build:** Standalone Metal syntax check (`msl_check`, ~1 s) + incremental CMake build (6.5–8.3 s, budget 2 min).
3. **Correctness gate vs unmodified stock:** Determinism (every decode dump run twice, byte-identical), byte-identical prefill lock, and for non-bit-exact decode patches a per-visit state-injection check (1,140 positions) plus a 9,744..9,999 long-context window check with start-state hashing (~5.3–6.5 min, budget 10 min).
4. **Paired alternating benchmark:** 1 warm-up pair + 5 measured pairs across short decode, 10k decode, and 10k prefill (~9.3–11 min, budget 20 min). Noisy reverts (`SE > 0.40 %` or base `CV > 1.0 %`) route to a revisit list instead of being silently dropped.

Total cycle for a passing candidate: ~15–17 minutes (~4 candidates/hour).

</details>

---

## What we tried, by idea

Rather than a chronological diary, the 133 candidate runs (36 kept, 97 reverted/revisited/held) are grouped below into **seven idea families**, ordered by logical dependency and increasing complexity. Failed attempts sit right alongside wins—they show where the M3 Max is already at its limit.

> **Important:** Every patch below was timed against the build it was added to, **not** against stock. Per-patch percentages do **not** add up. For the full 36-patch table with exact commit hashes, bases, and bit-exactness, see [docs/results.md](docs/results.md).

### 1. Router and expert selection

**The idea:** Inkling 2 Mini is a **Mixture-of-Experts (MoE)** model: at every layer visit, a router picks the top 8 of 128 expert sub-networks. Both single-token decode and multi-token prefill were running slow serial scans across all 128 experts.

**What worked (4 kept):** On decode, parallelising top-8 selection across one **SIMD group** (32 GPU lanes working in lockstep) immediately won **+1.83 %** short / **+1.56 %** 10k (`astra-003`, bit-exact vs stock). Later, folding that tiny router selection directly into the start of the MoE gate/up kernel eliminated 44 **barrier groups** (points where the GPU waits for one step to finish before starting the next) per token for another **+0.89 %** short / **+1.39 %** 10k (`fable-012`). On prefill, parallelising routing counts into a 128-bin threadgroup histogram (`astra-034`, **+1.68 %** prefill) and replacing a 4,096-iteration serial scatter with a single-pass cooperative atomic scatter (`neon-012`, **+1.81 %** prefill) sped up planning without changing a single bit.

**What failed and why:** Supplying direct dispatch grids from the host while keeping the router barrier (`astra-002`) was flat—removing the *barrier group*, not just the indirect grid, is what mattered. Folding RMS normalisation into the router matrix multiply (`fable-014`) was also flat.

<details>
<summary>Kept patches and failed attempts in router & selection</summary>

- **Kept:** `astra-003` (+1.83 ± 0.23 % short, +1.56 ± 0.45 % 10k vs stock `490454ad8`, bit-exact); `fable-012` (+0.89 ± 0.24 % short, +1.39 ± 0.39 % 10k vs `00c3655d7`, exact vs base); `astra-034` (+1.68 ± 0.25 % prefill vs `585b3fe3b`, bit-exact); `neon-012` (+1.81 ± 0.46 % prefill vs `d88ef1cd0`; quiet 10-pair re-check +1.71 ± 0.64 %, pooled +1.78 ± 0.37 %, bit-exact).
- **Reverted:** `astra-002` / `-rv` (direct grids without removing plan barrier: −0.22 % quiet), `astra-033` (SIMD multirow router: +0.07 % prefill), `astra-037` (extra-launch scatter: noisy, superseded by `neon-012`), `fable-014` (router norm fusion: flat).

</details>

### 2. Dense projections and lossless weight storage

**The idea:** Dense BF16 trunk projections read ~2.6 GB/token and small 32-bit float (F32) router/controller matrices launched too few GPU **threadgroups** (blocks of cooperating threads) to keep all 40 M3 Max cores busy. Meanwhile, an idea from `inky` (credited, no code copied) prompted a byte-level check of the SQ-20 pack: all 37.7 million F32 linear-matrix values are **already exact BF16 numbers** with zero rounding loss, meaning they can be stored at half the size at load time.

**What worked (4 kept):** Giving each BF16 trunk output row its own SIMD group instead of packing four per group multiplied active SIMD groups 4× (`astra-012`, **+0.93 %** short / **+0.85 %** 10k). Putting four cooperating SIMD groups on each small F32 router/controller row won **+2.51 %** short / **+2.88 %** 10k (`astra-013r`). Building on that cooperative layout, packing the provably exact F32 matrices as lossless BF16 views at load time (~74.6 MB extra RAM) won another **+1.13 %** short / **+1.20 %** 10k (`astra-020`). On prefill, switching narrow (`N ≤ 64`) controller matrix multiplies from 64×64 to Strata's existing 16×64 tile raised concurrency from 8 to 32 threadgroups on 40 cores (`neon-003`, **+0.53 %** prefill).

**What failed and why:** The first lossless BF16 attempt (`astra-016`) dropped `013r`'s 4-SIMD-group cooperation and ran **−1.05 % / −1.62 % slower**—a great lesson that cutting memory bytes in half still loses if you give up thread parallelism! Grouping five BF16 projections into one grid (`astra-006`, −0.56 %) hurt concurrency, and every further trunk/vocab/prefill-GEMM tile tweak (`astra-022`, `024r`, `031`, `neon-007`, `013`, `022`, `026`, `040`, `055`) was flat or slower because dense trunk projections were already streaming near ~378 GB/s (unembed ~397 GB/s).

<details>
<summary>Kept patches and failed attempts in dense projections & lossless storage</summary>

- **Kept:** `astra-012` (+0.93 ± 0.11 % short, +0.85 ± 0.11 % 10k vs `a7e38156b`, exact vs base); `astra-013r` (+2.51 ± 0.08 % short, +2.88 ± 0.20 % 10k vs `428bf16d0`, reorders FP32); `astra-020` (+1.13 ± 0.06 % short, +1.20 ± 0.12 % 10k vs `c0647d29c`, exact vs base; makes `013r`'s F32 kernel unreachable on this pack while preserving its cooperative schedule); `neon-003` (+0.53 ± 0.06 % prefill vs `f88008bbb`, bit-exact).
- **Reverted:** `astra-016` (−1.05 / −1.62 %, lacked cooperation), `astra-001` (+0.71 % under old 0.75 % floor, superseded by `012`), `astra-006` (−0.56 %), `astra-022`/`024r`/`031` (flat to −0.69 %), `fable-008` (overlap gate with split-K: flat +0.06 % in full bench), `neon-007`/`013`/`019`/`022`/`026`/`040`/`041`/`051`/`055` (flat to −1.18 % prefill).

</details>

### 3. Attention at short and long context

**The idea:** During single-token decode, Strata launched only 24 threadgroups for short-context attention (leaving M3 Max cores idle) and split long-context **KV cache** (stored history of earlier tokens) scans into 8 parts. In prefill, relative-position attention repeated constant far-distance bias math and boundary checks on every interior block.

**What worked (7 kept):** On decode, enabling 8-way **split-K attention** (splitting the KV scan across parallel threadgroups) even below position 256 won **+3.98 %** at short context (`astra-008`). Doubling split-K partitions from 8 to 16 (`astra-011r`) won **+4.70 %** at 10k context in a quiet 10-pair re-measure (flat at short context once browser noise was removed). Parallelising the 16-part merge with SIMD shuffles (`astra-026`, **+0.39 %** 10k) and keeping relative-query coordinates in registers instead of shared memory (`astra-029`, **+0.67 %** 10k) trimmed the remaining decode attention overhead. On prefill, precomputing constant far relative-position biases (`neon-004`, **+0.77 %**), doubling the global query tile to 64×64 (`neon-014`, **+0.43 %**), and adding a branchless interior fast path for local sliding-window blocks (`neon-043`, **+0.61 %**) all passed bit-exact.

**What failed and why:** Testing 8 splits at short context (`fable-019`, −0.28 %), 32 splits (`neon-010`, −0.90 % 10k), and 64 splits (`astra-019`, −0.89 % 10k) nailed down **16 splits** as the M3 Max sweet spot across both short and 10k context. Doubling split-K threadgroups to 256 threads (`neon-020`, −1.83 % 10k) and packing 3 GQA query heads per local prefill tile (`neon-021`, −1.81 % prefill) hurt register pressure. `neon-005` (4-key block softmax) was the **only candidate held** by our prefill lock (`held-prefill-changed`), because split-K also runs on multi-row chunks (and it ran −0.33 % slower anyway). Three tiny clean prefill wins (`neon-032`/`037`/`047`, +0.17 to +0.25 %) failed to clear noise even when bundled (`+0.13 ± 0.23 %`).

<details>
<summary>Kept patches and failed attempts in attention</summary>

- **Kept (decode):** `astra-008` (+3.98 ± 0.24 % short vs `66db4888b`, reorders FP32); `astra-011r` (+3.87 ± 0.59 % 10k in noisy morning batch vs `01300bb82`; quiet 10-pair re-measure +0.09 ± 0.28 % short, +4.70 ± 0.09 % 10k, reorders FP32); `astra-026` (+0.39 ± 0.12 % 10k vs `cb862e415`, reorders FP32); `astra-029` (+0.67 ± 0.04 % 10k vs `1557303c1`, exact vs base).
- **Kept (prefill, all bit-exact):** `neon-004` (+0.77 ± 0.03 % vs `c319a335b`); `neon-014` (+0.43 ± 0.07 % vs `88de6443a`); `neon-043` (+0.61 ± 0.08 % vs `649e7b143`).
- **Not kept:** `astra-019` (−0.89 % 10k), `neon-010` (−0.90 % 10k), `fable-019` (−0.28 % short), `neon-020` (−1.83 % 10k), `neon-021` (−1.81 % prefill), `neon-005` (`held-prefill-changed`, −0.33 %), `astra-015`/`neon-015`/`fable-018`/`astra-038`/`neon-008`/`025`/`042`/`048` (flat to −0.60 %), and `neon-bundle-032-037-047` (+0.13 ± 0.23 % noisy, closed).

</details>

### 4. Depth mixing (AttnRes) and wide single-group kernels

**The idea:** Inkling's Attention-Residual (**AttnRes**) depth-mixing and **RMSNorm** (layer rescaling) kernels ran ~100–120 times per token on a single 256-thread group sitting alone on the serial critical path. Because the GPU waited on one group at a time, cutting their per-thread loops and removing serial barriers paid off enormously.

**What worked (6 kept):** Splitting single-row AttnRes mixing into one threadgroup per `(state, query)` pair (`astra-023`) delivered **+4.59 %** short / **+3.78 %** 10k—the **single biggest decode speedup** of the whole project. Building directly on `023`, moving saved-state scoring one barrier group earlier so it overlapped with the previous heavy kernel (`fable-002`) removed ~136 serial barrier groups per token for another **+2.72 %** short / **+2.37 %** 10k. Next, widening single-row RMSNorm from 256 to 1,024 threads—3 elements/thread instead of 9 (`fable-005`, **+0.82 %** short / **+1.08 %** 10k)—proved the pattern worked, unlocking the much bigger 1,024-thread depth-mix apply kernel (`fable-006`, **+2.34 %** short / **+1.98 %** 10k). Replacing 32-step serial partial loops in both 1,024-thread kernels with a single `simd_sum` added **+0.97 %** short (`fable-010`). On prefill, inverting the multi-row AttnRes loops so each state vector is read once across all queries slashed barriers from up to 88 down to 2–3 (`neon-016`, **+0.71 %** prefill).

**What failed and why:** An early attempt to parallelise depth-mix inside a single group without adding grid parallelism (`astra-009`, −0.46 %) lost; adding real grid parallelism in `astra-023` unlocked the +4.6 % gain. Testing `simd_sum` partials on RMSNorm alone before `fable-006` existed (`fable-007`, +0.66 % at 2.8 SE) fell just short until combined across both wide kernels in `fable-010`.

<details>
<summary>Kept patches and failed attempts in depth mixing & wide kernels</summary>

- **Kept:** `astra-023` (+4.59 ± 0.24 % short, +3.78 ± 0.04 % 10k vs `d2e1d988a`, exact vs base); `fable-002` (+2.72 ± 0.05 % short, +2.37 ± 0.11 % 10k vs `a7959dd87`, exact vs base); `fable-005` (+0.82 ± 0.07 % short, +1.08 ± 0.17 % 10k vs `5883e4b92`, reorders FP32); `fable-006` (+2.34 ± 0.48 % short, +1.98 ± 0.13 % 10k vs `c7aa47b6f`, reorders FP32); `fable-010` (+0.97 ± 0.08 % short, +0.57 ± 0.17 % 10k vs `a2cd773ca`, reorders FP32); `neon-016` (+0.71 ± 0.15 % prefill vs `eeb9f8724`, bit-exact).
- **Reverted:** `astra-009` (−0.46 %), `astra-017` (batch cross-pass messages before `023`: noisy +0.94 ± 0.74 %, superseded), `fable-007` (+0.66 ± 0.24 % 10k, 2.8 SE, succeeded as `fable-010`).

</details>

### 5. Kernel fusion: removing barrier groups and intermediate memory traffic

**The idea:** Every serial barrier group on the M3 Max costs ~5–7 µs even when the math is tiny. Merging back-to-back kernels removes both the wait and round-tripping intermediate arrays through memory.

**What worked (8 kept):** On decode, we fused all three projection/convolution chains plus loop-controller staging—cutting total barrier groups per token from ~925 down to 651:
- K/V short convolutions + normalisation + KV-cache writes (`astra-005r2`, **+0.97 %** short / **+0.82 %** 10k; 48 barrier groups removed).
- SF4 MoE down-projection + 8-expert weighted sum + post-convolution (`astra-018`, **+1.09 %** short / **+1.02 %** 10k; 44 groups removed).
- Attention output projection (`wo`) + ShortConv + residual add/block save (`fable-003`, **+0.56 %** short / **+0.78 %** 10k; 48 groups removed).
- Loop-controller concat/RMS + rank-64 down projection (`fable-004`, **+0.76 %** short / **+1.61 %** 10k; 48 groups removed), followed by passing the inverse-RMS scalar from mix-apply so controller-down stopped recomputing it (`fable-011`, **+0.36 %** 10k).

On prefill, three bit-exact fusions cut gigabytes of intermediate memory traffic per chunk: controller concat+RMS straight to FP16 (`neon-028`, **+0.70 %**), Q/R/sinks/gate split + clip + attention prep (`neon-030`, **+0.67 %**), and 4-tap ShortConv + residual add/save (`neon-031`, **+0.57 %**).

**What failed and why:** Trying to fuse K/V conv + Q/R clip *into* split-K attention (`fable-013`, **−1.98 %** 10k) bloated the hot attention kernel and hurt. Splitting controller norms without removing a barrier (`astra-027`) was flat, and fusing the rare MX8 down-post path (`astra-035`, only 4 visits/token) was too small to register.

<details>
<summary>Kept patches and failed attempts in kernel fusion</summary>

- **Kept (decode):** `astra-005r2` (+0.97 ± 0.07 % short, +0.82 ± 0.11 % 10k vs `fddb1fee7`, exact vs base); `astra-018` (+1.09 ± 0.98 % short, +1.02 ± 0.24 % 10k vs `cb6933f11`, exact vs base); `fable-003` (+0.56 ± 0.08 % short, +0.78 ± 0.10 % 10k vs `797ad0453`, exact vs base); `fable-004` (+0.76 ± 0.05 % short, +1.61 ± 0.21 % 10k vs `a26f93f55`, exact vs base); `fable-011` (+0.36 ± 0.08 % 10k vs `91c2c8460`, reorders FP32).
- **Kept (prefill, all bit-exact):** `neon-028` (+0.70 ± 0.09 % vs `27aa89870`); `neon-030` (+0.67 ± 0.01 % vs `08d4e004b`); `neon-031` (+0.57 ± 0.14 % vs `d0f25b1be`).
- **Reverted:** `fable-013` (−1.98 % 10k), `astra-027` (flat), `astra-035` (flat), `astra-036` (+0.20 % prefill, under floor), `neon-029`/`036` (flat / noisy).

</details>

### 6. Expert (MoE) kernels, weight unpacking, and prefill tile geometry

**The idea:** Routed MoE experts (44 visits using 4-bit SF4 weights, 4 visits using 8-bit MX8 weights) read ~1.84 GB/token in decode and account for roughly half of 10k prefill. This family produced the sharpest split between decode and prefill in the whole project.

**What failed on decode (and what it taught us):** Every single attempt to speed up SF4/MX8 weight unpacking or thread layout during single-token decode—a dozen candidates across Astra and Fable—either did nothing or ran sharply slower: shuffle lookup tables (**−10.07 %**, `astra-021`), register bit-math decoding (**−6.20 %**, `astra-007`), unrolling fixed loops (**−5.64 %**, `fable-020`), byte-pair lookup tables (−0.93 %, `astra-004`), load-ahead (`fable-016rr`), bit-trick scale decoding (`fable-021`), and 64-thread groups (`fable-022`). A dedicated research pass comparing public Apple-GPU 4-bit kernels (`MLX`, `llama.cpp`, `lithos-metal`) confirmed Strata's single-token SF4 kernels already reach ~8.2 GB/s per core (~323 GB/s overall) and sit on a tight balance between memory streaming and instruction pressure.

**What worked on prefill (5 kept):** Prefill MoE is compute- and tile-padding-bound (profiling showed 13.3 % of prefill MoE rows were wasted zero-padding!). Adding a native **8-row tile bucket** (`neon-006`) so 1–8 token experts stopped running half-empty 16-row tiles won **+2.96 %** prefill—the biggest single prefill speedup. Unlike decode, prefill dequantisation *is* instruction-bound: replacing branchy E4M3 math with an exact 256-entry table (`neon-018`, **+0.50 %**) and replacing SF4 table lookups with 2-lane FP16 bit-placement (`neon-023`, **+0.71 %**) both won cleanly. Finally, switching the 8-, 16-, and 32-row prefill MoE buckets from 4 SIMD groups (128 threads) to **2 SIMD groups (64 threads)**—doubling matrix tiles per group and halving barrier participants—won **+0.74 %** (`neon-052`) and another **+0.61 %** (`neon-053`).

**Prefill failures:** A 4-row bucket (`neon-024`) failed `msl_check` because Metal's `matmul2d` requires row counts divisible by 8; swizzled shared memory (`neon-009`, −3.87 %), double-buffering (`neon-001`, −1.32 %), extra intermediate buckets (`neon-011`/`017`/`046`), and extending 2-SIMD-group scheduling to 64-row tiles (`neon-054`, −2.68 % noisy) all lost.

<details>
<summary>Kept patches and failed attempts in MoE & weight unpacking</summary>

- **Kept (all prefill, all bit-exact):** `neon-006` (+2.96 ± 0.18 % vs `4e2f43469`); `neon-018` (+0.50 ± 0.05 % vs `274f004c6`); `neon-023` (+0.71 ± 0.18 % vs `fec0405d1`); `neon-052` (+0.74 ± 0.06 % vs `51d8a2544`); `neon-053` (+0.61 ± 0.14 % vs `168648a28`).
- **Decode failures (all reverted):** `astra-021` (−10.07 %), `astra-007` (−6.20 %), `fable-020` (−5.64 %), `astra-004` (−0.93 %), `astra-025` (−0.75 %), `astra-032` (−1.69 % 10k), `astra-010`/`014`/`028`/`030`/`040-rv` and `fable-016rr`/`021`/`022` (flat to −0.53 %).
- **Prefill failures:** `neon-009` (−3.87 %), `neon-054` (−2.68 % noisy), `neon-046` (−1.34 %), `neon-001` (−1.32 %), `astra-039` (−1.04 %), `neon-024` (`msl_check` static_assert), `neon-002`/`011`/`017`/`027`/`033`/`034`/`038`/`039`/`044`/`049`/`050` (flat, under floor, or slower).

</details>

### 7. Host dispatch reuse and overlapping CPU encoding with GPU work

**The idea:** Once GPU kernels sped up, in-situ profiling revealed ~1.0 ms per token (~5 % of decode time) where the GPU sat completely idle waiting for the CPU to rebuild ~1,300 Metal dispatch objects and encode the command buffer before committing it.

**What worked (2 kept):** First, caching and reusing the single-token dispatch list between steps—keyed on seven step flags, storing only the structure of the work and never any model results (`fable-001`)—won **+1.07 %** short decode. Second, after opening `engine/metal/src/mtl_rt.{mm,h}` and drawing on a pattern independently used by `llama.cpp` (PR #32947), `MLX`, `candle`, and Strata's own `hy4flash` commit (`fe6977c0d`), splitting single-token submission into **two command buffers** (`fable-017`)—committing the first ~64 dispatches (~1 ms of GPU work) immediately and encoding the remaining ~1,200 dispatches (~0.46 ms) on the CPU *while the GPU runs the first chunk*—won **+2.53 %** short / **+3.25 %** 10k (bit-exact vs base). That shrank total GPU idle time from 0.92 ms down to **0.36 ms/token** (with a 1 µs gap between buffers); what remains is Metal's own commit/wake latency.

**What failed:** Pre-encoding the next step into a held buffer (`fable-015`) hit an Objective-C compilation error (`id` keyword clash) and became unnecessary once `fable-017` hid virtually all 0.47 ms of CPU encode time cleanly without held state.

<details>
<summary>Kept patches and failed attempts in host dispatch & submission</summary>

- **Kept:** `fable-001` (+1.07 ± 0.13 % short vs `11ee0f32c`, exact vs base); `fable-017` (+2.53 ± 0.18 % short, +3.25 ± 0.18 % 10k vs `1a65e18e7`, exact vs base).
- **Reverted:** `fable-015` (build failure; superseded by `fable-017`).

</details>

---

## Why I recommend `--draft off` (the DSpark finding)

After resting the loop at 36 keeps, we ran a 2×2 test (2026-11-27) comparing stock vs tuned with DSpark off vs on in both greedy decoding and real `strata serve` temperature-1.0 serving (20 frozen GPQA items, `--draft-adapt` governor on):

- **In real serving (temperature 1.0), DSpark makes *both* builds slower:** stock loses **13.0 ± 1.3 %** per-item paired (−16.9 % token-weighted), and the tuned build loses **24.3 ± 1.4 %** (−27.1 % token-weighted). Only 17.5–18.7 % of drafted tokens are accepted on thinking-heavy GPQA text, far below the ~32 % (stock) and ~47 % (tuned) acceptance needed to break even. Tuned with `--draft off` beats stock off by **+32.9 ± 0.5 %** end to end; turning DSpark on wipes out the entire gain (+0.6 ± 1.9 % vs stock off).
- **Even in greedy decoding (DSpark's best case, 55–58 % acceptance), tuning and DSpark do not stack:** DSpark lifts stock (+26.4 % short, +35.3 % 10k), but on our tuned build it actually **slows short decode by −5.5 ± 0.18 %** and ties at 10k (+1.2 ± 0.83 %). Speculative verify windows run multiple rows (`M ≥ 2`), which still use stock kernels (~49 ms short / ~60 ms 10k on both builds), while our patches cut plain single-token steps by 26–27 %—pushing break-even past measured acceptance.

**Bottom line:** run the tuned build with **`--draft off`**. Full 2×2 numbers and methodology sit in [docs/measurement.md](docs/measurement.md#6-measuring-speculative-decoding-dspark).

<details>
<summary>Summary of the 2×2 DSpark measurements</summary>

| Mode | Stock, DSpark off | Stock, DSpark on | Tuned, DSpark off | Tuned, DSpark on |
|---|---:|---:|---:|---:|
| Greedy bench, short (256 tok) | 40.86 tok/s | 51.67 (+26.4 %) | **55.48 (+35.8 %)** | 52.45 (−5.5 % vs off) |
| Greedy bench, 10k (128 tok) | 38.23 tok/s | 51.75 (+35.3 %) | **51.63 (+35.1 %)** | 52.23 (+1.2 % vs off) |
| `strata serve` T 1.0 (20 GPQA, token-weighted) | 41.25 tok/s | 34.28 (−16.9 %) | **54.35 (+31.8 %; +32.9 % paired)** | 39.60 (−27.1 % vs off) |

</details>

---

## A stock Strata Metal bug we found and fixed (the 1,024-token ring overwrite)

While reviewing the later 25 patches for edge cases, we uncovered a pre-existing bug in **unmodified stock Strata v0.2.21** on Metal (inherited unchanged by our tuned build) and fixed it as patch 39 of the `v0.2.21` series (`metal: size the local K/V ring for window plus chunk (fix overwrite)`). Upstream tracked this bug as issue [`#7024`](https://github.com/Niko1221/Strata/issues/7024) with fix PR [`#7098`](https://github.com/Niko1221/Strata/pull/7098) by Grasseed; we validated the engine part of that PR's original revision (`b2496f1d3`), applied to the `v0.2.21` sources, and posted our measurements there on 2026-11-27 (US Eastern time; see [our comment](https://github.com/Niko1221/Strata/pull/7098#issuecomment-7231012594)), with one suggestion: hoist the ring index out of the attention loops, as our patch 39 does.

**Upstream has fixed it: the fix is in Strata `v0.2.24`.** Grasseed took up the suggestion in a follow-up commit a few hours later, and the PR was merged and the issue closed on 2026-12-02; Strata `v0.2.24`, released the same day, contains it. The sizing and the per-slot batch split are Grasseed's design, and the fix in upstream is Grasseed's work. Strata's maintainer reported on the PR that on an M5 Max, 4K and 8K documents now match a one-token-per-step reference exactly. So on `v0.2.24` stock Strata no longer has this bug, and our `v0.2.24` series does not carry the fix any more: its patch 39 is reduced to two host lines that the merged PR does not cover (the DSpark drafter's own local ring, and the memory budget for FP8 K/V). Everything below describes Strata `v0.2.21` and the `v0.2.21` series, where patch 39 is still needed. We have not repeated the checks below on `v0.2.24`; our gate there shows that prefill with our patches is byte-identical to stock `v0.2.24`.

**What it is:** Inkling 2 Mini's 40 local (sliding-window) attention visits each keep a 1,024-row **ring buffer** (a circular cache that wraps indices with `pos & 1023`). During multi-row prefill, Strata writes the keys and values for all *M* rows of a chunk into the ring *before* running attention. Once a prompt passes token 1,024, earlier rows in a chunk look up their oldest keys and instead read keys that *later* rows of the same chunk just overwrote—meaning earlier tokens literally saw future tokens. Upstream Strata had already fixed this exact bug (`#6878`, commit `64c224f3c`) for AMD HIP, but not for Metal.

**How we found it:** During a read-only edge-case review of our non-Fable patches, the reviewer spotted the hard-coded `& 1023` ring masks and checked stock's own reference dumps on disk: median KL between one-token and chunk-512 prefill jumped 12–18× right at position 1,024, and chunked prefill suddenly predicted the true next token *better* (+0.095 nat)—the unmistakable signature of seeing future tokens. Confirming runs on the **unmodified shipped `strata-inkling` 0.1.67 binary** failed upstream's own `--ring-check 8` at 64-row batches (89.0 % top-1 after token 1,024, median KL `0.0147`), with the leak growing across chunk sizes 2 → 8 → 64 while vanishing on each chunk's last row (which sees no later row).

**The fix (patch 39 of the `v0.2.21` series, `0039-metal-size-the-local-K-V-ring-for-window-plus-chunk-.patch`):** Following upstream PR `#7098`'s sizing by Grasseed, we size each local-attention ring to `window + chunk` rounded up to 64-token pages (**1,536 rows** at the default 512-token chunk, keeping the attention window itself at 1,024, with a per-slot batch split when a span would wrap) and hoist the ring-index modulo out of the hot attention loops (so there is no modulo per key). Outputs are **byte-identical** to an earlier 2,048-row version on every dump tested. With the fix, upstream's `--ring-check 8` passes at every batch size (64-row KL after token 1,024 drops 20× from `0.0145` to `0.00073`, top-1 rises to 97.7–99.2 %, matching the below-1,024 baseline), the future-token prediction leak disappears across chunks 2–512, the batch-split path matches a wrap-free larger ring byte-for-byte across 4,352 tokens (two ring wraps), and one-token decode stays byte-identical.

**The cost:**
- **Memory:** **+80 MiB** of KV cache per slot (672 → 752 MiB at 16k context / 1 slot; 2,688 → 3,008 MiB at 4 slots).
- **Speed:** **no measurable cost**—a quiet 10-pair + 1 warm-up measurement against the 38-patch build without the fix measured short decode **−0.08 ± 0.05 %**, 10k decode **−0.48 ± 0.37 %** (noisy), and 10k prefill **−0.05 ± 0.04 %**.
- **Output change:** prefill outputs for prompts longer than **1,024 tokens** intentionally change relative to unfixed stock (removing the future-token leak); rows 0–1,023 and one-token decode stay byte-identical.

**Caveats:** We have not measured how much the stock ring bug affected real-world answer quality (our 50-item GPQA and 100-prompt IFEval slices use prompts shorter than 1,024 tokens). The 10k decode arm of the quiet 10-pair ring-fix speed check had moderate noise (−0.48 ± 0.37 %). The controlled validation for the release ran up to 4,352 tokens on one prompt at a single slot. On 2026-11-28 we extended it: the fixed build passes upstream's `--ring-check` and a chunked-versus-one-token comparison on a 32,000-token prompt, and with 2 and 4 request slots we detected no excess error in the first slot on our prompt set (details in [Checked outside the gate](#checked-outside-the-gate-long-prompts-several-request-slots-and-the-sq-15-pack)). Those checks compare the release build with itself, not with stock. Still not tested: the other slots' outputs, and a 20,000+ token prompt inside a multi-slot batch (though a 20,792-token Prime Agent tool-using session ran cleanly end to end at one slot).

<details>
<summary>Confirming numbers from upstream --ring-check and chunked prefill dumps (stock vs fixed)</summary>

**Upstream `--ring-check 8`** (3,072-token prompt, `--draft off --max-context 16384`; 263 of 391 compared rows are at position ≥ 1,024; 512-row `--ring-check` cannot run on Metal due to a 64-row logits limit):

| Build | Batch | KL median (pos ≥ 1,024) | Top-1 (pos ≥ 1,024) | `--ring-check` result |
|---|---:|---:|---:|---|
| Shipped stock `0.1.67` | 64 | `0.0147` | 89.0 % | **FAIL** (`BATCH LOGITS DIFFER`) |
| Unfixed 38-patch head (`ddec50a9e`) | 64 | `0.0145` | 89.7 % | **FAIL** (`BATCH LOGITS DIFFER`) |
| **Fixed 39-patch (patch 39)** | **64** | **`0.00073`** | **97.7 %** | **ok** (below-1,024 baseline `0.00051`) |
| Fixed 39-patch (patch 39) | 8 / 2 | `0.00031` / `0.00031` | 99.2 % / 99.2 % | **ok** (baseline `0.00042`) |

**Direct dump leak test (`log p(true next token)`, chunked minus one-token, pos ≥ 1,024):**
- Stock before fix: `+0.031 ± 0.007` (chunk 2), `+0.089 ± 0.011` (chunk 8), `+0.150 ± 0.013` (chunk 64), `+0.090` to `+0.225` (chunk 512); zero on the last row of each chunk (`−0.013` on chunk 8 row 7).
- After patch 39: within 2 SE of zero across chunks 2, 8, 33, 64, 100 (mid-chunk wrap), and 512, with no difference between last rows and earlier rows; byte-identical across every row (up to 4,352 tokens) to our earlier 2,048-row ring fix, and the forced batch-split path (`STRATA_INK_SWA_RING=1536 --chunk 2048`) matches a 3,072-row ring byte-for-byte.
- Bonus DSpark check: on the 3,072-token prompt, `--spec-check` diverged from plain decoding at token 16 before the fix and matched all 48 generated tokens after (upstream PR `#7098` alone—fixing the main ring only—also made it match over all 48 tokens).

</details>

---

## Checked outside the gate: long prompts, several request slots, and the SQ-15 pack

The release-loop gate only ever ran one request at a time, on prompts up to about 10,000 tokens, with the SQ-20 pack. On 2026-11-28 we checked the 39-patch release build by hand in three places that gate never went. These were one-off checks, not new gates, and the correctness checks compare the release build with itself (one way of running a prompt against another), not with stock. The Mac was in normal use while they ran (Spotlight indexing was on, and Messages and a 14 GB download were running the whole time); our guess is that the speed numbers sit a few percent below a quiet run, but we did not measure that.

**A 32,000-token prompt passes the ring checks.** Upstream's own `--ring-check` says `ok` at 20,000 and at 32,000 tokens (rows past token 1,024: KL median `1.6e-4` and `5.6e-4`, top-1 agreement 98.5 % and 98.3 %). We also compared normal prefill in 512-token chunks with one-token-at-a-time steps of the same build at 2,000 positions of the 32,000-token prompt: past token 1,024 the KL median is `5.3e-4`, top-1 agreement is 98.3 %, no next-token advantage for the chunked path was detected (−0.0026 ± 0.0020 nats, zero within noise), and there is no jump at 1,024 or at any later ring boundary. For comparison, stock's ring overwrite measured a KL median of `0.0147` and 89.0 % top-1 on the same kind of ring check at 3,072 tokens, with a clear next-token advantage for the chunked path (table in the ring-fix section above). Three repeated chunked runs at 32,000 tokens were byte-identical. "Passes" here means against this build's own one-token path on this one document; it is not a comparison with stock.

**With two and four request slots, the first slot shows no excess error.** We fed a 3,072-token prompt through slot 0 while one to three other token sequences of mixed lengths (300, 1,300 and 3,072 tokens) were fed through the other slots in the same batch steps, and compared slot 0's logits with the same prompt run alone. The companions were scripted token streams pushed through the batch (looped where they were shorter), not requests generating their own text, and their outputs were not checked. Past token 1,024, slot 0 differs from the solo run by a KL median of `3e-4` to `7e-4`—the same size as the ordinary chunked-versus-one-token difference of that prompt, and so consistent with rounding (a batched step takes a different kernel path)—with top-1 agreement of 97.7–99.0 %. A 300-token prompt in slot 0 beside a companion that starts 2,900 tokens in (past the ring size, with 172 tokens left to feed) shows KL median 0 and top-1 100 %. Strata's own `--batch-check`, a separate test that compares a 1,500-token prompt alone with the same prompt inside a batch, reports the same small differences at 2 and at 4 slots (mean KL 0.0017; 3 top-1 flips in 65 steps, all at near-ties).

**Speed with several requests at once**, through `strata serve` (real concurrent requests: unique ~1,900-token prompts, 256 generated tokens each, temperature 1.0, DSpark off, all requests started together; each number is the mean of 3 rounds):

| Simultaneous requests | Stock: summed decode | Tuned: summed decode | Tuned: per request (mean) | Tuned: time to first token (mean) |
|---:|---:|---:|---:|---:|
| 1 | 42.9 tok/s | **56.8 tok/s (+32 %)** | 56.8 tok/s | 2.0 s |
| 2 | not run | 63.0 tok/s | 31.5 tok/s | 6.1 s |
| 4 | 79.2 tok/s | **92.9 tok/s (+17 %)** | 23.2 tok/s | 11.1 s |
| 8 | not run | 93.3 tok/s | 11.7 tok/s | 24.6 s |

So the tuned build is faster than stock with one request and with four, but adding slots helps total throughput only modestly: two requests share 63 tok/s, four share 93, and on this workload eight got no more in total than four while each waited longer for its first token (the slowest single request at eight waited 28.5 s). The eight-request prompts were also a little longer on average (1,992 tokens against 1,898 at four), so this is the observed workload, not a clean scaling curve. **How noisy was this?** Across the 3 rounds of each setting the summed decode rate agrees within 3 % (one request: 56.7 / 56.9 / 56.8 tok/s), so those rows can be compared with each other; other figures spread more (at eight requests the whole-round rate including prefill ranged from 42.4 to 44.1 tok/s). The absolute numbers come from a busy Mac and one workload, and the percentages against stock are plain ratios of two separately started servers, not the alternating pairs our kernel benchmark uses.

**Strata's smaller SQ-15 pack.** All our tuning was done on SQ-20. On Strata's own SQ-15 pack (which stores part of the trunk in 8 bits and also shrinks the experts), the tuned build against a stock-kernel reference build (stock `v0.2.21` kernels plus our measurement hooks and upstream's ring fix) measured **48.0 → 59.9 tok/s (+24.7 ± 0.6 %)** short decode, **43.8 → 54.8 tok/s (+25.0 ± 1.1 %)** 10k decode, and **745 → 833 tok/s (+11.7 ± 0.5 %)** 10k prefill (5 alternating pairs plus a warm-up pair). The gains carry over. They are smaller than the SQ-20 headline (+35.8 % / +34.6 % / +15.5 %), but that headline was measured on another day, for the 36-speed-patch build, against stock without the ring fix, so the two are not a controlled comparison of packs, and we have not analysed the difference. On the tuned build, SQ-15 itself decodes +14.7 ± 0.4 % faster than SQ-20 and prefills 4.3 ± 0.5 % slower.

**What these checks leave open:** the long-context check is one document at one slot; the 20,000-token prompt is a prefix of the 32,000-token one and was judged against the same one-token reference run. The chunked-versus-one-token KL median rises slowly with position (about `2e-4` below 16,000 tokens, about `1e-3` above 20,000); we did not find the cause, and at positions from 16,384 on (976 sampled positions) the chunked path is 0.0073 ± 0.0027 nats worse at predicting the next token (2.7 standard errors, small, unexplained). The last row of each 512-token chunk was not compared separately. In the multi-slot check only slot 0 was compared, three slots were not tried, and no prompt longer than 3,072 tokens was put in a multi-slot batch. The throughput run is one workload with all requests starting together. On SQ-15 we measured speed only: no per-visit check and no quality run was made with the tuned kernels on that pack. Full tables are in [docs/results.md](docs/results.md#results-added-since-v100).

---

## An 8-bit trunk pack (SQ-20-T8-U6): more decode speed from fewer weight bytes

**The idea:** after the kernel loop, most of a decode token's time is spent simply reading weights. About 2.58 GB of each token's reads are the 144 attention matrices of the "trunk", stored as 16-bit numbers (BF16), and another 0.92 GB is the 16-bit **unembed** (the last matrix, which turns the model's state into one score per vocabulary entry). Strata's own smaller SQ-15 pack already stores 60 of those 144 matrices in 8 bits (`Q8_ROW`: one scale per row, then 8-bit integers) and the unembed in 6 bits (`S6_K`). So we built an experimental pack, **`SQ-20-T8-U6`**, that is SQ-20 with *all* 144 attention matrices in `Q8_ROW` and the unembed in `S6_K`, and everything else—the experts, the embedding, every 32-bit tensor, DSpark's weights—copied byte for byte. That removes about 1.85 GB of reads per token.

**How the pack is made (no weights are shipped here):** a script, [tools/strata-t8-pack](tools/strata-t8-pack/README.md), reads your own SQ-20 pack, re-encodes those 145 tensors, and writes a new pack file (18.1 GB instead of 19.3 GB from the older SQ-20 file, 18.2 GB instead of 19.4 GB from the newer one) with an updated index. For `Q8_ROW` each row gets a scale of `max|w| / 127` (never below `1e-12`, so an all-zero row is safe), and each weight is divided by it, rounded to the nearest integer and clipped to ±127; for `S6_K` we call the encoder in Strata's own `tools/squant` code. On the tensors we could compare (9 trunk matrices and 192 unembed rows fetched from Strata's SQ-15), our bytes are identical to Strata's. **There is no engine change:** Strata reads each tensor's format from the pack, and its stock `Q8_ROW` and `S6_K` kernels do the rest. The script first checks your SQ-20 file against Strata's published digest, takes about half a minute on this Mac, and then checks its own result: each of the 145 re-encoded tensors must have the sha256 it has in the pack measured below, or the script stops. It takes either SQ-20 file: `Inkling-2-Mini-SQ-20.strata` (Strata 0.2.21 and 0.2.22, the one we measured with) or `Inkling-2-Mini-SQv2-20.strata` (Strata 0.2.23). The two hold the same model: all 646 model tensors and all 3,072 expert bodies are byte-identical. They do not hold the same DSpark drafter, and the newer file has another layout and five more tables, all of which the script keeps. So the pack built from the newer file has the measured model weights but is a different file; Strata 0.2.21 and 0.2.22 cannot read its layout, and we ran it on Strata 0.2.23 only. There, with DSpark off, it gave byte-identical output to the measured pack: on our build of the stock 0.2.23 kernels with our measurement hooks, and (an earlier build of the pack that differs only in a note in its index) on our not yet published port of the patches. Its speed was not measured, and no Strata release binary was run on it. Its `Q8_ROW` encoder is the same one as in [tools/strata-q8row-check](tools/strata-q8row-check/README.md).

**What we measured on the tuned build (2026-11-28, the loop's own build of the tuned kernels with all 39 patches, DSpark off, the same binary on both packs):**

- **Speed:** short decode **53.1 → 68.7 tok/s (+29.3 ± 0.1 %)**, 10k decode **49.8 → 63.3 tok/s (+27.1 ± 0.3 %)**, 10k prefill unchanged (+0.1 ± 0.2 %), over 5 alternating pairs plus a warm-up pair. The gain is what the saved bytes predict (4.27 ms saved per token against an estimate of 4.4 ms), which is consistent with Strata's stock 8-bit and 6-bit kernels being limited by memory speed on this Mac (a whole-token time cannot prove that for each kernel; no per-kernel profile was taken). Through `strata serve` at temperature 1.0 the same gain shows up on sampled text (67.2 against 52.6 tok/s over whole responses in the GPQA run, 68.4 against 53.7 in the IFEval run).
- **Likelihood, the main quality test:** on 40 documents that no pack had been run on before (model answers, code, dialogue and tool calls; 9,445 scored tokens), the pack predicts the true next token slightly worse than SQ-20: **+0.0021 nats per token** on average over documents (95 % interval −0.0003 to +0.0045). The pass rule had three parts: the upper end of that interval at most +0.02 nats; the same for a second comparison with each side at its own best-fitting temperature (+0.0009, interval −0.0002 to +0.0021); and no kind of text worse than +0.05 on average (the largest is +0.0041). All three hold, so by the rule the pack is **noninferior**. The point estimate is about 0.2 % in perplexity, a tenth of the margin. It is not identical—on the dialogue documents alone the interval just excludes zero (+0.0001 to +0.0074).
- **Generation, as a tripwire for gross damage:** on our frozen slices at temperature 1.0, GPQA Diamond **39/50** (SQ-20: 40/50) and IFEval **91/100** prompts (SQ-20: 89/100); the checker's verdict is PASS. Two runs of the *same* pack differ by this much, so this shows the pack is not broken, not that it is equally good.

**What we measured on stock kernels (2026-12-01, Strata `v0.2.23`, DSpark off, the same binary on both packs):** the pack is faster without any of our kernel patches too. Short decode **40.7 → 50.8 tok/s (+24.7 ± 0.09 %)**, 10k decode **37.9 → 46.4 tok/s (+22.3 ± 0.06 %)**, 10k prefill unchanged (+0.05 ± 0.03 %), over 10 alternating pairs plus a warm-up pair on a quiet Mac on its 140 W charger. The binary, exactly: **stock v0.2.23 kernels + PR #7098 ring fix (+ the five kv_stride sites) + inert measurement hooks**. That is Strata `v0.2.23`'s own kernels; upstream's open fix for the ring overwrite ([PR #7098](https://github.com/Niko1221/Strata/pull/7098)) with the same change at the five further places where `v0.2.23` addresses the ring; and our measurement hooks, which do nothing in a timing run. It is our own build, not a Strata release binary, because the shipped engine cannot be driven by this benchmark; none of our kernel patches is in it. Both packs were the older-layout files (the SQ-20 file of Strata 0.2.21 and 0.2.22, and the pack measured above), not the `SQv2-20` file that 0.2.23 downloads. This is speed only: the likelihood and generation checks above were not repeated on stock kernels.

**How the one pack was picked, and where we departed from our own rule.** The procedure was written down before any pack was screened or timed: a first likelihood screen that can only reject packs; then speed; then a single confirmation run for *one* pack—the fastest that passed the screen, a check of the prefill path, and a floor of 5 % more short-decode speed than SQ-20—with ties within 1 % in speed going to the pack with the smaller screen ΔNLL. Two things did not go exactly by that text, and both were settled before the confirmation run produced any output:

- **The pack we confirmed was not the tie-break winner.** T8-U6 and a sibling pack, T8-UQ8 (the same trunk with an 8-bit `Q8_ROW` unembed), were within 1 % in speed, and the tie-break favoured T8-UQ8 (screen ΔNLL −0.0158 against −0.0152). We confirmed T8-U6 anyway, because T8-UQ8's unembed had to be stored in a shortened form that is safe only with DSpark off (the bug described in the next section). That choice and its reason were recorded at 13:38 on 2026-11-28, before the engine had been run on any of the 40 confirmation documents. (The documents themselves had been assembled the day before for a different experiment that never used them.) T8-UQ8 was never run on the confirmation set, so we cannot say how it would have scored.
- **The temperature-matched part of the pass rule was added after the screen**, when the screen suggested a pack could look better merely by being less sharp, and before the confirmation run. It turned out to be a weak control: both sides picked the same temperature, at the edge of the range we allowed (1.3), fitted on the first half of each document and compared on the second half. The plain interval above carries the verdict.

**One finding from setting up the per-visit check on this pack (2026-11-29, with later builds than the one benchmarked above):** the tuned build's pooled error against stock kernels was at the usual level (p99 `7.9e-6`), but one cell out of 32,000 was far above the single-cell limit (`5.7e-2` at one position of one layer visit). We traced it: the attention output agreed with a 64-bit reference computation to about `1e-7` in both the old and the new kernel, but at that position the 8th and 9th ranked experts were nearly tied (a score margin estimated on the CPU at `3e-9` to `4e-8`), and a last-digit rounding difference changed which of the two was routed. The kernel (`astra-026`, patch 10) is correct and no fix was needed; the lesson is that a harmless rounding change can occasionally swap one expert at a near-tie, on any pack.

**What this does not show, and its status:** the evidence is next-token likelihood on 40 documents plus a 150-item generation tripwire. It does not cover tool calls that must execute, code that must run, long-context retrieval, or DSpark (off throughout; no 8-bit pack was run with it). The margin of +0.02 nats is my own choice of acceptable loss. Each speed comparison is one machine, one binary, one day; in the tuned-build runs SQ-20 measured 53.1 tok/s, a little under the 55.4 of the quiet headline run (which timed the 36-speed-patch build), so compare within a pair and not across days. We did not run this pack on the tuned build directly against stock Strata on SQ-20, so there is no single measured "stock to tuned 8-bit" number: both comparisons above are pack against pack on one binary (the tuned `v0.2.21` build, and the stock-kernel `v0.2.23` build), on different days. Two of our kept patches (`astra-012` and `fable-003`) only cover 16-bit matrices, so on this pack those matrices run Strata's stock 8-bit kernel; we estimate about 0.4 ms per token is left on the table there (an estimate, not a measurement). The `v0.2.24` series takes back a first part of that: its patch 40 is the 8-bit twin of `fable-003` (measured on the `v0.2.21` base with this pack: +1.03 ± 0.11 % short decode, +0.93 ± 0.40 % 10k decode). The pack is **experimental**: it is not a Strata release, it is not part of the released patch series, and the recommended setup above is unchanged.

<details>
<summary>All six packs we tried, and the likelihood result by kind of text</summary>

Each pack against SQ-20 on the same tuned binary (5 alternating pairs + 1 warm-up pair, greedy bench, DSpark off, 2026-11-28):

| Pack | Trunk in 8-bit `Q8_ROW` | Unembed | Short decode | 10k decode | 10k prefill |
|---|---|---|---|---|---|
| T8S15 | SQ-15's 60 matrices | BF16 | 53.1 → 59.1 (+11.2 ± 0.2 %) | 49.6 → 55.1 (+11.2 ± 0.5 %) | −0.2 ± 0.2 % |
| T8 | all 144 | BF16 | 49.7 → 59.5 (+19.9 ± 0.8 %, disturbed run) | 45.6 → 54.9 (+20.5 ± 1.5 %) | +1.6 ± 1.0 % |
| T8-K | all but the 24 `wr_du` | BF16 | 53.5 → 63.5 (+18.7 ± 0.2 %) | 50.3 → 59.1 (+17.6 ± 0.4 %) | +0.3 ± 0.2 % |
| T8S15-U6 | SQ-15's 60 | `S6_K` | 53.0 → 64.0 (+20.7 ± 0.1 %) | 49.7 → 58.7 (+18.1 ± 1.3 %) | −0.2 ± 0.3 % |
| T8-UQ8 | all 144 | `Q8_ROW`, 200,058 rows (DSpark off only) | 51.9 → 66.7 (+28.5 ± 0.5 %) | 49.0 → 61.7 (+25.8 ± 0.3 %) | −0.4 ± 0.2 % |
| **T8-U6** | **all 144** | **`S6_K`** | **53.1 → 68.7 (+29.3 ± 0.1 %)** | **49.8 → 63.3 (+27.1 ± 0.3 %)** | **+0.1 ± 0.2 %** |

These six are variants of the trunk re-encoding; they are not the two unembed-only test packs of the bug-report kit in the next section. T8-U6's confirmation result by kind of text (ΔNLL = paired difference in negative log-likelihood against SQ-20 in nats per scored token, averaged over documents; 10 documents per kind; KL and top-1 agreement are pooled over tokens in the first row and averaged over documents in the others):

| Documents | ΔNLL | 95 % interval | KL mean | Top-1 agreement |
|---|---:|---|---:|---:|
| **All 40** | **+0.0021** | **−0.0003 to +0.0045** | 0.0023 | 98.6 % |
| The model's own GPQA / IFEval answers | +0.0020 | −0.0004 to +0.0042 | 0.0029 | 98.1 % |
| Code | −0.0003 | −0.0037 to +0.0033 | 0.0024 | 98.5 % |
| Dialogue | +0.0041 | +0.0001 to +0.0074 | 0.0014 | 98.7 % |
| Tool-call arguments | +0.0027 | −0.0053 to +0.0108 | 0.0022 | 99.9 % |

The interval is a paired bootstrap over documents. Sources of the documents are in [CREDITS.md](CREDITS.md). More detail, including why the earlier screen showed a much larger pooled KL (0.035, driven by a small group of prompt positions, most of them inside a tool declaration), is in [docs/results.md](docs/results.md#the-8-bit-trunk-pack-sq-20-t8-u6).

</details>

---

## A second latent Strata Metal bug (Q8_ROW unembed offset), reported upstream

Building the 8-bit packs turned up a second bug in Strata's Metal engine—this one **latent: no pack Strata ships triggers it.** A `Q8_ROW` tensor stores one scale per row and then the rows as 8-bit integers, and the Metal kernels look for the integers at 4 bytes times the number of rows they were asked to *compute*. For the unembed that is the wrong number: the tensor stores 201,024 rows but scores are computed for 200,058, so a `Q8_ROW` unembed would be read 3,864 bytes too early: every row's weights are taken from the wrong place, with no error. (The 8-bit pack above is not affected: its unembed is `S6_K`.)

We reported it upstream with a fix as **draft PR [`#7505`](https://github.com/Niko1221/Strata/pull/7505)** (opened 2026-11-29 against Strata `main`): the kernels get the tensor's stored row count as its own argument. With a test pack built for the purpose, the unfixed engine's top token matches the correct one at 0 of 128 positions, and in a probe that should return one stored weight per row only 1,721 of 200,058 values match (by coincidence). With the fix, all 200,058 match in that probe, the test pack gives byte-identical output to an equivalent pack the old code reads correctly, and output on the released SQ-20 and SQ-15 packs is byte-identical to the unfixed engine's. Everything needed to repeat this on your own SQ-20 pack—the test-pack builder, the check script, the fix as a patch, and our run's output—is in [tools/strata-q8row-check](tools/strata-q8row-check/README.md).

**Not checked:** only Metal on an M3 Max; the fix's one-line change for Strata's newer DFlash 2 drafter only runs on an M5 Max, which I do not have (the PR asks for a tester); Strata's CUDA, HIP and SYCL engines were read but not built or run. The PR is a draft for those reasons, and whether to merge it is the maintainers' call.

---

## Correctness checking and honest blind spots

Checking GPU math proved harder than speeding it up. Because Inkling 2 Mini loops through 48 layer visits per token, tiny harmless **floating-point rounding** shifts (from adding numbers in a different order) snowball across layers—making end-to-end **logits** (raw next-word scores) and greedy token-for-token checks unable to separate harmless reorders from a planted 0.1 % math bug.

Instead, every kernel-speed candidate had to be **deterministic** across two runs and keep **prefill 100 % byte-identical** to stock. Decode patches that reorder math go through a **per-visit state-injection check** (injecting stock's exact hidden state at every one of the 48 visits so rounding cannot snowball, over 1,140 prompt positions) plus a **long-context window check** (prefilling 9,744 tokens, verifying a byte-identical cached-state hash `MATCH`, and running per-visit injection on positions 9,744..9,999). Across 14 calibration patches (7 benign reorders, 7 planted bugs of 0.1 % to 10 %), benign reorders stayed ≤ `8.4e-6` at the 99th percentile while planted bugs were ≥ `2.0e-4` (`1.99e-4`); our `4e-5` cutoff leaves ~4.8×–5× margin on both sides. Across all 36 speed patches, only 8 reorder decode arithmetic, all 36 kept prefill 100 % byte-identical to stock (verified across 24 chunk sizes from 2 to 511 tokens and deterministic across repeated runs), and the accumulated per-visit p99 error against stock is **`7.72e-6`** (`7.35e-6` in the 10k window, `MATCH`). Patch 39 (`metal: size the local K/V ring for window plus chunk (fix overwrite)`) then intentionally fixes stock's prefill ring overwrite past 1,024 tokens, keeping one-token decode byte-identical. Full details live in [docs/measurement.md](docs/measurement.md).

**All 36 speed patches have now passed edge-case code reviews** (the first 11 reviewed by Claude; Fable's 10 reviewed by GPT-6.2 Astra; the remaining 15 reviewed by Claude Fable 5.2). Those reviews found zero serving-breaking bugs in our kernel patches and led directly to our three kept-by-decision fixes: `fable-023` (fail loudly if Metal returns a nil command buffer or encoder), `neon-056` (guard the 256-thread `pf64` prefill kernel with a `max_threads >= 256` fallback for smaller GPUs), and patch 39 (the page-rounded stock ring fix).

**Here is what our checks still do *not* prove:**

- **Tiny math bugs (< 0.1 %) can slip through:** by extrapolation, a systematic bug around ~0.01 % sits below our `4e-5` noise floor.
- **Prefill math reorders are not verified:** our per-visit check covers single-token decode (`M = 1`) only; any speed patch that changes prefill bytes is held aside rather than cleared. (Only the explicit stock ring fix in patch 39 changes prefill past 1,024 tokens, validated separately against one-token decode.)
- **Serving modes the release-loop gate does not exercise:** the gate every candidate went through ran SQ-20 with one request slot, DSpark off and a 16,384-token context limit. It checked single-token decode on prompts up to 2,000 tokens, 512-token-chunk prefill at 2,048 tokens (and the last row of each chunk at 2,048 and 10,000 tokens), and, for decode patches that were not byte-identical, the per-visit check (up to 640 tokens deep) plus one 256-token window at 9,744–9,999. That gate never ran **multi-slot (concurrent-user) serving**, **DSpark on** in full serving, or **contexts past 16,384 tokens**. Checked separately, by hand and not per candidate: 24 chunk sizes up to 2,304 tokens; the ring fix up to 4,352 tokens; a static review of 65k bounds; a 20.8k-token tool-using agent session end to end; and, on 2026-11-28 ([details](#checked-outside-the-gate-long-prompts-several-request-slots-and-the-sq-15-pack)), a 32,000-token prompt and the first slot at 2 and 4 request slots. Those last two compare the release build with itself (chunked against one-token, batched against alone) on one prompt set, not with stock. **DSpark on in full serving** with the tuned build is still only measured for speed, never checked for output quality.
- **A harmless rounding change can still swap one routed expert:** while setting up the per-visit check on the 8-bit trunk pack we found one cell out of 32,000 far above the single-cell limit, and traced it to a near-tie between the 8th and 9th ranked expert rather than to a kernel error (see [the 8-bit trunk section](#an-8-bit-trunk-pack-sq-20-t8-u6-more-decode-speed-from-fewer-weight-bytes)). The same kind of flip can happen on SQ-20 at some prompt position we did not test.
- **Subnormal half-precision assumption (`neon-023`):** prefill SF4 weight decoding builds ±0.5 weights via subnormal FP16 bit patterns—verified bit-identical on M3 Max, though a future GPU or compiler setting that flushes subnormal halves to zero would break prefill silently.
- **Low statistical power on quality slices:** 50 GPQA items and 100 IFEval prompts catch large drops (~5+ net missed items), not subtle 1-point drift, and their prompts stay below 1,024 tokens (so they do not measure the ring fix's impact on long-prompt answers). The final two speed keeps after the 34-keep pass (`neon-052`, `neon-053`) and patches 37–38 are bit-exact on decode and prefill below 1,024 tokens, so served outputs on those slices are identical and no new quality run is needed.

---

## How to use it

This repository holds this README, [CREDITS.md](CREDITS.md), [LICENSE](LICENSE), [CHANGELOG.md](CHANGELOG.md), [docs/](docs/measurement.md), three clean patch series—`patches/strata-0.2.29/` (patches `0001`–`0056`), `patches/strata-0.2.24/` (patches `0001`–`0056`), and `patches/strata-0.2.21/` (patches `0001`–`0039`), each with its own `apply.sh`, `README.md` and `LICENSE-STRATA`—the public [scoreboard](results/scoreboard.tsv) (with [results/README.md](results/README.md)), [tools/strata-q8row-check](tools/strata-q8row-check/README.md), the reproduction kit for the upstream `Q8_ROW` bug report, and [tools/strata-t8-pack](tools/strata-t8-pack/README.md), the script that builds the experimental 8-bit pack from your own SQ-20 file (neither is needed to use the patches); the Python automation harness will follow in a later release. No forked engine and no model weights are included. `v1.0.0` was the first release; the current release is `v1.6.0`, which adds the 56-patch port to Strata `v0.2.29` (`patches/strata-0.2.29/`) while keeping `patches/strata-0.2.24/` and `patches/strata-0.2.21/` unchanged (see the [changelog](CHANGELOG.md)). Recommended serving flags: **`--draft off`**, and **`parallel` 1** if you are the only user. `parallel` 2 to 4 is fine for several users (2 and 4 were checked for correctness, comparing the request in the first slot; 3 was not tested) and raises total throughput (57 → 93 tok/s summed decode at four simultaneous requests) at the cost of each request's speed (about 23 tok/s each on average) and a longer wait for the first token (2 s → 11 s on average); in our one `strata serve` ~1,890-token workload 8 slots gave no more total than 4 (whereas the short 128-token synthetic native bench above still rises slightly from 4 to 8).

**Which series?** The one for your Strata version: the patches only apply to the tag they were made for.

- **Strata `v0.2.29`: `patches/strata-0.2.29/` (56 patches). This is the series we recommend.** Ports all 56 patches (speed, opt-in parity, decode priority, short-read priority, and Metal cross-slot prefix copying integrated with `v0.2.29`'s parked-prefix ranking) onto engine `0.1.77`. Native speed against pristine source-built `v0.2.29` `SQ-20` (all runs 10 pairs, flagged noisy by our strict >1 MB network rule even with all agents on hold—most likely scheduled background jobs on this Mac (~3–6 MB every 5 min and 37–43 MB every ~30 min, not yet confirmed); every case except 8 requests at once in the 22:49 UTC repeat passed its own precision checks): kernels/engine only on the same `SQ-20` pack (two runs, 08:27 UTC and 22:49 UTC) **+35.7–35.9 %** short decode, **+36.3–36.4 %** 10k decode, **+18.0 %** 10k prefill, and **+20.9–21.0 % / +20.2–20.3 % / +17.3 % (15.4 % unstable)** at 2/4/8 requests at once; **engine + `T8-U6` pack** **+80.9 %** short decode, **+77.5 %** 10k decode, **+18.1 %** 10k prefill. Passed GPU correctness checks: on the published binary (`e8632c6f…`), 6/6 frozen windows identical to our `v0.2.24` series (switch off and on), plus on `T8-U6` 20k/32k rings, 5×64 prefix hashes, and agent-turn short-read & 10/10 decode-priority answers; on the instrumented build, 7/7 slots (`SQ-20` and `T8-U6`) ([details](patches/strata-0.2.29/README.md)).
- **Strata `v0.2.24`: `patches/strata-0.2.24/` (56 patches).** Still available and unchanged from `v1.5.0`; passed the one-slot correctness gate on `SQ-20`, `SQv2-20`, and `T8-U6`, the GPQA/IFEval quality slice (41-patch hooked build), 6/6 `--spec-check`, 7/7 multi-slot parity up to 4 slots, 20k/32k `--ring-check`, and the `v1.5.0` GPU correctness-only check ([details](docs/results.md#batch-invariant-parity-switch-v140-strata-v0224)).
- **Strata `v0.2.21`: `patches/strata-0.2.21/`.** The original 39-patch series everything here was first measured on. Its engine cannot read the `SQv2-20` file.
- Strata `v0.2.22`, `v0.2.23`, and `v0.2.25`–`v0.2.28`: no series is published for them.

1. Make sure you have macOS on Apple Silicon, Xcode Command Line Tools (`clang`, Metal), `git`, and `cmake` (`ninja` is used automatically if installed).
2. Run `patches/strata-0.2.29/apply.sh` (or `patches/strata-0.2.24/apply.sh` / `patches/strata-0.2.21/apply.sh`). It clones upstream [Strata](https://github.com/Niko1221/Strata) (or uses an existing clean checkout), creates branch `inkling-tuned-0.2.29` at tag `v0.2.29` (`inkling-tuned-0.2.24` / `inkling-tuned-0.2.21`), applies all 56 (39) patches of the series with `git am` (benchmark timing hooks stripped; Strata's MIT notice preserved), and builds `strata-inkling`.
3. Point your `strata serve` JSON config's `"exe"` field at the built `strata-inkling` binary (the filename must start with `strata-inkling`), keeping `"drafting": "off"` / `--draft off` and `"parallel": 1` for a single user (or `"parallel": 2` with the scheduling/prefix env vars for two concurrent agents—remembering `STRATA_INK_PREFIX_COPY=1` in the engine `"env"` block plus `STRATA_INKLING_SHARED_PREFIX=1` on Control for `v0.2.29`). Keep your stock Strata install untouched as fallback.

*(Tips for running your own benchmarks on Strata / macOS: (1) Strata's default `answer_room` ends an Inkling reply's thinking early—keeping a quarter of `max_tokens`, at least 512 tokens and at most half, for the answer—when the request sets no thinking budget; for any benchmark that should not be cut this way, set **`"answer_room": false`** or an explicit thinking budget in your serve config. (2) On a Mac, pause Spotlight indexing with `sudo mdutil -a -i off` during timing runs, close heavy browser tabs, and remember to turn indexing back on afterward with `sudo mdutil -a -i on`.)*

<details>
<summary>Copy-paste commands to apply patches, build strata-inkling, and benchmark</summary>

```bash
# 1. Clone Strata v0.2.29, apply all 56 patches (0001..0056), and build strata-inkling
./patches/strata-0.2.29/apply.sh ./Strata ./build-inkling
#    (for Strata v0.2.24: ./patches/strata-0.2.24/apply.sh ./Strata ./build-inkling)
#    (for Strata v0.2.21: ./patches/strata-0.2.21/apply.sh ./Strata ./build-inkling)

# 2. Run a quick local benchmark (single stream, DSpark off). A Strata 0.2.23, 0.2.24, or 0.2.29 install has
#    Inkling-2-Mini-SQv2-20.strata instead of this file; the v0.2.21 engine cannot read that one.
./build-inkling/strata-inkling --bench \
  --native ~/models/strata/models/inkling-2-mini/Inkling-2-Mini-SQ-20.strata \
  --max-context 16384 --draft off
```

To serve with `strata serve`, copy your stock serve config and point `"exe"` at the absolute path of `./build-inkling/strata-inkling`, keeping `"drafting": "off"` and `"parallel": 1` (or 2 to 4 for several simultaneous users).

</details>
---

## Versions and updates

This patch set uses its own Semantic Versioning starting at `v1.0.0`, with the upstream Strata target in build metadata—for example **`v1.6.0+strata-0.2.29`**. When a release holds series for more than one Strata version, the build metadata names the newest one (so `v1.6.0+strata-0.2.29` still contains the unchanged `v0.2.24` and `v0.2.21` series). (We avoid four-part tags like `0.2.21.1` because Strata already uses four-part upstream tags.)

- **Minor bump (`v1.1.0+…`):** new kept patches, a rebase onto a newer Strata release, or a substantial set of new results and tools with the patches unchanged (as in `v1.1.0` and `v1.2.0`). `v1.3.0` added the series for Strata `v0.2.24`; `v1.4.0` added the opt-in batch-invariant parity switch (`0042`–`0051`); `v1.5.0` added opt-in multi-request scheduling and cross-slot shared-prefix caching (`0052`–`0056`); `v1.6.0` adds the 56-patch port to Strata `v0.2.29` (`patches/strata-0.2.29/`).
- **Patch bump (`v1.0.1+…`):** bug fixes and documentation updates.
- **Major bump (`v2.0.0+…`):** breaking changes, such as dropping an older Strata base.

Compatibility is keyed on the **engine component version** (`strata-inkling` `0.1.67` for the `v0.2.21` series, `0.1.72` for the `v0.2.24` series, `0.1.77` for the `v0.2.29` series), with the Strata app version listed beside it. Each upstream base keeps its own directory under `patches/` (`patches/strata-0.2.21/`, later `patches/strata-<next>/`, or `patches/<engine>-<version>/` if we tune another engine) so older patch series stay intact. Whenever upstream Strata updates the engine, the release checklist is: rebase the patch series, rebuild the stock reference, re-run the full correctness gate, paired benchmark, and quality check, then cut a minor release. For `v1.3.0` the list was worked through for the `v0.2.24` series on 2026-12-02 and 2026-12-03, with two things to know: the paired benchmark and the quality check ran on builds that carry our measurement hooks, and the quality check was compared with our older stock result, not with a fresh stock `v0.2.24` run.

---

## Parked ideas for later

Items outside the completed speed-preserving kernel loop (not part of the patch series):

- **oMLX comparison (done):** measured through each server's API on this Mac, our tuned build (measured 2026-11-27 on an earlier build of the 39 patches, not the released binary) runs ~1.35× `oMLX` 0.8.2 on its own `oQ4e` quant (decode and prefill) and ~1.5× on the original checkpoint for decode (~1.4× for prefill); it is not a like-for-like comparison (numbers and caveats in [docs/results.md](docs/results.md#omlx-082-through-each-servers-api)); upstreaming our cleanest kernel patches to Strata remains ahead.
- **LoopCD (tested, negative):** Apple's training-free looped decoding (arXiv 2610.02185) was negative on Inkling 2 Mini in teacher-forced screens (2 core loops cost +0.55 nats/token, and every guidance setting scored worse than plain decoding).
- **8-bit dense trunk (measured, experimental):** done as a pack re-encode rather than a kernel change; it cuts about 1.85 GB/token of weight traffic for **+29 %** decode on the tuned build (**+25 %** on stock `v0.2.23` kernels) and passed our likelihood and quality checks; the script that builds it is in [tools/strata-t8-pack](tools/strata-t8-pack/README.md) (see [An 8-bit trunk pack](#an-8-bit-trunk-pack-sq-20-t8-u6-more-decode-speed-from-fewer-weight-bytes)). Kernel tuning for the 8-bit formats has only begun: one kernel patch for them is kept so far (patch 40 of the `v0.2.24` series).
- **6-bit attention trunk (tested, negative):** encoding 120 non-`Wo` attention matrices in `S6_K` (`SQ-20-T6xWo-U6`) gained only +2.5 % short / +2.2 % 10k decode over `T8-U6` (daytime non-quiet block), under our +3 % floor, so it was not shipped.
- **Still parked:** multi-row verify kernels (`M = 2..8`, so DSpark and kernel tuning could stack on greedy decoding) and higher-slot multi-lane batching (`parallel ≥ 3`).

---

## Credits

This work builds directly on MIT-licensed [Strata](https://github.com/Niko1221/Strata) (Niko1221 and contributors), serves [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini) (Thinking Machines Lab), borrows the loop pattern from Andrej Karpathy's [`autoresearch`](https://github.com/karpathy/autoresearch), and draws ideas—never code—from `llama.cpp`, `MLX`, `inky`, `erisinky`, `oMLX`, `lithos-metal`, `metal-flash-attention`, `candle`, and `tinygrad`. Every source, paper, prompt text origin, and AI model role is detailed in [CREDITS.md](CREDITS.md).

## License

This repository (`inkling-2-mini-metal-kernel-tuning`) is released under the [MIT License](LICENSE) (Copyright © 2026 Chris Patil). The patches in `patches/strata-0.2.21/`, `patches/strata-0.2.24/`, and `patches/strata-0.2.29/` modify MIT-licensed [Strata](https://github.com/Niko1221/Strata) and keep Strata's own MIT copyright notice (`LICENSE-STRATA` in each folder, Copyright © 2026 Niko1221 and the Strata contributors). The Inkling 2 Mini model weights belong to Thinking Machines Lab (Apache-2.0) and are not included in this repository. All patches were written by AI models under Chris Patil's direction, with each model credited via `Written-by:` trailers in the patch commits. Ideas drawn from GPL-licensed projects (`inky`, `erisinky`) were used as ideas only, with no code copied (see [CREDITS.md](CREDITS.md)).
