# Inkling 2 Mini Metal Kernel Tuning

I am a hobbyist, not a GPU programmer. This repository documents an experiment on my M3 Max MacBook (64 GB unified memory): running an automated AI loop to speed up the Metal GPU kernels—the small programs a Mac's graphics chip runs thousands of copies of at once—inside [Strata](https://github.com/Niko1221/Strata) (`v0.2.21`, MIT-licensed, by Niko1221 and contributors) for [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini) (Thinking Machines Lab), without silently changing what the model outputs.

Inkling 2 Mini has 26 billion parameters total (~5.4 billion active per token, or word piece), with 12 of its 24 physical layers looping three times for 48 layer visits per token ([Artificial Analysis](https://artificialanalysis.ai/articles/inkling-2-mini); Thinking Machines). I serve it using Strata's SQ-20 quantised weight pack—weights shrunk to fewer bits per number so they fit in memory and read faster—with **DSpark turned off** (`--draft off`) and **one active request slot**. DSpark is Strata's speculative drafter, a small helper model that guesses tokens ahead for the main model to check at once; as our measurements below show, it makes real temperature-1.0 serving slower on both stock and tuned builds.

The release patch series contains **39 patches**: **36 kernel-speed patches** kept across 31 batches (133 candidate runs) plus **3 correctness and portability fixes** kept by decision after edge-case code reviews (`fable-023` nil-encoder checks, `neon-056` thread-limit guard, and patch 39, `metal: size the local K/V ring for window plus chunk (fix overwrite)`, which fixes a stock Strata Metal ring-overwrite bug we uncovered during review). On the 36 kernel patches, single-stream decode rose from **40.80 to 55.40 tokens per second (+35.79 %)** at short context, **38.13 to 51.32 tok/s (+34.59 %)** at 10,000-token context, and 10k prefill (reading the prompt in one batch) rose from **800.2 to 923.9 tok/s (+15.46 %)**, passing four paired GPQA/IFEval quality checkpoints. Patch 39 (the stock ring fix) has no measurable speed cost on a quiet Mac, adds 80 MiB of KV cache per slot, and intentionally changes prefill outputs past 1,024 tokens to eliminate future-token leakage. The kernel loop is now resting.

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

| Release | Strata version | Engine version | Decode gain (short / 10k) | Prefill gain (10k) | Quality check |
|---|---|---|---|---|---|
| `v1.0.0+strata-0.2.21` | `v0.2.21` / `v0.2.21.1` | `strata-inkling` `0.1.67` | +35.79 % / +34.59 % | +15.46 % | PASS (prompts < 1,024 tok; ring fix changes prefill > 1,024) |

*(Strata `v0.2.21.1` updated only the Control layer and shipped the exact same `strata-inkling` `0.1.67` engine, so these patches apply identically.)*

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

While reviewing the later 25 patches for edge cases, we uncovered a pre-existing bug in **unmodified stock Strata v0.2.21** on Metal (inherited unchanged by our tuned build) and fixed it as patch 39 (`metal: size the local K/V ring for window plus chunk (fix overwrite)`). Upstream tracks this bug as issue `#7024` with fix PR `#7098` (by Grasseed); we validated `#7098` and posted our measurements there, including the hoisted-index alternative shipped in our patch 39.

**What it is:** Inkling 2 Mini's 40 local (sliding-window) attention visits each keep a 1,024-row **ring buffer** (a circular cache that wraps indices with `pos & 1023`). During multi-row prefill, Strata writes the keys and values for all *M* rows of a chunk into the ring *before* running attention. Once a prompt passes token 1,024, earlier rows in a chunk look up their oldest keys and instead read keys that *later* rows of the same chunk just overwrote—meaning earlier tokens literally saw future tokens. Upstream Strata had already fixed this exact bug (`#6878`, commit `64c224f3c`) for AMD HIP, but not for Metal.

**How we found it:** During a read-only edge-case review of our non-Fable patches, the reviewer spotted the hard-coded `& 1023` ring masks and checked stock's own reference dumps on disk: median KL between one-token and chunk-512 prefill jumped 12–18× right at position 1,024, and chunked prefill suddenly predicted the true next token *better* (+0.095 nat)—the unmistakable signature of seeing future tokens. Confirming runs on the **unmodified shipped `strata-inkling` 0.1.67 binary** failed upstream's own `--ring-check 8` at 64-row batches (89.0 % top-1 after token 1,024, median KL `0.0147`), with the leak growing across chunk sizes 2 → 8 → 64 while vanishing on each chunk's last row (which sees no later row).

**The fix (patch 39, `0039-metal-size-the-local-K-V-ring-for-window-plus-chunk-.patch`):** Following upstream PR `#7098`'s sizing by Grasseed, we size each local-attention ring to `window + chunk` rounded up to 64-token pages (**1,536 rows** at the default 512-token chunk, keeping the attention window itself at 1,024, with a per-slot batch split when a span would wrap) and hoist the ring-index modulo out of the hot attention loops (so there is no modulo per key). Outputs are **byte-identical** to an earlier 2,048-row version on every dump tested. With the fix, upstream's `--ring-check 8` passes at every batch size (64-row KL after token 1,024 drops 20× from `0.0145` to `0.00073`, top-1 rises to 97.7–99.2 %, matching the below-1,024 baseline), the future-token prediction leak disappears across chunks 2–512, the batch-split path matches a wrap-free larger ring byte-for-byte across 4,352 tokens (two ring wraps), and one-token decode stays byte-identical.

**The cost:**
- **Memory:** **+80 MiB** of KV cache per slot (672 → 752 MiB at 16k context / 1 slot; 2,688 → 3,008 MiB at 4 slots).
- **Speed:** **no measurable cost**—a quiet 10-pair + 1 warm-up measurement against the 38-patch build without the fix measured short decode **−0.08 ± 0.05 %**, 10k decode **−0.48 ± 0.37 %** (noisy), and 10k prefill **−0.05 ± 0.04 %**.
- **Output change:** prefill outputs for prompts longer than **1,024 tokens** intentionally change relative to unfixed stock (removing the future-token leak); rows 0–1,023 and one-token decode stay byte-identical.

**Caveats:** We have not measured how much the stock ring bug affected real-world answer quality (our 50-item GPQA and 100-prompt IFEval slices use prompts shorter than 1,024 tokens). The 10k decode arm of the quiet 10-pair ring-fix speed check had moderate noise (−0.48 ± 0.37 %). Controlled validation ran up to 4,352 tokens on one prompt at a single slot (prompts beyond 4,352 tokens and multi-slot batches with the fix were not separately ring-tested, though a 20,792-token Prime Agent tool-using session ran cleanly end to end).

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

## Correctness checking and honest blind spots

Checking GPU math proved harder than speeding it up. Because Inkling 2 Mini loops through 48 layer visits per token, tiny harmless **floating-point rounding** shifts (from adding numbers in a different order) snowball across layers—making end-to-end **logits** (raw next-word scores) and greedy token-for-token checks unable to separate harmless reorders from a planted 0.1 % math bug.

Instead, every kernel-speed candidate had to be **deterministic** across two runs and keep **prefill 100 % byte-identical** to stock. Decode patches that reorder math go through a **per-visit state-injection check** (injecting stock's exact hidden state at every one of the 48 visits so rounding cannot snowball, over 1,140 prompt positions) plus a **long-context window check** (prefilling 9,744 tokens, verifying a byte-identical cached-state hash `MATCH`, and running per-visit injection on positions 9,744..9,999). Across 14 calibration patches (7 benign reorders, 7 planted bugs of 0.1 % to 10 %), benign reorders stayed ≤ `8.4e-6` at the 99th percentile while planted bugs were ≥ `2.0e-4` (`1.99e-4`); our `4e-5` cutoff leaves ~4.8×–5× margin on both sides. Across all 36 speed patches, only 8 reorder decode arithmetic, all 36 kept prefill 100 % byte-identical to stock (verified across 24 chunk sizes from 2 to 511 tokens and deterministic across repeated runs), and the accumulated per-visit p99 error against stock is **`7.72e-6`** (`7.35e-6` in the 10k window, `MATCH`). Patch 39 (`metal: size the local K/V ring for window plus chunk (fix overwrite)`) then intentionally fixes stock's prefill ring overwrite past 1,024 tokens, keeping one-token decode byte-identical. Full details live in [docs/measurement.md](docs/measurement.md).

**All 36 speed patches have now passed edge-case code reviews** (the first 11 reviewed by Claude; Fable's 10 reviewed by GPT-6.2 Astra; the remaining 15 reviewed by Claude Fable 5.2). Those reviews found zero serving-breaking bugs in our kernel patches and led directly to our three kept-by-decision fixes: `fable-023` (fail loudly if Metal returns a nil command buffer or encoder), `neon-056` (guard the 256-thread `pf64` prefill kernel with a `max_threads >= 256` fallback for smaller GPUs), and patch 39 (the page-rounded stock ring fix).

**Here is what our checks still do *not* prove:**

- **Tiny math bugs (< 0.1 %) can slip through:** by extrapolation, a systematic bug around ~0.01 % sits below our `4e-5` noise floor.
- **Prefill math reorders are not verified:** our per-visit check covers single-token decode (`M = 1`) only; any speed patch that changes prefill bytes is held aside rather than cleared. (Only the explicit stock ring fix in patch 39 changes prefill past 1,024 tokens, validated separately against one-token decode.)
- **Unexercised serving modes:** automated checks test single-stream decode up to 2,000 tokens (640 in the base per-visit check plus one 256-token window at 9,744–9,999; 24 chunk sizes up to 2,304 tokens; ring fix up to 4,352 tokens). They never run **multi-slot (concurrent-user) serving**, **DSpark on** in full serving, or **contexts past 16,384 tokens** in the gate (though static review checked 65k bounds and a 20.8k-token tool-using agent session passed end to end).
- **Subnormal half-precision assumption (`neon-023`):** prefill SF4 weight decoding builds ±0.5 weights via subnormal FP16 bit patterns—verified bit-identical on M3 Max, though a future GPU or compiler setting that flushes subnormal halves to zero would break prefill silently.
- **Low statistical power on quality slices:** 50 GPQA items and 100 IFEval prompts catch large drops (~5+ net missed items), not subtle 1-point drift, and their prompts stay below 1,024 tokens (so they do not measure the ring fix's impact on long-prompt answers). The final two speed keeps after the 34-keep pass (`neon-052`, `neon-053`) and patches 37–38 are bit-exact on decode and prefill below 1,024 tokens, so served outputs on those slices are identical and no new quality run is needed.

---

## How to use it

`v1.0.0` ships this README, [CREDITS.md](CREDITS.md), [LICENSE](LICENSE), [docs/](docs/measurement.md), the clean patch series under `patches/strata-0.2.21/` (`apply.sh`, `README.md`, `LICENSE-STRATA`, and patches `0001`–`0039`), and the public [scoreboard](results/scoreboard.tsv) (with [results/README.md](results/README.md)); the Python automation harness will follow in a later release. No forked engine and no model weights are included. Recommended serving flags: **`--draft off`** and **single-slot (`parallel` 1)**.

1. Make sure you have macOS on Apple Silicon, Xcode Command Line Tools (`clang`, Metal), `git`, and `cmake` (`ninja` is used automatically if installed).
2. Run `patches/strata-0.2.21/apply.sh`. It clones upstream [Strata](https://github.com/Niko1221/Strata) (or uses an existing clean checkout), creates branch `inkling-tuned-0.2.21` at tag `v0.2.21`, applies all 39 clean `0001`–`0039` patches with `git am` (debug/profiling hooks stripped; Strata's MIT notice preserved), and builds `strata-inkling`.
3. Point your `strata serve` JSON config's `"exe"` field at the built `strata-inkling` binary (the filename must start with `strata-inkling`), keeping `"drafting": "off"` / `--draft off` and `"parallel": 1`. Keep your stock Strata install untouched as fallback.

*(Tip: if you run your own benchmarks on a Mac, pause Spotlight indexing with `sudo mdutil -a -i off` during timing runs, close heavy browser tabs, and remember to turn indexing back on afterward with `sudo mdutil -a -i on`.)*

<details>
<summary>Copy-paste commands to apply patches, build strata-inkling, and benchmark</summary>

```bash
# 1. Clone Strata v0.2.21, apply all 39 patches (0001..0039), and build strata-inkling
./patches/strata-0.2.21/apply.sh ./Strata ./build-inkling

# 2. Run a quick local benchmark (single stream, DSpark off)
./build-inkling/strata-inkling --bench \
  --native ~/models/strata/models/inkling-2-mini/Inkling-2-Mini-SQ-20.strata \
  --max-context 16384 --draft off
```

To serve with `strata serve`, copy your stock serve config and point `"exe"` at the absolute path of `./build-inkling/strata-inkling`, keeping `"drafting": "off"` and `"parallel": 1`.

</details>
---

## Versions and updates

This patch set uses its own Semantic Versioning starting at `v1.0.0`, with the upstream Strata target in build metadata—for example **`v1.0.0+strata-0.2.21`**. (We avoid four-part tags like `0.2.21.1` because Strata already uses four-part upstream tags.)

- **Minor bump (`v1.1.0+…`):** new kept patches, or a rebase onto a newer Strata release.
- **Patch bump (`v1.0.1+…`):** bug fixes and documentation updates.
- **Major bump (`v2.0.0+…`):** breaking changes, such as dropping an older Strata base.

Compatibility is keyed on the **engine component version** (`strata-inkling` `0.1.67`), with the Strata app version listed beside it. Each upstream base keeps its own directory under `patches/` (`patches/strata-0.2.21/`, later `patches/strata-<next>/`, or `patches/<engine>-<version>/` if we tune another engine) so older patch series stay intact. Whenever upstream Strata updates the engine, the release checklist is: rebase the patch series, rebuild the stock reference, re-run the full correctness gate, paired benchmark, and quality check, then cut a minor release.

---

## Parked ideas for later

Items outside the completed speed-preserving kernel loop (not part of `v1.0.0`):

- **oMLX comparison (done):** measured through each server's API on this Mac, our release runs ~1.35× `oMLX` 0.8.2 on its own `oQ4e` quant and ~1.5× on the original checkpoint across decode and prefill (full write-up not published yet); upstreaming our cleanest patches to Strata remains ahead.
- **LoopCD (tested, negative):** Apple's training-free looped decoding (arXiv 2610.02185) was negative on Inkling 2 Mini in teacher-forced screens (2 core loops cost +0.55 nats/token, and every guidance setting scored worse than plain decoding).
- **8-bit dense trunk (exploring):** cutting roughly 1.7 GB/token of weight traffic (estimated; changes model numerics and requires quality evaluation) is now being explored.
- **Still parked:** multi-row verify kernels (`M = 2..8`, so DSpark and kernel tuning could stack on greedy decoding) and multi-lane batching for running many local agents on one server.

---

## Credits

This work builds directly on MIT-licensed [Strata](https://github.com/Niko1221/Strata) (Niko1221 and contributors), serves [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini) (Thinking Machines Lab), borrows the loop pattern from Andrej Karpathy's [`autoresearch`](https://github.com/karpathy/autoresearch), and draws ideas—never code—from `llama.cpp`, `MLX`, `inky`, `erisinky`, `oMLX`, `lithos-metal`, `metal-flash-attention`, `candle`, and `tinygrad`. Every source, paper, prompt text origin, and AI model role is detailed in [CREDITS.md](CREDITS.md).

## License

This repository (`inkling-2-mini-metal-kernel-tuning`) is released under the [MIT License](LICENSE) (Copyright © 2026 Chris Patil). The patches in `patches/strata-0.2.21/` modify MIT-licensed [Strata](https://github.com/Niko1221/Strata) and keep Strata's own MIT copyright notice (`patches/strata-0.2.21/LICENSE-STRATA`, Copyright © 2026 Niko1221 and the Strata contributors). The Inkling 2 Mini model weights belong to Thinking Machines Lab (Apache-2.0) and are not included in this repository. All patches were written by AI models under Chris Patil's direction, with each model credited via `Written-by:` trailers in the patch commits. Ideas drawn from GPL-licensed projects (`inky`, `erisinky`) were used as ideas only, with no code copied (see [CREDITS.md](CREDITS.md)).
