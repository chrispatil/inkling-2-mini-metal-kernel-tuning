# Inkling Metal kernel patches for Strata v0.2.24

A series of 41 patches to [Strata](https://github.com/Niko1221/Strata) v0.2.24 that make the Inkling 2 Mini Metal engine (`strata-inkling`, engine version 0.1.72) faster on Apple Silicon, with the model, the weight pack and the sampler unchanged. It is the [39-patch series for v0.2.21](../strata-0.2.21/README.md) carried over to v0.2.24, plus two patches kept later by the same loop (build, numerical gate against stock, paired benchmark):

- **Patch 40, `fable-024-q8row-wo-sconv-res`:** the fused attention output projection of patch 15 for packs that store that matrix in 8 bits (`Q8_ROW`), such as the experimental pack built by [tools/strata-t8-pack](../../tools/strata-t8-pack/README.md). No path changes on SQ-20.
- **Patch 41, `neon-t8-001-last-visit-tail-trim`:** on the last layer visit of a multi-row prefill step, the work whose result is never read again is skipped.

Each commit message says what the patch changes and carries `Candidate:`, `Written-by:` and `Ported-to:` trailers naming the loop candidate, the model that wrote the patch (GPT-6.2 Astra from OpenAI, Claude Fable 5.2 from Anthropic, Gemini 4 Neon from Google) and this base. **The gains quoted in the commit messages are the original measurements on Strata v0.2.21**, each against the build before that patch. They are not measurements of this series.

- **Base:** tag `v0.2.24` (commit `70ac2f246`).
- **Files touched:** `engine/src/inkling2/metal/ink_metal_{codecs,ops,mpp}.metal`, `ink_metal_runner.h`, `ink_metal_common.h`, `ink_metal_backend.mm` (one line, patch 41), and `engine/metal/src/mtl_rt.{h,mm}`. Nothing else: no weight format, sampler, tokenizer, server or app code.
- **No test or measurement hooks** are in the series.
- The patches are numbered in the order they were kept; apply them in order.

## Speed

<<TIMING TONIGHT>> Not measured yet for this series. The numbers in the main README are for the v0.2.21 series.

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

- **The series applies and builds.** On a fresh clone of `v0.2.24` from GitHub, `apply.sh` applied all 41 patches with `git am`; the resulting tree is identical to the development branch the series was exported from, the engine built from it reports version 0.1.72, and the binary is byte-identical to the development build of that branch.
- **Correctness gate on an M3 Max (64 GB), 2026-12-02, DSpark off, FP16 K/V, one request slot,** on two packs: SQ-20 (the file of Strata 0.2.21 and 0.2.22) and the 8-bit pack SQ-20-T8-U6. The gate ran on a development build of the same 41 changes that also contains our measurement hooks (it differs from this series in two files, `ink_main.cpp` and `ink_metal_runner.h`), against stock v0.2.24 kernels with the same hooks:
  - **Prefill is byte-identical to stock v0.2.24** on all three prefill dumps of each pack (a 2,048-token prompt in chunks of 512; the last row of each chunk for a 2,048-token and for a 10,000-token prompt).
  - **Single-token decode is not bit-identical to stock** (several patches reorder floating-point sums) **and passed the per-visit check**: with stock's state injected at every layer visit, the relative error of each visit's output had a 99th percentile of `7.7e-6` on SQ-20 (largest `1.1e-4`) and `7.9e-6` on SQ-20-T8-U6. On SQ-20-T8-U6 one cell was at `5.7e-2`: the known near-tie between the 8th and 9th routed expert at one position (described in the main README), which the gate recognises and exempts. The long-context window (256 single-token steps after a 9,744-token prefill) matched on both packs. Mean change of the next-token NLL on the decode texts: −0.0015 nats on both packs.
- **The path for more than 64 logit rows** (patch 41's guard) was checked on our v0.2.23 port, which has the same guard, not again on v0.2.24: 128-row dense dumps were byte-identical to the port without patches 40 and 41 on both packs.
- Upstream's static check for the G13 index pattern passes on the patched tree.

## What was not checked

- **Speed.** <<TIMING TONIGHT>>
- **An M5 Max**, in its default mode or in the opt-in fast and exact modes. The guards above were written by reading the code.
- **FP8 K/V** (`--kv fp8`) on any machine. No numerical run.
- **DFlash 2** (it loads only on an M5 Max) and **DSpark**: every check ran with the drafter off.
- The build of this series without hooks was not itself put through the gate; the hooked build of the same changes was.
- More than one request slot, quality runs (GPQA, IFEval) and prompts beyond 10,000 tokens on v0.2.24. Those checks exist for the v0.2.21 series only.
- Strata's newer SQ-20 file (`Inkling-2-Mini-SQv2-20.strata`, which v0.2.23 and v0.2.24 download) as the pack under the gate. It holds the same model tensors as the older file.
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
