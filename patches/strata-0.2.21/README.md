# Inkling Metal kernel patches for Strata v0.2.21

A series of 39 patches to [Strata](https://github.com/Niko1221/Strata) v0.2.21 that make the Inkling 2 Mini Metal engine (`strata-inkling`, engine version 0.1.67) faster on Apple Silicon, with the model, the weight pack and the sampler unchanged. Each patch is one idea, found and checked by an automated loop (build, numerical gate against stock, paired benchmark). 36 were kept because they measured faster. The last three are fixes kept by decision (the first two flat in speed by design, the last with a speed cost within noise): `fable-023-commit-nil-checks` (a correctness fix: the engine fails loudly if Metal hands back a nil command buffer or encoder, where it would otherwise report a half-executed token as done) and `neon-056-pf64-max-threads-guard` (portability: the 64-query attention kernels are used only when the GPU grants at least 256 threads per threadgroup, with the 32-query kernel as fallback). The last, `neon-057-ring-2048-fix` (with its successor `neon-059b-ring-pages-fastmod`, squashed into one patch), fixes a bug in stock Strata v0.2.21's Metal engine: the sliding-window (local attention) K/V ring is exactly 1,024 rows, so inside one multi-row prefill step later rows overwrite keys that earlier rows of the same step still need once the position passes 1,024, and prefill logits for prompts longer than 1,024 tokens are slightly wrong. The patch sizes the ring as upstream's PR #7098 does (page-rounded window + chunk: 1,536 rows at the default chunk of 512, with a per-slot batch split when a step would wrap it; the sizing follows that PR by Grasseed, issue #7024) and replaces the 1,024 masks with a modulo that is hoisted out of the hot attention loops. Upstream fixed the same bug for the HIP backend in commit `64c224f3c` (#6878). Consequences: prefill output for prompts over 1,024 tokens changes (correctly; one-token decode is byte-identical), and each slot needs 80 MiB more K/V memory. Checked with upstream's `--ring-check` (fails before the fix at batch 64, passes after). Each commit message says what changed, the measured effect (paired benchmark on an M3 Max against the build before that patch; gains with their standard errors), and carries `Candidate:` and `Written-by:` trailers naming the loop candidate and the model that wrote the patch (GPT-6.2 Astra from OpenAI, Claude Fable 5.2 from Anthropic, Gemini 4 Neon from Google).

- **Base:** tag `v0.2.21` (`d46f5f268`).
- **Files touched:** `engine/src/inkling2/metal/ink_metal_{codecs,ops,mpp}.metal`, `ink_metal_runner.h`, `ink_metal_common.h`, and `engine/metal/src/mtl_rt.{h,mm}` (two patches: the command-buffer commit order, and the nil checks). Nothing else: no weight format, sampler, tokenizer, server or app code.
- **No test or measurement hooks** are in the series. The measurement code used while developing it is not part of these patches.
- The patches are numbered in the order they were kept; later ones were measured on top of earlier ones, so apply them in order.

## Apply and build

On a Mac with Apple Silicon, the Xcode command line tools, git and cmake (ninja is optional):

```
./apply.sh [path-to-Strata-checkout] [build-dir]
```

It clones Strata if the path does not exist, creates the branch `inkling-tuned-0.2.21` at `v0.2.21` in a clean checkout, runs `git am` on the series, and builds `strata-inkling` with the release recipe (CMake Release, macOS 15 deployment target, `engine/src/inkling2`). The result is `<build-dir>/strata-inkling` (default `<checkout>/build-inkling`). To use it, point your Strata install at that binary in place of the shipped engine; the model pack is read from the same place as before.

By hand: `git checkout -b inkling-tuned v0.2.21 && git am 0*.patch`.

## What was checked

The series applies cleanly to `v0.2.21` in order (`git am`), and the engine built from it reports version 0.1.67. Against the development build it came from (the same kernel changes plus measurement hooks), the build from this series gave byte-identical FP32 logits for a 300-token teacher-forced decode dump, for the 2,048-token prefill dump at chunk 64, and for the per-step logits hashes of a 10,000-token prompt plus 16 greedy tokens (prefill in chunks of 512), and the same generated tokens. Decode speed matched within noise. Compared with unmodified v0.2.21, outputs are not bit-identical: several patches reorder floating-point sums, so logits differ at rounding level; the loop checked that per layer visit with stock's state injected, and end to end, before keeping each patch.

## Licence

Strata is MIT licensed, Copyright (c) 2026 Niko1221 and the Strata contributors. These patches are modifications of Strata's source and are offered under the same MIT licence; Strata's copyright notice stays with them and with any copy or substantial portion of the result. The series headers carry the maintainer's name and GitHub no-reply address as author and committer; the `Written-by:` trailers record which model wrote each patch. The patches are the same code that was built and checked in the development repository (the trees are identical; only the commit messages and identities were rewritten).
