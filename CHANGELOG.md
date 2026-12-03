# Changelog

Versions follow the scheme in the [README](README.md#versions-and-updates): the patch set's own version, with the Strata base in the build metadata.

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
