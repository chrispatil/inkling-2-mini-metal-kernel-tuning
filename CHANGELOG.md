# Changelog

Versions follow the scheme in the [README](README.md#versions-and-updates): the patch set's own version, with the Strata base in the build metadata.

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
