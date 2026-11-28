# Scoreboard (`scoreboard.tsv`)

One row per unique candidate patch's final outcome (122 candidates across 31 batches, excluding internal calibration runs), measured on an M3 Max 64 GB, single stream, SQ-20 pack, DSpark off.

**Columns:**
- `candidate` — candidate patch ID (retried/revisited patches collapsed to their final run).
- `author_model` — AI model that wrote the patch.
- `status` — `kept` (36 speed keeps), `kept (by decision)` (3 post-review correctness/portability fixes), `reverted` (79), `held` (1, changed prefill bytes), or `failed gate` (3, patch apply / build / Metal check).
- `decode_short_gain`, `decode_10k_gain`, `prefill_10k_gain` — paired gain ± standard error (SE) over 5 alternating pairs against the build the patch was added to (not stock; per-patch gains do not add up).
- `reason` — short plain-English explanation of the outcome.

**Keep rule (`program.md` v0.5):** after passing determinism, prefill byte-identity, and the per-visit decode check against stock Strata v0.2.21, a patch is kept if at least one of the three cases gains **> 0.3 %** and **> 3 SE** (earlier batches required > 0.75 % on short decode only) with no regression **> 1 %** and **> 3 SE** elsewhere. See [docs/measurement.md](../docs/measurement.md) for methodology and [docs/results.md](../docs/results.md) for stock-versus-head cumulative runs.
