# strata-q8row-check

A reproduction kit for one latent bug in [Strata](https://github.com/Niko1221/Strata)'s Metal engine for Inkling 2 Mini, and a check of the fix.

## What it reproduces

Strata stores some weight tensors in a format called Q8_ROW: one float scale per row, then the rows as 8-bit integers (`[rows float32 scales][rows x K int8]`). The Metal kernels that read such a tensor find the integers at `4 x N` bytes from the start, where `N` is the number of rows they were asked to compute.

For the unembed (the last matrix, which turns the model's state into one score per token) those are two different numbers. The tensor stores 201,024 rows; scores are computed for 200,058. So a Q8_ROW unembed is read 3,864 bytes too early, every row gets the wrong weights, and nothing reports an error.

**No pack Strata ships triggers this.** The released packs keep the unembed in other formats. The kit builds a test pack that does trigger it.

The fix passes the tensor's stored row count to the kernels as its own argument (`patches/q8row-stored-rows-fix.diff`, 5 files, +24 −11).

## What is in the folder

| File | What it is |
|---|---|
| `make_q8row_unembed_pack.py` | Builds and verifies the two test packs from your own SQ-20 pack. CPU only. |
| `q8row_fix_check.py` | Runs the engine on the packs and compares the results. Uses the GPU. |
| `build_engine.sh` | Builds `strata-inkling` with the CMake settings of Strata's release script. |
| `patches/q8row-stored-rows-fix.diff` | The fix, against Strata `main` at `8db8753d5`. |
| `patches/validation-oracle-hook-unfixed.diff`, `patches/validation-oracle-hook-fixed.diff` | A **validation-only** hook (see below), for the unfixed and for the fixed source. |
| `prompt_ids.txt` | 128 token ids: the head of Strata's `terminal/serve/inkling_dialect.py` (v0.2.21, MIT), tokenized with the model's tokenizer. The engine rejects an id list that ends with a newline ("bad token id list"); the file has none, and the check script rewrites the ids before it hands them to the engine. |

The two test packs:

- **UQ8P**: SQ-20 with only the unembed re-encoded as Q8_ROW, all 201,024 rows stored. This is what a packer would write, and what the unfixed engine misreads.
- **UQ8**: the same rows, only the first 200,058 stored. The unfixed kernels happen to read this one correctly, so it is the reference.

They are test files made by this kit's script, not Strata releases.

### The oracle hook is validation-only

`validation-oracle-hook-*.diff` adds one debug function to the engine. When the environment variable `INK_HEAD_ORACLE=<in>,<out>` is set, the engine runs its own unembed kernels once on 12 known input vectors at start-up and writes the scores to a file. The script then compares them with the weights it decodes from the pack itself. Two of the vectors are one-hot, so each score must equal one stored weight exactly; that shows directly whether the engine looked in the right place.

The hook is **not part of the fix** and is not meant for upstream. Without it, steps B and C below still run, using only the engine's own command-line options.

## Requirements

- An Apple Silicon Mac. Measured on an M3 Max, 64 GB, macOS 27.2.1; other Macs are untested. The packs are about 19 GB each and the engine loads one at a time.
- Strata's source at commit `8db8753d5` (the `main` branch on 2026-11-29). The fix was also checked on tag `v0.2.21`; the patches here are for `8db8753d5`.
- The Inkling 2 Mini **SQ-20** pack that Strata 0.2.21 downloads: `Inkling-2-Mini-SQ-20.strata`, 19,346,685,952 bytes, sha256 `0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97`. The script refuses other files unless you pass `--any-source` (untested).
- Strata 0.2.23 downloads a different SQ-20 file, `Inkling-2-Mini-SQv2-20.strata` (another layout, five more tables and another version of the DSpark drafter; the model tensors are byte-identical). This kit does not accept it and was not tried on it. The older file was still in [Strata's Hugging Face repository](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) on 2026-11-30.
- About 40 GB of free disk for the two test packs.
- `cmake`, `ninja`, Xcode's command line tools, `git`, and [`uv`](https://docs.astral.sh/uv/) (the Python scripts declare their own dependencies: numpy and zstandard).
- Optional: the released SQ-15 pack, to check one more released pack for unchanged output.

## Commands

Set three paths first. `KIT` is this folder, `SQ20` your SQ-20 pack, `WORK` an empty working directory.

```bash
KIT=/path/to/tools/strata-q8row-check
SQ20=/path/to/Inkling-2-Mini-SQ-20.strata
WORK=/path/to/work && mkdir -p "$WORK" && cd "$WORK"
```

**1. Four source trees and four builds** (about 3 minutes each on an M3 Max):

```bash
git clone https://github.com/Niko1221/Strata.git strata
git -C strata checkout 8db8753d55850a1e36cf61db19faf8f08fa90f30
for t in unfixed fixed oracle-unfixed oracle-fixed; do git -C strata worktree add --detach "$WORK/src-$t" 8db8753d55850a1e36cf61db19faf8f08fa90f30; done
git -C src-fixed          apply "$KIT/patches/q8row-stored-rows-fix.diff"
git -C src-oracle-unfixed apply "$KIT/patches/validation-oracle-hook-unfixed.diff"
git -C src-oracle-fixed   apply "$KIT/patches/q8row-stored-rows-fix.diff"
git -C src-oracle-fixed   apply "$KIT/patches/validation-oracle-hook-fixed.diff"
for t in unfixed fixed oracle-unfixed oracle-fixed; do "$KIT/build_engine.sh" "$WORK/src-$t" "$WORK/build-$t"; done
```

**2. The two test packs** (CPU and disk only; each reads 19 GB and writes 19 GB; under a minute for both on this Mac's internal SSD, and about 20 seconds for the two `verify` runs):

```bash
uv run "$KIT/make_q8row_unembed_pack.py" build --src "$SQ20" --out-dir "$WORK/packs"
uv run "$KIT/make_q8row_unembed_pack.py" verify "$WORK/packs/Inkling-2-Mini-SQ-20-UQ8P.strata" --src "$SQ20"
uv run "$KIT/make_q8row_unembed_pack.py" verify "$WORK/packs/Inkling-2-Mini-SQ-20-UQ8.strata" --src "$SQ20"
```

**3. The check** (GPU; close other GPU programs first; 4 minutes 20 seconds on an M3 Max for 37 engine starts, SQ-15 included):

```bash
uv run "$KIT/q8row_fix_check.py" \
  --unfixed "$WORK/build-unfixed/strata-inkling" --fixed "$WORK/build-fixed/strata-inkling" \
  --oracle-unfixed "$WORK/build-oracle-unfixed/strata-inkling" --oracle-fixed "$WORK/build-oracle-fixed/strata-inkling" \
  --sq20 "$SQ20" --packs "$WORK/packs" --out "$WORK/result" --spec --drafter dspark
```

Add `--same /path/to/Inkling-2-Mini-SQ-15.strata` to include a second released pack. Leave out the two `--oracle-*` options to skip step A, and `--spec --drafter dspark` to skip step C.

## Expected output

**Step 2.** Each `build` line ends with the sha256 of the new pack's weight section, and each `verify` ends with `verify: ok`:

| Pack | Bytes | Section 1 sha256 |
|---|---|---|
| UQ8P | 18,884,329,472 | `1888b488dce6da5ad7cad95142a6cb34a791559d13501041f3c385871b9e3407` |
| UQ8 | 18,882,101,248 | `1a071291df97f00916b46f366e8f3533fd8c01526253310d3e86eb8e08500f6c` |

These are the packs the numbers below were measured on.

**Step 3.** One line per expectation, each starting with `ok`, and a last line `q8row fix check: PASS (26 of 26 expectations held)`. What I measured on `8db8753d5` (M3 Max) with the command above plus `--same` for SQ-15; the full output and report are in `results/m3max-main-8db8753d5/`:

- **A, known inputs.** Unfixed engine on UQ8P: 13 of 24 comparisons fail, and with a one-hot input only 1,721 of 200,058 scores equal the stored weight. Unfixed engine on SQ-20 and UQ8, and the fixed engine on all three packs: 24 of 24 pass, 200,058 of 200,058 equal.
- **B, the engine's own `--dump-ref`**, for forwards of 1, 4 and 32 tokens:
  - fixed and unfixed engine write byte-identical files on SQ-20, SQ-15 and UQ8;
  - the fixed engine writes byte-identical files for UQ8P and UQ8;
  - on the unfixed engine UQ8P is far from UQ8: the top token agrees at 0 of 128 positions, mean KL about 24.7 nats.
- **C, the engine's own `--spec-check`** (47 single-token decode steps, then the same tokens again with the DSpark drafter):
  - fixed and unfixed engine print the same `fingerprint (plain logits + ids)` on SQ-20 (`e6e145c1cb9f7a35`) and SQ-15 (`6c4c86349c00868f`), and the same draft counts: SQ-20 24 steps and 58 drafted tokens, SQ-15 15 steps and 45 drafted;
  - the fixed engine prints the same on UQ8 and UQ8P (`1eeafcd6ed30e570`; 24 steps, 58 drafted);
  - the unfixed engine on UQ8 needs 39 steps and 63 drafted tokens for the same output tokens. DSpark builds a table from the unembed, and the unfixed engine reads it from the wrong place in this pack, so fewer of its drafts are accepted. The text does not change. This line is reported, not judged.

`--drafter dspark` is needed at this commit: without it no drafter loads on an M3 Max (Strata's newer drafter, DFlash 2, loads only on an M5 Max), and step C then fails its "a drafter ran" expectation. On tag `v0.2.21`, where DSpark is the default drafter, an earlier run gave the same step and draft counts.

The script also writes `result/report.json` with every expectation, the digests of the binaries and the identity of the packs.

## What was not checked

- Only Metal. Strata's CUDA, HIP and SYCL engines were not built or run.
- DFlash 2 (Strata's newer drafter) loads only on an M5 Max; its one-line change compiles but did not run.
- The build step of this README as a whole. The four binaries of the measured run were built before this kit existed, from source trees that differ from the kit's patches in one comment line of the hook. `build_engine.sh` itself was run once, on the fixed tree with the hook, and built it.
- Other Macs, other macOS versions, more than one request slot, vision input, prompts longer than 128 tokens.
- Speed was not measured.

## Licence

MIT, like the rest of this repository and like Strata. The patches modify Strata source files (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors).
