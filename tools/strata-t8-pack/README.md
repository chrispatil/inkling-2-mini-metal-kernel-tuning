# strata-t8-pack

Builds **`SQ-20-T8-U6`**, the experimental 8-bit trunk pack described in [the main README](../../README.md#an-8-bit-trunk-pack-sq-20-t8-u6-more-decode-speed-from-fewer-weight-bytes), from your own copy of [Strata](https://github.com/Niko1221/Strata)'s Inkling 2 Mini SQ-20 pack. It re-encodes the SQ-20 file you have: `Inkling-2-Mini-SQ-20.strata` (Strata 0.2.21 and 0.2.22) or `Inkling-2-Mini-SQv2-20.strata` (Strata 0.2.23). The model weights of the result are the same from both; the two results are not the same file (see [The two SQ-20 files](#the-two-sq-20-files)). No weights are in this repository.

It is a weight-file change only. There is no engine change: Strata reads each tensor's format from the pack, and its stock kernels for these formats do the rest.

## What it does

The script reads your SQ-20 file and writes a new file (`Inkling-2-Mini-SQ-20-T8-U6.strata`, or `Inkling-2-Mini-SQv2-20-T8-U6.strata` from the 0.2.23 file), in which 145 tensors are stored in fewer bits:

| Tensors | In SQ-20 | In the new pack |
|---|---|---|
| The six attention matrices of all 24 layers (`wq_du`, `wk_dv`, `wv_dv`, `wr_du`, `wo_ud`, `gate_attn`): 144 tensors | 16-bit (`BF16`) | 8-bit **`Q8_ROW`**: first one float32 scale for every row, then every row as 8-bit integers |
| The unembed (the last matrix, which turns the model's state into one score per token) | 16-bit (`BF16`) | 6-bit **`S6_K`** |
| Everything else: the MoE experts, the embedding, every 32-bit tensor, DSpark's weights, the pack's other sections | | copied byte for byte, in the source's own layout |

The pack's index (its manifest) is rewritten for the new sizes and offsets and gets a `t8` record that says what was done. The file shrinks by 1.21 GB (decimal GB: 19.35 to 18.14 from the older file, 19.37 to 18.16 from the newer one).

**The encoders.** For `Q8_ROW`, each row gets the scale `max|w| / 127` (never below `1e-12`, so an all-zero row is safe); each weight is divided by it, rounded to the nearest integer and clipped to ±127. That is the `Q8_ROW` branch of `encode_q8_tensor` in Strata's own `tools/squant/pipeline.py`, rewritten in numpy. For `S6_K` the script does not carry an encoder: it loads and runs Strata's `tools/squant/codecs.py` from a Strata checkout you point it at. Both formats are ones Strata already ships: its SQ-15 pack stores 60 of these 144 matrices in `Q8_ROW` and the unembed in `S6_K`. On the tensors I could compare (9 matrices and 192 unembed rows fetched from SQ-15, not the whole model), the bytes are identical to Strata's.

**How far the stored weights move.** Relative RMS error against the 16-bit source, per tensor: 0.9 % to 2.8 % for the `Q8_ROW` matrices (the largest is a `wr_du` matrix) and 2.4 % for the unembed. The build report lists every tensor.

## Why

After the kernel tuning, most of a decode token's time on this Mac goes into reading weights from memory. About 2.58 GB of each token's reads are those 144 attention matrices, and another 0.92 GB is the unembed. Storing them in 8 and 6 bits removes about 1.85 GB of reads per token.

## What I measured, and its limits

Every speed and quality number is for **the pack I built on 2026-11-28 from the older SQ-20 file** (called "the measured pack" below), on one machine (M3 Max, 64 GB), with **DSpark off** and the same binary on both packs. The first three results are with **the tuned build** (Strata `v0.2.21` plus this repository's 39 patches; the loop's own build of them, 2026-11-28); the fourth is with stock Strata kernels. Details and the full discussion are in the main README; in short:

- **Speed:** short decode **53.1 → 68.7 tok/s (+29.3 ± 0.1 %)**, decode at a 10,000-token context **49.8 → 63.3 tok/s (+27.1 ± 0.3 %)**, 10,000-token prefill unchanged (+0.1 ± 0.2 %). Five alternating pairs plus a warm-up pair; ± is the paired standard error.
- **Likelihood, the main quality test:** on 40 documents (9,445 scored tokens) the pack predicts the true next token slightly worse than SQ-20: **+0.0021 nats per token**, the mean over documents, with a 95 % interval of −0.0003 to +0.0045 (paired bootstrap over documents, stratified by kind of text). The pass rule had three parts: the upper end of that interval at most +0.02 nats; the same for a second comparison with each side at its own best-fitting temperature (interval −0.0002 to +0.0021); and no kind of text worse than +0.05 on average (the largest is +0.0041). All three hold, so by that rule the pack is noninferior. It is not identical.
- **Generation, as a tripwire for gross damage only:** GPQA Diamond 39/50 (SQ-20: 40/50) and IFEval 91/100 (SQ-20: 89/100) on fixed slices at temperature 1.0. Two runs of the same pack differ by this much.
- **Speed on stock Strata kernels** (2026-12-01, Strata `v0.2.23`, none of our kernel patches): short decode **40.7 → 50.8 tok/s (+24.7 ± 0.09 %)**, decode at a 10,000-token context **37.9 → 46.4 tok/s (+22.3 ± 0.06 %)**, 10,000-token prefill unchanged (+0.05 ± 0.03 %). Ten alternating pairs plus a warm-up pair, quiet Mac on its 140 W charger. The binary, exactly: **stock v0.2.23 kernels + PR #7098 ring fix (+ the five kv_stride sites) + inert measurement hooks**. That is Strata `v0.2.23`'s own kernels; upstream's open fix for the ring overwrite ([PR #7098](https://github.com/Niko1221/Strata/pull/7098)) with the same change at the five further places where `v0.2.23` addresses the ring; and our measurement hooks, which do nothing in a timing run. It is our own build, not a Strata release binary. SQ-20 here is the older file, `Inkling-2-Mini-SQ-20.strata`.

What that does **not** show:

- **No quality run with stock Strata kernels**: the likelihood and generation results are for the tuned build only. And no "stock SQ-20 to tuned 8-bit" number: each speed result compares the two packs on one binary. (Stock kernels also ran the pack in our correctness checks; see the table of engines below.)
- No other Mac, no other day. Compare within a pair, not across days.
- No tool calls that must execute, no code that must run, no long-context retrieval, no DSpark.
- No speed or quality run of the pack built from `SQv2-20`. For that file there is a correctness check only (next section).
- The +0.02 margin is my own choice of acceptable loss.

## The two SQ-20 files

Strata 0.2.23 replaced the SQ-20 download with a new file. I compared the two, tensor by tensor and expert by expert (2026-11-30):

| | `SQ-20` (0.2.21, 0.2.22) against `SQv2-20` (0.2.23) |
|---|---|
| The 646 model tensors (everything outside the experts and the drafter) | byte-identical, at the same offsets |
| The 3,072 expert bodies (24 layers x 128 experts) | byte-identical. `SQv2-20` stores the experts of a layer in another order and pads each to 16 KiB |
| The 54 tensors of DSpark, Strata's speculative drafter | **different**: same names, shapes and formats, other numbers. Relative difference 0.02 % to 0.24 % on the 24 small 32-bit tensors, 2 % to 6 % on the 27 8-bit matrices (decoded), up to 4.5 % on the 3 16-bit ones. `SQv2-20` carries another version of the drafter |
| Added in `SQv2-20` | five more tables after the tensors (activation scales, calibration, a projection, resident-fallback and tail-compensation data), four more manifest keys, other metadata in section 5, another order in which experts are loaded |
| Layout | `SQv2-20` aligns sections to 16 KiB and has its section table at another place in the header |

So the model weights are the same, the drafter is not, and the newer file holds more. I do not know why the drafter changed. That decides what this script does: it re-encodes the file you have and keeps everything else of **that** file, in that file's layout.

| | Built from `SQ-20` | Built from `SQv2-20` |
|---|---|---|
| Output file | `Inkling-2-Mini-SQ-20-T8-U6.strata` | `Inkling-2-Mini-SQv2-20-T8-U6.strata` |
| The 145 re-encoded tensors | the measured pack's, byte for byte | the measured pack's, byte for byte |
| The other 501 model tensors, the 3,072 expert bodies | the measured pack's | the measured pack's (experts in `SQv2-20`'s order, padded) |
| DSpark's tensors | `SQ-20`'s, as in the measured pack | `SQv2-20`'s own |
| The five extra tables, the extra manifest keys | none, as in the measured pack | `SQv2-20`'s own, kept |
| Layout | 4 KiB, as the measured pack | 16 KiB, as `SQv2-20` |
| Engines | our builds of Strata 0.2.21 and 0.2.23 ran this layout | our builds of Strata 0.2.23 ran it. 0.2.21 and 0.2.22 cannot read the 16 KiB layout (read in the source, not tried). Later versions: not tried |
| What was run | see "What I measured" and the table of engines below | a correctness check on two of our Strata 0.2.23 builds, below |

**The check of the pack built from `SQv2-20`** (2026-11-30, M3 Max, `--draft off`). It was run on two of our own builds of Strata `v0.2.23`, and it gave **byte-identical output to the measured pack**:

- **stock `v0.2.23` kernels with our measurement hooks and upstream's ring fix, on exactly the file this script writes** (whole-file sha256 `b66b6e0c...a4b09b`): 5 decode dumps and 3 prefill dumps of logits, 2 files of greedy token ids, and the recordings of every layer visit and of the routed experts on 3 prompts and one long-context window;
- **our not yet published port of the 39 patches to `v0.2.23`, with the same hooks, on an earlier build of the pack**: the same 5 decode dumps and 3 prefill dumps. That earlier build differs from the file this script writes in the wording of the manifest's `t8` note only (11,434 bytes in the manifest and in the manifest's entry in the header; every other byte equal). The stock-kernel build above also ran that earlier file, with the same result.

No engine start printed a message about the layout or the extra tables. That is the whole of the evidence for this file: **correctness, with the drafter off, on these two builds.** No speed, no quality run, no run on a Strata release binary or on a build without our hooks, and nothing with DSpark on.

What DSpark does on an 8-bit pack was not measured with either drafter.

**To reproduce the measured weights, drafter and layout** when you have only `SQv2-20`: the older `Inkling-2-Mini-SQ-20.strata` is still in [Strata's Hugging Face repository](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) (19.35 GB; I checked that on 2026-11-30), and Strata 0.2.23's source says an install still accepts it where it is on disk.

## What is in the folder

| File | What it is |
|---|---|
| `make_t8_pack.py` | `build` writes the pack and a build report; `verify` checks a built pack byte by byte. CPU and disk only. |
| `t8-u6-tensors.sha256` | The sha256 of each of the 145 re-encoded tensors in the measured pack. The script checks its output against this list. |
| `results/m3max/` | The output of my own build and verify runs for both sources, the build reports with the size, error and sha256 of each of the 145 re-encoded tensors, and `DIGESTS.md`: the whole-file digests and where the pinned digests come from. |

## Requirements

- One of the two Inkling 2 Mini **SQ-20** files. The script hashes the whole file first and stops if it is neither. The digests are the ones in Strata's `terminal/strata_control/inkling_family.py` at `v0.2.23`.

  | File | Strata version that downloads it | Bytes | sha256 |
  |---|---|---:|---|
  | `Inkling-2-Mini-SQ-20.strata` | 0.2.21, 0.2.22 | 19,346,685,952 | `0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97` |
  | `Inkling-2-Mini-SQv2-20.strata` | 0.2.23 | 19,374,768,128 | `429671f8eb5b50e593856e6eb82ebb7da9d1f07e99b553438b196f72cc86a6d6` |

- **A checkout of Strata's source at tag `v0.2.21`, `v0.2.22` or `v0.2.23`**, for `tools/squant/codecs.py` (the file is the same at all three, and at `v0.2.24`). For example `git clone --branch v0.2.23 --depth 1 https://github.com/Niko1221/Strata.git`, or the checkout that `patches/strata-0.2.21/apply.sh` made (the patches do not touch that file). **The script runs that file.** It reads it once, checks that those bytes have the sha256 `9a3529c946771e3a54ff0bfeeb41f1aa8207efc0634cb2f1f1bc0acc82238392` (the file I tested with), and then runs exactly those bytes; Python's import system and its bytecode cache are not used. Any other file is refused and not run. Your Python and the two packages below are trusted as they are.
- **Free disk: 18.2 GB for the new pack.** While `build` runs, the pack exists under a temporary name; with `--force` the old pack stays until the new one is complete, so replacing a pack needs the space twice. The source pack stays where it is and is opened read-only.
- [`uv`](https://docs.astral.sh/uv/). The script declares its dependencies (numpy, and zstandard 0.22 or later), and **the first `uv run` may download Python packages.** After that, `uv run --offline` works from uv's cache; an environment that already has numpy and zstandard works too (`python make_t8_pack.py ...`). The conversion itself uses no network. I ran with Python 3.12.13, numpy 2.5.5 and zstandard 0.25.0 (zstd 1.5.7).
- Memory: about 1.3 GB for `build`, 1.7 GB for `verify`.
- I ran it on macOS 27.2.1 on Apple Silicon only. Nothing in it needs a GPU.

## Commands

Set the paths. Use **one** of the two blocks, for the SQ-20 file you have.

If you have the older file (Strata 0.2.21 or 0.2.22):

```bash
TOOL=/path/to/tools/strata-t8-pack
STRATA=/path/to/Strata            # a source checkout at v0.2.21, v0.2.22 or v0.2.23
WORK=/path/to/a/folder/for/the/new/pack
SRC=/path/to/Inkling-2-Mini-SQ-20.strata
PACK="$WORK/Inkling-2-Mini-SQ-20-T8-U6.strata"
```

If you have the newer file (Strata 0.2.23):

```bash
TOOL=/path/to/tools/strata-t8-pack
STRATA=/path/to/Strata            # a source checkout at v0.2.21, v0.2.22 or v0.2.23
WORK=/path/to/a/folder/for/the/new/pack
SRC=/path/to/Inkling-2-Mini-SQv2-20.strata
PACK="$WORK/Inkling-2-Mini-SQv2-20-T8-U6.strata"
```

Then, for either:

```bash
uv run "$TOOL/make_t8_pack.py" build  --src "$SRC" --strata "$STRATA" --out-dir "$WORK"
uv run "$TOOL/make_t8_pack.py" verify "$PACK" --src "$SRC" --strata "$STRATA"
```

The output name is fixed by the source's content, not by what your file is called. On this Mac's internal SSD `build` took about 33 seconds from either file (about 10 of them to hash the source) and `verify` about 26 seconds.

Choose a `WORK` folder outside Strata's own model folder. The script refuses the source pack's folder; I kept the pack in a folder of its own and did not test what `strata` does with an unknown file among its downloads.

**What `build` does to your disk.** It writes two new files, the pack and `<pack name>.build.json`, under temporary names ending in `.partial`, and gives them their final names when both are complete. It never writes into an existing file. If the pack or the report already exists, it stops unless you pass `--force`, which replaces both; without `--force` a name that got taken during the build is not replaced either. Only one build of this script can write to a folder at a time; a second one stops at once. That lock is between runs of this script; it does not stop other programs. The two files get their names one after the other, not in one step: if the machine dies in between, you have the pack without its report.

**Exit status of `build`:** 0 the pack is written; 1 a check failed during the build (the unfinished file is left under its `.partial` name); 2 it could not start (a usage error, a file that is missing or not one of the two SQ-20 files, an output name that exists, a folder another build is using).

## Expected output, and how to verify the pack

`build` ends with these lines (from `SQ-20`; your path will differ):

```text
source: SQ-20 (Inkling-2-Mini-SQ-20.strata), 19346685952 bytes, sha256 0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97 = Strata's published digest (10 s)
wrote .../Inkling-2-Mini-SQ-20-T8-U6.strata (18135547904 bytes; the source has 19346685952) in 22 s: 145 tensors re-encoded, relative RMS error 0.0086 to 0.0275 (Q8_ROW), 0.0241 (S6_K unembed)
model tensors: the 145 re-encoded ones and the 501 copied ones are those of the pack the README's numbers were measured on
section 1: 2459207104 bytes, sha256 ba91af254b8be5ac1e706705a371608c4bfe346b84e2311227b8ed93d1f013b7 = the pack the README's numbers were measured on
```

From `SQv2-20` the last line is `section 1: 2459992064 bytes, sha256 3ff5d92c...f83e28 = this tool's output for SQv2-20`.

**What the script checks before it gives the file its name** (a `.strata` file has a header, a manifest and numbered sections; section 1 holds every tensor outside the experts, section 4 the experts):

1. **The source**: the whole file against Strata's published digest. If this fails, no file is written.
2. **Each of the 145 re-encoded tensors**: its sha256 against `t8-u6-tensors.sha256`, the list taken from the measured pack.
3. **The 501 model tensors it copies**: one sha256 over all of them against the value for `SQ-20`. That value is the same for both source files, because those tensors are.
4. **Everything else it copies** (DSpark's tensors, the tables, sections 3, 4, 5): against the hashes in the source's own header.
5. **Section 1 as a whole**: against the digest this script is known to produce for that source. For `SQ-20` that is section 1 of the measured pack. For `SQv2-20` it is only a record of what my own build gave.

If one of checks 2 to 5 fails, the script says which, leaves the unfinished file under its `.partial` name and exits with an error, because my results would not apply to that file. If check 2 fails, the cause is on your machine (another numpy version or platform gives other results), not in your SQ-20 file.

| | Built from `SQ-20` | Built from `SQv2-20` |
|---|---|---|
| File size | 18,135,547,904 | 18,163,630,080 |
| Section 1, bytes | 2,459,207,104 | 2,459,992,064 |
| Section 1, sha256 | `ba91af254b8be5ac1e706705a371608c4bfe346b84e2311227b8ed93d1f013b7` | `3ff5d92c4303564d44520305074d12d9b08dcfdf07c7a86e44f4f08ef1f83e28` |
| Section 4 (experts, copied), sha256 | `1a9d5a4a3e317f209f960e19c3efac16f6dbbd8aed28e8d0b33e4c119e096ece` | `d93cbd95a9066ba00b14141b938d5b22133ba7a99842f0be8fc3a89703be99c1` |
| Whole file, sha256 | `3edbfe924698799bbeece3a09c6d3206229e04fd0b1c16aa64e91f197d63ba5a` | `b66b6e0c10d3dabcbdd760eb062c502b0b17b91e05b221607d842e6867a4b09b` |

The whole-file digests are what my builds gave (repeated builds from each file, with the versions listed under Requirements). They cover section 0, the compressed manifest, so another zstd version may give another whole-file digest for the same pack. The digests of sections 1, 3, 4 and 5 do not depend on zstd.

**`verify` compares the pack with what `build` writes, byte by byte.** It hashes the source again and works out from it where every byte of the new pack must be. Then it checks: the header; the manifest: it must be exactly one zstd frame with nothing after it, and its text must equal the expected text character for character (it is never parsed, so a manifest that reads differently in Strata's parser than in Python's cannot pass; the frame must declare the expected size, so nothing oversized is ever unpacked); every tensor (the 145 re-encoded ones against the list and against a fresh re-encoding, the 555 others against the source); the tables; sections 3, 4 and 5; and that every byte outside the sections is zero. The one thing left free is how the manifest is compressed. It does not use anything the pack says about itself to find anything. A pack is verified against the source it was built from. It ends with:

```text
145 of 145 re-encoded tensors are, byte for byte, this machine's re-encoding of the source's; 555 of 555 other tensors are the source's bytes
largest relative RMS error by kind: gate_attn 0.0106, wk_dv 0.0159, wo_ud 0.0123, wq_du 0.0112, wr_du 0.0275, wv_dv 0.0125, unembed 0.0241
model tensors: the 145 re-encoded ones and the 501 copied ones are those of the pack the README's numbers were measured on
section 1: 2459207104 bytes, sha256 ba91af254b8be5ac1e706705a371608c4bfe346b84e2311227b8ed93d1f013b7 = the pack the README's numbers were measured on
verify: ok (header, manifest text, every tensor, the tables, sections 3, 4, 5 and all padding)
```

**Exit status of `verify`:** 0 with `verify: ok`: the pack is what `build` writes. 1 with `verify: FAIL` and the reasons: it is not. 3: the pack matches every pinned digest, but your machine re-encodes some tensor to other bytes; then the pack is the expected one and your numpy or platform differs from mine. 2 means the check was not made at all: a usage error, or a file that is missing or not one of the two SQ-20 files.

**How the `SQ-20` output relates to the measured pack.** The measured pack was built on 2026-11-28 with an earlier, larger version of this script that could also build the other packs I tried. The file this script writes from `SQ-20` is not that file: it differs in 11,230 bytes, all in the manifest and in the manifest's entry in the header (the `t8` note is worded differently). Sections 1, 3, 4 and 5 are byte-identical, so every weight, the drafter and the layout are the same. `verify` checks a pack against this script's manifest, so it does not accept the measured pack itself. The digests of all three files are in `results/m3max/DIGESTS.md`.

## Running Strata on the pack

The engine takes the pack as a file path; that is how every run loaded it. Which engine depends on the pack:

| Pack | Engine to use | What that combination has behind it |
|---|---|---|
| built from `SQ-20` | Strata 0.2.21 with this repository's patches (`./build-inkling/strata-inkling` from `patches/strata-0.2.21/apply.sh`, `strata-inkling 0.1.67`) | the tuned-build results in "What I measured" (on the measured pack, which has the same weights, drafter and layout). Our stock-kernel build of Strata 0.2.23 also read and timed the measured pack |
| built from `SQv2-20` | a Strata 0.2.23 engine (`strata-inkling 0.1.70`). **Not** the `build-inkling` binary of the 0.2.21 patch series: it cannot read this layout | the correctness check above, on our own 0.2.23 builds; no Strata release binary was run |

The quick benchmark of the main README with the pack swapped in (I did not run this exact command line on either pack):

```bash
/path/to/strata-inkling --bench --native "$PACK" --max-context 16384 --draft off
```

To serve it, copy your `strata serve` JSON config and replace the path after `"--native"` in `"args"` with the full path of the new pack, written out (the config is JSON; a shell variable like `$PACK` is not expanded there). Leave everything else as it is, including the tokenizer path and the model name, and keep `"drafting": "off"` and `--draft off`. That is how the quality runs on the measured pack were served. The engine log then has a line `loaded <path> (build=SQ-20-T8-U6, ...`, which is the way to be sure the right file was loaded.

Which engines ran which pack:

| Engine | Pack | What was run |
|---|---|---|
| `v0.2.21` with this repository's 39 patches | the measured pack | The tuned-build results in "What I measured, and its limits": speed, likelihood, generation. |
| `v0.2.21` stock kernels, with our measurement hooks and upstream's ring fix | the measured pack | The correctness reference for the per-visit check. No speed, no quality run. |
| `v0.2.23`: stock kernels with our measurement hooks and upstream's ring fix, and our port of the 39 patches (not published yet) | the measured pack | The correctness gate, on 2026-11-29: the port agrees with the stock kernels on this pack at the usual level. Speed, on 2026-12-01: the stock-kernel build timed this pack against SQ-20 ("Speed on stock Strata kernels" above); the port's timing is in [docs/results.md](../../docs/results.md#the-patches-on-strata-v0223-port-not-published-yet). No quality run. |
| the same two `v0.2.23` builds | the pack built from `SQv2-20` | 2026-11-30: output byte-identical to the measured pack's, drafter off; the stock-kernel build on exactly this script's output, the port on an earlier build of it (see "The two SQ-20 files"). No speed, no quality run. |
| `v0.2.24`: stock kernels with our measurement hooks, and the 41 patches of [patches/strata-0.2.24](../../patches/strata-0.2.24/README.md) with the same hooks | the measured pack | The correctness gate, on 2026-12-02: passed (prefill byte-identical to stock; decode within the per-visit limits, with the one known near-tie). Speed, 2026-12-03: the patched build runs this pack as fast as the v0.2.23 port does (within the standard error; about 69.8 and 64.0 tok/s decode, 913 tok/s prefill); the stock-kernel build was not timed on this pack. Quality, 2026-12-03, the patched build: 39/50 GPQA and 90/100 IFEval, a pass against our older stock result. Numbers in [docs/results.md](../../docs/results.md#the-patch-series-for-strata-v0224). |
| An unmodified Strata release binary, any version | either | Not run by me. |

## Caveats

- **Experimental.** This is not a Strata release and not part of this repository's patch series. The recommended setup in the main README is unchanged.
- **T8-U6 only.** The script builds this one pack. I tried five others; they are in the main README's table, not here.
- **Keep DSpark off.** No 8-bit pack was run with DSpark (Strata's speculative drafter), with either file's drafter, so I cannot say whether drafting works or helps. I do not know of a reason it would break: the unembed has the same format and row count as in Strata's SQ-15 pack. But that is reading, not a test.
- **The pack built from `SQv2-20` has a correctness check only**, on Strata 0.2.23 builds of our own with the drafter off. Its speed was not measured. This repository's `v0.2.21` patch series builds an engine that cannot read it. The `v0.2.24` series (new in release `v1.3.0`) builds one that reads `SQv2-20` itself (it passed our correctness gate on that file), but the pack built from it has not been run on that series.
- **A `Q8_ROW` unembed is a different matter.** One of the packs I tried (T8-UQ8) stores the unembed in `Q8_ROW` instead of `S6_K`. Strata's Metal engine reads a full-size `Q8_ROW` unembed at the wrong offset; that needs draft PR [#7505](https://github.com/Niko1221/Strata/pull/7505) or an equivalent fix. The kit for that bug is [tools/strata-q8row-check](../strata-q8row-check/README.md). This script does not build that pack, and T8-U6 is not affected.
- **Two of the 39 patches do not apply to 8-bit matrices** (patches 3 and 15 of the series, the one-row BF16 kernel and the fused output projection, only cover 16-bit ones), so on this pack those matrices run Strata's stock 8-bit kernel. The `v0.2.24` series adds patch 40, the `Q8_ROW` twin of patch 15; patch 3 still has none. Beyond that, no kernel tuning has been done for the 8-bit formats.
- **A near-tie can swap one routed expert.** In the per-visit check on the measured pack, one cell out of 32,000 was far from stock because two experts were tied to within rounding; see the main README. That can happen on any pack.
- **Only these two sources.** The script is written for the two SQ-20 files with the digests above and refuses any other file. It makes no promise for later Strata releases.
- **Stale `.partial` files.** A build that stops (a failed check, a full disk, Ctrl-C) leaves its `.partial` file. The script never removes one, because it cannot know whose it is; delete them yourself.

## Credits and licence

**This script and this README** are MIT, like the rest of this repository ([LICENSE](../../LICENSE)).

- **Strata** (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors; notice in [patches/strata-0.2.21/LICENSE-STRATA](../../patches/strata-0.2.21/LICENSE-STRATA)): the pack format in both layouts, the `Q8_ROW` and `S6_K` formats and their kernels, the idea of an 8-bit trunk and a 6-bit unembed (its SQ-15 pack), and the `S6_K` encoder, which this script loads from your Strata checkout and does not copy. The `Q8_ROW` encoder here follows the `Q8_ROW` branch of `encode_q8_tensor` in Strata's `tools/squant/pipeline.py`.
- **The weights are not covered by this repository's licence.** Inkling 2 Mini belongs to Thinking Machines Lab (Apache-2.0 per Artificial Analysis; I did not check the model's own licence text). The pack you build is a re-encoding of those weights, as packed by Strata; this repository ships none of them.

The full list of sources is in [CREDITS.md](../../CREDITS.md).
