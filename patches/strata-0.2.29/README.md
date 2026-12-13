# Inkling Metal kernel patches for Strata v0.2.29

A series of **56 patches** to unmodified [Strata](https://github.com/Niko1221/Strata) `v0.2.29` (commit `3f72fa282604d2405e00a73c928c5076bc0c0df0`) that make the Inkling 2 Mini Metal engine (`strata-inkling`, engine version `0.1.77`) faster on Apple Silicon—and add an **opt-in batch-invariant parity switch** (`STRATA_INK_M_INVARIANT=1`) plus **opt-in multi-request serving scheduling and cross-slot shared-prefix caching**—with the model, the weight pack, the sampler, and Strata Control unchanged.

This series targets Strata `v0.2.29` and replaces the `v0.2.24` series on that base; do **not** apply both.

- **Patches 1–41 (kernel speed, always active):** the same 41 Metal speed patches carried forward from [`patches/strata-0.2.24/`](../strata-0.2.24/README.md) (Strata's Inkling Metal kernel directory did not change between `v0.2.24` and `v0.2.29`).
- **Patches 42–51 (opt-in parity switch):** gated behind `STRATA_INK_M_INVARIANT=1` (switch name from upstream [PR #7639](https://github.com/Niko1221/Strata/pull/7639) by HundredBillion).
- **Patches 52–53 (opt-in multi-request scheduling):** `STRATA_INK_DECODE_PRIORITY=k` / `STRATA_INK_DECODE_PRIORITY_MAX=M` (bounded decode steps between full prompt chunks; `STRATA_INK_PREFILL_CAP` must stay unset) and `STRATA_INK_SHORT_READ=S` (lets a short follow-up prompt of ≤ `S` unread tokens read ahead of a waiting long prompt, at most 4 consecutive short reads before servicing the long reader). Patch 52 updated its includes to fit `v0.2.29`'s new disk-cache and governor headers.
- **Patches 54–55 (opt-in cross-slot shared-prefix caching on Metal):** rewritten to fit `v0.2.29`'s picture-aware and parked-RAM/disk prefix caching (upstream `#7620`, whose parked RAM/disk backend is CUDA-only). With opt-in enabled (`STRATA_INK_PREFIX_COPY=1`), the longest usable matching prefix wins (ties prefer same slot, then clean cross-slot GPU copy, then parked RAM, then disk). Pinned copies cannot include picture rows. Without `STRATA_INK_PREFIX_COPY=1`, Metal does not advertise or allocate pinned checkpoints, so prompt reuse works as in stock `v0.2.29` (by code review and CPU tests; one-token decode output is still not bit-identical to stock because patches 1–41 reorder floating-point sums and pass an accuracy gate instead).
- **Patch 56:** opt-in `STRATA_INK_LOGIT_HASH=1` stderr diagnostic for native checkpoint parity checks (leave unset for serving or timing).

All 56 patches carry `Written-by:` trailers. Historical test-credit trailers refer to the originating tests on earlier bases, not sign-off on this `v0.2.29` port. Apply the patches in order (`0001`–`0056`).

## Multi-request and shared-prefix settings

For two concurrent agents (FP16 K/V, `--parallel 2`, `--chunk 512`, `--draft off`), put the engine knobs in your `strata serve` JSON config's **`"env"`** block:

```json
"env": {
  "STRATA_INK_M_INVARIANT": "1",
  "STRATA_INK_PREFILL_MIN_SLOT": "512",
  "STRATA_INK_DECODE_PRIORITY": "36",
  "STRATA_INK_DECODE_PRIORITY_MAX": "512",
  "STRATA_INK_SHORT_READ": "512",
  "STRATA_INK_PREFIX_COPY": "1"
}
```

Leave `STRATA_INK_PREFILL_CAP` unset on Metal. `STRATA_INK_DECODE_PRIORITY_MAX` caps how many overlap tokens get decode priority while another prompt reads—it does **not** cap your answer length.

**What is new on `v0.2.29`:** to turn on `v1.5`-style automatic shared-prefix caching, you now need **both** `STRATA_INK_PREFIX_COPY=1` in the engine `"env"` block above **and** `STRATA_INKLING_SHARED_PREFIX=1` in **`strata serve`'s own process environment** (Control reads it from its own environment, not from the JSON `"env"` block):

```bash
STRATA_INKLING_SHARED_PREFIX=1 strata serve --config /absolute/path/to/copied-config.json
```

Neither setting alone turns on automatic cross-slot sharing: the `v1.5` Control flag alone no longer activates Metal prefix copying, and the engine flag alone does not ask Control for automatic pins (though an explicit native/client pin can still use it). With no matching clean pinned prefix, a new request falls back to normal `v0.2.29` slot selection.

*(Benchmarking tip: Strata's default `answer_room` ends an Inkling reply's thinking early—keeping a quarter of `max_tokens`, at least 512 tokens and at most half, for the answer—when the request sets no thinking budget. For any benchmark that should not be cut this way, set `"answer_room": false` or an explicit thinking budget.)*

## Speed (2026-12-11)

Measured on an M3 Max (64 GB), comparing our patched `v0.2.29` binary (`e8632c6f…`, `STRATA_INK_M_INVARIANT=1`) against our **pristine source-built** Strata `v0.2.29` (`0.1.77`, switch off) with stock `SQ-20` (`v0.2.21`/`v0.2.22` file), 10 alternating AB/BA pairs per run on the native synthetic `--bench` (`--draft off`, FP16 K/V). *(Baseline note: `v1.4.0`'s headline baseline was the installed official Strata `0.1.72` binary; here each gain is against our own pristine `0.1.77` source build of `v0.2.29`. Don't be surprised if your installed Mac copy of Strata `v0.2.29`—or `v0.2.30`—reports Inkling engine `0.1.73`: upstream has not rebuilt the Mac Inkling engine since `v0.2.25`, so "stock" in these `v0.2.29` numbers means our source build rather than the shipped Mac binary.)* All three runs were measured on an otherwise idle Mac, but flagged noisy by our strict >1 MB outside-network rule—even in the 22:29–23:25 UTC runs with all our agents on hold (up to 37.7 MB in a counted pair of the engine+pack run and 43.6 MB in the kernels repeat; most likely scheduled background jobs on this Mac (a regular ~3–6 MB upload every 5 minutes and a 37–43 MB download about every 30 minutes, matching no benchmark activity); not yet confirmed). Every case except 8 requests at once in the 22:49 UTC repeat passed its own precision checks. Full tables in [docs/results.md](../../docs/results.md#the-patch-series-for-strata-v0229-v160).

- **Engine + pack headline (`SQ-20-T8-U6` vs pristine `v0.2.29` `SQ-20`, 22:29–22:49 UTC, 10 pairs):**
  - Short decode (128 tok, 1 req): **+80.9 %** (`40.86 → 73.90 tok/s`, SE 0.23 %)
  - 10k decode (1 req): **+77.5 %** (`38.08 → 67.59 tok/s`, SE 0.10 %)
  - 10k prefill (1 req): **+18.1 %** (`831.9 → 982.3 tok/s`, SE 0.03 %)
- **Kernels/engine only, same `SQ-20` pack (two 10-pair runs, 08:27–09:02 UTC / 22:49–23:25 UTC; 2/4/8-request rows include the parity switch's own effect; 8 requests speed only):**
  - Short decode (128 tok, 1 req): **+35.7 % / +35.9 %** (`40.83 → 55.42` / `40.81 → 55.46 tok/s`)
  - 10k decode (1 req): **+36.3 % / +36.4 %** (`38.13 → 51.97` / `38.10 → 51.95 tok/s`)
  - 10k prefill (1 req): **+18.0 % / +18.0 %** (`831.82 → 981.67` / `831.67 → 981.72 tok/s`)
  - 2 / 4 / 8 concurrent requests (128 tok, aggregate decode): **+20.9 / +21.0 %**, **+20.2 / +20.3 %**, **+17.3 / +15.4 %** *(22:49 UTC 8 requests at once **unstable**: failed its own SE/CV/halves checks)*

## What was checked on `v0.2.29`

- **Clean apply & reproducible build:** applying `0001`–`0056` with `git am` onto Strata `v0.2.29` (commit `3f72fa282604…`) reproduces tree `51abbef049e6d2d634abd7253c5198e3e8fcb7c6`. Two independent builds of that patched tree on the same host and toolchain gave the exact same `0.1.77` binary (`sha256` `e8632c6f7d351a9bd9030e64ae71fe1245153d5a527793c27df775358c655433`; our own patched build, not Strata's shipped engine). Build reproducibility is not a GPU correctness check.
- **CPU tests on tree `51abbef0…`:** CTest passed 10/10, upstream's shared-prefix suite passed 52/52 (with copying off and on), expanded prefix-copy tests passed 54/54, Metal static checks passed 18/18, and both standalone unit tests (decode priority and prefix-copy switch parsing) passed.
- **Native speed:** the three 10-pair runs above (engine+pack `T8-U6` headline at 22:29 UTC plus two same-`SQ-20` kernels runs at 08:27 UTC and 22:49 UTC; all flagged noisy for >1 MB outside network traffic—most likely scheduled background jobs on this Mac (~3–6 MB every 5 min and 37–43 MB every ~30 min, not yet confirmed)—every case except 8 requests at once at 22:49 UTC passing its own precision checks).
- **GPU correctness check of the published `v0.2.29` binary** (our build, `sha256` `e8632c6f…`, 2026-12-11, normal use, not timed):
  - **Frozen windows:** identical to our `v0.2.24` publication build in all 6 sampled cells (16 records each), with the switch off and on; the switch-on output equals one-token decoding.
  - **Slots:** 7 of 7 identical on both the `SQ-20` and `T8-U6` packs (instrumented build).
  - **Long-context rings (`T8-U6`):** 20k (633 rows) and 32k (1,008 rows) pass on the release binary.
  - **Prefix sharing (`STRATA_INK_PREFIX_COPY=1`, `T8-U6`):** 5 × 64 row hashes identical to cold reads; two clean cross-slot copies of 17,920 tokens.
  - **Agent-turn short-read and decode-priority answers (`T8-U6`):** accepted (decode priority `k = 36` matched `k = 0` on 10 of 10).
  - Not bit-identical to stock Strata `v0.2.29`: patches 1–41 reorder arithmetic and pass an accuracy gate instead (the strict comparison with stock is recorded for information); the accuracy gate against stock and GPQA/IFEval quality slice carry over from our `v0.2.24` series by this sampled equality and were not re-run. Three first attempts were stopped by our own test tooling, not by the build (a start-up guard refused one before any GPU job ran, one compared against the wrong baseline—stock instead of our `v0.2.24` release—and one parser didn't know a new log line); all three were fixed, reviewed, and recorded in our notes, and the saved prefix-sharing run was re-judged offline.

## What was not checked on `v0.2.29`

- **The accuracy gate against stock** (per-visit check, prefill byte-identity) and the **GPQA / IFEval quality slice** were run on `v0.2.24` only and were not re-run on `v0.2.29`.
- **20k / 40k long-context timings** and **multi-slot `T8-U6` timings** (the `v0.2.29` `T8-U6` headline above covers single-request short and 10k context).
- **The `v1.5` serving timings** (decode priority, short read, real-request shared prefix), beyond the GPU correctness checks above (which were not timed).
- **Cross-slot prefix copy combined with pictures or upstream's parked RAM/disk states on a real GPU backend** (CPU mock tests only; Metal does not implement parked RAM/disk states here).
- **The newer `SQv2-20` pack file** (what a fresh Strata `v0.2.29` install downloads; the speed check used the older `SQ-20` file).
- **`apply.sh` end to end** for this series, and running `v0.2.29` Control directly from a source checkout beyond a dry-run check.
- **DSpark**, **DFlash 2**, **FP8 K/V**, **M5 Max**, and other Macs (same limits as the `v0.2.24` series).

## Apply and build

On an Apple Silicon Mac with Xcode Command Line Tools (`clang`, Metal), `git`, and `cmake` (`ninja` is used automatically if installed), build in a fresh directory—never over a stock Strata install:

```bash
./apply.sh [path-to-Strata-checkout] [build-dir]
```

It clones Strata if the path does not exist, creates branch `inkling-tuned-0.2.29` at tag `v0.2.29`, applies `0001`–`0056` with `git am`, and builds `<build-dir>/strata-inkling` (default `<checkout>/build-inkling`, version `0.1.77`). Do not use `metal/build_mac.sh`—that builds a different test runner, not the `strata-inkling` serve engine. Point `"exe"` in a *copy* of your Strata `v0.2.29` (Control `0.1.77`) serve config at the absolute path of the built binary—your installed Mac Strata `v0.2.29` (or `v0.2.30`) app ships Control `0.1.77` with engine `0.1.73`, and a copy of its serve config still works fine with our `0.1.77` patched binary.

<details>
<summary>Manual apply and build commands (plus running Control from a source checkout)</summary>

```bash
set -eu
PATCHES="$PWD"
git clone --branch v0.2.29 https://github.com/Niko1221/Strata.git strata-v029-tuned
cd strata-v029-tuned
test "$(git rev-parse HEAD)" = 3f72fa282604d2405e00a73c928c5076bc0c0df0
git switch -c inkling-tuned-0.2.29
git -c user.name="Local builder" -c user.email="builder@localhost" am "$PATCHES"/[0-9][0-9][0-9][0-9]-*.patch
test "$(git rev-parse 'HEAD^{tree}')" = 51abbef049e6d2d634abd7253c5198e3e8fcb7c6
cmake -S engine/src/inkling2 -B build-inkling -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
  '-DCMAKE_CXX_FLAGS=-DINKLING_VERSION="\"0.1.77\"" -DINK_VERSION="\"0.1.77\""' \
  '-DCMAKE_OBJCXX_FLAGS=-DINKLING_VERSION="\"0.1.77\"" -DINK_VERSION="\"0.1.77\""'
cmake --build build-inkling --target strata-inkling
build-inkling/strata-inkling --version  # 0.1.77
```

If you run `v0.2.29` Control from the source checkout instead of an installed `v0.2.29` Strata app, launch `terminal/strata.py` using a Python environment with `terminal/requirements.txt` installed (and `STRATA_NO_HANDOVER=1` so it does not hand off to an older installed CLI):

```bash
STRATA_NO_HANDOVER=1 STRATA_INKLING_SHARED_PREFIX=1 "$STRATA_PY" \
  "$STRATA_V029/terminal/strata.py" serve --config /absolute/path/to/copied-config.json
```

</details>

## Licence and credits

Strata is MIT licensed, Copyright (c) 2026 Niko1221 and the Strata contributors ([LICENSE-STRATA](LICENSE-STRATA)). These patches modify Strata's source under the same MIT licence; Strata's copyright notice stays with them. Original kernel, parity, and serving authors are recorded in each patch's `Written-by:` trailer; see [CREDITS.md](../../CREDITS.md) for all upstream contributors (including HundredBillion's `#7639`, Starwaves1's `Q8_ROW` diagnosis, `althere-am`'s `#7584`, and upstream `#7620`'s slot cache) and AI contributor roles (Astra ported and built the check tools, Terra ran the `v0.2.29` timing and GPU checks, Opus 5.5 and Fable 5.2 reviewed, and Neon wrote the docs).
