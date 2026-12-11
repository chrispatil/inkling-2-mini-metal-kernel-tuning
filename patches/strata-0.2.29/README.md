# Inkling 2 Mini Metal patches for Strata v0.2.29

Apply these **56 patches**, in numerical order, to unmodified [Strata v0.2.29](https://github.com/Niko1221/Strata/tree/v0.2.29) (`3f72fa282604d2405e00a73c928c5076bc0c0df0`). This series replaces the v0.2.24 series; do **not** apply both. It changes the engine, not the model, pack, sampler or Control source.

**Validation status:** clean `git am` replays onto `v0.2.29` reproduced tree `51abbef049e6d2d634abd7253c5198e3e8fcb7c6`, and a clean rebuild matched the production `0.1.77` binary byte for byte (`sha256` `e8632c6f7d351a9bd9030e64ae71fe1245153d5a527793c27df775358c655433`). On that tree, CPU CTest passed 10/10, upstream prefix tests 52/52 with copying off and on, expanded copy tests 54/54, Metal source contracts 18/18, and both standalone unit tests passed. **[PENDING: GPU correctness check of the published v0.2.29 binary]** (do not infer output parity from the preliminary timing run below).

## Apply and build separately

On an Apple Silicon Mac with Git, CMake, Ninja and Apple command-line tools, either run `./apply.sh ./Strata ./build-inkling` from this patch directory (which clones Strata `v0.2.29`, creates branch `inkling-tuned-0.2.29`, applies all 56 patches, and builds `strata-inkling` with `LICENSE-STRATA` preserved), or run the steps by hand. Use a new destination; do not build over a stock Strata installation.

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
build-inkling/strata-inkling --version  # 0.1.77, stamped from engine/CMakeLists.txt
```

Use matching **Strata v0.2.29 Control (build 0.1.77)**. Point `exe` in a *copy* of a working serve config to the absolute path of `build-inkling/strata-inkling`. Keep the pack and tokenizer paths absolute. Do not use `metal/build_mac.sh`; that builds a different executable from the production serve engine. If using the source checkout for Control, run `terminal/strata.py` with Strata’s Python dependencies and handover disabled; do not assume a v0.2.24 CLI launches v0.2.29 Control.

## Multi-request settings

Use FP16 KV, `--parallel 2`, `--chunk 512` and `--draft off` for the v1.5-style settings. In the run config’s **engine `env`** block:

```json
{
  "STRATA_INK_M_INVARIANT": "1",
  "STRATA_INK_PREFILL_MIN_SLOT": "512",
  "STRATA_INK_DECODE_PRIORITY": "36",
  "STRATA_INK_DECODE_PRIORITY_MAX": "512",
  "STRATA_INK_SHORT_READ": "512",
  "STRATA_INK_PREFIX_COPY": "1"
}
```

Leave `STRATA_INK_PREFILL_CAP` unset on Metal. `M_INVARIANT` selects the single-row arithmetic order for the covered batch shapes; it does not make different prompt chunk boundaries identical. `PREFILL_MIN_SLOT=512` lets one of two readers use a full chunk. Decode priority permits up to 36 decode-only steps between reads while both need service. Its token cap bounds eligibility for those extra steps, **not** the length of the answer. Short-read priority favors tails of ≤512 unread tokens, with at most four such steps before a long reader gets a chunk. `STRATA_INK_LOGIT_HASH=1` is diagnostic only (full rows before sampling); leave it unset for serving or timing.

**The new requirement is `STRATA_INK_PREFIX_COPY=1` in the engine.** Without it Metal does not advertise or allocate pinned snapshots. For automatic pins, also set `STRATA_INKLING_SHARED_PREFIX=1` in the **Control process environment**:

```bash
STRATA_NO_HANDOVER=1 STRATA_INKLING_SHARED_PREFIX=1 "$STRATA_PY" \
  "$STRATA_V029/terminal/strata.py" serve --config /absolute/path/to/copied-config.json
```

Here `STRATA_PY` is a Python interpreter with v0.2.29 Control’s dependencies (`terminal/requirements.txt`), and `STRATA_V029` is the absolute path of the checkout. The v1.5 Control setting alone no longer activates Metal prefix sharing, and the engine setting alone does not request automatic pins. Control reads its switch from its own environment; putting it only in the JSON does not enable automatic pins. With the engine opt-in on, an explicit client/native pin can be used without Control’s automatic-pin setting. A matching clean pinned prefix is needed for a cross-slot copy. A new request with no eligible pin uses normal v0.2.29 selection.

## What changed in this port

- 0001–0041 are the Metal tuning series; 0042–0051 are the opt-in invariant changes. 0052–0053 still add bounded decode and short-read priority. 0052 now includes the v0.2.29 disk-cache and governor headers as well as its scheduler header.
- 0054 includes the Metal pinned-snapshot feature, the default-off capability check, and the updated CPU contract tests. 0055 integrates with v0.2.29’s picture-aware and parked-state machinery. With opt-in enabled, longest usable matching prefix wins; ties prefer same slot, clean cross-slot copy, parked RAM, then disk. Metal doesn’t implement the parked RAM/disk backend here. A pinned copy cannot include picture rows. 0055 includes destination parking, failure fallback, stale-pin invalidation and their regressions. 0056 keeps the opt-in full-logit hash. There are no tail fixup patches.
- Applying the mailboxes with plain `git am` on a fresh checkout reproduced the **entire Git tree**, `51abbef049e6d2d634abd7253c5198e3e8fcb7c6`. Git commit IDs may differ because commits were folded and `git am` records new committer metadata. The local release-check binary is the production 0.1.77 build, SHA-256 `e8632c6f7d351a9bd9030e64ae71fe1245153d5a527793c27df775358c655433`; this is an identity pin for that artifact, not an expectation for a different compiler or SDK. A clean CPU rebuild from a `git archive` of the trial tree matched that binary byte for byte on the original host/toolchain. CPU reproducibility is **not** a GPU correctness result. Historical test-credit trailers refer to the originating tests, not sign-off on this port.

## Preliminary speed (2026-12-11)

Measured on an M3 Max (64 GB), **kernels only, same SQ-20 pack**, `e8632c6f…` with `STRATA_INK_M_INVARIANT=1` vs pristine source-built Strata `v0.2.29` (`0.1.77`), 10 alternating AB/BA pairs on the native synthetic `--bench` (**preliminary; the run was flagged noisy (outside network traffic)**; full table in [docs/results.md](../../docs/results.md#the-patch-series-for-strata-v0229-v160)):

- Short decode (128 tok, 1 req): **+35.7 %** (`40.83 → 55.42 tok/s`)
- 10k decode (1 req): **+36.3 %** (`38.13 → 51.97 tok/s`)
- 10k prefill (1 req): **+18.0 %** (`831.82 → 981.67 tok/s`)
- 2 / 4 / 8 concurrent requests (128 tok, aggregate decode): **+20.9 % / +20.2 % / +17.3 %**

*(Benchmarking tip: Strata's default `answer_room` forces an Inkling answer at `max_tokens` minus a quarter when no thinking budget is set. Set `"answer_room": false` in your serve config for any unforced benchmark.)*

Credit: Niko1221 and Strata contributors for the MIT-licensed engine; original kernel, parity and serving authors are credited in the patch trailers. For the serving work and this port GPT-6.2 Astra implemented and staged, Claude Opus 5.5 designed and reviewed, Gemini 4 Neon reviewed the plans, and GPT-6.1 Terra performed the earlier GPU checks. See [CREDITS.md](../../CREDITS.md) for upstream contributors, including HundredBillion’s invariant-window work (`#7639`), Starwaves1’s `Q8_ROW` diagnosis, and upstream `#7620` (CUDA-only host-RAM slot cache).
