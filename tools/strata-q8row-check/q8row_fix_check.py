#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "zstandard"]
# ///
# MIT License. See the LICENSE file of this repository.
"""Check of the Q8_ROW stored-rows fix for Strata's Inkling Metal engine. Runs engine processes on the GPU, one at a time.

    q8row_fix_check.py --unfixed BIN --fixed BIN --sq20 SQ-20.strata --packs DIR --out DIR
                       [--oracle-unfixed BIN --oracle-fixed BIN] [--same PACK ...] [--spec] [--drafter dspark]

BIN is a strata-inkling binary: --unfixed built from the upstream revision, --fixed from the same revision plus the fix. DIR of
--packs holds the two test packs written by make_q8row_unembed_pack.py:
    UQ8P   SQ-20 with a Q8_ROW unembed of 201,024 stored rows (what a packer would write)
    UQ8    the same rows, 200,058 stored (the shape the unfixed logits kernels happen to read correctly)

Step A (only with --oracle-unfixed and --oracle-fixed: the two binaries built with the validation-only INK_HEAD_ORACLE patch):
    known hidden vectors through the unembed dispatches, compared on the host with the pack's rows.
    Expected: unfixed engine wrong on UQ8P and right on SQ-20 and UQ8; fixed engine right on all three.
Step B (the engine's own --dump-ref; forwards of 1, 4 and 32 tokens use the three Q8_ROW kernels mv1, mm8 and mm):
    fixed == unfixed byte for byte on SQ-20, on UQ8 and on every --same pack (give released packs here, for example SQ-15);
    fixed(UQ8P) == fixed(UQ8) byte for byte; unfixed(UQ8P) is far from unfixed(UQ8).
Step C (--spec; the engine's own --spec-check, which decodes 47 single tokens twice and then runs the drafter):
    fixed and unfixed engine print the same plain-logits fingerprint, speculative ids and draft counts on SQ-20 and the --same
    packs; the fixed engine prints the same on UQ8 and UQ8P; and some tokens were drafted (otherwise step C says nothing about
    the drafter). --drafter NAME sets STRATA_INK_DRAFTER for this step (upstream main keeps DSpark dormant on GPU backends;
    "dspark" asks for it by name). The unfixed engine on UQ8 is reported, not judged.

Exit code 0 only if every expectation held. The report (report.json in --out) lists each expectation and what was seen.
"""
import argparse, hashlib, json, os, re, struct, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACK_TOOL = HERE / "make_q8row_unembed_pack.py"


def stop(msg):
    print("STOP: " + msg, file=sys.stderr)
    sys.exit(2)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def pack_info(path):
    """Identity of a pack without reading it all: size, sha256 of the 4 KiB header frame (which holds every section's sha256), build name."""
    import zstandard as zstd
    path = Path(path)
    with open(path, "rb") as f:
        frame = f.read(4096)
        if frame[:8] != b"STRATA\x00\x01":
            stop(f"{path}: not a .strata file")
        off, n = struct.unpack_from("<QQ", frame, 0x10)
        f.seek(off)
        man = json.loads(zstd.ZstdDecompressor().decompress(f.read(n), max_output_size=1 << 30))
    return {"path": str(path), "bytes": path.stat().st_size, "header_sha256": hashlib.sha256(frame).hexdigest(), "build": man.get("build"),
            "hidden": man["config"]["text_config"]["hidden_size"], "section1_sha256": struct.unpack_from("<QQ32s", frame, 0x10 + 64)[2].hex()}


def read_dump(path):
    """A dense --dump-ref file: int32 n_tok, int32 V, int32 ids[n_tok], float32 logits[n_tok][V]. Returns (ids, logits memmap)."""
    with open(path, "rb") as f:
        n, v = struct.unpack("<ii", f.read(8))
        if n <= 0 or v <= 0 or Path(path).stat().st_size != 8 + 4 * n + 4 * n * v:
            stop(f"{path}: not a dense logits dump")
        ids = np.frombuffer(f.read(4 * n), "<i4")
    return ids, np.memmap(path, "<f4", "r", 8 + 4 * n, (n, v))


def compare(ref, cand):
    """Mean and max KL(ref || cand), top-1 agreement and max |difference| of two dumps of the same prompt."""
    ir, lr = read_dump(ref)
    ic, lc = read_dump(cand)
    if lr.shape != lc.shape or not np.array_equal(ir, ic):
        return {"mismatch": "ids or shape differ"}
    kl, agree, mx = [], 0, 0.0
    for s in range(0, lr.shape[0], 16):
        x, y = np.asarray(lr[s:s + 16], np.float64), np.asarray(lc[s:s + 16], np.float64)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return {"nonfinite": True}
        lx = x - x.max(-1, keepdims=True); lx -= np.log(np.exp(lx).sum(-1, keepdims=True))
        ly = y - y.max(-1, keepdims=True); ly -= np.log(np.exp(ly).sum(-1, keepdims=True))
        kl.extend((np.exp(lx) * (lx - ly)).sum(-1))
        agree += int((x.argmax(-1) == y.argmax(-1)).sum())
        mx = max(mx, float(np.abs(x - y).max()))
    return {"rows": len(kl), "kl_mean": round(float(np.mean(kl)), 4), "kl_max": round(float(np.max(kl)), 4), "top1_agree": agree / len(kl), "max_abs_diff": round(mx, 4)}


def tool(args, ok_codes=(0,)):
    r = subprocess.run(["uv", "run", str(PACK_TOOL), *map(str, args)], capture_output=True, text=True)
    if r.returncode not in ok_codes:
        stop(f"{PACK_TOOL.name} " + " ".join(map(str, args[:2])) + " failed:\n" + "\n".join((r.stdout + r.stderr).strip().splitlines()[-8:]))
    return r.returncode, r.stdout + r.stderr


def engine(a, binary, pack, extra, stem, env=None, draft_off=True):
    argv = [*a.wrap, str(binary), *map(str, extra), "--native", pack["path"], "--max-context", str(a.max_context), *(["--draft", "off"] if draft_off else [])]
    base = {k: v for k, v in os.environ.items() if not (k.startswith("INK_") or k.startswith("STRATA_"))}
    r = subprocess.run(argv, env={**base, **(env or {})}, capture_output=True, text=True)
    Path(str(stem) + ".out").write_text(r.stdout)
    Path(str(stem) + ".log").write_text(r.stderr)
    if not any(f"loaded {pack['path']} (build={pack['build']}," in ln for ln in r.stderr.splitlines() if "[ink_metal] loaded " in ln):
        stop(f"{Path(pack['path']).name} on {binary}: the engine did not report loading this pack; see {stem}.log")
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unfixed", required=True); ap.add_argument("--fixed", required=True)
    ap.add_argument("--oracle-unfixed"); ap.add_argument("--oracle-fixed")
    ap.add_argument("--sq20", required=True, help="the released SQ-20 pack the test packs were built from")
    ap.add_argument("--packs", required=True, help="directory with the two test packs")
    ap.add_argument("--same", nargs="*", default=[], help="other packs on which the fix must change nothing (for example the released SQ-15)")
    ap.add_argument("--ids", default=str(HERE / "prompt_ids.txt"), help="comma-separated prompt token ids")
    ap.add_argument("--chunks", nargs="+", type=int, default=[1, 4, 32])
    ap.add_argument("--spec", action="store_true", help="also step C"); ap.add_argument("--spec-n", type=int, default=48)
    ap.add_argument("--drafter", help="STRATA_INK_DRAFTER for step C")
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--out", required=True); ap.add_argument("--keep", action="store_true", help="keep the logits dumps (about 100 MB each)")
    ap.add_argument("--wrap", default="caffeinate -i", help="command prefix for every engine start ('' for none)")
    a = ap.parse_args(argv)
    a.wrap = a.wrap.split()
    if bool(a.oracle_unfixed) != bool(a.oracle_fixed):
        stop("give both --oracle-unfixed and --oracle-fixed, or neither")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bins = {"unfixed": a.unfixed, "fixed": a.fixed, **({"oracle_unfixed": a.oracle_unfixed, "oracle_fixed": a.oracle_fixed} if a.oracle_fixed else {})}
    rec = {"binaries": {k: {"path": str(v), "sha256": sha256(v)} for k, v in bins.items()}, "checks": []}
    for k, v in rec["binaries"].items():
        print(f"{k:15} {v['path']} (sha256 {v['sha256'][:12]})")
    P = {"SQ-20": pack_info(a.sq20), "UQ8": pack_info(Path(a.packs) / "Inkling-2-Mini-SQ-20-UQ8.strata"),
         "UQ8P": pack_info(Path(a.packs) / "Inkling-2-Mini-SQ-20-UQ8P.strata")}
    same = []
    for p in a.same:
        info = pack_info(p)
        same.append(info["build"] if info["build"] not in P else Path(p).stem)
        P[same[-1]] = info
    rec["packs"] = P
    # The engine's id parser accepts digits and commas only: a trailing newline in the file is "bad token id list". So the ids
    # are parsed here and written again, without one, to the file the engine is given.
    try:
        ids = [int(x) for x in Path(a.ids).read_text().replace(",", " ").split()]
    except ValueError:
        stop(f"{a.ids}: expected token ids separated by commas")
    if not ids:
        stop(f"{a.ids}: no token ids")
    n_ids = len(ids)
    ids_file = (out / "prompt_ids.txt").resolve()
    ids_file.write_text(",".join(map(str, ids)))

    def check(label, ok, detail=""):
        rec["checks"].append({"check": label, "ok": bool(ok), "detail": detail})
        print(("ok   " if ok else "FAIL ") + label + (f"  [{detail}]" if detail else ""))

    # A. the unembed on known hidden vectors
    if a.oracle_fixed:
        vec = out / "oracle_in.f32"
        tool(["oracle-input", vec, "--hidden", P["SQ-20"]["hidden"]])
        for side in ("unfixed", "fixed"):
            for name in ("SQ-20", "UQ8", "UQ8P"):
                d = out / "oracle" / side / name
                d.mkdir(parents=True, exist_ok=True)
                res = d / "out.bin"
                res.unlink(missing_ok=True)
                r = engine(a, bins["oracle_" + side], P[name], ["--dump-ref", d / "tmp.bin", "--prompt-ids", "1,2,3,4"], d / "engine",
                           env={"INK_HEAD_ORACLE": f"{vec},{res}"})
                (d / "tmp.bin").unlink(missing_ok=True)
                if r.returncode != 0 or not res.exists():
                    stop(f"oracle {side} {name}: engine exit {r.returncode} or no output file; see {d}/engine.log")
                code, txt = tool(["oracle-check", res, "--pack", P[name]["path"]], ok_codes=(0, 1))
                (d / "check.txt").write_text(txt)
                if "head oracle: " not in txt:
                    stop(f"oracle {side} {name}: the comparison did not run; see {d}/check.txt")
                n_fail, n_all = len(re.findall(r"^FAIL ", txt, re.M)), len(re.findall(r"^(?:ok  |FAIL) ", txt, re.M))
                exact = re.findall(r"one-hot at the (\w+) input, one row: .*?\((\d+) of (\d+) bit-equal", txt)
                want_ok = not (side == "unfixed" and name == "UQ8P")
                check(f"A. oracle, {side} engine, {name}: " + ("unembed rows addressed correctly" if want_ok else "wrong rows (this is the bug)"),
                      (code == 0) == want_ok,
                      f"{n_fail} of {n_all} comparisons fail; one-hot logits equal to the stored weight: " + ", ".join(f"{e[1]} of {e[2]} ({e[0]} input)" for e in exact))
                res.unlink()

    # B. the engine's own --dump-ref
    dumps = {}
    for side in ("unfixed", "fixed"):
        for name in ("SQ-20", *same, "UQ8", "UQ8P"):
            for chunk in a.chunks:
                d = out / "dump" / side / name
                d.mkdir(parents=True, exist_ok=True)
                f = d / f"c{chunk}.bin"
                r = engine(a, bins[side], P[name], ["--dump-ref", f, "--prompt-ids", f"@{ids_file}"], d / f"c{chunk}", env={"INK_DUMP_CHUNK": str(chunk)})
                if r.returncode != 0 or not f.exists():
                    stop(f"dump {side} {name} chunk {chunk}: engine exit {r.returncode}; see {d}/c{chunk}.log")
                if len(read_dump(f)[0]) != n_ids:
                    stop(f"{f}: not a dump of the {n_ids} prompt ids")
                dumps[(side, name, chunk)] = (f, sha256(f))
    for chunk in a.chunks:
        for name in ("SQ-20", *same, "UQ8"):
            x, y = dumps[("unfixed", name, chunk)], dumps[("fixed", name, chunk)]
            check(f"B. forwards of {chunk}: {name}, fixed engine == unfixed engine, byte for byte", x[1] == y[1], f"sha256 {x[1][:16]}" if x[1] == y[1] else str(compare(x[0], y[0])))
        x, y = dumps[("fixed", "UQ8", chunk)], dumps[("fixed", "UQ8P", chunk)]
        check(f"B. forwards of {chunk}: fixed engine, UQ8P == UQ8, byte for byte", x[1] == y[1], f"sha256 {x[1][:16]}" if x[1] == y[1] else str(compare(x[0], y[0])))
        st = compare(dumps[("unfixed", "UQ8", chunk)][0], dumps[("unfixed", "UQ8P", chunk)][0])
        check(f"B. forwards of {chunk}: unfixed engine, UQ8P is far from UQ8 (the bug in the logits)", st.get("nonfinite") or st.get("top1_agree", 1.0) < 0.5, json.dumps(st))
    if not a.keep:
        for f, _ in dumps.values():
            f.unlink()

    # C. the engine's own --spec-check
    if a.spec:
        spec = {}
        runs = [(s, n) for n in ("SQ-20", *same) for s in ("unfixed", "fixed")] + [("fixed", "UQ8"), ("fixed", "UQ8P"), ("unfixed", "UQ8")]
        for side, name in runs:
            d = out / "spec" / side / name
            d.mkdir(parents=True, exist_ok=True)
            r = engine(a, bins[side], P[name], ["--spec-check", a.spec_n, "--prompt-ids", f"@{ids_file}"], d / "spec",
                       env={"STRATA_SPEC_CHECK_QUICK": "1", **({"STRATA_INK_DRAFTER": a.drafter} if a.drafter else {})}, draft_off=False)
            m = re.search(r"\[spec-check\] steps=(\d+) \(fused (\d+), draft\+verify (\d+), single (\d+)\), drafted (\d+), emitted (\d+)", r.stdout)
            same_tok = re.search(r"speculative vs plain over \d+ tokens: (\w+)", r.stdout)
            fp = re.search(r"fingerprint \(plain logits \+ ids\) ([0-9a-f]{16})", r.stdout)
            fs = re.search(r"speculative ids fingerprint ([0-9a-f]{16})", r.stdout)
            if not (m and same_tok and fp and fs):            # recorded, so that steps A and B are still reported
                spec[(side, name)] = {"exit": r.returncode, "error": f"no result lines; see {d}/spec.out and spec.log", "tokens": None, "drafted": 0}
                print(f"     spec-check {side:8} {name:6} {spec[(side, name)]}")
                continue
            spec[(side, name)] = {"exit": r.returncode, "plain_fingerprint": fp.group(1), "speculative_ids": fs.group(1), "tokens": same_tok.group(1),
                                  "steps": int(m.group(1)), "fused": int(m.group(2)), "drafted": int(m.group(5)), "emitted": int(m.group(6))}
            print(f"     spec-check {side:8} {name:6} {spec[(side, name)]}")
        check("C. every --spec-check run printed its result lines", not any("error" in v for v in spec.values()),
              ", ".join(f"{s} {n}" for (s, n), v in spec.items() if "error" in v))
        rec["spec_check"] = {f"{s} {n}": v for (s, n), v in spec.items()}
        rec["drafter_env"] = a.drafter
        for name in ("SQ-20", *same):
            x, y = spec[("unfixed", name)], spec[("fixed", name)]
            check(f"C. {name}: fixed engine == unfixed engine (plain-logits fingerprint, speculative ids, draft counts)", x == y and x["tokens"] == "identical",
                  "" if x == y else f"{x} / {y}")
        x, y = spec[("fixed", "UQ8")], spec[("fixed", "UQ8P")]
        check("C. fixed engine: UQ8P and UQ8 give the same fingerprints and draft counts", x == y and x["tokens"] == "identical", "" if x == y else f"{x} / {y}")
        drafted = sum(v["drafted"] for v in spec.values())
        check("C. a drafter ran (some tokens were drafted)", drafted > 0, f"{drafted} tokens drafted over {len(spec)} runs")
    fail = [c for c in rec["checks"] if not c["ok"]]
    rec["verdict"] = "FAIL" if fail else "PASS"
    (out / "report.json").write_text(json.dumps(rec, indent=1))
    print(f"q8row fix check: {rec['verdict']} ({len(rec['checks']) - len(fail)} of {len(rec['checks'])} expectations held); report {out / 'report.json'}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
