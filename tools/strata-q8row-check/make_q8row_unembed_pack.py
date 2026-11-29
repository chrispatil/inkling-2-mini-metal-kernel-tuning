#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "zstandard"]
# ///
# MIT License. See the LICENSE file of this repository.
"""Test packs for the Q8_ROW unembed offset bug in Strata's Inkling Metal engine. CPU only.

    make_q8row_unembed_pack.py build  --src SQ-20.strata --out-dir DIR      write the two test packs
    make_q8row_unembed_pack.py verify PACK --src SQ-20.strata               re-read a built pack against the source
    make_q8row_unembed_pack.py oracle-input FILE                            hidden vectors for the INK_HEAD_ORACLE hook
    make_q8row_unembed_pack.py oracle-check FILE --pack PACK                compare the hook's output with the pack's rows

A test pack is Strata's Inkling-2-Mini-SQ-20.strata with one tensor changed: model.llm.unembed.weight, BF16 in the source, is
re-encoded as Q8_ROW. Every other byte of section 1 and sections 3, 4 and 5 are copied; the manifest gets the new tensor index.

    Inkling-2-Mini-SQ-20-UQ8P.strata   Q8_ROW unembed with the tensor's own 201,024 rows (the padded vocabulary)
    Inkling-2-Mini-SQ-20-UQ8.strata    the same rows, only the first 200,058 stored (the unpadded vocabulary)

Q8_ROW is "[rows float32 scales][rows * K int8]". Per row: scale = max|w| / 127 (at least 1e-12), q = clip(rint(w / scale),
-127, 127), and the engine computes y = scale * sum(q * x). The encoder below is the Q8_ROW branch of Strata's
tools/squant/pipeline.py (encode_q8_tensor), written in numpy.

The source pack is opened read-only and is never modified. The output directory must not be the source's directory.
"""
import argparse, fcntl, hashlib, json, os, struct, sys, time
from pathlib import Path

import numpy as np
import zstandard as zstd

# The source these packs are defined for: the SQ-20 pack that ships with Strata 0.2.21 (4 KiB-aligned layout).
SRC_BYTES = 19_346_685_952
SRC_FILE_SHA256 = "0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97"      # Strata's published digest
SRC_HEADER_SHA256 = "4ce820b4e322beb217368ab8869076218eb29f43ea277a5bdbe3a3fb2d36b125"    # sha256 of the 4 KiB header frame
MAGIC = b"STRATA\x00\x01"
PAGE = 4096
ENTRY = "<QQ32sIIQ"
UNEMBED = "model.llm.unembed.weight"
CHUNK = 1 << 24
ORACLE_N = 12
VARIANTS = {"padded": "SQ-20-UQ8P", "unpadded": "SQ-20-UQ8"}


def read_header(path):
    with open(path, "rb") as f:
        frame = f.read(PAGE)
    if frame[:8] != MAGIC:
        sys.exit(f"{path}: not a .strata file")
    flags, profile, nsec = struct.unpack_from("<IHH", frame, 8)
    secs = [dict(zip(("offset", "bytes", "sha256", "id", "flags", "reserved"), struct.unpack_from(ENTRY, frame, 0x10 + 64 * i))) for i in range(nsec)]
    return frame, secs


def tensors_of(man):
    """Section 1 tensors in file order."""
    return sorted(list(man["trunk_tensors"]) + list(man.get("dspark_tensors", [])), key=lambda t: t["offset"])


def bf16_to_f32(raw):
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)


class Pack:
    def __init__(self, path):
        self.path = Path(path)
        self.frame, self.secs = read_header(path)
        self.f = open(path, "rb")
        comp = os.pread(self.f.fileno(), self.secs[0]["bytes"], self.secs[0]["offset"])
        try:
            self.man = json.loads(zstd.ZstdDecompressor().decompress(comp, max_output_size=1 << 30))
        except Exception as e:
            sys.exit(f"{path}: the manifest (section 0) cannot be read: {e}")
        self.s1 = self.secs[1]["offset"]
        self.header_sha256 = hashlib.sha256(self.frame).hexdigest()
        self.size = self.path.stat().st_size

    def raw(self, t, off=0, n=None):
        n = t["bytes"] - off if n is None else n
        b = os.pread(self.f.fileno(), n, self.s1 + t["offset"] + off)
        if len(b) != n:
            raise OSError(f"{self.path}: short read in {t['name']} ({len(b)} of {n} bytes)")
        return b

    def section_sha256(self, i):
        s, h, done = self.secs[i], hashlib.sha256(), 0
        while done < s["bytes"]:
            b = os.pread(self.f.fileno(), min(CHUNK, s["bytes"] - done), s["offset"] + done)
            if not b:
                raise OSError(f"{self.path}: section {i} ends {s['bytes'] - done} bytes early")
            h.update(b)
            done += len(b)
        return h.digest()

    def unembed(self):
        return next(t for t in self.man["trunk_tensors"] if t["name"] == UNEMBED)


def q8row_encode(w):
    w = np.asarray(w, np.float32)
    scale = np.maximum(np.abs(w).max(axis=1, keepdims=True) / np.float32(127.0), np.float32(1e-12)).astype(np.float32)
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return scale[:, 0].copy(), q


def encode_unembed(src, t, rows, chunk_rows=4096):
    """The first `rows` rows of the BF16 unembed as Q8_ROW bytes: the scales of all rows, then the int8 rows."""
    k = t["shape"][1]
    scales, body = [], []
    for a in range(0, rows, chunk_rows):
        nr = min(chunk_rows, rows - a)
        sc, q = q8row_encode(bf16_to_f32(src.raw(t, a * k * 2, nr * k * 2)).reshape(nr, k))
        scales.append(sc.astype("<f4").tobytes())
        body.append(q.tobytes())
    return b"".join(scales) + b"".join(body)


def stored_rows(man, variant):
    cfg = man["config"]["text_config"]
    return cfg["vocab_size"] if variant == "padded" else cfg["unpadded_vocab_size"]


def check_source(src, a):
    if a.any_source:
        print(f"note: --any-source: {src.path} is not checked against the pinned SQ-20 pack; results for other sources are untested", file=sys.stderr)
    elif src.header_sha256 != SRC_HEADER_SHA256 or src.size != SRC_BYTES:
        sys.exit(f"{src.path}: not the SQ-20 pack these test packs are defined for ({SRC_BYTES} bytes, header sha256 {SRC_HEADER_SHA256[:16]}..., "
                 f"file sha256 {SRC_FILE_SHA256[:16]}...). --any-source overrides.")
    t = src.unembed()
    if t["format"] != "BF16" or "test_pack" in src.man:
        sys.exit(f"{src.path}: the unembed must be BF16 in an unmodified pack (it is {t['format']})")


def record(src, variant):
    """The record a test pack's manifest carries (no time, so two builds of one source give the same manifest)."""
    return {"tool": "strata-q8row-check/make_q8row_unembed_pack.py", "unembed": "Q8_ROW", "rows_stored": variant,
            "source": src.path.name, "source_bytes": src.size, "source_header_sha256": src.header_sha256,
            "source_section1_sha256": src.secs[1]["sha256"].hex(),
            "note": "test pack for the Q8_ROW unembed offset bug; not a Strata release"}


def pad_to(f, align):
    r = f.tell() % align
    if r:
        f.write(b"\0" * (align - r))
    return f.tell()


def build_one(src, variant, out_dir, force):
    name = VARIANTS[variant]
    out = out_dir / f"Inkling-2-Mini-{name}.strata"
    tmp = out.with_suffix(".partial")
    if out.exists() and not force:
        sys.exit(f"{out} exists (--force to overwrite)")
    tmp.unlink(missing_ok=True)
    man, t0 = src.man, time.time()
    rows = stored_rows(man, variant)
    new_index, new_secs = {}, {}
    with open(tmp, "xb") as f:
        fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)            # keep 19 GB of copies out of the page cache (macOS)
        f.write(b"\0" * PAGE)
        s1_off, h1, hs, pos, spos = f.tell(), hashlib.sha256(), hashlib.sha256(), 0, 0
        for t in tensors_of(man):                               # tensors in the source's order, each at a 16-byte boundary
            if t["offset"] != spos:
                sys.exit(f"source tensor {t['name']} does not start where the previous one ends")
            if pos % 16:
                pad = b"\0" * (16 - pos % 16)
                f.write(pad); h1.update(pad); pos += len(pad)
            if t["name"] == UNEMBED:
                raw = encode_unembed(src, t, rows)
                done = 0
                while done < t["bytes"]:
                    b = src.raw(t, done, min(CHUNK, t["bytes"] - done)); hs.update(b); done += len(b)
                f.write(raw); h1.update(raw)
                new_index[t["name"]] = dict(format="Q8_ROW", shape=[rows, t["shape"][1]], offset=pos, bytes=len(raw))
                pos += len(raw)
            else:
                done = 0
                while done < t["bytes"]:
                    b = src.raw(t, done, min(CHUNK, t["bytes"] - done))
                    f.write(b); h1.update(b); hs.update(b); done += len(b)
                new_index[t["name"]] = dict(format=t["format"], shape=t["shape"], offset=pos, bytes=t["bytes"])
                pos += t["bytes"]
            spos += t["bytes"]
        if spos != src.secs[1]["bytes"] or hs.digest() != src.secs[1]["sha256"]:
            sys.exit("section 1 of the source does not match the hash in its header; stopping")
        new_secs[1] = (s1_off, pos, h1.digest())
        for s in sorted((s for s in src.secs if s["id"] in (2, 3, 4, 5) and s["bytes"]), key=lambda s: s["offset"]):
            off, h, done = pad_to(f, PAGE), hashlib.sha256(), 0      # the other sections byte for byte, in the source's order
            while done < s["bytes"]:
                b = os.pread(src.f.fileno(), min(CHUNK, s["bytes"] - done), s["offset"] + done)
                if not b:
                    sys.exit("source pack is shorter than its header says")
                h.update(b); f.write(b); done += len(b)
            if h.digest() != s["sha256"]:
                sys.exit(f"section {s['id']} of the source does not match the hash in its header; stopping")
            new_secs[s["id"]] = (off, s["bytes"], h.digest())
        m2 = json.loads(json.dumps(man))
        for key in ("trunk_tensors", "dspark_tensors"):
            for t in m2.get(key, []):
                t.update(new_index[t["name"]])
        m2["build"] = name
        m2["section1_bytes"] = pos
        m2["test_pack"] = record(src, variant)
        comp = zstd.ZstdCompressor(level=6).compress(json.dumps(m2, separators=(",", ":")).encode("utf-8"))
        off = pad_to(f, PAGE)
        f.write(comp)
        new_secs[0] = (off, len(comp), hashlib.sha256(comp).digest())
        pad_to(f, PAGE)
        frame = bytearray(src.frame)                             # the source's header frame with new section entries
        for i, s in enumerate(src.secs):
            o, n, d = new_secs.get(s["id"], (0, 0, hashlib.sha256(b"").digest()))
            struct.pack_into(ENTRY, frame, 0x10 + 64 * i, o, n, d, s["id"], s["flags"], s["reserved"])
        f.seek(0)
        f.write(frame)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out)
    print(f"wrote {out} ({out.stat().st_size} bytes, {rows} unembed rows stored, section 1 sha256 {new_secs[1][2].hex()}) in {time.time() - t0:.0f} s")


def cmd_build(a):
    src = Pack(a.src)
    check_source(src, a)
    out_dir = Path(a.out_dir).expanduser().resolve()
    if out_dir == src.path.resolve().parent:
        sys.exit("--out-dir is the source pack's directory; choose another one")
    out_dir.mkdir(parents=True, exist_ok=True)
    for variant in (["padded", "unpadded"] if a.rows == "both" else [a.rows]):
        build_one(src, variant, out_dir, a.force)
    return 0


def cmd_verify(a):
    """Checks a built pack against the source and the variant its build name stands for, not against what it says about itself."""
    src, new = Pack(a.src), Pack(a.pack)
    check_source(src, a)
    variant = {v: k for k, v in VARIANTS.items()}.get(new.man.get("build")) or sys.exit(f"{a.pack}: build {new.man.get('build')!r} is not a test pack of this tool")
    rows, bad = stored_rows(src.man, variant), []
    frame = bytearray(new.frame)
    frame[0x10:0x10 + 64 * len(src.secs)] = src.frame[0x10:0x10 + 64 * len(src.secs)]
    if bytes(frame) != src.frame:
        bad.append("header bytes outside the section table differ from the source")
    for i, (s, o) in enumerate(zip(new.secs, src.secs)):
        if (s["id"], s["flags"], s["reserved"]) != (o["id"], o["flags"], o["reserved"]):
            bad.append(f"section entry {i}: id, flags or reserved field changed")
        if s["bytes"] and (s["offset"] % PAGE or s["offset"] + s["bytes"] > new.size or new.section_sha256(i) != s["sha256"]):
            bad.append(f"section {i}: misplaced, or its sha256 differs from the header")
        if s["id"] in (2, 3, 4, 5) and (s["bytes"], s["sha256"]) != (o["bytes"], o["sha256"]):
            bad.append(f"section {s['id']} is not the source's")
    allow = ("trunk_tensors", "dspark_tensors", "build", "section1_bytes", "test_pack")
    if {k: v for k, v in new.man.items() if k not in allow} != {k: v for k, v in src.man.items() if k not in allow}:
        bad.append("manifest fields other than the tensor index, build, section1_bytes and test_pack differ from the source")
    if new.man.get("test_pack") != record(src, variant):
        bad.append("the test_pack record is not the one this source and variant imply")
    ta, tb = tensors_of(src.man), tensors_of(new.man)
    if [t["name"] for t in ta] != [t["name"] for t in tb]:
        bad.append("tensor names or their order differ from the source")
    else:
        end = n_same = 0
        for x, y in zip(ta, tb):
            if y["offset"] % 16 or y["offset"] < end or y["offset"] + y["bytes"] > new.secs[1]["bytes"]:
                bad.append(f"{y['name']}: overlaps, is not 16-byte aligned or is outside section 1")
                break
            end = y["offset"] + y["bytes"]
            if x["name"] != UNEMBED:
                if (x["format"], x["shape"], x["bytes"]) != (y["format"], y["shape"], y["bytes"]) or src.raw(x) != new.raw(y):
                    bad.append(f"{x['name']}: changed")
                else:
                    n_same += 1
                continue
            k = x["shape"][1]
            if (y["format"], y["shape"], y["bytes"]) != ("Q8_ROW", [rows, k], rows * 4 + rows * k):
                bad.append(f"unembed: index entry is not Q8_ROW [{rows}, {k}]")
            elif new.raw(y) != encode_unembed(src, x, rows):
                bad.append("unembed: bytes are not the Q8_ROW encoding of the source rows")
        if end != new.man.get("section1_bytes") or end != new.secs[1]["bytes"]:
            bad.append("section1_bytes does not match the last tensor's end")
        print(f"{a.pack}: build {new.man.get('build')}, {rows} unembed rows stored, {n_same} other tensors byte-identical to the source, "
              f"section 1 sha256 {new.secs[1]['sha256'].hex()}")
    for b in bad:
        print("FAIL: " + b)
    print("verify: " + ("FAIL" if bad else "ok"))
    return 1 if bad else 0


# ---------------------------------------------------------------- the unembed oracle

def oracle_vectors(d):
    """One-hot at the first and at the last input, then ten dense random vectors."""
    h = np.zeros((ORACLE_N, d), np.float32)
    h[0, 0] = 1.0
    h[1, d - 1] = 1.0
    h[2:] = np.random.default_rng(20261128).standard_normal((ORACLE_N - 2, d)).astype(np.float32)
    return h


def unembed_rows(pack, rows):
    """float32 [len(rows), K] of the pack's unembed, decoded one value at a time from the layout (not with the encoder)."""
    t = pack.unembed()
    n, k = t["shape"]
    if t["format"] == "BF16":
        return np.stack([bf16_to_f32(pack.raw(t, r * k * 2, k * 2)) for r in rows])
    if t["format"] == "Q8_ROW":
        sc = np.array([struct.unpack("<f", pack.raw(t, 4 * r, 4))[0] for r in rows], np.float32)
        q = np.stack([np.frombuffer(pack.raw(t, 4 * n + r * k, k), np.int8) for r in rows])
        return q.astype(np.float32) * sc[:, None]
    sys.exit(f"unembed format {t['format']} is not handled by this check")


def unembed_column(pack, col, v):
    """float32 [v]: input `col` of the first v unembed rows."""
    t = pack.unembed()
    n, k = t["shape"]
    base = pack.s1 + t["offset"]
    if t["format"] == "BF16":
        u = np.array(np.memmap(pack.path, "<u2", "r", base, (n, k))[:v, col])
        return (u.astype(np.uint32) << 16).view(np.float32)
    if t["format"] == "Q8_ROW":
        sc = np.frombuffer(pack.raw(t, 0, 4 * v), "<f4")
        return np.array(np.memmap(pack.path, np.int8, "r", base + 4 * n, (n, k))[:v, col]).astype(np.float32) * sc
    sys.exit(f"unembed format {t['format']} is not handled by this check")


def cmd_oracle_input(a):
    oracle_vectors(a.hidden).tofile(a.file)
    print(f"wrote {a.file}: {ORACLE_N} vectors of {a.hidden}")
    return 0


def cmd_oracle_check(a):
    """The one-hot vectors pick out single weights, so their logits must be the stored weights of every row: any error in where
    the engine looks for a row shows there. The dense vectors are checked at the first two, the last two and 60 other rows."""
    pack = Pack(a.pack)
    data = Path(a.file).read_bytes()
    if data[:8] != b"INKHEAD1":
        sys.exit(f"{a.file}: not an oracle output file")
    v, d, n, n4, fmt_id = struct.unpack_from("<5i", data, 8)
    cfg = pack.man["config"]["text_config"]
    if (v, d, n) != (cfg["unpadded_vocab_size"], cfg["hidden_size"], ORACLE_N) or len(data) != 28 + 4 * ((2 * n + n4) * v + n + n4):
        sys.exit(f"{a.file}: header (V {v}, D {d}, n {n}) or size does not fit this pack and the {ORACLE_N} oracle vectors")
    bad = []
    ok = lambda label, cond: (print(("ok   " if cond else "FAIL ") + label), bad.append(label) if not cond else None)
    f32 = lambda off, rows: np.frombuffer(data, "<f4", rows * v, off).reshape(rows, v)
    one, m4, mall = f32(28, n), f32(28 + 4 * n * v, n4), f32(28 + 4 * (n + n4) * v, n)
    am = np.frombuffer(data, "<i4", n + n4, 28 + 4 * (2 * n + n4) * v)
    h = oracle_vectors(d)
    ok("all engine logits are finite", bool(np.isfinite(one).all() and np.isfinite(m4).all() and np.isfinite(mall).all()))
    rows = sorted({0, 1, v - 2, v - 1, *np.random.default_rng(7).integers(2, v - 2, 60).tolist()})
    w = unembed_rows(pack, rows)
    t = pack.unembed()
    print(f"{pack.path.name}: unembed {t['format']}, {t['shape'][0]} rows stored, {v} used; engine format id {fmt_id}")
    for name, col, vec in (("first input", 0, 0), ("last input", d - 1, 1)):
        want = unembed_column(pack, col, v)
        # The one-row kernel works in float32 and must give the stored weight exactly. The multi-row kernels go through half floats:
        # a weight below the smallest normal half (6.1e-5) is rounded to a multiple of 2^-24, so allow one such step.
        for label, got, atol in (("one row", one[vec], 1e-9), ("4 rows", m4[vec], 6e-8), (f"{n} rows", mall[vec], 6e-8)):
            exact = int(((got.view(np.uint32) == want.view(np.uint32)) | ((got == 0) & (want == 0))).sum())
            close = np.abs(got - want) <= 1e-3 * np.abs(want) + atol
            ok(f"one-hot at the {name}, {label}: the logit of every row is its stored weight ({exact} of {v} bit-equal; "
               f"worst |diff| {float(np.abs(got - want).max()):.3g})", bool(close.all()))
        if am[vec] >= 0:
            top = np.sort(want)[-2:]
            ok(f"one-hot at the {name}: fused argmax {int(am[vec])} is the largest stored weight's row {int(want.argmax())}",
               top[0] == top[1] or int(am[vec]) == int(want.argmax()))
            if vec < n4:
                ok(f"one-hot at the {name}: fused argmax of {n4} rows gives the same row", top[0] == top[1] or int(am[n + vec]) == int(want.argmax()))
    exp = w.astype(np.float64) @ h[2:].astype(np.float64).T
    lim = np.abs(w).astype(np.float64) @ np.abs(h[2:]).astype(np.float64).T
    for label, got, tol, sel in (("one row", one[2:], 1e-5, slice(None)), ("4 rows", m4[2:], 2e-3, slice(0, n4 - 2)), (f"{n} rows", mall[2:], 2e-3, slice(None))):
        err = np.abs(got[:, rows].T.astype(np.float64)[:, sel] - exp[:, sel]) / lim[:, sel]
        ok(f"dense vectors, {label}: {len(rows)} rows agree with the scalar dot (worst error {float(err.max()):.2e} of sum|w x|, limit {tol})", bool((err <= tol).all()))
    for i in range(2, n):
        if am[i] < 0:
            continue
        top = np.sort(one[i])[-2:]
        clear = top[1] - top[0] > 1e-4 * max(1.0, abs(float(top[1])))
        ok(f"dense vector {i}: fused argmax {int(am[i])} is the argmax of the full logits {int(one[i].argmax())}" + ("" if clear else " (near tie: not checked)"),
           (not clear) or int(am[i]) == int(one[i].argmax()))
    print("head oracle: " + ("FAIL" if bad else "ok"))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--src", required=True); b.add_argument("--out-dir", required=True)
    b.add_argument("--rows", choices=["both", "padded", "unpadded"], default="both"); b.add_argument("--force", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("pack"); v.add_argument("--src", required=True)
    for p in (b, v):
        p.add_argument("--any-source", action="store_true", help="accept a source other than the pinned SQ-20 pack (untested)")
    i = sub.add_parser("oracle-input")
    i.add_argument("file"); i.add_argument("--hidden", type=int, default=2304)
    c = sub.add_parser("oracle-check")
    c.add_argument("file"); c.add_argument("--pack", required=True)
    a = ap.parse_args(argv)
    return {"build": cmd_build, "verify": cmd_verify, "oracle-input": cmd_oracle_input, "oracle-check": cmd_oracle_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
