#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "zstandard>=0.22"]
# ///
# MIT License. See the LICENSE file of this repository.
"""SQ-20-T8-U6: Inkling 2 Mini's SQ-20 weight pack with the attention matrices in 8 bits and the unembed in 6 bits. CPU only.

    make_t8_pack.py build  --src SQ-20-FILE --strata STRATA_CHECKOUT --out-dir DIR      write the new pack and a build report
    make_t8_pack.py verify PACK --src SQ-20-FILE --strata STRATA_CHECKOUT               check a built pack, byte by byte

SQ-20-FILE is the SQ-20 pack you have: Inkling-2-Mini-SQ-20.strata (Strata 0.2.21 and 0.2.22) or Inkling-2-Mini-SQv2-20.strata
(Strata 0.2.23). No other file is accepted. The new pack is that file with 145 tensors re-encoded:

    Q8_ROW   the six attention matrices (wq_du, wk_dv, wv_dv, wr_du, wo_ud, gate_attn) of all 24 layers: 144 tensors, BF16 in the source
    S6_K     model.llm.unembed.weight, BF16 in the source

Everything else is kept exactly as in the source, in the source's own layout: every other tensor of section 1 (the embedding,
every F32 tensor, DSpark's weights), anything section 1 holds after its tensors, and sections 3, 4 and 5 (section 4 holds the MoE
experts). The manifest gets the new tensor index and a `t8` record that says what was done.

The two SQ-20 files hold the same model (all 646 model tensors are byte-identical) but not the same DSpark drafter (its 54
tensors differ), and SQv2-20 has another layout and five more tables. So the two outputs are two different files with the same
model weights. The script checks that: each re-encoded tensor must have the sha256 of that tensor in the pack the README's
numbers were measured on (t8-u6-tensors.sha256, next to this script), and the 501 model tensors it copies must hash to SQ-20's.

Q8_ROW is "[rows float32 scales][rows * K int8]": all scales first, then all rows. Per row: scale = max|w| / 127 (at least 1e-12),
q = clip(rint(w / scale), -127, 127), and the engine computes y = scale * sum(q * x). The encoder below is the Q8_ROW branch of
Strata's tools/squant/pipeline.py (encode_q8_tensor), written in numpy. The S6_K encoder is not copied here: it is imported from
the Strata checkout given with --strata (tools/squant/codecs.py, encode_sk), and only if that file has the sha256 below.

The source pack is opened read-only. Output goes to new files that are created exclusively and then renamed to their final names;
nothing is ever written through an existing name. The output directory must not be the source's directory.

Exit status. build: 0 written; 1 a check failed while building (the unfinished file is left under a .partial name); 2 it could
not start (usage, a file that is missing or not accepted, a busy or occupied output folder). verify: 0 the pack is what build
writes; 1 it is not; 2 the check could not be made (usage, a file that is missing or not accepted); 3 the pack matches every
pinned digest, but this machine re-encodes some tensor to other bytes.
"""
import argparse, fcntl, hashlib, json, os, re, secrets, struct, sys, time, types
from pathlib import Path

import numpy as np
import zstandard as zstd

# The two sources this tool is defined for. Size and file digest are Strata's own (terminal/strata_control/inkling_family.py at
# v0.2.23: FILES and LEGACY_FILES); `header` is the sha256 of the pack's first 4 KiB; `table` is where the section table starts in
# that frame and `page` what sections are aligned to (the 4 KiB and the 16 KiB layout). `section1` is section 1 of this tool's
# output for that source (bytes, sha256). For SQ-20 it is also section 1 of the pack the README's numbers were measured on.
SOURCES = {
    "SQ-20": dict(file="Inkling-2-Mini-SQ-20.strata", bytes=19_346_685_952, table=0x10, page=4096,
                  sha256="0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97",
                  header="4ce820b4e322beb217368ab8869076218eb29f43ea277a5bdbe3a3fb2d36b125",
                  out="Inkling-2-Mini-SQ-20-T8-U6.strata",
                  section1=(2_459_207_104, "ba91af254b8be5ac1e706705a371608c4bfe346b84e2311227b8ed93d1f013b7")),
    "SQv2-20": dict(file="Inkling-2-Mini-SQv2-20.strata", bytes=19_374_768_128, table=0x20, page=16384,
                    sha256="429671f8eb5b50e593856e6eb82ebb7da9d1f07e99b553438b196f72cc86a6d6",
                    header="8c6372bdf92d75f3892d6444dd1dada08ffa650777526e75ec3048c357bee7d2",
                    out="Inkling-2-Mini-SQv2-20-T8-U6.strata",
                    section1=(2_459_992_064, "3ff5d92c4303564d44520305074d12d9b08dcfdf07c7a86e44f4f08ef1f83e28")),
}
# What makes both outputs "the measured model weights": the sha256 of each of the 145 re-encoded tensors in the measured pack is in
# t8-u6-tensors.sha256, and this is the sha256 over the 501 other model tensors (manifest list trunk_tensors) in file order, which
# are the same bytes in SQ-20, in SQv2-20 and in the measured pack.
PINS = Path(__file__).resolve().with_name("t8-u6-tensors.sha256")
OTHER_MODEL_TENSORS = (501, "98b23362635fc2a88a48a91b945c4648ec6942ab6642cef22ff5bbd91cac6111")
# tools/squant/codecs.py, the same file at Strata v0.2.21, v0.2.22, v0.2.23 and main at 8db8753d5. No other version is imported.
CODECS_SHA256 = "9a3529c946771e3a54ff0bfeeb41f1aa8207efc0634cb2f1f1bc0acc82238392"
BUILD = "SQ-20-T8-U6"
MAGIC = b"STRATA\x00\x01"
ENTRY = "<QQ32sIIQ"
NSEC = 6
TRUNK_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.attn\.(wq_du|wk_dv|wv_dv|wr_du|wo_ud|gate_attn)\.weight$")
UNEMBED = "model.llm.unembed.weight"
S6_BLOCK = 198              # bytes of one 256-weight superblock in S6_K
CHUNK = 1 << 24
MANIFEST_MAX = 1 << 20      # a compressed manifest is about 11 KB; anything above this is refused before it is read
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
ZSTD_WINDOW_MAX = 1 << 23


def die(msg):
    """Could not start or could not make the check: status 2, like a usage error."""
    print(msg, file=sys.stderr)
    sys.exit(2)


# ---------------------------------------------------------------- the source pack

def tensors_of(man):
    """Section 1 tensors in file order."""
    return sorted(list(man["trunk_tensors"]) + list(man.get("dspark_tensors", [])), key=lambda t: t["offset"])


def bf16_to_f32(raw):
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)


def align(n, a):
    return (n + a - 1) // a * a


def read_exact(f, off, n, what):
    b = os.pread(f.fileno(), n, off)
    if len(b) != n:
        raise OSError(f"{what}: short read at byte {off} ({len(b)} of {n} bytes)")
    return b


def chunks(f, off, n, what):
    done = 0
    while done < n:
        b = read_exact(f, off + done, min(CHUNK, n - done), what)
        yield b
        done += len(b)


class Source:
    """One of the two pinned SQ-20 files. Nothing in it is parsed before its header frame has the pinned sha256, and the manifest
    is not used before the whole file has Strata's digest."""
    def __init__(self, path):
        self.path = Path(path)
        try:
            self.f = open(path, "rb")
        except OSError as e:
            die(f"--src {path}: cannot be opened: {e}")
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(self.f.fileno(), fcntl.F_NOCACHE, 1)       # macOS: keep tens of GB of reads out of the page cache
        self.frame = os.pread(self.f.fileno(), 4096, 0)
        self.header_sha256 = hashlib.sha256(self.frame).hexdigest()
        self.kind = next((kind for kind, k in SOURCES.items() if k["header"] == self.header_sha256), None)
        if self.kind is None:
            die(f"{path}: not a pack this tool is defined for: "
                     + " or ".join(f"{k['file']} ({k['bytes']} bytes, file sha256 {k['sha256']})" for k in SOURCES.values()))
        k = SOURCES[self.kind]
        self.table, self.page, self.size = k["table"], k["page"], os.fstat(self.f.fileno()).st_size
        if self.size != k["bytes"]:
            die(f"{path}: {self.size} bytes, but {k['file']} has {k['bytes']}; the file is cut short or changed")
        self.secs = [dict(zip(("offset", "bytes", "sha256", "id", "flags", "reserved"), struct.unpack_from(ENTRY, self.frame, self.table + 64 * i))) for i in range(NSEC)]
        self.s1 = self.secs[1]["offset"]

    def check(self):
        """The whole file against Strata's published digest; then the manifest and what this tool assumes about it."""
        k, t0 = SOURCES[self.kind], time.time()
        h = hashlib.sha256()
        for b in chunks(self.f, 0, self.size, self.path):
            h.update(b)
        if h.hexdigest() != k["sha256"]:
            die(f"{self.path}: file sha256 {h.hexdigest()} is not Strata's published digest of {k['file']} ({k['sha256']}); "
                     f"the file is damaged or changed. Download it again with Strata.")
        print(f"source: {self.kind} ({self.path.name}), {self.size} bytes, sha256 {h.hexdigest()} = Strata's published digest ({time.time() - t0:.0f} s)")
        comp = self.read(self.secs[0]["offset"], self.secs[0]["bytes"])
        self.man = man = json.loads(zstd.ZstdDecompressor().decompress(comp, max_output_size=1 << 26))
        self.tensors = tensors_of(man)
        self.tensor_end = self.tensors[-1]["offset"] + self.tensors[-1]["bytes"]
        # Section 1 is the tensors and, in SQv2-20, more tables after them, starting at the next page boundary: the "tail".
        self.tail = (align(self.tensor_end, self.page), self.secs[1]["bytes"]) if self.secs[1]["bytes"] > self.tensor_end else None
        ok = man.get("build") == "SQ-20" and "t8" not in man and len({t["name"] for t in self.tensors}) == len(self.tensors)
        pos = 0
        for t in self.tensors:                                  # contiguous, as this tool's layout arithmetic assumes
            ok &= t["offset"] == pos
            pos += t["bytes"]
        if self.tail:
            tables = man.get("lossless_plus_tables", [])
            ok &= bool(tables) and all(self.tail[0] <= t["offset"] and t["offset"] + t["bytes"] <= self.tail[1] for t in tables)
            ok &= not any(self.read(self.s1 + self.tensor_end, self.tail[0] - self.tensor_end))
        if not ok:
            die(f"{self.path}: the manifest is not laid out as this tool expects")

    def read(self, off, n):
        return read_exact(self.f, off, n, self.path)

    def raw(self, t, off=0, n=None):
        return self.read(self.s1 + t["offset"] + off, t["bytes"] - off if n is None else n)

    def chunks(self, off, n):
        return chunks(self.f, off, n, self.path)


def load_pins():
    """{tensor name: sha256 of its re-encoded bytes in the measured pack}."""
    if not PINS.is_file():
        die(f"{PINS} is missing; it ships next to this script")
    return {name: digest for digest, name in (line.split() for line in PINS.read_text().splitlines())}


# ---------------------------------------------------------------- the two encoders

def q8row_encode(w):
    w = np.asarray(w, np.float32)
    scale = np.maximum(np.abs(w).max(axis=1, keepdims=True) / np.float32(127.0), np.float32(1e-12)).astype(np.float32)
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return scale[:, 0].copy(), q


def load_strata_codecs(strata):
    """Strata's own S_K codec module (numpy only), from a Strata checkout. The file is read once; those bytes are hashed, and
    exactly those bytes are compiled and run, only if they are the file this tool was tested with. No import machinery, no cached
    bytecode, no second read."""
    path = Path(strata).expanduser() / "tools" / "squant" / "codecs.py"
    try:
        source = path.read_bytes()
    except OSError as e:
        die(f"--strata {strata}: tools/squant/codecs.py cannot be read ({e}); give the root of a Strata source checkout")
    digest = hashlib.sha256(source).hexdigest()
    if digest != CODECS_SHA256:
        die(f"{path}: sha256 {digest} is not the file this tool was tested with ({CODECS_SHA256}; Strata v0.2.21, v0.2.22 and "
            f"v0.2.23 have it). It is not run. Use a checkout of one of those tags.")
    mod = types.ModuleType("strata_squant_codecs")
    mod.__file__ = str(path)
    sys.modules[mod.__name__] = mod                             # the module's dataclasses look themselves up there
    exec(compile(source, str(path), "exec", dont_inherit=True), mod.__dict__)
    if mod.SUPERBLOCK_BYTES["S6_K"] != S6_BLOCK:
        die(f"{path}: S6_K superblocks are not {S6_BLOCK} bytes")
    return mod


class Err:
    """Running error figures of a re-encoded tensor against its BF16 source."""
    def __init__(self):
        self.se = self.sw = self.mx = 0.0
        self.over_half_step = 0

    def add(self, w, dec, scale=None):
        d = dec.astype(np.float64) - w
        self.se += float((d * d).sum())
        self.sw += float((w.astype(np.float64) ** 2).sum())
        self.mx = max(self.mx, float(np.abs(d).max()))
        if scale is not None:          # round to nearest: no weight farther than half a step from its source (plus float32 rounding)
            self.over_half_step += int((np.abs(d) > 0.5001 * scale[:, None].astype(np.float64)).sum())

    def stats(self):
        return {"rel_rms": (self.se / self.sw) ** 0.5 if self.sw else 0.0, "max_abs": self.mx, "over_half_step": self.over_half_step}


def encode_tensor(src, t, fmt, codecs, chunk_rows=4096):
    """Re-encode BF16 tensor t. Returns (bytes, error figures). Q8_ROW: the scales of all rows first, then the int8 rows."""
    n, k = t["shape"]
    err, scales, body = Err(), [], []
    for r0 in range(0, n, chunk_rows):
        nr = min(chunk_rows, n - r0)
        w = bf16_to_f32(src.raw(t, r0 * k * 2, nr * k * 2)).reshape(nr, k)
        if fmt == "Q8_ROW":
            sc, q = q8row_encode(w)
            err.add(w, q.astype(np.float32) * sc[:, None], sc)
            scales.append(sc.astype("<f4").tobytes())
            body.append(q.tobytes())
        else:
            enc = codecs.encode_sk(w, "S6_K")
            if len(enc) != nr * (k // 256) * S6_BLOCK:
                die(f"{t['name']}: Strata's encode_sk returned {len(enc)} bytes for {nr} rows")
            err.add(w, codecs.decode_sk(enc, "S6_K").reshape(nr, k))
            body.append(enc)
    return b"".join(scales) + b"".join(body), err.stats()


# ---------------------------------------------------------------- what the new pack is, to the byte

class Plan:
    """Everything about the new pack that follows from the source alone: which tensors change, every offset, the exact manifest
    text and the header frame. `build` writes by it; `verify` compares a pack with it."""
    def __init__(self, src):
        self.src, man, page = src, src.man, src.page
        self.ch = {t["name"]: "Q8_ROW" for t in man["trunk_tensors"] if TRUNK_RE.match(t["name"])}
        self.ch[UNEMBED] = "S6_K"
        self.pins = load_pins()
        by = {t["name"]: t for t in man["trunk_tensors"]}
        if set(self.pins) != set(self.ch) or by.get(UNEMBED, {"shape": [0, 1]})["shape"][1] % 256 or any(
                by[n]["format"] != "BF16" or by[n]["bytes"] != by[n]["shape"][0] * by[n]["shape"][1] * 2 for n in self.ch if n in by):
            die(f"{src.path}: its attention matrices and unembed are not the {len(self.pins)} BF16 tensors of {PINS.name}")
        self.model = set(by)
        self.index, pos = {}, 0                                 # tensors in the source's order, each at the next 16-byte boundary
        for t in src.tensors:
            pos = align(pos, 16)
            if t["name"] in self.ch:
                n, k = t["shape"]
                fmt = self.ch[t["name"]]
                size = n * 4 + n * k if fmt == "Q8_ROW" else n * (k // 256) * S6_BLOCK
                self.index[t["name"]] = dict(format=fmt, shape=t["shape"], offset=pos, bytes=size)
            else:
                self.index[t["name"]] = dict(format=t["format"], shape=t["shape"], offset=pos, bytes=t["bytes"])
            pos += self.index[t["name"]]["bytes"]
        self.tensor_end = pos
        self.tail_at = align(pos, page) if src.tail else None  # the source's tables, moved up to the next page boundary
        self.sec1_bytes = self.tail_at + src.tail[1] - src.tail[0] if src.tail else pos
        self.offsets, at = {1: page}, page + self.sec1_bytes    # the other sections in the source's file order, page-aligned
        for s in sorted((s for s in src.secs if s["id"] not in (0, 1) and s["bytes"]), key=lambda s: s["offset"]):
            self.offsets[s["id"]] = at = align(at, page)
            at += s["bytes"]
        self.offsets[0] = align(at, page)                       # the manifest comes last
        m2 = json.loads(json.dumps(man))
        for key in ("trunk_tensors", "dspark_tensors"):
            for t in m2.get(key, []):
                t.update(self.index[t["name"]])
        for t in m2.get("lossless_plus_tables", []) if src.tail else []:
            t["offset"] += self.tail_at - src.tail[0]
        m2["build"] = BUILD
        m2["section1_bytes"] = self.sec1_bytes
        m2["t8"] = {"tool": "strata-t8-pack/make_t8_pack.py", "trunk": "Q8_ROW", "unembed": "S6_K",
                    "source": SOURCES[src.kind]["file"], "source_bytes": src.size, "source_header_sha256": src.header_sha256,
                    "source_section1_sha256": src.secs[1]["sha256"].hex(), "reencoded": sorted(self.ch),
                    "note": "experimental re-encoding of Strata's SQ-20 pack; not a Strata release"}
        self.manifest = json.dumps(m2, separators=(",", ":")).encode("utf-8")

    def frame(self, sec1_sha256, sec0_bytes, sec0_sha256):
        """The source's header frame with new entries for the sections that have bytes."""
        frame = bytearray(self.src.frame)
        for i, s in enumerate(self.src.secs):
            if s["bytes"]:
                n, d = {0: (sec0_bytes, sec0_sha256), 1: (self.sec1_bytes, sec1_sha256)}.get(s["id"], (s["bytes"], s["sha256"]))
                struct.pack_into(ENTRY, frame, self.src.table + 64 * i, self.offsets[s["id"]], n, d, s["id"], s["flags"], s["reserved"])
        return bytes(frame)


class ModelCheck:
    """Are the model tensors the measured pack's? Each re-encoded tensor against its sha256 in t8-u6-tensors.sha256, the other
    model tensors (in file order) against OTHER_MODEL_TENSORS."""
    def __init__(self, plan):
        self.plan, self.h, self.n, self.n_pinned = plan, hashlib.sha256(), 0, 0

    def reencoded(self, name, raw):
        ok = hashlib.sha256(raw).hexdigest() == self.plan.pins[name]
        self.n_pinned += ok
        return ok

    def copied(self, t):
        """Call before the bytes of an untouched tensor go through `update`."""
        self.count = t["name"] in self.plan.model
        self.n += self.count

    def update(self, b):
        if self.count:
            self.h.update(b)

    def others_ok(self):
        return (self.n, self.h.hexdigest()) == OTHER_MODEL_TENSORS

    def all_ok(self):
        return self.n_pinned == len(self.plan.pins) and self.others_ok()


MODEL_OK = "model tensors: the 145 re-encoded ones and the 501 copied ones are those of the pack the README's numbers were measured on"
ENCODER = ("this machine's encoder does not reproduce the measured tensor (the numpy version or platform gives other results); "
           "that says nothing against a pack built elsewhere")


def section1_line(kind, n, digest):
    want = SOURCES[kind]["section1"]
    text = f"section 1: {n} bytes, sha256 {digest}"
    if (n, digest) != want:
        return text + f", expected {want[1]} ({want[0]} bytes)", False
    return text + (" = the pack the README's numbers were measured on" if kind == "SQ-20" else " = this tool's output for SQv2-20"), True


# ---------------------------------------------------------------- build

def create_new(path):
    """A new file that did not exist, never through a link."""
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644), "wb")


def cmd_build(a):
    src = Source(a.src)
    out_dir = Path(a.out_dir).expanduser().resolve()
    if out_dir == src.path.resolve().parent:
        die("--out-dir is the source pack's directory; choose another one")
    codecs = load_strata_codecs(a.strata)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        lock = os.open(out_dir, os.O_RDONLY)                     # one build of this tool per output folder at a time
    except OSError as e:
        die(f"--out-dir {out_dir}: cannot be used: {e}")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        die(f"{out_dir}: another build is writing to this folder")
    try:
        return build_locked(a, src, codecs, out_dir, lock)
    finally:
        os.close(lock)


def build_locked(a, src, codecs, out_dir, lock):
    out = out_dir / SOURCES[src.kind]["out"]
    report_path = out.with_suffix(".build.json")
    for p in (out, report_path):                                 # both final names, before anything is written
        if os.path.lexists(p) and (not a.force or (p.is_dir() and not p.is_symlink())):
            die(f"{p} exists" + (" (--force to replace the pack and its report)" if not a.force else " and is a folder"))
    src.check()
    plan, t0 = Plan(src), time.time()
    check, stats, page = ModelCheck(plan), {}, src.page
    token = f"{os.getpid()}.{secrets.token_hex(4)}"             # temp names of this run only; another run's files are never touched
    tmp, tmp_report = out_dir / f"{out.name}.{token}.partial", out_dir / f"{report_path.name}.{token}.partial"
    def stop(why):
        print(f"{why}. Stopping; the unfinished file is {tmp}.", file=sys.stderr)
        sys.exit(1)

    def publish(new, final):
        """Give a finished file its final name. Without --force the name must still be free: a hard link fails if it is not,
        so nothing is replaced, whoever made the other file. With --force the name is replaced by a rename."""
        if a.force:
            os.replace(new, final)
        else:
            os.link(new, final)
            os.unlink(new)

    with create_new(tmp) as f:
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        f.write(b"\0" * page)
        h1, hs, pos = hashlib.sha256(), hashlib.sha256(), 0     # h1: the new section 1; hs: the source's, as read

        def put(b):
            nonlocal pos
            f.write(b); h1.update(b); pos += len(b)

        for t in src.tensors:
            new = plan.index[t["name"]]
            put(b"\0" * (new["offset"] - pos))
            if t["name"] in plan.ch:
                raw, st = encode_tensor(src, t, new["format"], codecs)
                if len(raw) != new["bytes"] or not check.reencoded(t["name"], raw):
                    stop(f"{t['name']}: {ENCODER}")
                for b in src.chunks(src.s1 + t["offset"], t["bytes"]):
                    hs.update(b)
                put(raw)
                stats[t["name"]] = dict(st, format=new["format"], shape=t["shape"], bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            else:
                check.copied(t)
                for b in src.chunks(src.s1 + t["offset"], t["bytes"]):
                    put(b); hs.update(b); check.update(b)
        if src.tail:                                            # SQv2-20: the tables after the tensors
            hs.update(src.read(src.s1 + src.tensor_end, src.tail[0] - src.tensor_end))
            put(b"\0" * (plan.tail_at - pos))
            for b in src.chunks(src.s1 + src.tail[0], src.tail[1] - src.tail[0]):
                put(b); hs.update(b)
        if hs.digest() != src.secs[1]["sha256"]:
            stop("section 1 of the source does not match the hash in its header")
        if not check.others_ok():
            stop(f"the {check.n} model tensors copied from the source are not the {OTHER_MODEL_TENSORS[0]} of SQ-20")
        line, ok = section1_line(src.kind, pos, h1.hexdigest())
        if pos != plan.sec1_bytes or not ok:
            stop(f"{line}. The model tensors passed their checks, so the difference is in the layout or in the other tensors")
        digests = {1: h1.digest()}
        for i in sorted((i for i in plan.offsets if i not in (0, 1)), key=plan.offsets.get):
            s, h = src.secs[i], hashlib.sha256()                # the other sections byte for byte
            f.write(b"\0" * (plan.offsets[i] - f.tell()))
            for b in src.chunks(s["offset"], s["bytes"]):
                h.update(b); f.write(b)
            if h.digest() != s["sha256"]:
                stop(f"section {i} of the source does not match the hash in its header")
            digests[i] = h.digest()
        comp = zstd.ZstdCompressor(level=6).compress(plan.manifest)
        f.write(b"\0" * (plan.offsets[0] - f.tell()))
        f.write(comp)
        f.write(b"\0" * (align(f.tell(), page) - f.tell()))
        size = f.tell()
        frame = plan.frame(h1.digest(), len(comp), hashlib.sha256(comp).digest())
        f.seek(0)
        f.write(frame)
        f.flush()
        os.fsync(f.fileno())
    digests[0] = hashlib.sha256(comp).digest()
    rel = lambda fmt: [s["rel_rms"] for s in stats.values() if s["format"] == fmt]
    report = {"pack": out.name, "build": BUILD, "bytes": size, "header_sha256": hashlib.sha256(frame).hexdigest(),
              "sections": {str(i): {"offset": plan.offsets[i], "bytes": len(comp) if i == 0 else plan.sec1_bytes if i == 1 else src.secs[i]["bytes"],
                                    "sha256": digests[i].hex()} for i in sorted(digests)},
              "model_tensors_are_the_measured_packs": True, "section1_is_the_expected_one": True,
              "source": {"kind": src.kind, "file": src.path.name, "bytes": src.size, "header_sha256": src.header_sha256, "file_sha256": SOURCES[src.kind]["sha256"]},
              "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "strata_codecs_sha256": CODECS_SHA256,
              "numpy": np.__version__, "zstandard": zstd.__version__, "seconds": round(time.time() - t0, 1), "tensors": stats}
    with create_new(tmp_report) as f:
        f.write((json.dumps(report, indent=1) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    try:                                                         # two steps, not one transaction: a crash between them leaves the pack without its report
        publish(tmp, out)
    except OSError as e:
        print(f"{out} could not be given its name ({e}). The finished pack is {tmp} and its report {tmp_report}.", file=sys.stderr)
        sys.exit(1)
    try:
        publish(tmp_report, report_path)
    except OSError as e:
        print(f"the pack is in place at {out}, but its report is not: {e}. The report was written to {tmp_report}.", file=sys.stderr)
        sys.exit(1)
    try:
        os.fsync(lock)
    except OSError as e:
        print(f"note: both files are in place, but the folder could not be synced ({e}); after a power loss now they may be missing", file=sys.stderr)
    print(f"wrote {out} ({size} bytes; the source has {src.size}) in {time.time() - t0:.0f} s: {len(plan.ch)} tensors re-encoded, "
          f"relative RMS error {min(rel('Q8_ROW')):.4f} to {max(rel('Q8_ROW')):.4f} (Q8_ROW), {max(rel('S6_K')):.4f} (S6_K unembed)")
    print(MODEL_OK)
    print(line)
    print(f"report: {report_path}")
    return 0


# ---------------------------------------------------------------- verify

def manifest_mismatch(comp, want):
    """Why section 0 is not exactly one zstd frame holding exactly the text `want` (None if it is). The engine hands the whole
    section to zstd, so nothing may follow the frame. The frame header is read first: a frame that does not declare its
    decompressed size, or declares another one, is refused before anything is decompressed."""
    try:
        params = zstd.get_frame_parameters(comp)
    except zstd.ZstdError as e:
        return f"not a zstd frame ({e})"
    if comp[:4] != ZSTD_MAGIC or params.dict_id or params.content_size != len(want) or params.window_size > ZSTD_WINDOW_MAX:
        return (f"not one plain zstd frame that declares {len(want)} bytes of content (declared: "
                f"{'no size' if params.content_size == zstd.CONTENTSIZE_UNKNOWN else params.content_size}, window {params.window_size})")
    try:
        text = zstd.ZstdDecompressor(max_window_size=ZSTD_WINDOW_MAX).decompress(comp, allow_extra_data=False)
    except zstd.ZstdError as e:
        return f"cannot be decompressed as one frame with nothing after it ({e})"
    return None if text == want else "not, character for character, the manifest this tool writes for this source"


def cmd_verify(a):
    """A pack is compared with what `build` writes for the source, byte by byte. Nothing the pack says about itself is used to
    find anything in it, and its manifest is compared as text, never parsed. The only freedom is how the manifest is compressed."""
    src = Source(a.src)
    codecs = load_strata_codecs(a.strata)
    src.check()
    plan, page, bad, notes = Plan(src), src.page, [], []
    try:
        f = open(a.pack, "rb")
    except OSError as e:
        die(f"{a.pack}: cannot be opened: {e}")
    size = os.fstat(f.fileno()).st_size
    read = lambda off, n: read_exact(f, off, n, a.pack)

    def zero(off, n, what):
        if any(b.count(0) != len(b) for b in chunks(f, off, n, a.pack)):
            bad.append(f"{what}: not all zero")

    # the header: every field but the manifest's length and hash follows from the source
    def fail_now(why):
        print(f"FAIL: {a.pack}: {why}")
        print("verify: FAIL")
        sys.exit(1)

    if size < plan.offsets[0] + 1 or size % page:
        fail_now(f"{size} bytes; a pack built from {src.path.name} is page-aligned and longer than {plan.offsets[0]} bytes")
    frame = read(0, 4096)
    i0 = next(i for i, s in enumerate(src.secs) if s["id"] == 0)
    off0, n0, sha0 = struct.unpack_from("<QQ32s", frame, src.table + 64 * i0)
    if frame[:8] != MAGIC or off0 != plan.offsets[0] or not 0 < n0 <= MANIFEST_MAX or size != align(off0 + n0, page):
        fail_now(f"the header is not that of a pack built from {src.path.name} (magic, the manifest's place or length, or the file size). "
                 f"Verify a pack against the source it was built from")
    want_sec1 = SOURCES[src.kind]["section1"]
    if frame != plan.frame(bytes.fromhex(want_sec1[1]), n0, sha0):
        bad.append("header: not the source's header frame with the new section entries")
    # the manifest, as text
    comp = read(off0, n0)
    if hashlib.sha256(comp).digest() != sha0:
        bad.append("manifest: its sha256 differs from the header")
    why = manifest_mismatch(comp, plan.manifest)
    if why:
        bad.append("manifest: " + why)
    # bytes outside the sections
    zero(4096, page - 4096, "header page after the header frame")
    order = sorted(plan.offsets, key=plan.offsets.get)
    length = {0: n0, 1: plan.sec1_bytes, **{i: src.secs[i]["bytes"] for i in order if i not in (0, 1)}}
    for i, j in zip(order, order[1:] + [None]):
        end = plan.offsets[i] + length[i]
        zero(end, (plan.offsets[j] if j is not None else size) - end, f"padding after section {i}")
    # section 1, tensor by tensor
    check, h1, pos, worst, n_enc, n_same, complete = ModelCheck(plan), hashlib.sha256(), 0, {}, 0, 0, False
    s1 = plan.offsets[1]
    try:
        for t in src.tensors:
            new = plan.index[t["name"]]
            pad = read(s1 + pos, new["offset"] - pos)
            h1.update(pad)
            pos = new["offset"]
            if any(pad):
                bad.append(f"{t['name']}: the padding before it is not zero")
            if t["name"] in plan.ch:
                raw = read(s1 + pos, new["bytes"])
                h1.update(raw)
                pinned = check.reencoded(t["name"], raw)
                want, st = encode_tensor(src, t, new["format"], codecs)
                if not pinned:
                    bad.append(f"{t['name']}: not the measured pack's tensor" + ("" if raw != want else " (but it is what this machine's encoder gives)"))
                elif raw != want:
                    notes.append(f"{t['name']}: {ENCODER}")
                else:
                    n_enc += 1
                    kind_ = "unembed" if t["name"] == UNEMBED else t["name"].rsplit(".", 2)[-2]
                    worst[kind_] = max(worst.get(kind_, 0.0), st["rel_rms"])
                    if st["over_half_step"]:
                        bad.append(f"{t['name']}: {st['over_half_step']} weights farther than half a step from the source")
            else:
                check.copied(t)
                same = True
                for b, c in zip(src.chunks(src.s1 + t["offset"], t["bytes"]), chunks(f, s1 + pos, new["bytes"], a.pack)):
                    same &= b == c
                    h1.update(c); check.update(c)
                n_same += same
                if not same:
                    bad.append(f"{t['name']}: not the source's bytes")
            pos += new["bytes"]
        if src.tail:
            pad = read(s1 + pos, plan.tail_at - pos)
            h1.update(pad)
            same = not any(pad)
            for b, c in zip(src.chunks(src.s1 + src.tail[0], src.tail[1] - src.tail[0]), chunks(f, s1 + plan.tail_at, src.tail[1] - src.tail[0], a.pack)):
                same &= b == c
                h1.update(c)
            pos = plan.sec1_bytes
            if not same:
                bad.append("section 1 after the tensors: not zero padding to the next page and then the source's tables")
        complete = True
        if not check.others_ok():
            bad.append(f"the {check.n} model tensors copied from the source are not the {OTHER_MODEL_TENSORS[0]} of SQ-20")
        line, ok = section1_line(src.kind, pos, h1.hexdigest())
        if not ok:
            bad.append("section 1 is not the one this tool writes for this source")
        # the other sections
        for i in order:
            if i not in (0, 1):
                h = hashlib.sha256()
                for b in chunks(f, plan.offsets[i], length[i], a.pack):
                    h.update(b)
                if h.digest() != src.secs[i]["sha256"]:
                    bad.append(f"section {i} is not the source's")
    except OSError as e:
        bad.append(str(e))
    print(f"{Path(a.pack).name}: {size} bytes, header sha256 {hashlib.sha256(frame).hexdigest()}")
    if complete:
        print(f"{n_enc} of {len(plan.ch)} re-encoded tensors are, byte for byte, this machine's re-encoding of the source's; "
              f"{n_same} of {len(src.tensors) - len(plan.ch)} other tensors are the source's bytes")
        if worst:
            print("largest relative RMS error by kind: " + ", ".join(f"{k} {v:.4f}" for k, v in worst.items()))
        if check.all_ok():
            print(MODEL_OK)
        print(line)
    else:
        print("section 1 could not be read to its end")
    for n in notes:
        print("NOTE: " + n)
    for b in bad:
        print("FAIL: " + b)
    if bad:
        print("verify: FAIL")
        return 1
    if notes:
        print(f"verify: the pack is the expected one (every pinned digest and every copied byte matches), but {len(notes)} tensors could not be "
              f"re-encoded to the same bytes on this machine")
        return 3
    print("verify: ok (header, manifest text, every tensor, the tables, sections 3, 4, 5 and all padding)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--force", action="store_true", help="replace an existing pack and report of the same names")
    v = sub.add_parser("verify")
    v.add_argument("pack")
    for p in (b, v):
        p.add_argument("--src", required=True, help="your Inkling-2-Mini-SQ-20.strata or Inkling-2-Mini-SQv2-20.strata")
        p.add_argument("--strata", required=True, help="root of a Strata source checkout at v0.2.21, v0.2.22 or v0.2.23 (for tools/squant/codecs.py)")
    a = ap.parse_args(argv)
    return {"build": cmd_build, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
