# Digests

All sha256. Runs of 2026-11-30 on an M3 Max (macOS 27.2.1, Python 3.12.13, numpy 2.5.5, zstandard 0.25.0 with zstd 1.5.7), with `make_t8_pack.py` sha256 `a18e5f73523dabffc939cbb07578d4e2fd6b80ca0d3f409c3719145eddc32b46`.

## The three T8-U6 files

| File | Bytes | Whole file | Header (first 4 KiB) | Section 1 |
|---|---:|---|---|---|
| The measured pack (built 2026-11-28 with an earlier version of the script; every speed and quality number is for this file) | 18,135,547,904 | `4ca031c9ebf16cd2f03078271c55c8be62554c4325f5fa57b6331d37e4adfd32` | `f0f811acb619e5a6de8d8b21973d043f73823a6a621192b74c3fd6b30c16220c` | `ba91af254b8be5ac1e706705a371608c4bfe346b84e2311227b8ed93d1f013b7` |
| This script's output from `SQ-20` | 18,135,547,904 | `3edbfe924698799bbeece3a09c6d3206229e04fd0b1c16aa64e91f197d63ba5a` | `10a77da158fca336d94a3d372cd021838e463618f78f11b2b77147b247749a5e` | `ba91af254b8be5ac1e706705a371608c4bfe346b84e2311227b8ed93d1f013b7` |
| This script's output from `SQv2-20` | 18,163,630,080 | `b66b6e0c10d3dabcbdd760eb062c502b0b17b91e05b221607d842e6867a4b09b` | `d63d664e8f620f08816eb3c6019c3d97e42dea8878ff5769e3c66bd4fd1415f6` | `3ff5d92c4303564d44520305074d12d9b08dcfdf07c7a86e44f4f08ef1f83e28` |

- The output from `SQ-20` differs from the measured pack in 11,230 bytes (`cmp`): 33 in the header frame and 11,197 in the manifest. Sections 1, 3, 4 and 5 are identical.
- Two builds from `SQ-20` gave the same whole file. The whole-file and header digests cover the compressed manifest; another zstd version may compress the same manifest text to other bytes.
- Correctness check of the `SQv2-20` path: the stock-kernel `v0.2.23` build ran exactly the output above (`b66b6e0c...`). It and the port also ran an earlier build of the pack (whole file `8a1dae544d820f86836bc3afa6bd6b3636dbf973f532bf63c7d514e9edb888db`), written by a previous version of this script. That one differs from the output above in 11,434 bytes (`cmp`): 33 in the header frame and 11,401 in the manifest, where the `t8` note was worded differently. Every other byte is equal.
- Later versions of the script (changes in reading and verifying only) gave the same two whole files again.

## Where the pinned digests come from

| Pin | In | Source |
|---|---|---|
| The two source files (bytes, whole-file sha256) | `make_t8_pack.py`, `SOURCES` | Strata `v0.2.23`, `terminal/strata_control/inkling_family.py` (`FILES`, `LEGACY_FILES`). The files I used hash to these values. |
| The header digests of the two source files | `SOURCES` | sha256 of the first 4 KiB of those two files. |
| 145 per-tensor digests | `t8-u6-tensors.sha256` (sha256 of the list: `7b99e033ca840a9af582d2b038ed507910e3a33c3a574481313c012dc26b2dd9`) | The build record written when the measured pack was built on 2026-11-28. An independent reviewer re-hashed the 145 tensor ranges of the measured pack itself: 145 of 145 match. They are not derived from this version of the script. |
| One digest over the 501 other model tensors, `98b23362...cac6111` | `OTHER_MODEL_TENSORS` | Computed from the `SQ-20` file: the tensors of the manifest list `trunk_tensors` that are not re-encoded, in file order, bytes only. The reviewer reproduced it from the measured pack. |
| Section 1 for `SQ-20`, `ba91af25...f013b7` | `SOURCES` | Section 1 of the measured pack, from its header; the reviewer re-hashed it. |
| Section 1 for `SQv2-20`, `3ff5d92c...f83e28` | `SOURCES` | **A regression pin only**: what my own build from `SQv2-20` gave. It is not independent evidence. |
| `tools/squant/codecs.py`, `9a3529c9...238392` | `CODECS_SHA256` | The file at Strata tags `v0.2.21`, `v0.2.22` and `v0.2.23` (same bytes at all three). |
