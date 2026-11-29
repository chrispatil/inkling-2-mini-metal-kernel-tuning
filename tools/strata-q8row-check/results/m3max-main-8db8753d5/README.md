# Result: Strata `main` at `8db8753d5`, M3 Max

Run on 2026-11-29 on a MacBook Pro (Apple M3 Max, 40-core GPU, 64 GB, macOS 27.2.1) with this kit's scripts:
`q8row_fix_check.py ... --same Inkling-2-Mini-SQ-15.strata --spec --drafter dspark`. 26 of 26 expectations held.

- `packs.txt`: output of `make_q8row_unembed_pack.py build` and `verify` for the two test packs.
- `check_output.txt`: output of `q8row_fix_check.py`.
- `report.json`: the report it wrote. Paths are shortened to the names used in the kit's README (`build-unfixed/`, `packs/`, ...).

The four binaries were built from `8db8753d5` with the patches in `../../patches/`; the hook in the two oracle builds differs from the patch here in one comment line.
