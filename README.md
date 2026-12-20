# wb2respack

Pure-Python CLI that turns a WannierBerri 26.12 SAWF wannierisation of a
Quantum ESPRESSO `spin=0` calculation into RESPACK `dir-wan/` and `dir-model/`
inputs for `calc_chiqw`, `calc_w3d`, and `calc_j3d`.

## Workflow

```sh
# 1. QE scf + IBZ nscf with diago_full_acc=.true.
# 2. Preprocess: build/check dir-wfn, seed FBZ outdir, write nscf_wannier.in
PYTHONPATH=src .venv/bin/python -m wb2respack.cli pp wb2respack.toml
# 3. Run QE on nscf_wannier.in into the configured outdir
# 4. SAWF wannierise -> <seedname>.chk.npz + <seedname>.wb2respack.json
PYTHONPATH=src .venv/bin/python -m wb2respack.cli wannierise wb2respack.toml
# 5. Convert + quality gates -> dir-wan/ and dir-model/
PYTHONPATH=src .venv/bin/python -m wb2respack.cli convert wb2respack.toml
```

See `PLAN.md` for the config schema, file formats, and quality gates. Relative
paths in the TOML file are resolved from the directory that holds the TOML file.
`wannierberri` writes `wannierberri.log`/`.out` into the current directory when
it is imported, so run `wannierise` outside the source tree.

## Tests

```sh
PYTHONPATH=src .venv/bin/python -m pytest tests -q
```
