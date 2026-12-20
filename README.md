# wb2respack

`wb2respack` connects [WannierBerri](https://wannier-berri.org) and
[RESPACK](https://sites.google.com/view/kazuma7k6r). It turns a WannierBerri
**symmetry-adapted Wannier function (SAWF)** calculation of a Quantum ESPRESSO
run into the `dir-wan/` and `dir-model/` files that RESPACK reads, so that
`calc_chiqw`, `calc_w3d` and `calc_j3d` compute cRPA interactions for SAWF
orbitals. It plays the role of [wan2respack](https://github.com/respack-dev/wan2respack)
with WannierBerri in place of Wannier90, and it is pure Python.

Scope: Quantum ESPRESSO with norm-conserving pseudopotentials, non-spin-polarised
(`nspin=1`, RESPACK `spin=0`), Gamma-centred uniform k mesh.

## Install

```sh
python3 -m venv .venv
.venv/bin/pip install -e .          # installs the `wb2respack` command
```

`irrep` imports `gpaw` at module level. `wb2respack` registers a stub for it when
GPAW is not installed, so GPAW is not needed.

## Workflow

Like wan2respack, the band structure is computed twice. A non-self-consistent
run on the irreducible k points with many bands feeds RESPACK (`dir-wfn/`). A
second run on the full k mesh with few bands feeds WannierBerri. `wb2respack`
matches the two sets of Bloch functions and writes the Wannier functions in the
basis that RESPACK uses.

| Step | Command | Output |
|---|---|---|
| 1 | `pw.x < scf.in` | charge density |
| 2 | `pw.x < nscf.in` (IBZ, many bands) | `work/ibz/<prefix>.save` |
| 3 | `wb2respack pp wb2respack.toml` | `dir-wfn/`, `nscf_wannier.in`, seeded `work/wan/` |
| 4 | `pw.x < nscf_wannier.in` (full BZ, few bands) | `work/wan/<prefix>.save` |
| 5 | `wb2respack wannierise wb2respack.toml` | `wannier.chk.npz`, `wannier.wb2respack.json` |
| 6 | `wb2respack convert wb2respack.toml` | `dir-wan/`, `dir-model/zvo_hr.dat`, `zvo_geom.dat` |
| 7 | `calc_chiqw`, `calc_w3d`, `calc_j3d` | `dir-intW/`, `dir-intJ/`, `dir-model/zvo_ur.dat`, `zvo_jr.dat` |

- `pp` runs RESPACK's `qe2respack.py` when `dir-wfn/` does not exist. It writes
  `nscf_wannier.in` from `nscf.in` with `nosym`, `noinv`, `diago_full_acc` and
  the full-BZ k list in RESPACK order.
- `wannierise` runs `wannierberri.wannierise(sitesym=True, ...)`. It saves the
  checkpoint only when the iteration converged.
- `convert` checks that the checkpoint belongs to the same `nscf_wannier`
  wavefunctions, then checks orthonormality, the projection onto the `dir-wfn`
  bands and the Hamiltonian at every k point. It replaces `dir-wan/` only if
  every check passes.

## Samples

`samples/` holds two complete examples. Each directory has the QE inputs, the
`wb2respack.toml` config and the RESPACK input.

| Sample | Orbitals | Notes |
|---|---|---|
| `Si.fcc.444` | 4 bond-centred `s` (valence bands 1-4) | all bands frozen; non-symmorphic symmetry |
| `SrVO3.sc.444` | 3 V `t2g` | frozen + outer window (disentanglement) |

Run one with `samples/run.sh` from inside its directory:

```sh
cd samples/Si.fcc.444
export RESPACK_BIN=/path/to/respack/bin       # calc_chiqw, calc_w3d, calc_j3d, qe2respack.py
export PSEUDO_DIR=/path/to/RESPACK/sample/quantum-espresso/Si.fcc.6x6x6/PP
export QE_BIN=/path/to/qe/bin                 # optional if pw.x is on PATH
../run.sh
```

The pseudopotentials are the ONCV files shipped with RESPACK
(`sample/quantum-espresso/{Si.fcc.6x6x6,SrVO3.sc.6x6x6}/PP`). The Si sample takes
a few minutes on 4 cores; SrVO3 takes about half an hour, mostly in `calc_chiqw`.

Results checked against RESPACK's own `calc_wannier` on the same QE data:

| | quantity | wb2respack | calc_wannier |
|---|---|---|---|
| Si | onsite V / W | 12.0076 / 3.4066 eV | 12.0081 / 3.4069 eV |
| SrVO3 | onsite V / W | 15.3287 / 4.8800 eV | 15.3287 / 4.8798 eV |
| SrVO3 | nearest-neighbour t | -0.2652, -0.0275 eV | -0.2652, -0.0275 eV |

## Config reference

Relative paths are resolved from the directory of the TOML file.

| Key | Meaning |
|---|---|
| `base.qe_nscf_save` | IBZ nscf `.save` directory (source of `dir-wfn/`) |
| `base.nscf_wannier_prefix` | full-BZ nscf `outdir/prefix` (no `.save`) |
| `base.dir_wfn`, `dir_wan`, `dir_model` | RESPACK directories |
| `base.seedname` | prefix of `.chk.npz` and `.wb2respack.json` |
| `base.qe2respack` | path to RESPACK `qe2respack.py` |
| `preproc.nscf_template` | nscf input used as template for `nscf_wannier.in` |
| `preproc.wan_outdir` | outdir of the full-BZ run (must differ from the IBZ one) |
| `preproc.nbnd_wannier` | bands in the full-BZ run, at least `ib_end + 8` |
| `preproc.smearing`, `degauss` | replace tetrahedra occupations in the full-BZ run |
| `wannierberri.ib_start`, `ib_end` | 1-based band range given to WannierBerri |
| `wannierberri.wannierise.*` | passed to `wannierberri.wannierise`; energies in eV relative to the Fermi level of `dir-wfn` |
| `[[wannierberri.projections]]` | `position_frac` and `orbitals` (WannierBerri names, e.g. `s`, `t2g`) |
| `convert.*_tol` | quality-gate tolerances |

`PLAN.md` documents the file formats and conventions in detail.

## Tests

```sh
.venv/bin/python -m pytest tests -q          # unit + real-fixture tests
scripts/make_si_fixture.sh                    # regenerate the Si fixture
scripts/e2e_si_vs_calc_wannier.sh             # compare with RESPACK calc_wannier
```

The tests and scripts use fixtures under `/media/shared/kosuke/irflex-build/`;
edit the paths at the top of each script for another machine.
