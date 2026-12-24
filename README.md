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

`wb2respack wannierise` also runs on its own, without RESPACK (see
[Without RESPACK](#without-respack)). That mode also accepts SOC (`noncolin`) runs and
writes Wannier90-format files.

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
- `wannierise` runs `wannierberri.wannierise(sitesym=True, ...)`. It always saves
  the checkpoint, but writes the provenance JSON (needed by `convert`) only when
  the iteration converged.
- `convert` checks that the checkpoint belongs to the same `nscf_wannier`
  wavefunctions, then checks orthonormality, the projection onto the `dir-wfn`
  bands and the Hamiltonian at every k point. It replaces `dir-wan/` only if
  every check passes.

## Without RESPACK

Leave out the RESPACK keys (`qe_nscf_save`, `dir_wfn`, `dir_wan`, `dir_model`,
`qe2respack` and the `[preproc]` table). Then only `wannierise` runs. It needs one QE
nscf run on the full k mesh, and window energies are absolute (eV, as in QE output). SOC
(`noncolin`, `lspinorb`) runs are accepted here; `convert` still rejects them because
RESPACK is `spin=0`.

```toml
# wannier.toml  (run: wb2respack wannierise wannier.toml)
[base]
nscf_wannier_prefix = "work/K2Cr3As3"      # outdir/prefix of the full-mesh nscf
seedname = "K2Cr3As3"

[wannierberri]
ib_start = 121
ib_end = 130
include_TR = true
orbital_shells = { dA = ["dz2"], dE = ["dx2-y2", "dxy"] }   # irreps of the -6m2 site

[wannierberri.wannierise]
froz_min = 9.07
froz_max = 9.70
outer_min = 8.48
outer_max = 9.70
localise = false

[[wannierberri.projections]]
position_frac = [0.0, 0.0, 0.0]
orbitals = ["dA", "dE"]

[[wannierberri.projections]]
position_frac = [0.0, 0.0, 0.5]
orbitals = ["dA", "dE"]

[w90]
band_kpt = "../wannier/K2Cr3As3_band.kpt"   # optional: k list from Wannier90 bands_plot
```

To use the same Wannier settings with RESPACK, put the RESPACK keys (`[base]` RESPACK
keys, `[preproc]`, `[convert]`) in their own file and add `respack = "respack.toml"` to
`[base]`. Every command (`pp`, `wannierise`, `convert`) then takes the Wannier file, and
window energies become relative to the dir-wfn Fermi level. A single file holding
everything, as in `samples/`, works as well.

With `[w90]`, `wannierise` also writes `<seedname>.eig/.amn/.mmn` (and `.spn` for SOC)
as Wannier90 text, `<seedname>_hr.dat`, and with `band_kpt` a `<seedname>_band.dat` in the
Wannier90 `bands_plot` format. These energies are absolute in both modes. Each text file
is read back with WannierBerri's reader and compared with the data in memory.
Without disentanglement (`num_bands == num_wann`) it also writes the final gauge as an
unformatted Wannier90 `<seedname>.chk` (`m_matrix` in the neighbour order of the `.mmn`;
Wannier centres = projection sites, so Wigner-Seitz interpolation keeps the site symmetry),
so Wannier90-based tools can read the symmetric gauge. Its `m_matrix` is not in Wannier90's
neighbour order, so do not restart Wannier90 localisation from it.

The space group is built from the expanded atoms in the QE XML `<output>`, so runs with
`space_group` / `crystal_sg` input work (irrep alone reads the inequivalent atoms of
`<input>` only).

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
| `base.dir_wfn`, `dir_wan`, `dir_model` | RESPACK directories (needed by `pp` and `convert` only) |
| `base.seedname` | prefix of `.chk.npz` and `.wb2respack.json` |
| `base.respack` | optional TOML file holding the RESPACK keys of `[base]`, `[preproc]` and `[convert]` (paths in it resolve from its own directory) |
| `base.qe2respack` | path to RESPACK `qe2respack.py` |
| `preproc.nscf_template` | nscf input used as template for `nscf_wannier.in` |
| `preproc.wan_outdir` | outdir of the full-BZ run (must differ from the IBZ one) |
| `preproc.nbnd_wannier` | bands in the full-BZ run, at least `ib_end + 8` |
| `preproc.smearing`, `degauss` | replace tetrahedra occupations in the full-BZ run |
| `wannierberri.ib_start`, `ib_end` | 1-based band range given to WannierBerri |
| `wannierberri.wannierise.*` | passed to `wannierberri.wannierise`; energies in eV relative to the Fermi level of `dir-wfn`, absolute without `dir_wfn` |
| `wannierberri.include_TR` | add time reversal to the symmetry group (default `false`) |
| `wannierberri.orbital_shells` | extra orbital shells, name -> list of WannierBerri orbitals (e.g. `dE = ["dx2-y2", "dxy"]`) |
| `w90.band_kpt` | Wannier90 `_band.kpt` file; writes `<seedname>_band.dat` |
| `w90.band_qe` | instead of `band_kpt`: QE bands.x `filband` file; `_band.dat` on the same k points as the DFT bands |
| `[[wannierberri.projections]]` | `position_frac` and `orbitals` (WannierBerri names, e.g. `s`, `t2g`) |
| `convert.*_tol` | quality-gate tolerances |

### Iteration control (`[wannierberri.wannierise]`)

WannierBerri runs disentanglement and localisation in one loop. Each iteration
updates the disentangled subspace (Z matrix, mixed with the previous one by
`mix_ratio_z`), applies one localisation rotation plus `localise_num_iter`
gradient steps (default 0), and symmetrises the result (SAWF). There is no
separate count for disentanglement and localisation.

| Key | Default | Meaning |
|---|---|---|
| `num_iter` | 1000 | Maximum number of iterations. |
| `num_iter_converge` | 3 | Number of most recent iterations used for the convergence test. |
| `conv_tol` | 1e-9 | The loop stops when the standard deviation of the Wannier centres (Å) and spreads (Å²) over the last `num_iter_converge` iterations is below this value. |

- The loop stops at the first iteration after `num_iter_converge` that meets
  the `conv_tol` test, and WannierBerri logs `Converged after N iterations`.
- If the test never passes, the loop ends after `num_iter` iterations.
  `wb2respack wannierise` then keeps `<seedname>.chk.npz`, deletes any old
  `<seedname>.wb2respack.json`, and exits with an error. Set
  `wannierberri.require_converged = false` to accept an unconverged result.

### Checkpoints and restart (`[wannierberri]`)

| Key | Default | Meaning |
|---|---|---|
| `checkpoint_every` | none | Run the loop in chunks of this many iterations and overwrite `<seedname>.chk.npz` (atomically) after each chunk, so a job killed by the time limit loses at most one chunk. Must be larger than `num_iter_converge + 1`. |
| `restart` | `false` | Start from `<seedname>.chk.npz` instead of the projections. The checkpoint must have the same k points, band range and number of Wannier functions. `num_iter` counts the iterations of this run only. |
| `init_w90_chk` | none | Start from a Wannier90 checkpoint `<value>.chk` (path without `.chk`) instead of the projections, e.g. an MLWF run on the eig/amn/mmn that `[w90]` wrote for the same bands. The k points, band range and Wannier-function order must match; the SAWF localisation then makes the gauge symmetric. Not combined with `restart`. |

- Each chunk, and each restart, resets WannierBerri's Z mixing and localisation
  rotation. The disentangled subspace and the gauge are kept, so the result
  converges to the same state, but not along the same iterations as one long run.
- Do not set `wannierise.init`; `restart` and `init_w90_chk` set it.
- WannierBerri's localisation jumps each U(k) to the best rotation for the previous neighbours. From the projections this can
  oscillate between two states or stall far from the minimum. Starting from a Wannier90 MLWF gauge (`init_w90_chk`)
  avoids that: for K2Cr3As3 SOC (20 WF) it gave a symmetric gauge with Omega 169.6 A^2 vs 166.9 A^2 unconstrained.
- `num_iter` must be larger than `num_iter_converge + 1`; the config loader
  rejects other values.
- The test looks at centres and spreads, not at the change of the spread
  functional. When centres are fixed by symmetry (for example `t2g` on one
  site) only the spreads matter, and the loop can stop after
  `num_iter_converge + 1` iterations. For slowly converging systems, lower
  `conv_tol` or raise `num_iter_converge`.

`PLAN.md` documents the file formats and conventions in detail.

## Tests

```sh
export WB2RESPACK_FIXTURES=/path/to/fixtures RESPACK_BIN=/path/to/respack/bin
export QE_BIN=/path/to/qe/bin RESPACK_SRC=/path/to/RESPACK-src
scripts/make_si_fixture.sh $WB2RESPACK_FIXTURES/si                     # Si fixture
scripts/make_si_fixture.sh $WB2RESPACK_FIXTURES/tdsi TdSi              # Td-Si fixture
PSEUDO_DIR=/path/to/qe-src/external/wannier90/pseudo \
  scripts/make_te_soc_fixture.sh $WB2RESPACK_FIXTURES/te_soc           # SOC + crystal_sg fixture (Te)
.venv/bin/python -m pytest tests -q                                    # unit + real-fixture tests
scripts/e2e_si_vs_calc_wannier.sh /tmp/e2e                             # compare with RESPACK calc_wannier
```

Real-fixture tests are skipped when `WB2RESPACK_FIXTURES` (or `RESPACK_BIN`) is unset.
