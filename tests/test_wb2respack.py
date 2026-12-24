"""Synthetic gauge/format checks plus real-fixture wannierise+convert tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wb2respack import config as config_mod
from wb2respack import convert, qe, respack_io

# Real-data tests skip unless these point to the fixtures (scripts/make_*_fixture.sh) and RESPACK.
FIXTURES = Path(os.environ.get("WB2RESPACK_FIXTURES", "/nonexistent"))
RESPACK_BIN = Path(os.environ.get("RESPACK_BIN", "/nonexistent"))
Q2R = RESPACK_BIN / "qe2respack.py"


def _random_unitary(n, rng):
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    q = q @ np.diag(d / np.abs(d))
    return q


def test_synthetic_gauge_covariance_and_rejections(tmp_path):
    rng = np.random.default_rng(1234)
    ntb, nb, nw = 6, 3, 3
    ng0, npw = 10, 10
    k_r = np.array([-0.25, 0.5, -0.25])
    k_w = np.array([0.75, -0.5, 0.75])
    g_r = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0],
         [0, -1, 0], [0, 0, -1], [1, 1, 0], [0, -1, -1], [-1, 0, 1]],
        dtype=int,
    )
    # 2x2x2 gamma-centered mesh
    mesh = np.array([[i / 2.0, j / 2.0, l / 2.0]
                     for i in range(2) for j in range(2) for l in range(2)])
    c0 = rng.normal(size=(ng0, ntb)) + 1j * rng.normal(size=(ng0, ntb))
    wf_sel = rng.normal(size=(nb, npw)) + 1j * rng.normal(size=(nb, npw))
    V0 = rng.normal(size=(nb, nw)) + 1j * rng.normal(size=(nb, nw))
    Q = _random_unitary(nb, rng)

    g_shift_true = np.rint(k_r - k_w).astype(int)
    assert np.any(g_shift_true != 0)
    kg_w = g_r + g_shift_true
    W0, UNT0, WR0, gs0 = convert.transform_point(c0, g_r, k_r, wf_sel, kg_w, k_w, V0)

    # C -> C Q, V -> Q^H V
    wf_sel_q = (Q.T @ wf_sel)
    V1 = Q.conj().T @ V0
    W1, UNT1, WR1, _ = convert.transform_point(c0, g_r, k_r, wf_sel_q, kg_w, k_w, V1)
    assert np.max(np.abs(WR1 - WR0)) < 1e-12
    assert np.max(np.abs(UNT1 - UNT0)) < 1e-12
    assert np.max(np.abs(W1 - W0)) < 1e-12

    # H_K and H(R) invariance
    e_dir = np.array([-1.0, 0.2, 1.4, 2.1, -0.5, 0.7])
    hk0 = UNT0.conj().T @ (e_dir[:, None] * UNT0)
    hk1 = UNT1.conj().T @ (e_dir[:, None] * UNT1)
    assert np.max(np.abs(hk1 - hk0)) < 1e-12
    hr0 = respack_io.hamiltonian_r(mesh, np.array([hk0] * len(mesh)), (2, 2, 2), nw)
    hr1 = respack_io.hamiltonian_r(mesh, np.array([hk1] * len(mesh)), (2, 2, 2), nw)
    assert np.max(np.abs(hr1 - hr0)) < 1e-12

    # Missing G is rejected.
    kg_bad = kg_w.copy()
    kg_bad[0] += 100
    with pytest.raises(ValueError, match="missing"):
        convert.transform_point(c0, g_r, k_r, wf_sel, kg_bad, k_w, V0)

    # Non-finite input is rejected.
    wf_nan = wf_sel.copy()
    wf_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        convert.transform_point(c0, g_r, k_r, wf_nan, kg_w, k_w, V0)

    # Wrong .save fingerprint is rejected.
    save = tmp_path / "dummy.save"
    save.mkdir()
    (save / "data-file-schema.xml").write_text("dummy")
    meta = {
        "xml_sha256": "0" * 64,
        "wfc_stats": qe.wfc_stats(save),
    }
    with pytest.raises(RuntimeError, match="fingerprint"):
        qe.check_fingerprint(meta, save)


def _write_config(tmp_path: Path, fixture: Path, name: str, extra: str = "") -> Path:
    conf = tmp_path / "wb2respack.toml"
    conf.write_text(
        f"""
[base]
qe_nscf_save = "{fixture / 'tmp_ibz' / 'si.save'}"
nscf_wannier_prefix = "{fixture / 'tmp_wan' / 'si'}"
dir_wfn = "{fixture / 'dir-wfn'}"
dir_wan = "{(tmp_path / 'dir-wan').as_posix()}"
dir_model = "{(tmp_path / 'dir-model').as_posix()}"
seedname = "{(tmp_path / 'wannier').as_posix()}"
qe2respack = "{Q2R}"

[preproc]
nscf_template = "{fixture / 'nscf_wan.in'}"
nscf_wannier_in = "{(tmp_path / 'nscf_wannier.in').as_posix()}"
wan_outdir = "{(tmp_path / 'work_wan').as_posix()}"
nbnd_wannier = 16
smearing = "gaussian"
degauss = 0.01

[wannierberri]
ib_start = 1
ib_end = 4
ecut_sym = 100.0
require_converged = true

[wannierberri.wannierise]
sitesym = true
froz_min = -100.0
froz_max = 0.5
outer_min = -100.0
outer_max = 0.5
num_iter = 1000
conv_tol = 1e-9
num_iter_converge = 3
mix_ratio_z = 0.5
localise = true

[[wannierberri.projections]]
position_frac = [0.125, 0.125, 0.125]
orbitals = ["s"]

[convert]
overlap_unitarity_tol = 1e-4
wfn_orthonorm_tol = 1e-6
projection_residual_tol = 1e-3
hamiltonian_tol_ha = 3e-6
""" + extra
    )
    return conf


def _compile_reader(tmp_path: Path) -> Path:
    exe = tmp_path / "read_dir_wan"
    src = Path(__file__).with_name("read_dir_wan.f90")
    proc = subprocess.run(
        ["gfortran", "-O0", "-o", str(exe), str(src)],
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return exe


def _run_reader(tmp_path: Path, exe: Path, ntk, nwf, nkb, ngi_list) -> dict:
    (tmp_path / "ngi.txt").write_text("\n".join(str(x) for x in ngi_list) + "\n")
    proc = subprocess.run(
        [str(exe), str(ntk), str(nwf), str(nkb[0]), str(nkb[1]), str(nkb[2])],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, vals = line.split("=", 1)
            out[key.strip()] = [float(x) for x in vals.split()]
    return out


@pytest.mark.parametrize("name", ["si", "tdsi"])
def test_real_fixture_wannierise_and_convert(name, tmp_path, monkeypatch):
    fixture = FIXTURES / name
    if not fixture.is_dir():
        pytest.skip(f"fixture not available: {fixture}")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / ".numba_cache"))

    kpt = _write_band_kpt(tmp_path)
    conf = _write_config(tmp_path, fixture, name, f'\n[w90]\nband_kpt = "{kpt}"\n')
    cfg = config_mod.load_config(conf, validate_orbitals=False)
    from wb2respack import wb_runner

    meta = wb_runner.run_wannierise(cfg)
    assert meta["convergence"]["converged"] is True
    metrics = convert.run_convert(cfg)
    assert metrics["unitarity"] < 1e-6
    assert metrics["wfn_orthonorm"] < 1e-6

    dir_wan = tmp_path / "dir-wan"
    dir_model = tmp_path / "dir-model"
    for fname in ("dat.wan", "dat.umat", "dat.ns-nb", "dat.wan-center", "dat.h_mat_r"):
        assert (dir_wan / fname).is_file()
    for fname in ("zvo_hr.dat", "zvo_geom.dat"):
        assert (dir_model / fname).is_file()

    # Fortran compatibility reader (RESPACK-exact read statements).
    dw = respack_io.load_dir_wfn(cfg.dir_wfn)
    pts = respack_io.expand_fbz(dw)
    sk0 = np.array([p.k for p in pts])
    nkb = respack_io.derive_mesh(sk0)
    ngi_list = [len(respack_io.kg0(p, dw)) for p in pts]
    exe = _compile_reader(tmp_path)
    rb = _run_reader(tmp_path, exe, len(pts), meta["num_wann"], nkb, ngi_list)

    nwf = meta["num_wann"]
    ntk = len(pts)
    assert int(round(rb["nwf ntk"][0])) == nwf
    assert int(round(rb["nwf ntk"][1])) == ntk
    assert abs(rb["trace_sum"][0] - ntk * nwf) < 1e-6 * ntk * nwf
    assert rb["wan_norm_maxdev"][0] < 1e-2
    expected_c1 = np.asarray(meta["convergence"]["wcc_cart"])[0] / respack_io.BOHR_TO_ANG
    assert np.allclose(rb["center_1"][:3], expected_c1, atol=1e-8)
    assert np.isfinite(rb["hmat_sum"][0]) and rb["hmat_sum"][0] > 0
    assert np.isfinite(rb["hmat00_1_1"]).all()

    # Wannier90-format outputs: all four bands are frozen, so _band.dat reproduces DFT (absolute eV).
    _check_band_dat_gamma(tmp_path / "wannier", fixture / "tmp_wan" / "si.save", 1, 4)
    for ext in (".eig", ".amn", ".mmn", "_hr.dat"):
        assert (tmp_path / ("wannier" + ext)).is_file()


def _write_band_kpt(tmp_path: Path) -> Path:
    kpt = tmp_path / "band.kpt"
    kpt.write_text("3\n0.0 0.0 0.0 1.0\n0.25 0.0 0.0 1.0\n0.5 0.0 0.0 1.0\n")
    return kpt


def _read_band_dat(path: Path) -> np.ndarray:
    """(nband, nk, 2) from a Wannier90 _band.dat."""
    blocks = path.read_text().strip().split("\n  \n")
    return np.array([np.loadtxt(b.splitlines()) for b in blocks])


def _check_band_dat_gamma(seed: Path, save: Path, ib_start: int, ib_end: int) -> np.ndarray:
    import irrep.gvectors

    bands = _read_band_dat(Path(str(seed) + "_band.dat"))
    info = qe.parse_xml_info(save, allow_noncolin=True)
    ik = int(np.argmin(np.linalg.norm(info.k_frac - np.rint(info.k_frac), axis=1)))
    dft = np.array(info.eig_ha[ik][ib_start - 1:ib_end]) * irrep.gvectors.Hartree_eV
    assert np.allclose(np.sort(bands[:, 0, 1]), dft, atol=2e-6), (bands[:, 0, 1], dft)
    return bands


def test_register_orbital_shells():
    from wb2respack import ensure_gpaw_stub, register_orbital_shells

    ensure_gpaw_stub()
    from wannierberri.symmetry.orbitals import num_orbitals

    register_orbital_shells({"dE_test": ["dx2-y2", "dxy"]})
    register_orbital_shells({"dE_test": ["dx2-y2", "dxy"], "dz2_test": ["dz2"]})  # idempotent
    assert num_orbitals("dz2_test;dE_test") == 3
    with pytest.raises(AssertionError):
        register_orbital_shells({"t2g": ["dz2"]})  # clashes with WannierBerri's own t2g


def test_output_structure_reads_expanded_cell(tmp_path):
    save = tmp_path / "x.save"
    save.mkdir()
    cell = "<cell><a1>2 0 0</a1><a2>0 2 0</a2><a3>0 0 2</a3></cell>"
    (save / "data-file-schema.xml").write_text(
        f"""<root><input><atomic_structure>{cell}<atomic_positions>
<atom name="Te">0 0 0</atom></atomic_positions></atomic_structure></input>
<output><magnetization><noncolin>true</noncolin></magnetization><atomic_structure alat="1.0">{cell}<atomic_positions>
<atom name="Te">0 0 0</atom><atom name="Te">1 1 1</atom></atomic_positions></atomic_structure></output></root>"""
    )
    band = tmp_path / "x.band"  # bands.x filband: k in cartesian 2pi/alat (alat = 1 bohr here)
    band.write_text(" &plot nbnd=   2, nks=     2 /\n 0.0 0.0 0.0\n 1.0 2.0\n 0.25 0.0 0.0\n 1.5 2.5\n")
    assert np.allclose(qe.read_filband_kpoints(band, save), [[0, 0, 0], [0.5, 0, 0]])
    lattice, pos, names = qe.output_structure(save)
    assert names == ["Te", "Te"]
    assert np.allclose(pos, [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert qe.is_noncolin(save)


def test_fortran_e16_8():
    from wb2respack.w90 import fortran_e16_8

    assert fortran_e16_8(0.0) == "  0.00000000E+00"
    assert fortran_e16_8(8.4808135) == "  0.84808135E+01"
    assert fortran_e16_8(0.0036337034) == "  0.36337034E-02"
    assert fortran_e16_8(-12.3456789) == " -0.12345679E+02"
    assert fortran_e16_8(9.999999999) == "  0.10000000E+02"


def test_config_without_respack_keys(tmp_path):
    from wb2respack.cli import main

    conf = tmp_path / "c.toml"
    conf.write_text("""
[base]
nscf_wannier_prefix = "work/x"
seedname = "wannier"
[wannierberri]
ib_start = 1
ib_end = 4
orbital_shells = { dE = ["dx2-y2", "dxy"] }
[[wannierberri.projections]]
position_frac = [0, 0, 0]
orbitals = ["dE"]
""")
    cfg = config_mod.load_config(conf, validate_orbitals=False)
    assert cfg.dir_wfn is None and not cfg.w90 and cfg.orbital_shells == {"dE": ("dx2-y2", "dxy")}
    with pytest.raises(ValueError, match="RESPACK keys"):
        cfg.require_respack("convert")
    assert main(["convert", str(conf)]) == 1

    # RESPACK settings in their own file; its paths resolve from its own directory.
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "respack.toml").write_text("""
[base]
qe_nscf_save = "ibz/x.save"
dir_wfn = "dir-wfn"
dir_wan = "dir-wan"
dir_model = "dir-model"
qe2respack = "qe2respack.py"
[preproc]
nscf_template = "nscf.in"
nscf_wannier_in = "nscf_wannier.in"
wan_outdir = "wan"
nbnd_wannier = 12
smearing = "gaussian"
degauss = 0.01
""")
    text = conf.read_text()
    conf.write_text(text.replace('seedname = "wannier"', 'seedname = "wannier"\nrespack = "r/respack.toml"'))
    cfg2 = config_mod.load_config(conf, validate_orbitals=False)
    cfg2.require_respack("convert")
    assert cfg2.dir_wfn == (tmp_path / "r" / "dir-wfn").resolve()
    assert cfg2.wan_outdir == (tmp_path / "r" / "wan").resolve() and cfg2.nbnd_wannier == 12
    assert cfg2.projections == cfg.projections
    conf.write_text(conf.read_text() + '[preproc]\nnbnd_wannier = 13\n')
    with pytest.raises(ValueError, match="given both"):
        config_mod.load_config(conf, validate_orbitals=False)


def test_si_without_respack_matches_respack_mode(tmp_path, monkeypatch):
    """Absolute-energy mode (no dir-wfn) gives the same bands as the RESPACK mode."""
    fixture = FIXTURES / "si"
    if not fixture.is_dir():
        pytest.skip(f"fixture not available: {fixture}")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / ".numba_cache"))
    from wb2respack import wb_runner

    kpt = _write_band_kpt(tmp_path)
    a = tmp_path / "a"
    a.mkdir()
    cfg = config_mod.load_config(_write_config(a, fixture, "si", f'\n[w90]\nband_kpt = "{kpt}"\n'))
    wb_runner.run_wannierise(cfg)
    ef = respack_io.read_bandcalc(fixture / "dir-wfn")[1] * 27.211386245988
    conf = tmp_path / "b.toml"
    conf.write_text(f"""
[base]
nscf_wannier_prefix = "{fixture / 'tmp_wan' / 'si'}"
seedname = "{tmp_path / 'b'}"
[wannierberri]
ib_start = 1
ib_end = 4
[wannierberri.wannierise]
froz_min = {ef - 100}
froz_max = {ef + 0.5}
outer_min = {ef - 100}
outer_max = {ef + 0.5}
num_iter = 1000
conv_tol = 1e-9
[[wannierberri.projections]]
position_frac = [0.125, 0.125, 0.125]
orbitals = ["s"]
[w90]
band_kpt = "{kpt}"
""")
    meta = wb_runner.run_wannierise(config_mod.load_config(conf))
    assert meta["ef_ev"] == 0.0
    band_a = _read_band_dat(a / "wannier_band.dat")
    band_b = _check_band_dat_gamma(tmp_path / "b", fixture / "tmp_wan" / "si.save", 1, 4)
    assert np.allclose(band_a, band_b, atol=1e-5)


def test_te_soc_space_group_input_without_respack(tmp_path, monkeypatch):
    """SOC + `crystal_sg` input (XML <input> has 1 of 3 atoms), RESPACK-free, with time reversal."""
    fixture = FIXTURES / "te_soc"
    if not fixture.is_dir():
        pytest.skip(f"fixture not available: {fixture} (scripts/make_te_soc_fixture.sh)")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / ".numba_cache"))
    from wb2respack import wb_runner

    save = fixture / "tmp" / "te.save"
    pos = qe.output_structure(save)[1][0]
    kpt = _write_band_kpt(tmp_path)
    conf = tmp_path / "te.toml"
    conf.write_text(f"""
[base]
nscf_wannier_prefix = "{fixture / 'tmp' / 'te'}"
seedname = "{tmp_path / 'te'}"
[wannierberri]
ib_start = 7
ib_end = 24
include_TR = true
[wannierberri.wannierise]
froz_min = -1.0
froz_max = 9.5
outer_min = -1.0
outer_max = 9.5
num_iter = 1000
conv_tol = 1e-9
localise = false
[[wannierberri.projections]]
position_frac = {list(map(float, pos))}
orbitals = ["p"]
[w90]
band_kpt = "{kpt}"
""")
    meta = wb_runner.run_wannierise(config_mod.load_config(conf))
    assert meta["spinor"] is True and meta["num_wann"] == 18
    assert meta["spacegroup_size"] == 12  # P3_121 (6 ops) x time reversal
    assert meta["convergence"]["converged"] is True
    _check_band_dat_gamma(tmp_path / "te", save, 7, 24)
    assert (tmp_path / "te.spn").is_file() and (tmp_path / "te.chk").is_file()


def test_unconverged_checkpoint_and_restart(tmp_path, monkeypatch):
    """An unconverged run keeps chk.npz (no provenance); restart = true resumes from it in chunks."""
    fixture = FIXTURES / "si"
    if not fixture.is_dir():
        pytest.skip(f"fixture not available: {fixture}")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / ".numba_cache"))
    from wb2respack import wb_runner

    kpt = _write_band_kpt(tmp_path)
    ef = respack_io.read_bandcalc(fixture / "dir-wfn")[1] * 27.211386245988

    def run(seed, wb_extra, num_iter, conv_tol):
        conf = tmp_path / f"{seed}.toml"
        conf.write_text(f"""
[base]
nscf_wannier_prefix = "{fixture / 'tmp_wan' / 'si'}"
seedname = "{tmp_path / seed}"
[wannierberri]
ib_start = 1
ib_end = 4
{wb_extra}
[wannierberri.wannierise]
froz_min = {ef - 100}
froz_max = {ef - 3}
outer_min = {ef - 100}
outer_max = {ef + 0.5}
num_iter = {num_iter}
conv_tol = {conv_tol}
mix_ratio_z = 0.5
[[wannierberri.projections]]
position_frac = [0.125, 0.125, 0.125]
orbitals = ["s"]
[w90]
band_kpt = "{kpt}"
""")
        return wb_runner.run_wannierise(config_mod.load_config(conf))

    ref = run("ref", "", 1000, 1e-9)
    with pytest.raises(RuntimeError, match="did not converge"):
        run("a", "checkpoint_every = 5", 12, 1e-30)  # chunks 5, 5, 2
    assert (tmp_path / "a.chk.npz").is_file() and not (tmp_path / "a.wb2respack.json").exists()
    meta = run("a", "restart = true", 1000, 1e-9)
    assert meta["convergence"]["converged"] is True
    assert meta["convergence"]["n_iter"] < ref["convergence"]["n_iter"]  # resumed, not from amn
    assert np.allclose(meta["convergence"]["spreads"], ref["convergence"]["spreads"], atol=1e-6)
    assert np.allclose(_read_band_dat(tmp_path / "a_band.dat"), _read_band_dat(tmp_path / "ref_band.dat"), atol=1e-5)
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        run("b", "restart = true", 1000, 1e-9)

    # Start from the Wannier90 checkpoint that [w90] wrote for the converged reference gauge.
    meta = run("c", f'init_w90_chk = "{tmp_path / "ref"}"', 1000, 1e-9)
    assert meta["convergence"]["n_iter"] < ref["convergence"]["n_iter"]
    assert np.allclose(meta["convergence"]["spreads"], ref["convergence"]["spreads"], atol=1e-6)



def test_write_chk_layout(tmp_path):
    """<seed>.chk reads back in WannierBerri; u_matrix and m_matrix follow Wannier90's Fortran order."""
    from types import SimpleNamespace

    from scipy.io import FortranFile
    from wannierberri.w90files.chk import CheckPoint

    from wb2respack.w90 import write_chk

    rng = np.random.default_rng(7)
    nk, nw, nnb = 8, 3, 2
    lat = np.array([[3.0, 0, 0], [-1.5, 2.6, 0], [0, 0, 5.0]])
    kpt = np.array([[i, j, l] for i in (0, 0.5) for j in (0, 0.5) for l in (0, 0.5)])
    v = {ik: _random_unitary(nw, rng) for ik in range(nk)}
    chk = CheckPoint(real_lattice=lat, v_matrix=v, kpt_red=kpt, mp_grid=[2, 2, 2],
                     wannier_centers_cart=rng.normal(size=(nw, 3)), wannier_spreads=rng.random(nw))
    nb = {ik: rng.integers(nk, size=nnb) for ik in range(nk)}
    mmn = SimpleNamespace(data={ik: rng.normal(size=(nnb, nw, nw)) + 1j * rng.normal(size=(nnb, nw, nw))
                                for ik in range(nk)})
    seed = str(tmp_path / "x")
    sites = np.zeros((nw, 3))
    write_chk(chk, mmn, SimpleNamespace(NNB=nnb, neighbours=nb), seed, sites)

    back = CheckPoint.from_w90_file(seed)
    assert all(np.allclose(back.v_matrix[ik], v[ik]) for ik in range(nk))
    assert np.array_equal(back.wannier_centers_cart, sites)
    with FortranFile(seed + ".chk") as f:
        records = [f.read_record("u1") for _ in range(17)]
    m = records[14].view(complex).reshape((nw, nw, nnb, nk), order="F")
    ik, ib = 5, 1
    assert np.allclose(m[:, :, ib, ik], v[ik].conj().T @ mmn.data[ik][ib] @ v[nb[ik][ib]])
    assert records[9].view("i4")[0] == nnb and records[12].view("i4")[0] == 0
    with pytest.raises(NotImplementedError):
        write_chk(SimpleNamespace(num_kpts=1, num_wann=1, num_bands=2), mmn, None, seed)
