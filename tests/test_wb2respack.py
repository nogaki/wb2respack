"""Synthetic gauge/format checks plus real-fixture wannierise+convert tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from wb2respack import config as config_mod
from wb2respack import convert, qe, respack_io

FIXTURES = Path("/media/shared/kosuke/irflex-build/wb2respack-fixtures")
RESPACK_BIN = Path("/home/nogaki/local/app/respack/respack-20240804/bin")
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


def _write_config(tmp_path: Path, fixture: Path, name: str) -> Path:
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
"""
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

    conf = _write_config(tmp_path, fixture, name)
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
