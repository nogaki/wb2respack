"""Convert a WannierBerri SAWF checkpoint into RESPACK dir-wan and dir-model."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import ensure_gpaw_stub
from . import qe, respack_io


def transform_point(c0, g_r, k_r, wf_sel, kg_w, k_w, V):
    """One-FBZ-point transform from WB coefficients to RESPACK W / UNT / W_R.

    c0, g_r and k_r are RESPACK's IBZ->FBZ basis; wf_sel, kg_w and k_w are raw
    QE wavefunctions at the WB k-point; V is chk.v_matrix for that k.
    """
    c0 = np.asarray(c0, dtype=np.complex128)
    g_r = np.asarray(g_r, dtype=int)
    k_r = np.asarray(k_r, dtype=float)
    wf_sel = np.asarray(wf_sel, dtype=np.complex128)
    kg_w = np.asarray(kg_w, dtype=int)
    k_w = np.asarray(k_w, dtype=float)
    V = np.asarray(V, dtype=np.complex128)
    if not (
        np.isfinite(c0).all()
        and np.isfinite(wf_sel).all()
        and np.isfinite(V).all()
    ):
        raise ValueError("non-finite input to transform_point")
    if c0.ndim != 2 or g_r.shape != (c0.shape[0], 3):
        raise ValueError("c0/g_r shape mismatch")
    if wf_sel.ndim != 2 or kg_w.ndim != 2 or kg_w.shape[1] != 3 or wf_sel.shape[1] != kg_w.shape[0]:
        raise ValueError("wf_sel/kg_w shape mismatch")
    if V.ndim != 2 or V.shape[0] != wf_sel.shape[0]:
        raise ValueError("V shape mismatch with selected bands")

    dk = k_r - k_w
    g_shift = np.rint(dk).astype(int)
    residual = dk - g_shift
    if np.max(np.abs(residual)) > 1.0e-5:
        raise ValueError(
            f"k_R-k_W is not an integer reciprocal vector (residual {residual.tolist()})"
        )

    index = {}
    for i, g in enumerate(kg_w):
        key = (int(g[0]), int(g[1]), int(g[2]))
        if key in index:
            raise ValueError(f"duplicate Miller index in WB kg: {key}")
        index[key] = i
    idx = np.empty(len(g_r), dtype=int)
    missing = []
    for ig in range(len(g_r)):
        key = tuple(int(x) for x in (g_r[ig] + g_shift))
        if key not in index:
            missing.append(key)
        else:
            idx[ig] = index[key]
    if missing:
        raise ValueError(f"missing {len(missing)} G vectors in WB wavefunction, e.g. {missing[0]}")

    c_aligned = wf_sel[:, idx].T  # (NG0, num_bands)
    W = c_aligned @ V
    UNT = c0.conj().T @ W
    W_R = c0 @ UNT
    if not (np.isfinite(W).all() and np.isfinite(UNT).all() and np.isfinite(W_R).all()):
        raise ValueError("non-finite W/UNT/W_R produced by transform_point")
    return W, UNT, W_R, g_shift


def gate_metrics(W, W_R, UNT, V, e_dir_ha, e_wb_ha) -> dict:
    nw = W.shape[1]
    eye = np.eye(nw, dtype=complex)
    orth = float(np.max(np.abs(W.conj().T @ W - eye)))
    unit = float(np.max(np.abs(UNT.conj().T @ UNT - eye)))
    proj = float(np.linalg.norm(W - W_R, ord="fro") / np.sqrt(float(nw)))
    e_dir = np.asarray(e_dir_ha, dtype=float)
    e_wb = np.asarray(e_wb_ha, dtype=float)
    if e_dir.shape != (UNT.shape[0],) or e_wb.shape != (V.shape[0],):
        raise ValueError("gate_metrics: energy/vector shape mismatch")
    h_dir = UNT.conj().T @ (e_dir[:, None] * UNT)
    h_wb = V.conj().T @ (e_wb[:, None] * V)
    herr = float(np.max(np.abs(h_dir - h_wb)))
    return {
        "wfn_orthonorm": orth,
        "unitarity": unit,
        "projection_residual": proj,
        "hamiltonian_ha": herr,
    }


def _load_chk(chk_npz: Path, meta: dict, nk_xml: int):
    if not chk_npz.is_file():
        raise FileNotFoundError(f"wannierise chk.npz not found (required): {chk_npz}")
    with np.load(chk_npz, allow_pickle=False) as z:
        files = set(z.files)
        for key in ("num_kpts", "num_wann", "num_bands"):
            if key not in files:
                raise RuntimeError(f"{chk_npz} missing {key}")
        nk = int(np.asarray(z["num_kpts"]).item())
        nw = int(np.asarray(z["num_wann"]).item())
        nb = int(np.asarray(z["num_bands"]).item())
        if nk != nk_xml:
            raise RuntimeError(f"chk nk={nk} != nscf_wannier XML nk={nk_xml}")
        if nw != int(meta.get("num_wann", -1)):
            raise RuntimeError(f"chk num_wann={nw} != provenance num_wann={meta.get('num_wann')}")
        if nb != int(meta.get("num_bands", -1)):
            raise RuntimeError(f"chk num_bands={nb} != provenance num_bands={meta.get('num_bands')}")
        vmat = {}
        for ik in range(nk):
            key = f"v_matrix_{ik}"
            if key not in files:
                raise RuntimeError(f"{chk_npz} missing {key} (not wannierised?)")
            vmat[ik] = np.asarray(z[key], dtype=complex)
            if vmat[ik].shape != (nb, nw):
                raise RuntimeError(f"v_matrix[{ik}] shape {vmat[ik].shape} != {(nb, nw)}")
        if "wannier_centers_cart" in files:
            wcc = np.asarray(z["wannier_centers_cart"], dtype=float)
        else:
            wcc = np.asarray(meta["convergence"]["wcc_cart"], dtype=float)
    if wcc.shape != (nw, 3) or not np.isfinite(wcc).all():
        raise RuntimeError("invalid/missing Wannier centers in chk/meta")
    return nk, nw, nb, vmat, wcc


def _check_provenance_and_dirwfn(cfg, meta: dict):
    required = (
        "ib_start",
        "ib_end",
        "num_bands",
        "num_wann",
        "ef_ha",
        "hartree_ev_irrep",
        "ecutwfc",
        "ecutwfc_ha",
        "lattice_bohr", "convergence",
        "nscf_wannier_prefix",
        "xml_sha256",
        "wfc_stats",
        "eig_ha_hash",
        "eig_ha_sample",
    )
    missing = [k for k in required if k not in meta]
    if missing:
        raise RuntimeError(f"provenance metadata missing keys: {missing}")
    if int(meta["ib_start"]) != cfg.ib_start or int(meta["ib_end"]) != cfg.ib_end:
        raise RuntimeError(
            f"config band range [{cfg.ib_start},{cfg.ib_end}] != provenance "
            f"[{meta['ib_start']},{meta['ib_end']}]"
        )
    if int(meta["num_bands"]) != cfg.ib_end - cfg.ib_start + 1:
        raise RuntimeError("provenance num_bands inconsistent with ib_start/ib_end")
    if Path(meta["nscf_wannier_prefix"]).resolve() != Path(cfg.nscf_wannier_prefix).resolve():
        raise RuntimeError(
            f"provenance prefix {meta['nscf_wannier_prefix']} != config {cfg.nscf_wannier_prefix}"
        )

    save_dir = Path(str(cfg.nscf_wannier_prefix) + ".save")
    info = qe.verify_provenance(meta, save_dir)
    if abs(info.ecutwfc_ha - float(meta["ecutwfc_ha"])) > 1e-12:
        raise RuntimeError("nscf_wannier ecutwfc differs from provenance metadata")
    if not np.allclose(info.lattice_bohr, np.asarray(meta["lattice_bohr"], dtype=float), atol=1e-10, rtol=0):
        raise RuntimeError("nscf_wannier lattice differs from provenance metadata")

    dw = respack_io.load_dir_wfn(cfg.dir_wfn)
    if np.max(np.abs(dw.a - np.asarray(meta["lattice_bohr"], dtype=float))) >= 1e-8:
        raise RuntimeError("dir-wfn lattice does not match provenance/nscf_wannier lattice")
    ecut_line1, _ef, _etot = respack_io.read_bandcalc(cfg.dir_wfn)
    if abs(ecut_line1 - 2.0 * float(meta["ecutwfc_ha"])) > 1e-6:
        raise RuntimeError(
            f"dir-wfn ecutwfc ({ecut_line1}/2 Ha) does not match provenance "
            f"{meta['ecutwfc_ha']} Ha"
        )
    if dw.nb < cfg.ib_end:
        raise RuntimeError(f"dir-wfn has {dw.nb} bands < ib_end={cfg.ib_end}")
    return dw, info


def _remove_path(p: Path) -> None:
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.is_dir():
        shutil.rmtree(p)


def _swap_dirs(pairs) -> None:
    """Replace target dirs with staged dirs, keeping backups until both succeed."""
    staged = []
    placed = []
    try:
        for stage, target in pairs:
            target.parent.mkdir(parents=True, exist_ok=True)
            backup = target.parent / (target.name + ".wb2respack.bak")
            if backup.exists():
                shutil.rmtree(backup)
            if target.exists() or target.is_symlink():
                if target.is_symlink() or not target.is_dir():
                    target.unlink()
                    backup = None
                else:
                    target.rename(backup)
            else:
                backup = None
            staged.append((stage, target, backup))
        for stage, target, backup in staged:
            stage.rename(target)
            placed.append(target)
    except Exception:
        for target in placed:
            _remove_path(target)
        for _stage, target, backup in staged:
            if not target.exists() and not target.is_symlink() and backup is not None and backup.exists():
                backup.rename(target)
        raise
    else:
        for _stage, _target, backup in staged:
            if backup is not None and backup.exists():
                shutil.rmtree(backup)


def run_convert(cfg) -> dict:
    meta_path = Path(str(cfg.seedname) + ".wb2respack.json")
    if not meta_path.is_file():
        raise FileNotFoundError(f"provenance metadata not found (run wannierise first): {meta_path}")
    with meta_path.open() as f:
        meta = json.load(f)

    dw, info = _check_provenance_and_dirwfn(cfg, meta)
    nk, nw, nb, vmat, wcc_cart = _load_chk(
        Path(str(cfg.seedname) + ".chk.npz"), meta, nk_xml=info.nk
    )
    if nb != cfg.ib_end - cfg.ib_start + 1:
        raise RuntimeError("chk num_bands does not match config band range")

    points = respack_io.expand_fbz(dw)
    if len(points) != nk:
        raise RuntimeError(
            f"dir-wfn FBZ expansion gives {len(points)} k points, nscf_wannier has {nk}"
        )
    sk0 = np.array([p.k for p in points], dtype=float)
    nkb = respack_io.derive_mesh(sk0)
    ntk = len(points)
    ntb = dw.nb
    hev = float(meta["hartree_ev_irrep"])
    ib0 = cfg.ib_start - 1
    ib1 = cfg.ib_end

    ensure_gpaw_stub()
    from irrep.parsers.espresso import ParserEspresso

    parser = ParserEspresso(str(cfg.nscf_wannier_prefix))
    parser.parse_header()

    # Precompute FK -> WB k mapping by fractional coordinates modulo 1.
    wb_k = np.asarray(info.k_frac, dtype=float)
    map_sk0_to_wb = []
    for jk, pt in enumerate(points):
        diff = wb_k - pt.k[None, :]
        diff -= np.rint(diff)
        matches = np.where(np.max(np.abs(diff), axis=1) < 1.0e-4)[0]
        if len(matches) != 1:
            raise RuntimeError(
                f"FBZ k point jk={jk} {pt.k.tolist()} matches {len(matches)} WB k points (need 1)"
            )
        map_sk0_to_wb.append(int(matches[0]))
    if len(set(map_sk0_to_wb)) != nk:
        raise RuntimeError("FBZ -> WB k point mapping is not bijective")

    cfg.dir_wan.parent.mkdir(parents=True, exist_ok=True)
    cfg.dir_model.parent.mkdir(parents=True, exist_ok=True)
    stage_wan = Path(tempfile.mkdtemp(dir=cfg.dir_wan.parent, prefix=".wb2respack-wan-"))
    stage_model = Path(tempfile.mkdtemp(dir=cfg.dir_model.parent, prefix=".wb2respack-model-"))
    success = False
    max_metrics = {
        "wfn_orthonorm": 0.0,
        "unitarity": 0.0,
        "projection_residual": 0.0,
        "hamiltonian_ha": 0.0,
    }
    hk_list = []
    used_wb = set()
    try:
        respack_io.write_dat_ns_nb(stage_wan / "dat.ns-nb", ntk, ntb)
        f_wan = (stage_wan / "dat.wan").open("wb")
        f_umat = (stage_wan / "dat.umat").open("w")
        try:
            respack_io.write_dat_wan_header(f_wan, nw)
            f_umat.write(f"{nw}\n")
            for jk, pt in enumerate(points):
                ik_wb = map_sk0_to_wb[jk]
                used_wb.add(ik_wb)
                cir = dw.read_wfn(pt.ikirr).T  # (NGI, NB)
                c0 = respack_io.make_c0(pt, dw, cir)
                g_r = respack_io.kg0(pt, dw)
                if g_r.shape[0] != c0.shape[0]:
                    raise RuntimeError(f"jk={jk}: KG0/C0 NG mismatch")
                try:
                    wf_raw, e_raw, kg, kpt = parser.parse_kpoint(ik_wb)
                except Exception as exc:
                    raise RuntimeError(f"failed to parse WB k-point {ik_wb}: {exc}") from exc
                if wf_raw.ndim != 3 or wf_raw.shape[2] != 1:
                    raise RuntimeError(f"k={ik_wb}: spinor wavefunctions are not supported")
                if len(kg) != int(info.npw[ik_wb]):
                    raise RuntimeError(
                        f"k={ik_wb}: len(kg)={len(kg)} != XML npw={info.npw[ik_wb]}"
                    )
                if not np.allclose(kpt, wb_k[ik_wb], atol=1.0e-6, rtol=0):
                    diff = kpt - wb_k[ik_wb]
                    diff -= np.rint(diff)
                    if np.max(np.abs(diff)) > 1.0e-6:
                        raise RuntimeError(f"k={ik_wb}: wfc k-point disagrees with XML")
                wf_sel = np.asarray(wf_raw[ib0:ib1, :, 0], dtype=np.complex128)
                try:
                    W, UNT, W_R, g_shift = transform_point(
                        c0, g_r, pt.k, wf_sel, kg, kpt, vmat[ik_wb]
                    )
                except Exception as exc:
                    raise RuntimeError(f"quality gate 1 failed at jk={jk} (WB k={ik_wb}): {exc}") from exc

                e_dir_ha = np.asarray(dw.eig_ha[pt.ikirr], dtype=float)
                e_wb_ha = np.asarray(e_raw[ib0:ib1], dtype=float) / hev
                metrics = gate_metrics(
                    W, W_R, UNT, vmat[ik_wb], e_dir_ha, e_wb_ha
                )
                for name, val in metrics.items():
                    max_metrics[name] = max(max_metrics[name], float(val))
                tol_map = {
                    "wfn_orthonorm": cfg.wfn_orthonorm_tol,
                    "unitarity": cfg.overlap_unitarity_tol,
                    "projection_residual": cfg.projection_residual_tol,
                    "hamiltonian_ha": cfg.hamiltonian_tol_ha,
                }
                for name, val in metrics.items():
                    if not np.isfinite(val) or val >= tol_map[name]:
                        raise RuntimeError(
                            f"quality gate failed at jk={jk}: {name}={val:.6e} >= tol {tol_map[name]:.1e}"
                        )

                for ib in range(ntb):
                    respack_io.write_dat_umat_line(f_umat, UNT[ib, :])
                respack_io.write_dat_wan_record(f_wan, W_R)
                hk = UNT.conj().T @ (e_dir_ha[:, None] * UNT)
                hk_list.append(hk)
        finally:
            f_wan.close()
            f_umat.close()

        if used_wb != set(range(nk)):
            raise RuntimeError("not all WB k points were consumed by the FBZ map")

        hr_ha = respack_io.hamiltonian_r(sk0, hk_list, nkb, nw)
        hr_ev = hr_ha * respack_io.AU_EV
        centers_bohr = wcc_cart / respack_io.BOHR_TO_ANG

        respack_io.write_dat_wan_center(stage_wan / "dat.wan-center", centers_bohr)
        respack_io.write_dat_h_mat_r(stage_wan / "dat.h_mat_r", hr_ev, nw, nkb)
        respack_io.write_zvo_hr(stage_model / "zvo_hr.dat", hr_ev, nw, nkb)
        respack_io.write_zvo_geom(stage_model / "zvo_geom.dat", dw.a, centers_bohr)

        _swap_dirs([(stage_wan, cfg.dir_wan), (stage_model, cfg.dir_model)])
        success = True
    finally:
        if not success:
            shutil.rmtree(stage_wan, ignore_errors=True)
            shutil.rmtree(stage_model, ignore_errors=True)

    print(
        "wb2respack convert: NWF={} NTK={} nkb={} max gates: "
        "wfn_orthonorm={:.3e} unitarity={:.3e} projection_residual={:.3e} hamiltonian_ha={:.3e}".format(
            nw,
            ntk,
            nkb,
            max_metrics["wfn_orthonorm"],
            max_metrics["unitarity"],
            max_metrics["projection_residual"],
            max_metrics["hamiltonian_ha"],
        )
    )
    return max_metrics
