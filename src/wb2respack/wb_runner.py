"""WannierBerri/irrep SAWF wannierisation driver and provenance writer."""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
from pathlib import Path

import numpy as np

from . import ensure_gpaw_stub, ensure_numba_cache, register_orbital_shells
from . import qe, respack_io


def _jsonable_wannierise_kwargs(kw: dict) -> dict:
    out = {}
    for k, v in kw.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = list(v)
        else:
            out[k] = str(v)
    return out


def run_wannierise(cfg) -> dict:
    ensure_numba_cache()
    ensure_gpaw_stub()

    import irrep
    import irrep.gvectors
    import wannierberri as wb
    from irrep.bandstructure import BandStructure
    from irrep.spacegroup import SpaceGroup
    from irrep.utility import BOHR
    from wannierberri.symmetry import orbitals as sym_orbitals
    from wannierberri.symmetry.projections import Projection, ProjectionsSet
    from wannierberri.symmetry.sawf import IrrepsIncompatibleError

    # Reject a stray <seedname>.nnkp that WannierData would silently read.
    nnkp_candidates = [
        Path(str(cfg.seedname) + ".nnkp"),
        Path(cfg.seedname.name + ".nnkp"),
    ]
    for nnkp in nnkp_candidates:
        if nnkp.exists():
            raise RuntimeError(f"stray Wannier90 .nnkp file detected: {nnkp} (remove it)")

    register_orbital_shells(cfg.orbital_shells)
    # Validate projection orbital names with WannierBerri's registry.
    for proj in cfg.projections:
        for orb in proj.orbitals:
            try:
                sym_orbitals.num_orbitals(orb)
            except Exception as exc:
                raise ValueError(f"unknown projection orbital {orb!r}: {exc}") from exc

    hev = float(irrep.gvectors.Hartree_eV)
    save_dir = Path(str(cfg.nscf_wannier_prefix) + ".save")
    spinor = qe.is_noncolin(save_dir)
    if cfg.dir_wfn is None:
        ef_ha = 0.0  # no RESPACK: energies stay absolute
    else:
        if spinor:
            raise ValueError("SOC (noncolin) data cannot be used with dir_wfn: RESPACK convert is spin=0 only")
        dw = respack_io.load_dir_wfn(cfg.dir_wfn)
        _ecut_line1, ef_ha, _etot = respack_io.read_bandcalc(cfg.dir_wfn)
        if dw.nb < cfg.ib_end:
            raise ValueError(f"dir-wfn nb={dw.nb} must be >= ib_end={cfg.ib_end}")
    ef_ev = ef_ha * hev

    info = qe.parse_xml_info(save_dir, allow_noncolin=True)
    if info.nbnd < cfg.ib_end + 8:
        raise ValueError(f"nscf_wannier nbnd={info.nbnd} must be >= ib_end+8={cfg.ib_end + 8}")

    wsec = dict(cfg.wannierise)
    outer_max = float(wsec.get("outer_max", np.inf))
    E = np.asarray(info.eig_ha, dtype=float)
    rel_ev = E * hev - ef_ev
    next_rel_min = float(np.min(rel_ev[:, cfg.ib_end]))  # band ib_end+1 (0-based index ib_end)
    if not (outer_max < next_rel_min):
        raise ValueError(
            f"outer_max={outer_max} eV is not below the first unselected band "
            f"(band {cfg.ib_end + 1}) at {next_rel_min} eV relative to EF"
        )
    # ponytail: no degeneracy check at ib_end; outer_max < band ib_end+1 above keeps split
    # multiplets out of the window, and WB's check_irreps validates the selected blocks.

    lattice, positions, names = qe.output_structure(save_dir)
    spacegroup = SpaceGroup.from_cell(
        real_lattice=lattice * BOHR,
        positions=positions,
        typat=[sorted(set(names)).index(n) for n in names],
        spinor=spinor,
        include_TR=cfg.include_TR,
    )
    bs = BandStructure.from_espresso(
        prefix=str(cfg.nscf_wannier_prefix),
        IBstart=cfg.ib_start - 1,
        IBend=cfg.ib_end,
        EF=ef_ev,
        spacegroup=spacegroup,
        read_kpoints=False,
    )
    read_kpoint = bs.kpoint_getter

    def read_kpoint_own_wf(*args, **kwargs):
        # irrep keeps WF[IBstart:IBend] as a view of all nbnd bands; copy so the rest can be freed.
        kp, kw = read_kpoint(*args, **kwargs)
        if kp.WF is not None:
            kp.WF = kp.WF.copy()
        return kp, kw

    bs.kpoint_getter = read_kpoint_own_wf
    bs.read_all_kpoints()

    projections = []
    for pcfg in cfg.projections:
        projections.append(
            Projection(
                position_num=[list(pcfg.position_frac)],
                spacegroup=bs.spacegroup,
                orbital=";".join(pcfg.orbitals),
            )
        )
    ps = ProjectionsSet(projections)

    wd = wb.WannierData.from_bandstructure(
        bs,
        seedname=str(cfg.seedname),
        projections=ps,
        irreducible=False,
        ecut_sym=cfg.ecut_sym,
        files=("mmn", "eig", "amn", "symmetrizer", "bkvec") + (("spn",) if spinor and cfg.w90 else ()),
    )
    del bs

    sig = inspect.signature(wb.wannierise).parameters
    kw = {"sitesym": True}
    kw.update(wsec)
    bad = [k for k in kw if k not in sig]
    if bad:
        raise ValueError(f"unknown [wannierberri.wannierise] keys: {bad}")
    kw["savechk"] = False

    chk_path = Path(str(cfg.seedname) + ".chk")
    saved_chk = Path(str(chk_path) + ".npz")
    meta_path = Path(str(cfg.seedname) + ".wb2respack.json")
    if cfg.restart or cfg.init_w90_chk is not None:
        from wannierberri.w90files.chk import CheckPoint

        if cfg.restart:
            src = saved_chk
            if not src.is_file():
                raise FileNotFoundError(f"wannierberri.restart = true but no checkpoint: {src}")
            old = CheckPoint.from_npz(str(src))
        else:
            # Wannier90 MLWF gauge as the starting point; the W90 run must use these bands, k points and WF order.
            src = Path(str(cfg.init_w90_chk) + ".chk")
            old = CheckPoint.from_w90_file(str(cfg.init_w90_chk))
            dk = (np.asarray(old.kpt_red) - np.asarray(wd.bkvec.kpt_red) + 0.5) % 1 - 0.5
            if np.abs(dk).max() > 1e-6:
                raise ValueError(f"{src}: k points differ from the nscf k points (max {np.abs(dk).max():.1e})")
        want = (wd.mmn.NK, wd.mmn.NB, wd.amn.NW)
        if (old.num_kpts, old.num_bands, old.num_wann) != want:
            raise ValueError(
                f"{src} has (nk, num_bands, num_wann)={(old.num_kpts, old.num_bands, old.num_wann)}, "
                f"this run needs {want}"
            )
        wd.set_file("chk", old, overwrite=True)  # from_bandstructure already set an empty one

    def save_chk():
        # Atomic: a job killed while writing keeps the previous checkpoint.
        chk_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(cfg.seedname) + ".chk.tmp")
        wd.get_file("chk").to_npz(str(tmp), compressed=True)
        os.replace(str(tmp) + ".npz", saved_chk)

    messages = []

    class _MemHandler(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("wannierberri")
    handler = _MemHandler()
    logger.addHandler(handler)
    num_iter = int(kw.get("num_iter", 1000))
    step = cfg.checkpoint_every or num_iter
    init = "restart" if cfg.restart or cfg.init_w90_chk is not None else "amn"
    done = 0
    n_iter = None
    # The old provenance would not match the checkpoint this run overwrites.
    meta_path.unlink(missing_ok=True)
    try:
        # ponytail: restarting each chunk resets WB's Z mixing and localisation rotation,
        # so a chunked run is not bit-identical to one long run; the subspace and gauge are kept.
        while done < num_iter and n_iter is None:
            chunk = min(step, num_iter - done)
            messages.clear()
            try:
                wb.wannierise(wd, **{**kw, "num_iter": chunk, "init": init})
            except IrrepsIncompatibleError as exc:
                raise RuntimeError(f"SAWF irreps check failed: {exc}") from exc
            for msg in messages:
                m = re.search(r"Converged after (\d+) iterations", msg)
                if m:
                    n_iter = done + int(m.group(1))
            done = n_iter if n_iter is not None else done + chunk
            init = "restart"
            save_chk()
            print(f"wb2respack wannierise: {done}/{num_iter} iterations, checkpoint {saved_chk}", flush=True)
    finally:
        logger.removeHandler(handler)

    converged = n_iter is not None
    if not converged and cfg.require_converged:
        raise RuntimeError(
            f"wannierise did not converge within {num_iter} iterations; {saved_chk} kept for "
            "wannierberri.restart = true, no provenance written"
        )

    chk = wd.get_file("chk")

    frozen_mask = None
    if hasattr(chk, "frozen_bands") and chk.frozen_bands is not None:
        frozen_mask = np.asarray(chk.frozen_bands, dtype=int).tolist()

    wcc = np.asarray(chk.wannier_centers_cart, dtype=float)
    spreads = np.asarray(chk.wannier_spreads, dtype=float)
    meta = {
        "version": 1,
        "ib_start": cfg.ib_start,
        "ib_end": cfg.ib_end,
        "num_bands": cfg.ib_end - cfg.ib_start + 1,
        "num_wann": int(chk.num_wann),
        "spinor": spinor,
        "include_TR": cfg.include_TR,
        "spacegroup_size": int(spacegroup.size),
        "qe_band_indices": list(range(cfg.ib_start - 1, cfg.ib_end)),
        "ef_ha": ef_ha,
        "ef_ev": ef_ev,
        "hartree_ev_irrep": hev,
        "froz_min": kw.get("froz_min"),
        "froz_max": kw.get("froz_max"),
        "outer_min": kw.get("outer_min"),
        "outer_max": kw.get("outer_max"),
        "wannierise_kwargs": _jsonable_wannierise_kwargs(kw),
        "frozen_mask": frozen_mask,
        "nscf_wannier_prefix": str(Path(cfg.nscf_wannier_prefix).resolve()),
        "xml_sha256": info.xml_sha256,
        "wfc_stats": info.wfc_stats,
        "eig_ha_sample": info.eig_ha_sample,
        "eig_ha_hash": info.eig_ha_hash,
        "ecutwfc": info.ecutwfc_ha,
        "ecutwfc_ha": info.ecutwfc_ha,
        "lattice_bohr": np.asarray(info.lattice_bohr, dtype=float).tolist(),
        "convergence": {
            "converged": converged,
            "n_iter": n_iter,
            "spreads": spreads.tolist(),
            "wcc_cart": wcc.tolist(),
        },
        "projections": [
            {"position_frac": list(p.position_frac), "orbitals": list(p.orbitals)}
            for p in cfg.projections
        ],
    }
    tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
    with tmp_meta.open("w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    os.replace(tmp_meta, meta_path)

    if cfg.w90:
        from . import w90

        band_k = None if cfg.w90_band_qe is None else qe.read_filband_kpoints(cfg.w90_band_qe, save_dir)
        w90.write_w90(wd, str(cfg.seedname), ef_ev, cfg.w90_band_kpt, band_k)

    print(
        f"wb2respack wannierise: converged={converged} n_iter={n_iter} "
        f"NWF={meta['num_wann']} wrote {saved_chk} and {meta_path}"
    )
    return meta
