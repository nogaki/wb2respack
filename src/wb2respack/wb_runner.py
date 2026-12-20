"""WannierBerri/irrep SAWF wannierisation driver and provenance writer."""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
from pathlib import Path

import numpy as np

from . import ensure_gpaw_stub, ensure_numba_cache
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

    # Validate projection orbital names with WannierBerri's registry.
    for proj in cfg.projections:
        for orb in proj.orbitals:
            try:
                sym_orbitals.num_orbitals(orb)
            except Exception as exc:
                raise ValueError(f"unknown projection orbital {orb!r}: {exc}") from exc

    dw = respack_io.load_dir_wfn(cfg.dir_wfn)
    _ecut_line1, ef_ha, _etot = respack_io.read_bandcalc(cfg.dir_wfn)
    hev = float(irrep.gvectors.Hartree_eV)
    ef_ev = ef_ha * hev

    save_dir = Path(str(cfg.nscf_wannier_prefix) + ".save")
    info = qe.parse_xml_info(save_dir)
    if info.nbnd < cfg.ib_end + 8:
        raise ValueError(f"nscf_wannier nbnd={info.nbnd} must be >= ib_end+8={cfg.ib_end + 8}")
    if dw.nb < cfg.ib_end:
        raise ValueError(f"dir-wfn nb={dw.nb} must be >= ib_end={cfg.ib_end}")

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
    boundary_gap = float(np.min((E[:, cfg.ib_end] - E[:, cfg.ib_end - 1]) * hev))
    if boundary_gap <= 1.0e-4:
        raise ValueError(
            f"ib_end={cfg.ib_end} splits a degenerate multiplet (min gap {boundary_gap} eV)"
        )

    bs = BandStructure.from_espresso(
        prefix=str(cfg.nscf_wannier_prefix),
        IBstart=cfg.ib_start - 1,
        IBend=cfg.ib_end,
        EF=ef_ev,
        include_TR=False,
    )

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
        files=("mmn", "eig", "amn", "symmetrizer", "bkvec"),
    )

    sig = inspect.signature(wb.wannierise).parameters
    kw = {"sitesym": True}
    kw.update(wsec)
    bad = [k for k in kw if k not in sig]
    if bad:
        raise ValueError(f"unknown [wannierberri.wannierise] keys: {bad}")
    kw["savechk"] = False

    messages = []

    class _MemHandler(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("wannierberri")
    handler = _MemHandler()
    logger.addHandler(handler)
    try:
        try:
            wb.wannierise(wd, **kw)
        except IrrepsIncompatibleError as exc:
            raise RuntimeError(f"SAWF irreps check failed: {exc}") from exc
    finally:
        logger.removeHandler(handler)

    n_iter = None
    for msg in messages:
        m = re.search(r"Converged after (\d+) iterations", msg)
        if m:
            n_iter = int(m.group(1))
    converged = n_iter is not None
    if not converged and cfg.require_converged:
        raise RuntimeError(
            f"wannierise did not converge within {kw.get('num_iter')} iterations; "
            "refusing to write chk.npz / provenance"
        )

    chk = wd.get_file("chk")
    chk_path = Path(str(cfg.seedname) + ".chk")
    chk_path.parent.mkdir(parents=True, exist_ok=True)
    chk.to_npz(str(chk_path), compressed=True)
    saved_chk = Path(str(chk_path) + ".npz")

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
    meta_path = Path(str(cfg.seedname) + ".wb2respack.json")
    tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
    with tmp_meta.open("w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    os.replace(tmp_meta, meta_path)

    print(
        f"wb2respack wannierise: converged={converged} n_iter={n_iter} "
        f"NWF={meta['num_wann']} wrote {saved_chk} and {meta_path}"
    )
    return meta
