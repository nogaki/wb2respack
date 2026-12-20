"""TOML config loading and boundary validation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectionCfg:
    position_frac: tuple[float, float, float]
    orbitals: tuple[str, ...]


@dataclass(frozen=True)
class Config:
    base_dir: Path
    qe_nscf_save: Path
    nscf_wannier_prefix: Path
    dir_wfn: Path
    dir_wan: Path
    dir_model: Path
    seedname: Path
    qe2respack: Path
    nscf_template: Path
    nscf_wannier_in: Path
    wan_outdir: Path
    nbnd_wannier: int
    smearing: str
    degauss: float
    ib_start: int
    ib_end: int
    ecut_sym: float
    require_converged: bool
    wannierise: dict
    projections: tuple[ProjectionCfg, ...]
    overlap_unitarity_tol: float
    wfn_orthonorm_tol: float
    projection_residual_tol: float
    hamiltonian_tol_ha: float


def _path(base: Path, value) -> Path:
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        p = base / p
    return p.resolve()


def _section(data: dict, name: str) -> dict:
    try:
        sec = data[name]
    except KeyError as exc:
        raise ValueError(f"missing TOML section [{name}]") from exc
    if not isinstance(sec, dict):
        raise ValueError(f"TOML [{name}] must be a table")
    return sec


def _req(sec: dict, key: str, secname: str):
    if key not in sec:
        raise ValueError(f"missing key {secname}.{key}")
    return sec[key]


def _validate_orbitals(projections) -> None:
    """Validate orbital shell names with WannierBerri's own registry."""
    from . import ensure_gpaw_stub, ensure_numba_cache

    ensure_gpaw_stub()
    ensure_numba_cache()
    from wannierberri.symmetry.orbitals import num_orbitals

    for proj in projections:
        for orb in proj.orbitals:
            try:
                num_orbitals(orb)
            except Exception as exc:
                raise ValueError(f"unknown projection orbital {orb!r}: {exc}") from exc


def load_config(path, *, validate_orbitals: bool = True) -> Config:
    conf_path = Path(path).expanduser().resolve()
    with conf_path.open("rb") as f:
        data = tomllib.load(f)
    base = conf_path.parent

    b = _section(data, "base")
    p = _section(data, "preproc")
    w = _section(data, "wannierberri")
    c = _section(data, "convert")

    seedname_raw = _req(b, "seedname", "base")
    seedname = _path(base, seedname_raw)
    if str(seedname_raw).endswith((".json", ".npz")) or str(seedname_raw).endswith(".chk"):
        raise ValueError("base.seedname must be a prefix without extension")

    ib_start = int(_req(w, "ib_start", "wannierberri"))
    ib_end = int(_req(w, "ib_end", "wannierberri"))
    if ib_start < 1 or ib_end < ib_start:
        raise ValueError("require 1 <= ib_start <= ib_end")
    nbnd_wannier = int(_req(p, "nbnd_wannier", "preproc"))
    if nbnd_wannier < ib_end + 8:
        raise ValueError(f"nbnd_wannier={nbnd_wannier} must be >= ib_end+8={ib_end + 8}")

    wsec = w.get("wannierise", {})
    if not isinstance(wsec, dict):
        raise ValueError("wannierberri.wannierise must be a table")
    num_iter = int(wsec.get("num_iter", 1000))
    num_iter_converge = int(wsec.get("num_iter_converge", 3))
    if num_iter <= num_iter_converge + 1:
        raise ValueError(
            f"wannierise.num_iter={num_iter} must be > num_iter_converge+1={num_iter_converge + 1}"
        )

    raw_projs = w.get("projections")
    if not isinstance(raw_projs, list) or not raw_projs:
        raise ValueError("wannierberri.projections must be a non-empty array of tables")
    projections = []
    for i, rp in enumerate(raw_projs):
        if not isinstance(rp, dict):
            raise ValueError(f"projections[{i}] must be a table")
        pos = rp.get("position_frac")
        if not isinstance(pos, list) or len(pos) != 3:
            raise ValueError(f"projections[{i}].position_frac must have length 3")
        orbs = rp.get("orbitals")
        if not isinstance(orbs, list) or not orbs or not all(isinstance(o, str) and o for o in orbs):
            raise ValueError(f"projections[{i}].orbitals must be a non-empty list of strings")
        projections.append(
            ProjectionCfg(
                position_frac=tuple(float(x) for x in pos),
                orbitals=tuple(orbs),
            )
        )

    cfg = Config(
        base_dir=base,
        qe_nscf_save=_path(base, _req(b, "qe_nscf_save", "base")),
        nscf_wannier_prefix=_path(base, _req(b, "nscf_wannier_prefix", "base")),
        dir_wfn=_path(base, _req(b, "dir_wfn", "base")),
        dir_wan=_path(base, _req(b, "dir_wan", "base")),
        dir_model=_path(base, _req(b, "dir_model", "base")),
        seedname=seedname,
        qe2respack=_path(base, _req(b, "qe2respack", "base")),
        nscf_template=_path(base, _req(p, "nscf_template", "preproc")),
        nscf_wannier_in=_path(base, _req(p, "nscf_wannier_in", "preproc")),
        wan_outdir=_path(base, _req(p, "wan_outdir", "preproc")),
        nbnd_wannier=nbnd_wannier,
        smearing=str(_req(p, "smearing", "preproc")),
        degauss=float(_req(p, "degauss", "preproc")),
        ib_start=ib_start,
        ib_end=ib_end,
        ecut_sym=float(w.get("ecut_sym", 100.0)),
        require_converged=bool(w.get("require_converged", True)),
        wannierise=dict(wsec),
        projections=tuple(projections),
        overlap_unitarity_tol=float(c.get("overlap_unitarity_tol", 1e-4)),
        wfn_orthonorm_tol=float(c.get("wfn_orthonorm_tol", 1e-6)),
        projection_residual_tol=float(c.get("projection_residual_tol", 1e-3)),
        hamiltonian_tol_ha=float(c.get("hamiltonian_tol_ha", 3e-6)),
    )

    for tol_name in (
        "overlap_unitarity_tol",
        "wfn_orthonorm_tol",
        "projection_residual_tol",
        "hamiltonian_tol_ha",
    ):
        if getattr(cfg, tol_name) <= 0:
            raise ValueError(f"convert.{tol_name} must be > 0")

    if validate_orbitals:
        _validate_orbitals(cfg.projections)
    return cfg
