"""TOML config loading and boundary validation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectionCfg:
    position_frac: tuple[float, float, float]
    orbitals: tuple[str, ...]


RESPACK_BASE_KEYS = ("qe_nscf_save", "dir_wfn", "dir_wan", "dir_model", "qe2respack")
RESPACK_PATH_KEYS = RESPACK_BASE_KEYS + ("nscf_template", "nscf_wannier_in", "wan_outdir")
# Needed by `pp` and `convert` only; `wannierise` runs without them (energies are then absolute).
RESPACK_KEYS = (
    "qe_nscf_save", "dir_wfn", "dir_wan", "dir_model", "qe2respack",
    "nscf_template", "nscf_wannier_in", "wan_outdir", "nbnd_wannier", "smearing", "degauss",
)


@dataclass(frozen=True)
class Config:
    base_dir: Path
    nscf_wannier_prefix: Path
    seedname: Path
    qe_nscf_save: Path | None
    dir_wfn: Path | None
    dir_wan: Path | None
    dir_model: Path | None
    qe2respack: Path | None
    nscf_template: Path | None
    nscf_wannier_in: Path | None
    wan_outdir: Path | None
    nbnd_wannier: int | None
    smearing: str | None
    degauss: float | None
    ib_start: int
    ib_end: int
    ecut_sym: float
    require_converged: bool
    checkpoint_every: int | None
    restart: bool
    init_w90_chk: Path | None
    include_TR: bool
    wannierise: dict
    projections: tuple[ProjectionCfg, ...]
    orbital_shells: dict
    w90: bool
    w90_band_kpt: Path | None
    w90_band_qe: Path | None
    overlap_unitarity_tol: float
    wfn_orthonorm_tol: float
    projection_residual_tol: float
    hamiltonian_tol_ha: float

    def require_respack(self, command: str) -> None:
        missing = [k for k in RESPACK_KEYS if getattr(self, k) is None]
        if missing:
            raise ValueError(f"`{command}` needs the RESPACK keys {missing} in [base]/[preproc]")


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


def _validate_orbitals(projections, orbital_shells) -> None:
    """Validate orbital shell names with WannierBerri's own registry."""
    from . import ensure_gpaw_stub, ensure_numba_cache, register_orbital_shells

    ensure_gpaw_stub()
    ensure_numba_cache()
    from wannierberri.symmetry.orbitals import num_orbitals

    try:
        register_orbital_shells(orbital_shells)
    except Exception as exc:
        raise ValueError(f"invalid wannierberri.orbital_shells: {exc}") from exc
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
    if "respack" in b:
        # RESPACK settings ([base] RESPACK keys, [preproc], [convert]) in their own file;
        # its paths resolve from its own directory.
        rpath = _path(base, b["respack"])
        with rpath.open("rb") as f:
            rdata = tomllib.load(f)
        rb = rdata.get("base", {})
        if set(rdata) - {"base", "preproc", "convert"} or set(rb) - set(RESPACK_BASE_KEYS):
            raise ValueError(f"{rpath} may hold only RESPACK keys in [base], [preproc] and [convert]")
        both = (set(rb) & set(b)) | (set(rdata) & set(data) - {"base"})
        if both:
            raise ValueError(f"{sorted(both)} given both in {conf_path} and {rpath}")
        for sec in (rb, rdata.get("preproc", {})):
            for k in set(sec) & set(RESPACK_PATH_KEYS):
                sec[k] = str(_path(rpath.parent, sec[k]))
        b = {**b, **rb}
        data = {**data, **{k: v for k, v in rdata.items() if k != "base"}}
    p = data.get("preproc", {})
    w = _section(data, "wannierberri")
    c = data.get("convert", {})
    w90 = data.get("w90")
    if not all(isinstance(x, dict) for x in (p, c, w90 or {})):
        raise ValueError("[preproc], [convert] and [w90] must be tables")

    def opt_path(sec, key):
        return _path(base, sec[key]) if key in sec else None

    seedname_raw = _req(b, "seedname", "base")
    seedname = _path(base, seedname_raw)
    if str(seedname_raw).endswith((".json", ".npz")) or str(seedname_raw).endswith(".chk"):
        raise ValueError("base.seedname must be a prefix without extension")

    ib_start = int(_req(w, "ib_start", "wannierberri"))
    ib_end = int(_req(w, "ib_end", "wannierberri"))
    if ib_start < 1 or ib_end < ib_start:
        raise ValueError("require 1 <= ib_start <= ib_end")
    nbnd_wannier = int(p["nbnd_wannier"]) if "nbnd_wannier" in p else None
    if nbnd_wannier is not None and nbnd_wannier < ib_end + 8:
        raise ValueError(f"nbnd_wannier={nbnd_wannier} must be >= ib_end+8={ib_end + 8}")

    shells = w.get("orbital_shells", {})
    if not isinstance(shells, dict) or not all(
        isinstance(v, list) and v and all(isinstance(o, str) for o in v) for v in shells.values()
    ):
        raise ValueError("wannierberri.orbital_shells must map names to non-empty lists of orbital names")

    wsec = w.get("wannierise", {})
    if not isinstance(wsec, dict):
        raise ValueError("wannierberri.wannierise must be a table")
    num_iter = int(wsec.get("num_iter", 1000))
    num_iter_converge = int(wsec.get("num_iter_converge", 3))
    if num_iter <= num_iter_converge + 1:
        raise ValueError(
            f"wannierise.num_iter={num_iter} must be > num_iter_converge+1={num_iter_converge + 1}"
        )
    checkpoint_every = int(w["checkpoint_every"]) if "checkpoint_every" in w else None
    if checkpoint_every is not None and checkpoint_every <= num_iter_converge + 1:
        raise ValueError(
            f"wannierberri.checkpoint_every={checkpoint_every} must be > num_iter_converge+1={num_iter_converge + 1}"
        )
    if "init" in wsec:
        raise ValueError("wannierise.init is set by wb2respack; use wannierberri.restart = true to resume")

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
        nscf_wannier_prefix=_path(base, _req(b, "nscf_wannier_prefix", "base")),
        seedname=seedname,
        qe_nscf_save=opt_path(b, "qe_nscf_save"),
        dir_wfn=opt_path(b, "dir_wfn"),
        dir_wan=opt_path(b, "dir_wan"),
        dir_model=opt_path(b, "dir_model"),
        qe2respack=opt_path(b, "qe2respack"),
        nscf_template=opt_path(p, "nscf_template"),
        nscf_wannier_in=opt_path(p, "nscf_wannier_in"),
        wan_outdir=opt_path(p, "wan_outdir"),
        nbnd_wannier=nbnd_wannier,
        smearing=str(p["smearing"]) if "smearing" in p else None,
        degauss=float(p["degauss"]) if "degauss" in p else None,
        ib_start=ib_start,
        ib_end=ib_end,
        ecut_sym=float(w.get("ecut_sym", 100.0)),
        require_converged=bool(w.get("require_converged", True)),
        checkpoint_every=checkpoint_every,
        restart=bool(w.get("restart", False)),
        init_w90_chk=opt_path(w, "init_w90_chk"),
        include_TR=bool(w.get("include_TR", False)),
        wannierise=dict(wsec),
        projections=tuple(projections),
        orbital_shells={k: tuple(v) for k, v in shells.items()},
        w90=w90 is not None,
        w90_band_kpt=opt_path(w90, "band_kpt") if w90 else None,
        w90_band_qe=opt_path(w90, "band_qe") if w90 else None,
        overlap_unitarity_tol=float(c.get("overlap_unitarity_tol", 1e-4)),
        wfn_orthonorm_tol=float(c.get("wfn_orthonorm_tol", 1e-6)),
        projection_residual_tol=float(c.get("projection_residual_tol", 1e-3)),
        hamiltonian_tol_ha=float(c.get("hamiltonian_tol_ha", 3e-6)),
    )

    if cfg.restart and cfg.init_w90_chk is not None:
        raise ValueError("wannierberri.restart and wannierberri.init_w90_chk are mutually exclusive")

    for tol_name in (
        "overlap_unitarity_tol",
        "wfn_orthonorm_tol",
        "projection_residual_tol",
        "hamiltonian_tol_ha",
    ):
        if getattr(cfg, tol_name) <= 0:
            raise ValueError(f"convert.{tol_name} must be > 0")

    if cfg.w90_band_kpt is not None and cfg.w90_band_qe is not None:
        raise ValueError("give only one of w90.band_kpt and w90.band_qe")
    if validate_orbitals:
        _validate_orbitals(cfg.projections, cfg.orbital_shells)
    return cfg
