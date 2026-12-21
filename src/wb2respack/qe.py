"""Quantum ESPRESSO XML inspection, provenance checks, and pp preprocessing."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class XmlInfo:
    save_dir: Path
    xml_sha256: str
    wfc_stats: list
    nbnd: int
    nk: int
    ecutwfc_ha: float
    lattice_bohr: np.ndarray
    k_frac: np.ndarray
    npw: list
    eig_ha: list
    eig_ha_sample: list
    eig_ha_hash: str
    diago_full_acc: bool


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wfc_stats(save_dir) -> list:
    save_dir = Path(save_dir)
    out = []
    for p in sorted(save_dir.iterdir()):
        name = p.name.lower()
        if p.is_file() and name.startswith("wfc") and (name.endswith(".dat") or name.endswith(".hdf5")):
            st = p.stat()
            out.append(
                {
                    "filename": p.name,
                    "size": int(st.st_size),
                    "mtime": float(st.st_mtime),
                    "mtime_ns": int(st.st_mtime_ns),
                }
            )
    return out


def eig_hash(eig_ha) -> str:
    h = hashlib.sha256()
    for row in eig_ha:
        h.update((" ".join(f"{float(v):.16e}" for v in row) + "\n").encode())
    return h.hexdigest()


def parse_xml_info(save_dir, allow_noncolin: bool = False) -> XmlInfo:
    save_dir = Path(save_dir)
    xml_path = save_dir / "data-file-schema.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"QE XML not found: {xml_path}")
    root = ET.parse(xml_path).getroot()
    inp = root.find("input")
    outp = root.find("output")

    noncolin = outp.find("magnetization")
    if noncolin is not None:
        if not allow_noncolin and (noncolin.find("noncolin").text or "").strip().lower() == "true":
            raise ValueError("noncollinear/SOC QE output is not supported")
        if (noncolin.find("lsda").text or "").strip().lower() == "true":
            raise ValueError("spin-polarised (LSDA) QE output is not supported")
    bs = outp.find("band_structure")
    if bs is None:
        raise ValueError(f"QE XML has no band_structure: {xml_path}")
    nbnd = int(bs.find("nbnd").text)
    ks_list = list(bs.iter("ks_energies"))
    nk = len(ks_list)

    try:
        ecutwfc_ha = float(inp.find("basis").find("ecutwfc").text)
    except Exception:
        ecutwfc_ha = float(outp.find("basis_set").find("ecutwfc").text)

    diago_true = False
    if inp is not None:
        ec = inp.find("electron_control")
        if ec is not None and ec.find("diago_full_acc") is not None:
            diago_true = (ec.find("diago_full_acc").text or "").strip().lower() == "true"

    struct = outp.find("atomic_structure")
    cell = struct.find("cell")
    lattice_bohr = np.array(
        [[float(x) for x in cell.find(f"a{i}").text.split()] for i in range(1, 4)],
        dtype=float,
    )
    rl = outp.find("basis_set").find("reciprocal_lattice")
    recip_alat = np.array(
        [[float(x) for x in rl.find(f"b{i}").text.split()] for i in range(1, 4)],
        dtype=float,
    )
    recip_alat_inv = np.linalg.inv(recip_alat)

    k_frac = np.zeros((nk, 3), dtype=float)
    npw = []
    eig_ha = []
    for ik, kse in enumerate(ks_list):
        kcart = np.array([float(x) for x in kse.find("k_point").text.split()], dtype=float)
        k_frac[ik] = kcart @ recip_alat_inv
        npw.append(int(kse.find("npw").text))
        eig_ha.append([float(x) for x in kse.find("eigenvalues").text.split()])

    sample = [list(map(float, eig_ha[0][: min(8, nbnd)]))] if eig_ha else []
    return XmlInfo(
        save_dir=save_dir,
        xml_sha256=_sha256_file(xml_path),
        wfc_stats=wfc_stats(save_dir),
        nbnd=nbnd,
        nk=nk,
        ecutwfc_ha=ecutwfc_ha,
        lattice_bohr=lattice_bohr,
        k_frac=k_frac,
        npw=npw,
        eig_ha=eig_ha,
        eig_ha_sample=sample,
        eig_ha_hash=eig_hash(eig_ha),
        diago_full_acc=diago_true,
    )


def output_structure(save_dir):
    """Lattice (bohr), fractional positions and species names of the <output> structure.

    irrep reads <input>, which holds only the inequivalent atoms when pw.x ran with
    `space_group`/`crystal_sg`; <output> has the expanded cell.
    """
    root = ET.parse(Path(save_dir) / "data-file-schema.xml").getroot()
    st = root.find("output/atomic_structure")
    lattice = np.array([st.find(f"cell/a{i}").text.split() for i in (1, 2, 3)], dtype=float)
    atoms = st.findall("atomic_positions/atom")
    cart = np.array([a.text.split() for a in atoms], dtype=float)
    return lattice, cart @ np.linalg.inv(lattice), [a.attrib["name"] for a in atoms]


def read_filband_kpoints(path, save_dir) -> np.ndarray:
    """k points of a bands.x `filband` file (cartesian, 2pi/alat) in reduced coordinates of save_dir's cell."""
    text = Path(path).read_text()
    nbnd, nks = (int(x) for x in re.search(r"nbnd=\s*(\d+),\s*nks=\s*(\d+)", text).groups())
    kcart = np.array(text.split("/", 1)[1].split(), dtype=float).reshape(nks, 3 + nbnd)[:, :3]
    st = ET.parse(Path(save_dir) / "data-file-schema.xml").getroot().find("output/atomic_structure")
    lattice = np.array([st.find(f"cell/a{i}").text.split() for i in (1, 2, 3)], dtype=float)
    return kcart @ (lattice / float(st.attrib["alat"])).T


def is_noncolin(save_dir) -> bool:
    root = ET.parse(Path(save_dir) / "data-file-schema.xml").getroot()
    return (root.findtext("output/magnetization/noncolin") or "").strip().lower() == "true"


def check_fingerprint(meta: dict, save_dir) -> None:
    """Fail fast if the .save XML or wavefunction files differ from metadata."""
    save_dir = Path(save_dir)
    for key in ("xml_sha256", "wfc_stats"):
        if key not in meta:
            raise RuntimeError(f"provenance metadata missing {key}")
    xml_path = save_dir / "data-file-schema.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"QE XML not found: {xml_path}")
    sha = _sha256_file(xml_path)
    if sha != meta["xml_sha256"]:
        raise RuntimeError(
            f"QE .save fingerprint mismatch for {save_dir}: xml_sha256 {sha} != {meta['xml_sha256']}"
        )
    stats = wfc_stats(save_dir)
    if stats != meta["wfc_stats"]:
        raise RuntimeError(
            f"QE .save fingerprint mismatch for {save_dir}: wfc file stats changed "
            f"(expected {len(meta['wfc_stats'])} files, found {len(stats)})"
        )


def verify_provenance(meta: dict, save_dir) -> XmlInfo:
    check_fingerprint(meta, save_dir)
    for key in ("eig_ha_hash", "eig_ha_sample"):
        if key not in meta:
            raise RuntimeError(f"provenance metadata missing {key}")
    info = parse_xml_info(save_dir)
    if info.eig_ha_hash != meta["eig_ha_hash"]:
        raise RuntimeError("QE .save fingerprint mismatch: eigenvalue hash changed")
    if info.eig_ha_sample != meta["eig_ha_sample"]:
        raise RuntimeError("QE .save fingerprint mismatch: eigenvalue sample changed")
    return info


def _replace_dir_atomic(src: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = target.parent / (target.name + ".wb2respack.bak")
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_dir():
            target.unlink()
        else:
            target.rename(backup)
    try:
        Path(src).rename(target)
    except Exception:
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def run_qe2respack(cfg) -> None:
    """Run qe2respack.py in a temp cwd, then atomically place dir-wfn."""
    if not cfg.qe2respack.is_file():
        raise FileNotFoundError(f"qe2respack.py not found: {cfg.qe2respack}")
    cfg.dir_wfn.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=cfg.dir_wfn.parent, prefix=".wb2respack-q2r-"))
    try:
        cmd = [sys.executable, str(cfg.qe2respack), str(cfg.qe_nscf_save)]
        proc = subprocess.run(cmd, cwd=tmp, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"qe2respack.py failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        out_dir = tmp / "dir-wfn"
        if not out_dir.is_dir():
            raise RuntimeError("qe2respack.py did not create dir-wfn")
        _replace_dir_atomic(out_dir, cfg.dir_wfn)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def ensure_dir_wfn(cfg):
    """Reuse existing dir-wfn after validating it against qe_nscf_save, else build it."""
    from . import respack_io

    info = parse_xml_info(cfg.qe_nscf_save)
    if not cfg.dir_wfn.is_dir():
        run_qe2respack(cfg)
    dw = respack_io.load_dir_wfn(cfg.dir_wfn)
    # Compare k points and eigenvalues with the IBZ nscf XML.
    if dw.nkirr != info.nk or dw.nb != info.nbnd:
        raise ValueError(
            f"existing dir-wfn shape ({dw.nkirr} k, {dw.nb} bands) != XML "
            f"({info.nk} k, {info.nbnd} bands)"
        )
    if not np.allclose(dw.ski, info.k_frac, atol=1e-8, rtol=0):
        raise ValueError("existing dir-wfn k points do not match qe_nscf_save XML")
    if not np.allclose(dw.eig_ha, np.asarray(info.eig_ha), atol=1e-10, rtol=0):
        raise ValueError("existing dir-wfn eigenvalues do not match qe_nscf_save XML")
    return dw, info


# ---------------------------------------------------------------------------
# QE input generation
# ---------------------------------------------------------------------------


def _set_key(body: str, key: str, value: str) -> str:
    pat = re.compile(rf"(?i)(?<![\w]){re.escape(key)}\s*=\s*(?:'[^']*'|\"[^\"]*\"|[^,\n/]+)")
    if pat.search(body):
        return pat.sub(f"{key}={value}", body, count=1)
    body = body.rstrip()
    sep = ", " if body and not body.rstrip().endswith(",") else " "
    return f"{body}{sep}{key}={value}"


def _get_key(body: str, key: str):
    m = re.search(rf"(?i)(?<![\w]){re.escape(key)}\s*=\s*(?:'([^']*)'|\"([^\"]*)\"|([^,\n/]+))", body)
    if not m:
        return None
    return next(g for g in m.groups() if g is not None).strip()


def _rewrite_namelists(text: str, updates: dict) -> str:
    lines = text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"\s*&([A-Za-z_][A-Za-z0-9_]*)", line)
        if m and m.group(1).lower() in updates:
            name = m.group(1).lower()
            body_lines = []
            rest = line[m.end():]
            # namelist starts here; collect until a line whose stripped starts with '/'
            if rest.strip().startswith("/"):
                body = rest.strip()[1:]
                i += 1
            else:
                if rest.strip():
                    body_lines.append(rest)
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("/"):
                    body_lines.append(lines[i])
                    i += 1
                if i >= len(lines):
                    raise ValueError(f"unterminated &{name} namelist")
                tail = lines[i].strip()
                extra = tail[1:]
                if extra.strip():
                    body_lines.append(extra)
                i += 1
                body = " ".join(x.strip() for x in body_lines)
            body = _rewrite_body(name, body, updates[name])
            out.append(f"&{name}")
            out.append("  " + body)
            out.append("/")
            continue
        out.append(line)
        i += 1
    return "\n".join(out) + "\n"


def _rewrite_body(name: str, body: str, upd: dict) -> str:
    for key, val in upd.items():
        if val is None or key.startswith("_"):
            continue
        body = _set_key(body, key, val)
    # Substitute tetrahedra* occupations with configured smearing.
    occ = _get_key(body, "occupations")
    if name == "system" and occ and occ.lower().startswith("tetrahedra"):
        smearing = upd.get("_smearing")
        degauss = upd.get("_degauss")
        if smearing is not None:
            body = _set_key(body, "occupations", f"'{smearing}'")
            if degauss is not None:
                body = _set_key(body, "degauss", degauss)
    return body


def generate_nscf_wannier_in(cfg, sk0: np.ndarray) -> None:
    template = cfg.nscf_template.read_text()
    prefix = Path(str(cfg.nscf_wannier_prefix)).name
    updates = {
        "control": {
            "calculation": "'nscf'",
            "prefix": f"'{prefix}'",
            "outdir": f"'{cfg.wan_outdir}'",
            "wf_collect": ".true.",
        },
        "system": {
            "nbnd": str(cfg.nbnd_wannier),
            "nosym": ".true.",
            "noinv": ".true.",
            "_smearing": cfg.smearing,
            "_degauss": repr(float(cfg.degauss)),
        },
        "electrons": {"diago_full_acc": ".true."},
    }
    text = _rewrite_namelists(template, updates)
    lines = text.splitlines()
    cut = None
    for i, line in enumerate(lines):
        if re.match(r"\s*K_POINTS\b", line, flags=re.I):
            cut = i
            break
    if cut is None:
        raise ValueError("nscf_template has no K_POINTS card")
    out_lines = lines[:cut]
    out_lines.append("K_POINTS {crystal}")
    out_lines.append(str(len(sk0)))
    w = 1.0 / float(len(sk0))
    for k in sk0:
        out_lines.append(f"{k[0]:.12f} {k[1]:.12f} {k[2]:.12f} {w:.12f}")
    cfg.nscf_wannier_in.parent.mkdir(parents=True, exist_ok=True)
    cfg.nscf_wannier_in.write_text("\n".join(out_lines) + "\n")


def run_pp(cfg) -> None:
    from . import respack_io

    info = parse_xml_info(cfg.qe_nscf_save)
    if not info.diago_full_acc:
        print(
            "wb2respack pp: warning: qe_nscf_save electron_control.diago_full_acc is false",
            file=sys.stderr,
        )
    dw, _info = ensure_dir_wfn(cfg)
    points = respack_io.expand_fbz(dw)
    sk0 = np.array([p.k for p in points], dtype=float)
    respack_io.derive_mesh(sk0)

    # Copy the SCF charge density and XML into a separate FBZ outdir.
    prefix = Path(str(cfg.nscf_wannier_prefix)).name
    dst_save = cfg.wan_outdir / f"{prefix}.save"
    src_save = cfg.qe_nscf_save
    if dst_save.resolve() == src_save.resolve():
        raise ValueError("preproc.wan_outdir must be a separate outdir from qe_nscf_save")
    dst_save.mkdir(parents=True, exist_ok=True)
    for name in ("charge-density.dat", "charge-density.hdf5", "data-file-schema.xml"):
        src = src_save / name
        if src.is_file():
            shutil.copy2(src, dst_save / name)
    if not (dst_save / "data-file-schema.xml").is_file():
        raise FileNotFoundError(f"no data-file-schema.xml in {src_save}")

    generate_nscf_wannier_in(cfg, sk0)
    print(
        f"wb2respack pp: wrote {cfg.nscf_wannier_in} ({len(sk0)} FBZ k) and seeded {dst_save}"
    )
