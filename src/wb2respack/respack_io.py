"""RESPACK dir-wfn reader, IBZ->FBZ expansion, and dir-wan/dir-model writers."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

TWO_PI = 2.0 * np.pi
BOHR_TO_ANG = 0.529177210903
AU_EV = 27.21151  # RESPACK constant (m_rd_dat_wan.f90 / m_wrt_model.f90)
MATCH_TOL = 1.0e-4


class FbzPoint(NamedTuple):
    k: np.ndarray
    ikirr: int
    iop: int
    trs: int
    rw: np.ndarray


@dataclass(frozen=True)
class DirWfn:
    a: np.ndarray
    b: np.ndarray
    rg: np.ndarray
    pg: np.ndarray
    nnp: int
    ski: np.ndarray
    kgi: list
    eig_ha: np.ndarray
    ef_ha: float
    ecut_psi: float
    path: Path

    @property
    def nb(self) -> int:
        return int(self.eig_ha.shape[1])

    @property
    def nsym(self) -> int:
        return int(self.rg.shape[0])

    @property
    def nkirr(self) -> int:
        return int(self.ski.shape[0])

    def read_wfn(self, ik: int) -> np.ndarray:
        """Read wavefunction coefficients of one IBZ k as (nb, ngi)."""
        ng = len(self.kgi[ik])
        nb = self.nb
        rec = 16 * ng  # complex128 per G
        per_band = 8 + rec
        prefix = sum(nb * (16 * len(self.kgi[k]) + 8) for k in range(ik))
        offset = 12 + prefix  # 4+4+4 header (ncomp=1)
        with (self.path / "dat.wfn").open("rb") as f:
            f.seek(0)
            hdr = f.read(12)
            if len(hdr) != 12:
                raise ValueError("dat.wfn is truncated")
            mark0, ncomp, mark1 = struct.unpack("<iii", hdr)
            if mark0 != 4 or mark1 != 4 or ncomp != 1:
                raise ValueError("dat.wfn: expected ncomp=1 unformatted header")
            f.seek(offset)
            raw = f.read(per_band * nb)
        if len(raw) != per_band * nb:
            raise ValueError(f"dat.wfn truncated at ik={ik}")
        out = np.empty((nb, ng), dtype=np.complex128)
        pos = 0
        for ib in range(nb):
            m0 = struct.unpack_from("<i", raw, pos)[0]
            if m0 != rec:
                raise ValueError(f"dat.wfn: bad record length at ik={ik}, ib={ib}: {m0} != {rec}")
            pos += 4
            out[ib] = np.frombuffer(raw, dtype="<c16", count=ng, offset=pos)
            pos += rec
            m1 = struct.unpack_from("<i", raw, pos)[0]
            if m1 != rec:
                raise ValueError(f"dat.wfn: bad trailing record length at ik={ik}, ib={ib}")
            pos += 4
        return out


def read_bandcalc(path) -> tuple[float, float, float]:
    with (Path(path) / "dat.bandcalc").open() as f:
        vals = [float(f.readline()) for _ in range(3)]
    return vals[0], vals[1], vals[2]


def _read_lattice(path: Path) -> np.ndarray:
    a = np.loadtxt(path / "dat.lattice", dtype=float)
    a = np.asarray(a, dtype=float).reshape(3, 3)
    return a


def _compute_b(a: np.ndarray) -> np.ndarray:
    # rows b_i with a_i . b_j = 2 pi delta_ij
    return TWO_PI * np.linalg.inv(a).T


def load_dir_wfn(path) -> DirWfn:
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"dir-wfn not found: {path}")
    ecut_line1, ef_ha, _etot = read_bandcalc(path)
    a = _read_lattice(path)
    b = _compute_b(a)

    sym_tokens = (path / "dat.symmetry").read_text().split()
    it = iter(sym_tokens)
    nsym = int(next(it))
    nnp = int(next(it))
    rg = np.zeros((nsym, 3, 3), dtype=int)
    pg = np.zeros((nsym, 3), dtype=int)
    for iop in range(nsym):
        vals = [int(next(it)) for _ in range(9)]
        rg[iop] = np.array(vals, dtype=int).reshape((3, 3), order="F")
        pg[iop] = [int(next(it)) for _ in range(3)]

    # Inverse of rg must be integer to 1e-10 (truncated like RESPACK int()).
    for iop in range(nsym):
        rinv = np.linalg.inv(rg[iop].astype(float))
        if not np.all(np.abs(rinv - np.rint(rinv)) < 1e-10):
            raise ValueError(f"dat.symmetry: rg[{iop}] inverse is not integer within 1e-10")
        if abs(round(np.linalg.det(rg[iop].astype(float)))) != 1:
            raise ValueError(f"dat.symmetry: rg[{iop}] is not unimodular")

    sk_tokens = (path / "dat.sample-k").read_text().split()
    it = iter(sk_tokens)
    nkirr = int(next(it))
    ski = np.array([float(next(it)) for _ in range(3 * nkirr)], dtype=float).reshape(nkirr, 3)

    nkm_tokens = (path / "dat.nkm").read_text().split()
    ngi = [int(x) for x in nkm_tokens]
    if len(ngi) != nkirr:
        raise ValueError("dat.nkm length does not match dat.sample-k")
    # SOURCE also reads nkm; kg header must match.

    kg_tokens = (path / "dat.kg").read_text().split()
    it = iter(kg_tokens)
    kgi = []
    for ik in range(nkirr):
        nkg = int(next(it))
        if nkg != ngi[ik]:
            raise ValueError(f"dat.kg header at ik={ik}: {nkg} != dat.nkm {ngi[ik]}")
        arr = np.array([int(next(it)) for _ in range(3 * nkg)], dtype=int).reshape(nkg, 3)
        kgi.append(arr)

    eig_tokens = (path / "dat.eigenvalue").read_text().split()
    nb = int(eig_tokens[0])
    vals = np.array([float(x) for x in eig_tokens[1:]], dtype=float)
    if vals.size != nkirr * nb:
        raise ValueError("dat.eigenvalue size mismatch")
    eig_ha = vals.reshape(nkirr, nb)

    # Recompute RESPACK's plane-wave cutoff from IBZ G lists.
    max_k2 = 0.0
    for ik in range(nkirr):
        kf = ski[ik][None, :] + kgi[ik].astype(float)
        kc = kf @ b
        k2 = float(np.max(np.einsum("ij,ij->i", kc, kc))) if len(kc) else 0.0
        max_k2 = max(max_k2, k2)
    ecut_psi = max_k2 + 1.0e-8

    # ecut_line1 is kept for convert's dir-wfn / metadata ecut comparison.
    del ecut_line1
    return DirWfn(
        a=a,
        b=b,
        rg=rg,
        pg=pg,
        nnp=nnp,
        ski=ski,
        kgi=kgi,
        eig_ha=eig_ha,
        ef_ha=ef_ha,
        ecut_psi=ecut_psi,
        path=path,
    )


def _kcheck(ktmp: np.ndarray, dlt: float) -> tuple[np.ndarray, np.ndarray]:
    k = np.array(ktmp, dtype=float, copy=True)
    rw = np.zeros(3, dtype=int)
    for i in range(3):
        if k[i] > 1.50 + dlt:
            k[i] = k[i] - 2.0
            rw[i] = -2
        if k[i] > 0.50 + dlt:
            k[i] = k[i] - 1.0
            rw[i] = -1
        if k[i] <= -1.50 + dlt:
            k[i] = k[i] + 2.0
            rw[i] = 2
        if k[i] <= -0.50 + dlt:
            k[i] = k[i] + 1.0
            rw[i] = 1
    return k, rw


def _kcheck_trs(ktmp: np.ndarray, dlt: float) -> tuple[np.ndarray, np.ndarray]:
    k = np.array(ktmp, dtype=float, copy=True)
    rw = np.zeros(3, dtype=int)
    for i in range(3):
        if k[i] >= 1.50 + dlt:
            k[i] = k[i] - 2.0
            rw[i] = -2
        if k[i] >= 0.50 + dlt:
            k[i] = k[i] - 1.0
            rw[i] = -1
        if k[i] < -1.50 + dlt:
            k[i] = k[i] + 2.0
            rw[i] = 2
        if k[i] < -0.50 + dlt:
            k[i] = k[i] + 1.0
            rw[i] = 1
    return k, rw


def expand_fbz(dw: DirWfn) -> list[FbzPoint]:
    """Literal port of wannier.F:410-451 (IBZ -> FBZ point registration)."""
    points: list[FbzPoint] = []
    sk0 = []
    for ik in range(dw.nkirr):
        for iop in range(dw.nsym):
            orig = dw.rg[iop].astype(float) @ dw.ski[ik]
            k1, rw1 = _kcheck(orig, 1.0e-6)
            dup = False
            for prev in sk0:
                if np.all(np.abs(prev - k1) < MATCH_TOL):
                    dup = True
                    break
            if not dup:
                sk0.append(k1)
                points.append(FbzPoint(k=k1, ikirr=ik, iop=iop, trs=1, rw=rw1))

            k2, rw2 = _kcheck_trs(orig, -1.0e-6)
            target = -k2
            dup = False
            for prev in sk0:
                if np.all(np.abs(prev - target) < MATCH_TOL):
                    dup = True
                    break
            if not dup:
                sk0.append(target)
                points.append(FbzPoint(k=target, ikirr=ik, iop=iop, trs=-1, rw=rw2))
    return points


def _make_kgtmp(pt: FbzPoint, dw: DirWfn) -> np.ndarray:
    """Port of make_KG0 with bounded search box; q = trs * SK0."""
    q = pt.trs * np.asarray(pt.k, dtype=float)
    bound = np.floor(np.sqrt(dw.ecut_psi) * np.linalg.norm(dw.a, axis=1) / TWO_PI).astype(int) + 1
    if np.any(bound > 150):
        raise ValueError(f"make_KG0 search bound {bound.tolist()} exceeds RESPACK limit 150")
    axes = [np.arange(-int(n), int(n) + 1) for n in bound]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    kf = q[None, :] + grid.astype(float)
    kc = kf @ dw.b
    k2 = np.einsum("ij,ij->i", kc, kc)
    return grid[k2 <= dw.ecut_psi].astype(int)


def kg0(pt: FbzPoint, dw: DirWfn) -> np.ndarray:
    gtmp = _make_kgtmp(pt, dw)
    return gtmp if pt.trs == 1 else -gtmp


def make_c0(pt: FbzPoint, dw: DirWfn, cir: np.ndarray) -> np.ndarray:
    """Port of make_C0. cir is IBZ coefficients shape (NGI(ikirr), NB)."""
    gtmp = _make_kgtmp(pt, dw)
    ngi = dw.kgi[pt.ikirr]
    if len(gtmp) != len(ngi) or cir.shape[0] != len(ngi):
        raise ValueError(
            f"FBZ point ikirr={pt.ikirr} iop={pt.iop} trs={pt.trs}: "
            f"NG mismatch {len(gtmp)} vs {len(ngi)}"
        )
    pack = {tuple(g): i for i, g in enumerate(ngi)}
    rginv = np.trunc(np.linalg.inv(dw.rg[pt.iop].astype(float))).astype(int)
    pg = dw.pg[pt.iop]
    i2 = gtmp + pt.rw[None, :]
    i3 = i2 @ rginv.T
    jg = np.empty(len(gtmp), dtype=int)
    for ig in range(len(gtmp)):
        key = (int(i3[ig, 0]), int(i3[ig, 1]), int(i3[ig, 2]))
        if key not in pack:
            raise ValueError(f"make_C0: G index {key} not found in IBZ kg list (ikirr={pt.ikirr})")
        jg[ig] = pack[key]
    phase = TWO_PI * (gtmp @ pg) / float(dw.nnp)
    pf = np.exp(-1j * phase)
    c0k = cir[jg, :] * pf[:, None]
    if pt.trs == -1:
        c0k = np.conj(c0k)
    return c0k


def derive_mesh(sk0) -> tuple[int, int, int]:
    """Derive (nkb1,nkb2,nkb3) and require a unique Gamma-centered uniform grid."""
    arr = np.asarray(sk0, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        raise ValueError("invalid FBZ k list")
    nkb = []
    for d in range(3):
        vals = np.sort(arr[:, d])
        uniq = [vals[0]]
        for v in vals[1:]:
            if abs(v - uniq[-1]) > MATCH_TOL:
                uniq.append(v)
        n = len(uniq)
        if n == 0:
            raise ValueError("empty k grid")
        nkb.append(n)
    nkb = tuple(int(x) for x in nkb)
    if int(np.prod(nkb)) != len(arr):
        raise ValueError(f"FBZ k grid is not complete: nkb={nkb}, NTK={len(arr)}")
    idx_mod = []
    for d, n in enumerate(nkb):
        frac = arr[:, d] * n
        if np.max(np.abs(frac - np.rint(frac))) > MATCH_TOL:
            raise ValueError(f"FBZ k mesh is not Gamma-centered uniform along axis {d}")
        idx_mod.append(np.rint(frac).astype(int) % n)
    combos = np.stack(idx_mod, axis=1)
    if len(np.unique(combos, axis=0)) != len(arr):
        raise ValueError("FBZ k grid has duplicate points modulo reciprocal lattice")
    if len(np.unique(combos, axis=0)) != int(np.prod(nkb)):
        raise ValueError("FBZ k grid is not a complete uniform mesh")
    return nkb


def hamiltonian_r(sk0, hk_list, nkb, nw: int) -> np.ndarray:
    """H_R in Hartree from H_K(k): (1/NTK) sum_k H_K exp(-i 2pi k.R)."""
    sk = np.asarray(sk0, dtype=float)
    hk = np.asarray(hk_list, dtype=complex)
    ntk = len(sk)
    if hk.shape != (ntk, nw, nw):
        raise ValueError(f"hk_list shape {hk.shape} != {(ntk, nw, nw)}")
    na = [int(n) // 2 for n in nkb]
    out = np.zeros((2 * na[0] + 1, 2 * na[1] + 1, 2 * na[2] + 1, nw, nw), dtype=complex)
    for i0, ia1 in enumerate(range(-na[0], na[0] + 1)):
        for i1, ia2 in enumerate(range(-na[1], na[1] + 1)):
            for i2, ia3 in enumerate(range(-na[2], na[2] + 1)):
                phase = np.exp(-1j * TWO_PI * (sk @ np.array([ia1, ia2, ia3], dtype=float)))
                out[i0, i1, i2] = np.tensordot(phase, hk, axes=(0, 0)) / float(ntk)
    return out


# ---------------------------------------------------------------------------
# dir-wan / dir-model writers (RESPACK-exact formats)
# ---------------------------------------------------------------------------


def write_dat_wan_header(f, nwf: int) -> None:
    f.write(struct.pack("<iii", 4, int(nwf), 4))


def write_dat_wan_record(f, w_r: np.ndarray) -> None:
    """Write ((W_R(ig,iw), ig=1..NG0), iw=1..NWF) complex128 record."""
    arr = np.asarray(w_r, dtype=np.complex128)
    if arr.ndim != 2:
        raise ValueError("W_R must be 2D (NG0, NWF)")
    # Fortran order ig fastest, iw next == (NWF, NG0) C-contiguous bytes.
    data = np.ascontiguousarray(arr.T, dtype="<c16").tobytes()
    if len(data) >= 2**31:
        raise ValueError("dat.wan record >= 2 GiB")
    f.write(struct.pack("<i", len(data)))
    f.write(data)
    f.write(struct.pack("<i", len(data)))


def write_dat_umat_line(f, row: np.ndarray) -> None:
    vals = []
    for z in row:
        z = complex(z)
        if not (np.isfinite(z.real) and np.isfinite(z.imag)):
            raise ValueError("dat.umat: non-finite value (nan/inf)")
        vals.append(f"({float(z.real)!r},{float(z.imag)!r})")
    f.write(" ".join(vals) + "\n")


def write_dat_ns_nb(path, ntk: int, ntb: int) -> None:
    with Path(path).open("w") as f:
        for _ in range(ntk):
            f.write(f"0 {int(ntb)}\n")


def write_dat_wan_center(path, centers_bohr: np.ndarray) -> None:
    c = np.asarray(centers_bohr, dtype=float)
    if not np.isfinite(c).all():
        raise ValueError("dat.wan-center: non-finite center")
    with Path(path).open("w") as f:
        f.write("#Wannier center\n")
        f.write("#1:x, 2:y, 3:z (in xyz coord)\n")
        for x, y, z in c:
            f.write(f"{x:20.10f}{y:20.10f}{z:20.10f}\n")


def write_dat_h_mat_r(path, hr_ev: np.ndarray, nw: int, nkb) -> None:
    na = [int(n) // 2 for n in nkb]
    if hr_ev.shape != (2 * na[0] + 1, 2 * na[1] + 1, 2 * na[2] + 1, nw, nw):
        raise ValueError("H_R array shape does not match nkb/NWF")
    if not np.isfinite(hr_ev).all():
        raise ValueError("dat.h_mat_r: non-finite H(R)")
    with Path(path).open("w") as f:
        f.write("#transfer\n")
        f.write("#1:R1, 2:R2, 3:R3 (lattice vector)\n")
        f.write("#1:i, 2:j, 3:Re(t_ij) [eV], 4:Im(t_ij) [eV]\n")
        for i0, ia1 in enumerate(range(-na[0], na[0] + 1)):
            for i1, ia2 in enumerate(range(-na[1], na[1] + 1)):
                for i2, ia3 in enumerate(range(-na[2], na[2] + 1)):
                    f.write(f"{ia1:5d}{ia2:5d}{ia3:5d}\n")
                    block = hr_ev[i0, i1, i2]
                    for ib in range(nw):
                        for jb in range(nw):
                            z = complex(block[ib, jb])
                            f.write(f"{ib + 1:5d}{jb + 1:5d}{z.real:20.10f}{z.imag:20.10f}\n")
                    f.write("\n")


def weight_r(nkb) -> np.ndarray:
    na = [int(n) // 2 for n in nkb]
    wr = np.ones((2 * na[0] + 1, 2 * na[1] + 1, 2 * na[2] + 1), dtype=float)
    for dim, n in enumerate(nkb):
        if int(n) % 2 != 0 or na[dim] == 0:
            continue
        sl_lo = [slice(None)] * 3
        sl_hi = [slice(None)] * 3
        sl_lo[dim] = 0
        sl_hi[dim] = -1
        wr[tuple(sl_lo)] *= 0.5
        wr[tuple(sl_hi)] *= 0.5
    return wr


def write_zvo_hr(path, hr_ev: np.ndarray, nw: int, nkb) -> None:
    na = [int(n) // 2 for n in nkb]
    n_element = (2 * na[0] + 1) * (2 * na[1] + 1) * (2 * na[2] + 1)
    wr = weight_r(nkb)
    with Path(path).open("w") as f:
        f.write("wannier90 format for vmcdry.out or HPhi -sdry\n")
        f.write(f"{nw:10d}\n")
        f.write(f"{n_element:10d}\n")
        for start in range(0, n_element, 15):
            chunk = min(15, n_element - start)
            f.write("".join(f"{1:5d}" for _ in range(chunk)) + "\n")
        for i0, ia1 in enumerate(range(-na[0], na[0] + 1)):
            for i1, ia2 in enumerate(range(-na[1], na[1] + 1)):
                for i2, ia3 in enumerate(range(-na[2], na[2] + 1)):
                    block = hr_ev[i0, i1, i2] * wr[i0, i1, i2]
                    for ib in range(nw):
                        for jb in range(nw):
                            z = complex(block[ib, jb])
                            f.write(
                                f"{ia1:5d}{ia2:5d}{ia3:5d}{ib + 1:5d}{jb + 1:5d}"
                                f"{z.real:15.10f}{z.imag:15.10f}\n"
                            )


def write_zvo_geom(path, a_bohr: np.ndarray, centers_bohr: np.ndarray) -> None:
    a = np.asarray(a_bohr, dtype=float)
    c = np.asarray(centers_bohr, dtype=float)
    # m_wrt_model.f90: a_i * bohr (Angstrom) then fractional Wannier centers.
    frac = c @ np.linalg.inv(a)
    with Path(path).open("w") as f:
        for row in a * BOHR_TO_ANG:
            f.write(f"{row[0]:15.10f}{row[1]:15.10f}{row[2]:15.10f}\n")
        f.write(f"{len(c):10d}\n")
        for x, y, z in frac:
            f.write(f"{x: .12f} {y: .12f} {z: .12f}\n")
