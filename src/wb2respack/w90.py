"""Wannier90-format outputs of a wannierised WannierData: text eig/amn/mmn/spn, .chk, _hr.dat, _band.dat.

Energies are absolute (as pw2wannier90/Wannier90 write them): `ef_ev` is added back when
wannierise ran relative to the dir-wfn Fermi level.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np


def fortran_e16_8(v: float) -> str:
    """Fortran E16.8, e.g. '  0.87325515E+01', as Wannier90 writes _band.dat."""
    if v == 0:
        return "  0.00000000E+00"
    e = int(np.floor(np.log10(abs(v)))) + 1
    m = round(v / 10.0**e, 8)
    if abs(m) >= 1:
        m, e = m / 10, e + 1
    return f"{m:.8f}E{e:+03d}".rjust(16)


def write_band_dat(path, x, energies) -> None:
    """energies: (nk, nband). One block per band, blank line between blocks, like Wannier90."""
    with open(path, "w") as f:
        for band in np.asarray(energies).T:
            f.writelines(fortran_e16_8(xi) + fortran_e16_8(ei) + "\n" for xi, ei in zip(x, band))
            f.write("  \n")


def write_text_files(wd, seed: str, ef_ev: float) -> None:
    """eig/amn/mmn (and spn if present) as Wannier90 text, verified by reading them back."""
    from wannierberri.w90files.amn import AMN
    from wannierberri.w90files.eig import EIG
    from wannierberri.w90files.mmn import MMN
    from wannierberri.w90files.spn import SPN

    NK = wd.eig.NK
    if any(len(wd.get_file(f).data) != NK for f in ("eig", "amn", "mmn")):
        raise ValueError("irreducible-only data cannot be written as Wannier90 files")
    head = f"written by wb2respack on {datetime.now():%Y-%m-%d %H:%M}\n"

    with open(seed + ".eig", "w") as f:
        for ik in range(NK):
            f.writelines(f"{ib + 1:5d}{ik + 1:5d}{e + ef_ev:18.12f}\n" for ib, e in enumerate(wd.eig.data[ik]))

    wd.amn.to_w90_file(seed)

    # MMN.to_w90_file is broken up to 26.12 (wannier-berri issue #678); neighbours/G live in bkvec.
    NB = wd.eig.data[0].shape[0]
    bk = wd.bkvec
    with open(seed + ".mmn", "w") as f:
        f.write(head + f"{NB:12d}{NK:12d}{bk.NNB:12d}\n")
        for ik in range(NK):
            for ib in range(bk.NNB):
                f.write(f"{ik + 1:5d}{bk.neighbours[ik][ib] + 1:5d}" + "".join(f"{g:5d}" for g in bk.G[ik][ib]) + "\n")
                # Wannier90 order: m fastest for M_mn = data[ik][ib, m, n]
                f.writelines(f"{x.real:18.12f}{x.imag:18.12f}\n" for x in wd.mmn.data[ik][ib].T.ravel())

    has_spn = wd.has_file("spn")
    if has_spn:
        indm, indn = np.tril_indices(NB)
        with open(seed + ".spn", "w") as f:
            f.write(head + f"{NB:12d}{NK:12d}\n")
            for ik in range(NK):
                f.writelines(f"{x.real:18.12f}{x.imag:18.12f}\n" for x in wd.spn.data[ik][indn, indm, :].ravel())

    back = {
        "eig": (EIG.from_w90_file(seed), ef_ev),
        "amn": (AMN.from_w90_file(seed, npar=1), 0.0),
        "mmn": (MMN.from_w90_file(seed, bkvec=bk, npar=1), 0.0),
    }
    if has_spn:
        back["spn"] = (SPN.from_w90_file(seed, formatted=True), 0.0)
    for key, (val, shift) in back.items():
        err = max(abs(val.data[ik] - shift - wd.get_file(key).data[ik]).max() for ik in range(NK))
        if err > 1e-10:
            raise RuntimeError(f"{seed}.{key} read back differs from memory by {err:.1e}")


def write_chk(chk, mmn, bkvec, seed: str, centers=None) -> None:
    """Wannier90 3.x unformatted <seed>.chk of the gauge in chk, verified by reading it back.

    m_matrix is in the neighbour order of bkvec (that of the written .mmn). centers (cartesian, A)
    replace chk.wannier_centers_cart; Wannier90-style interpolation picks Wigner-Seitz images with
    them, and site centres keep it symmetric when the spread centres of a site's WFs are not.
    """
    from scipy.io import FortranFile
    from wannierberri.w90files.chk import CheckPoint

    nk, nw = chk.num_kpts, chk.num_wann
    if chk.num_bands != nw:
        # shortcut: no disentanglement block; add lwindow/ndimwin/u_matrix_opt/omega_invariant when a model needs it
        raise NotImplementedError("Wannier90 .chk with disentanglement (num_bands > num_wann) is not written")
    v = np.array([chk.v_matrix[ik] for ik in range(nk)])
    centers = np.asarray(chk.wannier_centers_cart if centers is None else centers, float)
    # shortcut: m_matrix follows the .mmn neighbour order, not Wannier90's kmesh order; reorder before using
    # this chk to restart Wannier90 localisation (WannierBerri and Wannier90 interpolation do not read it)
    m = np.array([[v[ik].conj().T @ mmn.data[ik][ib] @ v[bkvec.neighbours[ik][ib]] for ib in range(bkvec.NNB)]
                  for ik in range(nk)])
    i4 = lambda *x: np.array(x, "i4")  # noqa: E731
    with FortranFile(seed + ".chk", "w") as f:
        f.write_record(np.frombuffer(f"wb2respack {datetime.now():%Y-%m-%d %H:%M}".ljust(33).encode(), "S1"))
        f.write_record(i4(nw))  # num_bands
        f.write_record(i4(0))  # num_exclude_bands
        f.write_record(i4())
        f.write_record(np.asarray(chk.real_lattice, float).ravel(order="F"))
        f.write_record(np.asarray(chk.recip_lattice, float).ravel(order="F"))
        f.write_record(i4(nk))
        f.write_record(np.asarray(chk.mp_grid, "i4"))
        f.write_record(np.asarray(chk.kpt_red, float).ravel())
        f.write_record(i4(bkvec.NNB))
        f.write_record(i4(nw))
        f.write_record(np.frombuffer(b"postwann".ljust(20), "S1"))
        f.write_record(i4(0))  # have_disentangled = .false.
        f.write_record(v.swapaxes(1, 2).ravel())  # u_matrix(i, j, k), i fastest
        f.write_record(m.swapaxes(2, 3).ravel())  # m_matrix(i, j, nn, k)
        f.write_record(centers.ravel())
        f.write_record(np.asarray(chk.wannier_spreads, float))
    back = CheckPoint.from_w90_file(seed)
    err = max(abs(back.v_matrix[ik] - v[ik]).max() for ik in range(nk))
    if err > 1e-12 or not np.allclose(back.wannier_centers_cart, centers, atol=1e-12):
        raise RuntimeError(f"{seed}.chk read back differs from memory (gauge {err:.1e})")


def write_w90(wd, seed: str, ef_ev: float, band_kpt=None, band_k_red=None) -> None:
    """Text files, <seed>.chk, <seed>_hr.dat and <seed>_band.dat on band_kpt (Wannier90 _band.kpt file) or band_k_red."""
    import wannierberri as wb
    from wannierberri.grid import Path as KPath

    write_text_files(wd, seed, ef_ev)
    chk = wd.get_file("chk")
    has_chk = chk.num_bands == chk.num_wann
    if has_chk:
        amn = wd.amn
        sites = getattr(amn, "atom_centers_red", None)
        centers = None if sites is None else np.asarray(sites)[amn.wannier_to_atom_map] @ chk.real_lattice
        write_chk(chk, wd.mmn, wd.bkvec, seed, centers)

    system = wb.System_R.from_wannierdata(wd, berry=False, fftlib="numpy", symmetrize=True)
    system.set_R_mat("Ham", ef_ev * np.eye(system.num_wann, dtype=complex), R=[0, 0, 0], add=True)
    system.to_hr_file(seedname=seed)

    kpt = np.loadtxt(band_kpt, skiprows=1, ndmin=2)[:, :3] if band_kpt is not None else band_k_red
    if kpt is not None:
        res = wb.evaluate_k_path(system, path=KPath(system, k_list=kpt), parallel=False)
        dk = np.linalg.norm(np.diff(kpt, axis=0) @ system.recip_lattice, axis=1)
        write_band_dat(seed + "_band.dat", np.concatenate([[0.0], np.cumsum(dk)]), res.get_data(quantity="Energy"))
    print(f"wb2respack: wrote Wannier90-format files {Path(seed).name}.{{eig,amn,mmn{',chk' if has_chk else ''}}}, _hr.dat"
          + (", _band.dat" if kpt is not None else ""))
