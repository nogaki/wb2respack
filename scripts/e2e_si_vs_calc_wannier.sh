#!/usr/bin/env bash
# E2E check on the Si fixture: wb2respack (SAWF) vs RESPACK calc_wannier (MLWF).
# Both describe the 4 Si valence bands with bond-centred orbitals, so onsite V/W
# and |t_ij| (up to WF order) must agree. Prints the comparison; exit 1 on mismatch.
# Usage: scripts/e2e_si_vs_calc_wannier.sh [WORK_DIR]
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-/media/shared/kosuke/irflex-build/wb2respack-e2e-check}
F=/media/shared/kosuke/irflex-build/wb2respack-fixtures/si
B=/home/nogaki/local/app/respack/respack-20240804/bin
PY=$REPO/.venv/bin/python
ulimit -s unlimited || true; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
rm -rf "$W"; mkdir -p "$W"/{wb,ref,run}

INPUT=$(cat <<'EOF'
&param_chiqw
N_CALC_BAND=30, Ecut_for_eps=2.0, Num_freq_grid=20, flg_cRPA=1, Max_excitation_energy=20.0,
/
&param_wannier
N_wannier=4, Lower_energy_window=-20.0d0, Upper_energy_window=6.5d0, flg_BMAT=0, N_initial_guess=4/
s  0.5D0 0.125D0 0.125D0 0.125D0
s  0.5D0 0.125D0 0.125D0 0.625D0
s  0.5D0 0.125D0 0.625D0 0.125D0
s  0.5D0 0.625D0 0.125D0 0.125D0
&param_interpolation
N_sym_points=2/
0.00d0 0.00d0 0.00d0
0.50d0 0.00d0 0.50d0
&param_visualization
/
&param_calc_int
calc_ifreq=1,
/
EOF
)

cat > "$W/wb/conf.toml" <<EOF
[base]
qe_nscf_save = "$F/tmp_ibz/si.save"
nscf_wannier_prefix = "$F/tmp_wan/si"
dir_wfn = "$F/dir-wfn"
dir_wan = "$W/run/dir-wan"
dir_model = "$W/run/dir-model"
seedname = "./wannier"
qe2respack = "$B/qe2respack.py"
[preproc]
nscf_template = "$F/scf.in"
nscf_wannier_in = "./nscf_wannier.in"
wan_outdir = "./work_wan"
nbnd_wannier = 16
smearing = "gaussian"
degauss = 0.01
[convert]
[wannierberri]
ib_start = 1
ib_end = 4
[wannierberri.wannierise]
sitesym = true
froz_min = -100.0
froz_max = 0.5
outer_min = -100.0
outer_max = 0.5
[[wannierberri.projections]]
position_frac = [0.125, 0.125, 0.125]
orbitals = ["s"]
EOF

(cd "$W/wb" && PYTHONPATH=$REPO/src $PY -m wb2respack.cli wannierise conf.toml > log 2>&1 \
  && PYTHONPATH=$REPO/src $PY -m wb2respack.cli convert conf.toml >> log 2>&1 && tail -1 log)
for d in run ref; do
  (cd "$W/$d" && ln -s "$F/dir-wfn" dir-wfn && echo "$INPUT" > input.in
   [ $d = ref ] && $B/calc_wannier < input.in > log.wannier 2>&1
   $B/calc_chiqw < input.in > log.chiqw 2>&1 && $B/calc_w3d < input.in > log.w3d 2>&1)
done

$PY - "$W" <<'EOF'
import sys, itertools
W = sys.argv[1]
def onsite(p):
    out, R, blk = {}, None, None
    for L in open(p):
        s = L.split()
        if L.startswith('#'):
            blk = 'V' if 'Bare' in L else ('W' if 'Screened' in L else blk); continue
        if len(s) == 3 and blk: R = tuple(map(int, s)); continue
        if len(s) == 4 and R == (0, 0, 0): out.setdefault(blk, {})[(int(s[0]), int(s[1]))] = float(s[2])
    return out
def hr(p):
    L = open(p).read().split('\n'); ne = int(L[2]); d = {}
    for s in L[3 + (ne + 14) // 15:]:
        t = s.split()
        if len(t) == 7: d[tuple(map(int, t[:5]))] = abs(complex(float(t[5]), float(t[6])))
    return d
a, b = (onsite(f'{W}/{d}/dir-intW/dat.Vmat') | onsite(f'{W}/{d}/dir-intW/dat.Wmat') for d in ('run', 'ref'))
ha, hb = hr(f'{W}/run/dir-model/zvo_hr.dat'), hr(f'{W}/ref/dir-model/zvo_hr.dat')
# ponytail: brute-force WF permutation (4! = 24), fine for this 4-orbital check
dt = min(max(abs(ha[k] - hb[(*k[:3], p[k[3]-1], p[k[4]-1])]) for k in ha) for p in itertools.permutations(range(1, 5)))
dv = max(abs(a['V'][(i, i)] / b['V'][(i, i)] - 1) for i in range(1, 5))
dw = max(abs(a['W'][(i, i)] / b['W'][(i, i)] - 1) for i in range(1, 5))
print(f"V11 {a['V'][(1,1)]:.4f} vs {b['V'][(1,1)]:.4f} eV, W11 {a['W'][(1,1)]:.4f} vs {b['W'][(1,1)]:.4f} eV, "
      f"max rel dV={dv:.1e} dW={dw:.1e}, max d|t|={dt*1e3:.2f} meV")
sys.exit(0 if dv < 0.03 and dw < 0.03 and dt < 0.01 else 1)
EOF
