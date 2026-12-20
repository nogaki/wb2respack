#!/usr/bin/env bash
# Build a small real-data Si fixture for wb2respack tests and E2E.
#   IBZ scf+nscf (high bands, diago_full_acc) -> qe2respack -> dir-wfn
#   FBZ nscf_wannier on a [0,1) crystal k list (exercises G_shift != 0), nosym/noinv
# Usage: scripts/make_si_fixture.sh [OUT_DIR] [Si|TdSi]
set -euo pipefail
OUT=${1:-/media/shared/kosuke/irflex-build/wb2respack-fixtures/si}
KIND=${2:-Si}
QE=/home/nogaki/local/app/qe/qe-7.5/bin
PP=/home/nogaki/local/src/RESPACK-20240804-dist/sample/quantum-espresso/Si.fcc.6x6x6/PP
Q2R=/home/nogaki/local/app/respack/respack-20240804/bin/qe2respack.py
PY=$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python
NK=4; ECUT=25; NBND_IBZ=30; NBND_WAN=16
NP=${NP:-4}

mkdir -p "$OUT" && cd "$OUT"
if [ "$KIND" = TdSi ]; then
  SPECIES=$'Si1 28.085 Si_ONCV_PBE-1.1.upf\nSi2 28.085 Si_ONCV_PBE-1.1.upf'; NTYP=2
  POS=$' Si1 0.00 0.00 0.00\n Si2 0.25 0.25 0.25'
else
  SPECIES='Si 28.085 Si_ONCV_PBE-1.1.upf'; NTYP=1
  POS=$' Si 0.00 0.00 0.00\n Si 0.25 0.25 0.25'
fi

head() { # $1=calculation $2=outdir $3=nbnd $4=extra system $5=extra electrons
cat <<EOF
&control
  calculation='$1', prefix='si', pseudo_dir='$PP', outdir='$2', wf_collect=.true.
/
&system
  ibrav=0, celldm(1)=10.318, nat=2, ntyp=$NTYP, ecutwfc=$ECUT, nbnd=$3 $4
/
&electrons
  conv_thr=1d-10, diago_full_acc=.true. $5
/
ATOMIC_SPECIES
$SPECIES
CELL_PARAMETERS {alat}
 0.5 0.5 0.0
 0.0 0.5 0.5
 0.5 0.0 0.5
ATOMIC_POSITIONS {crystal}
$POS
EOF
}

{ head scf ./tmp_ibz 8 "" ""; printf 'K_POINTS {automatic}\n %d %d %d 0 0 0\n' $NK $NK $NK; } > scf.in
{ head nscf ./tmp_ibz $NBND_IBZ "" ""; printf 'K_POINTS {automatic}\n %d %d %d 0 0 0\n' $NK $NK $NK; } > nscf_ibz.in
mpirun -np $NP $QE/pw.x -nk $NP < scf.in > scf.out
mpirun -np $NP $QE/pw.x -nk $NP < nscf_ibz.in > nscf_ibz.out

rm -rf q2r && mkdir q2r && (cd q2r && $PY $Q2R ../tmp_ibz/si.save > ../qe2respack.out) && rm -rf dir-wfn && mv q2r/dir-wfn . && rm -rf q2r

# FBZ nscf_wannier: separate outdir seeded with SCF density, k in [0,1)
mkdir -p tmp_wan/si.save
cp tmp_ibz/si.save/charge-density.dat tmp_ibz/si.save/data-file-schema.xml tmp_wan/si.save/
{ head nscf ./tmp_wan $NBND_WAN ", nosym=.true., noinv=.true." ""
  $PY - <<EOF
n=$NK
ks=[(i/n,j/n,l/n) for i in range(n) for j in range(n) for l in range(n)]
print('K_POINTS {crystal}'); print(len(ks))
for k in ks: print('%.12f %.12f %.12f %.12f' % (*k, 1.0/len(ks)))
EOF
} > nscf_wan.in
mpirun -np $NP $QE/pw.x -nk $NP < nscf_wan.in > nscf_wan.out
echo "fixture ready: $OUT"
