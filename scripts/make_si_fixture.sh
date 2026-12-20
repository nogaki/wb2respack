#!/usr/bin/env bash
# Build a small real-data fixture (Si, Td-Si or SrVO3) for wb2respack tests and E2E.
#   IBZ scf+nscf (high bands, diago_full_acc) -> qe2respack -> dir-wfn
#   FBZ nscf_wannier on a [0,1) crystal k list (exercises G_shift != 0), nosym/noinv
# Usage: scripts/make_si_fixture.sh OUT_DIR [Si|TdSi|SrVO3]
set -euo pipefail
OUT=${1:?usage: $0 OUT_DIR [Si|TdSi|SrVO3]}
KIND=${2:-Si}
QE=${QE_BIN:?set QE_BIN}                      # directory with pw.x
SAMPLE=${RESPACK_SRC:?set RESPACK_SRC}/sample/quantum-espresso   # RESPACK source tree (ONCV PP)
Q2R=${RESPACK_BIN:?set RESPACK_BIN}/qe2respack.py
PY=$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python
NP=${NP:-4}
# Si defaults
PX=si; PP=$SAMPLE/Si.fcc.6x6x6/PP; NK=4; ECUT=25; NBND_SCF=8; NBND_IBZ=30; NBND_WAN=16; NAT=2
CELLDM=10.318; CELL=$' 0.5 0.5 0.0\n 0.0 0.5 0.5\n 0.5 0.0 0.5'; SMEAR=""

mkdir -p "$OUT" && cd "$OUT"
if [ "$KIND" = SrVO3 ]; then
  # t2g = bands 21-23 (41 valence e); FBZ keeps eg and more for disentanglement + 8-band margin
  PX=srvo3; PP=$SAMPLE/SrVO3.sc.6x6x6/PP; ECUT=60; NBND_SCF=30; NBND_IBZ=40; NBND_WAN=36; NAT=5; NTYP=3
  CELLDM=7.2613; CELL=$' 1.0 0.0 0.0\n 0.0 1.0 0.0\n 0.0 0.0 1.0'
  SMEAR=", occupations='smearing', smearing='gaussian', degauss=0.02"
  SPECIES=$'Sr 87.62 Sr_ONCV_PBE-1.0.upf\nV 50.942 V_ONCV_PBE-1.0.upf\nO 15.999 O_ONCV_PBE-1.0.upf'
  POS=$' Sr 0.0 0.0 0.0\n V 0.5 0.5 0.5\n O 0.5 0.0 0.5\n O 0.5 0.5 0.0\n O 0.0 0.5 0.5'
elif [ "$KIND" = TdSi ]; then
  SPECIES=$'Si1 28.085 Si_ONCV_PBE-1.1.upf\nSi2 28.085 Si_ONCV_PBE-1.1.upf'; NTYP=2
  POS=$' Si1 0.00 0.00 0.00\n Si2 0.25 0.25 0.25'
else
  SPECIES='Si 28.085 Si_ONCV_PBE-1.1.upf'; NTYP=1
  POS=$' Si 0.00 0.00 0.00\n Si 0.25 0.25 0.25'
fi

head() { # $1=calculation $2=outdir $3=nbnd $4=extra system $5=extra electrons
cat <<EOF
&control
  calculation='$1', prefix='$PX', pseudo_dir='$PP', outdir='$2', wf_collect=.true.
/
&system
  ibrav=0, celldm(1)=$CELLDM, nat=$NAT, ntyp=$NTYP, ecutwfc=$ECUT, nbnd=$3 $SMEAR $4
/
&electrons
  conv_thr=1d-10, diago_full_acc=.true. $5
/
ATOMIC_SPECIES
$SPECIES
CELL_PARAMETERS {alat}
$CELL
ATOMIC_POSITIONS {crystal}
$POS
EOF
}

{ head scf ./tmp_ibz $NBND_SCF "" ""; printf 'K_POINTS {automatic}\n %d %d %d 0 0 0\n' $NK $NK $NK; } > scf.in
{ head nscf ./tmp_ibz $NBND_IBZ "" ""; printf 'K_POINTS {automatic}\n %d %d %d 0 0 0\n' $NK $NK $NK; } > nscf_ibz.in
mpirun -np $NP $QE/pw.x -nk $NP < scf.in > scf.out
mpirun -np $NP $QE/pw.x -nk $NP < nscf_ibz.in > nscf_ibz.out

rm -rf q2r && mkdir q2r && (cd q2r && $PY $Q2R ../tmp_ibz/$PX.save > ../qe2respack.out) && rm -rf dir-wfn && mv q2r/dir-wfn . && rm -rf q2r

# FBZ nscf_wannier: separate outdir seeded with SCF density, k in [0,1)
mkdir -p tmp_wan/$PX.save
cp tmp_ibz/$PX.save/charge-density.dat tmp_ibz/$PX.save/data-file-schema.xml tmp_wan/$PX.save/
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
