#!/usr/bin/env bash
# SOC fixture for the RESPACK-free mode: trigonal Te (P3_121) given with space_group/crystal_sg,
# so the QE XML <input> has 1 atom and <output> has 3. Full-relativistic NC pseudopotential.
#   scf (6x6x4) -> nscf on the full 4x4x3 mesh (nosym/noinv)
# Usage: scripts/make_te_soc_fixture.sh OUT_DIR
set -euo pipefail
OUT=${1:?usage: $0 OUT_DIR}
QE=${QE_BIN:?set QE_BIN}                      # directory with pw.x
PP=${PSEUDO_DIR:?set PSEUDO_DIR}              # has Te.rel-pbe-n-nc.UPF (QE source: external/wannier90/pseudo)
NP=${NP:-4}
mkdir -p "$OUT" && cd "$OUT"

input() { # $1=calculation $2=nbnd $3=extra system lines
cat <<EOF
&control
  calculation='$1', prefix='te', pseudo_dir='$PP', outdir='./tmp', wf_collect=.true.
/
&system
  ibrav=4, a=4.4572, c=5.9290, nat=1, ntyp=1, space_group=152, ecutwfc=40, nbnd=$2,
  noncolin=.true., lspinorb=.true., occupations='smearing', smearing='gaussian', degauss=0.01
  $3
/
&electrons
  conv_thr=1e-10, diago_full_acc=.true.
/
ATOMIC_SPECIES
Te 127.6 Te.rel-pbe-n-nc.UPF
ATOMIC_POSITIONS crystal_sg
Te 3a 0.2636
EOF
}

{ input scf 24 ""; printf 'K_POINTS automatic\n6 6 4 0 0 0\n'; } > scf.in
{ input nscf 36 "nosym=.true., noinv=.true."
  echo "K_POINTS crystal"; echo 48
  for i in 0 1 2 3; do for j in 0 1 2 3; do for k in 0 1 2; do
    awk -v i=$i -v j=$j -v k=$k 'BEGIN{printf "%.10f %.10f %.10f 1.0\n", i/4, j/4, k/3}'
  done; done; done; } > nscf.in
mpirun -np "$NP" "$QE/pw.x" -nk 2 < scf.in > scf.out
mpirun -np "$NP" "$QE/pw.x" -nk 2 < nscf.in > nscf.out
grep -E "Fermi|JOB DONE" nscf.out
