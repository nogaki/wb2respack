#!/usr/bin/env bash
# Full workflow for one sample: QE -> wb2respack -> RESPACK cRPA.
# Usage (inside a sample directory):  ../run.sh
# Environment overrides:
#   QE_BIN      directory with pw.x            (default: found on PATH)
#   RESPACK_BIN directory with calc_chiqw, calc_w3d, calc_j3d, qe2respack.py
#   PSEUDO_DIR  directory with the ONCV UPF files (RESPACK sample/quantum-espresso/*/PP)
#   MPIRUN      MPI launcher prefix            (default: "mpirun -np 4")
#   WB2RESPACK  wb2respack command             (default: wb2respack)
set -euo pipefail
QE=${QE_BIN:+$QE_BIN/}
: "${RESPACK_BIN:?set RESPACK_BIN}"; : "${PSEUDO_DIR:?set PSEUDO_DIR}"
MPIRUN=${MPIRUN:-mpirun -np 4}
WB=${WB2RESPACK:-wb2respack}
ln -sfn "$PSEUDO_DIR" PP
ln -sfn "$RESPACK_BIN/qe2respack.py" qe2respack.py
mkdir -p dir-model work/ibz

$MPIRUN ${QE}pw.x < scf.in  > scf.out        # 1. SCF (IBZ)
$MPIRUN ${QE}pw.x < nscf.in > nscf.out       # 2. NSCF (IBZ, many bands for cRPA)
$WB pp wb2respack.toml                       # 3. dir-wfn + nscf_wannier.in (FBZ, RESPACK k order)
$MPIRUN ${QE}pw.x < nscf_wannier.in > nscf_wannier.out   # 4. NSCF (FBZ, few bands)
$WB wannierise wb2respack.toml               # 5. SAWF -> wannier.chk.npz + wannier.wb2respack.json
$WB convert wb2respack.toml                  # 6. dir-wan/ + dir-model/zvo_{hr,geom}.dat
"$RESPACK_BIN"/calc_chiqw < respack.in > log.chiqw   # 7. RESPACK cRPA
"$RESPACK_BIN"/calc_w3d   < respack.in > log.w3d
"$RESPACK_BIN"/calc_j3d   < respack.in > log.j3d
grep -A1 "total=" log.chiqw | head -2 || true
echo "done: dir-intW/dat.Wmat dir-intJ/dat.Jmat dir-model/zvo_{hr,ur,jr,geom}.dat"
