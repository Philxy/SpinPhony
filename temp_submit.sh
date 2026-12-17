#!/bin/bash
# Temperature scan: one Slurm job per temperature.
#
# Each job writes into its own directory
#     Outputs/scans/<SCAN>/<material>_<mode>_T<temperature>K/
# containing the SpinPhony outputs, the job log, a params.txt, a copy of the
# reference config and a .done marker on success. manifest.csv in the scan
# directory maps every run directory to its temperature and Slurm job id.
#
# The config is only the reference input: the temperature is NOT taken from it
# but passed on the command line (--tmag / --tphon override T_mag_init / T_phon_init).
#
# Usage (settings via environment variables, defaults in brackets):
#   MATERIAL=CrI3 TEMPS="5 10 15 20 30 50 100" ./temp_submit.sh
#   DRY_RUN=1 ./temp_submit.sh          # print what would be submitted
#
#   CONFIG     reference config                                  [config.toml]
#   MATERIAL   material key in the config                        [CrI3]
#   MODE       path   -> band path (no --full_bz)
#              fullbz -> --full_bz                               [fullbz]
#   TEMPS      temperatures in K, space separated                [5 10 15 20 30 50 100]
#   TPHON_OFFSET  add to the phonon temperature (T_phon = T + offset) for a
#              non-equilibrium setup; 0 = magnons and phonons both at T   [0]
#   SCAN       scan folder under Outputs/scans                   [<MATERIAL>_<MODE>_Tscan_<date>]
#   EXTRA_ARGS extra args for SpinPhony.py                       [--no_slc]
#   TIME       Slurm wall time per job                           [00:30:00]
#   ACCOUNT    Slurm account                                     [naiss2026-1-49-gpu]
#   FORCE=1    resubmit even if a .done marker exists
#   DRY_RUN=1  do not call sbatch

set -euo pipefail

CONFIG=${CONFIG:-config.toml}
MATERIAL=${MATERIAL:-CrI3}
MODE=${MODE:-fullbz}
TEMPS=${TEMPS:-"5 10 15 20 30 50 100"}
TPHON_OFFSET=${TPHON_OFFSET:-0}
EXTRA_ARGS=${EXTRA_ARGS:---no_slc}
TIME=${TIME:-00:30:00}
ACCOUNT=${ACCOUNT:-naiss2026-1-49-gpu}
SCAN=${SCAN:-${MATERIAL}_${MODE}_Tscan_$(date +%Y%m%d)}
FORCE=${FORCE:-0}
DRY_RUN=${DRY_RUN:-0}

case "$MODE" in
    path)   MODE_FLAG="" ;;
    fullbz) MODE_FLAG="--full_bz" ;;
    *) echo "MODE must be 'path' or 'fullbz' (got '$MODE')" >&2; exit 1 ;;
esac

# Run from the repository root so relative paths in the config and venv/ resolve.
cd "$(dirname "$(readlink -f "$0")")"

if [ ! -f "$CONFIG" ]; then
    echo "Reference config '$CONFIG' not found (set CONFIG=...)" >&2
    exit 1
fi

SCAN_DIR="Outputs/scans/${SCAN}"
mkdir -p "$SCAN_DIR"
MANIFEST="${SCAN_DIR}/manifest.csv"
if [ ! -f "$MANIFEST" ]; then
    echo "run_dir,material,mode,T_mag,T_phon,extra_args,jobid,submitted" > "$MANIFEST"
fi

# Code snapshot, taken once per scan: jobs read the script when they START, which
# can be hours after submission, so editing python/ meanwhile would change later runs.
# (Refreshed only with FORCE=1.)
SNAP="${SCAN_DIR}/code"
if [ ! -d "$SNAP" ] || [ "$FORCE" = "1" ]; then
    mkdir -p "$SNAP"
    cp python/*.py "$SNAP"/
    { git rev-parse HEAD; git status --short python 2>/dev/null; } > "${SNAP}/git_state.txt" 2>/dev/null || true
fi

n_sub=0
n_skip=0
for T_in in $TEMPS; do
    T=$(printf '%g' "$T_in")                               # "15", "15.0" -> "15"
    TP=$(awk -v t="$T" -v o="$TPHON_OFFSET" 'BEGIN { printf "%g", t + o }')
    RUN="${MATERIAL}_${MODE}_T${T}K"
    [ "$TP" != "$T" ] && RUN="${MATERIAL}_${MODE}_Tmag${T}K_Tphon${TP}K"
    OUTDIR="${SCAN_DIR}/${RUN}"

    if [ -f "${OUTDIR}/.done" ] && [ "$FORCE" != "1" ]; then
        echo "skip   ${RUN} (already done)"
        n_skip=$((n_skip + 1))
        continue
    fi
    mkdir -p "$OUTDIR"

    cat > "${OUTDIR}/params.txt" <<EOF
material=${MATERIAL}
mode=${MODE}
T_mag=${T}
T_phon=${TP}
extra_args=${EXTRA_ARGS}
scan=${SCAN}
base_config=${CONFIG}
git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
EOF
    cp "$CONFIG" "${OUTDIR}/config.toml"     # unmodified reference copy; T comes from the CLI

    CMD="python ${SNAP}/SpinPhony.py --config ${OUTDIR}/config.toml --material ${MATERIAL} ${MODE_FLAG} --tmag ${T} --tphon ${TP} --out_dir ${OUTDIR} ${EXTRA_ARGS}"

    if [ "$DRY_RUN" = "1" ]; then
        echo "dryrun ${RUN}: ${CMD}"
        continue
    fi

    JOBID=$(sbatch --parsable <<EOF
#!/bin/sh
#SBATCH -A ${ACCOUNT}
#SBATCH -J sp_${MATERIAL}_T${T}
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gpus=1
#SBATCH -t ${TIME}
#SBATCH -o ${OUTDIR}/job_%j.out
#SBATCH -e ${OUTDIR}/job_%j.err

module purge
module load GPU/buildtool-easybuild/5.2.1-hpca3ef7d197
module load CUDA/12.9.1
module load GPU/Python/3.13.5-bare-gcc-2025b-eb

source venv/bin/activate
export PYTHONUNBUFFERED=1

echo "Run: ${RUN}"
echo "Python: \$(which python) \$(python --version)"
echo "Command: ${CMD}"

${CMD} && touch ${OUTDIR}/.done
EOF
)
    echo "submit ${RUN} -> job ${JOBID}"
    echo "${OUTDIR},${MATERIAL},${MODE},${T},${TP},\"${EXTRA_ARGS}\",${JOBID},$(date +%Y-%m-%dT%H:%M:%S)" >> "$MANIFEST"
    n_sub=$((n_sub + 1))
done

echo
echo "Scan: ${SCAN_DIR}   submitted: ${n_sub}   skipped: ${n_skip}"
echo "Manifest: ${MANIFEST}"
