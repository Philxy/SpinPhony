#!/bin/bash
# Parameter scan over (smearing, min_sigma): one Slurm job per grid point.
#
# Each job writes into its own directory
#     Outputs/scans/<SCAN>/<material>_<mode>_sm<smearing>_ms<min_sigma>/
# which contains the SpinPhony outputs, the job log, a params.txt describing the
# run and a .done marker on success. A manifest.csv in the scan directory maps
# every directory to its parameters and Slurm job id, so you can download the
# whole <SCAN> folder and loop over it later.
#
# Usage (all settings via environment variables, defaults in brackets):
#   MATERIAL=CrI3 MODE=path SMEARINGS="0.5 0.75 1.0 1.5" MINSIGMAS="0.05 0.1 0.25 0.5" \
#       ./scan_submit.sh
#   DRY_RUN=1 ./scan_submit.sh          # print what would be submitted, submit nothing
#
#   CONFIG     base config used for everything except the two scanned keys.
#              A copy with `smearing` and `min_sigma` overwritten in [simulation]
#              is written into every run directory (config.toml) and passed via
#              --config, so each run is fully self-describing   [config.toml]
#   MATERIAL   material key in the config                    [bccFe]
#   MODE       path   -> band.h5 path (no --full_bz)
#              fullbz -> --full_bz                           [path]
#   SMEARINGS  scale factor of the adaptive sigma ([simulation] smearing)   [0.5 0.75 1.0 1.5]
#   MINSIGMAS  sigma floor in meV ([simulation] min_sigma)                  [0.05 0.1 0.25 0.5 1.0]
#   SCAN       name of the scan folder under Outputs/scans   [<MATERIAL>_<MODE>_<date>]
#   EXTRA_ARGS extra arguments passed to SpinPhony.py, e.g. "--no_slc --tmag 15 --tphon 15"
#   TIME       Slurm wall time per job                       [03:30:00]
#   ACCOUNT    Slurm account                                 [naiss2026-1-49-gpu]
#   FORCE=1    resubmit even if a .done marker exists
#   DRY_RUN=1  do not call sbatch

set -euo pipefail

CONFIG=${CONFIG:-config.toml}
MATERIAL=${MATERIAL:-bccFe}
MODE=${MODE:-path}
SMEARINGS=${SMEARINGS:-"0.5 0.75 1.0 1.5"}
MINSIGMAS=${MINSIGMAS:-"0.05 0.1 0.25 0.5 1.0"}
EXTRA_ARGS=${EXTRA_ARGS:-}
TIME=${TIME:-03:30:00}
ACCOUNT=${ACCOUNT:-naiss2026-1-49-gpu}
SCAN=${SCAN:-${MATERIAL}_${MODE}_$(date +%Y%m%d)}
FORCE=${FORCE:-0}
DRY_RUN=${DRY_RUN:-0}

case "$MODE" in
    path)   MODE_FLAG="" ;;
    fullbz) MODE_FLAG="--full_bz" ;;
    *) echo "MODE must be 'path' or 'fullbz' (got '$MODE')" >&2; exit 1 ;;
esac

# Run from the repository root (the directory containing this script) so that
# the relative paths in Inputs/config.toml and venv/ resolve.
cd "$(dirname "$(readlink -f "$0")")"

if [ ! -f "$CONFIG" ]; then
    echo "Base config '$CONFIG' not found (set CONFIG=...)" >&2
    exit 1
fi

# set_key FILE KEY VALUE: overwrite `KEY = ...` (keeping any trailing comment) in
# FILE, or insert it right after the [simulation] header if the key is absent.
set_key() {
    if grep -Eq "^[[:space:]]*$2[[:space:]]*=" "$1"; then
        awk -v key="$2" -v val="$3" '
            $0 ~ "^[[:space:]]*" key "[[:space:]]*=" {
                comment = ""
                if (match($0, /#.*/)) comment = "  " substr($0, RSTART)
                print key " = " val comment
                next
            }
            { print }
        ' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
    else
        awk -v key="$2" -v val="$3" '
            { print }
            /^\[simulation\]/ { print key " = " val }
        ' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
    fi
    grep -Eq "^[[:space:]]*$2[[:space:]]*=[[:space:]]*$3([[:space:]]|#|$)" "$1" \
        || { echo "failed to set $2=$3 in $1" >&2; exit 1; }
}

SCAN_DIR="Outputs/scans/${SCAN}"
mkdir -p "$SCAN_DIR"
MANIFEST="${SCAN_DIR}/manifest.csv"
if [ ! -f "$MANIFEST" ]; then
    echo "run_dir,material,mode,smearing,min_sigma,extra_args,jobid,submitted" > "$MANIFEST"
fi

# Snapshot of the code, taken once per scan: jobs read the script when they START,
# which can be hours after submission, so editing python/ while jobs are queued
# would silently change later runs. Every job runs the snapshot instead.
# (Refreshed only with FORCE=1; the snapshot is kept with the data.)
SNAP="${SCAN_DIR}/code"
if [ ! -d "$SNAP" ] || [ "$FORCE" = "1" ]; then
    mkdir -p "$SNAP"
    cp python/*.py "$SNAP"/
    { git rev-parse HEAD; git status --short python 2>/dev/null; } > "${SNAP}/git_state.txt" 2>/dev/null || true
fi

n_sub=0
n_skip=0
for sm_in in $SMEARINGS; do
    sm=$(printf '%g' "$sm_in")      # "1", "1.0" and "1." all become "1": one directory per value
    for ms_in in $MINSIGMAS; do
        ms=$(printf '%g' "$ms_in")
        RUN="${MATERIAL}_${MODE}_sm${sm}_ms${ms}"
        OUTDIR="${SCAN_DIR}/${RUN}"

        if [ -f "${OUTDIR}/.done" ] && [ "$FORCE" != "1" ]; then
            echo "skip   ${RUN} (already done)"
            n_skip=$((n_skip + 1))
            continue
        fi
        mkdir -p "$OUTDIR"

        # Self-describing record of this run, travels with the data.
        cat > "${OUTDIR}/params.txt" <<EOF
material=${MATERIAL}
mode=${MODE}
smearing=${sm}
min_sigma=${ms}
extra_args=${EXTRA_ARGS}
scan=${SCAN}
base_config=${CONFIG}
git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
EOF

        # Per-run config: the base config with only the two scanned keys overwritten.
        cp "$CONFIG" "${OUTDIR}/config.toml"
        set_key "${OUTDIR}/config.toml" smearing "$sm"
        set_key "${OUTDIR}/config.toml" min_sigma "$ms"

        CMD="python ${SNAP}/SpinPhony.py --config ${OUTDIR}/config.toml --material ${MATERIAL} ${MODE_FLAG} --out_dir ${OUTDIR} ${EXTRA_ARGS}"

        if [ "$DRY_RUN" = "1" ]; then
            echo "dryrun ${RUN}: ${CMD}"
            continue
        fi

        JOBID=$(sbatch --parsable <<EOF
#!/bin/sh
#SBATCH -A ${ACCOUNT}
#SBATCH -J sp_${MATERIAL}_${sm}_${ms}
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
        echo "${OUTDIR},${MATERIAL},${MODE},${sm},${ms},\"${EXTRA_ARGS}\",${JOBID},$(date +%Y-%m-%dT%H:%M:%S)" >> "$MANIFEST"
        n_sub=$((n_sub + 1))
    done
done

echo
echo "Scan: ${SCAN_DIR}   submitted: ${n_sub}   skipped: ${n_skip}"
echo "Manifest: ${MANIFEST}"
