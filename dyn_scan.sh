#!/bin/bash
# Time-resolved dynamics for several initial temperatures and several bases, one Slurm job per run.
#
#   bare        number-conserving bare magnon/phonon dynamics (exchange-striction vertex V)  -> mu_mag != 0
#   bare_rel    bare + the relativistic magnon-number non-conserving channels (--relativistic)
#   hybrid      hybridized magnon-polaron dynamics (--hybrid_dynamics)
#
# Each run goes to  Outputs/dyn/<SCAN>/<MATERIAL>_<mode>_Tm<T_mag>_Tp<T_phon>_g<grid>/
# (observables_dynamics.txt, spectral/flux csv, config.toml copy, params.txt, job logs, .done).
#
# Usage (settings via environment variables, defaults in brackets):
#   ./dyn_scan.sh                                   # Fe, 20^3 mesh, all three bases, 5 initial temperature pairs
#   DRY_RUN=1 ./dyn_scan.sh                         # print what would be submitted
#   MODES="bare hybrid" TPAIRS="600:300 300:300" ./dyn_scan.sh
#
#   MATERIAL  config key                                   [bccFe]
#   MESH      mesh h5 for the dynamics; the 40^3 grid is far too large for the hybrid scan
#             (2 N^2 nb^3 triples) - use 12 or 20            [Inputs/bccFe/combined_band_20x20x20.h5]
#   GRID      label only, used in the folder name            [20]
#   MODES     which bases                                    [bare bare_rel hybrid]
#   TPAIRS    initial T_mag:T_phon in K; equal values are the equilibrium control (energy must stay flat)
#                                                            [600:300 500:300 400:300 300:300 300:600]
#   FRACTION  anticipated_fraction (channel buffer size; a run aborts with the needed value if too small)  [0.04]
#   MIN_SIGMA min_sigma in meV                               [0.2]
#   DT, STEPS time step (ps) and number of steps; the log prints the stable/suggested dt [2e-4, 100000]
#   OBS_EVERY diagnostics interval in steps                  [500]
#   CONFIG    reference config                               [config.toml]
#   TIME_BARE, TIME_HYBRID  wall times                       [01:30:00, 04:00:00]
#   ACCOUNT   Slurm account                                  [naiss2026-1-49-gpu]
#   FORCE=1   resubmit even if .done exists;   DRY_RUN=1  do not call sbatch

set -euo pipefail

CONFIG=${CONFIG:-config.toml}
MATERIAL=${MATERIAL:-bccFe}
MESH=${MESH:-Inputs/bccFe/combined_band_20x20x20.h5}
GRID=${GRID:-20}
MODES=${MODES:-"bare bare_rel hybrid"}
TPAIRS=${TPAIRS:-"600:300 500:300 400:300 300:300 300:600"}
FRACTION=${FRACTION:-0.04}
MIN_SIGMA=${MIN_SIGMA:-0.2}
DT=${DT:-2e-4}
STEPS=${STEPS:-100000}
OBS_EVERY=${OBS_EVERY:-500}
TIME_BARE=${TIME_BARE:-01:30:00}
TIME_HYBRID=${TIME_HYBRID:-04:00:00}
ACCOUNT=${ACCOUNT:-naiss2026-1-49-gpu}
SCAN=${SCAN:-${MATERIAL}_dyn_g${GRID}_$(date +%Y%m%d)}
FORCE=${FORCE:-0}
DRY_RUN=${DRY_RUN:-0}

cd "$(dirname "$(readlink -f "$0")")"
[ -f "$CONFIG" ] || { echo "Reference config '$CONFIG' not found (set CONFIG=...)" >&2; exit 1; }
[ "$DRY_RUN" = "1" ] || [ -f "$MESH" ] || { echo "Mesh file '$MESH' not found (set MESH=...)" >&2; exit 1; }

# set_sim FILE KEY VALUE : overwrite KEY inside [simulation] (keeping a trailing comment), insert it if absent
set_sim() {
    if awk -v key="$2" '/^\[/ { s = ($0 ~ /^\[simulation\]/) } s && $0 ~ "^[[:space:]]*" key "[[:space:]]*=" { f = 1 } END { exit !f }' "$1"; then
        awk -v key="$2" -v val="$3" '
            /^\[/ { s = ($0 ~ /^\[simulation\]/) }
            s && $0 ~ "^[[:space:]]*" key "[[:space:]]*=" {
                c = ""; if (match($0, /#.*/)) c = "  " substr($0, RSTART)
                print key " = " val c; next }
            { print }
        ' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
    else
        awk -v key="$2" -v val="$3" '{ print } /^\[simulation\]/ { print key " = " val }' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
    fi
}
# set_mesh FILE MATERIAL PATH : overwrite `mesh = ...` inside [materials.MATERIAL]
set_mesh() {
    awk -v mat="$2" -v path="$3" '
        /^\[/ { s = ($0 == "[materials." mat "]") }
        s && $0 ~ "^[[:space:]]*mesh[[:space:]]*=" { print "mesh = \"" path "\""; next }
        { print }
    ' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
    grep -q "mesh = \"$3\"" "$1" || { echo "failed to set mesh in $1" >&2; exit 1; }
}

SCAN_DIR="Outputs/dyn/${SCAN}"
mkdir -p "$SCAN_DIR"
MANIFEST="${SCAN_DIR}/manifest.csv"
[ -f "$MANIFEST" ] || echo "run_dir,material,mode,T_mag,T_phon,grid,dt,steps,jobid,submitted" > "$MANIFEST"

# code snapshot (jobs may start hours after submission)
SNAP="${SCAN_DIR}/code"
if [ ! -d "$SNAP" ] || [ "$FORCE" = "1" ]; then
    mkdir -p "$SNAP"; cp python/*.py "$SNAP"/
    { git rev-parse HEAD; git status --short python 2>/dev/null; } > "${SNAP}/git_state.txt" 2>/dev/null || true
fi

n_sub=0; n_skip=0
for MODE in $MODES; do
    case "$MODE" in
        bare)     FLAGS="";                                   TIME="$TIME_BARE";   LIFETIMES="--dynamics_only" ;;
        bare_rel) FLAGS="--relativistic";                     TIME="$TIME_BARE";   LIFETIMES="--dynamics_only" ;;
        hybrid)   FLAGS="--hybrid_dynamics --snapshots 40";   TIME="$TIME_HYBRID"; LIFETIMES="" ;;
        *) echo "unknown mode '$MODE' (bare | bare_rel | hybrid)" >&2; exit 1 ;;
    esac
    for PAIR in $TPAIRS; do
        TM=$(printf '%g' "${PAIR%%:*}"); TP=$(printf '%g' "${PAIR##*:}")
        RUN="${MATERIAL}_${MODE}_Tm${TM}_Tp${TP}_g${GRID}"
        OUTDIR="${SCAN_DIR}/${RUN}"
        if [ -f "${OUTDIR}/.done" ] && [ "$FORCE" != "1" ]; then
            echo "skip   ${RUN} (already done)"; n_skip=$((n_skip + 1)); continue
        fi
        mkdir -p "$OUTDIR"
        cat > "${OUTDIR}/params.txt" <<PEOF
material=${MATERIAL}
mode=${MODE}
T_mag=${TM}
T_phon=${TP}
grid=${GRID}
mesh=${MESH}
dt=${DT}
steps=${STEPS}
fraction=${FRACTION}
min_sigma=${MIN_SIGMA}
scan=${SCAN}
git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
PEOF
        cp "$CONFIG" "${OUTDIR}/config.toml"
        set_mesh "${OUTDIR}/config.toml" "$MATERIAL" "$MESH"
        set_sim  "${OUTDIR}/config.toml" anticipated_fraction "$FRACTION"
        CMD="python ${SNAP}/SpinPhony.py --config ${OUTDIR}/config.toml --material ${MATERIAL} --full_bz ${LIFETIMES} ${FLAGS} --tmag ${TM} --tphon ${TP} --min_sigma ${MIN_SIGMA} --dt ${DT} --steps ${STEPS} --obs_every ${OBS_EVERY} --out_dir ${OUTDIR}"
        if [ "$DRY_RUN" = "1" ]; then echo "dryrun ${RUN} [${TIME}]: ${CMD}"; continue; fi
        JOBID=$(sbatch --parsable <<SEOF
#!/bin/sh
#SBATCH -A ${ACCOUNT}
#SBATCH -J dyn_${MODE}_${TM}_${TP}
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

echo "Run: ${RUN}"; echo "Command: ${CMD}"
${CMD} && touch ${OUTDIR}/.done
SEOF
)
        echo "submit ${RUN} -> job ${JOBID}"
        echo "${OUTDIR},${MATERIAL},${MODE},${TM},${TP},${GRID},${DT},${STEPS},${JOBID},$(date +%Y-%m-%dT%H:%M:%S)" >> "$MANIFEST"
        n_sub=$((n_sub + 1))
    done
done
echo; echo "Scan: ${SCAN_DIR}   submitted: ${n_sub}   skipped: ${n_skip}"; echo "Manifest: ${MANIFEST}"
