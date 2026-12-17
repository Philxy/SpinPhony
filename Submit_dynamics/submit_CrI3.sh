#!/bin/sh
#SBATCH -A naiss2026-1-49-gpu
#SBATCH -J dyn_CrI3
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gpus=1
#SBATCH -t 24:00:00
#SBATCH --array=0-1
#SBATCH -o Outputs/dynamics/logs/dyncri3_%A_%a.out
#SBATCH -e Outputs/dynamics/logs/dyncri3_%A_%a.err

# Thermal relaxation T_mag -> T_phon of CrI3 with the HYBRID (magnon-polaron) Boltzmann dynamics (--full_bz --hybrid_dynamics).
# CrI3 has two magnetic sublattices: the bare-basis dynamics used for bcc Fe / fcc Ni is NOT valid there (the code says so), and
# --relativistic / --phph are not available with --hybrid_dynamics. So: hybrid modes, no phph, no relativistic channel.
# Initial state n = w_mag n_BE(eps; T_mag) + w_ph n_BE(eps; T_phon), as in the bcc Fe runs (T_mag = 2 T_phon).
# Submit from the repository root:
#     mkdir -p Outputs/dynamics/logs && sbatch Submit_dynamics/submit_CrI3.sh dyn_CrI3
# Array tasks: 0 N = 12^3 | 1 N = 20^3.
#
# Broadening: sigma = max(SCALE * sqrt(var(dE over the cell)/12), MIN_SIGMA); SCALE = --smearing (adaptive scaling), MIN_SIGMA = --min_sigma (meV).
# The channel buffer holds anticipated_fraction * 2 N^6 26^3 events of 36 B (on the GPU). The number of events grows ~ N^6 * sigma, so the
# 12^3 reference (MIN_SIGMA 0.1 meV as the 12^3 pump run, 6.4e8 events, ~25 GB) cannot be kept at 20^3 (~1.4e10 events, ~500 GB).
# At 20^3 MIN_SIGMA and SCALE must drop to ~0.015 meV / 0.03 to fit one GH200 (estimate ~2e9 events, ~75 GB). Both can be set per task below.
# An overflow aborts after the scan and prints the fraction needed; the run is repeated with that x 1.05 unless the buffer would exceed MEM_GB.

TAG=${1:-dyn_CrI3}
module purge
module load GPU/buildtool-easybuild/5.2.1-hpca3ef7d197
module load CUDA/12.9.1
module load GPU/Python/3.13.5-bare-gcc-2025b-eb
source venv/bin/activate
export PYTHONUNBUFFERED=1

# ---- settings ------------------------------------------------------------------------------------------
TMAG=30             # K  (T_C ~ 61 K)
TPHON=15            # K  (temperature of the CrI3 lifetime / G_mp production runs)
DT=2e-3             # ps; the 12^3 pump run had gamma_max ~ 2 /ps (Euler stable for dt << 0.5 ps)
STEPS=100000        # 200 ps; the 12^3 pump run relaxed |T_mag - T_phon| with an e-folding time of ~3 ps
OBS_EVERY=250       # observables every 0.5 ps
SNAPSHOTS=100
MEM_GB=85           # max size of the channel buffer
# ---------------------------------------------------------------------------------------------------------

IDX=${SLURM_ARRAY_TASK_ID:-0}
case $IDX in
    0) N=12; MESH=Inputs/CrI3/grid_12x12x12.h5;          SCALE=${SCALE12:-0.15}; MIN_SIGMA=${MS12:-0.1};   FRAC=${FRAC12:-0.0075} ;;
    1) N=20; MESH=Inputs/CrI3/combined_band_20x20x20.h5; SCALE=${SCALE20:-0.03}; MIN_SIGMA=${MS20:-0.015}; FRAC=${FRAC20:-0.0009} ;;
esac

RD=Outputs/dynamics/$TAG/N${N}_s${SCALE}_ms${MIN_SIGMA}
mkdir -p $RD
cp -n python/SpinPhony.py python/mode_id.py Outputs/dynamics/$TAG/ || { echo 'code copy failed'; exit 1; }
CODE=Outputs/dynamics/$TAG/SpinPhony.py
write_config() {
    sed -e "s|^anticipated_fraction = [0-9.eE+-]*|anticipated_fraction = $1|" \
        -e "/^\[materials.CrI3\]/,/^\[/ s|^mesh = .*|mesh = \"$MESH\"|" config.toml > $RD/config.toml
}
cat > $RD/params.txt <<PARAMS
material=CrI3
dynamics=hybrid (--full_bz --hybrid_dynamics), phph=off, relativistic=off
N=$N
mesh=$MESH
smearing_scale=$SCALE
min_sigma=$MIN_SIGMA
T_mag=$TMAG
T_phon=$TPHON
dt=$DT
steps=$STEPS
obs_every=$OBS_EVERY
snapshots=$SNAPSHOTS
git_commit=$(git rev-parse --short HEAD) (code copy $CODE, md5 $(md5sum $CODE | cut -c1-8))
node=$(hostname)
PARAMS
echo "task $IDX: N=$N scale=$SCALE min_sigma=$MIN_SIGMA frac0=$FRAC"
nvidia-smi --query-gpu=name,memory.total --format=csv

TRY=0; STATUS=failed
while [ $TRY -lt 4 ]; do
    TRY=$((TRY + 1))
    write_config $FRAC
    grep -n "^anticipated_fraction" $RD/config.toml; grep -n "^mesh" $RD/config.toml | grep "$MESH"
    python $CODE --config $RD/config.toml --material CrI3 --full_bz --hybrid_dynamics \
        --tmag $TMAG --tphon $TPHON --smearing $SCALE --min_sigma $MIN_SIGMA --steps $STEPS --dt $DT --obs_every $OBS_EVERY --snapshots $SNAPSHOTS \
        --out_dir $RD > $RD/run.log 2>&1
    RC=$?
    if [ $RC -eq 0 ] && grep -q "Hybrid dynamics complete" $RD/run.log; then STATUS=ok; break; fi
    if grep -q "CUDA_ERROR_OUT_OF_MEMORY" $RD/run.log; then STATUS=oom; break; fi
    if grep -q -e "channel buffer overflow" -e "Channel buffer overflow" $RD/run.log; then
        NEED=$(grep -o "anticipated_fraction to >= [0-9.]*\|at least [0-9.]*" $RD/run.log | tail -1 | grep -o "[0-9.]*$")
        FRAC=$(awk -v x="$NEED" 'BEGIN{printf "%.6f", x * 1.05}')
        if awk -v n=$N -v f=$FRAC -v m=$MEM_GB 'BEGIN{exit !(36*2*n^6*26^3*f/1e9 > m)}'; then STATUS="memory_limit(needs fraction $FRAC)"; break; fi
        echo "overflow: retry $TRY with anticipated_fraction $FRAC"
        continue
    fi
    STATUS="error(rc=$RC)"; break
done
echo "status=$STATUS tries=$TRY frac=$FRAC" | tee $RD/status.txt
