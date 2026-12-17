#!/bin/sh
#SBATCH -A naiss2026-1-49-gpu
#SBATCH -J dynrel_bccFe
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --gpus=1
#SBATCH -t 24:00:00
#SBATCH --array=0-3
#SBATCH -o Outputs/dynamics/logs/dynrel_%A_%a.out
#SBATCH -e Outputs/dynamics/logs/dynrel_%A_%a.err

# Bare magnon-phonon dynamics of bcc Fe, T_mag 600 K -> T_phon 300 K, 1 ns, WITH the relativistic (magnon-number NON-conserving) channels (--relativistic),
# with and without three-phonon scattering, at  N = 20^3 with broadening 0.2 meV  and  N = 40^3 with broadening 0.1 meV.
# Identical to the number-conserving 1 ns runs Outputs/dynamics/dyn_default (same settings, same code): the code is the snapshot
# Outputs/dynamics/dyn_default/SpinPhony.py (git a016df2, md5 e7e8567a...) - NOT the current python/SpinPhony.py - so that the only difference is --relativistic.
# Submit from the repository root (paths are relative):
#     mkdir -p Outputs/dynamics/logs && sbatch Submit_dynamics/submit_rel.sh dyn_rel_1ns
# Array tasks: 0 N20 off | 1 N20 on | 2 N40 off | 3 N40 on.   (phph on/off)
# Outputs per run (Outputs/dynamics/<tag>/N<N>_s<s>_<off|on>/): as for dyn_default (observables_dynamics.txt with N_mag(t), dNmag_rate_cell != 0, spectral/flux csv,
# final_populations.npz, occupation_snapshots_bare.npz (200 log-spaced times), w_mag_grid.csv, w_phon_grid.csv, config.toml, params.txt (relativistic=on), status.txt, run.log).
# The relativistic event buffer uses the same anticipated_fraction as the conserving one; an overflow of either buffer aborts the scan with the fraction to use,
# the run is then repeated with that value x 1.2 (up to 4 tries, memory budget 75 GB).

TAG=${1:-dyn_rel_1ns}
SNAP=Outputs/dynamics/dyn_default      # code snapshot of the number-conserving 1 ns runs
module purge
module load GPU/buildtool-easybuild/5.2.1-hpca3ef7d197
module load CUDA/12.9.1
module load GPU/Python/3.13.5-bare-gcc-2025b-eb
source venv/bin/activate
export PYTHONUNBUFFERED=1

# ---- settings ------------------------------------------------------------------------------------------
TMAG=600
TPHON=300
DT=1e-3             # ps
STEPS=1000000        # 1 ns
OBS_EVERY=500       # observables / spectra every 0.5 ps
SNAPSHOTS=200        # full occupation snapshots, log-spaced in time (plus t = 0 and the final state)
FC3=Inputs/bccFe/PH3/fc3.hdf5
# ---------------------------------------------------------------------------------------------------------

IDX=${SLURM_ARRAY_TASK_ID:-0}
case $IDX in
    0|1) N=20; SMEAR=0.2; MESH=Inputs/bccFe/combined_band_20x20x20.h5; FRAC=0.03 ;;
    2|3) N=40; SMEAR=0.1; MESH=Inputs/bccFe/grid_40x40x40.h5;          FRAC=0.012 ;;
esac
if [ $((IDX % 2)) -eq 1 ]; then TAGP=on;  FLAG="--phph --phph_fc3 $FC3 --relativistic"; else TAGP=off; FLAG="--relativistic"; fi

RD=Outputs/dynamics/$TAG/N${N}_s${SMEAR}_${TAGP}
mkdir -p $RD
cp -n $SNAP/SpinPhony.py $SNAP/phph.py $SNAP/phph_gpu.py python/mode_id.py Outputs/dynamics/$TAG/ || { echo 'code snapshot missing'; exit 1; }      # mode_id.py: unchanged since 2026-11-05 (md5 1204b7c3)
CODE=Outputs/dynamics/$TAG/SpinPhony.py
write_config() {
    sed -e "s|^anticipated_fraction = [0-9.eE+-]*|anticipated_fraction = $1|" \
        -e "/^\[materials.bccFe\]/,/^\[/ s|^mesh = .*|mesh = \"$MESH\"|" config.toml > $RD/config.toml
}
cat > $RD/params.txt <<PARAMS
material=bccFe
N=$N
smearing=$SMEAR
phph=$TAGP
relativistic=on
T_mag=$TMAG
T_phon=$TPHON
dt=$DT
steps=$STEPS
obs_every=$OBS_EVERY
snapshots=$SNAPSHOTS
git_commit=a016df2 (code snapshot $SNAP/SpinPhony.py, md5 $(md5sum $CODE | cut -c1-8))
node=$(hostname)
PARAMS
echo "task $IDX: N=$N smearing=$SMEAR phph=$TAGP relativistic=on frac0=$FRAC"
nvidia-smi --query-gpu=name,memory.total --format=csv

TRY=0; STATUS=failed
while [ $TRY -lt 4 ]; do
    TRY=$((TRY + 1))
    write_config $FRAC
    grep -n "^anticipated_fraction" $RD/config.toml; grep -n "^mesh" $RD/config.toml | grep "$MESH"
    python $CODE --config $RD/config.toml --material bccFe --full_bz --dynamics_only $FLAG \
        --tmag $TMAG --tphon $TPHON --smearing $SMEAR --steps $STEPS --dt $DT --obs_every $OBS_EVERY --snapshots $SNAPSHOTS \
        --out_dir $RD > $RD/run.log 2>&1
    RC=$?
    if [ $RC -eq 0 ] && [ -f $RD/occupation_snapshots_bare.npz ]; then STATUS=ok; break; fi
    if grep -q "CUDA_ERROR_OUT_OF_MEMORY" $RD/run.log; then STATUS=oom; break; fi
    if grep -q -e "Channel buffer overflow" -e "Relativistic event buffer overflow" $RD/run.log; then
        NEED=$(grep -o "at least [0-9.]*" $RD/run.log | tail -1 | awk '{print $3}')
        FRAC=$(awk -v x="$NEED" 'BEGIN{printf "%.5f", x * 1.2}')
        if awk -v n=$N -v f=$FRAC 'BEGIN{exit !(36*9*n^6*f/1e9 > 75)}'; then STATUS="memory_limit(needs fraction $FRAC)"; break; fi
        echo "overflow: retry $TRY with anticipated_fraction $FRAC"
        continue
    fi
    STATUS="error(rc=$RC)"; break
done
echo "status=$STATUS tries=$TRY frac=$FRAC" | tee $RD/status.txt
