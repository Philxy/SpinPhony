#!/bin/bash
# Copy temperature-scan results from the cluster to Outputs/scans/ locally.
#
#   REMOTE=philipp@<arrhenius-login-host>:<path-to>/SpinPhony ./fetch_scans.sh
#   REMOTE=... PATTERN='*_Tscan_*' ./fetch_scans.sh
#   REMOTE=... FULL=1 ./fetch_scans.sh        # everything, incl. logs/code snapshot/large files
#
# By default only what the plotting needs is copied (params.txt, manifest.csv and the
# CSV outputs); FULL=1 copies the complete run folders.
# Re-running is safe: rsync only transfers what changed.

set -euo pipefail

: "${REMOTE:?set REMOTE=philipp@login.hpc.arrhenius.naiss.se/nobackup/proj/disk/oppeneer/personal/philipp/SpinPhony/}"
case "$REMOTE" in
    *:*) ;;
    *) echo "REMOTE must be user@host:/path (missing ':' after the host), got '$REMOTE'" >&2; exit 1 ;;
esac
REMOTE=${REMOTE%/}                    # no trailing slash
PATTERN=${PATTERN:-'*_Tscan_*'}
FULL=${FULL:-0}

cd "$(dirname "$(readlink -f "$0")")"
mkdir -p Outputs/scans

if [ "$FULL" = "1" ]; then
    FILTER=()
else
    FILTER=(--include='*/' --include='params.txt' --include='manifest.csv' --include='config.toml'
            --include='*.csv' --include='.done' --exclude='*')
fi

# No trailing slash after the pattern: each scan folder is copied as a folder
# (a trailing slash would merge them all into Outputs/scans/ and overwrite manifest.csv).
rsync -avz --progress "${FILTER[@]}" "${REMOTE}/Outputs/scans/${PATTERN}" Outputs/scans/

echo
echo "Done. Plot with:  python python/plot_Gmp_vs_T.py Outputs/scans/${PATTERN}"
