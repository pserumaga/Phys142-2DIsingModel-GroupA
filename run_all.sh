#File run_all.sh runs all simulation scripts, reproduces all figures and result files
#!/usr/bin/env bash
#Pass --fast for a ~3 min smoke test with 10x shorter chains
set -euo pipefail
cd "$(dirname "$0")"
python3 tests/test_exact.py
cd "scripts (claude)"
for s in partA_autocorrelation partB_scans partC_finite_size ext_binder partD_phase_diagram ext_wolff; do
    echo "=== $s"
    python3 "$s.py" "$@"
done
