# From part4_full_method: bash scripts/run_all.sh [python]
# Finished pieces are skipped, so it can be stopped and restarted.
PY="${1:-python} -W ignore -m"
[ -f results/warm_start.pt ] || $PY src.warm_start || exit 1
RUNS="eyeglasses:part3"
for m in full lelsd mask id fixed fixed_id; do for a in smile eyeglasses hat; do RUNS="$RUNS $a:$m"; done; done
$PY src.train --runs $RUNS || exit 1
$PY src.evaluate && $PY src.report && $PY src.figures || exit 1
$PY src.realism || echo "FID failed"
$PY src.fetch_celebamask && $PY src.real_faces && $PY src.report && $PY src.figures --real
# Is the comparison stable? Two methods again with another start / other faces.
$PY src.train --seed 2 --tag _s2 --runs smile:lelsd smile:full eyeglasses:lelsd eyeglasses:full hat:lelsd hat:full
$PY src.evaluate && $PY src.report
