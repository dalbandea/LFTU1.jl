#!/bin/bash
# Launch PCAC measurements detached, one process per infile.
# Usage (from the repo root): main/Quenched/launch-pcac.sh main/Quenched/infiles/<...>/<name>.in ...
# Log of each run: <dir>/<name>.log, with <dir> the output directory of the infile
# Julia binary: $JULIA, default julia (on som6: JULIA=~/julia-1.12.7/bin/julia).
JULIA=${JULIA:-julia}
for f in "$@"; do
    name=$(basename "$f" .in)
    dir=$(grep '^dir' "$f" | cut -d'"' -f2)
    mkdir -p "$dir"
    setsid nohup $JULIA --project=. main/Quenched/quenched-pcac.jl "$f" \
        > "$dir/$name.log" 2>&1 < /dev/null &
    echo "$name: pid $!"
done
