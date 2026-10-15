#!/bin/bash
# Launch quenched runs detached, one process per infile (single-threaded each).
# Usage (from the repo root): main/Quenched/launch.sh main/Quenched/infiles/<...>/<name>.in ...
# Log of each run: <wdir>/<name>.log, next to the run folder that quenched-main.jl creates in <wdir>
# Julia binary: $JULIA, default julia. On som6 the environment is resolved with 1.12.7:
#   JULIA=~/julia-1.12.7/bin/julia main/Quenched/launch.sh ...
JULIA=${JULIA:-julia}
for f in "$@"; do
    name=$(basename "$f" .in)
    wdir=$(grep '^wdir' "$f" | cut -d'"' -f2)
    mkdir -p "$wdir"
    setsid nohup $JULIA --project=. main/Quenched/quenched-main.jl "$f" \
        > "$wdir/$name.log" 2>&1 < /dev/null &
    echo "$name: pid $!"
done
