#!/bin/sh
set -eu

for fold in '' --no-fold; do
    for cse in '' --no-cse; do
        for dce in '' --no-dce; do
            ./build/demo --check 46 --reports $fold $cse $dce >/dev/null
        done
    done
done

for n in 30 36 41 47; do
    ./build/demo --check "$n" --compare --ir --reports --counters >/dev/null
done

for bad in 0 48 1x; do
    if ./build/demo --check "$bad" >/dev/null 2>&1; then
        echo "accepted invalid check $bad" >&2
        exit 1
    fi
done
echo "Demo options passed"
