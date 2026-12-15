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

./build/demo --check 48 --fuse --block-size 2 --reports --memory --compare >/dev/null
./build/demo --check 49 --no-fuse --block-size 1 >/dev/null
./build/demo --extension --block-size 3 >/dev/null
for bad in 0 -1 1x 16777218; do
    if ./build/demo --check 49 --block-size "$bad" >/dev/null 2>&1; then
        echo "accepted invalid block size $bad" >&2
        exit 1
    fi
done

for bad in 0 52 1x; do
    if ./build/demo --check "$bad" >/dev/null 2>&1; then
        echo "accepted invalid check $bad" >&2
        exit 1
    fi
done
echo "Demo options passed"
