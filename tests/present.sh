#!/bin/sh
set -eu

# use the native fixtures prepared by make check-llvm
tmp=$(mktemp -d build/present.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
./build/demo --present --no-pause </dev/null >"$tmp/pages"
awk '
    BEGIN { RS = "\f"; FS = "\n" }
    {
        if (NF - 1 > 24 || /FAIL/ || /unavailable/) bad = 1
        for (j = 1; j < NF; ++j) if (length($j) > 80) bad = 1
        if (NR < 33 && !index($(NF-1), "[Enter]")) bad = 1
        if (NR == 33 && (NF > 24 || /\[Enter\]/)) bad = 1
        if ($1 ~ /^\[/) {
            gsub(/[][,]/, " ", $1)
            n = split($1, ids, " ")
            for (i = 1; i <= n; ++i) {
                split(ids[i], bounds, "-")
                for (k = bounds[1]+0; k <= (bounds[2] ? bounds[2] : bounds[1])+0; ++k) seen[k] = 1
            }
        }
    }
    END {
        for (i = 1; i <= 51; ++i) if (!seen[i]) bad = 1
        exit bad || NR != 33
    }
' "$tmp/pages"
grep -Fq 'Native fixtures   7/7 passed' "$tmp/pages"
grep -Fq 'Core checks   47/47       Retrieval checks   4/4' "$tmp/pages"
grep -Fq 'compile = 1       run = 2' "$tmp/pages"
grep -Fq 'fmul float' "$tmp/pages"

advance() {
    awk -v n="$1" 'BEGIN { while (n-- > 0) print "" }'
}

{
    advance 19
    printf 'F\nBCDFCD'
    advance 9
    printf 'WWFWF'
    advance 2
    printf 'M\nBM\n\n'
} | ./build/demo --present >"$tmp/keys"
grep -Eq 'Report +off +0 merged +1 removed +8 nodes' "$tmp/keys"
grep -Eq 'Report +off +off +off +9 nodes' "$tmp/keys"
grep -Fq 'Block width: 3     Score buffer: 12 bytes' "$tmp/keys"
grep -Fq 'Block width: 5     Score buffer: 20 bytes' "$tmp/keys"
grep -Fq 'Block width: -     Score buffer: 40 bytes' "$tmp/keys"
grep -Fq 'load b2[i7 * 5 + i8]' "$tmp/keys"
test "$(grep -Fc 'Fusion applied.' "$tmp/keys")" -eq 2
test "$(grep -Fc 'The matrix and both ranked results survive' "$tmp/keys")" -eq 2
./build/demo --present </dev/null >"$tmp/eof"
grep -Fq '[Enter] Begin' "$tmp/eof"

# no client or LLVM files in this working directory
demo="$PWD/build/demo"
if (cd "$tmp" && "$demo" --present --no-pause) >"$tmp/missing"; then
    echo "Unexpected success without presentation artifacts"
    exit 1
fi
grep -Fq '[1] FAIL' "$tmp/missing"
grep -Fq 'LLVM unavailable' "$tmp/missing"
grep -Fq 'Core checks   46/47' "$tmp/missing"
echo "Presentation checks passed"
