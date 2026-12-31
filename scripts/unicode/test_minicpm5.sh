#!/usr/bin/env bash
# Run from the Unicode branch with the public minicpm5-upstream history available locally.
set -euo pipefail

root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$root"
base=3de766de0d2742f8362eef532d76f2be354bf9aa
parser=cbe79c2d1e63197e20fdfc29ee0206b9298d2361
if ! git cat-file -e "$parser^{commit}" 2>/dev/null; then
    echo "Fetch the public parser first with git fetch https://github.com/bhorrock/mistral.rs.git minicpm5-upstream" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git archive HEAD | tar -x -C "$work"
git diff "$base" "$parser" -- mistralrs-core/src/tools | (cd "$work" && git apply -)
cd "$work"
git apply scripts/unicode/minicpm5.patch
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target}"
cargo test --offline --locked -p mistralrs-core -p mistralrs-server-core --lib "$@" -- tools:: unicode_sse
