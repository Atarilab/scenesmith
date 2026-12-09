#!/bin/bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
checkout="$repo_root/external/Fast-SAM3D"
revision="c76188fda755b761fe9255eabe87aaad39df829a"

if [[ ! -e "$checkout" ]]; then
    git clone https://github.com/wlfeng0509/Fast-SAM3D.git "$checkout"
    git -C "$checkout" checkout --detach "$revision"
elif [[ "$(git -C "$checkout" rev-parse HEAD)" != "$revision" ]]; then
    echo "Fast-SAM3D in $checkout must be at revision $revision" >&2
    exit 1
fi

uv pip install 'plotly>=5,<7'
