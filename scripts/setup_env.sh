#!/usr/bin/env bash
# Build everything the benchmark needs except model weights, at the versions of the reported runs.
#
#   bash scripts/setup_env.sh [--prefix DIR] [--no-vllm] [--no-vision]
#
# Creates under DIR (default: third_party/ in this repository):
#   murdoku-lab/            Murdoku Lab at the commit in env/pins.env
#   murdoku-lab/.venv       the grader's environment (env/lab.txt)
#   murdoku-lab/.tool-env   the Python runtime of the model's tool calls (env/tool.txt)
#   agent-horizon/          Agent Horizon at the commit in env/pins.env; Murdoku Lab depends on it
#   vllm-env/               vLLM and its dependencies (env/vllm.txt), about 8 GB; --no-vllm skips it,
#                           for machines that only analyse results or run the self-test
#   node/, raster/          Node.js and resvg-js (vision/raster/package-lock.json), the screenshot track's
#                           rasterizer; --no-vision skips them, for text runs only
#   murdoku-lab-art/        Murdoku Lab at the art commit (MURDOKU_LAB_ART_COMMIT: MURDOKU_LAB_ART_BASE plus
#                           env/murdoku-lab-art.patch) with its own .venv and the rasterizer's node_modules
#                           linked in: it draws the casebook frames of Murdoku Bench v2
#                           (vision/casebook_render.py); skipped with --no-vision
# Then it writes local.env if there is none and runs scripts/check_env.py.
#
# Needs git, curl, tar, bubblewrap and uv, on Linux x86-64: the lock files are for that platform. uv's cache and
# Python installs follow UV_CACHE_DIR and UV_PYTHON_INSTALL_DIR. Running it again finishes what is missing
# and changes nothing else; it stops rather than touch a checkout at another commit.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PREFIX="$REPO/third_party"
WITH_VLLM=1
WITH_VISION=1
while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)
            [ $# -ge 2 ] || { echo "error: --prefix needs a directory" >&2; exit 2; }
            PREFIX=$2
            shift 2
            ;;
        --no-vllm)
            WITH_VLLM=0
            shift
            ;;
        --no-vision)
            WITH_VISION=0
            shift
            ;;
        *)
            echo "usage: bash scripts/setup_env.sh [--prefix DIR] [--no-vllm] [--no-vision]" >&2
            exit 2
            ;;
    esac
done

die() {
    echo "error: $*" >&2
    exit 1
}

# shellcheck disable=SC1091
source "$REPO/env/pins.env"

[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || die "the lock files in env/ are for Linux x86-64, not $(uname -s)-$(uname -m)"
for tool in git curl tar bwrap uv; do
    command -v "$tool" >/dev/null || die "$tool not found; docs/running.md lists the requirements"
done
if ! uv --version | grep -q "^uv $UV_VERSION\b"; then
    echo "note: $(uv --version); the reported environments were built with uv $UV_VERSION" >&2
fi

mkdir -p "$PREFIX"
# The physical path: a standalone Python reports its real location, and uv cannot place scripts when the
# path it was given runs through a symlink to somewhere else.
PREFIX=$(cd "$PREFIX" && pwd -P)
LAB="$PREFIX/murdoku-lab"
HORIZON="$PREFIX/agent-horizon"
VLLM_ENV="$PREFIX/vllm-env"
NODE_DIR="$PREFIX/node"
RASTER="$PREFIX/raster"
ART="$PREFIX/murdoku-lab-art"

# pinned_checkout URL COMMIT DIR [BASE PATCH]: a checkout of URL at COMMIT.
#
# A shallow fetch of one commit: nothing else in either repository is needed, and a branch that moves
# later cannot change what is checked out. Servers that refuse it get a full fetch.
#
# With BASE and PATCH, COMMIT is not in URL's history: it is BASE plus PATCH, a `git format-patch` file.
# Committing the patch as its author at its date rebuilds the same commit, which the hash confirms.
pinned_checkout() {
    local url=$1 commit=$2 dir=$3 base=${4:-$2} patch=${5:-} have who mail
    if [ -e "$dir" ]; then
        have=$(git -C "$dir" rev-parse HEAD 2>/dev/null || echo "not a git checkout")
        [ "$have" = "$commit" ] || die "$dir is at $have, not $commit; move it away or use --prefix"
        return 0
    fi
    rm -rf "$dir.tmp"
    git init -q "$dir.tmp"
    git -C "$dir.tmp" remote add origin "$url"
    git -C "$dir.tmp" fetch -q --depth 1 origin "$base" || git -C "$dir.tmp" fetch -q origin
    git -C "$dir.tmp" checkout -q --detach "$base"
    if [ -n "$patch" ]; then
        who=$(grep -m 1 '^From: ' "$patch")
        who=${who#From: }
        mail=${who##*<}
        GIT_COMMITTER_NAME="${who% <*}" GIT_COMMITTER_EMAIL="${mail%>}" git -C "$dir.tmp" \
            -c commit.gpgsign=false -c core.autocrlf=false -c apply.whitespace=nowarn \
            am -q --no-verify --committer-date-is-author-date "$patch"
        have=$(git -C "$dir.tmp" rev-parse HEAD)
        [ "$have" = "$commit" ] || die "$patch on $base gives commit $have, not $commit"
    fi
    mv "$dir.tmp" "$dir"
}

echo "== checkouts"
pinned_checkout "$MURDOKU_LAB_REPO" "$MURDOKU_LAB_COMMIT" "$LAB"
pinned_checkout "$AGENT_HORIZON_REPO" "$AGENT_HORIZON_COMMIT" "$HORIZON"

echo "== grader environment"
uv python install --no-bin "$LAB_PYTHON"
[ -x "$LAB/.venv/bin/python" ] || uv venv -q --managed-python --python "$LAB_PYTHON" "$LAB/.venv"
uv pip install -q --python "$LAB/.venv/bin/python" --no-deps -r "$REPO/env/lab.txt" -e "$HORIZON" -e "$LAB"
uv pip check -q --python "$LAB/.venv/bin/python"

# The model's Python runs in a bubblewrap sandbox that mounts /usr, /lib, /lib64 and this directory at
# /runtime, nothing else. A virtual environment's python points at an interpreter outside those mounts,
# so with one every tool call fails; the runtime has to be a complete copy of a standalone CPython.
echo "== tool runtime"
TOOL="$LAB/.tool-env"
[ ! -e "$TOOL/pyvenv.cfg" ] || die "$TOOL is a virtual environment, not the runtime this script builds; delete it and rerun"
if [ ! -x "$TOOL/bin/python" ]; then
    interpreter=$(uv python find --managed-python "$LAB_PYTHON")
    standalone=$(dirname "$(dirname "$(readlink -f "$interpreter")")")
    rm -rf "$TOOL.tmp"
    cp -a "$standalone" "$TOOL.tmp"
    rm -f "$TOOL.tmp"/lib/python*/EXTERNALLY-MANAGED
    mv "$TOOL.tmp" "$TOOL"
fi
uv pip install -q --python "$TOOL/bin/python" --system --no-deps -r "$REPO/env/tool.txt"

if [ "$WITH_VLLM" = 1 ]; then
    echo "== vLLM environment"
    uv python install --no-bin "$VLLM_PYTHON"
    [ -x "$VLLM_ENV/bin/python" ] || uv venv -q --managed-python --python "$VLLM_PYTHON" "$VLLM_ENV"
    uv pip install -q --python "$VLLM_ENV/bin/python" --no-deps -r "$REPO/env/vllm.txt"
    uv pip check -q --python "$VLLM_ENV/bin/python"
fi

# Screenshot frames must render to the same bytes everywhere: a pinned Node.js and resvg-js, with the fonts
# that ship in vision/raster/fonts/ and system fonts off.
if [ "$WITH_VISION" = 1 ]; then
    echo "== screenshot rasterizer"
    if [ ! -x "$NODE_DIR/bin/node" ]; then
        tarball="node-v$NODE_VERSION-linux-x64.tar.gz"
        rm -rf "$NODE_DIR.tmp"
        mkdir -p "$NODE_DIR.tmp"
        curl -fsSL "https://nodejs.org/dist/v$NODE_VERSION/$tarball" -o "$NODE_DIR.tmp/$tarball"
        have=$(python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$NODE_DIR.tmp/$tarball")
        [ "$have" = "$NODE_SHA256" ] || die "$tarball has sha256 $have, not $NODE_SHA256"
        tar -xzf "$NODE_DIR.tmp/$tarball" -C "$NODE_DIR.tmp" --strip-components=1
        rm "$NODE_DIR.tmp/$tarball"
        mv "$NODE_DIR.tmp" "$NODE_DIR"
    fi
    mkdir -p "$RASTER"
    if ! cmp -s "$REPO/vision/raster/package-lock.json" "$RASTER/package-lock.json" \
        || [ ! -d "$RASTER/node_modules/@resvg/resvg-js" ]; then
        cp "$REPO/vision/raster/package.json" "$REPO/vision/raster/package-lock.json" "$RASTER/"
        (cd "$RASTER" && PATH="$NODE_DIR/bin:$PATH" npm ci --silent --no-audit --no-fund)
    fi

    # Casebook frames (Murdoku Bench v2) come from the Lab commit that drew the published casebook images:
    # Murdoku Lab's history up to MURDOKU_LAB_ART_BASE plus one fix that is not in its repository, kept here as
    # env/murdoku-lab-art.patch. Its rasterizer runs node from the checkout root, so the pinned resvg-js is
    # linked in as node_modules.
    echo "== casebook renderer"
    pinned_checkout "$MURDOKU_LAB_REPO" "$MURDOKU_LAB_ART_COMMIT" "$ART" \
        "$MURDOKU_LAB_ART_BASE" "$REPO/env/murdoku-lab-art.patch"
    [ -x "$ART/.venv/bin/python" ] || uv venv -q --managed-python --python "$LAB_PYTHON" "$ART/.venv"
    uv pip install -q --python "$ART/.venv/bin/python" --no-deps -r "$REPO/env/lab.txt" -e "$HORIZON" -e "$ART"
    uv pip check -q --python "$ART/.venv/bin/python"
    ln -sfn "$RASTER/node_modules" "$ART/node_modules"
fi

echo "== local.env"
if [ -e "$REPO/local.env" ]; then
    echo "keeping the existing local.env; it should point at:"
    echo "  MURDOKU_LAB=$LAB"
    echo "  AGENT_HORIZON=$HORIZON"
    [ "$WITH_VLLM" = 0 ] || echo "  VLLM=$VLLM_ENV/bin/vllm"
    [ "$WITH_VISION" = 0 ] || echo "  KIT_NODE=$NODE_DIR/bin/node"
    [ "$WITH_VISION" = 0 ] || echo "  KIT_RASTER_ROOT=$RASTER"
    [ "$WITH_VISION" = 0 ] || echo "  KIT_CASEBOOK_LAB=$ART"
    [ "$WITH_VISION" = 0 ] || echo "  KIT_CASEBOOK_PYTHON=$ART/.venv/bin/python"
else
    {
        echo "# Written by scripts/setup_env.sh; local.env.example describes every setting."
        echo "export MURDOKU_LAB=$LAB"
        echo "export AGENT_HORIZON=$HORIZON"
        if [ "$WITH_VLLM" = 1 ]; then
            echo "export VLLM=$VLLM_ENV/bin/vllm"
        else
            echo "# export VLLM=/path/to/vllm-env/bin/vllm"
        fi
        if [ "$WITH_VISION" = 1 ]; then
            echo "export KIT_NODE=$NODE_DIR/bin/node"
            echo "export KIT_RASTER_ROOT=$RASTER"
            echo "export KIT_CASEBOOK_LAB=$ART"
            echo "export KIT_CASEBOOK_PYTHON=$ART/.venv/bin/python"
        fi
    } >"$REPO/local.env"
    echo "wrote $REPO/local.env"
fi

echo "== check"
export MURDOKU_LAB="$LAB" AGENT_HORIZON="$HORIZON" PYTHON="$LAB/.venv/bin/python" TOOL_RUNTIME="$TOOL"
checks=(--strict)
if [ "$WITH_VLLM" = 1 ]; then
    export VLLM="$VLLM_ENV/bin/vllm"
else
    checks+=(--no-vllm)
fi
if [ "$WITH_VISION" = 1 ]; then
    export KIT_NODE="$NODE_DIR/bin/node" KIT_RASTER_ROOT="$RASTER"
    export KIT_CASEBOOK_LAB="$ART" KIT_CASEBOOK_PYTHON="$ART/.venv/bin/python"
    checks+=(--vision)
fi
"$PYTHON" "$REPO/scripts/check_env.py" "${checks[@]}"
