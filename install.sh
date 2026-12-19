#!/usr/bin/env bash
set -euo pipefail

REPO="einfachllm/tortoise"
INSTALL_DIR="${TORTOISE_INSTALL_DIR:-$HOME/.local/bin}"
FROM_SOURCE=0

for arg in "$@"; do
    case "$arg" in
        --from-source) FROM_SOURCE=1 ;;
        --help|-h)
            echo "Usage: install.sh [--from-source]"
            echo "  Installs Tortoise to \$TORTOISE_INSTALL_DIR (default: ~/.local/bin)"
            exit 0
            ;;
    esac
done

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"
case "$ARCH" in
    aarch64|arm64) ARCH="aarch64" ;;
    x86_64|amd64)  ARCH="x86_64" ;;
    *)
        echo "Unsupported architecture: $ARCH" >&2
        exit 1
        ;;
esac

if [ "$OS" != "linux" ]; then
    echo "Tortoise requires Linux with NVIDIA CUDA (sm_121 / Blackwell)." >&2
    exit 1
fi

mkdir -p "$INSTALL_DIR"

# Installs start.sh as `tortoise-start` (from the given file, else from GitHub main).
install_start_script() {
    local src="${1:-}"
    if [ -n "$src" ] && [ -f "$src" ]; then
        install -m 755 "$src" "$INSTALL_DIR/tortoise-start"
    elif curl -fsSL "https://raw.githubusercontent.com/${REPO}/main/start.sh" -o "$INSTALL_DIR/tortoise-start"; then
        chmod 755 "$INSTALL_DIR/tortoise-start"
    else
        echo "Warning: could not install tortoise-start (start.sh)." >&2
        return 0
    fi
    echo "Installed start script to $INSTALL_DIR/tortoise-start"
}

try_download_release() {
    local asset="tortoise-linux-${ARCH}.tar.gz"
    local url="https://github.com/${REPO}/releases/latest/download/${asset}"
    local tmpdir
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "$tmpdir"' RETURN

    echo "Checking for prebuilt release: $url"
    if curl -fsSL "$url" -o "$tmpdir/$asset" 2>/dev/null; then
        local sums_url="https://github.com/${REPO}/releases/latest/download/SHA256SUMS.txt"
        if curl -fsSL "$sums_url" -o "$tmpdir/SHA256SUMS.txt" 2>/dev/null; then
            if command -v sha256sum >/dev/null 2>&1; then
                (cd "$tmpdir" && grep "  ${asset}\$" SHA256SUMS.txt | sha256sum -c -)
            fi
        fi
        tar -xzf "$tmpdir/$asset" -C "$tmpdir"
        local bin=""
        if [ -f "$tmpdir/tortoise" ]; then
            bin="$tmpdir/tortoise"
        elif [ -f "$tmpdir/qwen4-engine" ]; then
            # Legacy release tarballs (<= v0.1.23) shipped the binary as qwen4-engine
            bin="$tmpdir/qwen4-engine"
        fi
        if [ -n "$bin" ]; then
            install -m 755 "$bin" "$INSTALL_DIR/tortoise"
            ln -sf "$INSTALL_DIR/tortoise" "$INSTALL_DIR/qwen4-engine"  # legacy alias
            install_start_script "$tmpdir/start.sh"
            echo "Installed prebuilt Tortoise binary to $INSTALL_DIR/tortoise"
            return 0
        fi
    fi
    return 1
}

build_from_source() {
    echo "Building Tortoise from source for $ARCH..."
    if ! command -v cargo >/dev/null 2>&1; then
        echo "Error: Rust/cargo not found. Install via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" >&2
        exit 1
    fi
    local cuda_home="${CUDA_HOME:-/usr/local/cuda}"
    if [ ! -x "$cuda_home/bin/nvcc" ] && ! command -v nvcc >/dev/null 2>&1; then
        echo "Error: nvcc not found (checked \$CUDA_HOME/bin/nvcc and PATH). Please install CUDA Toolkit 13+." >&2
        exit 1
    fi

    local tmpdir
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "$tmpdir"' RETURN

    git clone --depth 1 "https://github.com/${REPO}.git" "$tmpdir/tortoise"
    (cd "$tmpdir/tortoise" && cargo build --release)
    install -m 755 "$tmpdir/tortoise/target/release/tortoise" "$INSTALL_DIR/tortoise"
    ln -sf "$INSTALL_DIR/tortoise" "$INSTALL_DIR/qwen4-engine"  # legacy alias
    install_start_script "$tmpdir/tortoise/start.sh"
    echo "Built and installed Tortoise to $INSTALL_DIR/tortoise"
}

if [ "$FROM_SOURCE" -eq 0 ] && try_download_release; then
    :
else
    if [ "$FROM_SOURCE" -eq 0 ]; then
        echo "No prebuilt release binary found for linux-${ARCH}; falling back to building from source..."
    fi
    build_from_source
fi

if [[ ":$PATH:" != *":$INSTALL_DIR:"* ]]; then
    ADDED_TO_RC=""
    SHELL_RC=""
    case "${SHELL:-}" in
        */zsh)  SHELL_RC="$HOME/.zshrc" ;;
        */bash) SHELL_RC="$HOME/.bashrc" ;;
        *)      [ -f "$HOME/.bashrc" ] && SHELL_RC="$HOME/.bashrc" ;;
    esac
    if [ -n "$SHELL_RC" ] && ! grep -qsF "$INSTALL_DIR" "$SHELL_RC" 2>/dev/null; then
        if [ -z "${TORTOISE_NO_PROMPT:-}" ] && { exec 3</dev/tty; } 2>/dev/null; then
            printf 'Add %s to your PATH in %s? [Y/n] ' "$INSTALL_DIR" "$SHELL_RC" >/dev/tty
            read -r -u 3 rc_reply || rc_reply=""
            exec 3<&-
            case "${rc_reply:-y}" in
                [Yy]*)
                    printf '\n# Tortoise CLI\nexport PATH="%s:$PATH"\n' "$INSTALL_DIR" >> "$SHELL_RC"
                    ADDED_TO_RC="$SHELL_RC"
                    ;;
            esac
        fi
    fi
    if [ -n "$ADDED_TO_RC" ]; then
        echo "Added $INSTALL_DIR to $ADDED_TO_RC (open a new terminal, or run: source $ADDED_TO_RC)."
    else
        echo ""
        echo "Add $INSTALL_DIR to your PATH:"
        echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
    fi
fi

echo ""
echo "Tortoise is installed."

# Offer the guided setup (hardware check, pick a model, download if missing, start).
# Reads answers from the terminal, so this also works with `curl ... | bash`.
if [ -z "${TORTOISE_NO_PROMPT:-}" ] && [ -x "$INSTALL_DIR/tortoise" ] && { exec 3</dev/tty; } 2>/dev/null; then
    printf 'Set up a model and start Tortoise now? [Y/n] ' >/dev/tty
    read -r -u 3 reply || reply=""
    exec 3<&-
    case "${reply:-y}" in
        [Yy]*)
            export PATH="$INSTALL_DIR:$PATH"
            exec "$INSTALL_DIR/tortoise" </dev/tty
            ;;
    esac
fi

echo ""
echo "Next step — run this in a terminal (walks you through picking/downloading a model and starts the engine):"
echo "  tortoise"
