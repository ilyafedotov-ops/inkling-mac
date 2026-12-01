#!/bin/bash
# Quick installer for inkling-mac (Apple Silicon local Inkling 2 Mini runner, HF downloader & Web GUI).
#
# One-line install:
#   curl -fsSL https://raw.githubusercontent.com/ilyafedotov-ops/inkling-mac/main/install.sh | bash
#
# Options:
#   --dir <path>         Install location (default: ~/.local/share/inkling-mac)
#   --branch <ref>       Git branch/tag to install (default: main)
#   --no-setup           Skip interactive setup wizard after installing
#   --no-app             Skip creating ~/Applications/Inkling Mac.app
#   --gui                Open the Web Control Center immediately after install
#   --local              Install symlinks pointing to the current cloned repo directory
set -euo pipefail

REPO_URL="${INKLING_MAC_REPO:-https://github.com/ilyafedotov-ops/inkling-mac.git}"
INSTALL_DIR="${INKLING_MAC_DIR:-$HOME/.local/share/inkling-mac}"
BRANCH="${INKLING_MAC_BRANCH:-main}"
RUN_SETUP=1
INSTALL_APP=1
OPEN_GUI=0
USE_LOCAL=0

while [ $# -gt 0 ]; do
  case "$1" in
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --no-setup|--non-interactive) RUN_SETUP=0; shift ;;
    --no-app) INSTALL_APP=0; shift ;;
    --gui) OPEN_GUI=1; RUN_SETUP=0; shift ;;
    --local) USE_LOCAL=1; shift ;;
    -h|--help)
      sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "install.sh: unknown option '$1'" >&2
      exit 2
      ;;
  esac
done

say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

say "Checking environment..."
OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Darwin" ]; then
  warn "inkling-mac is optimized for macOS Apple Silicon (detected: ${OS}/${ARCH})."
elif [ "$ARCH" != "arm64" ]; then
  warn "Apple Silicon (arm64) is required for MTPLX native MTP acceleration (detected: ${ARCH})."
fi

command -v python3 >/dev/null 2>&1 || die "python3 not found. Install Python 3 via Homebrew ('brew install python@3.12') or Xcode Command Line Tools."

if [ "$USE_LOCAL" -eq 1 ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  [ -f "$SCRIPT_DIR/bin/inkling-mac" ] || die "--local must be run from the inkling-mac repository root."
  INSTALL_DIR="$SCRIPT_DIR"
  say "Using local repository at $INSTALL_DIR"
else
  command -v git >/dev/null 2>&1 || die "git not found. Run 'xcode-select --install' first."
  mkdir -p "$(dirname "$INSTALL_DIR")"
  if [ -d "$INSTALL_DIR/.git" ]; then
    say "Updating existing install in $INSTALL_DIR..."
    git -C "$INSTALL_DIR" fetch --depth 1 origin "$BRANCH"
    git -C "$INSTALL_DIR" checkout -q "$BRANCH" 2>/dev/null || git -C "$INSTALL_DIR" checkout -q -B "$BRANCH" "origin/$BRANCH"
    git -C "$INSTALL_DIR" reset --hard -q "origin/$BRANCH"
  else
    if [ -e "$INSTALL_DIR" ]; then
      die "Install path exists and is not a git repo: $INSTALL_DIR (use --dir to pick another location)"
    fi
    say "Cloning inkling-mac ($BRANCH) into $INSTALL_DIR..."
    git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$INSTALL_DIR"
  fi
fi

chmod +x "$INSTALL_DIR/bin/inkling-mac" "$INSTALL_DIR/bin/inkling-pi-server" "$INSTALL_DIR/tools/merge_pi_lora.py" 2>/dev/null || true

BIN_DIR="$HOME/.local/bin"
mkdir -p "$BIN_DIR"
ln -sf "$INSTALL_DIR/bin/inkling-mac" "$BIN_DIR/inkling-mac"
say "Linked CLI: $BIN_DIR/inkling-mac"

if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
  SHELL_RC="$HOME/.zshrc"
  [ "${SHELL##*/}" = "bash" ] && SHELL_RC="$HOME/.bashrc"
  if [ -f "$SHELL_RC" ] && grep -q '\.local/bin' "$SHELL_RC" 2>/dev/null; then
    :
  else
    printf '\n# Added by inkling-mac installer\nexport PATH="$HOME/.local/bin:$PATH"\n' >>"$SHELL_RC"
    say "Added ~/.local/bin to $SHELL_RC"
  fi
  export PATH="$BIN_DIR:$PATH"
fi

if [ "$OS" = "Darwin" ] && [ "$INSTALL_APP" -eq 1 ]; then
  say "Installing macOS launcher app (~/Applications/Inkling Mac.app)..."
  "$BIN_DIR/inkling-mac" app || warn "Could not create macOS .app bundle (CLI still works)."
fi

say "Installed inkling-mac successfully!"

if [ "$OPEN_GUI" -eq 1 ]; then
  exec "$BIN_DIR/inkling-mac" gui
fi

if [ "$RUN_SETUP" -eq 1 ]; then
  if [ -t 1 ] && [ -r /dev/tty ]; then
    say "Launching interactive setup wizard (Hugging Face model downloader + engine setup)..."
    exec "$BIN_DIR/inkling-mac" setup </dev/tty
  else
    say "Non-interactive terminal detected. Run 'inkling-mac setup' or 'inkling-mac gui' next."
  fi
else
  echo ""
  echo "Next steps:"
  echo "  inkling-mac setup      # Interactive Hugging Face model setup & engine installer"
  echo "  inkling-mac gui        # Launch interactive Web Control Center (http://127.0.0.1:8090)"
  echo "  inkling-mac start      # Start default inference server on 127.0.0.1:8089"
fi
