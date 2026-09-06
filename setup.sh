#!/usr/bin/env bash
# ==============================================================================
# SeizeIT2 Epilepsy Clinical Decision Support System (CDSS)
# Setup & Execution Script
#
# Features:
#   1. Immediate response to --help / -h
#   2. Automatic detection & CLI installation of required Python version (>= 3.10)
#   3. Automatic virtual environment (.venv) creation
#   4. Smart requirements installation (skips automatically on next runs if already installed)
#   5. Automatic project execution (defaults to CDSS Web App at http://127.0.0.1:5000)
#   6. Cross-platform support (Linux, macOS, WSL, Windows Git Bash / MSYS)
# ==============================================================================

# Enable strict pipe handling
set -o pipefail

# Ensure real-time unbuffered Python output in all terminal environments
export PYTHONUNBUFFERED=1

# ANSI color codes for clean terminal output
BOLD="\033[1m"
GREEN="\033[0;32m"
CYAN="\033[0;36m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
RESET="\033[0m"

info() {
    echo -e "${CYAN}${BOLD}[INFO]${RESET} $1"
}

success() {
    echo -e "${GREEN}${BOLD}[SUCCESS]${RESET} $1"
}

warn() {
    echo -e "${YELLOW}${BOLD}[WARN]${RESET} $1"
}

error() {
    echo -e "${RED}${BOLD}[ERROR]${RESET} $1" >&2
}

# Resolve project root directory regardless of invocation path
SCRIPT_SOURCE="${BASH_SOURCE[0]}"
while [ -h "$SCRIPT_SOURCE" ]; do
    DIR="$(cd -P "$(dirname "$SCRIPT_SOURCE")" && pwd)"
    SCRIPT_SOURCE="$(readlink "$SCRIPT_SOURCE")"
    [[ $SCRIPT_SOURCE != /* ]] && SCRIPT_SOURCE="$DIR/$SCRIPT_SOURCE"
done
ROOT_DIR="$(cd -P "$(dirname "$SCRIPT_SOURCE")" && pwd)"
cd "$ROOT_DIR" || { error "Failed to change directory to project root: $ROOT_DIR"; exit 1; }

# Instant help handler (does not require environment checks)
if [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    echo -e "${BOLD}========================================================================${RESET}"
    echo -e "${CYAN}${BOLD}       SeizeIT2 Epilepsy Clinical Decision Support System (CDSS)        ${RESET}"
    echo -e "${BOLD}========================================================================${RESET}"
    echo -e "Usage: bash setup.sh [OPTIONS]"
    echo -e ""
    echo -e "Options:"
    echo -e "  (no args)             Launch the interactive CDSS Web Dashboard (default)"
    echo -e "  --web, -w             Launch the interactive CDSS Web Dashboard"
    echo -e "  --pipeline, --demo    Run automated SeizeIT2 pipeline demo"
    echo -e "  --train, -t           Run model training & calibration (setup.py)"
    echo -e "  --file, -f <path>     Analyze custom EEG file (.edf, .csv, .txt, .npy)"
    echo -e "  --subject, -s <id>    Analyze specific SeizeIT2 participant (e.g. sub-001)"
    echo -e "  --help, -h            Show this help message"
    echo -e "${BOLD}========================================================================${RESET}"
    exit 0
fi

echo -e "${BOLD}========================================================================${RESET}"
echo -e "${CYAN}${BOLD}       SeizeIT2 Epilepsy Clinical Decision Support System (CDSS)        ${RESET}"
echo -e "${BOLD}========================================================================${RESET}"

# ------------------------------------------------------------------------------
# 1. Helper: Check if a Python binary exists and meets version requirement (>= 3.10)
# ------------------------------------------------------------------------------
MIN_PY_MAJOR=3
MIN_PY_MINOR=10

is_compatible_python() {
    local candidate="$1"
    if [ -z "$candidate" ]; then
        return 1
    fi
    "$candidate" -c "import sys; sys.exit(0 if (sys.version_info[0] == $MIN_PY_MAJOR and sys.version_info[1] >= $MIN_PY_MINOR) else 1)" >/dev/null 2>&1
    return $?
}

# ------------------------------------------------------------------------------
# 2. Find system Python
# ------------------------------------------------------------------------------
find_system_python() {
    # Check standard command names in PATH
    for cmd in python3 python py; do
        if command -v "$cmd" >/dev/null 2>&1; then
            if is_compatible_python "$cmd"; then
                echo "$cmd"
                return 0
            fi
        fi
    done

    # If running on Windows / Git Bash / MSYS, inspect standard installation paths
    if [ -n "$LOCALAPPDATA" ]; then
        for ver in Python313 Python312 Python311 Python310; do
            local win_py="$LOCALAPPDATA/Programs/Python/$ver/python.exe"
            if [ -f "$win_py" ] && is_compatible_python "$win_py"; then
                echo "$win_py"
                return 0
            fi
        done
    fi

    for ver in Python313 Python312 Python311 Python310; do
        for base in \
            "/c/Program Files/Python/$ver/python.exe" \
            "/c/Program Files/$ver/python.exe" \
            "/c/Program Files/Python${ver#Python}/python.exe" \
            "/c/Python/$ver/python.exe" \
            "/c/$ver/python.exe"; do
            if [ -f "$base" ] && is_compatible_python "$base"; then
                echo "$base"
                return 0
            fi
        done
    done

    return 1
}

# ------------------------------------------------------------------------------
# 3. CLI Auto-Installation of Python if not present
# ------------------------------------------------------------------------------
install_python_cli() {
    info "Python ${MIN_PY_MAJOR}.${MIN_PY_MINOR}+ not found on this system."
    info "Starting automatic Python installation via CLI..."

    local os_type
    os_type="$(uname -s 2>/dev/null || echo "Unknown")"

    case "$os_type" in
        Linux*)
            if command -v apt-get >/dev/null 2>&1; then
                info "Detected Debian/Ubuntu system. Installing python3, python3-venv, and python3-pip..."
                if command -v sudo >/dev/null 2>&1; then
                    sudo apt-get update && sudo apt-get install -y python3 python3-pip python3-venv python3-dev
                else
                    apt-get update && apt-get install -y python3 python3-pip python3-venv python3-dev
                fi
            elif command -v dnf >/dev/null 2>&1; then
                info "Detected Fedora/RHEL system. Installing python3, python3-pip..."
                if command -v sudo >/dev/null 2>&1; then
                    sudo dnf install -y python3 python3-pip
                else
                    dnf install -y python3 python3-pip
                fi
            elif command -v yum >/dev/null 2>&1; then
                info "Detected CentOS/RHEL system. Installing python3, python3-pip..."
                if command -v sudo >/dev/null 2>&1; then
                    sudo yum install -y python3 python3-pip
                else
                    yum install -y python3 python3-pip
                fi
            elif command -v pacman >/dev/null 2>&1; then
                info "Detected Arch Linux system. Installing python, python-pip..."
                if command -v sudo >/dev/null 2>&1; then
                    sudo pacman -Sy --noconfirm python python-pip
                else
                    pacman -Sy --noconfirm python python-pip
                fi
            elif command -v apk >/dev/null 2>&1; then
                info "Detected Alpine Linux system. Installing python3, py3-pip..."
                apk add --no-cache python3 py3-pip
            else
                error "Unsupported Linux package manager. Please install Python >= 3.10 manually."
                exit 1
            fi
            ;;

        Darwin*)
            if command -v brew >/dev/null 2>&1; then
                info "Detected macOS. Installing python@3.11 via Homebrew..."
                brew install python@3.11
            else
                info "Downloading and installing official macOS Python package..."
                local macos_pkg="/tmp/python-3.11.9-macos11.pkg"
                curl -fsSL -o "$macos_pkg" "https://www.python.org/ftp/python/3.11.9/python-3.11.9-macos11.pkg"
                if command -v sudo >/dev/null 2>&1; then
                    sudo installer -pkg "$macos_pkg" -target /
                else
                    installer -pkg "$macos_pkg" -target /
                fi
                rm -f "$macos_pkg"
            fi
            ;;

        MINGW*|MSYS*|CYGWIN*)
            info "Detected Windows environment (Git Bash / MSYS)."
            if command -v winget.exe >/dev/null 2>&1 || command -v winget >/dev/null 2>&1; then
                info "Installing Python 3.11 silently via winget..."
                winget install --id Python.Python.3.11 --exact --silent --accept-package-agreements --accept-source-agreements
            elif command -v choco.exe >/dev/null 2>&1 || command -v choco >/dev/null 2>&1; then
                info "Installing Python 3.11 silently via Chocolatey..."
                choco install python311 -y
            else
                info "Downloading official Python 3.11 Windows installer..."
                local win_installer="/tmp/python-3.11.9-amd64.exe"
                mkdir -p /tmp
                if command -v curl >/dev/null 2>&1; then
                    curl -fsSL -o "$win_installer" "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
                elif command -v powershell.exe >/dev/null 2>&1; then
                    powershell.exe -NoProfile -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' -OutFile '$win_installer'"
                fi

                if [ -f "$win_installer" ]; then
                    info "Running silent Python installation..."
                    local win_path="$win_installer"
                    if command -v cygpath >/dev/null 2>&1; then
                        win_path="$(cygpath -w "$win_installer")"
                    fi
                    cmd.exe /c "$win_path /quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 SimpleInstall=1"
                    rm -f "$win_installer"
                else
                    error "Unable to download Python installer automatically."
                    exit 1
                fi
            fi
            ;;

        *)
            error "Unknown operating system: $os_type. Please install Python >= 3.10 manually."
            exit 1
            ;;
    esac
}

# Locate compatible Python, or install it if missing
SYSTEM_PYTHON="$(find_system_python)"
if [ -z "$SYSTEM_PYTHON" ]; then
    install_python_cli
    SYSTEM_PYTHON="$(find_system_python)"
    if [ -z "$SYSTEM_PYTHON" ]; then
        error "Python >= ${MIN_PY_MAJOR}.${MIN_PY_MINOR} installation could not be completed automatically."
        error "Please install Python from https://www.python.org/downloads/ and re-run setup.sh."
        exit 1
    fi
fi

PYTHON_VER="$("$SYSTEM_PYTHON" -c "import sys; print('.'.join(map(str, sys.version_info[:3])))")"
success "Found Python: $SYSTEM_PYTHON (v$PYTHON_VER)"

# ------------------------------------------------------------------------------
# 4. Virtual Environment Management (.venv)
# ------------------------------------------------------------------------------
VENV_DIR=".venv"

get_venv_python() {
    if [ -f "$VENV_DIR/Scripts/python.exe" ]; then
        echo "$VENV_DIR/Scripts/python.exe"
    elif [ -f "$VENV_DIR/bin/python" ]; then
        echo "$VENV_DIR/bin/python"
    elif [ -f "$VENV_DIR/Scripts/python" ]; then
        echo "$VENV_DIR/Scripts/python"
    elif [ -f "$VENV_DIR/bin/python3" ]; then
        echo "$VENV_DIR/bin/python3"
    else
        echo ""
    fi
}

VENV_PYTHON="$(get_venv_python)"

# Create virtual environment if it does not exist or is non-functional
if [ -z "$VENV_PYTHON" ] || ! "$VENV_PYTHON" -c "import sys" >/dev/null 2>&1; then
    info "Creating Python virtual environment in .venv..."
    rm -rf "$VENV_DIR" >/dev/null 2>&1 || true

    if ! "$SYSTEM_PYTHON" -m venv "$VENV_DIR" >/dev/null 2>&1; then
        warn "Standard venv creation failed; attempting with virtualenv..."
        "$SYSTEM_PYTHON" -m pip install --user virtualenv >/dev/null 2>&1 || true
        "$SYSTEM_PYTHON" -m virtualenv "$VENV_DIR" || {
            error "Failed to create virtual environment."
            exit 1
        }
    fi

    VENV_PYTHON="$(get_venv_python)"
    if [ -z "$VENV_PYTHON" ]; then
        error "Virtual environment Python executable not found after creation."
        exit 1
    fi
    success "Virtual environment (.venv) created successfully."
else
    info "Existing virtual environment (.venv) detected."
fi

# Activate virtual environment in current subshell
if [ -f "$VENV_DIR/Scripts/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/Scripts/activate"
elif [ -f "$VENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

# ------------------------------------------------------------------------------
# 5. Smart Requirements Check & Installation
# ------------------------------------------------------------------------------
calculate_req_hash() {
    if [ -f "requirements.txt" ]; then
        if command -v md5sum >/dev/null 2>&1; then
            md5sum "requirements.txt" | awk '{print $1}'
        elif command -v shasum >/dev/null 2>&1; then
            shasum "requirements.txt" | awk '{print $1}'
        elif command -v cksum >/dev/null 2>&1; then
            cksum "requirements.txt" | awk '{print $1}'
        else
            wc -c < "requirements.txt"
        fi
    else
        echo "none"
    fi
}

STAMP_FILE="$VENV_DIR/.installed_req_hash"
CURRENT_HASH="$(calculate_req_hash)"

# Fast check: verify if key dependencies import cleanly
check_installed_modules() {
    "$VENV_PYTHON" -c '
import sys
required = ["numpy", "scipy", "pandas", "sklearn", "joblib", "xgboost", "pywt", "flask", "requests", "mne", "reportlab"]
for mod in required:
    try:
        __import__(mod)
    except Exception:
        sys.exit(1)
sys.exit(0)
' >/dev/null 2>&1
    return $?
}

NEEDS_INSTALL=0
if [ ! -f "$STAMP_FILE" ]; then
    NEEDS_INSTALL=1
elif [ "$CURRENT_HASH" != "$(cat "$STAMP_FILE" 2>/dev/null)" ]; then
    NEEDS_INSTALL=1
fi

if [ "$NEEDS_INSTALL" -eq 1 ]; then
    info "Installing/updating required dependencies into .venv..."
    info "This takes 1-2 minutes on first setup; subsequent runs start instantly."
    
    # Ensure pip is modern and quiet
    "$VENV_PYTHON" -m pip install --upgrade pip --quiet

    if [ -f "requirements.txt" ]; then
        if "$VENV_PYTHON" -m pip install -r "requirements.txt"; then
            echo "$CURRENT_HASH" > "$STAMP_FILE"
            success "All requirements installed successfully!"
        else
            error "Failed to install dependencies from requirements.txt."
            exit 1
        fi
    fi
else
    success "All dependencies are already installed in .venv. Skipping installation!"
fi

# ------------------------------------------------------------------------------
# 6. Automatic Project Execution
# ------------------------------------------------------------------------------
echo -e "\n${BOLD}========================================================================${RESET}"
echo -e "${GREEN}${BOLD}                   LAUNCHING SEIZEIT2 CDSS PROJECT                      ${RESET}"
echo -e "${BOLD}========================================================================${RESET}"

# Execution Modes:
#   bash setup.sh               -> Starts interactive Web Dashboard (default)
#   bash setup.sh --pipeline    -> Runs CLI detection pipeline demo
#   bash setup.sh --demo        -> Runs CLI detection pipeline demo
#   bash setup.sh --train       -> Runs SeizeIT2 model training (setup.py)
#   bash setup.sh --file <path> -> Evaluates custom EEG recording file
#   bash setup.sh --web         -> Starts Web Dashboard explicitly

if [ "$#" -eq 0 ] || [ "$1" = "--web" ] || [ "$1" = "-w" ]; then
    echo -e "  Mode        : ${CYAN}${BOLD}Interactive Web Dashboard${RESET}"
    echo -e "  Access URL  : ${GREEN}${BOLD}http://127.0.0.1:5000${RESET}"
    echo -e "  CLI Demo    : Run ${YELLOW}bash setup.sh --pipeline${RESET}"
    echo -e "  Training    : Run ${YELLOW}bash setup.sh --train${RESET}"
    echo -e "  To Stop     : Press ${RED}${BOLD}Ctrl + C${RESET}"
    echo -e "${BOLD}========================================================================${RESET}\n"

    exec "$VENV_PYTHON" "webapp/app.py"

elif [ "$1" = "--pipeline" ] || [ "$1" = "--demo" ] || [ "$1" = "-d" ]; then
    shift
    echo -e "  Mode        : ${CYAN}${BOLD}Automated Pipeline Demo${RESET}"
    echo -e "${BOLD}========================================================================${RESET}\n"
    exec "$VENV_PYTHON" "run_pipeline.py" "$@"

elif [ "$1" = "--train" ] || [ "$1" = "-t" ]; then
    shift
    echo -e "  Mode        : ${CYAN}${BOLD}Model Training Pipeline${RESET}"
    echo -e "${BOLD}========================================================================${RESET}\n"
    exec "$VENV_PYTHON" "setup.py" "$@"

else
    # Forward any other arguments directly to run_pipeline.py
    exec "$VENV_PYTHON" "run_pipeline.py" "$@"
fi
