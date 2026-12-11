#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Ensure latest code if this is a clean git checkout with a remote
if [ -d ".git" ] && command -v git &>/dev/null; then
    if git diff --quiet && git diff --cached --quiet; then
        echo "Checking for latest updates from git..."
        git pull --ff-only 2>/dev/null || echo "Note: Could not fast-forward from remote (offline or no upstream). Using local files."
    else
        echo "Local uncommitted changes detected — skipping git pull."
    fi
fi

# Clear stale Python bytecode caches so new features always load cleanly
find . -maxdepth 4 -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

echo "Do you want to run with Docker or Python? (docker/python)"
read -r RUN_MODE

if [ "$RUN_MODE" = "docker" ]; then
    echo "Running Streamlit application with Docker..."
    if ! command -v docker &>/dev/null; then
        echo "Docker is not installed. Please install Docker to continue."
        exit 1
    fi
    # Remove any old container holding port 8501 so the new build is always served
    docker rm -f bee-visualization-app 2>/dev/null || true
    # Build without stale layer cache so requirements.txt & new code are always fresh
    docker build --no-cache -t bee-visualization-app .
    docker run --rm --name bee-visualization-app -p 8501:8501 bee-visualization-app
else
    echo "Running Streamlit application with Python..."

    # Prefer Python 3.11 / 3.12 / 3.10 (numpy==1.26.4 & scipy==1.12.0 have prebuilt wheels for <=3.12)
    PYTHON_CMD=""
    for cand in python3.11 python3.12 python3.10 "$HOME"/.pyenv/versions/3.11*/bin/python "$HOME"/.pyenv/versions/3.12*/bin/python python3 python; do
        if command -v "$cand" &>/dev/null || [ -x "$cand" ]; then
            VER_OK=$("$cand" -c "import sys; print(1 if (3, 9) <= sys.version_info[:2] <= (3, 12) else 0)" 2>/dev/null || echo 0)
            if [ "$VER_OK" = "1" ]; then
                PYTHON_CMD="$cand"
                break
            fi
        fi
    done

    if [ -z "$PYTHON_CMD" ]; then
        if command -v python3 &>/dev/null; then
            PYTHON_CMD="python3"
            PY_VER=$("$PYTHON_CMD" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "unknown")
            echo "WARNING: Detected Python $PY_VER. This app requires Python 3.10–3.12 for numpy==1.26.4 / scipy==1.12.0."
            echo "Tip: Run in Docker mode ('docker') to avoid host Python version conflicts."
        else
            echo "Python is not installed. Please install Python 3.11 (or run with Docker)."
            exit 1
        fi
    fi

    echo "Using Python executable: $PYTHON_CMD ($("$PYTHON_CMD" --version 2>&1))"

    if [ -d ".venv_run" ]; then
        VENV_DIR=".venv_run"
    elif [ -d ".venv" ]; then
        VENV_DIR=".venv"
    else
        VENV_DIR=".venv_run"
    fi

    # Verify existing venv uses a compatible Python (3.9–3.12); recreate if incompatible
    if [ -d "$VENV_DIR" ] && [ -x "$VENV_DIR/bin/python" ]; then
        VENV_OK=$("$VENV_DIR/bin/python" -c "import sys; print(1 if (3, 9) <= sys.version_info[:2] <= (3, 12) else 0)" 2>/dev/null || echo 0)
        if [ "$VENV_OK" != "1" ]; then
            echo "Existing $VENV_DIR uses an incompatible Python version. Recreating $VENV_DIR with $PYTHON_CMD..."
            rm -rf "$VENV_DIR"
        fi
    fi

    if [ ! -d "$VENV_DIR" ]; then
        echo "Creating virtual environment in $VENV_DIR..."
        "$PYTHON_CMD" -m venv "$VENV_DIR"
    fi

    echo "Activating virtual environment..."
    source "$VENV_DIR/bin/activate"

    # Enforce numpy==1.26.4 across ALL transitive dependencies (prevents numpy>=2.0 conflicts)
    CONSTRAINT_FILE="$(mktemp)"
    printf "numpy==1.26.4\n" > "$CONSTRAINT_FILE"
    trap 'rm -f "$CONSTRAINT_FILE"' EXIT

    echo "Installing dependencies with numpy==1.26.4 constraint..."
    python -m pip install --upgrade pip
    PIP_CONSTRAINT="$CONSTRAINT_FILE" python -m pip install --no-cache-dir -r requirements.txt
    python -m pip check

    # Stop any stale Streamlit process already bound to port 8501
    if command -v lsof &>/dev/null; then
        OLD_PIDS=$(lsof -ti :8501 2>/dev/null || true)
        if [ -n "$OLD_PIDS" ]; then
            echo "Stopping previous process on port 8501 ($OLD_PIDS)..."
            kill -9 $OLD_PIDS 2>/dev/null || true
            sleep 1
        fi
    fi

    echo "Running Streamlit application..."
    python -m streamlit run streamlit_app.py "$@"
fi
