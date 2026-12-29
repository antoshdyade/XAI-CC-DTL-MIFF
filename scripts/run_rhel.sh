#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

install_system_deps() {
  echo ">>> Installing Red Hat system dependencies via dnf..."
  if command -v dnf >/dev/null 2>&1; then
    sudo dnf install -y python3 python3-pip python3-devel gcc gcc-c++ make \
      freetype-devel libpng-devel mesa-libGL unzip tar || true
  elif command -v yum >/dev/null 2>&1; then
    sudo yum install -y python3 python3-pip python3-devel gcc gcc-c++ make \
      freetype-devel libpng-devel mesa-libGL unzip tar || true
  else
    echo "Notice: dnf/yum not found; continuing with available Python 3 environment."
  fi
}

setup_python_env() {
  local device="${1:-cpu}"
  install_system_deps
  if [[ ! -d ".venv" ]]; then
    echo ">>> Creating isolated Python virtual environment (.venv)..."
    python3 -m venv .venv
  fi
  source .venv/bin/activate
  python3 -m pip install --upgrade pip setuptools wheel
  if [[ "$device" == "cuda" ]]; then
    echo ">>> Installing PyTorch with NVIDIA CUDA 12.1 support..."
    python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu121
  else
    echo ">>> Installing PyTorch (CPU mode)..."
    python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  fi
  echo ">>> Installing scientific stack from requirements.txt..."
  python3 -m pip install -r requirements.txt
  chmod +x generate_all_results.py run_rhel.sh
  echo ">>> Environment setup complete."
}

ensure_venv() {
  if [[ ! -d ".venv" ]]; then
    echo "Virtual environment not found. Running automatic CPU setup first..."
    setup_python_env cpu
  else
    source .venv/bin/activate
  fi
}

pack_outputs() {
  if [[ -d "outputs" ]]; then
    tar -czf xai_cc_dtl_miff_all_outputs.tar.gz outputs/
    echo ">>> Archive ready: $(pwd)/xai_cc_dtl_miff_all_outputs.tar.gz"
    ls -lh xai_cc_dtl_miff_all_outputs.tar.gz
  else
    echo "No outputs/ directory found yet. Run an execution option first."
  fi
}

run_python() {
  local mode="$1"
  local epochs="${2:-40}"
  local data_dir="${3:-}"
  ensure_venv
  if [[ -n "$data_dir" ]]; then
    python3 generate_all_results.py --out outputs --mode "$mode" --epochs "$epochs" --data-dir "$data_dir"
  else
    python3 generate_all_results.py --out outputs --mode "$mode" --epochs "$epochs"
  fi
}

# Non-interactive shortcut if arguments are passed directly: ./run_rhel.sh 40 [data_dir]
if [[ "${1:-}" != "" ]]; then
  run_python "all" "$1" "${2:-}"
  pack_outputs
  exit 0
fi

# Unified Interactive Menu
while true; do
  echo ""
  echo "====================================================================="
  echo "  XAI-CC-DTL-MIFF — All-in-One Red Hat (RHEL) Execution Menu"
  echo "====================================================================="
  echo "  1) Full Setup (CPU) + Install Dependencies + Run All Results (40 ep)"
  echo "  2) Full Setup (NVIDIA CUDA 12.1) + Install + Run All Results (40 ep)"
  echo "  3) Run All Results (Live 40 ep, Live Plots, Figs 1-7, Tables 1-8)"
  echo "  4) Run All Results on Custom CSV Dataset (prompts folder & epochs)"
  echo "  5) Generate Only Tables (Tables 1-8: CSV, booktabs LaTeX, MD)"
  echo "  6) Generate Only Figures (Figures 1-7: 300 DPI PNG + Vector SVG)"
  echo "  7) Run Only Exact XAI Forensic Audits (SHAP, IG, CF, ERASER)"
  echo "  8) Run Only Live PyTorch Training + Baseline Comparison + XAI Audit"
  echo "  9) Inspect outputs/ Directory & Create .tar.gz Archive"
  echo "  0) Exit"
  echo "====================================================================="
  read -r -p "Select an option [0-9]: " choice

  case "$choice" in
    1)
      setup_python_env cpu
      run_python "all" 40
      pack_outputs
      ;;
    2)
      setup_python_env cuda
      run_python "all" 40
      pack_outputs
      ;;
    3)
      run_python "all" 40
      pack_outputs
      ;;
    4)
      read -r -p "Enter path to dataset folder (containing source_features.csv & target_features.csv): " data_dir
      read -r -p "Enter training epochs [default 60]: " ep_in
      run_python "all" "${ep_in:-60}" "$data_dir"
      pack_outputs
      ;;
    5)
      run_python "tables" 40
      ;;
    6)
      run_python "figures" 40
      ;;
    7)
      run_python "xai" 40
      ;;
    8)
      read -r -p "Enter training epochs [default 40]: " ep_in
      run_python "live" "${ep_in:-40}"
      run_python "stats" 40
      ;;
    9)
      if command -v tree >/dev/null 2>&1 && [[ -d "outputs" ]]; then
        tree outputs/
      elif [[ -d "outputs" ]]; then
        find outputs/ -maxdepth 3 | sort
      fi
      pack_outputs
      ;;
    0)
      echo "Exiting."
      exit 0
      ;;
    *)
      echo "Invalid selection. Please enter a number between 0 and 9."
      ;;
  esac
done
