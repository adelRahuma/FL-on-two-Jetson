#!/usr/bin/env bash
# One-time setup for a Jetson Orin Nano (JetPack 7.2.x, Ubuntu 24.04, Python 3.12, CUDA 13.2).
# Usage:  bash jetson_setup.sh ~/pqfl-jetson
# Safe to re-run: every step skips work that is already done.
set -euo pipefail

PROJECT="${1:-$HOME/pqfl-jetson}"
VENV="$HOME/pqfl-venv"
TORCH_INDEX="https://download.pytorch.org/whl/cu132"

say()  { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31mSTOP: %s\033[0m\n' "$*"; exit 1; }

[ -f "$PROJECT/requirements.txt" ] || fail "project not found at $PROJECT (unzip it first)"

say "0. Disk space"
FREE_GB=$(df --output=avail -BG / | tail -1 | tr -dc '0-9')
echo "free on /: ${FREE_GB} GB"
if [ "$FREE_GB" -lt 6 ]; then
  fail "need at least 6 GB free for PyTorch + CUDA libs. Try: sudo apt clean; rm -rf ~/.cache/pip"
fi

say "1. System packages (asks for your sudo password)"
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip python3-dev git cmake ninja-build \
  build-essential unzip libopenblas-dev
# cuDSS runtime needed by the cu132 torch wheel on Orin
if sudo apt-get install -y libcudss0-cuda-13; then
  echo "/usr/lib/aarch64-linux-gnu/libcudss/13" | sudo tee /etc/ld.so.conf.d/cudss.conf >/dev/null
  sudo ldconfig
else
  echo "WARNING: libcudss0-cuda-13 not found in apt; continuing (torch check below will tell us)"
fi
sudo apt-get clean

say "2. Python venv at $VENV (sees system packages)"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv --system-site-packages "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --no-cache-dir --upgrade pip wheel setuptools

say "3. PyTorch (CUDA 13.2 build, includes sm_87 for Orin)"
if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  python -m pip install --no-cache-dir --pre torch --extra-index-url "$TORCH_INDEX"
fi
python - <<'EOF'
import torch
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
ok = torch.cuda.is_available()
print("cuda available:", ok)
if not ok:
    raise SystemExit("STOP: torch cannot see the GPU - send this output to Claude")
print("gpu:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
x = torch.randn(512, 512, device="cuda")
print("matmul on GPU OK, sum =", float((x @ x).sum()))
EOF

say "4. torchvision (only after torch passed)"
if ! python -c "import torchvision" 2>/dev/null; then
  python -m pip install --no-cache-dir --pre torchvision --extra-index-url "$TORCH_INDEX"
fi
python -c "import torchvision; print('torchvision', torchvision.__version__)"

say "5. Project requirements"
cd "$PROJECT"
python -m pip install --no-cache-dir -r requirements.txt

say "6. liboqs (first import builds it from source: about 5-10 minutes)"
python -c "import oqs; print('ML-KEM-512 enabled:', 'ML-KEM-512' in oqs.get_enabled_kem_mechanisms())"

say "7. Tests"
python -m pytest -q

say "8. MNIST data into $PROJECT/data"
python - <<'EOF'
from torchvision import datasets
for train in (True, False):
    ds = datasets.MNIST("./data", train=train, download=True)
    print("train" if train else "test", len(ds))
EOF

say "9. Summary"
echo "host:       $(hostname)"
echo "ip:         $(hostname -I | awk '{print $1}')"
echo "power mode: $(sudo nvpmodel -q 2>/dev/null | head -1)"
echo "psk.bin:    $([ -f "$PROJECT/psk.bin" ] && sha256sum "$PROJECT/psk.bin" | cut -c1-16 || echo MISSING)"
df -h / | tail -1
echo
echo "Done. Before each run:  source $VENV/bin/activate && cd $PROJECT && sudo jetson_clocks"
