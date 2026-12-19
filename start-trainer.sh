#!/data/data/com.termux/files/usr/bin/bash
# Arranca el entrenador en Termux. Uso: bash start-trainer.sh [opciones de train.py]
set -e
cd "$(dirname "$0")"
if ! python -c "import numpy" 2>/dev/null; then
  echo "Falta NumPy. Instálalo con:"
  echo "  pkg install python python-numpy"
  exit 1
fi
exec python trainer/train.py "$@"
