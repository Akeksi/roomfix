"""Entry point for the standalone Windows build (PyInstaller)."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from roomfix.__main__ import main

main()
