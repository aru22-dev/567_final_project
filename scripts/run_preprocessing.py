# scripts/run_preprocessing.py
import os
import sys

# ✅ Add project root to Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import run_full_preprocessing

if __name__ == "__main__":
    run_full_preprocessing()
