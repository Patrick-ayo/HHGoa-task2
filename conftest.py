"""
conftest.py — Adds hhg-task-2/ to sys.path so tests can import pipeline.*, shared.*, analytics.*
"""
import sys
from pathlib import Path

# Insert the hhg-task-2 directory at the front of sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
