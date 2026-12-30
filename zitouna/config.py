"""Paths and constants shared by the scripts and the notebooks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"          # original images, one folder per class
CACHE = ROOT / "data" / "cache"      # arrays written by the scripts
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
WEIGHTS = ROOT / "weights"

CLASSES = ["healthy", "aculus_olearius", "peacock_spot"]
LABELS = ["Healthy", "Aculus olearius", "Peacock spot"]
COLORS = {"healthy": "#588157", "aculus_olearius": "#ae2012", "peacock_spot": "#bc6c25"}
SEED = 42
