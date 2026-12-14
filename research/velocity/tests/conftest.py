import sys
from pathlib import Path

RESEARCH_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = RESEARCH_DIR.parents[1]

sys.path.insert(0, str(RESEARCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "benchmark"))
