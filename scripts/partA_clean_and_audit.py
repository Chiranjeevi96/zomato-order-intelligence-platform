"""Part A - data foundation and statistical audit (the Part A task script).

Run from the project root:
    python scripts/partA_clean_and_audit.py

This script runs the whole Part A workflow, tasks 2 to 8, by calling main() in
src/cleaning.py. It writes the four data files and the single report
reports/partA_data_audit.md, and prints the key numbers that report quotes.
"""

from pathlib import Path
import sys


# ------------------------------------------------------------
# Project configuration
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add the project root so src.cleaning can be imported
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.cleaning import main


if __name__ == "__main__":
    print("=" * 60)
    print("PART A - DATA FOUNDATION AND STATISTICAL AUDIT")
    print("=" * 60)

    main()
