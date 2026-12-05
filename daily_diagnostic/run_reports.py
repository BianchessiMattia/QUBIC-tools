"""
run_reports.py
Author: Mattia Bianchessi
Email: mbianchess@apc.in2p3.fr
Created: 2026-12-02

For every cataloged dataset without a yaml file, produce a minimal automatic report.
Datasets that fail are skipped, so one corrupted dataset does not block
the others.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import json
import traceback
from pathlib import Path

from qubicpack.qubicfp import qubicfp
from static_timeline import StaticTimeline
from generate_report import REPORTS_DIR, CATALOG_PATH, create_dataset_yaml, build_report, tags_from_name
from my_themes import set_theme

set_theme('publication')

DATA_DIR = Path("/home/mattia/se/data/")       # placeholder: dataset root on the cluster
START_DATE = "2026-09-29"         # placeholder: first day to process (YYYY-MM-DD)
END_DATE = "2026-09-29"             # placeholder: last day to process (YYYY-MM-DD)


def datasets_to_process():
    """
    Return the dataset paths in the date range that have no yaml yet.
    """
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))

    # (day, dataset) pairs that already have a yaml file
    existing = {(p.parent.name, p.stem) for p in REPORTS_DIR.glob("*/*.yaml")}

    todo = []
    for day, names in sorted(catalog.items()):
        if not START_DATE <= day <= END_DATE:
            continue
        for name in names:
            if "iv" in tags_from_name(name):
                continue
            if (day, name) not in existing:
                todo.append(DATA_DIR / day / name)
    return todo


def process_dataset(dataset_path):
    """
    Build the minimal automatic report of one dataset.
    """
    day = dataset_path.parent.name

    # Read the dataset
    a = qubicfp()
    a.read_qubicstudio_dataset(str(dataset_path))

    # Summary + static figure
    timeline = StaticTimeline(a, TES=96, asic=1)
    timeline.compute_summary()
    timeline.plot()
    png_name = timeline.save(REPORTS_DIR / day)

    # Yaml and html report
    create_dataset_yaml(dataset_path, timeline.hk_stats, figures=[png_name])
    build_report(dataset_path)


for dataset_path in datasets_to_process():
    try:
        process_dataset(dataset_path)
    except Exception:
        # Log the failure and go on with the next dataset
        print(f"FAILED: {dataset_path}")
        traceback.print_exc()
    finally:
        plt.close("all")
