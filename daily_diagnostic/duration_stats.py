"""
duration_stats.py
Author: Mattia Bianchessi
Email: mbianchess@in2p3.fr
Created: 2026-11-26

Total observation hours of the year from durations_catalog.json, with the
hours and the percentage for each category (galactic plane, moon, tower,
skydip, other).
"""
import json
from collections import defaultdict
from pathlib import Path

from generate_report import tags_from_name  

DURATIONS_FILE = Path("durations_catalog.json") 

# Priority order: the first matching tag wins; "test" always goes to "other"
CATEGORY_ORDER = ("galactic_plane", "moon", "tower", "skydip")
ALL_CATEGORIES = CATEGORY_ORDER + ("other",)


def categorize(name):
    """Assign a dataset to exactly one category"""
    tags = tags_from_name(name)
    if "test" in tags:
        return "other"
    for category in CATEGORY_ORDER:
        if category in tags:
            return category
    return "other"


durations = json.loads(DURATIONS_FILE.read_text())

# Sum the durations per category; datasets without duration are only counted
seconds = defaultdict(float)
n_datasets = defaultdict(int)
n_missing = 0

for date_obs, day in durations.items():
    for name, duration in day.items():
        if duration is None:
            n_missing += 1
            continue
        category = categorize(name)
        seconds[category] += duration
        n_datasets[category] += 1

total = sum(seconds.values())

# Report: hours and percentage of the total, per category
print(f"{'category':<16}{'datasets':>9}{'hours':>10}{'%':>8}")
for category in ALL_CATEGORIES:
    hours = seconds[category] / 3600
    percent = 100 * seconds[category] / total
    print(f"{category:<16}{n_datasets[category]:>9}{hours:>10.1f}{percent:>8.1f}")
print(f"{'TOTAL':<16}{sum(n_datasets.values()):>9}{total / 3600:>10.1f}{100.0:>8.1f}")
print(f"Datasets without duration (null): {n_missing}")
