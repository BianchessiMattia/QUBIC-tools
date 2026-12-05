"""
generate_report.py
Author: Mattia Bianchessi
Email: mbianchess@apc.in2p3.fr
Created: 2026-10-29

HTML builder for the QUBIC daily diagnostic reports.

All the data used to create the report live in reports/<date_obs>/:

    All the files of a dataset live in reports/<date_obs>/:
    <dataset>.yaml         statistics and manual notes
    <dataset>*.png         figures to publish
    <dataset>_report.html  generated report
"""

import base64
import math
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError
from jinja2 import Environment, FileSystemLoader, select_autoescape
import calendar
import json
import re

REPORTS_DIR = Path("/home/mattia/se/daily_diagnostic/reports/")
SCHEMA_VERSION = 1
GENERATED_BY = "auto-cc"
CATALOG_PATH = Path("/home/mattia/se/daily_diagnostic/datasets_catalog.json")

# (yaml key, section title) in the order they appear in the report.
# A section is rendered only if its key exists in the dataset yaml.
HOUSEKEEPING_SECTIONS = [
    ("pointing", "Azimuth/Elevation"),
    ("300mK", "Bath temperature"),
    ("1K", "1K stage temperature"),
    ("hwp", "Half Wave Plate"),
    ("dome", "Dome"),
]

# Standard entries pre-created in every new dataset file as (label, unit)
STANDARD_ITEMS = {
    "pointing": [],
    "300mK": [],
    "1K": [],
    "hwp": [],
    "dome": [],
}

QUALITY_VALUES = ("good", "partial", "bad")

# Temperature limits (K)
TBATH_MAX = 0.340   # 300 mK stage
T1K_MAX = 1.2       # 1K stage

# Dome door angle limits (deg) for the automatic status
DOME_CLOSED_MIN = 87   # both doors above: closed
DOME_OPEN_MAX = 25     # both doors below: open

# Filters of the index page.
# Types: "text" (partial match on every typed word), "select", "checkbox", "daterange".
FILTERS = [
    {"key": "name", "label": "Dataset name", "type": "text"},
    {"key": "category", "label": "Category", "type": "select"},
    {"key": "quality", "label": "Quality", "type": "checkbox",
     "options": [{"value": v, "label": v} for v in QUALITY_VALUES]
                + [{"value": "none", "label": "not assessed"},
                   {"value": "unreviewed", "label": "no report"}]},
    {"key": "tags", "label": "Tags", "type": "text"},
    {"key": "date", "label": "Date", "type": "daterange"},
]


TAG_VARIANTS = {
    "skydip": ["skydip", "sky-dip"],
    "galactic_plane": ["galactic_plane", "galactic-plane", "galplane",
                       "right-center", "right-centre",
                       "center-right", "centre-right"],
    "iv": ["iv"],
    "calsource": ["calsource"],
    "tower": ["tower"],
    "moon": ["moon"],
    "blind_scans": ["blind", "forebaffle-covered"],
    "test": ["test"],
}

def _to_yaml_safe(obj):
    """Recursively convert numpy, datetime and non-finite values to yaml types."""
    if isinstance(obj, dict):
        return {str(k): _to_yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_yaml_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_yaml_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return _to_yaml_safe(obj.item())
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, timedelta):
        return obj.total_seconds()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _find_figures(doc, dataset_path, embed_base64):
    """
    Resolve the figures listed under `figures` in the dataset yaml.

    Paths are relative to reports/<date_obs>/

    Parameters
    ----------
    doc : dict-like
        Content of the dataset yaml.
    dataset_path : pathlib.Path
    embed_base64 : bool
        If True return base64 data URIs, otherwise the relative paths.

    Returns
    -------
    list of str
        One `src` string per figure

    Raises
    ------
    FileNotFoundError
        If a listed figure does not exist.
    """
    day_dir = REPORTS_DIR / dataset_path.parent.name
    resolved = []
    for rel_path in doc.get("figures") or []:
        rel_path = str(rel_path)
        path = day_dir / rel_path

        if not path.exists():
            raise FileNotFoundError(f"{dataset_path.name}: figure {rel_path} not found in {day_dir}")

        if embed_base64:
            src = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        else:
            src = rel_path
        resolved.append(src)
    return resolved


def build_summary(hk_stats):

    return {
        "start": hk_stats["general"]["start_time"],
        "end": hk_stats["general"]["end_time"],
        "duration_s": hk_stats["general"]["duration"],
        "az_min": hk_stats["Azimuth"]["min"],
        "az_max": hk_stats["Azimuth"]["max"],
        "el_min": hk_stats["Elevation"]["min"],
        "el_max": hk_stats["Elevation"]["max"],
    }


def temperature_status(hk_stats):
    """
    Build the content of the temperature cards and the warnings.

    Returns
    -------
    statuses : dict
        Yaml section key -> message, only for the stages above the limit.
    items : dict
        Yaml section key -> list of str (mean, min, max, peak-to-peak).
    warnings : list of str
        The same messages as statuses, for review.warnings.
    """
    # (hk_stats key, yaml section, limit in K, label)
    checks = [("Tbath", "300mK", TBATH_MAX, "300 mK stage"),
              ("T_1K", "1K", T1K_MAX, "1K stage")]

    statuses, items, warnings = {}, {}, []
    for hk_key, section, limit, label in checks:
        if hk_key not in hk_stats:
            continue
        s = hk_stats[hk_key]
        items[section] = [
            f"Mean: {s['mean']:.4f} K",
            f"Min: {s['min']:.4f} K",
            f"Max: {s['max']:.4f} K",
            f"Peak-to-peak: {(s['max'] - s['min']) * 1e3:.1f} mK",
        ]
        if s["max"] > limit:
            message = f"{label} above {limit} K (max {s['max']:.4f} K)"
            statuses[section] = message
            warnings.append(message)
    return statuses, items, warnings


def dome_status(hk_stats):
    """
    Return the dome status message, or None if the angles fit neither case.
    """
    if "Dome" not in hk_stats:
        return None
    angles = hk_stats["Dome"]
    if angles["min"] > DOME_CLOSED_MIN:
        return "Closed"
    if angles["max"] < DOME_OPEN_MAX:
        return "Open"
    return None


def create_dataset_yaml(dataset_path, hk_stats, figures=None):
    """
    Create the dataset YAML with an empty meta block, the summary and the
    empty housekeeping sections. An existing file is never overwritten.

    Parameters
    ----------
    dataset_path : pathlib.Path

    hk_stats : dict
        Output of InteractiveTimeline.compute_hk_statistics, used for the summary.
    """
    day_dir = REPORTS_DIR / dataset_path.parent.name
    day_dir.mkdir(parents=True, exist_ok=True)
    path = day_dir / f"{dataset_path.name}.yaml"

    if path.exists():
        print(f"{path} already exists; not modified")
        return
    
    yaml = YAML()

    statuses, temp_items, warnings = temperature_status(hk_stats)
    dome = dome_status(hk_stats)
    if dome:
        statuses["dome"] = dome

    doc = {
            "schema_version": SCHEMA_VERSION,
            "review": {"generated_by": GENERATED_BY, "category": None, "quality": None, "tags": [], "warnings": None, "comments": None},
            "summary": _to_yaml_safe(build_summary(hk_stats)),
            "figures": figures or []
            }

    
    for key, _ in HOUSEKEEPING_SECTIONS:
        items = [{"label": label, "value": None, "unit": unit}
                 for label, unit in STANDARD_ITEMS.get(key, [])]
        doc.setdefault(key, {"status": statuses.get(key),
                             "items": temp_items.get(key, items)})


    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(doc, f)

    print(f"Created {path}")


def load_dataset_yaml(dataset_path):
    """
    Load the YAML data file of a dataset.

    Parameters
    ----------
    dataset_path : pathlib.Path

    Returns
    -------
    dict
        The loaded YAML data.

    Raises
    ------
    FileNotFoundError
        If the dataset YAML file does not exist.
    ValueError
        If the file is not valid YAML (the message includes line and column).
    """
    path = REPORTS_DIR / dataset_path.parent.name / f"{dataset_path.name}.yaml"

    if not path.exists():
        raise FileNotFoundError(f"ERROR: The YAML file {path} doesn't exists. "
                "Create that with: create_dataset_yaml(dataset_path, hk_stats).")

    yaml = YAML()
    
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.load(f)
    except YAMLError as err:
        raise ValueError(f"Invalid YAML in {path}: {err}") from err


def build_report(dataset_path, embed_base64=False):
    """
    Generate the HTML report of a dataset from its yaml file.

    Sections whose key is missing from the yaml are skipped, so reports
    generated with older versions of the schema remain valid.

    Parameters
    ----------
    dataset_path : pathlib.Path

    embed_base64 : bool, optional
        Embed the figures in the HTML instead of linking the PNG files.
    """
    doc = load_dataset_yaml(dataset_path)
    day_dir = REPORTS_DIR / dataset_path.parent.name

    review = doc["review"]
    sections = [(doc[key], title) for key, title in HOUSEKEEPING_SECTIONS if key in doc]
    figures = _find_figures(doc, dataset_path, embed_base64)
    quality = review.get("quality")
    if quality not in QUALITY_VALUES:
        quality = "none"

    env = Environment(loader=FileSystemLoader(REPORTS_DIR), autoescape=select_autoescape(["html"]))
    html = env.get_template("report_template.html").render(
        dataset_name=dataset_path.name,
        generation_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        summary=doc.get("summary", {}),
        review=review,
        quality=quality,
        sections=sections,
        figures=figures,
        embed_base64=embed_base64,
        auto_generated=(review.get("generated_by") == GENERATED_BY)
    )

    output_path = day_dir / f"{dataset_path.name}_report.html"
    output_path.write_text(html, encoding="utf-8")
    print(f"Report saved in {output_path}")



################################################################################àà

def tags_from_name(dataset_name):
    """
    Infer tags from the dataset name using the TAG_VARIANTS keyword table.

    Parameters
    ----------
    dataset_name : str

    Returns
    -------
    tags : list of str
        Canonical tags found in the name.
    """
    # Unify separators on both sides so every spelling compares equal
    name = re.sub(r"[-_.\s]+", "_", dataset_name.lower())

    tags = []
    for tag, variants in TAG_VARIANTS.items():
        for variant in variants:
            variant = re.sub(r"[-_.\s]+", "_", variant.lower())
            # Only a left boundary: digits or letters may follow the keyword
            if re.search(rf"(?<![a-z]){re.escape(variant)}", name):
                tags.append(tag)
                break
    return tags


def _build_filters(entries):
    """
    Return FILTERS with the options of select/checkbox controls filled from the data.

    Parameters
    ----------
    entries : list of dict
        Dataset entries collected in build_index().

    Returns
    -------
    list of dict
        Copy of FILTERS, ready for the index template.
    """
    filters = []
    for spec in FILTERS:
        spec = dict(spec)
        # Options not fixed in FILTERS are the sorted values found in the data
        if spec["type"] in ("select", "checkbox") and "options" not in spec:
            values = sorted({e[spec["key"]] for e in entries})
            spec["options"] = [{"value": v, "label": v} for v in values]
        filters.append(spec)
    return filters


def build_index():
    tree = {}
    entries_by_key = {}
    yaml = YAML()

    # Every cataloged dataset gets a row, even without a report
    if CATALOG_PATH.exists():
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        for day, names in catalog.items():
            for name in names:
                entries_by_key[(day, name)] = {
                    "name": name,
                    "category": "uncategorized",
                    "quality": "unreviewed",
                    "tags": " ".join(tags_from_name(name)),
                    "date": day,
                    "link": None,
                }

    for yaml_path in REPORTS_DIR.glob("*/*.yaml"):
        day_dir = yaml_path.parent

        # Remove only the final suffix: dataset names may contain dots
        name = yaml_path.stem
        with open(yaml_path, "r", encoding="utf-8") as f:
            doc = yaml.load(f)
        review = doc.get("review") or {}

        report = day_dir / f"{name}_report.html"
        entry = {
            "name": name,
            "category": review.get("category") or "uncategorized",
            "quality": review.get("quality") if review.get("quality") in QUALITY_VALUES else "none",
            "tags": " ".join(str(t) for t in review.get("tags") or tags_from_name(name)),
            "date": day_dir.name,
            "link": f"{day_dir.name}/{report.name}" if report.exists() else None,
        }
        entries_by_key[(day_dir.name, name)] = entry

    entries = list(entries_by_key.values())

    # Create the missing levels of the tree before appending the dataset
    for entry in entries:
        date = datetime.strptime(entry["date"], "%Y-%m-%d")
        if date.year not in tree:
            tree[date.year] = {}
        if date.month not in tree[date.year]:
            tree[date.year][date.month] = {}
        if entry["date"] not in tree[date.year][date.month]:
            tree[date.year][date.month][entry["date"]] = []
        tree[date.year][date.month][entry["date"]].append(entry)

    env = Environment(loader=FileSystemLoader(REPORTS_DIR), autoescape=select_autoescape(["html"]))
    html = env.get_template("index_template.html").render(
        generation_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        tree=tree,
        month_names=calendar.month_name,
        filters=_build_filters(entries),
    )

    output_path = REPORTS_DIR / "index.html"
    output_path.write_text(html, encoding="utf-8")
    print(f"Index saved in {output_path}")

