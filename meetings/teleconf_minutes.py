"""
teleconf_minutes.py
Author: Mattia Bianchessi
Email: mbianchess@apc.in2p3.fr
Created: 2026-12-18

Weekly QUBIC teleconference helper. Reads a single local markdown file with
a key: value header and the minutes sections, and produces the PmWiki page,
the index line and the reminder email.
"""
import argparse
import re
from datetime import date, timedelta
from pathlib import Path

# Fixed display width for every figure; it is the same on all the weekly pages
IMG_WIDTH = "300px"

# English month names are hard-coded: strftime("%B") depends on the system locale
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

WIKI_URL = "https://qubic.in2p3.fr/wiki/Teleconferences"
# Fixed text: update it by hand at the two yearly clock changes
TIMES = "14h UTC (15h CEST, 14h Ireland, 14h Morocco, 11h Argentina)"

# Template of a new weekly file
TEMPLATE = """\
zoom_id: *** **** ****
zoom_passcode: ******
zoom_link: https://u-paris.zoom.us/j/8609
reminder_note:

# Participants
1. Mattia Bianchessi

# Apologies
1.

# Generators
-

# Compressors
-

# Chiller
-

# Observation mount and little train
-

# iMACRT
-

# Calibration source box
- 

# Observation planning
-

# Travel to Argentina
-

# Absences
- 

# Other topics (time permitting)
- Dome
- UPS on electronics rack
- Half-wave plate
- Weather station
- Tutorials for running the instrument
-- Start up instructions on the wiki
-- Info for QUBIC pilots on the wiki
- LLAMA building
- Solar power plant
- Road to AC
- Electronics rack setup: possibile component updates?
-- USB hubs
-- Server (qubic-central)
-- Housekeeping network switch
"""


# --------------------------------------------------------------------------
# Block 1: reading the weekly file
# --------------------------------------------------------------------------
def parse_minutes(path):
    """Return (meta, body): header key/values and the raw markdown body."""
    text = Path(path).read_text()

    # The header ends at the first blank line; everything after is the body
    head, _, body = text.partition("\n\n")

    # partition on the first ":" only; values such as URLs may contain more
    meta = {k.strip(): v.strip()
            for k, _, v in (l.partition(":") for l in head.splitlines())}
    return meta, body


# --------------------------------------------------------------------------
# Block 2: markdown -> PmWiki
# --------------------------------------------------------------------------
def convert_line(line):
    """Translate one markdown line into PmWiki markup."""
    # Figure first: the link pattern below must not see its brackets
    line = re.sub(r"!\[\]\((.+?)\)",
                  rf"%width={IMG_WIDTH}%[[Attach:\1|Attach:\1]]", line)
    line = re.sub(r"\[(.+?)\]\((.+?)\)", r"[[\2|\1]]", line)

    # Heading before numbered list: both end up starting with "#" in PmWiki
    line = re.sub(r"^# ", "! ", line)
    line = re.sub(r"^- ", "* ", line)
    line = re.sub(r"^\d+\. ", "# ", line)
    return line


def md_to_pmwiki(body):
    """Convert the markdown body, with a PmWiki rule between sections."""
    # Split at every "# " heading line, so each section is self-contained
    sections = re.split(r"\n(?=# )", body.strip())

    converted = []
    for section in sections:
        lines = section.strip().splitlines()
        converted.append("\n".join(convert_line(l) for l in lines))

    return "\n\n----\n\n".join(converted)


# --------------------------------------------------------------------------
# Block 3: dates, page name, header, index line
# --------------------------------------------------------------------------
def meeting_date(meta):
    """Date from the header if given, otherwise the next Friday."""
    if "date" in meta:
        return date.fromisoformat(meta["date"])

    today = date.today()
    # weekday(): Monday=0 ... Friday=4; modulo gives days until Friday
    return today + timedelta(days=(4 - today.weekday()) % 7)


def page_name(d):
    return f"TeleconfMinutes{d:%Y%m%d}"


def page_header(d):
    """Navigation line and title."""
    prev_page = page_name(d - timedelta(days=7))
    next_page = page_name(d + timedelta(days=7))
    return (f"[[{prev_page}|previous meeting]] | [[QubicTeleconf|index]] | "
            f"[[{next_page}|next meeting]]\n\n"
            f"(:title Instrument Teleconference {d:%Y-%m-%d}:)")


def index_line(d):
    """Line to paste in the QubicTeleconf index."""
    label = f"{d.day:02d} {MONTHS[d.month - 1]} {d.year}"
    return (f"-> {d:%Y-%m-%d} - [[Teleconferences/{page_name(d)}|"
            f"minutes of teleconference {label}]]")


# --------------------------------------------------------------------------
# Block 4: skeleton and page assembly
# --------------------------------------------------------------------------
def new_minutes(d):
    """Create the weekly markdown file from TEMPLATE, never overwrite."""
    path = Path("minutes") / f"{d:%Y-%m-%d}.md"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(f"date: {d:%Y-%m-%d}\n" + TEMPLATE)
    return path


def build_page(meta, body):
    """Full PmWiki page: header, Zoom info, TOC, then the sections."""
    d = meeting_date(meta)
    zoom = (f"* Zoom: {meta['zoom_id']}, Passcode: {meta['zoom_passcode']}\n"
            f"* [[{meta['zoom_link']}|link to zoom room]]")

    parts = [page_header(d), zoom, "\\", "(:toc:)", "----",
             md_to_pmwiki(body)]
    return "\n\n".join(parts)


# --------------------------------------------------------------------------
# Block 5: reminder email and command line
# --------------------------------------------------------------------------
def build_reminder(meta):
    """Subject and body of the reminder"""
    d = meeting_date(meta)
    month = MONTHS[d.month - 1]
    subject = f"QUBIC Technical meeting tomorrow, {d.day} {month[:3]}"

    note = f"{meta['reminder_note']}\n\n" if meta.get("reminder_note") else ""

    body = (f"Dear All,\n\n"
            f"We will have our QUBIC Technical meeting tomorrow, "
            f"{d.day} {month}, at {TIMES}.\n\n"
            f"{note}"
            f"{WIKI_URL}/{page_name(d)}\n\n"
            f"We will use the usual zoom for the Friday meeting:\n"
            f"{meta['zoom_link']}\n\n"
            f"Regards,\nMattia")
    return f"Subject: {subject}\n\n{body}"


def main():
    parser = argparse.ArgumentParser(description="QUBIC instrument teleconference helper")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("new")
    for name in ("build", "index", "reminder"):
        sub.add_parser(name).add_argument("path")
    args = parser.parse_args()

    if args.cmd == "new":
        print(new_minutes(meeting_date({})))
        return

    meta, body = parse_minutes(args.path)
    if args.cmd == "build":
        print(build_page(meta, body))
    elif args.cmd == "index":
        print(index_line(meeting_date(meta)))
    else:
        print(build_reminder(meta))


if __name__ == "__main__":
    main()
