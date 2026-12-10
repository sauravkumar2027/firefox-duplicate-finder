"""Download GitBugs and normalize Firefox reports and duplicate links."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORTS = "Firefox_bugs.csv"
LINKS = "Firefox_bugs-combined.csv"
REVISION = "7971db5"


def normalized(row):
    return {re.sub(r"[^a-z0-9]", "", key.lower()): value for key, value in row.items() if key}


def prepare(raw_dir, output):
    reports = {}
    with (raw_dir / REPORTS).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        for original in reader:
            row = normalized(original)
            issue_id = (row.get("issueid") or row.get("bugid") or row.get("id") or "").strip()
            title = (row.get("summary") or row.get("title") or row.get("shortdesc") or "").strip()
            created = row.get("created") or row.get("creationtime") or row.get("creationts")
            if not (issue_id.isdecimal() and title and created):
                continue
            stamp = datetime.fromisoformat(created.strip().replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            reports.setdefault(issue_id, {
                "id": issue_id, "title": title,
                "description": (row.get("description") or "").strip(),
                "created": stamp.astimezone(timezone.utc).isoformat(),
            })
        if not reports:
            raise ValueError(f"No valid reports found. CSV headers: {reader.fieldnames}")

    links = {}
    with (raw_dir / LINKS).open(encoding="utf-8-sig", newline="") as source:
        for original in csv.DictReader(source):
            row = normalized(original)
            issue_id = row["issueid"].strip()
            for linked_id in (row["duplicateid"] or "").split(","):
                linked_id = linked_id.strip()
                if issue_id.isdecimal() and linked_id.isdecimal() and issue_id != linked_id:
                    links.setdefault(issue_id, set()).add(linked_id)
                    links.setdefault(linked_id, set()).add(issue_id)

    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reports": sorted(reports.values(), key=lambda report: (report["created"], report["id"])),
        "links": {issue: sorted(matches) for issue, matches in links.items()},
    }
    output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared {len(reports):,} reports and {sum(map(len, links.values())) // 2:,} links")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--output", type=Path, default=DATA / "firefox.json")
    args = parser.parse_args()
    raw_dir = args.raw_dir
    if raw_dir is None:
        from huggingface_hub import hf_hub_download

        raw_dir = args.output.parent / "raw"
        for filename in (REPORTS, LINKS):
            hf_hub_download("av9ash/GitBugs", f"firefox/{filename}", repo_type="dataset",
                            revision=REVISION, local_dir=raw_dir)
        raw_dir /= "firefox"
    prepare(raw_dir, args.output)


if __name__ == "__main__":
    main()
