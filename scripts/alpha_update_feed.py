"""Expose the current Windows full package to CAst's original Velopack clients."""
import argparse
from html import escape
import json
from pathlib import Path
import re


MIGRATION_NOTES = Path(__file__).resolve().parents[1] / "packaging" / "alpha_migration_notes.md"


def with_migration_notes(asset):
    """Keep the alpha transition visible even when the latest release is a small patch."""
    highlights = MIGRATION_NOTES.read_text(encoding="utf-8").strip()
    notes = asset.get("NotesMarkdown") or ""
    if notes.startswith(highlights):
        return asset
    # This file uses only headings and bullet lists. Keep the workflow dependency-free.
    blocks = []
    for block in highlights.split("\n\n"):
        if block.startswith("### "):
            blocks.append(f"<h3>{escape(block[4:])}</h3>")
        elif block.startswith("## "):
            blocks.append(f"<h2>{escape(block[3:])}</h2>")
        else:
            items = block.splitlines()
            if not all(line.startswith("- ") for line in items):
                raise ValueError("Expected a heading or bullet list in the migration notes")
            blocks.append("<ul>" + "".join(f"<li>{escape(line[2:])}</li>" for line in items) + "</ul>")
    return dict(asset, NotesMarkdown=highlights + "\n\n" + notes,
                NotesHTML="\n".join(blocks) + "\n" + (asset.get("NotesHTML") or ""))


def migration_feed(feed, version):
    # Never offer an alpha install a delta built against a beta base.
    full = [asset for asset in feed["Assets"]
            if asset["Version"] == version and asset["Type"] == "Full"]
    if len(full) != 1:
        raise ValueError(f"Expected one full package for {version}")
    asset = full[0]
    if (asset["PackageId"] != "CitizenAstronomy.CAst"
            or asset["FileName"] != f"CitizenAstronomy.CAst-{version}-beta-full.nupkg"
            or not re.fullmatch(r"[a-fA-F0-9]{64}", asset["SHA256"])
            or not 0 < asset["Size"] < 2**31):
        raise ValueError("Invalid full package metadata")
    return {"Assets": [with_migration_notes(asset)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("version")
    args = parser.parse_args()
    source = args.directory / "releases.beta.json"
    result = migration_feed(json.loads(source.read_bytes()), args.version)
    (args.directory / "releases.alpha.json").write_bytes(json.dumps(result, indent=2).encode() + b"\n")
