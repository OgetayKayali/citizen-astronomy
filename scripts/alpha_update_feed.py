"""Expose the current Windows full package to CAst's original Velopack clients."""
import argparse
import json
from pathlib import Path
import re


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
    return {"Assets": full}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("version")
    args = parser.parse_args()
    source = args.directory / "releases.beta.json"
    result = migration_feed(json.loads(source.read_bytes()), args.version)
    (args.directory / "releases.alpha.json").write_bytes(json.dumps(result, indent=2).encode() + b"\n")
