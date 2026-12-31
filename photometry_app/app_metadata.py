from __future__ import annotations

import os
import sys
from pathlib import Path


APP_DISPLAY_NAME = "Citizen Astronomy (CAst)"
APP_WINDOW_TITLE_NAME = "Citizen Astronomy"
APP_USER_MODEL_ID = "CitizenAstronomy.CAst"
APP_VERSION = "0.1.2-beta.11"
# Permanent Velopack feed ID, independent of the version’s prerelease label.
APP_UPDATE_CHANNEL = "beta"
# Set this to the public "owner/repository" before publishing the first update.
APP_UPDATE_GITHUB_REPOSITORY = "OgetayKayali/citizen-astronomy"
APP_DISCORD_INVITE_URL = "https://discord.gg/w2XThVpXx6"
APP_UPDATE_MANIFEST_ASSET_NAME = "CitizenAstronomy-update.json"
# Unsigned macOS builds are zip-distributed .app bundles, not Velopack installs.
APP_MANAGED_UPDATES_SUPPORTED = os.name == "nt"

_APP_ICON_CANDIDATE_NAMES = (
    "citizen_astronomy.icns",
    "app_icon.icns",
    "citizen_astronomy.ico",
    "app_icon.ico",
    "citizen_astronomy.png",
    "app_icon.png",
    "citizen_astronomy.svg",
    "app_icon.svg",
)


def managed_updates_supported() -> bool:
    """Return True when Velopack-managed install/update flows are available."""

    return bool(APP_MANAGED_UPDATES_SUPPORTED)


def application_root_path() -> Path:
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        return Path(bundle_root)
    return Path(__file__).resolve().parent.parent


def application_install_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def application_icon_path() -> Path | None:
    assets_dir = application_root_path() / "assets"
    for icon_name in _APP_ICON_CANDIDATE_NAMES:
        candidate = assets_dir / icon_name
        if candidate.is_file():
            return candidate
    return None
