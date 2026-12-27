from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib
import unittest

from photometry_app.app_metadata import APP_UPDATE_CHANNEL, APP_USER_MODEL_ID, APP_VERSION
from scripts.alpha_update_feed import migration_feed


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "CitizenAstronomyAlphaReview.spec"
MAIN_PATH = ROOT / "photometry_app" / "main.py"
BOOTSTRAP_INNO_PATH = (
    ROOT / "packaging" / "inno" / "CitizenAstronomyVelopackBootstrap.iss"
)
PUBLISHER_PATH = ROOT / "packaging" / "publish_github_update.ps1"
THREE_STAGE_VALIDATOR_PATH = (
    ROOT / "packaging" / "validate_two_version_update.ps1"
)


def _pep440_version(semantic_version: str) -> str:
    match = re.fullmatch(
        r"(?P<core>\d+\.\d+\.\d+)"
        r"(?:-(?P<label>alpha|beta|rc)(?:\.(?P<number>\d+))?)?",
        semantic_version,
    )
    if match is None:
        raise AssertionError(
            f"Unsupported application version in contract test: {semantic_version}"
        )
    label = match.group("label")
    if label is None:
        return match.group("core")
    abbreviation = {"alpha": "a", "beta": "b", "rc": "rc"}[label]
    return f"{match.group('core')}{abbreviation}{match.group('number') or '0'}"


class ReleaseUpdateContractTest(unittest.TestCase):
    def test_publisher_uses_checked_in_smoke_inputs(self):
        publisher = PUBLISHER_PATH.read_text(encoding="utf-8-sig").replace("\\", "/")
        script = "scripts/run_source_startup_smoke.py"
        self.assertIn(script, publisher)
        self.assertTrue((ROOT / script).is_file())
        for extension in ("png", "webp", "fits", "xisf"):
            self.assertTrue((ROOT / "packaging/fixtures" / f"smoke_tiny.{extension}").is_file())

    def test_packaged_startup_only_stops_its_own_child(self):
        from unittest.mock import patch
        from scripts import run_packaged_alpha_smoke as smoke

        with patch.object(smoke.subprocess, "Popen") as launch, patch.object(smoke.time, "sleep"):
            child = launch.return_value
            child.poll.return_value = None
            result = smoke._run_startup_smoke(Path("fixture.exe"))
            self.assertTrue(result["success"])
            child.terminate.assert_called_once_with()
            child.wait.assert_called_once_with(timeout=5)
            self.assertFalse(Path(launch.call_args.kwargs["env"]["LOCALAPPDATA"]).exists())

    def test_research_failure_simulations_gate_desktop_builds(self):
        def source(name):
            return (ROOT / "packaging" / name).read_text(encoding="utf-8-sig").replace("\\", "/")

        suite = "tests/test_research_resilience.py"
        windows = source("publish_github_update.ps1")
        mac = source("build_macos_unsigned.sh")
        self.assertIn(suite, source("pack_macos_build_kit.ps1"))
        self.assertLess(mac.index(suite), mac.index("-m PyInstaller"))
        self.assertLess(windows.index(suite), windows.index('"-m", "PyInstaller"'))
        for name in ("reliability", "worker", "storage"):
            self.assertIn(f"tests/test_research_{name}.py", windows)

    def test_public_atlas_data_is_consistent_between_builds(self) -> None:
        public = set((ROOT / "packaging/public_app_data.txt").read_text().splitlines())
        self.assertTrue({"sky_atlas_ngc.json.gz", "sky_atlas_messier.json"}.issubset(public))
        self.assertTrue(all((ROOT / "photometry_app/data" / name).is_file() for name in public))
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())
        files = project["tool"]["setuptools"]["package-data"]["photometry_app"]
        self.assertEqual(public, {path.removeprefix("data/") for path in files if path.startswith("data/")})
        maps = json.loads((ROOT / "photometry_app/data/sky_atlas_maps.json").read_text(encoding="utf8"))["maps"]
        self.assertEqual(
            {name for name in public if name.endswith(".jpg")},
            {
                *(item["file"] for item in maps.values() if item["file"].endswith(".jpg")),
                "black_hole_sky_detail.jpg",
                "earth_blue_marble.jpg",
                "sky_atlas_hyperion_cassini.jpg",
                "sky_atlas_pluto_moons.jpg",
                "horsehead.jpg",
                "m21_cluster.jpg",
                "m31_andromeda.jpg",
                "m33_triangulum.jpg",
                "m42_nebula.jpg",
                "m8_lagoon.jpg",
                "stellar_convection.jpg",
                "stellar_sky.jpg",
            },
        )
        for spec in ROOT.glob("Citizen*.spec"):
            text = spec.read_text()
            self.assertIn("packaging/public_app_data.txt", text)
            self.assertNotIn('data_tree("guides"', text)

    def test_desktop_builds_include_the_assistant_markdown_references(self) -> None:
        names = (ROOT / "packaging/assistant_guides.txt").read_text().splitlines()
        self.assertCountEqual(names, [path.name for path in (ROOT / "guides").glob("*.md")])
        for spec in ROOT.glob("Citizen*.spec"):
            text = spec.read_text()
            self.assertIn("packaging/assistant_guides.txt", text)
            self.assertIn('f"guides/{name}", "guides"', text.replace("'", '"'))
        kit = (ROOT / "packaging/pack_macos_build_kit.ps1").read_text()
        self.assertIn(r"packaging\assistant_guides.txt", kit)
        self.assertIn(r"guides\$_", kit)

    def test_runtime_package_and_velopack_versions_are_synchronized(self) -> None:
        project = tomllib.loads(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        dependencies = project["project"]["dependencies"]
        publisher_source = PUBLISHER_PATH.read_text(encoding="utf-8")

        self.assertEqual(project["project"]["version"], _pep440_version(APP_VERSION))
        self.assertIn("velopack==1.2.0", dependencies)
        self.assertIn('$velopackToolVersion = "1.2.0"', publisher_source)

    def test_frozen_bundle_is_delta_friendly_and_contains_velopack(self) -> None:
        spec_source = SPEC_PATH.read_text(encoding="utf-8")
        main_source = MAIN_PATH.read_text(encoding="utf-8")

        self.assertIn('"velopack"', spec_source)
        self.assertNotIn("upx=True", spec_source)
        self.assertGreaterEqual(spec_source.count("upx=False"), 2)
        self.assertIn("App().set_auto_apply_on_startup(True).run()", main_source)
        self.assertLess(
            main_source.index("_run_velopack_startup()"),
            main_source.index("_parse_cli_args(sys.argv)"),
        )

    def test_publisher_builds_signed_full_delta_and_channel_feed(self) -> None:
        source = PUBLISHER_PATH.read_text(encoding="utf-8")

        self.assertIn(
            'Get-PythonStringConstant -Source $metadataSource -Name "APP_VERSION"',
            source,
        )
        self.assertIn("-Version '$Version' does not match the version embedded", source)
        self.assertIn('"status", "--porcelain=v1", "--untracked-files=all"', source)
        self.assertIn('[switch]$FirstChannelRelease', source)
        self.assertIn('scripts\\check_packaged_research.py', source)
        self.assertIn('"download", "github"', source)
        self.assertIn('"pack"', source)
        self.assertIn('"--delta", "BestSize"', source)
        self.assertIn('"--noPortable", "true"', source)
        self.assertIn('"upload", "github"', source)
        self.assertIn('"--publish", "true"', source)
        self.assertIn('"--pre", "true"', source)
        self.assertIn('"releases.$channel.json"', source)
        self.assertIn("*-full.nupkg", source)
        self.assertIn("*-delta.nupkg", source)
        self.assertIn("Code signing is required.", source)
        self.assertIn("$githubReleaseAssetLimitBytes = 2GB", source)
        self.assertIn("CITIZEN_ASTRONOMY_SIGN_TEMPLATE", source)
        self.assertIn("CITIZEN_ASTRONOMY_AZURE_SIGN_FILE", source)

    def test_old_clients_get_the_current_full_package_on_every_release(self) -> None:
        self.assertEqual(APP_UPDATE_CHANNEL, "beta")
        for version in ("0.1.2-beta.3", "0.1.2-rc.1", "0.1.2"):
            full = dict(PackageId=APP_USER_MODEL_ID, Version=version, Type="Full",
                        FileName=f"{APP_USER_MODEL_ID}-{version}-beta-full.nupkg",
                        Size=1930000000, SHA256="ab" * 32, NotesMarkdown="Release notes")
            feed = {"Assets": [dict(full, Version="0.1.2-beta.2"), dict(full, Type="Delta"), full]}
            result = migration_feed(feed, version)
            migrated, = result["Assets"]
            for field in ("PackageId", "FileName", "Size", "SHA256", "Version", "Type"):
                self.assertEqual(migrated[field], full[field])
            for section in ("Research Network", "TESS Wave 1", "AI Assistant", "Asteroid / Comet Detection"):
                self.assertIn(section, migrated["NotesMarkdown"])
                self.assertIn(section, migrated["NotesHTML"])
            self.assertTrue(migrated["NotesMarkdown"].endswith("Release notes"))
            self.assertEqual(full["NotesMarkdown"], "Release notes")
            self.assertEqual(migration_feed(result, version), result)
            for bad in ([], [full, full], [dict(full, SHA256="")], [dict(full, FileName="other")]):
                with self.assertRaises(ValueError):
                    migration_feed({"Assets": bad}, version)
        publisher = PUBLISHER_PATH.read_text(encoding="utf-8")
        self.assertNotIn("$firstPrereleaseIdentifier", publisher)
        self.assertIn('if ($channel -cne "beta")', publisher)

    def test_first_release_includes_legacy_schema_v1_bootstrap(self) -> None:
        publisher = PUBLISHER_PATH.read_text(encoding="utf-8")
        bootstrap = BOOTSTRAP_INNO_PATH.read_text(encoding="utf-8")

        self.assertIn("FirstVelopackRelease", publisher)
        self.assertIn("IncludeLegacyBootstrap", publisher)
        self.assertIn("CitizenAstronomyVelopackBootstrap.iss", publisher)
        for field_name in (
            "schema_version",
            "app_id",
            "channel",
            "version",
            "installer_asset",
            "installer_size",
            "installer_sha256",
            "notes",
        ):
            self.assertIn(field_name, publisher)
        self.assertIn("--silent", bootstrap)
        self.assertIn("CreateUninstallRegKey=no", bootstrap)
        self.assertIn("Uninstallable=no", bootstrap)
        self.assertIn("unins000.exe", bootstrap)
        self.assertIn(r"{localappdata}\CitizenAstronomy.CAst", bootstrap)
        self.assertIn("CreateShellLink", bootstrap)
        self.assertIn("The existing Citizen", bootstrap)
        self.assertIn("Astronomy installation was left unchanged", bootstrap)

    def test_three_stage_validator_checks_migration_and_delta_outcomes(self) -> None:
        source = THREE_STAGE_VALIDATOR_PATH.read_text(encoding="utf-8")

        self.assertIn("-not $ConfirmCleanTestEnvironment", source)
        for parameter in (
            "LegacyInstaller",
            "BootstrapInstaller",
            "NextFullPackage",
            "NextDeltaPackage",
        ):
            self.assertIn(parameter, source)
        self.assertIn('"patch"', source)
        self.assertIn('"--delta", $NextDeltaPackage', source)
        self.assertIn("Get-FileHash", source)
        self.assertIn('"apply"', source)
        self.assertIn("bootstrap_migration_succeeded", source)
        self.assertIn("delta_reconstructed", source)
        self.assertIn("delta_matches_full_sha256", source)
        self.assertIn("corrupt_delta_rejected", source)
        self.assertIn("working_version_preserved_on_error", source)
        self.assertIn("delta_applied", source)
        self.assertIn("setting_retained", source)
        self.assertIn("start_menu_shortcut_valid", source)
        self.assertIn("uninstall_registration_valid", source)
        self.assertIn(APP_USER_MODEL_ID, source)


if __name__ == "__main__":
    unittest.main()
