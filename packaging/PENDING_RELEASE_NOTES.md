# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## Since 0.1.2-beta.2

### Windows updates

- Windows alpha installations with the built-in updater now receive the same releases as beta installations. Accept the update at startup or choose **File → Check for Updates**. The first update from alpha downloads the full package (about 1.93 GB). CAst can use smaller updates after that.
- The up-to-date message now shows the installed version without a channel label.

### Installing CAst

Both downloads are **unsigned**. The Apple Silicon build is also unnotarized. Windows and macOS may show a security warning.

- **Windows 10/11 x64** — For a new installation or a build without the built-in updater, download `CitizenAstronomy.CAst-beta-Setup.exe`.
- **macOS on Apple Silicon** — Download `CitizenAstronomy-macos-arm64-unsigned.zip`, unzip it and move the app to Applications. Mac updates require a fresh zip.
