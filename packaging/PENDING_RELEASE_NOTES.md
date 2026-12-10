# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## Since 0.1.1-alpha.24

### Differential Photometry

- Add **Automatic pair selection** in Settings (when using 2 comparison stars) to rank comparison pairs by **Lowest pair scatter** or **Closest to field transparency** using the first half of each night and filter, falling back to catalog selection on short runs.

### Sky Atlas

- Improve 4K, windowed, full-screen, playback, and deep-zoom performance across GPU-accelerated grids, constellations, atmosphere, stars, labels, and Milky Way rendering.
- Simplify Milky Way background options to **Diffuse Milky Way** (default) and **High Detail Milky Way (32k)**, and fix full-screen Appearance/Settings popups and dropdown menus disappearing or failing to open on Windows.
- Add **Ctrl+F** (**⌘F** on macOS) to open search, add an **AstroBin** area search button beside **HASH** in the object card (using the target's coordinates and current FOV), double maximum zoom depth (down to 1° for deep sky and 0.12° for the Moon and Sun), and keep deep-sky labels anchored while panning.
- Add a hover-collapsible right-side toolbar with live **Track** status/toggle (synced with **Space** and smooth camera slewing), a smoothly rotatable **FOV calculator** framing overlay with sensor presets, and local **Screenshot** export (full screen or clean sky field only).
- Add registered photographic deep-sky imagery for M8/M20 (Lagoon & Trifid), M21, M31/M32/M110 (Andromeda), M33 (Triangulum), M42/M43 (Orion), and the Horsehead/Flame Nebula region.
