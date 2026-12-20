# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## 0.1.2-beta.1 since 0.1.1-alpha.26

### Installing the first beta

Both downloads are **unsigned**. The Apple Silicon build is also unnotarized. Windows and macOS may show a security warning.

- **Windows 10/11 x64** — Download `CitizenAstronomy.CAst-beta-Setup.exe`. Install it once to switch from alpha to beta. Subsequent beta updates are available from **File → Check for Updates**.
- **macOS on Apple Silicon** — Download `CitizenAstronomy-macos-arm64-unsigned.zip`, unzip it and move Citizen Astronomy to Applications. Download a fresh zip for future updates.

### Home

- Redesign Home with 13 new thumbnails grouped under **Detect & Measure**, **Explore & Process** and **Interactive Simulations**.
- Adapt the card layout to the window size and keep hover highlights without animated previews or duplicate tooltips.
- Add a shared navigation bar for Home, Research Network, AI Assistant, Tutorials and Settings. Show Research Network activity or a sign-in prompt on Home.

### Research Network

- Open Research Network inside CAst or in a separate window with the same session. Register over HTTPS and wait for administrator approval. The installed app includes the worker, so you can join campaigns without a separate Python installation or SSH setup.
- Add registration and request limits, password recovery and the option to save sign-in credentials on Windows.
- Browse campaigns by hardware compatibility, monitor progress and review reports, research credits, rankings and teams.
- Pause, resume or stop background work. Choose Light, Medium or Heavy load, adjust GPU priority and idle boost, and set time, batch and storage limits.
- Add CPU searches of ZTF images and GPU searches for near-Earth asteroids in DECam and ZTF sequences. Detect compatible NVIDIA GPUs automatically and use precompiled CUDA kernels without installing the CUDA Toolkit.
- Find fast movers within one night, link detections across nights and flag possible near-Earth orbits with perihelion distances below 1.3 AU.
- Add cross-GPU verification, MPC, JPL and NEOCP checks, rapid CPU/GPU follow-up batches and an administrator dashboard for campaign creation and candidate review.
- Search public TESS images for exoplanet transits on the CPU. CAst compares nearby stars, checks for single and repeating dips, and measures where the light changed. The network can compare observations across sectors and schedule follow-up checks.
- Retry incomplete SkyBoT lookups for NEA survey batches on the server using saved tracks. Administrators can enable automatic resume for a paused campaign.
- Edit campaign details and future credit rates, duplicate a campaign or import more batches from the admin dashboard.

### Asteroid / Comet Detection

- Choose a final synthetic tracking sweep in **Discover** for your own images. Use **Deep** for faint point sources, **Fast** for a first pass, **v3** for trails or **Classic** for CPU processing with optional FITS export of every velocity stack.
- Save the search method and processing preference in **Discovery Advanced**. Automatic mode tries CUDA first for supported methods and falls back to the CPU when needed.

### AI Assistant

- Open the existing chat sidebar from Home, try starter questions and go directly to AI Settings when a model or API key is needed.
- Improve guide lookup by title and identifier. Bundle 19 reference guides, including Research Network and AI Assistant, with the desktop app.

### Tutorials and website

- Expand the online tutorials to 14 guides, including step-by-step introductions to Research Network and AI Assistant. Refresh screenshots and navigation instructions for the new Home layout.
- Refresh the Discovery Tools cards on ogetay.com and add a Research Network introduction with a link to the participation guide.
- Update the project README with observing projects, four scientific plots and a simulation gallery.
