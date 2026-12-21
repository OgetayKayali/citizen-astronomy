## What’s new since 0.1.1-alpha.26

### Research Network

- Contribute to real astronomy projects using your computer, even if you don’t own a telescope. Open Research Network from Home, register, and choose a campaign after an administrator approves your account. The worker comes with CAst.
- Search for exoplanet transits in NASA TESS images on a CPU. CAst compares nearby stars, looks for single and repeating dips in brightness, and checks where the light changed. Unmatched candidates can trigger follow-up searches across all eligible TESS sectors.
- TESS Wave 1 covers 500 tiles in Sector 55. Two members independently search each tile. Accepted survey runs earn 100 research credits and follow-ups earn 50. The first reports go through manual review.
- Search ZTF images for asteroids on a CPU, or use a compatible NVIDIA GPU to search DECam and ZTF images for near-Earth asteroids. CAst detects supported GPUs and includes the CUDA kernels.
- Choose Light, Medium or Heavy load, adjust GPU priority and idle boost, and set limits on time, batches and storage. Pause, resume or stop work at any time.
- Filter campaigns by hardware, follow your progress, review reports and credits, and explore rankings and teams. Open Research Network in a separate window without signing in again.
- Register over HTTPS, recover your password and optionally remember your sign-in on Windows. Registration and request limits help protect the service.

### Home, AI Assistant and tutorials

- Explore 13 redesigned cards under Detect & Measure, Explore & Process and Interactive Simulations. The layout adapts to the window size, with static thumbnails and hover highlights.
- Access Home, Research Network, AI Assistant, Tutorials and Settings from the shared top bar. Home shows your research activity or a sign-in prompt.
- Ask the AI Assistant how to use CAst. Try a starter question or open AI Settings to configure a model and API key. The assistant can search 19 bundled guides by title or identifier.
- Browse 14 online tutorials with updated screenshots and step-by-step guides to Research Network and AI Assistant. The Discovery Tools section on ogetay.com now includes Research Network.

### Asteroid / Comet Detection

- In Discover, choose Deep for faint point sources, Fast for a first pass, v3 for trails or Classic for CPU processing with optional FITS export of every velocity stack.
- Save the search method and processing preference in Discovery Advanced. Automatic mode tries CUDA for supported methods and falls back to the CPU when needed.

### Research validation and campaign management

- Link fast-moving objects across nights and flag possible near-Earth orbits with perihelion distances below 1.3 AU. The network supports cross-GPU verification, MPC, JPL and NEOCP checks, and rapid follow-ups.
- The server retries incomplete SkyBoT checks using saved tracks. Administrators can enable automatic campaign resumption without rerunning the GPU search.
- Administrators can create, edit and duplicate campaigns, import more batches, adjust future credit rates and review candidates from the dashboard.
- Fixed a TESS reporting error where an extreme aperture measurement in a rejected signal could block an entire tile. Raw measurements remain in local evidence, and the server still checks submitted signals and inverted controls.
