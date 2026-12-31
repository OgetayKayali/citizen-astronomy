# Version history

Version history for Citizen Astronomy (CAst), newest first. Installer releases and delta updates are published on the [Releases](https://github.com/OgetayKayali/citizen-astronomy/releases) page.

Current app version: **0.1.2-beta.11**

This log also tracks finished fixes and features staged for the next published update. Group notes by mode (or App/Display). Prefer one short bullet per change—not intermediate debugging steps.

## Pending for next release (after 0.1.2-beta.11)

## 0.1.2-beta.11

### Research Network

- **Hotfix:** CAst now also checks and clears older server-confirmed batch folders from previous versions automatically in the background (and before starting a campaign if near the saved-results limit), while keeping unconfirmed or non-replayable files intact.
- CAst frees disk space across all four campaigns once the server confirms receipt of reproducible results.
- Eligible Research Network applications can be approved automatically, with up to five new members per hour.
- Local solar searches can follow faint objects across gaps in usable images and check their motion against published SOHO positions.
- Campaign cards now display live need meters (such as High need, Priority checks, or Well covered) so members can see at a glance where their computer can help most.
- Research Network now recovers automatically from single-batch analysis errors and temporary server timeouts when requesting work (up to three tries in a row), and shows clearer error messages that distinguish server problems from account issues.
- Exoplanet follow-up searches now treat unusable camera-edge noise cleanly and skip to the next batch instead of stopping at report preparation.

## 0.1.2-beta.10

### Research Network

- CAst frees disk space across all four campaigns once the server confirms receipt of reproducible results.
- Eligible Research Network applications can be approved automatically, with up to five new members per hour.
- Local solar searches can follow faint objects across gaps in usable images and check their motion against published SOHO positions.
- Campaign cards now display live need meters (such as High need, Priority checks, or Well covered) so members can see at a glance where their computer can help most.
- Research Network now recovers automatically from single-batch analysis errors and temporary server timeouts when requesting work (up to three tries in a row), and shows clearer error messages that distinguish server problems from account issues.
- Exoplanet follow-up searches now treat unusable camera-edge noise cleanly and skip to the next batch instead of stopping at report preparation.

## 0.1.2-beta.9

### Research Network

- Join and run Asteroid, Comet, Exoplanet or Variable Star directly from four permanent campaign cards, with shared progress and credit history across surveys.
- Large report histories load faster, and a failed refresh now tells you how to retry.

### Asteroid / Comet Detection

- Follow 3I/ATLAS among the planets in the illustrated Trajectory View tutorial, customize the plots and save a 3D animation.

### Deep Stack

- Follow the illustrated Deep Stack tutorial to align four exposures of NGC 7331, track signal and noise, and export a GIF or MP4.

## 0.1.2-beta.8

### Observation Deck

- Open Observation Deck from Home and see exposure totals, objects, new images and findings at a glance.
- Browse objects by image, night and filter, zoom from the sky map to individual frames, and open a field in Sky Atlas.
- Count each raw exposure once. Copies, JPEG previews and processed images no longer add to your hours, and **What Is Counted…** explains what was left out.
- Reconnect moved images across master folders and keep the deck in sync with the app theme.
- Review new images and possible supernovae in Briefing with before-and-after views, brightness estimates and catalog checks.
- Ask AI about your archive and approve a proposed search for possible supernovae. Images stay on your computer.

### Research Network

- Browse Asteroid, Comet, Exoplanet and Variable Star groups. Expand a group to join or view individual surveys with their existing progress and credits.
- See when a third member checks a disputed batch and whether your result differed from the matching pair. Credits earned for valid reports are preserved.

### Transient Finder

- Check image coordinates against Gaia and repair unreliable headers to avoid oversized catalog downloads and misaligned frames.
- Fix a coordinate mismatch that skipped some J2000 FITS images.
- Read the EGAIN camera gain keyword when estimating noise and detection thresholds.
- Pan and zoom freely while images blink. The view stays where you put it and the candidate holds still between shifted frames.
- Step through images with buttons, a slider or the arrow keys, and choose which frames to blink.
- Mark candidates with the crosshair from Asteroid / Comet Detection, or pick another shape, color and thickness.
- Find search settings, image tools and playback controls in a cleaner layout, with the open folder one click away.

### Image coordinates

- Fix a one-pixel offset when doubling a linear sky-coordinate grid and preserve positions when rotated images resize by different amounts along each axis.

### Sky Atlas

- On Windows, keep the app maximized when leaving full screen or returning to Home.

### Black Hole

- Switch between Scientific and Artistic views, save separate camera settings and compare a view with your own picture.
- Play, replay or disable the opening camera sequence.
- Reuse the star catalog so reopening the view takes less time.

### Cluster Flow

- Watch the cosmic web form from almost even matter to today in under a minute, then replay it or drag through its history.
- Turn on matter streams to see the paths gas took into the filaments and knots, live or in cosmological recordings.
- Record the same universe in full detail with 2 million dark matter particles, replay it smoothly and export it as a video.
- The same random seed now gives the same web at every level of detail. Existing recordings still open.
- Switch between Artistic and Scientific views.

### Settings

- Show examples for telescope and camera model names and explain that CAst reads pixel dimensions automatically.

## 0.1.2-beta.7

### Research Network

- Reuse verified public downloads for up to 24 hours. The cache defaults to 1 GB. Resize it, disable it or clear temporary files under Worker settings.
- The worker checks for incompatible solar image sizes during download and respects archive retry delays.
- Compatible servers can skip a busy archive and match work to available memory and temporary space within the selected campaign.
- New work opens in stages as sample batches pass scientific verification. Operators can review proposed corrections to quarantined batches.
- The worker can share short failure codes and rounded resource usage with a compatible server. These help diagnose outages and improve estimates for future batches. Local file paths, raw errors and images stay on the device.

## 0.1.2-beta.6

### Black Hole

- Add true full screen: press F11, double-click the view, or click **Full screen** to fill the monitor with the black hole. F1 brings the controls in, the idle pointer hides, and Esc returns to the window.
- Show much finer gas: twice the simulation grid, plus **Fine gas detail**, streaks that ride and shear with the orbiting gas.
- Sharpen the lensed Milky Way with fine dust lanes from CAst's high-resolution sky (**Sky detail**), and keep it crisp close to the hole.
- Draw the black hole many times faster: on an RTX 4070 Ti SUPER, a 4K view takes about 7 ms per frame with a still camera and 15 ms while it moves, instead of 80 ms. **Fast renderer** turns it off; the original renderer also takes over by itself where needed.
- Fix the glow being cut off outside the disk on the black, grid and plain star backgrounds.

### Research Network

- Fix a macOS crash in the Solar Comet & Asteroid Survey caused by attempting to load a Windows CUDA driver before falling back to CPU.
- Fix interrupted Solar Survey batches leaving behind preview images that triggered **Cleanup pending** and blocked automatic temporary-file cleanup.
- Fix a Solar Survey normalization and spacecraft-roll bug that caused **TrackingNoiseError** crashes on Solar Orbiter SoloHI roll maneuvers and muted detections on faint mean-solar-brightness (`B_sun`) cameras (NASA PUNCH, Solar Orbiter SoloHI, Parker Solar Probe WISPR, and outer GOES-19).
- Improve download resilience and stall recovery: retry failed downloads up to 5 times with fresh connections, automatically skip stalled batches (after 5 min in download or 10 min without progress) or transient network errors to a fresh batch (up to 3 consecutive skips before stopping), and deprioritize recently skipped batches and busy solar observatories on the server.

## 0.1.2-beta.5

### Sky Atlas

- Search for, track and zoom in on seven planets, nine dwarf planets and asteroids, and 25 of their moons. Positions work offline for 2020–2040. Object cards show distance, apparent size, illumination and whether a moon is in transit, in eclipse or hidden behind its planet.
- See real surface detail from spacecraft and Hubble maps, including Jupiter's cloud bands and Saturn's rings. **Inspect disk** enlarges a planet or moon and can match your telescope's orientation.
- Track five built-in comets, or add others from JPL under **Search → Comets…** for offline use. The card shows estimated brightness and the gas and dust tail directions.
- Choosing a search result now starts tracking it. Show or hide comets, planets, dwarf planets and small bodies, and planetary moons separately. The new sky data adds about 80 MB before compression.

### Transient Finder

- Find fainter changes. The search now measures every position in all usable images of the same filter and compares each image with a matched reference. Use **Reference** to reserve early images taken before an event.
- Look for new sources close to a bright galaxy center with **Fit host**, supported by **Covariance**, **Field stars** and **Scale**.
- Review each candidate in the new **Light curve** and **Difference** tabs, filter by how often it was seen, and export every measurement with **Export CSV**. A running search can be canceled.

### Binary Light Lab

- Redraw every star with convection-simulated granulation, temperature-true sunspots and limb color, a flowing corona, wide camera glare, adaptive exposure and a Milky Way sky, with new Look controls. Light curves are unchanged.

### Black Hole

- Open on a closer, tilted shot against a brighter lensed Milky Way with real stars. Bright gas now glows across the frame while the shadow stays black, and the disk runs from white-hot through gold to deep ember. The thin photon ring is now a clean line instead of dots. New controls: **Doppler contrast** and **Lens streak**.

### Research Network

- Redesign **Overview**, **Campaigns** and **Worker** with campaign artwork, progress across the network, time estimates and a live activity log.
- Read your contributions day by day in the new **My research** journal, alongside the individual reports.
- Choose **Finish after this batch** to end a session without losing work. In continuous sessions, CAst checks for new work every 30 seconds.
- Fix TESS submissions and follow-ups blocked by measurements outside the report limits. CAst keeps those values in local evidence, and resumes from saved results instead of searching the tile again.
- Retry JPL and SkyBoT lookups more patiently when the services are busy.
- Improve ZTF survey sensitivity (3.5σ threshold, 3,400 peaks per frame), enable cross-quadrant night-to-night candidate linking, and add automatic SkyBoT retry handling for desktop workers and held ZTF server batches.
- Fix ZTF follow-up recovery cutouts being held by the full-quadrant unmatched-track cap.
- Add the Variable Star O-C Analysis Engine (v2.7) and staged All-Sky O-C Survey infrastructure.
- Add the Multi-Observatory Solar Comet & Asteroid Survey (CPU or GPU) spanning SOHO LASCO C2/C3, GOES-19 CCOR-1, NASA PUNCH, STEREO-A/B SECCHI, Parker Solar Probe WISPR, and Solar Orbiter SoloHI, with blind moving-object search, starfield removal, offline planet and 3,480-entry Sungrazer/reported-comet screening, automatic cross-observatory follow-ups, and clickable coronagraph and blinking candidate previews in the Worker Activity log.

### Asteroid / Comet Detection

- Fix JPL SB_IDENT screening failing when zero known small bodies fall inside the query box ("no matching records").

### Differential Photometry

- Fix overlapping, crushed, and clipped controls when shrinking the window by wrapping toolbars cleanly, sizing the results filter button to the tab bar, and reserving space for two-line time axis labels.

### Tutorials

- Update the Binary Light Lab, Research Network and Photometry screenshots, and add a Sky Atlas lesson on watching Io cross Jupiter, with Pluto and comet examples.

## 0.1.2-beta.4

### Research Network

- Join the Binary Star Survey to search NASA TESS images for recurring eclipses on a CPU. Two members can independently check a tile. Each valid submission earns the campaign rate, including searches with no detections.
- Choose where to store temporary downloads, see maximum image sizes before joining and clean up interrupted work while keeping completed evidence.
- Fix TESS submissions blocked by extreme measurements in rejected signals and show which processing step failed.
- Include the missing Photutils aperture modules in packaged builds.

## 0.1.2-beta.3

### Windows updates

- Windows alpha installations with the built-in updater now receive the same releases as beta installations. Accept the update at startup or choose **File → Check for Updates**. The first update from alpha downloads the full package (about 1.93 GB). CAst can use smaller updates after that.
- The up-to-date message now shows the installed version without a channel label.

## 0.1.2-beta.2

### Research Network

- Fix a TESS reporting error that could prevent a whole tile from being submitted when a rejected signal had an extreme or negative aperture depth ratio. CAst keeps the raw measurements in local evidence. The server still checks every submitted signal and the inverted controls.
- Open **TESS CVZ Exoplanet Differential Photometry (Wave 1)** for CPU volunteers. Two members independently search each of 500 Sector 55 tiles. Manual review is enabled. Accepted survey runs earn 100 RC and follow-ups earn 50 RC.
- Enable follow-up searches across all eligible TESS sectors for this campaign.

## 0.1.2-beta.1 (after 0.1.1-alpha.26)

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

## 0.1.1-alpha.26

### App

- Add automatic mirror failover (Harvard CfA and IDIA) and independent archive/offline fallbacks (ESA Gaia Archive, MAST Pan-STARRS, SkyMapper DR4, NOIRLab DES, NASA SkyView, and bundled deep-sky catalogs) across all modes—including Sky Explorer, Differential Photometry, H-R Diagram, Comet Photometry, Sky Atlas, Variable Ephemeris, Transformation Calibration, and Survey Cutouts—and route SIMBAD/VizieR browser links to working mirrors during CDS Strasbourg outages.

### Differential Photometry

- Upgrade **Discover** to Discover V3 with adaptive sky-noise and saturation ADU groups (**Ideal observations**, **Possible**, and **Extreme end**) with live best-magnitude-range calibration and optional automatic Gaia depth extension, positional 3″ exclusion of known variables and exoplanet hosts, blend-free quiet comparison ensembles with 3-step Huber-IRLS weighting and a 25% weight cap, universal flare-safe single-frame cosmic-ray masking, baseline-floored empirical per-frame cloud/quality weighting (safe across multi-night Moon-sky jumps), self-gated coherent SysRem PDC-MAP detrending, 2D spatial Pont red-noise scaling, contiguity-aware PSF-concentration artifact vetting (fixing rigid WCS centroid-offset false blend flags, SNR=5 zero-point steps, and Extreme-End SNR censoring), and multi-scale binned chi-squared, fine-grid multi-harmonic Lomb-Scargle, gap-aware Stetson L, Irregular Autoregressive (IAR) persistence, and single-eclipse dip matched-filter variability scoring.
- Fix embedded WCS checks falsely rejecting dense wide-field star clusters (such as M 35) and stalling on hundreds of failed fallback re-solves, so valid wide-field sequences read their WCS immediately and fallback Gaia recovery works reliably on wide fields without repeated retries.
- Improve exposure-midpoint timing, heliocentric (HJD) light-travel-time correction for Variable Ephemeris and phase-folded light curves, explicit O–C epoch-convention guards (`HJD`, `JD UTC`, `BJD TDB`), and Science Export Schema v4 (adding exposure start/midpoint UTC & JD UTC timestamps, ensemble diagnostics, flags, and fixing instrumental magnitude error export).
- Improve aperture photometry uncertainty with deterministic bootstrapped sky errors, exact subpixel aperture weights, FITS `BPM` bad-pixel mask support, and new Settings controls for optional isolated light-curve excursion rejection and minimum retained sky pixels.

### Asteroid / Comet

- Add the **v2** PSF-matched residual detector and Faint Source Preset (**Use v2 at 2.8 sigma and 4.5 px**) with multi-baseline linking and topocentric SkyBoT screening, fix SkyBoT topocentric queries to send `-observer` instead of silently falling back to geocentric code 500, and fix Trajectory/3D button state and default label display for selected candidates and lone detections.

### Sky Atlas

- Add an image credit/copyright section with clickable links at the bottom of the selected-object card (crediting Kay Ogetay for existing photographic deep-sky images and DESI Legacy Imaging Surveys / CC BY 4.0 for survey galaxies), and add a bundled 150-galaxy DESI Legacy Imaging Surveys DR10 NGC image catalog (including all DECam Messier galaxies and key interacting pairs/companions) with tuned additive blending, WCS registration, and zoomed-in visibility for fainter galaxies.
- Fix the visual seam and below-horizon star dimming when the Horizon is hidden by applying uniform full-sphere skyglow and disabling horizon-only extinction across GPU and CPU render paths whenever ground/horizon display is off.
- Add an **Objects** filter panel to the right-side toolbar with custom astronomical icons, tri-state category checkboxes, one-click **Only** isolation, **Imaged only** filtering, and **Hide unverified** control to filter sky markers and labels across all object groups and subtypes—including Galaxies (Spiral, Elliptical, Lenticular, Irregular, Other), Nebulae (Emission, Reflection, Dark, Planetary, Supernova Remnant, Diffuse/Other), Star Clusters (Open, Globular, Cluster + Nebula, Asterism & Star Cloud), Stars, Solar System, and Other / Unclassified—backed by an offline SIMBAD and NASA/IPAC NED classification lookup that resolves coded NGC and IC entries into readable types across markers, object cards, and **Search** (which also inherits active Objects/Imaged-only filters with empty-query browsing and `Photo` badges).
- Add a **Tonight's Best Targets** planner (`Tonight`) to the Sky Atlas right-side toolbar that scores and ranks observable deep-sky objects for the current site, date, Bortle class, Moon phase/separation, and camera FOV, complete with inline overnight altitude sparklines, category/Photo/FOV-fit filters, and one-click **Go to** or **Go & Frame FOV** slewing.

## 0.1.1-alpha.25

### Differential Photometry

- Add **Automatic pair selection** in Settings (when using 2 comparison stars) to rank comparison pairs by **Lowest pair scatter** or **Closest to field transparency** using the first half of each night and filter, falling back to catalog selection on short runs.

### Sky Atlas

- Improve 4K, windowed, full-screen, playback, and deep-zoom performance across GPU-accelerated grids, constellations, atmosphere, stars, labels, and Milky Way rendering.
- Simplify Milky Way background options to **Diffuse Milky Way** (default) and **High Detail Milky Way (32k)**, and fix full-screen Appearance/Settings popups and dropdown menus disappearing or failing to open on Windows.
- Add **Ctrl+F** (**⌘F** on macOS) to open search, add an **AstroBin** area search button beside **HASH** in the object card (using the target's coordinates and current FOV), double maximum zoom depth (down to 1° for deep sky and 0.12° for the Moon and Sun), and keep deep-sky labels anchored while panning.
- Add a hover-collapsible right-side toolbar with live **Track** status/toggle (synced with **Space** and smooth camera slewing), a smoothly rotatable **FOV calculator** framing overlay with sensor presets, and local **Screenshot** export (full screen or clean sky field only).
- Add registered photographic deep-sky imagery for M8/M20 (Lagoon & Trifid), M21, M31/M32/M110 (Andromeda), M33 (Triangulum), M42/M43 (Orion), and the Horsehead/Flame Nebula region.

## 0.1.1-alpha.24

### Sky Atlas

- Sky Atlas opens full screen. Search results fit the number of matches and show the object symbol, catalog designation, and type.
- Browse NGC objects offline and search HASH planetary nebulae online by name, HASH number, or PN G designation. New settings default to magnitude 12, with optional Gaia star downloads through G magnitude 18.
- Galaxies, nebulae, and clusters have distinct symbols. Named deep-sky objects appear yellow by default. Customize marker colors under **Appearance → Colors**.
- Wide views show fewer catalog labels. Deep-sky labels keep their position relative to their object while panning and after release. Labels prefer common names, then Messier, NGC, and IC designations. Stars with Bayer designations use Greek letters.
- Corrected the M21 and M33 marker positions and improved label placement in crowded fields, including the Triangulum Galaxy at 60°.
- Updated star-field loading, zoom rendering, and label texture uploads to reduce stalls during navigation.

## 0.1.1-alpha.23

### Exoplanet transits

- Select a known planet or its measured host in **Source Results** to compare your photometry with the predicted transit. Switch between UTC and orbital phase, inspect the residuals, and see the measured depth and timing offset when the observations support a fit.
- Transits use the bundled ExoClock catalog and can use NASA Exoplanet Archive predictions with a documented timing standard and orbital parameters. When a run provides too little evidence for a fit, the plot shows the prediction and explains why.
- Open the transit report folder for both plot views as PNGs, a PDF report, per-exposure measurements as CSV, and the fit data as JSON.

### Observing plans

- Open **Ephemeris → Exoplanet transits** to find events visible from your site over one, three, or seven nights. Compare local times, full or partial coverage, expected light loss, and ExoClock’s suggested telescope diameter. Choose **Open in Sky Atlas** to center the selected transit host.
- Variable-star searches now show coordinates and can open the selected star directly in Sky Atlas.

### Differential photometry

- Switch between **Variable Star** and **Exoplanet** for the selected target. Automatic comparison-star selection and **Scan Comps** now default to two comparison stars. AAVSO Extended exports record Julian dates to six decimal places.
- Reopening saved results prepares the light curves and measurement tables in the background and shows progress while they load.
- The differential photometry guide now walks through transit fitting and planning. The project’s [photometry reference guide](docs/photometry-references/README.md) includes observing guidance, publisher references, and worked checks for reproducing measurements.

### Sky Atlas

- Fresh installs retry Hipparcos and Tycho-2 downloads through a second VizieR server when the first fails. If Hipparcos cannot be loaded and no scientific stars are available, the app reports the failure.

## 0.1.1-alpha.22

### Sky Atlas

- Explore a diffuse Milky Way above a continuous meadow horizon. Sunlight and moonlight change the sky, terrain, and visibility of faint stars. The atmosphere controls include a Bortle scale and an observed Sun with a spotless fallback.
- Faint stars load during zoom and show a hover ring. Select a target and press **Space** to center and track it, then pan to release it. Its info card shows altitude through the night and when it reaches its highest point.
- Step through observing dates, run time forward or backward, read labeled sky grids, and choose an observing site on a dark map with offline coverage for saved areas.

## 0.1.1-alpha.21

### Differential photometry

- Choose **Select Targets** below **Analyze Best**, then click **Generate**. Once one image has a sky solution, CAst lists the catalog variables inside that image. Select one or more stars across searches and click **Process Selected** to measure them across the sequence.
- The differential photometry tutorial shows where to find the new option and how to measure a particular star.

### App

- The in-app notification and About dialog now open the current [Citizen Astronomy Discord invitation](https://discord.gg/w2XThVpXx6).

## 0.1.1-alpha.20

### Differential photometry

- Gaia DR3 and VSX lookups can continue through the Harvard and IDIA VizieR mirrors when the primary service is unavailable. Subsequent queries reuse the working mirror, and the work log names the server that answered.
- When a target has no Standard Magnitude values, the light curve shows Differential Magnitude, or Flux (counts) if differential magnitudes are also unavailable. The plot labels the displayed quantity and explains the switch. This works in Overview and individual filter views with previously saved measurements.
- Prepare OSC / Bayer extracts photometry channels from supported Bayer FITS and camera RAW data with calibration, variance, saturation and exposure timing carried into the measurements.
- Automatic comparison-star selection accounts for passband, brightness, precision and saturation. Standard magnitudes require catalog measurements in the observed band.

### Comet and asteroid photometry

- Measure comet coma brightness with adjustable apertures, inspect growth curves and comparison-star residuals, measure the tail, and save or export the observation.
- Measure asteroid brightness on each exposure along the predicted path, inspect its light curve and quality flags, and save the session or export measurements as CSV.

### Tutorials and example reports

- Eleven illustrated tutorials cover photometry, moving objects, sky exploration and simulation modes. The 3I/ATLAS example includes a worked measurement guide, comparison data, and a report in PDF and Word formats.

## 0.1.1-alpha.19

### Binary Light Lab

- Add six detached-binary examples and 16 Library models for Roche and contact binaries, pulsators, spots, dwarf-nova outbursts, novae, and flares. Record a live flux or magnitude curve with band, exposure, third light, and noise, then save the system or export the model curve and the observations. Glow and star colors change only the picture.

### Aurora & Magnetosphere Lab

- Add an orbitable Earth and magnetosphere with quiet solar wind and northward and southward CME presets on one scrubbable timeline. It shows proton dynamic pressure, a Shue magnetopause, a Jelínek bow shock, delayed near-Earth wind, and schematic closed, open, and interplanetary field lines. Auroral precipitation is not drawn.

### App

- About links to the Discord.

### HR Diagram

- The Filter window gives each limit an On/Off switch. A section stays closed and does not remove stars until that switch is On.
- Stellar-class filters now prefer published SIMBAD spectral types, retrieved in a cached bulk field query. Spectral and luminosity-class filtering are independent; color-based estimates require an explicit fallback option. Info cards and HR exports preserve classification provenance. This fixes known B stars disappearing because of color estimates or missing luminosity-guide classifications.

### Differential Photometry

- Comparison stars and the check star have separate Show references and Show check switches on the light curve. A check star is measured like the target, left out of the comparison ensemble, and marked on the image with a blue circle and square, distinct from the gold comparison circles.
- Add Photometric Transformation in the workflow and under Settings. It fits a B/V instrument profile from standard-field images, including extracted RGB channels, or from a measurements CSV, then applies that profile the next time you generate. The light curve can show Transformed Magnitude (B/V) separately from Standard Magnitude. Profiles can be saved, imported, and exported, including TG/TA coefficients. AAVSO export sets TRANS from the applied result; the old transformed checkbox does not mark data as transformed.
- Calculate Periods starts off. Turn it on when you want a period inferred from these observations.
- Measurements & residuals has a Minimum SNR control that updates which standards are excluded without measuring again. The Reason column groups rows by exclusion category.
- Select, beside Filter, boxes light-curve points. Remove hides them from the light curve and extended report without deleting files. Mark files prefixes those names with (marked). Reset restores the curve.
- A camera or telescope header that disagrees with the calibration setup is a warning. The images stay loaded and the setup values are kept, because image metadata can be wrong.
- Standard-field images wider than one degree are cropped around the field, such as M67, and aligned when the frames do not already match.
- If AAVSO's chart service times out during calibration, the message says the service did not respond. A recognized field such as M67 is not described as missing.

## 0.1.1-alpha.18

### Announcement

- CAst has a Discord server. Join to follow updates and talk about the app: https://discord.gg/w2XThVpXx6

### Black Hole

- Add a Simulations section on the mode picker with Black Hole mode: the full PhysicsEngine black hole lab (Kerr and Schwarzschild light, evolving GPU/CPU gas disk, every lab setting, flaring hot-particle glints with amount, brightness, size, variety, duration and whiteness controls, PNG export, and movie export with camera paths) with CAst's Milky Way as the lensed background, adjustable in brightness, contrast, saturation, black level and warmth, plus an optional lensed star overlay with random stars or real Hipparcos catalog stars at their true positions and colors.

### Galaxy Merger

- Add Galaxy Merger mode under Simulations: the full PhysicsEngine galaxy merger lab (two disk galaxies with halos, bulges, cold and hot gas, and star formation integrated as an N-body run, with every lab parameter, resolution presets, run/stop/continue, playback, optical, volume, and particle pictures, camera compositions, optical looks, recordings, and PNG/MP4 export), plus an optional CAst Milky Way and star background (random or real Hipparcos catalog stars) that also appears in saved frames and exports.

### Cluster Flow

- Add Cluster Flow mode under Simulations: the full PhysicsEngine Cosmic Flow lab (gas filaments in a galaxy cluster with dark halos, cooling and black-hole outbursts, or an expanding cosmological volume with live dark matter, with every lab setting, accuracy presets, camera motion and volume exploration, density/speed/temperature/compression views, `.cflow` bake and replay, and PNG/MP4 export); the live simulation pauses while you are in another mode.

## 0.1.1-alpha.17

### Differential Photometry

- Label comparison stars with AAVSO AUID (UID) when they match the VSP sequence, or with an APASS designation otherwise, instead of long Gaia source numbers.
- Ephemeris Light Curve pulls the latest 30 days of AAVSO data and draws a smooth curve you can zoom and drag, with upcoming cycles by epoch and the current epoch marked.

### HR Diagram

- Add a Filter button between Advanced and Only Group for color/temperature, distance, luminosity, and stellar class. Stars missing the selected measurement are left out, and the Work Log lists the ranges and what was removed.

### Sky Explorer

- Starless frames can still be explored from an existing WCS: a same-size FITS beside a PNG, JPEG, or TIFF is used automatically, and Explore or Mag Limit asks before plate-solving when the image has almost no stars.
- Read PixInsight 1.9 XISF plate solutions stored as AstrometricSolution properties, so a solved starless frame is used directly instead of being sent to Gaia or astrometry.net.
- Estimate magnitude limit queries Pan-STARRS (north) or DES DR1 (south, SkyMapper fallback) for stars fainter than Gaia’s ~21 mag cutoff, and the Work Log states it when a catalog cannot reach the requested final magnitude.
- Scientific and Advanced galaxy searches mark faint background galaxies from DES (south) or Pan-STARRS (north), not only the few brightest SIMBAD/HyperLEDA names.
- Create collage includes those faint survey galaxies (30″ default crop when size is missing), and double-click opens NED for the galaxies or the matching VizieR catalog for survey stars.
- Explore and Mag Limit faint-star search change to a clickable **Terminate** button as soon as the query starts, including while the catalog thread is still starting.
- A drawn ROI shows its plate-solved field of view at the top-left corner, with a Sky Explorer Visuals option to hide that label.
- Mag Limit faint-star search uses the drawn ROI, so a small rectangle is queried on its own instead of as the whole frame.
- Estimate Magnitude Limit separates Magnitude ladder and Automatic limit, with shared bright/faint/step controls, a live summary, and a ladder option to mark only sources detected in the image.

### Observation Deck

- Right-click images or folders in the Library tree to **Exclude from Statistics** (for example duplicate copies) or **Include in Statistics** again; excluded files stay listed but dimmed, the choice survives rescans, and the files themselves are not changed.

### App

- Add an AI Assistant (Tools > AI Assistant) that uses your own OpenAI-compatible, Claude, or Gemini API key (saved in the system credential store) to answer how-to questions from the CAst guides, read folders, headers, and WCS to report which images show objects such as globular clusters, switch modes, and build an Observation Deck while finding exact and same-exposure duplicate images to leave out, each action after you approve. It never changes, moves, or deletes your files, and it sends no image pixels.
- Redesign the mode picker into Detect & Measure and Explore, Visualize & Process rows that fill the window, with each mode's title and description under its preview image.

## 0.1.1-alpha.16

### Sky Atlas

- Slide the bottom menu in and out smoothly on hover instead of snapping into place.
- Add **Treat black as alpha** in Custom Sky Map so black and near-black pixels become transparent and the overlay blends into the sky.
- Restore continuous sky motion while time is running; stars and objects slide between sidereal updates instead of jumping.
- Accelerate stars with reliable GPU instancing and shader-side projection, restore Stellarium-like density with smoother cores and seamlessly fading radial halos, keep decluttered labels stable while dragging, make every visible catalog star identifiable with cursor-local picking, remove spikes and obsolete controls, retain bounded handling for huge catalogs, and report compatibility mode explicitly.
- Fix startup showing the Hipparcos loading screen when the last mode was Sky Atlas; the mode picker opens without loading Sky Atlas until that mode is selected.
- Add Barnard, Sharpless, RCW, and HASH PN catalogs in Sky Atlas Settings so you can plot known nebulae and check whether a target is already catalogued; HASH PN labels use usual names such as StDr-1.
- Selecting an object shows SIMBAD, ADS, and VizieR literature links, plus HASH for HASH PN objects.
- Search opens a centered window that scans every catalog, including hidden ones, and lists matches from most relevant to least with the object type first; the highlighted match stays readable on the dark panel, typing stays smooth, and the status line shows Searching… while catalogs are scanned.
- Draw object names, constellation names, and deep-sky circles on the GPU so zoomed-in HASH PN fields stay smooth and readable; dense catalogs still wait for a closer zoom and keep a cap on how many names appear.
- Fix the Sky Atlas footer so location, FOV, RA/Dec, and Alt/Az stay readable after GPU overlays.
- Restore the previous Milky Way background and remove the starless Gaia glow, with Low/Medium/High still mapping to 4k / 8k / 32k.
- Open on a 60° Orion field showing stars to magnitude 5, then fade in fainter catalog stars gradually as you zoom; all-sky views keep stars small, and already-visible stars brighten so magnitude steps stay even. Opening uses the existing Milky Way preview instead of stitching a 16k atlas or uploading 32k GPU tiles, and does not reload the deep Hipparcos/Gaia catalogs, so the atlas appears immediately.
- Star-catalog downloads run in the background with a cancellable progress bar that appears immediately; the current sky stays interactive and only refreshes when the catalog is ready. Gaia DR3 streams as one catalog file instead of hanging on hundreds of TAP cells. A finished download now keeps the new magnitude after restart; quitting mid-download still restores the last working limit.
- Smooth mouse-wheel zoom so the field of view glides continuously instead of jumping a step at a time.

### Differential Photometry

- Target Field Animation: set the light-curve plot label size so title, axis labels, and ticks stay readable in the exported GIF or MP4.

### Sky Explorer

- Add a **Goto** group between Display and Center Object: enter RA and Dec, then center the loaded survey on those coordinates.
- Add an **ROI** tool next to Text: click for an accent outline, drag a dashed green rectangle so Explore searches only that region, and click again to clear it. Shift+left-drag still works. ROI help rotates in the bottom status-bar tips, not as a hover popup on the image.
- Replace the native color dialog on Stroke, Fill, and Text with a themed picker; Fill includes a no-fill swatch so shapes can keep a visible stroke without a fill.
- Fix circle and ellipse drawing stuttering when catalog markers are on the image.
- Split Export into **Image...** (uploaded image plus annotations) and **Survey...** (survey plus annotations); Animation is unchanged.
- Fix Estimate magnitude limit markers: empty highlighted rings with a soft shade and no center dot, so the faintest stars stay visible.
- Fix Find actual magnitude limit on JPEG/PNG: reuse an existing Sky Explorer or ladder WCS, and load recovered SIP solves as 2D so the estimate does not crash.
- Improve Estimate magnitude limit: share start/increment/final magnitude for both modes, mark the faintest N stars, scale labels by magnitude, and center plus highlight a star selected in the results list.
- Show full Estimate magnitude limit star names on markers and in the results list instead of shortening them with “...”.

### HR Diagram

- Fix JPEG and PNG uploads crashing while matching stars to Gaia; recovered plate-solve WCS is used so the educational HR features work on those images.

## 0.1.1-alpha.15

### Differential Photometry

- Automatic, Discover, and Scan Comps comparison stars are chosen per target by closest Gaia magnitude (then sky distance), so bright and faint targets no longer share one mid-range pool.
- Fix Overview showing more comparison stars than Source Results after Generate when per-frame ensembles differ; Overview now follows the same sticky comparison set.
- Restyle Scan Comps to match the Generate workflow: themed cards, step badges, denser Limits layout, Favourites Select All with a green ready badge, clickable pipeline steps, list starring, Overview-with-comps preview, and parallel combination light curves in a wider Combinations page.
- Fix Scan Comps Apply freezing the UI while combination workers shut down, and keep target switching responsive by caching catalog/comparison lookups and skipping a full measurement rescan on every Source Results click.
- Speed WCS recovery on wide fields: stop the losing Gaia/astrometry race for real, keep racing Gaia inside one cheap cone, and reuse one solve across same-night frames with similar pointing.
- Fold locks phase 0 to the VSX/literature period and epoch when those exist (so later nights can shift); without a literature period it still uses the calculated period and Anchor control, and the Work Log records which clock was used. AAVSO export stays a time-series JD file, not the folded view.
- Alpha testing: add an experimental O–C workstation next to Fold. Mark every local max/min in a session (or click one peak/trough) into a persistable log, plot an interactive themed O–C diagram once T₀ and P are set (prefilled from literature when available), show the extrema log full-width with all columns, include other loaded nights, import CAst/AAVSO/historic files, and pull live AID photometry by star name (auto-filled from an automatic scan, editable for manual photometry). Pull AAVSO remembers the last query for this app session, returns to the form if you decline a full-history download, and writes every filter step to the Work Log when nothing remains. AAVSO export stays a time-series JD file. Please try this and report issues.
- Saturation Filter skips only saturated frames, not the whole target; when the setting is off those frames stay on the light curve with a distinct orange × marker.

## 0.1.1-alpha.14

### Differential Photometry

- Restore wide-field variable-star light curves (for example W UMa): catalogs use the actual image, not the 0.35° WCS sample cone; Gaia is tiled when the field is wider than one VizieR query. Clearing a folder cache also deletes leftover capped catalogs, and filename/OBJECT names still keep the target.

## 0.1.1-alpha.13

### Asteroid / Comet

- Fix asteroid/comet detection failing on valid SkyBoT results: namespaced IMCCE VOTables are parsed as XML, and a missing Astropy coordinate-frame file no longer makes the packaged app treat that XML as JSON.

### App

- Recover missing WCS by running astrometry.net and local Gaia matching together and using the first success.

## 0.1.1-alpha.12

### Differential Photometry

- Date/Time light-curve x-axis is labeled Observation Time (UTC).
- Target Field Animation uses a large live 16:9 preview with Combined / Star Field / Light Curve inspection, a compact right-hand inspector, a readable panel-split slider, and a footer with the output summary plus Export Animation. Resizing the window keeps the preview aspect ratio, and the light-curve preview no longer flashes at the top-left when settings change.

### Sky Explorer

- Image and Survey replace Open and Comparison: they sit together with accent styling, first click loads a file or survey, and later clicks can replace it or add a comparison. Survey list now includes DSS2, PanSTARRS, SDSS, 2MASS, WISE, GALEX, SHS, IPHAS, and NSNS DR0.2.
- Shift+left-drag draws an Explore ROI so catalog queries stay inside that rectangle; right-click the ROI to remove it.
- Explore becomes Terminate while a catalog query is running so you can abort it; the button returns to Explore or Update when the query finishes.

### Asteroid / Comet

- Fix SkyBoT “unreadable response” failures: retry truncated HTTP 200 VOTables, and show parse error, QUERY_STATUS, and body preview in the Work Log and error dialog.

## 0.1.1-alpha.11

### Differential Photometry

- Add a compact frame dropdown between Display and Center so you can switch images without losing overlays; Auto Stretch keeps the original STF, the Info panel updates to that frame, and a loading popup appears while the next image is prepared.
- Add Blink between the frame selector and Center to flip through processed frames of the current series; Center Object is now labeled Center.
- Add Ephemeris to the left of Scan Comps: look up a variable by name (no image required), pull VSX period/epoch, and show upcoming maxima or minima in the Settings timezone; row color follows a day-to-night gradient, Tonight's Schedule is visible on open with the Moon in white (star curve appears after search), hovering the chart shows time plus Moon and target altitudes, Min/Max points are labeled on the curve, eclipsing stars (EA types such as Algol) show a VSX eclipse window that peaks at mid-eclipse and fades toward contact, the altitude axis stays 0–90°, events from the past two days stay in the list and on tonight's plot, and stars count as up from 5° (changeable in Settings → Setup).
- WCS sanity now uses an adaptive central probe (a fraction of the field, expanding only if needed), quality-selected unsaturated detections, and pixel/FWHM match limits so the check is independent of camera scale; photometry still queries a small Gaia/VSX cone instead of tiling the whole field.
- Target Field Animation: keep crop-then-align by default, with a slower align-then-crop option; set loop duration and output scale, and save GIF or MP4. MP4 can repeat the sequence a chosen number of times (total length is loops × loop duration). Optionally draw a target marker (None, or the Asteroid/Comet styles including Pointer) with length, thickness, and color, and a live preview to the left of the export options. The export window shows a theme-aware pipeline with a progress bar per step and green completion text. Aligning and cropping run in the background without holding every full camera frame in memory.

### Observation Deck

- Add one or more master imaging folders (each add refreshes library stats), rescan to update the saved library. Observation Deck stays closed until that mode is selected, then restores the saved library in the background without scanning folders.
- Observation History is a spiral orbit (one turn per year): the center shows archive length and hover details, month hover follows the calendar angle, night color is integration per night, the outer ring is a smooth observing-pattern halo, and a year calendar opens from a year label or double-click.
- Archive dashboard: compact header KPIs with Library, Observation History, and Filter Usage aligned; Filter Usage uses a large donut beside a compact right-side legend when the panel is wide, and Targets takes the remaining height; filter colors follow the active theme.

### Asteroid / Comet

- Add Pointer marker style: two lines from the top and left that stop short of the object so the target sits in empty space.

## 0.1.1-alpha.10

### Differential Photometry

- Export → Target Field Animation: crop and align the selected target, correct clouds and transparency changes from the local stars visible in the crop, apply a shared stretch, and export the field beside its light curve.

### HR Diagram

- Cap the Gaia/VizieR field query (G ≤ 18) and tile wide crowded fields so VizieR no longer crashes with a raw parse error or returns only a truncated slice; Gaia magnitude, row cap, and tiling are adjustable in Settings → HR Diagram.

### Asteroid / Comet

- Before long WCS recovery, compare mount/header pointing with embedded WCS, log the choice, prefer astrometry.net when a key is set or the two disagree, and keep Gaia tiling from using broken stub WCS.

### App

- Settings: keep Save/Cancel visible by capping the dialog to about 90% of the screen and scrolling tall tabs.
- Local Gaia WCS recovery: cap catalog rows and retry dense-field VizieR failures with brighter magnitude cuts, then a smaller search radius; demote saturated/near-ceiling peaks and spatially thin match stars so local solves work without an API key.
- Settings → General: Astrometry Timeout (seconds) next to the API key; default remains 300s.

## 0.1.1-alpha.9

### Differential Photometry

- Folder WCS sanity: detection→Gaia scoring with skip-brightest, coherent-shift subtraction, and soft-accept for stable moderate matches; all tunables are in Settings → Advanced so good embedded WCS (e.g. W UMa) is accepted while bad CRVAL/CCVALS cases still repair or re-solve.
- Scan Comps replaces Find Better Fit: build a mag/color/distance candidate pool, favourite comps, browse combination light curves, and apply a chosen set to refresh the differential curve and sticky Source Results comps (favourite checkboxes now stick correctly).

### Sky Explorer

- Restore Display stretch **None** and apply it automatically for already-stretched uploads (e.g. 8-bit TIFF/JPEG finals) instead of re-running STF.
- Fix Explore SIMBAD queries for modern astroquery (use `ra`/`dec` instead of legacy `ra(d)`/`dec(d)` that now raise).
- Object-type stroke, fill, and text colors stay independent when edited; Advanced/Scientific pickers now open on the displayed color. Default category hues were retuned (nebulae amber/gold so they contrast with H-alpha).
- Auto/Manual is a mode switch (fixed width, same as Export): Manual keeps catalog overlays, lets you add marks, and right-click Delete removes unwanted automatic annotations from the image or Source Results. After drawing a mark, property edits update that last mark until you switch tools; selecting a mark again applies further edits to it. Text annotations include opacity.
- Settings → Visuals: set a default label font, style (Regular/Bold/Italic/Bold Italic), and size for all object-type categories; per-type Text edits still override.
- Object-type stroke, fill, and text edits update the image overlay immediately (no unselect/reselect).
- Catalog object-type mode: pick NGC, IC, LDN, VdB, LBN, Messier, Barnard, Sharpless, or HASH PN and show only those objects, labeled with catalog names, in a light white–yellow–orange palette. HASH PN uses usual names (not HASH numbers). Cluster members and paper IDs such as `IC 5146 1` or `[RAB2011] IC1` are not treated as Index Catalogue objects.
- Settings → Visuals: Stroke Outline color and width for the dark halo around marker strokes; set width to 0 to turn it off.
- Export Image saves the annotated field at the original image resolution (not a window screenshot), with label and stroke sizes matched to the on-screen view; JPEG uses high quality.

### App

- Settings: move WCS sanity, shared workers, and Increase SNR from General into a new Advanced tab so the dialog fits on screen.
- Saving Settings applies the changes and stays in the current mode instead of returning to the Mode Selection window.
- Open camera RAW (DNG, CR2/CR3, NEF, ARW, ORF, RW2, RAF, PEF, and related LibRaw types) anywhere JPEG is already accepted. Differential Photometry also accepts RAW after a color-camera caution, decoding linear RGB into one synthetic luminance plane; JPG and PNG remain excluded.
- Unsigned macOS alpha: pack a Drive-ready build kit on Windows (`packaging/pack_macos_build_kit.ps1`), build `Citizen Astronomy.app` on a Mac (`packaging/build_macos_unsigned.sh`); bundle Astropy/NumPy/photutils/PyVO metadata and use an early runtime fallback for missing optional Astropy/PyVO data files at startup (resolve local SIMBAD criteria JSON; do not stub it empty); first launch via right-click → Open; no Velopack in-app updates on Mac yet.
- Update Available window is wider and shows a scrollable What's new list so longer release notes stay readable.

## 0.1.1-alpha.8

### Differential Photometry

- Folder WCS method: pick from the first frame with a central Gaia mag-bin check, then apply to every frame (embedded WCS, CCVALS repair, or re-solve).
- Standard Magnitude Y-axis (default): band-matched VSP → APASS → Gaia G; Calibrated Magnitude stays Gaia G.
- Manual Apply: refreshes aperture RA/Dec with the repaired/solved WCS and sky-matches comps for scientific Standard Magnitude.
- Overview filter: target + comps + check across filters; right-click Icon/Color; Animation reveals all series.
- After Generate/Apply: Overview + Standard Magnitude defaults; light curve follows the selected Source Results row; Apply keeps results visible and skips a Gaia WCS re-probe.
- Aperture Editor: starts empty (independent of automatic results); double-click target, Shift-click comp, Ctrl-click check; place/drag no longer jumps.
- Clear Cache for This Folder also resets saved apertures; File → Clear All Cache… hard-clears cached data (keeps settings).

### Sky Explorer

- Survey Stretch updates live (STF / STF Bright; default STF).
- Curves edit the stretched survey view; Feather soft-blends tile seams (default 55%).

### Asteroid / Comet

- Show RA/Dec (default on) and Show Grid with independent density controls.
- Blink and Export sit beside Hide Info.
- Zoom-out is limited to fit-to-image again.

### Display

- Curves: smooth tone curve from histogram control points (not sharp linear segments).
- Curves edit the already-stretched preview; display only—overlays and measurements unchanged.

### App

- Updates: distinct download vs rebuild phases, rebuild warning, and a busy progress bar so the dialog does not look stuck.
- Contributing: acknowledge Emre Can Alagöz, Julien de Winter, and Enrique Boeneker for support, review, and scientific guidance.

## 0.1.1-alpha.7

- HR Diagram Display: Show RA/Dec (default on) and Show Grid with independent RA/Dec density controls; these do not affect Sky Explorer or Differential Photometry.
- HR Diagram: double-click a star on the Source Image to select it on the plot and results table (works even before any plot selection, without interfering with pan or Shift+drag ROI).
- HR Diagram: the prerequisites reminder can be dismissed with Don't show again for this version; the choice is saved and resets automatically after each app update.
- Trajectory View Save: GIF/MP4 exports can use cinematic camera motion presets (Fixed, Slow orbit, Object chase) that keep your current zoom and start from the current view, and Meteor Stream debris keeps drifting in the export when Animate debris is on.
- Asteroid/Comet: with Target Marker off, no markers are drawn; Show Labels names only the selected object using the Marker Appearance Label color (default white).
- Settings: remove the Photometry Mode Auto/Manual submenu from the Settings menu (mode switching behavior is unchanged).
- Asteroid/Comet: image, blink, and trail export dialogs default to filenames that include the selected object name (for example `(511) Davida_blink.mp4` or `2015 CU58_trail.gif`).
- Settings → Sky Explorer: split the long options list into General and Visuals tabs so color/appearance controls stay on Visuals.
- Sky Explorer: add a Ruler annotation tool that measures distance between two points in pixels, or in arcsec/arcmin/degrees (auto-scaled) when WCS is available, with the value shown under the line.
- Sky Explorer: Open starts from an upload or a survey field (Settings RA/Dec/FOV/pixels, default Trifid); survey-as-primary uses independent per-tile loading (center preview→center refine before neighbors, then neighbor preview→detail, viewport-prioritized, non-blocking workers, per-tile STF that does not change when neighbors load, loaded tiles kept, no-data shown as hatch not black), Comparison on a survey primary uses the same center-first tiled wipe across the full mosaic (upload-image Comparison still uses the viewport overlay wipe), and Explore catalogs the full mosaic with annotations that are not clipped at tile edges.
- Sky Explorer: survey image downloads are kept only for the current session and are deleted when the app closes (and cleared again on the next startup if a previous exit left leftovers).
- About and README credits: point more info to the GitHub project, credit Ogetay and Ege Palaz with updated links, and mark the build as Alpha build only.

## 0.1.1-alpha.6

- Differential Photometry: folder scans ignore JPG/PNG files and tell you how many of each type were excluded as unsuitable.
- Deep Stack: presets save overlay and measurement geometry as relative canvas fractions (crop as source-image fractions), so shared presets keep the same look across different image sizes and crop ratios.
- Deep Stack: plot Moon Illumination (%) and Moonlight Impact (relative score with Low/Moderate/High/Severe) per frame from DATE-OBS, observing site, and target WCS via the Krisciunas–Schaefer model; informational only—stack weights still use measured background and noise.
- Differential Photometry: workflow Close becomes Terminate while running and decisively stops the job—the top progress bar halts, the Work Log records the termination, and stale progress from the cancelled run is ignored; quitting the app force-stops leftover background workers.
- Sky Explorer: query HASH planetary nebulae live from VizieR V/163, with status, size, morphology, and spectrum flags in the inspector (CDS catalogue access only; no HASH website scraping or redistributed dump).
- Sky Explorer: Explore queries only the selected object types, and selecting additional types after Explore turns the button into Update so only the newly selected types are fetched.
- Sky Explorer: Mag Limit and Collage move to a Tools menu; Estimate magnitude limit opens a dialog for ladder marking or automatic SNR-based limit finding, with bin size, stars/bin, and mark-only-faintest options.
- Mode switching clears the previous mode's loaded work by default to free memory; enable Keep mode memory when switching in Settings → General to preserve it.
- Themes: add Crimson and Blood Moon, two red/black dark presets available from Settings → Theme.
- Trajectory View: Meteor Stream overlay for known shower parents with numeric density, trail thickness, soft comet-colored line Glow (bright on-path, fades outward), even path-length debris, and playback-synced drift (1× = gentle default pace).
- Asteroid/Comet: remove center circle/dot markers and the Show Markers toggle; Target Marker shows one selected-object style (square aim default, circle, corner brackets, or open crosshair).

## 0.1.1-alpha.5

- Trajectory View starfield and zoom: background stars stay far outside the scene as a true backdrop, and wheel zoom is clamped with a higher zoom-out limit for distant orbits like Pluto.
- Trajectory View Save: Save button next to Lookup exports stills (PNG/JPG) or animations (GIF/MP4), optionally including the info panel beside the 3D view, with duration/frame/size estimates before export.
- Trajectory View Sky Track: a trajectory-centered azimuthal map initially fits all visible colored tracks, while zooming out reveals the complete sky, bright-star labels, and constellation figures. Adaptive Hermite trajectory sampling keeps live playback markers on curved and retrograde paths, with observation markers and click-to-seek synchronized across objects.
- Trajectory View info panels: the four charts default to top-down, Sky Track, magnitude, then distance; each can be resized independently, and Settings lets you reorder them or reset the layout. Data is optional (add/remove from Settings). Sky Track no longer uses a tab bar, drops stacked frame labels, and fits its field to the panel aspect so wide layouts are not mostly empty.
- Trajectory View Sky Track settings: gear menu options for Bayer designation labels (a Ori, z Oph, …), star density, angular draw radius, constellation figures, Fit Trajectory, and Entire Sky.
- Trajectory View opens promptly: the loading dialog appears immediately, and prep no longer re-reads FITS for every detected object before querying Horizons.
- Trajectory View without an observation: available in Asteroid/Comet Detection mode with no selected object, opens Earth-only with zero targets, and Span includes Custom start/end dates that soft-fade path edges like the padded presets.
- Asteroid/Comet action buttons: reordered to Trajectory View, Synthetic Track, Discover, Plots, with a clearer enabled-state hover affordance.
- Startup update check: packaged builds check for updates shortly after launch and only prompt when a newer version is available.

## 0.1.1-alpha.4

- First Velopack-based update packaging with delta hotfixes and the legacy Inno → Velopack migration bootstrap.
- Automatic update checks on packaged-app startup (silent when current or offline).
