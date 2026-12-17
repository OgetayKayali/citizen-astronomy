# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## Since 0.1.1-alpha.25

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
