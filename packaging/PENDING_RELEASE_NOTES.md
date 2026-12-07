# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## New in 0.1.1-alpha.23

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
- The differential photometry guide now walks through transit fitting and planning. The project’s [photometry reference guide](https://github.com/OgetayKayali/citizen-astronomy/blob/v0.1.1-alpha.23/docs/photometry-references/README.md) includes observing guidance, publisher references, and worked checks for reproducing measurements.

### Sky Atlas

- Fresh installs retry Hipparcos and Tycho-2 downloads through a second VizieR server when the first fails. If Hipparcos cannot be loaded and no scientific stars are available, the app reports the failure.

## Included if you skipped 0.1.1-alpha.22

### Sky Atlas

- Explore a diffuse Milky Way above a continuous meadow horizon. Sunlight and moonlight change the sky, terrain, and visibility of faint stars. The atmosphere controls include a Bortle scale and an observed Sun with a spotless fallback.
- Faint stars load during zoom and show a hover ring. Select a target and press **Space** to center and track it, then pan to release it. Its info card shows altitude through the night and when it reaches its highest point.
- Step through observing dates, run time forward or backward, read labeled sky grids, and choose an observing site on a dark map with offline coverage for saved areas.
- The redesigned bottom toolbar groups playback beside Search. Catalogs and Appearance expose the star and Milky Way settings, and the date, time, and coordinates are visible in the status panel.
- Zoom in for lunar surface detail and recent solar imagery when available. Object cards show alternate names, rise and set times, and an overnight chart you can hover for local time and altitude.

This release includes an unsigned Windows installer.
