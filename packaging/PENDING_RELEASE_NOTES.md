# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## Since 0.1.2-beta.4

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

### Research Network

- Redesign **Overview**, **Campaigns** and **Worker** with campaign artwork, progress across the network, time estimates and a live activity log.
- Read your contributions day by day in the new **My research** journal, alongside the individual reports.
- Choose **Finish after this batch** to end a session without losing work. In continuous sessions, CAst checks for new work every 30 seconds.
- Fix TESS submissions and follow-ups blocked by measurements outside the report limits. CAst keeps those values in local evidence, and resumes from saved results instead of searching the tile again.
- Retry JPL and SkyBoT lookups more patiently when the services are busy.
- Improve ZTF survey sensitivity (3.5σ threshold, 3,400 peaks per frame), enable cross-quadrant night-to-night candidate linking, and add automatic SkyBoT retry handling for desktop workers and held ZTF server batches.
- Fix ZTF follow-up recovery cutouts being held by the full-quadrant unmatched-track cap.
- Add the Variable Star O-C Analysis Engine (v2.7) and locally staged All-Sky O-C Survey campaign infrastructure—including offline `BJD_TDB` conversion, red-noise-calibrated timing and Mandel-Agol TTV/TDV extraction, correlated Gaussian Process (`Det+GP`) and survey-offset vetting, a 2.82 MiB compressed historical prior pack, and a 324,702-target / 3,325-manifest distributed queue ready for future deployment.

### Asteroid / Comet Detection

- Fix JPL SB_IDENT screening failing when zero known small bodies fall inside the query box ("no matching records").

### Differential Photometry

- Fix overlapping, crushed, and clipped controls when shrinking the window by wrapping toolbars cleanly, sizing the results filter button to the tab bar, and reserving space for two-line time axis labels.

### Tutorials

- Update the Binary Light Lab, Research Network and Photometry screenshots, and add a Sky Atlas lesson on watching Io cross Jupiter, with Pluto and comet examples.
