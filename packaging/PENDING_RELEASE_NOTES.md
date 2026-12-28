# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## Since 0.1.2-beta.7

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
