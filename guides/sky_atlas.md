# Sky Atlas

[Open the illustrated Sky Atlas tutorial](tutorials/sky-atlas.html). Search for a target, change your observing site and time, or add an image to the atlas. Each task opens directly.

## Introduction

**Sky Atlas** is CAst's interactive all-sky map. You can search every downloaded catalog from a centered window, click objects to pin their details, change the observing time and site, tune how many stars and deep-sky objects are drawn, inspect the live Moon, and lay your own sky-registered images over the atlas as custom surveys. Use it when you want context: where an object sits, what surrounds it, and how the sky looks from a given place at a given time.

![Sky Atlas centered on the Lagoon and Trifid nebulae, with a custom survey overlay, Messier labels, and the Milky Way background](images/sky_atlas.jpg)

Open **Sky Atlas** from the launcher or the **Mode** menu.

See which Messier objects have photographic detail in the [Messier imagery checklist](sky_atlas_messier_checklist.md).

### What you can do with this mode

- **Explore the sky interactively.** Drag to pan, scroll to zoom, search, and click visible targets to see their RA, Dec, altitude, azimuth, and constellation.
- **Simulate time and location.** Set the UTC time, step by hours or days, pause or play the clock, and pick your observing site on a world map.
- **Control star and deep-sky density.** Choose a limiting magnitude up to 18.0 (Hipparcos, Tycho-2, or Gaia DR3) and which deep-sky catalogs are plotted.
- **Render the Milky Way and constellations.** Adjust Milky Way detail and tone, and style constellation lines and labels.
- **Follow planets and moons.** Find Earth's Moon, [explore Pluto and Charon](#pluto-and-other-minor-planets), or [watch Io cross Jupiter](tutorials/sky-atlas.html#planets).
- **Overlay your own images.** Import sky-registered PNG, XISF, TIFF, or FITS images into named custom surveys and display them on the atlas.

### Why this matters

A star chart is most useful when it matches your situation: your site, your night, the target you care about. Sky Atlas combines packaged catalogs, downloadable all-sky star data, and your own overlay images, so you can move between planning, outreach, and visual inspection without leaving the app.

---

## How It Works

### Step 1: Open Sky Atlas

Click **Sky Atlas** on the mode launcher ("Explore the sky and objects with an interactive all-sky map."), or choose **Mode > Sky Atlas**.

On first use, the atlas opens on a 60° field toward Orion and shows stars down to about magnitude 5. When Orion is low or below the horizon, the camera looks 12° above the horizon in the same direction. Fainter catalog stars fade in gradually as you zoom in, up to the **Limiting magnitude** set in **Sky Atlas Settings**, and the already-visible stars brighten so the step between magnitudes stays even. All-sky views keep stars small. The atlas opens with the bright star subset and a bundled diffuse Milky Way map. Deeper catalogs load when you request them in **Sky Atlas Settings**, or when the local Hipparcos catalog is missing.

### Step 2: Find the controls

Move the pointer to the bottom edge of the atlas to reveal the dock, or use **Tab** to reach its controls. Press **Space** to activate the focused button. The dock stays open while you use the keyboard or one of its popups. On narrower windows the controls wrap into two rows. A cyan underline marks an enabled toggle.

| Dock button | What it does |
|---------|--------------|
| **Search** | Opens the search window |
| **« · Play/Pause · »** | The arrows adjust the clock rate. The middle button pauses or resumes at the displayed rate. |
| **Date / time** | Opens the UTC time popup |
| **Location** | Sets the observing site from a world map, saved site, or coordinates |
| **RA/Dec grid** | Draws the blue equatorial grid. Edge labels show right ascension in hours and declination in degrees. |
| **Alt/Az grid** | Draws the green horizontal grid for the observing site and time. Edge labels show azimuth and altitude in degrees. |
| **Constellations** | Shows or hides constellation lines and names |
| **Horizon** | Shows or hides the Spruce Basin landscape and compass markers. The same landscape represents every observing site. |
| **Atmosphere** | Controls daylight, twilight, night skyglow, and the Sun’s surface. Choose a Bortle class from 1 (dark sky) to 9 (inner city). The default is class 3 (rural sky). |
| **Surveys** | Opens the **Custom Sky Map** popup |
| **Catalogs** | Opens star visibility, star appearance, and deep-sky catalogs |
| **Appearance** | Opens the Milky Way, constellation, and reset popup |
| **Full screen** / **Exit full screen** | Sky Atlas opens full screen. Use this button to switch to a window or return to full screen. |

Move the pointer to the right edge of the atlas to reveal the collapsible **right-side toolbar** (its peeking vertical grip turns amber when tracking is active):

| Toolbar button | What it does |
|----------------|--------------|
| **Track** / **Tracking** | Shows live tracking status and highlights in amber while tracking the selected target. Click or press **Space** to enable or disable tracking. |
| **Objects** | Open **Solar System** to toggle **Comets**, **Planets**, **Dwarf planets & small bodies**, **Planetary moons**, and **Earth's Moon** independently. |
| **FOV** | Opens the **FOV calculator** to preview a rotatable camera/telescope sensor framing box on the sky from focal length and sensor size. |
| **Screenshot** | Saves a local PNG or JPEG of either the full screen (with menus and HUD readout) or only the clean sky field (keeping user-toggled layers such as constellations, grids, and horizon). |

Horizon starts on and works offline. Its landscape stays fixed to the compass as the sky moves. Switch it off to inspect objects behind the scenery. The overnight chart uses the geometric horizon at 0° for rise and set times. The grids and constellations start switched off, and the clock starts running.

Spruce Basin is a fictional 360° alpine meadow created from generated landscape imagery. A small lake lies just west of north, with spruce woods across the meadow and mountain ridges beyond.

Search for **Sun** to center it. At landscape zoom, the bright disk casts a glow into the surrounding sky. Zoom in closely and the exposure gradually lowers to reveal the solar limb and any observed sunspots. The atlas calculates the Sun’s position and angular size offline for the observing site and simulation time. Direct sunlight brightens the meadow as the Sun rises. With Atmosphere enabled, scattered sunlight colors the sky and adds diffuse light to the ground. Twilight fades into the selected Bortle sky, and faint objects return as their contrast increases.

Under **Atmosphere → Sun surface**, **Observed sunspots** uses a timestamped white-light continuum image from NASA’s Solar Dynamics Observatory. The popup shows the observation time in UTC. The atlas uses a limb-darkened, spotless disk while loading, after a failed request, or when the current observation falls outside the 24-hour window for the simulated time. Choose **Spotless Sun** to use that disk offline at any time. [NASA SDO image archive](https://sdo.gsfc.nasa.gov/data/dataaccess.php)

Sky brightness is a clear-sky approximation. It uses the Preetham daylight zenith luminance, the measured V-band twilight curve at Paranal, and representative night brightnesses for the qualitative Bortle classes. Local weather and directional city light domes can change an actual observing site's appearance. [Daylight model](https://doi.org/10.1145/311535.311545) · [Paranal twilight measurements](https://www.eso.org/~fpatat/science/skybright/twilight.pdf)

The bottom-left readout shows the observing site, simulated UTC date and time, field of view, and the centre of the view in RA/Dec and Alt/Az. Both coordinate pairs are in degrees to two decimal places.

### Step 3: Search for a target

Click **Search** to open **Search the sky**. The search includes hidden catalog layers.

1. Type a name, catalog ID, or alias in the box (`Type a name, catalog ID, or alias…`).
2. The status line shows **Searching…** while catalogs are scanned, then the number of matches, `most relevant first`.
3. Each result shows the target name on the left and its object type on the right. The second line lists the catalog, magnitude, and constellation when known.
4. Click a result, or press **Enter** to go to the highlighted one. Use the **Up**/**Down** arrow keys to move from the box into the list. Press **Esc** to close.

Choosing a result centers the atlas on the object, starts tracking it and pins its details in the object panel. If the position is still loading, tracking begins when it becomes available. Pan the sky, click **Tracking** or press **Space** with the sky focused to stop tracking. If the object belongs to a catalog you have hidden, Sky Atlas still pins it so you can inspect it.

### Step 4: Set the time

Open **Date / time**. Click the arrow above or below the year, month, day, hour, minute, or second to change it immediately. Hold an arrow to keep stepping. All six fields use UTC. **Keyboard / calendar** lets you enter a distant date directly, and **Set to now** returns to the current UTC time.

The playback control beside **Search** shows how much simulated time passes in one real second. Click **»** to step from **1 s/s** (real time) through **10 s/s**, **1 min/s**, **10 min/s**, **1 h/s**, and **1 day/s**. Use **«** to slow down and continue into reverse. Negative rates run the clock backward. The middle button pauses or resumes. While paused, the arrows choose the speed for the next playback.

### Step 5: Set the observer location

Open **Location** to choose the site used for the local sky. The dark map includes a worldwide overview and a detailed offline map of Kitt Peak, Arizona. Use **Offline maps** to visit a stored area, then click the map to place the pin.

For another site, place the pin or enter its coordinates while connected and choose **Save offline area**. The app downloads streets, trails, building outlines, and named landmarks from OpenFreeMap. The most detailed coverage spans a three-by-three block of street-level tiles around the pin, roughly 6 km across at Kitt Peak. Wider surrounding views are saved at lower detail. Once the download finishes, **Street view** opens that area and it stays available offline after restarting. Map detail varies with local OpenStreetMap coverage.

1. Click the map to place your site. Drag to pan, scroll to zoom, and choose **Center on site** to bring the marker back into view.
2. Use **Latitude**, **Longitude**, and **Elevation** for precise entry. Use negative coordinates for south and west.
3. Enter an optional site name. **Look up name** sends the selected coordinates to OpenStreetMap for an online place-name lookup.
4. Select **Keep in saved sites** to add this location to your list. Choose **Use location** to apply it.

To reuse a location, select it from **Choose a saved site** and click **Use location**. **Remove** takes the selected entry out of the list. **Cancel** discards edits to the site and list.

The location is saved as CAst's observing site, so the same site is used the next time you open Sky Atlas. It changes:

- altitude and azimuth of every object
- the horizon and ground
- where planets and moons appear in the sky

### Step 6: Turn layers on and off

Use the dock toggles:

- **RA/Dec grid**
- **Alt/Az grid**
- **Constellations**
- **Horizon**
- **Surveys**

Then open **Catalogs** for stars and deep-sky catalogs, and **Appearance** for the Milky Way and constellation styling.

---

## Searching and Inspecting Objects

### Mouse controls

- **Drag** with the left mouse button to pan.
- **Scroll** to zoom. The usual field of view ranges from 1° to 360°. Select or center the Sun or Earth's Moon to reach about 0.12°. Planets and their moons allow 0.05°. Select a minor planet or a moon of Pluto to reach 0.0005° (1.8 arcseconds).
- **Hover** over an object to highlight it and show its label.
- With an object selected, press **Space** on the sky or click **Track** on the right-side toolbar to toggle tracking. While active, the target stays centered as time changes and while zooming. Pan the sky to release tracking while keeping the object selected.
- **Click** a star or object to select it and pin its details.
- **Double-click** an object to center the view on it and pin it.

Press **Ctrl+F** (or **⌘F** on macOS) to open the search window. In the search window, **Enter**, **Esc**, and the arrow keys work as described above.

### Pinned object panel

Select an object to open its card at the top left. Four amber crosshair marks rotate around the target and move gently inward and outward, even with the clock paused. A named star shows its Bayer designation in parentheses when available, with catalog identifiers underneath. Hover over the identifiers to read the full list. The card also shows the object type, constellation, magnitude and coordinates.

Set an observing site in **Location** to see altitude, azimuth and the **Overnight altitude** chart. The chart spans local noon to the following noon in your observation time zone. The gold point marks the highest altitude during that interval, with its height and local time printed above the plot. Hover anywhere in the plot to read the curve at that time. The curve turns gray below the geometric horizon (0°). Background shading distinguishes daylight, twilight and night, and the dashed line marks the atlas time. Rise and set estimates appear below the chart when the object crosses the horizon.

The reference links open in your browser. **SIMBAD** opens the object record, **ADS** searches papers sorted by citation count, and **VizieR** searches by identifier. For HASH planetary nebulae, **HASH** opens the object's row in VizieR catalogue V/163. Click **AstroBin** to open an AstroBin search centered on the selected object's coordinates using the current field of view.

### What can be searched

Search covers:

- packaged named stars and atlas targets, including Messier and NGC
- every deep-sky catalog already downloaded to disk (IC, VdB, LDN, LBN, Barnard, Sharpless, RCW, HASH PN), even when it is switched off in **Sky Atlas Settings**
- objects currently drawn on the atlas
- the **Sun**, **Earth's Moon**, seven planets, [nine minor planets](#pluto-and-other-minor-planets) and 25 [planetary moons](#planets-and-their-moons)
- [comets](#finding-and-adding-comets) by name or designation, with a JPL lookup for additional objects

Typing searches locally. To query the public HASH PN catalog directly, enter an object name, HASH ID, or PNG designation and click **Search HASH PN online**. Select a result to center it on the atlas. Other optional catalogs become searchable after their first download in **Sky Atlas Settings**. Named stars stay searchable, named objects rank ahead of unnamed ones, and the list holds up to 60 results.

---

## Built-In Catalogs and Data

### Stars

Sky Atlas uses a tiered full-sky star strategy. Depending on the limiting magnitude, it loads:

- **Hipparcos** (VizieR I/239)
- **Tycho-2** (VizieR I/259)
- **Gaia DR3** (streamed from the Flatiron Gaia DR3 mirror)

Hipparcos to magnitude 9.5 is always the base set once it has been downloaded. The settings dialog estimates star counts and download sizes for the chosen depth. Examples from the built-in estimator:

- mag `9.5`: Hipparcos, about `99k` stars (12 MB)
- mag `12.5`: Tycho-2, about `1.8M` stars (240 MB)
- mag `15.0`: Gaia DR3, about `35M` stars (4.8 GB)
- mag `18.0`: about 300 million Gaia stars fainter than 12.5. Allow roughly 10 GB of disk space for Gaia and about 20 GB of data transfer. Completed magnitude sections are reused after an interruption.

Catalogs are saved under a `sky-atlas` folder next to the program; the dialog shows the exact path after **Saved under:**.

### Deep-sky catalogs

The deep-sky catalogs are:

- **Messier** (packaged)
- **NGC** (packaged from NGC 2000.0, VizieR VII/118)
- **IC** (VizieR VII/118)
- **VdB** reflection nebulae (VII/21)
- **LDN** dark nebulae (VII/7A)
- **LBN** bright nebulae (VII/9)
- **Barnard** dark nebulae (VII/220A)
- **Sharpless** HII regions (VII/20)
- **RCW** southern HII regions (VII/216)
- **HASH PN** planetary nebulae and known mimics (V/163)

Messier and NGC are on by default. Each catalog can be switched on or off in **Sky Atlas Settings**. Barnard, Sharpless, RCW, and HASH PN are useful for checking whether a nebula is already catalogued. HASH PN labels use the usual name when HASH provides one, including amateur discoverer names such as **StDr-1**, Pa, Kn, and Ou, and keep the HASH number as an alias. Search accepts common spellings (`StDr-1`, `StDr 1`, `StDr1`).

Object names, constellation names, and deep-sky marker circles are drawn on the GPU. Dense catalogs (HASH PN, LDN, LBN, Barnard, Sharpless, RCW) wait for a closer zoom before showing labels: named objects below about 28° field width, unnamed ones below about 10°. Only the most relevant names are drawn so the view stays responsive. CAst downloads these catalogs from CDS/VizieR when you enable them; it does not redistribute the HASH database.

### Finding and adding comets

Search for **Halley**, **67P**, **12P**, **C/2023 A3** or **C/2025 R3** to try the five included orbits. Choosing a result starts tracking. **Frame comet** centers a 5° field. Under **Objects → Solar System**, turn on **Comets** to show the markers and labels.

1. In **Search**, choose **Comets…** and enter a name or designation such as **C/2020 F3**.
2. Choose **Search JPL**. For names that several comets share, check the full designation in the results.
3. Select the comet and choose **Add & track**. The app saves the orbit for 2020–2040 on this device. After that, normal search, tracking and playback work offline. JPL receives a request for the comet's orbit. Your site coordinates stay on the device.
4. Open **My comets** to track a saved comet, **Refresh orbit** as new observations become available, or **Remove** an added orbit. **Use original** restores the included version after a refresh. If JPL cannot supply a full trajectory, a failed refresh leaves the saved version in place.

**Read the comet card.** Set your site and clock first. The card shows the distance from your site and the Sun in astronomical units (AU). Estimated total magnitude uses the comet's JPL brightness parameters and both distances before atmospheric extinction. Smaller magnitudes indicate brighter objects. A dash means no total magnitude model was available. A diffuse comet is generally harder to see than a star of the same magnitude. Outbursts, fading or fragmentation can cause large differences from the prediction.

**Check the tail directions.** The blue guide points away from the Sun. The gold guide points opposite the comet's orbital velocity. Both use the sky plane at your location, with angles measured from celestial north toward east. The directions rotate on the screen as your view changes. These [JPL Horizons indicators](https://ssd.jpl.nasa.gov/horizons/manual.html) estimate the gas and dust directions. Tail lengths and widths are illustrative. Dashed guides on faint or distant selections show bearings even when there may be no visible tail.

![Sky Atlas comet lookup for C/2020 F3 in the JPL catalog](images/sky_atlas_comet_search.png)

**Try a change of perspective.** Set your site to 40.7° N, 74° W, elevation 10 m. At **13 October 2024, 23:40 UTC**, track **C/2023 A3 (Tsuchinshan-ATLAS)**. The gas and dust guides point almost opposite ways, at about 68° and 249°. Change the date to see how the projected directions vary. At this time the comet is low in the west.

### Planets and their moons

Click a visible planet or moon, or search for its name. Try **Io** or **Jupiter I**. The card shows the distance from your site, angular diameter and percentage illuminated. Choose **Frame system** to fit a planet and its moons in the view. **Frame disk** zooms in on a planet without available moons, such as Venus.

| Planet | Moons in Sky Atlas |
| --- | --- |
| Mercury and Venus | None |
| Mars | Phobos, Deimos |
| Jupiter | Io, Europa, Ganymede, Callisto |
| Saturn | Mimas, Enceladus, Tethys, Dione, Rhea, Titan, Hyperion, Iapetus |
| Uranus | Ariel, Umbriel, Titania, Oberon, Miranda |
| Neptune | Triton |
| Pluto | Charon, Nix, Hydra, Kerberos, Styx |

**Watch Io cross Jupiter.** Pause the clock, set **Location** to 40.7° N, 74° W at 10 m elevation, and choose **11 January 2026, 10:30 UTC**. Search for **Jupiter** to start tracking it. Click **Frame system** and zoom in. Io appears against Jupiter's disk. Step back to **08:30 UTC** to see Io clear of the planet.

The planet card lists each moon's separation in arcseconds (″) or its status. Click a name to inspect a moon even when it overlaps its planet. The moon card shows east and north offsets and a button to return to the planet.

#### Pluto and other minor planets

In **Objects → Solar System**, enable **Dwarf planets & small bodies** and **Planetary moons**. Choose a search result to start tracking. You can enter a name, a number such as **134340**, or a designation such as **(4) Vesta**.

| Group | Searchable objects |
| --- | --- |
| Dwarf planets | (1) Ceres, (134340) Pluto, (136108) Haumea, (136199) Eris, (136472) Makemake |
| Other main-belt asteroids | (2) Pallas, (3) Juno, (4) Vesta, (10) Hygiea |

**Find Pluto's five moons.** For the example below, set the site to 40.7° N, 74° W, elevation 10 m, and the clock to **23 July 2026, 05:00 UTC**. Search for **Pluto**, then choose **Frame system**. Click **Charon** on the chart or in the list. The moon card gives its offset from Pluto. Very small angular diameters use milliarcseconds (mas), with 1,000 mas per arcsecond.

![Pluto and its five labeled moons in Sky Atlas at a field width of 0.003 degrees](images/sky_atlas_pluto_system.png)

Choose **Inspect disk** on Pluto, Charon, Ceres or Vesta to see the hemisphere facing your site. **Archive** opens the fixed views below. These are spacecraft observations at enlarged scales. The sky chart uses point markers for unresolved objects. A marker does not imply the object is visible in your telescope.

![Archive views of Pluto and Charon from New Horizons and Ceres and Vesta from Dawn](images/sky_atlas_minor_bodies.png)

- **Pluto and Charon** use partial [New Horizons MVIC mosaics](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=NH-P%2FPSA-LEISA%2FMVIC-5-COMP-V1.0) from NASA/JHUAPL/SwRI. The display estimates green from the measured red and blue channels. Unobserved terrain has no added features.
- **Styx, Nix, Kerberos and Hydra** each have a **Flyby photo** from [New Horizons LORRI](https://science.nasa.gov/photojournal/family-portrait-of-plutos-moons/), NASA/JHUAPL/SwRI. The fixed images share a common scale. Their locations on the chart follow the clock.
- **Ceres** and **Vesta** use partial monochrome Dawn framing camera mosaics from USGS for [Ceres](https://astrogeology.usgs.gov/search/map/ceres_dawn_fc_global_mosaic_400m) and [Vesta](https://astrogeology.usgs.gov/search/map/vesta_dawn_fc_hamo_global_mosaic_60m), credited to NASA/JPL-Caltech/UCLA/MPS/DLR/IDA. The renderer approximates Vesta's three unequal axes with a flattened globe.
- **Pallas, Juno, Hygiea, Haumea, Eris and Makemake** have positions, estimated brightness and approximate sizes. The atlas has no surface maps for them.

#### Match the view at the telescope

Set **Location** and the clock, select a planet or moon and click **Inspect disk**. The card enlarges the disk without changing its angular size on the sky. **Center** gives the longitude and planetocentric latitude facing your site. The atlas uses the body's orbit, pole and rotation at the time the light left it. Try advancing the clock two hours and watch a landmark move.

| View | What you see |
| --- | --- |
| **Horizon up** | The local vertical points up. The disk follows your observing site and clock. |
| **North up** | Celestial north points up and east is on the left. |
| **Facing map** | The same Earth-facing hemisphere in full light, with the body's north pole up. This reveals terrain even on the night side or during an occultation. |
| **Archive** | A fixed reference view chosen for map coverage, independent of the clock. Hyperion shows a Cassini flyby photograph. |

For either sky orientation, use **180°** for an inverted view and **Mirror** to reverse left and right. The controls apply to the enlarged disk. Venus's clouds and Titan's haze hide most detail in visible light. Choose either map view to see the ultraviolet or near-infrared observations. The enlarged views can show much finer detail than a telescope resolves. They do not simulate aperture, atmospheric seeing or the precise colors at the eyepiece. Small irregular moons use spherical disks.

![Jupiter and Io from New York at three UTC times on January 3, 2026](images/sky_atlas_rotation.png)

**Explore Saturn's rings.** At the same site, set the clock to **1 August 2020, 05:00 UTC**. Search for **Saturn** and zoom in until the horizontal field reads 0.05°. Look for the gap between the two brightest rings.

![Saturn's tilted rings and several of its moons in Sky Atlas](images/sky_atlas_saturn.png)

The atlas uses offline [NASA/JPL planetary](https://ssd.jpl.nasa.gov/planets/eph_export.html), [satellite](https://ssd.jpl.nasa.gov/sats/ephem/) and [Horizons small-body data](https://ssd.jpl.nasa.gov/horizons/) for **2020–2040**. Outside that range, the seven major planets have approximate positions. Minor planets and planetary moons have no positions. Transit, eclipse and occultation indicators are for exploration. Verify precise event times separately.

#### Where the maps come from

The **Map** link on a planet or moon card opens the observation record. The globe rotates and its illumination changes with the atlas clock. Moons can cast shadows on a planet before or after they cross its disk. Shadow edges and contact times are approximate.

Clouds come from archived observations. For Jupiter, the atlas aligns the Cassini image with an estimated Great Red Spot longitude from seven [Hubble OPAL](https://doi.org/10.17909/T9G593) maps spanning June 2019 to December 2025. It interpolates between measurements and extends the last measured drift rate for up to 548 days. Outside that interval the clouds stay fixed in Jupiter's System III coordinates. The model moves the whole cloud map together. Individual storms can move independently and the Red Spot can arrive earlier or later than shown.

![All seven planets rendered at equal diameters, with their map sources](images/sky_atlas_planet_maps.png)

| Body | Observations and display |
| --- | --- |
| Mercury | [MESSENGER MDIS](https://astrogeology.usgs.gov/search/map/mercury_messenger_mdis_basemap_loi_global_mosaic_166m) monochrome mosaic from NASA Trek and USGS |
| Venus | [Akatsuki UVI](https://doi.org/10.17597/isas.darts/vco-00016) cloud brightness at 365 nm, shown in grayscale. Five observations from 2016–2019 were combined and resampled. ISAS/JAXA, Murakami et al. (2025), DARTS, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| Mars | [Viking](https://astrogeology.usgs.gov/search/map/mars_viking_colorized_global_mosaic_232m) colorized mosaic from NASA Ames and USGS |
| Jupiter | [Cassini ISS](https://science.nasa.gov/photojournal/cassinis-best-maps-of-jupiter-cylindrical-map/) blue and near-infrared images from December 2000 in approximate natural color. NASA/JPL/Space Science Institute. |
| Saturn, Uranus and Neptune | [Hubble OPAL](https://doi.org/10.17909/T9G593) three-filter maps from 2025, 2014 and 2017 respectively. Saturn's ring density comes from a [Voyager 2 stellar occultation](https://pds-rings.seti.org/voyager/pps/profiles.html). The renderer models lighting and ring colors. |

The Hubble maps use [NASA/ESA OPAL data](https://archive.stsci.edu/hlsp/opal) led by Amy Simon, archived at STScI and distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The atlas combines or resamples the filters and masks unreliable margins. Where observations are missing, the renderer uses an average color for terrain or interpolates the mean brightness of adjacent cloud bands.

Nineteen moons use Viking, Voyager, Galileo or Cassini mosaics. Some have only partial coverage, particularly the northern hemispheres of Uranus's moons. Hyperion tumbles chaotically. Only **Archive** shows [Cassini's false-color photograph](https://science.nasa.gov/photojournal/odd-world/) from 26 September 2005 (NASA/JPL/Space Science Institute, PIA07740). At wide fields, planets and moons appear as points until their disks are large enough to show detail.

![Nineteen spacecraft mosaics and the Cassini photograph of Hyperion, enlarged for comparison](images/sky_atlas_moon_maps.png)

### The Moon

Search for **Moon**, **Luna**, or **Earth's Moon** to get a live topocentric Moon object computed from the current observer location and simulation time. Its listed magnitude is estimated from the illuminated fraction. Selecting the Moon lets you zoom in much closer than other targets.

Moonlight brightens the meadow according to the Moon’s phase and height above the horizon. With **Atmosphere** enabled, scattered light brightens the sky most strongly near the Moon and reduces the contrast of faint objects. At close zoom, the glare fades so you can inspect the lunar surface.

---

## Settings

Click **Catalogs** in the dock to open the **Stars** tab. Adjust the limiting magnitude under **Star visibility**, then brightness, size, magnitude size contrast, and twinkling under **Star appearance**. Switch to **Deep-sky objects** for object catalogs and label limits. Changes preview on the atlas as you move the controls. **OK** saves them, **Cancel** reverts to the saved values, and **Restore Defaults** resets every control in the dialog.

### Stars page

| Control | Range | Default | Description |
|---------|-------|---------|-------------|
| **Limiting magnitude** | 3.0–18.0 | 12.0 | Fainter stars fade out beyond this value |
| **Star brightness** | 0.35x–2.00x | 1.00x | Overall glow intensity |
| **Star size** | 0.40x–2.50x | 1.00x | Base disc size for all stars |
| **Magnitude size contrast** | 0.00x–2.00x | 1.00x | How strongly fainter stars shrink relative to bright ones |
| **Twinkling** | 0–100% | 50% | Atmospheric scintillation amount |

The **Star catalog download** box shows the estimated catalog, star count, and size for the chosen limiting magnitude, the folder after **Saved under:**, and this note:

`Click OK to download any missing catalog data in the background. You can keep using Sky Atlas; Cancel or quitting the app keeps the last working magnitude.`

When you click **OK**, a banner with a progress bar and a **Cancel** button appears at the top of the atlas if catalog data is missing. The current sky stays on screen and only refreshes when the new catalog is ready. Gaia is streamed as one catalog file, so progress follows the stars and megabytes actually received. A finished download keeps the new magnitude the next time you open Sky Atlas. If you click **Cancel**, or quit mid-download, the last working magnitude is kept so the next launch does not retry a stuck download. If a deeper download does not finish, the status bar shows `Sky Atlas kept the last complete star catalog; the deeper download did not finish.`

### Deep-Sky Objects page

- **Catalogs to show**: one checkbox per catalog listed above.
- **Visibility**:
  - **Object limiting magnitude** (1.0–16.0, default 10.0): marks objects brighter than this limit.
  - **Label limiting magnitude** (1.0–16.0, default 8.0): shows names only for objects brighter than this.

Use these to keep the atlas clean for outreach or make it denser for checking a field.

---

## Rendering and Visual Controls

Open **Appearance** for the **Milky Way** and **Constellations** tabs. The Milky Way tab groups the background controls above **Tone and color**. Choose **Star settings…** to open the Stars tab in Catalogs. **Reset View** is available from either tab.

### Milky Way

The default **Diffuse Milky Way** shows the broad galactic clouds and dust lanes. Compact light sources are suppressed in the bundled sky map so catalog stars stand out. The background fades smoothly from 35° to 5° as you zoom in. The Basic and tiled modes retain the original imagery. The diffuse map is derived from [NASA SVS Deep Star Maps 2020](https://svs.gsfc.nasa.gov/4851/).

| Control | Options or range | Default |
|---------|------------------|---------|
| **Show Milky Way** checkbox | on/off | On |
| **Resolution** | **Off**, **Low** (4k), **Medium** (8k), **High** (32k tiles) | High |
| **Mode** | **Diffuse Milky Way**, **High Detail Milky Way (32k)** | Diffuse Milky Way |
| **Opacity** | 0–80% | 70% |
| **Exposure** | 0.35x–1.80x | 1.37x |
| **Preset** | **Atlas**, **Dark sky**, **Source-like**, **Custom** | Custom |
| **Contrast** | 0.60x–2.20x | 1.41x |
| **Saturation** | 0.00x–2.40x | 1.01x |
| **Black point** | 0.00–0.25 | 0.01 |
| **Gamma** | 0.60x–1.80x | 1.05 |
| **Flip texture** | on/off | Off |

Choosing a **Preset** sets **Exposure**, **Contrast**, **Saturation**, **Black point**, and **Gamma** together. Moving any of those sliders yourself switches the preset display to **Custom** when the values no longer match a preset. Setting the resolution to **Off** hides the Milky Way.

### Constellations

| Control | Options or range | Default |
|---------|------------------|---------|
| **Constellations** | on/off (same as **Constellations**) | Off |
| **Lines** | on/off | On |
| **Labels** | on/off | On |
| **Color** | **Blue-white**, **Gray-white**, **Soft cyan**, **Warm amber** | Blue-white |
| **Line width** | 0.5–3.0 px | 1.0 px |
| **Line opacity** | 0–100% | 42% |
| **Label opacity** | 0–100% | 72% |
| **Label size** | 8–20 pt | 11 pt |

### Reset View

**Reset View** returns to the 60° field toward Orion. With Horizon on, the camera centers at least 12° above the horizon.

The **Appearance** settings and the dock toggles are not saved between sessions; they return to their defaults when you restart CAst. **Sky Atlas Settings**, the observer location, and the custom overlay settings are saved.

---

## Custom Surveys and Overlays

### What custom surveys are

Click **Surveys** in the dock to open the **Custom Sky Map** popup. A custom survey is a named group of your own sky-registered images, for example one survey per filter. Sky Atlas draws the images of the selected survey on the atlas at their sky positions.

### Supported input formats

- **PNG**
- **XISF**
- **TIFF** (`.tif`, `.tiff`)
- **FITS** (`.fit`, `.fits`)

Other file types are rejected with:

`Sky Atlas custom overlays support PNG, XISF, TIFF, and FITS images only.`

### How to create a survey

1. Click **Surveys**, then **Edit Surveys**.
2. In the **Custom Sky Map Surveys** dialog, click **New Survey**. It appears in the **Surveys** list as `Survey 1`, `Survey 2`, and so on.
3. Type a **Name** and, optionally, choose or type a **Filter** (the list offers Luminance, Clear, R, G, B, Ha, OIII, and SII).
4. Click **Add Image...** and choose one image. Repeat for each image you want in the survey.
5. Click **OK** to save the surveys.

While an image imports, a **Sky Atlas** progress window shows `Reading WCS or plate-solving the overlay image...`. Sky Atlas uses the embedded WCS when it is valid. For PNG and TIFF it first looks for a FITS file with the same base name (`.fits`, `.fit`, `.fts`, or `.fz`) next to the image. If no usable WCS is found, it tries to plate-solve the image with metadata-seeded Gaia matching or astrometry.net (using the astrometry.net API key from CAst's settings). If that fails, `Custom overlay failed` explains why.

Other survey actions:

- **Remove Selected** removes the selected image from the survey.
- **Delete Survey** deletes the selected survey; if it has images, CAst asks for confirmation first.
- Every survey needs a name; **OK** refuses an empty name with `Every survey needs a name.`

### How to show a survey

1. Click **Surveys**.
2. Pick the survey from the **Survey** dropdown. Picking a survey also turns on **Show custom sky overlays**. Use the checkbox to hide or show the overlays later.
3. Tune the display:

| Control | Range | Default |
|---------|-------|---------|
| **Opacity** | 0–100% | 85% |
| **Brightness** | 0.35x–2.00x | 1.00x |
| **Saturation** | 0.00x–2.40x | 1.00x |
| **Feather** | 0–100% | 0% |
| **Treat black as alpha** | on/off | Off |

**Feather** fades the image edges into the atlas. **Treat black as alpha** makes black and near-black pixels transparent so the overlay blends into the atlas sky. The dropdown shows **No surveys yet** until you create one.

### How the data is stored

Surveys are saved in a `survey` folder next to the program, one subfolder per survey with a `survey.json` manifest. Each imported image gets its own folder containing:

- a cached `overlay.png`
- a cached `overlay.wcs.fits`
- an `overlay.json` manifest

Cached images are downscaled to a long edge of 2048 pixels by default. Survey folders are portable: as the dialog notes, you can share a survey by copying its subfolder.

---

## Observer Location and Time Workflow

### Location workflow

- Open **Location**, click the map or type coordinates, and click **Use location**.
- Select **Keep in saved sites** to store the site for later.
- Switch sites using **Choose a saved site**, then **Use location**.

### Time workflow

- Jump to **Now**.
- Step by hours or days with **-1 h**, **+1 h**, **-1 d**, and **+1 d**, or type a UTC time.
- Click **Pause time** to inspect one moment, then **Play time** to let the sky move again.

This is useful for:

- horizon checks
- constellation orientation
- Moon position
- outreach and teaching

---

## Suggested Workflow

1. Open **Sky Atlas**.
2. Click **Location** and save your observing site.
3. Click **Date / time** and set the night you care about.
4. Click **Search** and look up a named star, a Messier target, or the Moon.
5. Use the dock to toggle constellations, grids, or the horizon.
6. Open **Catalogs** and choose a limiting magnitude and the deep-sky catalogs that match your goal.
7. If you have your own registered images, add them in **Custom Sky Map Surveys** and pick the survey in **Custom Sky Map**.
8. Fine-tune the Milky Way and constellation styling in **Appearance**.

---

## How This Differs from Other Modes

| Mode | Sky Atlas relationship |
|------|------------------------|
| **Sky Explorer** | Anchored to one image and its WCS; Sky Atlas is an all-sky interactive environment |
| **Distance Map** | Builds a Gaia-based 3D field visualization; Sky Atlas is a navigable 2D sky context view |
| **HR Diagram** | Builds a stellar population plot from one image; Sky Atlas helps you understand where objects sit on the sky |
| **Differential Photometry** | Measures variability in time-series data; Sky Atlas is for exploration, context, and planning |

---

## Limitations

### What Sky Atlas does not do

- Planetary moon coverage is limited to the 25 moons listed above.
- It is not an image-anchored annotation mode like Sky Explorer.

### Practical caveats

- Deep star catalogs can be large, especially at Gaia DR3 depth. Downloads run in the background with a cancellable progress bar, and quitting keeps the last working magnitude.
- Messier and NGC are available offline on first launch. Hipparcos, Tycho-2, Gaia DR3, and the other deep-sky catalogs are downloaded on first use. The Location overview, downloaded map areas, coordinate entry, and saved sites work offline. **Save offline area** and the optional **Look up name** use an internet connection.
- Search only covers catalogs already on disk and returns up to 60 results.
- Custom overlays need a valid WCS or a successful plate solve.
- Imported overlays are downscaled into the cache for display.
- **Appearance** and the dock toggles reset when CAst restarts.
- If GPU star rendering is unavailable, the status bar reports that compatibility rendering is active, which may be slower.
- Some controls still say **Sky View** even though the mode is **Sky Atlas**.

---

## Conclusion

Sky Atlas is CAst's exploration and context mode. It takes you from "which object do I want?" to "what does the sky around it look like, from my site, at my time, with my own images on the map?" If you want a navigable sky map rather than a single-image analysis tool, start here.

For shared shell conventions and themes, see [Themes, Layout, and Shared UI](themes_layout_ui.md).
