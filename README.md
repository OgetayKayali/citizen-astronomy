# <img src="assets/citizen_astronomy.png" width="40" height="40" alt=""> Citizen Astronomy (CAst)

**There’s science in your images.** Measure an exoplanet transit, time a stellar eclipse, or track a comet with Citizen Astronomy. Use your own exposures or try the [example datasets](https://www.ogetay.com/citizen-astronomy-cast/tutorials/#datasets).

**[↓ Windows](https://github.com/OgetayKayali/citizen-astronomy/releases/latest/download/CitizenAstronomy.CAst-beta-Setup.exe)** · **[↓ macOS](https://github.com/OgetayKayali/citizen-astronomy/releases/latest/download/CitizenAstronomy-macos-arm64-unsigned.zip)** · **[Tutorials](https://www.ogetay.com/citizen-astronomy-cast/tutorials/)** · **[Join Discord](https://discord.gg/w2XThVpXx6)**

Free desktop app · Beta · About 2 GB · Windows 10/11 (64-bit) or macOS (Apple silicon)

<details>
<summary><strong>Installation and updates</strong></summary>

**Windows** — Open `CitizenAstronomy.CAst-beta-Setup.exe`. CAst checks for updates at startup. Existing Windows users, including alpha users with the built-in updater, can choose **File → Check for Updates** to upgrade in place.

**macOS** — Unzip the download and drag `Citizen Astronomy.app` into Applications. This build requires an M1 or newer Apple chip. To update, replace the app with the latest copy.

Both beta downloads are unsigned. If you trust the download and macOS blocks the first launch, choose **Done**, then **System Settings → Privacy & Security → Open Anyway**. On older versions, right-click the app and choose **Open**, then **Open** again.

[All releases](https://github.com/OgetayKayali/citizen-astronomy/releases) · [Version history](version.md) · [macOS build notes](packaging/MACOS_UNSIGNED.md)

</details>

## Contribute to the Research Network

Open **Research Network** on Home, register and wait for approval. Choose a campaign and set how much processing power to share. CAst can search public TESS data for signs of exoplanet transits on the CPU and look for moving objects in ZTF or DECam images. Available campaigns depend on the queue and your hardware. [Read the participation guide](guides/research_network.md).

## Find exoplanet transits and measure them automatically

Use your telescope to check whether a planet crosses its star on schedule. Open **Ephemeris → Exoplanet transits** to see which known planets you can observe from your location this week, when to start imaging and how much the star should dim. Select a planet in **Differential Photometry** and CAst automatically compares the host star with nearby stars and fits the transit when the observations allow it.

![HAT-P-32b transit in 349 exposures with measurement errors, the catalog prediction, the fitted transit and residuals plotted against UTC.](docs/figures/hat-p-32b-transit.png)

**HAT-P-32b blocked 3.28% of its star’s light** in this fit to 349 exposures. CAst measured the midpoint 3.5 minutes later than predicted, within the timing uncertainty. The lower panel shows how far each measurement falls above or below the orange curve.

**[Explore the light curve in your browser](https://www.ogetay.com/citizen-astronomy-cast/tutorials/exoplanet-transit.html#residuals)** · [Download 349 FITS cutouts (332 MB)](https://www.ogetay.com/citizen-astronomy-cast/datasets/hat-p-32b.zip) · [Measure the transit in CAst](https://www.ogetay.com/citizen-astronomy-cast/tutorials/exoplanet-transit.html)

## Contribute to science by observing variable stars

An eclipse you time tonight can extend years of observations. Together, those measurements help astronomers check whether the time it takes two stars to orbit each other is changing.

![W UMa light curve showing two eclipses in 299 exposures. The lower panel shows the six comparison stars relative to their median.](docs/figures/w-uma-light-curve.png)

**W UMa** looks like a single point of light. In 299 exposures over 7 hours and 35 minutes, the two stars took turns eclipsing each other. Their combined brightness fell by nearly half each time. The lower panel shows how much each of six comparison stars varied relative to the group.

Use **Differential Photometry** to plot your observations and [compare eclipse times with predictions](guides/differential_photometry.md#12-o-c-diagrams). Then [review and export your measurements](guides/differential_photometry.md#16-review-and-export-for-aavso) for submission to the American Association of Variable Star Observers (AAVSO).

## Measure the brightness of a passing comet

![3I/ATLAS aperture growth curve from 76 exposures. A 12-pixel radius gives a magnitude of 11.528 ± 0.016 in the L filter, referenced to APASS V.](docs/figures/3i-atlas-growth-curve.png)

**How much of the comet did you measure?** Each point uses the same stack of 76 exposures of 3I/ATLAS. Increasing the aperture radius from 12 to 18 pixels captured about 25% more light from the surrounding coma. That’s why a reported brightness needs an aperture size.

[Reproduce the measurement](guides/comet_photometry.md) · [Inspect the growth curve data](guides/examples/3i_atlas_growth_curve.csv)

### Try a shorter observation

| Observation | Sample ZIP |
| --- | --- |
| [Track 3I/ATLAS](https://www.ogetay.com/citizen-astronomy-cast/tutorials/moving-objects.html) — Blink five frames to spot the comet and the asteroid (90) Antiope. | [418 MB](https://www.ogetay.com/citizen-astronomy-cast/datasets/3i-atlas-practice.zip) |
| [Find a supernova](https://www.ogetay.com/transient-finder/#tutorial) — Compare two nights in NGC 7331 to locate SN 2025rbs. | [4.8 MB](https://www.ogetay.com/citizen-astronomy-cast/datasets/sn2025rbs-practice.zip) |

## Create HR Diagrams and Study Stars

![Sky positions and color–magnitude diagram for 7,633 Gaia DR3 stars in the M46 field. Orange points cluster on the sky and trace a narrow sequence in the diagram.](docs/figures/m46-gaia.png)

The 1,444 orange stars share similar motion across the sky. They concentrate near the center of **M46** and trace a narrow band in the color–magnitude diagram. They’re candidates for cluster membership.

<details>
<summary>How the stars were selected</summary>

Both panels use Gaia DR3 stars with BP and RP photometry and a parallax at least five times its uncertainty. Orange marks stars within 0.5 milliarcseconds per year of the proper motion (−3.9, +0.4) in right ascension and declination. Absolute G magnitudes use the inverse parallax distance without an extinction correction.

</details>

Download [one image of M46 (75 MB)](https://www.ogetay.com/citizen-astronomy-cast/datasets/m46.zip) and open it in three different modes.

- **[Sky Explorer](https://www.ogetay.com/citizen-astronomy-cast/tutorials/sky-explorer.html)** — Match stars to Gaia and [compare the photo with a public survey](https://www.ogetay.com/citizen-astronomy-cast/#explore).
- **[HR Diagram](https://www.ogetay.com/citizen-astronomy-cast/tutorials/hr-diagram.html)** — Pick a star in the photo and find it on a plot of color and absolute magnitude.
- **[Distance Map](https://www.ogetay.com/citizen-astronomy-cast/tutorials/distance-map.html)** — Rotate the field in 3D and use Gaia distances and proper motions to look for likely cluster members.

## Simulations for educators and content creators

Demonstrate an eclipse in class or [export a galaxy encounter as an MP4](https://www.ogetay.com/citizen-astronomy-cast/tutorials/galaxy-merger.html#video) for your next video. Each screenshot opens an illustrated tutorial.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://www.ogetay.com/citizen-astronomy-cast/tutorials/black-hole.html">
        <img src="guides/tutorials/images/black-hole-scene.webp" width="100%" alt="A bright accretion disk bends into arcs around a black hole"><br>
        <strong>Black Hole</strong>
      </a><br>
      Show how gravity bends light around a black hole.
    </td>
    <td width="50%" valign="top">
      <a href="https://www.ogetay.com/citizen-astronomy-cast/tutorials/galaxy-merger.html">
        <img src="guides/tutorials/images/galaxy-merger-scene.webp" width="100%" alt="Two galaxies passing close to one another"><br>
        <strong>Galaxy Merger</strong>
      </a><br>
      Follow two galaxies through a close encounter.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://www.ogetay.com/citizen-astronomy-cast/tutorials/binary-lab.html">
        <img src="guides/tutorials/images/cards/binary-lab.webp" width="100%" alt="Two stars and the dips in their combined light as they eclipse"><br>
        <strong>Binary Light Lab</strong>
      </a><br>
      Tilt the orbit to show why eclipses disappear.
    </td>
    <td width="50%" valign="top">
      <a href="https://www.ogetay.com/citizen-astronomy-cast/tutorials/aurora-lab.html">
        <img src="guides/tutorials/images/aurora-lab-scene.webp" width="100%" alt="Magnetic field lines stretching into Earth’s magnetotail"><br>
        <strong>Aurora &amp; Magnetosphere Lab</strong>
      </a><br>
      Compare Earth’s magnetic field during two solar storms.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://www.ogetay.com/citizen-astronomy-cast/tutorials/cluster-flow.html">
        <img src="guides/tutorials/images/cluster-flow-scene.webp" width="100%" alt="Bright concentrations of gas in a galaxy cluster"><br>
        <strong>Cluster Flow</strong>
      </a><br>
      Trace compression fronts in the gas between galaxies.
    </td>
    <td width="50%" valign="top">
      <a href="https://www.ogetay.com/citizen-astronomy-cast/tutorials/sky-atlas.html">
        <img src="guides/tutorials/images/sky-atlas-scene.webp" width="100%" alt="Orion, Sirius and nearby deep-sky objects above the horizon"><br>
        <strong>Sky Atlas</strong>
      </a><br>
      Show when Orion rises from your students’ location.
    </td>
  </tr>
</table>

Open **Simulations** in the launcher to start with a built-in scene. The simulations require OpenGL 3.3. Black Hole, Galaxy Merger and Cluster Flow also require Windows.

**Sky Atlas** opens separately. Use **Tonight** to find targets that fit your camera’s field of view, or place your own photos on the atlas.

## Work with your own images

Start with **FITS or XISF** frames. For precision photometry, use calibrated, single-channel exposures. CAst processes images on your computer. Connect to the internet to query remote catalogs, fetch survey images or solve a frame online.

<details>
<summary><strong>File formats, plate solving and settings</strong></summary>

- Differential Photometry also accepts TIFF and supported camera RAW files. RAW measurements use synthetic luminance. Validate them before precision work or AAVSO reporting. PNG and JPEG are for exploration.
- If a frame lacks sky coordinates, enter an Astrometry.net API key in **Settings** or set `CITIZEN_PHOTOMETRY_ASTROMETRY_API_KEY` to enable online plate solving.
- Add your observing site, telescope and camera in **Settings**. See [Workspace, themes and settings](guides/themes_layout_ui.md).

</details>

<details>
<summary><strong>Home, mode references and exports</strong></summary>

- [Research Network](guides/research_network.md) explains how to register, run one batch and check the result.
- [AI Assistant](guides/ai_assistant.md) walks through model setup and asking for help inside CAst.

- [Differential Photometry](guides/differential_photometry.md) covers comparison stars, periods, light curves, CSV and JSON exports, and AAVSO reports.
- [Asteroid / Comet Detection](guides/asteroid_comet_detection.md) covers catalog predictions, Discover, synthetic tracking and trajectory plots. [Comet Photometry](guides/comet_photometry.md) walks through measuring the coma of 3I/ATLAS.
- [Transient Finder](guides/transient_finder.md) flags changes at fixed sky positions. [Deep Stack](guides/astrostack.md) turns a sequence of exposures into a GIF or MP4 as the image builds up.
- [Observation Deck](guides/observation_deck.md) summarizes your archive by target, night and filter. [Sky Atlas](guides/sky_atlas.md) includes a [Messier checklist](guides/sky_atlas_messier_checklist.md).
- Field analysis · [Sky Explorer](guides/sky_explorer.md) · [HR Diagram](guides/hr_diagram.md) · [Distance Map](guides/distance_map.md)
- Simulation models and limits · [Binary Light Lab](guides/binary_light_lab.md) · [Aurora & Magnetosphere](guides/aurora_magnetosphere.md) · [Black Hole](guides/black_hole.md) · [Galaxy Merger](guides/galaxy_merger.md) · [Cluster Flow](guides/cluster_flow.md)

</details>

## Project and community

Ask questions in [GitHub Discussions](https://github.com/OgetayKayali/citizen-astronomy/discussions) or on [Discord](https://discord.gg/w2XThVpXx6). To [report a bug](https://github.com/OgetayKayali/citizen-astronomy/issues), include your CAst version, operating system and steps to reproduce the problem. Please read [Contributing](CONTRIBUTING.md) before proposing code changes.

<details>
<summary><strong>Run from source with Python 3.11+</strong></summary>

Activate a virtual environment in the repository root, then run these commands.

```sh
python -m pip install -e .
python -m photometry_app.main
```

[Dependencies](pyproject.toml) · [Codebase map](CODEBASE_MAP.md) · [Version history](version.md)

</details>

[CAst website](https://www.ogetay.com/citizen-astronomy-cast/) · Developed by [Ogetay](https://ogetay.com) · Logo by [Ege Palaz](https://palaz.se) · [CC BY-NC-ND 4.0](LICENSE)
