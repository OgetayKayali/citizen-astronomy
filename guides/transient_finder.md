# Transient Finder

Use **Transient Finder** to find points of light that appear, fade or change brightness at a fixed position on the sky. You need at least two usable images of the same field in one filter. Earlier images taken before the event are especially useful.

![A selected ZTF candidate with four measurements. The highlighted point is the brightest exposure and the crosshair marks its position on the image.](images/transient_review.png)

The example shows the field of SN 2019giy in four public ZTF exposures. In the selected row, **Seen 4/4** means the position cleared the source threshold every time. The source is interesting because its relative flux changed between visits. The highest point on the light curve is the exposure shown at right.

## How It Works

1. Choose **Mode > Transient Finder**. Click **Open** and select the folder containing the repeated images. The first image appears as a preview. Step through the other images with the controls below it. To change folders later, click the folder name beside **Search** or use **File > Open Folder** (`Ctrl+Shift+O`).
2. For a first run, keep **Min Frames** at 2, **Threshold** at 5.0 sigma, **ROI** at 3% and **PSF** at **Spatial**. If you know which visits predate the event, [choose the reference](#choosing-a-reference). Otherwise keep **Leave one out**. Click **Search**.
3. Follow the **Work Log** while CAst checks coordinates, searches each filter separately and measures the same positions across exposures. **Cancel** requests a stop at the next checkpoint. A solver, catalog query or frame measurement in progress can take time to return.
4. Select a row. For a **Δ** score, open **Difference** and click **Show frame**. Compare **Brightest** and **Faintest** on the **Light curve** tab, then click **Center**, zoom in and press **Blink**. Check whether the stars nearby also change.
5. Use **Inspector** to check the individual measurements and **Export CSV** to save them. For a confirmed variable, follow up with [Differential Photometry](differential_photometry.md).

For a guided example, download the [NGC 7331 practice images](https://www.ogetay.com/citizen-astronomy-cast/datasets/sn2025rbs-practice.zip). Extract the archive, open the **NGC 7331 practice** folder and compare July with November. The galaxy has a bright nucleus. Verify the image coordinates against surrounding stars before using them for a catalog match.

## Input Requirements

| Requirement | Detail |
|---|---|
| Formats | `.fit`, `.fits`, `.xisf`, `.tif`, `.tiff`, and camera RAW files. `.jpg`, `.jpeg`, and `.png` are skipped. |
| Folder layout | See [Which files are searched](#which-files-are-searched). |
| Frames | Repeated frames of roughly the same field. Similar pointing, filter, and exposure give cleaner results. |
| WCS | Embedded celestial WCS is used when valid. Otherwise CAst tries to solve the frame. |
| Timestamps | `DATE-OBS` from the header. Values without a timezone use **Image Timestamp Timezone** (**Settings > Open Settings > Differential Photometry > Science Export**, default UTC). |
| Minimum solved frames | **Min Frames** (default 2). The variability test always needs at least two measured frames. |

Use consistent filter names. CAst compares frames with the same filter label, ignoring spaces at the ends. For example, `R` and `r` form separate groups. All missing filter labels form one group. If an unlabeled folder contains different bands, separate them before searching.

CAst averages color channels into a synthetic luminance image. For precision work use calibrated, single-channel exposures with reliable times, gain, saturation and exposure metadata.

### Which files are searched

The scan is not fully recursive. CAst looks in this order and uses the first level that contains images:

1. If the folder has a `Files` subfolder, the images inside each subfolder of `Files`.
2. Otherwise, the images inside each direct subfolder of the opened folder.
3. Otherwise, the images directly inside the opened folder.

If the opened folder has both loose images and subfolders with images, only the subfolders are searched. Only the special `Files` layout supports images two levels deep. Every searched image is treated as part of one sequence, sorted by `DATE-OBS` and then file name.

### Plate solving

For each frame, CAst first validates the embedded WCS. When it needs a solution, the following options are available.

- **Local Gaia matching** runs when the header has center RA/Dec, focal length, pixel size, and image dimensions. It matches detected stars to Gaia DR3 near the header pointing.
- **astrometry.net** runs at the same time when **Astrometry API Key** is set in **Settings > Open Settings > General**. **Astrometry Timeout** (default 300 s, range 30–3600 s) applies.
- The first solver to succeed wins. The solved FITS is stored under the cache directory in `transient-wcs/` and reused next time.
- Frames that still have no WCS are skipped, with `Skipped <file>: <reason>` in the report notes.

Check the solved count and skipped files in **Work Log**. A **Check WCS** warning means that at least 12 distinct bright Gaia matches suggest a systematic coordinate shift. CAst reports its size in arcseconds in the log and Inspector and leaves the sky positions unchanged. Without enough good matches, CAst cannot run this check. A valid WCS can still have a position error. Check that the same stars line up with the sky coordinates, especially if the images come from different cameras.

## Search Settings in Detail

| Control | Default | How to use it |
|---|---|---|
| **Min Frames** | 2 | Require 2–99 usable measurements of each position in the same band. A flash seen once can still qualify. To focus on multiple detections use **Seen repeatedly** in the results. |
| **Threshold** | 5.0 sigma | Set the minimum source signal-to-noise ratio (S/N) from 1 to 50. Lowering this can reveal fainter peaks and increase the number of artifacts. A separate test still requires a significant change. |
| **ROI** | 3% | Exclude a border of 0–45% of the shorter image dimension on each side. The measurement also needs room for the source and its surrounding sky, even at 0%. |
| **PSF** | Spatial | **Spatial** fits how star profiles change across the field when the data support it. **Global** uses one profile per exposure. **Off** runs direct photometry alone and disables **Reference**. |
| **Reference** | Leave one out | Compare each image with up to five others, or reserve **First 2** through **First 32** as an early reference stack per filter. |
| **Fit host** | Checked when available | Also search for point sources against a model of the galaxy. Available with **Spatial** or **Global** and **First 3** through **First 32**. |
| **Covariance** | Checked when available | With **Fit host**, account for neighboring pixels that share noise and for later measurements that share a reference. Search several visits together for a faint brightening. |
| **Field stars** | Checked when available | With **Covariance**, estimate the stellar PSF from comparison stars across the full image, including the excluded border. |
| **Scale** | Checked when available | Use field stars for relative brightness. Clear this to keep the stellar PSF while estimating brightness from a ring around the nucleus. |

**Fit host**, **Covariance**, **Field stars** and **Scale** are in the **Host fit** menu. The button shows whether the fit is on for the next search.

Run **Search** again to apply changes. If a folder gives no results, check for enough overlapping images in the same filter, skipped measurements, saturation and absent sky coverage before lowering the threshold.

### Choosing a reference

If you have eight quiet exposures and two later exposures in the same filter, select **PSF > Spatial** and **Reference > First 8**. The first eight images supply a deep view of the galaxy before the event. Only the last two are searched for changes. Their light cannot enter the reference. The full light curve still includes the earlier measurements.

![SN 2023usm with eight earlier ZTF images in the reference and two later science images.](images/transient_nucleus.png)

In this example the tenth exposure has a positive residual near the nucleus. The **Difference** readout shows the number of reference images actually usable at that position. The **Inspector** lists the files. The **Work Log** shows the last reserved time and how many images supported a spatial fit. A spatial comparison can include frames that used a global profile.

- Check the timestamps before reserving images. CAst sorts by observation time in each filter. **First N** requires a distinct, valid `DATE-OBS` on every input in the band, at least two usable references and at least one later exposure. A failed early frame still occupies its original slot. The next science image cannot take its place.
- The count applies separately to each filter. If the bands have different numbers of quiet visits, search them separately. A date gap alone cannot show that the object was quiet.
- With unknown event dates, use **Leave one out** to search all visits. An event present in several frames can then contribute to its own comparison and appear weaker. To reproduce the previous search, choose **Global** and **Leave one out**. Export each run under a different name to compare results.
- Retain surrounding stars when making cutouts. If the galaxy fills the image, the fit may have too few stars for registration. The log reports fallback to direct measurements.

### Searching near a bright nucleus

Choose as many quiet, well-aligned images as you can verify in the same filter. For five earlier images and two later ones, set **Reference** to **First 5**, leave **Fit host** checked and run **Search**. Look for **Joint fit used** in **Work Log**. It gives the number of local regions tested and how many distinct peaks they added. At least three reference images and one later image must be usable at the same position. A field with too few stars for ordinary subtraction may still support a local fit.

![An artificial point source added to the final two Pan-STARRS1 visits of NGC 4369. The middle stamp shows the host model and the right stamp shows a compact positive residual.](images/transient_joint.png)

With **Covariance** unchecked you can reproduce the previous joint fit. In this exercise we added a point source to two public Pan-STARRS1 exposures of NGC 4369. The host alone is visible in every exposure, so **Seen 7/7** does not tell you how long the event lasted. **Difference** shows frame 6 at +9.2 and the combined score of 9.8 from the later visits. **Inspector** identifies the files used. Check that the signal stays in the same place as the seeing changes.

To compare with the earlier fixed-stack search, uncheck **Fit host** and rerun with the other settings unchanged. This also turns off the extra rejection of sharp pixel defects spread by resampling. If the onset is unknown, **Leave one out** keeps all visits searchable and disables the host fit.

### Calibrating a bright nucleus with field stars

Keep the surrounding star field in every image. If a galaxy fills a small cutout, include a wider view of the same exposure when preparing the input files. Use only one copy of each exposure. **ROI** lets you search a smaller area without cropping out the comparison stars. For example, a 33% border on a 1536-pixel square leaves roughly 520 pixels across the middle. Stars in the border can calibrate the host fit without becoming new candidates there.

Choose **Spatial**, reserve at least three earlier images with **Reference**, and keep **Fit host**, **Covariance**, **Field stars** and **Scale** checked. CAst measures the stellar profile separately from the galaxy. When the comparison stars support a change in shape across the image, **Spatial** predicts the profile at the nucleus. **Global** uses one field profile. Neither setting downloads additional images.

Open **Inspector** to see each visit’s star count, model and relative brightness scale. A scale of 0.8 means that comparison stars gave about 80% of their reference counts. The percentage beside it estimates internal scatter in the scale. Changes in seeing, color or detector response can cause additional errors. Only the earlier visits define the comparison brightness. The scale is relative and cannot supply a calibrated magnitude.

To test sensitivity to the brightness estimate, clear **Scale** and run **Search** again. The field PSF stays active. A ring around the host now supplies the relative scale. In PS1 tests this recovered some additional faint sources and produced more rows to review. A new row in either mode can still be a subtraction artifact. Check the unchanged images before interpreting it. Clear **Field stars** to return to the earlier covariance fit.

If there are too few reliable stars, the host fit can still use a local profile or the image seeing estimate. A visit can have a stellar profile without a reliable scale. A scene needs at least two usable reference stamps with independent scales. Other usable stamps use a ring around the nucleus to estimate relative brightness. Compare **Field stars** off and on if the two approaches disagree, then check the unchanged images for similar residuals.

In the CSV, `field_star_count` counts comparison stars used for shape, `field_psf` identifies the fitted model, and `field_matches` counts stars in the brightness solution. `field_scale_error` is a fraction, so 0.01 means 1%. These per-frame columns describe available calibrations. On the residual row, `field_calibration` indicates that the joint fit used an independently measured stellar profile in its references or contributing science visits.

![The NGC 2960 practice search with Field stars enabled. The selected artificial brightening has a compact positive residual near the galaxy center.](images/transient_field.png)

**Try the NGC 2960 practice images.** With the wide PS1 sample available, run `python -m scripts.covariance_example --galaxy NGC2960` once to make the practice folder. The final four images contain an artificial source. Never report it as a discovery.

Open `_tmp_wide/NGC2960-Practice`. Use **Min Frames 2**, **Threshold 5**, **ROI 33%**, **Spatial**, **First 5**, **Fit host**, **Covariance**, **Field stars** and **Scale**. Look near RA 145.15159°, Dec +3.57703°. In the offline example, frame 6 scores +6.57 with a global stellar PSF from eight stars and a relative scale of 0.6255 from seven matches.

Now search the unmodified `_tmp_wide/ps1/NGC2960` images. The nearby candidate disappears. Clear **Scale** and compare both folders again. A nearby candidate now appears even in the original images. This is why an original-image check matters. Even in the improved fit, the reported residual flux in frame 6 was about 3.4 times the added counts. Use this example to practice finding and checking a position. Measure the brightness separately.

### Combining faint visits

Keep **Covariance** checked when working with resampled images, such as Pan-STARRS1 warps. Check **Work Log** for the number of images with enough blank sky to measure the noise pattern. Include distinct exposures only. Copies of the same observation would count the signal twice.

![Transient Finder showing a Pan-STARRS1 exposure of NGC 5576 with a simulated brightening. The best single frame scores 4.5 and the four-visit combination scores 5.0.](images/transient_covariance.png)

In the NGC 5576 practice folder, choose **Spatial**, **First 5**, **Fit host** and **Covariance**. Clear **Field stars** to reproduce the original exercise. Set **Threshold** to 5 and click **Search**. We added a simulated point source to the final four exposures. Look for **Joint fit with covariance** on the **Difference** tab. The strongest visit scores 4.50. Together the four visits reach 5.03, displayed as 5.0. The preview shows the strongest visit in that group. Check the contributing files in **Inspector** and blink them against the earlier images.

For a second exercise, open the NGC 3158 practice folder with the same settings. Look near RA 153.46052°, Dec +38.76500°. The injected brightening reached 3.55 in its strongest exposure and 5.09 across four. Four of the five early images were usable there. Clearing **Covariance** removed this position from the results in the benchmark. Both examples use artificial sources and should never be reported as discoveries.

A combined score can come from just part of the time series. For example, a brightening seen in two adjacent exposures can fade before the end. Use the score to prioritize review. Searching many positions and time spans increases the chance of a random match, so a score of 5 has no fixed false-alarm probability. To compare with the previous joint fit, clear only **Covariance**, run the same folder again and compare positions across the two exports.

## Candidates and Review UI

### Candidate Table

Sort with the column headings. The default order puts the strongest measured changes first. **Seen once** and **Seen repeatedly** filter the existing rows. The counter shows visible rows and total candidates. Select **All candidates** to restore the full list.

| Column | Meaning |
|---|---|
| **Candidate** | Rank ID for this search. Use coordinates, filter and time to compare different searches. |
| **Change score** | A signed **Δ** shows how much brighter (+) or fainter (−) the source is than its matched reference in units of estimated error. A joint fit can show a stronger combined score from several visits. Other values are direct change scores. Sort by strength regardless of sign. |
| **Filter** | Band as recorded in the image header. A dash means no usable label. |
| **Seen** | Exposures above the source threshold divided by all usable measurements. A positive difference also counts, even when a galaxy hides the peak on the original frame. |
| **Flux ratio** | Brightest relative flux divided by the larger of the faintest flux and its uncertainty. A large value with a faint point near zero gives only a rough indication of amplitude. |
| **RA**, **Dec** | Residual centroid for a Δ row, otherwise the mean sky position of the associated peaks, in degrees. |
| **Nearest Gaia** | Closest comparison star to a detection and its separation. The usual query covers Gaia DR3 down to G = 18. A blank entry can mean the catalog was unavailable. |
| **Label**, **ML Score** | Your saved classification and any local model prediction. |
| **Median S/N**, **First UTC**, **Last UTC** | Median signal-to-noise ratio and first and last times of detections, including the selected residual when that exposure has no independent peak. The light curve may cover more frames. |

### Difference

The **Science** image is the selected exposure after matching. **Reference** combines the comparison exposures. The two left images share a stretch. The right image shows the signed difference with its own stretch. White means brighter in the science image, black means fainter, gray means unchanged and blue-gray means there is no valid comparison. Look for a compact spot centered between the gold ticks. A bright and dark pair often signals motion or imperfect alignment. Rings around several stars suggest a seeing mismatch.

For **Joint fit**, **Host model** shows the predicted galaxy and background in the selected visit. Both left stamps use the same noise filter. The residual has a separate stretch. The signed score is for that one visit. When the readout also gives a **Combined score** or **Combined S/N**, the table uses that value. The light curve and image overlay still include the host light.

**Show frame** opens the original science exposure. The comparison stays on the selected event when you blink other frames. Hover over the readout or open **Inspector** for the reference files. Rows found only by direct photometry have no difference preview. A blank preview for these rows does not imply zero change.

### Light curve

Each point is a measurement at the same sky position, even if CAst found no distinct peak there in that exposure. Relative flux uses a reference exposure within the filter. Low or negative flux can occur after sky subtraction. The vertical bars show estimated one-sigma uncertainties including a calibration allowance.

- Click a point to show its image. With the plot focused, use the left and right arrow keys to step through exposures. The ring marks the current frame.
- **Faintest** and **Brightest** jump to the extreme measured fluxes. Either action stops playback. The change score may instead come from a group of exposures.
- The time axis shows elapsed time from the first measurement. With missing times or no span it uses frame number. The readout gives time or file name, flux and uncertainty.

### Work Log and Inspector

**Work Log** reports solved frames, the comparison catalog, detected peaks, candidates, skipped inputs and fallback scaling. **Inspector** lists the selected source's peak detections and forced measurements, with stellar width (FWHM), scale factor and comparison-star count where available. A brightness change that depends on a single frame with poor seeing or few comparison stars deserves extra scrutiny.

### Image Panel

- Scroll to zoom and drag to pan at any time, including during playback. **Center** moves to the selected source at your current zoom and **Fit** shows the whole image. **Display** adjusts stretch, curves and inversion for viewing only. It also has an option to center each candidate when you select its row.
- **Marker** sets the shape, color and thickness of the marker. Choose **Square aim**, **Circle**, **Corner brackets**, **Open crosshair**, **Pointer** or **None**. CAst remembers your choice.
- Select multiple rows with `Ctrl` or `Shift` to mark several candidates. The active row uses your marker and the others are blue. `Ctrl+A` selects the visible candidates. The active row drives the light curve and playback. Where possible, switching candidates keeps the current exposure.
- Use the previous and next buttons, the slider or the frame list to change images. Click the image first to use the left and right arrow keys, and `Space` to start or stop **Blink**.
- Open the frame list to choose which images blink. Check at least two. The previous and next buttons follow the same choice, while the slider and list reach every frame.
- **Blink** plays the checked frames in time order. Your zoom and position stay put, and CAst corrects for small pointing shifts so the candidate holds still. Choose 0.10, 0.18, 0.35 (default), 0.50 or 0.70 seconds per frame. A marker on a faint image can show a projected position without a visible peak.
- **Info** shows or hides the measurements over the image. The overlay gives the current exposure's relative flux, source S/N and FWHM when available. Source S/N uses the statistical error before the calibration allowance.

## Checking a Candidate

1. Compare the shape of the bright source with nearby stars. A single sharp pixel, streak or patch on a diffraction spike suggests an artifact.
2. Blink all available exposures. If several objects brighten or fade together, inspect image quality, scale factors and registration. A single exposure can also contain an asteroid.
3. Check **Nearest Gaia** and [Sky Explorer](sky_explorer.md). A neighboring star is useful context. The search keeps changes near cataloged objects, including variables and blended sources.
4. For a drifting object use **Asteroid / Comet Detection**. For a stationary change, check transient and variable-star catalogs, confirm the astrometry and seek independent images before reporting it.

## Exports

**Export CSV** saves one row per candidate and usable exposure, including faint measurements and candidates hidden by the table filter. The default name is `transient_curves.csv`. It records position, band, UTC time, relative flux and uncertainty, both change scores, source S/N, peak detection flag, exposure, seeing, sky noise, scale, comparison count, any Gaia offset warning and file path relative to the opened folder.

`peak_detected` means an independent image peak joined this group. A forced measurement can have useful signal even when that flag is zero. An unusable frame has no measurement row. For a Δ candidate, the selected event row has `difference_snr`, `difference_flux`, `difference_error` and `reference_files_json`. For `difference_method=matched`, these report a signed change on the scale of `subtraction_anchor`. The subtraction scale and two registration shifts describe the transformation of each usable exposure. `direct_change_snr` comes from the original light curve. Its relative flux can include galaxy light and use a different normalization. Keep the two flux series separate. In fixed-stack searches, `reference_role` separates earlier and later frames. `psf_model` gives the fitted model per registered frame. The event row also records `difference_reference_mode` and `difference_psf_model`. Blank model fields indicate that no fit was used there. Keep the original images and search settings with the export.

For `difference_method=joint_host`, the signed flux and uncertainty use the selected science exposure's count scale. The event has `difference_psf_model=local`. The `joint_science_files_json` list identifies the later exposures used, while `reference_files_json` lists only earlier exposures. A nonempty `joint_snr` gives the combined change score. The individual flux and uncertainty still refer to one exposure. On the event row, `covariance_fit` is 1 for the covariance-aware model and 0 for a scalar fit, including a scalar retry. It is empty for other methods.

**Export blink** saves the checked frames of the current candidate as a looping GIF or an MP4 with the chosen interval, zoom, display stretch, markers and visible overlay. Turn off **Info** before exporting if you want just the marked image.

## Machine Learning Assist

In the **Labels** menu, **Review labels** opens the cutout review for the full result set. Save examples locally as Real, Artifact, Known Object, Moving Object, Noise or Unsure. **Train model** uses saved labels to train a local random forest and updates **ML Score**. It requires examples from at least two classes. Check the training summary in **Work Log**.

Existing labels are preserved. Changes in source positions and measured features can affect label matching and older model scores. Review recent examples and validate the model on separate observations before relying on it. The search works without a model.

## The Search Pipeline

CAst estimates the shape of a star in each exposure and searches for compact peaks. It groups peaks at similar sky positions, then fits a point-source brightness at each position in all usable same-filter frames. It uses nearby sky for background and overlapping high-signal stars to put the frames on a common relative scale. With too few suitable stars it falls back to exposure time or unity scaling.

CAst also measures the point spread function (PSF), the way the image spreads light from a single star. It aligns stars, adjusts the relative brightness and matches the blur between exposures. CAst compares images in the same filter. It matches the blur of each pair before stacking and gives more weight to sharper, quieter reference images. This suppresses constant galaxy light and lets a residual seed a candidate even if the original frame shows no separate star. Saturated cores, missing pixels and sharp impulses can remove a comparison from the reference at a given position.

Check **Work Log** for the number of frames used in subtraction. Registration needs at least eight matched stars. Spatial fitting needs at least 24 usable stellar profiles and must predict their shapes more accurately than a single model. CAst can fall back to a global profile or, if registration fails, direct measurements. A direct candidate also needs evidence of a change in the matched images when every measured science epoch has coverage.

With **Fit host**, CAst also looks for bright extended peaks on an early image. It fits a shared galaxy from the earlier visits and searches within one stellar width of each peak for a brightening. It allows small changes in alignment, sky level, seeing and brightness scale. A single visit needs a score of at least 5.5. A stronger combined score needs at least 5 and two visits at 2 or more. A higher **Threshold** still applies. The fit can skip regions with saturation, missing pixels or poor overlap. The ordinary searches continue to check for fading sources.

With **Covariance**, neighboring pixels with shared noise carry less independent information. A visit with too little quiet sky uses a single noise estimate. A combined fit accounts for the shared uncertainty in the early galaxy model. For up to 64 usable later visits, the search also tests shorter runs of consecutive usable images. These need an adjusted score of at least 5.5. Longer sequences use the full stack and individual visits. When the covariance fit falls short, a scalar fit can still qualify if the covariance fit shows supporting signal at the same position and time.

With a fixed stack, the direct check compares individual later visits and their weighted mean with the earlier mean. In leave-one-out mode CAst compares individual measurements with the rest and, for sequences of at least four frames, compares earlier and later groups. It checks that a change persists when measured at a more uniform angular resolution. Up to 25,000 peaks per image enter the shape check. The table retains up to 500 of the strongest candidates.

## Limitations

A passing row calls for review. Seeing changes, blended stars, moving objects, detector defects and galaxy structure can all produce convincing changes. Weak changes can still disappear against a bright nucleus. The reference comes from the current folder and may include light from the event. With only two exposures you can measure a difference but cannot tell which one represents quiescence. Include several images from before the event when available and avoid duplicate copies of the same exposure. CAst does not track moving objects, classify astrophysical events or produce calibrated magnitudes. Use follow-up observations and dedicated photometry for scientific claims.
