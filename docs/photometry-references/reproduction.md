# Reproducing a differential-photometry result

Start with the same calibrated pixels and the same target, comparison and check stars. A comparison between independently selected ensembles tests two complete workflows at once. Fixing those choices first makes it possible to locate a disagreement in one frame before interpreting an entire light curve.

## Reference cases

| Case | Inputs and expected evidence |
|---|---|
| **AAVSO spreadsheet reduction** | Open the [original workbook](https://aavso.org/wp-content/uploads/2026/07/DSLR-Data-Reduction-English.xlsx) alongside its [instructions](https://aavso.org/wp-content/uploads/2026/07/DSLR-Reduction-Intermediate_Spreadsheet_V2.6.pdf). The populated Data sheet contains target HD 157487, check HD 157316, six comparisons and ten exposures in rows 11–20. In the saved workbook, the first observation at JD 2456908.86616319 gives transformed V = **7.670870** for the target and **6.642745** for the check (Calculations!C68, E68). The averaged-image results are **7.664270** and **6.649145** (C55, E55). These values round the stored cells to six decimals. Reproduce them from the workbook's instrumental inputs and settings when validating that specific reduction recipe. They exercise the arithmetic after extraction. |
| **Single comparison with a known answer** | Construct linear, unsaturated sources with known centroids and an uncontaminated sky. For net fluxes of 20,000 and 10,000 counts in the same exposure and a comparison catalog magnitude of 12.000, the target-minus-comparison magnitude is −0.752575 and the target magnitude is 11.247425. Multiplying both fluxes by the same factor must preserve both results. Shift the sources across a pixel boundary to expose aperture-integration differences. |
| **Real variable with a commercial comparison** | Tycho distributes **V0544 And**, 100 frames (253 MB), and **NGC 7790**, five frames (175 MB). Use the first for an unbinned stellar time series. Inspect the second set's passbands and standard-star coverage before using it for transformations. The publisher lists different datasets for demo mode, so record the edition used for a stellar reduction. The image archives remain on the [publisher download page](https://www.tycho-tracker.com/download/). |
| **One, two and three or more comparisons** | Repeat the same calibrated frames with predetermined star lists. Include one faint comparison and one held-out check star. MaxIm changes the error definition with ensemble size. Mira exposes distinct uncertainty columns. Record each package's named output and the exact ensemble used on every frame. [MaxIm equations](https://cdn.diffractionlimited.com/help/maximdl/Photometry_Calculations.htm) · [Mira uncertainty definitions](https://mirametrics.com/help/mira_pro_x64_881/source/photometric_error_definitio.htm) |
| **Quality and reporting edge cases** | Include saturation, a drifting centroid, a contaminated annulus, a comparison leaving the frame, and a known timestamp crossing UTC midnight. Test untransformed mono and Bayer channels, a transformed B/V pair and an upper limit. Preserve accepted and rejected rows and their reasons. Use [AAFF v2.0](https://aavso.org/wp-content/uploads/2026/07/AAVSO-AID-File-Format.pdf) for field semantics. |

## Capturing a reference run

1. Record package version, edition, operating system, camera profile, source file names and hashes, calibration master hashes, gain units, time convention, exposure duration, passband and catalog/sequence version. Preserve the selected stars and the reviewed parameter file or screenshots. Use the same calibrated frames in each package for the first pass.
2. Reduce one representative image manually. Set the source radius, inner/outer sky radii in pixels, centroid rule, background method and measurement units. Record whether labeled sizes are radii, diameters, gaps or widths. Disable adaptive sizing, binning and detrending for the first run where supported. Record any default the program cannot expose or change.
3. Record per-star centroid, effective area, sky per pixel, aperture sum, net counts, exposure-normalized flux, SNR and instrumental magnitude wherever exposed. Then record ensemble members and weights, zero point, target magnitude, independent check magnitude and uncertainty. Mark unavailable intermediate fields explicitly. Keep the original CSV/table and AAVSO text file.
4. Run the full sequence with the same settings. Join on immutable frame identity, target and passband. Preserve each original timestamp for an independent time check. Compare frame acceptance separately from values on the intersection of accepted frames. Repeat with normal automatic settings to assess the observer's default experience.
5. Validate the exported report semantically. Match identifiers, filter, transformation status, magnitude type, comparison/check roles and chart exactly. Check the serialized JD against the independently derived UTC midpoint, rounded to six decimal places. Validate single-comparison and ensemble rows separately. Retain the analysis time scale for phase fitting. Submission to the live database is unnecessary for this comparison.

## Deciding what agreed

| Comparison | Evaluation |
|---|---|
| Defined arithmetic | Compare unrounded values in the same units. For the displayed six-decimal reference values above, use half the last displayed unit as the rounding allowance when the algorithms and inputs match. |
| Instrumental measurements | Compare net counts before comparing zero points. Mira's documented flux uses electrons/s. A constant offset in instrumental magnitude can arise from gain, exposure normalization or an additive zero point. Verify the conversion explicitly. [Mira magnitude calculations](https://mirametrics.com/help/mira_pro_x64_881/source/magnitude_calculations.htm) |
| Time series | Report matched and unmatched frame counts, median signed CAst-minus-reference residual, robust scatter (1.4826 × median absolute deviation about the median), largest residual and the frame on which it occurs. Inspect residuals against time, seeing, background, brightness and airmass. Compare the independent check curve as well as the target curve. |
| Uncertainty | Compare exported errors under the two documented models, then compare repeatability of the independent constant star with its predicted uncertainty. Reductions of the same pixels share noise. Adding both errors in quadrature assumes independence and can conceal a systematic difference. |
| Acceptance | Set a science-driven tolerance per quantity and fixture before examining results. Derive formatting tolerances from the export precision. For stellar magnitudes, use the intended science precision and reference-star repeatability. Record the rationale and pass/fail per metric. A constant magnitude offset, a time shift and excess scatter require different diagnoses. |

## CAst result on the AAVSO E7 workbook

CAst reproduced the workbook's **uncorrected** target and check-star magnitudes on all ten exposures. The largest absolute difference across the 20 values was (1.8 × 10⁻¹⁵) mag. The saved workbook selects a color-transformed V result. CAst's untransformed TG result averaged **0.110980 mag fainter** for HD 157487 and **0.010395 mag brighter** for HD 157316 than that V result.

| Exposure | CAst target TG | Workbook target V | CAst − workbook | CAst check TG | Workbook check V | CAst − workbook |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 7.779417 | 7.670870 | +0.108546 | 6.629917 | 6.642745 | −0.012828 |
| 2 | 7.775583 | 7.674370 | +0.101213 | 6.632083 | 6.652245 | −0.020162 |
| 3 | 7.759000 | 7.642870 | +0.116130 | 6.633000 | 6.638245 | −0.005245 |
| 4 | 7.780750 | 7.669370 | +0.111380 | 6.631750 | 6.641745 | −0.009995 |
| 5 | 7.767417 | 7.650370 | +0.117046 | 6.660917 | 6.665245 | −0.004328 |
| 6 | 7.791000 | 7.677870 | +0.113130 | 6.644500 | 6.652745 | −0.008245 |
| 7 | 7.779167 | 7.666370 | +0.112796 | 6.627167 | 6.635745 | −0.008578 |
| 8 | 7.778500 | 7.671870 | +0.106630 | 6.647000 | 6.661745 | −0.014745 |
| 9 | 7.773000 | 7.658370 | +0.114630 | 6.645500 | 6.652245 | −0.006745 |
| 10 | 7.768667 | 7.660370 | +0.108296 | 6.635667 | 6.648745 | −0.013078 |
| **Mean** | **7.775250** | **7.664270** | **+0.110980** | **6.638750** | **6.649145** | **−0.010395** |

**Inputs and execution.** The source images had already been measured in MaxIm DL. For each workbook row in `Data!L11:S20`, we passed its green instrumental magnitudes to CAst's production `compute_standard_magnitude_context`, once with the target and once with the check star. Both used the same six independent comparisons. The adapter supplied their V magnitudes from `Data!F5:K5` in CAst's supported VSP catalog slot solely to exercise the calculation with exactly the workbook values. Their original catalog provenance was not independently verified. The workbook gives no per-exposure magnitude errors for weighting, so CAst used its arithmetic-mean fallback. Its results agree with `Calculations!AG68:AH77`. This tests the reduction downstream of pixel measurement. [CAst standard-magnitude calculation](../../photometry_app/core/standard_magnitude.py) · [Original workbook](https://aavso.org/wp-content/uploads/2026/07/DSLR-Data-Reduction-English.xlsx) · [Workbook guide, p. 8](https://aavso.org/wp-content/uploads/2026/07/DSLR-Reduction-Intermediate_Spreadsheet_V2.6.pdf)

**Cause of the mean offsets.** In the saved workbook, `Calculations!A40=1` selects transformation without extinction and `C40=2` selects V. The workbook averages each comparison's green instrumental magnitudes over the ten exposures. Across the six comparisons, it fits catalog V minus mean instrumental green against catalog B−V. Independently refitting those inputs gives slope **−0.1401551835** and intercept **−5.9732158771**. Applying that intercept and slope to each target/check catalog color and adding the frame's instrumental green reproduces all 20 saved transformed values within **1.8 × 10⁻¹⁵ mag**. The check star is excluded from the fit. Its catalog B−V is 0.382, the ensemble mean is 0.456167 and the target is much redder at 1.248. The slope times the difference between ensemble and star color accounts for the signed mean offsets shown above.

**Cause of the frame-to-frame differences.** CAst derives one zero point per exposure. The workbook's selected regression reuses one intercept across the series. The departure of each frame's zero point from its ten-frame average adds the same residual to target and check, ranging from **−0.009767 to +0.006067 mag**. The catalog-color term plus that frame term explains each of the 20 differences.

**Native transformed V.** CAst's paired B/V transformation reported `No transformation profile selected.` with the workbook inputs alone. It requires a separately validated instrument profile and uncertainty information. The E7 comparison stars also span at least 5.22° (HD 159707 to HD 156236), exceeding the native transform's 1° field-diameter limit. The independent workbook refit above verifies the origin of the difference. It does not establish a native transformed CAst measurement for this field. [CAst paired transformation](../../photometry_app/core/transformation.py)
