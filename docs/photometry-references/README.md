# CAst variable-star photometry reference library

Reviewed 2026-11-28. Start with the [CCD/CMOS guide](https://aavso.org/wp-content/uploads/2026/07/CCD-CMOS-English.pdf) for monochrome observations or the [DSLR guide](https://aavso.org/wp-content/uploads/2026/07/DSLR-English-1.4.pdf) for one-shot color. Use the [AAVSO AID File Format v2.0](https://aavso.org/wp-content/uploads/2026/07/AAVSO-AID-File-Format.pdf) when implementing an observation export. The [publisher catalog](sources.md) records original URLs, editions and SHA-256 hashes for the local copies.

| Development question | Where to look |
|---|---|
| What should the observer measure and record? | [Observing and reporting notes](observing.md), including manual chapters, cadence, check stars, transformations and submission fields |
| What should CAst be able to do? | [Software comparison and feature inventory](software-comparison.md), with commercial workflows, numerical conventions and corresponding CAst entry points |
| How do we tell whether the results agree? | [Reproduction protocol](reproduction.md), with a worked AAVSO workbook result, a variable-star FITS series, and separate checks for flux, magnitude, uncertainty and time |

## AAVSO desk references

| Topic | Publisher material |
|---|---|
| Digital imaging | [Monochrome CCD/CMOS, July 2022](https://aavso.org/wp-content/uploads/2026/07/CCD-CMOS-English.pdf) · [DSLR v1.4](https://aavso.org/wp-content/uploads/2026/07/DSLR-English-1.4.pdf) |
| Choosing and identifying stars | [Observing cadence by variability type](https://mintaka.aavso.org/suggested-observing-cadences-variable-star-types) · [Variable Star Plotter help](https://mintaka.aavso.org/sites/default/files/VSP_Help.pdf) · [Visual observing manual](https://aavso.org/wp-content/uploads/2026/07/Visual-English-2013.pdf) |
| Other stellar observing methods | [Photoelectric photometry v3.0](https://aavso.org/wp-content/uploads/2026/07/PEP-English-3.0.pdf) |
| Measuring and transforming a sequence | [VPhot v3.2](https://aavso.org/wp-content/uploads/2026/09/VPHOT-Users-Guide-V3.2.pdf) · [Transform Generator v6.9](https://cdn.aavso.org/archive/sites/default/files/software/tg/TransformGeneratorUsersGuideUpdate2023_Final.pdf) · [TransformApplier](https://mintaka.aavso.org/transform-applier) |
| Worked DSLR reductions | [Software tutorials](https://aavso.org/wp-content/uploads/2026/07/DSLR-Tutorials-English.pdf) · [Original reduction workbook](https://aavso.org/wp-content/uploads/2026/07/DSLR-Data-Reduction-English.xlsx) · [Workbook instructions v2.6](https://aavso.org/wp-content/uploads/2026/07/DSLR-Reduction-Intermediate_Spreadsheet_V2.6.pdf) |
| Submission to the AAVSO International Database | [AID file specification v2.0](https://aavso.org/wp-content/uploads/2026/07/AAVSO-AID-File-Format.pdf) · [Current submission portal information](https://aavso.org/contributing-data/) |

## Software desk references

| Package | First document to open |
|---|---|
| MaxIm DL | [Full v6 manual](https://cdn.diffractionlimited.com/pdf/MaxIm%20DL%20Manual.pdf) · [Publisher's photometric equations, revised in v6.21](https://cdn.diffractionlimited.com/help/maximdl/Photometry_Calculations.htm) |
| Mira Pro x64 | [Aperture photometry](https://mirametrics.com/help/mira_pro_x64_881/source/aperture_photometry.htm) · [Magnitude calculation](https://mirametrics.com/help/mira_pro_x64_881/source/magnitude_calculations.htm) · [Error definitions](https://mirametrics.com/help/mira_pro_x64_881/source/photometric_error_definitio.htm) · [Worked time series](https://mirametrics.com/help/mira_pro_x64_881/source/tutorial__doing_time_series.htm) |
| Tycho Tracker | [Full v13 guide](https://drive.google.com/file/d/1CByE3bxDQyxzwe-QqqEd6dYFXiBsR56i/view), especially the light-curve workflow beginning on p. 74 |
| Astroart 9 | [Publisher overview](https://www.msb-astroart.com/default.htm) · [Batch photometry and reports](https://www.msb-astroart.com/example2.htm). The full manual is supplied with the product. |
| AstroImageJ | [Authors' expanded methods paper](https://arxiv.org/pdf/1701.04817) · [Maintained user guide](https://astroimagej.com/guides/aij/) |
| AIP4Win, Muniwin and IRIS | [AAVSO's versioned reduction walkthroughs](https://aavso.org/wp-content/uploads/2026/07/DSLR-Tutorials-English.pdf), alongside MaxIm DL |

The comparison covers functionality that contributes to a stellar differential-photometry result, from calibrated pixels through reporting. Product coverage records what the documentation establishes. A measured parity result requires a saved output from an identified build on the same inputs. Publisher documents retain their original attribution and terms.
