# CAst beginner tutorials for ogetay.com

Open the [tutorial index](index.html) in a browser. Each task has its own URL fragment. Copy the address while viewing a task to link a reader directly to it.

From Home, start with [Research Network](research-network.html) to run a beta campaign or [AI Assistant](ai-assistant.html) to ask questions in CAst. The assistant searches the [Research Network reference](../research_network.md) and [AI Assistant reference](../ai_assistant.md) locally. Keep these references in sync with the lessons. Add new bundled Markdown files to `packaging/assistant_guides.txt`.

| Observing guides | Sky exploration | Simulation guides |
| --- | --- | --- |
| [Differential Photometry](photometry.html) | [Sky Atlas](sky-atlas.html) | [Black Hole](black-hole.html) |
| [Asteroid / Comet Detection](moving-objects.html) | [Sky Explorer](sky-explorer.html) | [Galaxy Merger](galaxy-merger.html) |
| [Measure a transit](exoplanet-transit.html) | [HR Diagram](hr-diagram.html) | [Cluster Flow](cluster-flow.html) |
| | [Distance Map](distance-map.html) | [Binary Light Lab](binary-lab.html) |
| | [Deep Stack](deep-stack.html) | [Aurora & Magnetosphere Lab](aurora-lab.html) |

The [Deep Stack walkthrough](deep-stack.html#files) uses all four exposures in the SN2025rbs practice ZIP. Open the extracted `NGC 7331 practice` folder and choose **No** when asked whether the images are already aligned. The [preset](examples/ngc7331.astrostack.json), [GIF](examples/ngc7331-stack.gif) and [MP4](examples/ngc7331-stack.mp4) use the full frame. See also the [mode reference](../astrostack.md) and the [Andromeda example](https://www.ogetay.com/deep-stack/#tutorial).

## Publish

The [Citizen Astronomy introduction](../index.html) sits one level above these tutorials. Publish `guides/index.html` and the contents of `guides/assets/` under `citizen-astronomy-cast/`, keeping the `assets/` subdirectory. The introduction also uses the homepage’s videos, images and navigation stylesheet on ogetay.com, plus the font and simulation posters in `tutorials/`. The lesson builder leaves the introduction alone.

The observing previews use 299 W UMa exposures from 17 March 2026, the 76 registered 3I/ATLAS frames from 7 December 2025 and the 349 HAT-P-32b measurements from 1 December 2026 (UTC). The W UMa plot divides the target flux by the median of six individually normalized comparison stars and sets the 95th percentile to 100%. The transit plot uses the normalized flux and fit from the CAst measurements export. The beginner exercise still uses the smaller AE UMa practice set.

The [live tutorial index](https://www.ogetay.com/citizen-astronomy-cast/tutorials/) is served from the static `citizen-astronomy-cast/tutorials/` directory in the ogetay.com document root. Publish the index, all generated guide HTML files, `tutorial.css`, `tutorial.js`, `transit.js`, and the entire `images`, `examples`, and `fonts` directories together there. The index includes guide thumbnails and a registered 3I/ATLAS movie. Host the practice and full-sequence ZIPs in the sibling `datasets/` directory. The lesson header and the index link to the appropriate archive. Keep the ZIP filenames in sync with PACKS in build.py.

The homepage’s “Explore the discovery tools” and “Try it now!” buttons open the [Citizen Astronomy introduction](https://www.ogetay.com/citizen-astronomy-cast/). The example dataset link still opens the tutorial library. Guides open on their first lesson and support direct links to individual steps. The former Differential Photometry, Asteroid / Comet Detection, Sky Atlas, Sky Explorer, HR Diagram, and Distance Map addresses redirect to their respective guides. The earlier versions are stored as WordPress drafts. Each new guide links to its full mode reference in the project repository.

### HAT-P-32b example

The [exoplanet transit ZIP](https://www.ogetay.com/citizen-astronomy-cast/datasets/hat-p-32b.zip) includes all 349 exposures as 512 × 1536 pixel FITS cutouts. Extract the ZIP and open `HAT-P-32b/Frames` in Differential Photometry. Generate the light curves, select HAT-P-32 in Source Results and open Exoplanet. The [transit guide](exoplanet-transit.html) explains the fit.

The cutouts preserve the original pixel values, timestamps and sky coordinates. They omit the observing site coordinates. `Reference.csv` contains the measurements, fit and residuals from the original full frames. The cropped field can change automatic comparison-star selection. The archive is hosted separately from the website code.

## Edit a lesson

Edit the appropriate JSON file in `content/` and place replacement screenshots in the corresponding subdirectory of `images/`. Preserve existing step IDs to keep published links working. Each step specifies its starting state, ordered actions, visible result, annotated screenshot, alternative text, and onward links. A second exposure can be added using `comparison` for an interactive blink. Add further paragraphs below the visible result with `notes`. Set `unnumbered` to a short label, such as `Planet example`, for a side exercise that keeps the numbering of later steps. Use `upcoming` for a note above the lesson when it covers something that isn’t in the released version yet. After releasing that version, delete every `upcoming` line in `content/`, rebuild and publish the pages again. Text can link to a step (`#id`), a shared picture (`../images/name.png`) or an `https` page.

Run `python guides/tutorials/build.py` from the Photometry project root. The build checks screenshot paths and branch destinations before writing the static pages. The generated HTML includes all lesson text and images. JavaScript adds single-step navigation, frame comparison, and the screenshot viewer.

The landing-page animation uses a fixed sky field registered to the first FITS plate solution. The amber brackets follow 3I/ATLAS using Horizons positions at the exposure midpoints.
