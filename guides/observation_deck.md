# Observation Deck

## Introduction

**Observation Deck** shows everything you have imaged, object by object, on a map of the sky. Point it at the folders that hold your imaging sessions, and it reads the header of every image inside them.

It only reads your images. The library, small preview pictures, and search reports are saved in CAst's own data folder, so reopening the mode does not rescan your folders.

### What you can do with this mode

- **Remember what you imaged.** Every object is listed with a picture, its total exposure, nights, and filters. The Home screen shows your totals and how many things are waiting for a look.
- **See your true fields of view.** The map draws each frame with its real size and camera angle.
- **Look up any night.** See the exposures, such as *L 24 × 300 s*, and open the folder they are in.
- **Check your archive for new light.** The **Briefing** compares your nights and shows what changed.
- **Ask about it.** Type a question in the box at the top, such as *How many hours of Ha did I take in 2025?*

---

## The Overview

### Step 1: Add a Folder

On the Home screen, click **Observation Deck** in the top bar, or choose **Mode > Observation Deck** from any mode. Then click **Add Folder** and pick the folder that holds your imaging sessions, for example `D:\Astrophotography`. CAst scans every supported image under it. You can add more than one folder. After adding or removing images on disk, choose **Rescan Folders** in the **•••** menu.

If you only move folders around, you do not need to rescan. When the deck opens, CAst looks inside your master folders for images that moved and updates where they are. It recognizes them by capture file names that include the date and time. Images it cannot find still count in your totals until you rescan, and their objects show **Files not found** instead of a picture. Images on a disconnected drive are left as they are.

### Step 2: Find an Object

The list on the left shows your most recently imaged objects first. Use **Find an object** to search by name or designation. **Everything I Imaged** goes back to the whole archive.

CAst groups images by the object in their headers and by where they point, so `M 31`, `NGC 224`, and an unnamed folder of Andromeda images become one object. If the headers name no object, CAst uses a folder name that matches a known object, or the brightest cataloged object in the frame.

### Step 3: Explore the Map

- **Zoom** with the mouse wheel, **+** and **−**, or the plus and minus keys. The sky under the cursor stays in place.
- **Move** by dragging or with the arrow keys. North is always up, and the map stops at its edges. Press Home for the whole sky.
- **Jump** to a constellation with the buttons above the map. Click the small map in the corner to return to the whole sky.
- **Choose** an object by clicking its frame. **Zoom to Frame** moves in close, and **Show in Atlas** opens Sky Atlas at that object.

Frames are drawn at their true size, so two frames overlap on the map only where the images do. A flat map stretches the sky sideways toward the poles, so frames and their pictures widen and curve there in the same way. A frame that would be too small to see gets a small fixed size until you zoom in, and the label in the corner says so.

A solid outline comes from a plate solution. A dashed outline has only a pointing position in its header, so its angle is unknown and it is drawn upright. Images without any sky position stay in the list but not on the map. When zoomed in, the map ends at 85° north and south. Use **Show in Atlas** for objects closer to the poles.

### Step 4: Read What You Took

The panel under the map describes the chosen object, or your whole archive:

- **Your Archive** shows your totals and the objects you imaged longest, with each bar divided by filter. Point at a bar to read its filters. Click one to open that object. For a chosen object, this card shows its whole picture, dates and equipment instead.
- **Exposure by Filter** compares your filters, and broadband with narrowband. Its colors are the key to the other charts. For a chosen object it is called **What You Took** and also lists the number and length of exposures. Click a filter to show only that filter in all three cards, and click it again or choose **Show All** to go back.
- **Imaging History** shows your hours month by month, divided by filter. Point at a month to read them. **Nights** lists every night with its exposures and folder. Double-click a night to open its folder.

The deck uses the colors of your CAst theme, including the filter colors. In a narrow window the folder column is hidden to leave room for the numbers.

A session that runs past midnight counts as one night, dated by the evening it began. Set your time zone under **Settings** if the dates look one day off.

### What Counts Toward Your Totals

Hours, nights and image counts come from raw images only, and each exposure counts once:

- **Raw images** are FITS and XISF images and camera RAW files that have not been processed.
- **Copies** of an exposure do not count again, in any folder or drive. CAst recognizes them by their start time, camera, filter and exposure time, or by a capture file name that includes the date and time. The original counts. If only an approved copy from PixInsight SubframeSelector is left (its name ends in `_a`), that copy counts, because it holds the same raw data.
- **Processed images** do not count: calibrated, registered, normalized or starless images, stacks and masters. This is also true when their raw images are gone.
- **JPEG, PNG and TIFF pictures** do not count, including the small previews some cameras save beside each image. They can still be used as an object's picture.

Choose **•••** > **What Is Counted…** to see how many images count and why the others do not. An object that has only pictures or stacks stays in the list with no hours.

---

## Managing Folders

To take a folder out of the deck, choose **•••** > **Remove Folder** and pick it. Nothing is removed from your disk.

To leave images out of the totals, the Overview, and searches, ask the [AI Assistant](ai_assistant.md) to exclude them and give it their full paths, or let it look for duplicates as described below. Copies of a timed exposure are already left out for you. It asks for your approval first. To count them all again, choose **•••** > **Count Excluded Images Again**. The files are not moved, renamed, or deleted.

---

## Searching Your Archive for Supernovae

A supernova shows up as a new point of light that stays in one place for weeks. The **Briefing** looks for that in images you already have, and lists objects that gained images since you last looked at them.

### Which images can be compared

CAst groups images by sky position, camera, image scale, and filter, so the same galaxy in two folders counts as one field. A field can be searched when it was imaged on at least two nights. **Choose Fields…** lists the fields that cannot be searched below the others, with the reason:

- **Imaged on one night only.** A second night is needed to see a change.
- **No sky position or image scale in the headers.** Plate-solve the images first.
- **Raw color-camera frames.** Use **Prepare OSC / Bayer**, then add the prepared images to the deck.

CAst uses up to three images from each night and up to 40 for each field. Longer time spans are better: a supernova may not change noticeably in one or two days.

### Run a search

1. Open the **Briefing** tab.
2. Click **Find Supernova Candidates**. The ten best fields are chosen for you. To change them or see why others cannot be compared, click **Choose Fields…** first.
3. Wait for the search, or keep using the deck while it runs. **Stop** keeps the fields that are already finished.

### Read the results

- **Worth following up**: bright on two or more nights, and not on a Gaia star or a known variable star.
- **Needs a check**: something changed, but CAst could not rule out other causes. For example, it was bright on one night only, or a catalog did not answer.
- **Probably not a supernova**: a known variable star or asteroid, something seen in a single image, or a source that brightened more than once. Check **Show ruled out and dismissed** to see these.

Select a finding to see the same patch of sky before and now, the difference between them, its brightness in every image, and what CAst checked. **Blink Images** opens it in Transient Finder. **Check Transient Name Server** opens the public list of reported transients at that position.

**Dismiss** hides a finding, also in later searches. **Keep Watching** marks it as one you want to follow. It does not search on its own: search the object again when you have new images.

A candidate is not a discovery. Blink the images, check whether it is already reported, and confirm it with a new image first. Finding nothing only means nothing was seen in those images, down to their depth.

The latest report is saved with the deck. Findings from an earlier session keep their pictures and brightness curve, but need a new search before **Blink Images** works.

### Ask in your own words

Type a request in the box at the top and click **Ask AI**, for example:

`Check my deck for possible supernova candidates.`

The AI Assistant asks CAst which fields can be compared, proposes a search, and waits for your approval. CAst does the measuring and grading, and the assistant explains the report. This needs an AI provider set up in **Settings > AI Assistant**. The **Briefing** works without one.

### What leaves your computer

Your images are never uploaded by a search. CAst sends sky positions to VizieR (Gaia and VSX), and sky positions with times to SkyBoT, to rule out known objects. If you use the AI Assistant, your question and the text results, such as target names, dates, and candidate positions, go to the AI provider you chose.

---

## Finding Duplicate Images with the AI Assistant

Archives often contain copies: a backup folder inside the master folder, or the same sub saved twice in different formats. The deck already counts each of these exposures once. Use this check to see which files are copies, or to find copies of images that have neither a start time in the header nor a capture time in the file name.

Open **Tools > AI Assistant** and ask, for example:

`Build an Observation Deck from D:\Astrophotography, but leave out images that are copies of each other.`

The assistant can add the folder to the deck, look for duplicates, and exclude the copies. It asks for your approval before adding the folder and before excluding anything.

It reports two kinds of duplicates:

- **Exact copies** have identical file contents.
- **Same-exposure copies** record the same exposure (same `DATE-OBS`, exposure time, filter, camera, and image size) but differ in bytes, for example a FITS sub also saved as XISF. These are likely copies, so check the list before excluding them.

A raw light and its calibrated version are not reported as copies, because the deck counts only the raw one.

For each group, the assistant suggests keeping the file nearest the top of the folder tree and excluding the rest. Duplicate search only reads your files, and exclusion only changes the deck's statistics.
