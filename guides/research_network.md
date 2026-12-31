# Research Network

Use **Research Network** to help search telescope images for asteroids, transiting exoplanets and eclipsing binary stars. On **Home**, open **Research Network** and sign in or **Register** for the beta. In **Worker**, choose **Light** and set **Max batches** to **1**. In **Campaigns**, pick an open CPU campaign and click **Join & start**. Follow progress in **Worker** and check the report in **My research**.

### How independent checks work

Two different members process each new batch in paired campaigns. If CAst cannot match the results, it gives the batch priority for a third member. The network compares the three reports in pairs and reviews the evidence before using a match. Sometimes even identical measurements are hard to match when several objects follow similar paths. In that case the batch stays under investigation.

In **My research → Reports**, you can see when a third check is requested, when all three reports are in and whether your result differed from the matching pair. You keep the credits earned for a valid submission. Repeating the analysis checks the same data. Confirming a discovery can require additional observations.

### Binary Star Survey

Approved members can use a CPU to look for recurring pairs of eclipses in TESS data. The worker submits compact measurements. You earn the displayed research credits once for each valid report, even when no candidates are found. An independent review checks whether other measurements agree. A candidate still needs scientific follow-up before it can be called a discovery.

## Before your first search

The CAst beta includes the worker. You need an internet connection and an approved member account. The network supplies the images. You can participate without a telescope, your own files or an AI API key.

To search your own exposures instead, open [Asteroid / Comet Detection](asteroid_comet_detection.md) on Home.

## Register for access and sign in

1. Select **Research Network** in the top bar or **Sign in** on the Home activity bar. If you already have an approved account, skip to step 4.
2. Select **Register**. Enter your full name for discovery credit, email and a password of 15–256 characters. Confirm the password. Tick the single-name box if it applies. Only you and administrators see your full name in CAst. Members appear in rankings under a public nickname or an anonymous handle if the nickname is blank.
3. Choose **Submit application**. Eligible requests enter the automatic approval queue after five minutes. The network approves up to five members per hour. Some applications need manual review. If yours is pending, try signing in later. You only need to apply once.
4. On **Sign in**, enter your member email and password. Choose **Sign in**. **Overview** highlights your running campaign, or an open search when the worker is idle. Choose **View campaign** to inspect it before joining. **Across the network** shows progress for the whole campaign.

### Saved sign-in and password recovery

On a trusted Windows account, select **Remember sign-in on this PC** before signing in. Next time, choose **Sign in with saved password**. You still have to click the button. Signing out or unchecking the box forgets the saved password.

If you forget your password, choose **Forgot password?**, enter your approved email address and select **Request reset code**. Check your inbox and spam folder. Paste the one-time code into CAst within 15 minutes of your request, confirm a new password and choose **Reset password**. If you closed the form, choose **Forgot password? → I already have a code**. Sign in again on each device.

Repeated requests leave a valid code in place. If the code expires, request another one. If you didn’t request a reset, ignore the email. Your password stays the same.

## Set computer load and run limits in Worker

Open **Worker** and choose **Worker settings** before joining. You can also open it from **Overview**. Settings share a panel with **Activity** beside the session, or below it in narrow windows. Switching between them keeps the session controls in place.

- Start with **Light** while using the computer. **Medium** and **Heavy** allow more processing. Check the summary under **Computer load** for this PC's CPU limit and priority.
- Under **Download folder**, choose **Browse…** to put temporary images on another drive. **Use default** restores the system temporary folder. CAst remembers this choice on this PC for all campaigns. A change during a run applies to the next batch.
- Under **Limits**, set **Max batches** to **1** for a short trial. **Max minutes** sets a time limit that can interrupt an unfinished batch. Set both to **Unlimited** for continuous work. Check **Advanced** → **Disk usage on this PC** before starting.
- Leave the idle boost unchecked if you want the same load while away. On Windows you can set **Idle after** to control when it switches to Heavy.

### How much data will CAst download?

Continuous runs have no total download cap. CAst works on one batch at a time. These upper bounds cover the images in one successful batch. Retries, catalog queries and other network traffic can add to the total.

| Campaign | Initial survey | Follow-up |
| --- | ---: | ---: |
| ZTF asteroid search | 1.92 GB | 0.96 GB for ZTF or 6.144 GB for full DECam exposures |
| Near-Earth asteroid search | 1.92 GB | 1.28 GB |
| TESS exoplanet search | 1.71 GB | 0.48 GB |
| Binary Star Survey | 1.71 GB | None |

The defaults allow **2 GB of temporary data per batch** and keep **2 GB free** on each drive. Allow **4 GB free** on the download drive for a full batch, plus room for results if they share the drive. CAst processes full DECam exposures one at a time, so a follow-up can transfer more than the temporary space limit. TESS reads only the requested pixel tile and metadata into memory.

### Why are some batches waiting for verification?

CAst starts with a small sample from each new campaign, instrument and observation period. More work opens as results are verified. A campaign can have unfinished work even when none is available for your computer. Existing assignments and submitted reports remain in place.

When supported, the worker includes rounded estimates of its own memory, GPU pool use, temporary space, input volume and elapsed time separately from your scientific report. These help estimate how much space and time similar batches need. The server keeps individual usage measurements for up to 90 days and uses accepted runs from at least three contributors for shared estimates. These estimates do not affect credit.

### What if the drive fills up or I close CAst?

If space runs low, the worker stops and tries to return the unfinished batch. Closing CAst during work asks you to confirm the stop. CAst removes the batch's temporary files when it ends. By default CAst stops starting new downloads once saved results reach **5 GB**.

Once the server confirms receipt, CAst removes local copies of reproducible results across **Asteroid**, **Comet**, **Exoplanet** and **Variable Star**. A report awaiting review has already been received. You can still see it in **My research**. CAst also checks older solar and eclipsing binary results against the history it loads at sign-in and when you browse older journal pages.

On compatible servers, asteroid reports include the archive image identifiers, processing settings and the SkyBoT positions, motions and uncertainties used during the search. This lets researchers repeat the search with the original archive images even if the catalog changes. CAst keeps the local files if the full report is too large, the server lacks this feature or the confirmation does not match.

CAst also keeps unconfirmed or rejected submissions, measurements missing from the report and older results it cannot verify. Use **Worker → Advanced → Refresh usage** to check how much space remains in use.

**Worker → Advanced → Download cache** reserves up to **1 GB** by default on the results drive for public archive data. CAst verifies each copy before reuse and ignores entries older than 24 hours. This can save downloading the same frame again if a later image fails. Set the cache to **Off** to disable reuse. **Clear temporary files** also removes cached downloads and keeps your saved results.

On compatible servers, CAst sends rounded estimates of available memory, GPU memory and usable temporary space with each request for work. If a batch is too large or its archive is busy, CAst can look for another batch in the same campaign. When no suitable batch is available, continuous work checks again automatically.

After a crash, CAst checks for abandoned downloads and unfinished analysis files at startup and when you start a run. If cleanup fails after a batch, CAst stops requesting new batches. It still sends a completed report. Reconnect any missing drive, free up space if needed and select **Worker → Advanced → Clear temporary files**. This checks previous download folders too. CAst leaves active or paused batches, saved results, unrelated files and older folders it cannot verify alone.

### Why did CAst return an unfinished TESS batch?

If a transit measurement falls outside the report limits, CAst keeps it in the local evidence and leaves that signal out of the submission. Even if every signal is excluded, a valid completed search earns the full batch rate. Continuous work moves on to the next assignment.

CAst returns an unfinished batch so another worker can try it. In **Worker**, copy the batch ID, progress percentage and error shown after the stop. An archive connection error calls for checking internet access. A missing worker component points to the installation. For a free-space warning, look under **Advanced** at both the download drive and the results drive.

If the worker says it saved measurements but could not prepare a valid TESS report, leave the saved evidence in place. Include the batch ID and error when reporting the problem. Freeing disk space will not resolve a report validation error.

## Join a campaign and start a search

1. Click **Campaigns** or **Browse campaigns** to open the full list. Use **Joined** to see your campaigns. Search by title or use **CPU compatible**. On a PC with a supported GPU the filter reads **Compatible**.
2. Choose an **Open** campaign. Check the hardware and download size. Open **Details** in **Worker** to see survey and follow-up progress, the science objective, credit rates and participants. Use the campaign selector to explore another search.
3. Click **Join & start** when ready to download images and use this PC. This joins the campaign and starts the worker, registering the PC if needed. For a campaign you already joined, use **Start**. **View worker** takes you to an active run.
4. Watch **Worker** for the campaign name, processing stage and progress. CAst works on one set of images at a time. The images stay on this PC. CAst sends measurements, catalog matches and a digital fingerprint of each image.

### When will the work finish?

- The percentage on the campaign image shows progress through the current batch. Below the bar, check the time estimate and how many batches this computer has submitted. CAst estimates the session end using the median time of up to eight recent batches of the same type in this session, excluding pauses. **Timing first batch** and **Estimating…** mean CAst needs more timing information. In a **Continuous session**, the estimate applies to the current batch. The worker can keep going until you stop it.
- **Completed batches** counts each batch once when it has a pending or accepted report. Lilac shows batches awaiting verification. Teal shows the verified portion of the same total. **My reports** counts your submissions, including reports from your other devices.
- **Est. time left** uses the network’s recent pace to estimate when every batch will have a report. It needs at least two minutes and three newly completed batches. **Finished** means there are no batches left for you in the current queue. Other volunteers may still need to verify results. **Verification open** means you can help with independent runs. New follow-ups can add more work.
- Select the **Whole campaign** card or **Details** for the survey and follow-up maps. Use **Back to session** to return to the controls. The campaign selector and limits stay visible while the worker runs. You can browse other campaigns in **Details** without interrupting your session.

### What has my computer found?

On **Overview**, select the **Research highlight** card to open its report in **My research**. The **Your contribution** card opens your journal. Select **Across the network** to see campaign progress, or choose a card under **Explore campaigns** to see that campaign. You can click anywhere on a card or focus it with Tab and press Enter or Space. An **Example transit** illustrates how a passing planet could dim a star. The curve is illustrative. The report contains the results from your search.

**Activity** shows downloads, searches, possible signals and report status in local time. The newest event appears first. Scroll down to read up to 200 recent events. The log stays on this computer until you start a new session, sign out or close CAst. A possible asteroid, transit or eclipsing binary still needs review. Searches without candidates also help narrow the search. See **My research** for submitted reports and review outcomes.

### Can I use a GPU for searches, or join on CPU only?

Read the hardware label on each campaign. **CPU** and **CPU or GPU** searches—including ZTF asteroid campaigns, TESS exoplanet differential photometry campaigns, and targeted follow-ups—run on any regular CPU. GPU-only searches, including blind near-Earth asteroid campaigns, require a compatible NVIDIA GPU with CUDA driver support and enough free video memory (no separate CUDA Toolkit installation is needed). Check **Details** for requirements and **Worker** for the detected GPU. **Advanced** → **GPU priority** controls GPU work. It cannot make an incompatible campaign available.

### Why is Start disabled or the queue empty?

- Check **Campaigns** for an open, joined campaign compatible with this PC. Clear the search box and filters and click **Refresh**. A paused campaign cannot start a new run.
- If CAst reports a missing worker, repair or reinstall the beta. If prompted to refresh worker settings, click **Refresh**.
- Under **Worker settings** → **Advanced**, select an existing device for this PC if needed. If a batch is assigned in another campaign, select that campaign or return the batch after making sure no other worker is using it.
- **Caught up** means you've submitted reports for this campaign and there are no new batches for this computer right now. For example, you can finish eight batches while all eight still need verification. Choose **Watch for new work** on a finished campaign to start automatic checks with unlimited batches. If you haven't submitted a batch yet, an empty queue shows **Idle**.
- During continuous work, CAst checks every 30 seconds and starts new batches or follow-ups automatically. Clear **Check for new work every 30 seconds** to suspend checks. Select it again to resume, or choose **End session** to stop checking and release the worker.

## Pause, resume or stop a worker

- Select **Pause** in **Worker** to pause after the current step. Choose **Resume** to continue.
- Choose **Finish after this batch** to submit the current batch and end the session. If paused, select **Resume** to let the batch finish. **Undo finish** restores the original plan. The time limit and assignment expiry still apply.
- Choose **Stop** to stop immediately and return unfinished work. A report already sent may still be recorded.

Stop the worker before changing campaigns. To end membership in a campaign, open **Details**, choose **Leave** and confirm.

Select **Home** to keep working in CAst. The activity bar shows the worker status. **Pop out window** opens the same session separately. **Return to Home window** docks it again. From a science workspace, **Tools** → **Research Network** or **Ctrl+Shift+R** opens the separate window.

## Check reports and research credits

Open **My research** to read **Your observing journal**. The journal groups submissions from your devices by campaign and day in UTC. It shows milestones and independent checks. A possible finding gets its own entry, which can change as the team reviews the evidence. The date tells you when you submitted the report. An independent match means two volunteers got matching results. The cause of a signal may still be unknown.

Choose an entry to read about it. **Older** and **Newer** move through your journal. **View report** opens the matching report, and **View latest report** opens the last submission from a daily summary. Older servers can only show entries from the most recent 100 reports.

Choose **Reports** for up to 100 recent submissions with local times, device names and individual review outcomes. Click **Refresh** to update the figures.

- **RC earned** shows points for the work your computer completed. Once the server receives a valid report for a scored batch, you earn the rate shown when you claimed it. An empty search earns the same amount as a search with a candidate. Unscored pilots, interrupted runs without a report and repeat uploads earn no additional points.
- **Under review** means scientific checks are still underway. **Accepted** means the report passed review. **Requeued** means the team needs another run. You keep the points already earned in all three cases.
- **Research highlight** shows a recent contribution or a lead from your reports. Choose **View report** to see the observations and current checks. A possible moving object or a dip in starlight needs more evidence. The message can change or disappear as the team learns more.
- Under **Account**, **Discovery credit** or **Add full name** lets you review the private name used for attribution.

**Rankings** shows your position and earned credits above the leaderboard. Choose **Researchers** or **Teams** and compare **All time** with **This week**. **Teams** lets you join one team at a time. Personal credits stay with you. Credited work also counts toward the team you belonged to when you submitted it.
