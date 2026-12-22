# Research Network

Use **Research Network** to help search telescope images for asteroids, transiting exoplanets and eclipsing binary stars. On **Home**, open **Research Network** and sign in or **Register** for the beta. In **Worker**, choose **Light** and set **Advanced** → **Max batches** to **1**. In **Campaigns**, pick an open CPU campaign and click **Join & start**. Follow progress in **Worker** and check the report in **My research**.

### Binary Star Survey

Approved members can use a CPU to look for recurring pairs of eclipses in TESS data. The worker submits compact measurements and keeps detailed light curves on your computer. You earn the displayed research credits once for each valid report, even when no candidates are found. An independent review checks whether other measurements agree. A candidate still needs scientific follow-up before it can be called a discovery.

## Before your first search

The CAst beta includes the worker. You need an internet connection and an approved member account. The network supplies the images. You can participate without a telescope, your own files or an AI API key.

To search your own exposures instead, open [Asteroid / Comet Detection](asteroid_comet_detection.md) on Home.

## Register for access and sign in

1. Select **Research Network** in the top bar or **Sign in** on the Home activity bar. If you already have an approved account, skip to step 4.
2. Select **Register**. Enter your full name for discovery credit, email and a password of 15–256 characters. Confirm the password. Tick the single-name box if it applies. Only you and administrators see your full name in CAst. Members appear in rankings under a public nickname or an anonymous handle if the nickname is blank.
3. Choose **Submit application**. Wait for administrator approval. Submitting again does not speed up approval.
4. On **Sign in**, enter your member email and password. Choose **Sign in**. **Overview** shows your current campaign, contributions and available searches. **No active campaign** is normal before your first run.

### Saved sign-in and password recovery

On a trusted Windows account, select **Remember sign-in on this PC** before signing in. Next time, choose **Sign in with saved password**. You still have to click the button. Signing out or unchecking the box forgets the saved password.

For a forgotten member password, choose **Forgot password?**, enter the approved email and select **Request reset code**. Contact the administrator privately for the code. There is no automatic email. Use **I already have a code** if needed. Enter the code within 15 minutes of issue, confirm a new password and choose **Reset password**. Sign in again on each device.

## Set computer load and run limits in Worker

Choose **Worker** or **Overview** → **Worker settings** before joining. The worker is the part of CAst that downloads and processes batches on this PC.

- Start with **Light** while using the computer. **Medium** and **Heavy** allow more processing. Check the summary under **Computer load** for this PC's CPU limit and priority.
- Under **Download folder**, choose **Browse…** to put temporary images on another drive. **Use default** restores the system temporary folder. CAst remembers this choice on this PC for all campaigns. A change during a run applies to the next batch.
- Open **Advanced**. For a short trial set **Max batches** to **1**. **Max minutes** can also limit this run. **Unlimited** allows continuous work. Check **Disk usage on this PC** before starting.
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

### What if the drive fills up or I close CAst?

If space runs low, the worker stops and tries to return the unfinished batch. Closing CAst during work asks you to confirm the stop. CAst removes temporary images when a batch ends, including after a stop or failure. Saved results stay on this PC. By default CAst stops starting new downloads once saved results reach **5 GB**.

After a crash, CAst checks for abandoned downloads and unfinished analysis files at startup and when you start a run. If cleanup fails after a batch, CAst stops requesting new batches. It still sends a completed report. Reconnect any missing drive, free up space if needed and select **Worker → Advanced → Clear temporary files**. This checks previous download folders too. CAst leaves active or paused batches, saved results, unrelated files and older folders it cannot verify alone.

### Why did CAst return an unfinished TESS batch?

CAst returns an unfinished batch so another worker can try it. In **Worker**, copy the batch ID, progress percentage and error shown after the stop. An archive connection error calls for checking internet access. A missing worker component points to the installation. For a free-space warning, look under **Advanced** at both the download drive and the results drive.

If the worker says it saved measurements but could not prepare a valid TESS report, leave the saved evidence in place. Include the batch ID and error when reporting the problem. Freeing disk space will not resolve a report validation error.

## Join a campaign and start a search

1. Click **Campaigns** or **Browse campaigns**. Clear **Joined** to see campaigns you have not joined. Search by title or use **CPU compatible**. On a PC with a supported GPU the filter reads **Compatible**.
2. Choose an **Open** campaign. Read the objective, hardware requirement, number of available runs and credit rates. **Details** expands the card. Download sizes depend on the campaign.
3. Click **Join & start** when ready to download images and use this PC. This joins the campaign and starts the worker, registering the PC if needed. For a campaign you already joined, use **Start**. **View worker** takes you to an active run.
4. Watch **Worker** for the campaign name, processing stage and progress. CAst works on one set of images at a time. The images stay on this PC. CAst sends measurements, catalog matches and a digital fingerprint of each image.

### Can I use a GPU for searches, or join on CPU only?

Read the hardware label on each campaign. **CPU** and **CPU or GPU** searches—including ZTF asteroid campaigns, TESS exoplanet differential photometry campaigns, and targeted follow-ups—run on any regular CPU. GPU-only searches, including blind near-Earth asteroid campaigns, require a compatible NVIDIA GPU with CUDA driver support and enough free video memory (no separate CUDA Toolkit installation is needed). Check **Details** for requirements and **Worker** for the detected GPU. **Advanced** → **GPU priority** controls GPU work. It cannot make an incompatible campaign available.

### Why is Start disabled or the queue empty?

- Check **Campaigns** for an open, joined campaign compatible with this PC. Clear the search box and filters and click **Refresh**. A paused campaign cannot start a new run.
- If CAst reports a missing worker, repair or reinstall the beta. If prompted to refresh worker settings, click **Refresh**.
- Under **Worker** → **Advanced**, select an existing device for this PC if needed. If a batch is assigned in another campaign, select that campaign or return the batch after making sure no other worker is using it.
- An empty queue means there is no batch available right now. In continuous mode the worker checks again every 30 seconds. Use **Stop** if you do not want to wait.

## Pause, resume or stop a worker

In **Worker**, choose **Pause** and allow the current step to finish. Choose **Resume** to continue. **Stop** ends the run and returns unfinished work. A report already sent may still be recorded. Stop the worker before changing campaigns. To end membership in a campaign, use **Leave** on its card and confirm.

Select **Home** to keep working in CAst. The activity bar shows the worker status. **Pop out window** opens the same session separately. **Return to Home window** docks it again. From a science workspace, **Tools** → **Research Network** or **Ctrl+Shift+R** opens the separate window.

## Check reports and research credits

Open **My research** after a submission. It shows up to 100 recent reports across your devices. Click **Refresh** to update the figures.

- **RC earned** shows points for the work your computer completed. Once the server receives a valid report for a scored batch, you earn the rate shown when you claimed it. An empty search earns the same amount as a search with a candidate. Unscored pilots, interrupted runs without a report and repeat uploads earn no additional points.
- **Under review** means scientific checks are still underway. **Accepted** means the report passed review. **Requeued** means the team needs another run. You keep the points already earned in all three cases.
- **Research highlight** shows a recent contribution or a lead from your reports. Choose **View report** to see the observations and current checks. A possible moving object or a dip in starlight needs more evidence. The message can change or disappear as the team learns more.
- **Discovery credit** or **Add full name** lets you review the private name used for attribution.

**Rankings** lets you change the public nickname or use an anonymous handle. **Teams** lets you join one team at a time. Personal credits stay with you. Credited work also counts toward the team you belonged to when you submitted it.
