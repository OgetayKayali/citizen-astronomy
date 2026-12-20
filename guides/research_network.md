# Research Network

Use **Research Network** to help search telescope images for asteroids and transiting exoplanets. On **Home**, open **Research Network** and sign in or **Register** for the beta. In **Worker**, choose **Light** and set **Advanced** → **Max batches** to **1**. In **Campaigns**, pick an open CPU campaign (ZTF asteroids or TESS exoplanets) and click **Join & start**. Follow progress in **Worker** and check the report in **My research**.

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
- Open **Advanced**. For a short trial set **Max batches** to **1**. **Max minutes** can also limit this run. **Unlimited** allows continuous work. Check the **Download folder** and available disk space before starting.
- Leave the idle boost unchecked if you want the same load while away. On Windows you can set **Idle after** to control when it switches to Heavy.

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

- **Pending checks** means the report is under review. Pending research credits (RC) do not count toward rank.
- **Accepted** means the search passed checks. A scored search earns its listed rate even if no moving paths were detected. Practice campaigns may award no points. A **Rejected** report earns no credits.
- An unmatched path still needs more observations. An accepted run alone does not establish a discovery. Use **Discovery credit** or **Add full name** to review the private name for attribution.

**Rankings** lets you change the public nickname or use an anonymous handle. **Teams** lets you join one team at a time. Personal credits stay with you. Accepted work also counts toward the team you belonged to when you submitted it.
