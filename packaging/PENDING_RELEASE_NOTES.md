# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## Since 0.1.2-beta.6

### Research Network

- Reuse verified public downloads for up to 24 hours. The cache defaults to 1 GB. Resize it, disable it or clear temporary files under Worker settings.
- The worker checks for incompatible solar image sizes during download and respects archive retry delays.
- Compatible servers can skip a busy archive and match work to available memory and temporary space within the selected campaign.
- New work opens in stages as sample batches pass scientific verification. Operators can review proposed corrections to quarantined batches.
- The worker can share short failure codes and rounded resource usage with a compatible server. These help diagnose outages and improve estimates for future batches. Local file paths, raw errors and images stay on the device.
