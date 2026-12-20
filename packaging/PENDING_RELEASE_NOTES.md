# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## 0.1.2-beta.2 since 0.1.2-beta.1

### Research Network

- Fix a TESS reporting error that could prevent a whole tile from being submitted when a rejected signal had an extreme or negative aperture depth ratio. CAst keeps the raw measurements in local evidence. The server still checks every submitted signal and the inverted controls.
- Open **TESS CVZ Exoplanet Differential Photometry (Wave 1)** for CPU volunteers. Two members independently search each of 500 Sector 55 tiles. Manual review is enabled. Accepted survey runs earn 100 RC and follow-ups earn 50 RC.
- Enable follow-up searches across all eligible TESS sectors for this campaign.
