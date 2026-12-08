# Pending release notes

Fixes staged for the next update. Use these notes for the `-Notes` parameter of
`packaging/publish_github_update.ps1`, then clear this file after publishing.

## Since 0.1.1-alpha.23

### Sky Atlas

- Sky Atlas opens full screen. Search results fit the number of matches and show the object symbol, catalog designation, and type.
- Browse NGC objects offline and search HASH planetary nebulae online by name, HASH number, or PN G designation. New settings default to magnitude 12, with optional Gaia star downloads through G magnitude 18.
- Galaxies, nebulae, and clusters have distinct symbols. Named deep-sky objects appear yellow by default. Customize marker colors under **Appearance → Colors**.
- Wide views show fewer catalog labels. Deep-sky labels keep their position relative to their object while panning and after release. Labels prefer common names, then Messier, NGC, and IC designations. Stars with Bayer designations use Greek letters.
- Corrected the M21 and M33 marker positions and improved label placement in crowded fields, including the Triangulum Galaxy at 60°.
- Updated star-field loading, zoom rendering, and label texture uploads to reduce stalls during navigation.
