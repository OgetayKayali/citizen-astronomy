# Black Hole

Use the [illustrated Black Hole tutorial](tutorials/black-hole.html) to orbit the disk, compare spin, or save a camera shot. You can open any task directly.

## Introduction

**Black Hole** is the PhysicsEngine black hole light lab running inside CAst. It traces light around a nonspinning Schwarzschild or spinning Kerr black hole, evolves a gas disk around it, and draws what the bent light does to the disk and to the sky behind it.

The rendering, the gas simulation, camera paths, and exports are the lab's own code. CAst supplies the control panel and the background: the same Milky Way texture Sky Atlas uses (ESA Gaia Sky 2020), in place of the lab's ESO panorama. It is placed with the same orientation the lab gave its panorama.

### Two versions

Choose **Version** at the top of the panel. CAst remembers the choice, and each version keeps its own camera and settings while CAst is open.

- **Artistic** (the first time you open the mode) looks like the black hole in the film *Interstellar*. Its disk is painted, not simulated: a white-hot body that burns down through rose to golden, feathered tails, evenly bright on both sides, seen through a lens that glares and fogs the shadow. Within about 20 rg the light turns golden, as it does when the film's ship dives in. **Film shot** puts the camera where the film has it. The recipe follows the paper by the film's team and published frames of the film: James, von Tunzelmann, Franklin and Thorne, 2015, [arXiv:1502.03808](https://arxiv.org/abs/1502.03808). As you look down on the disk or move close to it, finer strands appear. Close by, the disk is also shown slightly dimmer, so its strands do not wash out. The gas starts at twice the Scientific version's **Playback rate**, so its orbit is easy to see. The bending of light is calculated exactly as in the other version.
- **Scientific** simulates the gas, with pressure, viscosity, cooling, optional Doppler shifts and gravitational redshift.

### What you can do with this mode

- **Move the camera.** Drag to orbit, right-drag to look around, middle-drag to slide sideways, and scroll to change distance. W A S D fly, Q and E move down and up, and Shift moves faster.
- **Fill the screen.** Press F11 or double-click the view to give the whole monitor to the black hole.
- **Choose the spacetime.** Schwarzschild, or Kerr with spin from 0 to 0.9.
- **Watch the gas evolve.** In the Scientific version, the disk is an effective-potential fluid with pressure, viscous transport, and cooling, solved on the GPU, or on the CPU as a double-precision reference.
- **Change how the disk looks.** View emission, surface density, temperature, or flow tracers. Turn the volumetric layer on or off and set its thickness and opacity.
- **Save the view.** **Save PNG...** writes the viewport and a text file with every scene parameter.
- **Export a movie.** Eight camera presets, from a still view to a cinematic slingshot, as MP4 or a PNG sequence up to 4K.

### What this is not

- The Artistic disk is artwork. Only its orbits, its light-travel delays and the bending of its light are calculated. Use the Scientific version to study how gas behaves.
- The Scientific version's fluid is two-dimensional. Vertical structure is reconstructed for drawing, not evolved. It is not a GRMHD simulation.
- Physical appearance includes gravitational redshift, Doppler shifts, and g⁴ brightness, but emission colors are illustrative and luminosity is not calibrated.
- The camera does not cross the horizon. It stops 0.02 rg outside it.
- The Milky Way is Earth's sky, not the sky around a real black hole.
- The view needs OpenGL 3.3 and the Windows build of CAst. If either is missing, the mode says so and the other modes keep working.

---

## How It Works

### Step 1: Open the mode

Use one of these:

- On the mode picker, open **Simulations** and click **Black Hole**.
- From any mode, choose **Mode > Black Hole**.
- Choose **Mode > Choose Mode...** to return to the mode picker.

No image folder is required.

### Step 2: Watch the entrance

The view opens with an entrance. The Milky Way fades in, ringed around the bare black hole, while the Scientific version prepares its gas. The Artistic version has nothing to prepare. The disk then ignites from its inner edge outward and the camera flies down into the opening shot, then drifts slowly around the hole. The flight takes about 14 seconds. The first time, the screen stays dark for several seconds longer while CAst prepares the star catalog.

Move the camera at any time to take over: drag, scroll, fly with the keys, or change a camera setting. Other settings leave the entrance playing. Press R to skip straight to the opening shot, or Space to pause the gas and the drift. To turn the entrance off, clear **Entrance when Black Hole opens** under **Camera**. It plays once each time CAst starts, not every time you return to the mode.

In the Scientific version, the wait is for 512 gravitational time units of gas history, so that light which left the disk earlier can show the disk as it was then. On a recent GPU it takes a few seconds, and the status line then reads **Fluid ready** and names the solver. If it takes longer than about eight seconds, or you change a setting that needs new gas, a box in the middle of the view reads **Preparing fluid history...** with a percentage.

Changing the spin, outer radius, viscosity, stirring, fluid grid, or solver rebuilds the history in the background. If playback is faster than the gas can be prepared, the status reads **Buffering fluid / playback limited**.

### Step 3: Move

Click the view, then use the mouse and keys:

| Input | Action |
|-------|--------|
| Left drag | Orbit around the hole |
| Right drag | Look around without moving |
| Middle drag | Slide sideways and up or down |
| Wheel | Move closer or farther |
| W A S D, Q E | Fly; hold Shift for three times the speed |
| Space | Pause or play |
| R | Reset the scene to the opening shot |
| F1 | Hide or show the controls |
| F11 or double-click | Enter or leave full screen |
| Esc | Leave full screen |

Movement slows near the horizon. **Smoothing** under **Camera** sets how quickly the view follows; zero is immediate.

**Full screen** covers the monitor CAst is on, with nothing but the view. The controls start hidden; press F1 to bring them in beside it. The pointer disappears after a few seconds and returns when you move the mouse. Switching to another mode also leaves full screen.

Full screen draws more pixels than the window. If motion is not smooth, check that **Fast renderer** is on, or lower **Render scale**, both under **Appearance & quality**.

### Step 4: Save a picture or a movie

**Save PNG...** asks for a file name, then saves the viewport at its current size together with `name.png.txt`, which records the spacetime, camera, disk, and sky settings.

Under **Video export**, choose a **Camera preset**, then **Resolution**, **Frame rate**, **Duration**, and **Format**. Turn on **Preview shot** to watch the path in the view before exporting. Leave **Output path** blank to save in `Pictures\CAst Black Hole`, or click **Browse output...**. Click **Export video / frames**. The view shows the frames as they render, and **Stop export (keep partial)** keeps what has been written. MP4 export uses the FFmpeg that ships with CAst.

---

## Settings Reference

### Top of the panel

- **Version**: Artistic or Scientific, see [Two versions](#two-versions). Controls that do not apply to the chosen version are hidden.
- **Film shot** (Artistic): *Interstellar*'s camera angles. **Wide shot** is the camera published by the film's effects team. **Past Miller's planet**, **From orbit** and **The plunge** were matched by eye and measurement to published frames, so they are close, not exact. Ships and planets are not shown. The menu returns to **Free camera** when you move.
- **Compare with picture...**: shows a picture of your own, such as a still from the film, beside the view at the same size. It is only displayed, never copied or saved. **Close picture** ends the comparison.
- **Spacetime**: Schwarzschild or Kerr (rotating).
- **Spin**: dimensionless spin a*, 0 to 0.9, for a prograde disk. **Cinematic 0.6** restores the default spin and cinematic colors.
- **Horizon / ISCO**: the horizon radius and the innermost stable circular orbit, in rg (GM/c²).
- **Pause / Play**, **Reset scene**, and **Full screen**.
- **Physical appearance**: adds gravitational redshift, gas Doppler shifts, and g⁴ brightness. Off is **cinematic color**, where **Doppler contrast** sets how lopsided the disk's brightness is.

### Camera

- **Distance** and **Horizon clearance**: two views of the same position. Clearance is the distance above the horizon.
- **Near horizon** puts the camera 0.1 rg above the horizon. **Look outward** turns it to face away from the hole.
- **Inclination**: measured from the disk axis; 90 degrees is edge-on. **Azimuth** and **Field of view**.
- **Pan**, **Tilt**, **Roll**: aim independently of position. **Center aim / level** resets them.
- **Smoothing** (seconds) and **Move speed** (rg per second).
- **Orbit camera** with **Orbit speed** in degrees per second.
- **Entrance when Black Hole opens** plays the opening flight. **Play entrance** plays it again, into whatever view you have now. The way the disk lights up is staged, not simulated.

### Visual effects

- **Milky Way background**: CAst's all-sky Milky Way, lensed by the black hole. Off shows procedural stars. When it is on, these controls appear:
  - **Sky brightness** and **Sky rotation**.
  - **Sky detail**: fine dust lanes and star clouds from the high-resolution Milky Way Sky Atlas uses, added to the softer panorama. 0 turns it off.
  - **Sky contrast**: above 1, dust lanes darken and the bright band stands out; below 1 flattens it.
  - **Sky saturation**: 0 is greyscale, 1 is the original colors, higher intensifies them.
  - **Sky black level**: clips the darkest part of the panorama to black, removing faint haze from empty sky.
  - **Sky warmth**: shifts the Milky Way toward blue or gold without changing its brightness.
  - **Star overlay**: adds sharp, colored stars over the Milky Way. Each star stays a point about one pixel wide wherever lensing moves it, and stars near the black hole brighten with the lensing magnification. By default the stars are decorative, at random positions. Its controls are **Star brightness**, **Star density** (how many stars, at unchanged brightness), **Star size**, **Star color** (0 is all white), and **Follow Milky Way** (0 spreads stars evenly; 1 crowds them into the bright galactic band).
  - **Real catalog stars**: replaces the random stars with real Hipparcos stars (about 99,000 to magnitude 9.5) at their true positions behind the Milky Way, colored by their measured B-V color. It reads the catalog Sky Atlas has already saved. If there is none yet, random stars stay on screen and **Download star catalog** fetches it into Sky Atlas's catalog folder. **Faintest star** hides stars fainter than the chosen magnitude; about 6.5 matches a dark naked-eye sky. Brightness is compressed for display: each magnitude steps by 1.585× instead of the real 2.512×, so faint stars stay visible. Lensed images that the black hole stretches too far fade out rather than being drawn wrong. Density and Follow Milky Way don't apply here, because real stars already follow the galaxy.
- **Space blending**: lets the lensed sky show through dim gas. Volumetric cinematic emission with the star background only.
- **Golden inner disk**: white-hot inner gas fading through gold and orange to deep ember outskirts. Brighter filaments are also hotter in color.
- **Doppler contrast**: brightens gas moving toward you and dims gas moving away, with a slight blue and red lean, while keeping the golden palette. 0 is balanced. It is an artistic strength, not a calibrated one; **Physical appearance** uses the full calculated shift instead.
- **Fine orbiting particles**: tiny hot glints in the disk's own color that ride the orbiting gas and flare like Iridium satellites, brightening quickly and then fading out. Some last much longer than others. They are purely decorative and are not simulated particles. When they are on, these controls appear:
  - **Particle amount**: how many glints flare at once. Brightness stays the same.
  - **Particle brightness**: peak brightness of each glint relative to the gas around it.
  - **Particle size**: scales every glint. Glints never shrink below about half a screen pixel.
  - **Size variety**: 0 makes all glints the same size; higher values mix tiny specks with larger ones.
  - **Flare duration**: scales how long each flare lasts. Durations follow simulation time, so **Playback rate** also changes them on screen.
  - **Particle whiteness**: 0 keeps each glint the color of the surrounding gas; 1 makes them white-hot.

These effects apply only to cinematic emission view.

### Disk & time

In the Artistic version:

- **Inner edge**: where the disk begins. 4.4 rg matches the film. Farther out, a dark gap sets the thin ring of light apart.
- **Film look**: 1 has the film's colors, overexposure, lens glare and grain. 0 is a clean, golden picture.
- **Fibers**: contrast of the fine strands. 0 leaves smooth bands.
- **Torn edge**: how raggedly the outer disk comes apart, and how much dust floats above and below it.
- **Heat**: from a dim amber disk to white-hot.

In the Scientific version, except **Show disk**, **Outer radius**, **Mass**, **Playback rate** and **Light-travel delays**, which both have:

- **Show disk** and **Evolving fluid**. With the fluid off, the disk is the lab's procedural reference disk.
- **Fluid solver**: Auto (prefer GPU), GPU, or CPU reference.
- **Disk view**: Emission, Surface density, Temperature, or Flow tracers.
- **Detail contrast**: emphasizes brightness variations around each ring's mean. Cinematic only.
- **Fine gas detail**: adds streaks finer than the fluid grid. The gas's own rotation carries and shears them, and new ones fade in as old ones wind up. They are decorative, not simulated, and appear only in cinematic volumetric emission. 0 turns them off.
- **Volumetric disk** with **Thickness** (H/r) and **Opacity** (grey absorption).
- **Viscosity** (alpha) and **Stirring** (prescribed disturbances, not self-generated turbulence).
- **Fluid grid**: 32 x 64 to 256 x 512 cells, the default. Larger grids show finer structure and take longer to prepare. On the CPU, CAst uses 128 x 256, because the largest grid would take minutes; you can still choose it for **CPU reference**.
- **Outer radius**, **Outer fade**, and, in physical appearance, **Temperature**.
- **Mass** in millions of suns and **Playback rate** in physical seconds per second. At 100 million suns one gravitational time unit is about 493 seconds.
- **Light-travel delays**: each ray samples the gas at the time its light left the disk.
- **Elapsed** shows disk time in tg and in hours.

### Appearance & quality

- **Background**: Stars, Lensing grid, or Black.
- **Exposure**.
- **Bloom**: glow that spreads from the brightest gas across the frame. It is held back over the shadow so the hole stays black.
- **Haze** (Artistic): how much the lens fogs the black shadow. 0 keeps it dark.
- **Lens streak**: a soft horizontal streak from the hottest gas, like a cinema lens. 0 turns it off.
- **Ray accuracy**: Preview, Standard, or Fine integration steps.
- **Render scale**: draws the view at a fraction of the window size. **Save PNG...** uses it too; movie exports always render at full resolution.
- **4 samples per pixel**: antialiasing. Drawn by the original renderer, so it is much slower at large sizes.
- **Fast renderer**: on by default. Light paths depend only on the camera and the hole, so CAst traces them once, keeps them, and redraws just the gas each frame. While the camera moves it traces every fourth pixel in each direction and interpolates smooth areas; once it stops, and in saved pictures and movies, every pixel is traced. It uses at most 768 MB of graphics memory, and no more than about a third of what is free (at least 64 MB). The original renderer takes over for 4 samples per pixel, **Thickness** above 0.03, the procedural or non-volumetric disk, disk views other than Emission, and when the graphics card cannot run the fast one. The line at the bottom of the panel names the one in use.

### Video export

- **Camera preset**: Current view, Orbit, Push in, Pull back, Above-disk flyby, Rising reveal, Custom A to B, or Cinematic slingshot.
- **Custom A to B**: **Set A from camera** and **Set B from camera** record both ends, including pan, tilt, and roll.
- **Flyby and slingshot**: **Flight altitude**, **Side clearance**, **Pass on left**, **Bank angle**, **Off-center framing**, and, for the slingshot, **Turn arc**.
- **Sweep** (orbit and reveal), **Travel**, and **Ease in / out**.
- **Preview shot**, **Play preview**, and **Shot position**.
- **Resolution** 720p to 4K UHD, **Frame rate** 24 to 60 fps, **Duration** 1 to 120 seconds.
- **Freeze disk animation** keeps the gas still while the camera moves.
- **Format**: MP4 (H.264) or PNG sequence. Each export also writes a text file with the scene and camera path.
