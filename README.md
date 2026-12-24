<p align="center"><img src="crates/app/assets/icon.png" width="128" alt="icon"></p>

# TeekasPixel

[Русская версия](README.ru.md)

A toy where one picture turns into another, and no pixel ever appears or disappears. Pixels only move and swap places, flowing like sand or liquid until they form the target. You pick picture A (what to build from) and picture B (what to build), and watch A pour itself into B.

B can be a still image, a video file or your webcam. A can also be a folder of pictures, then every picture becomes a tile and the tiles build a mosaic of B.

## What you can do

- Morph any picture into any other and back again.
- Use a video or webcam as B and watch the pixels chase it live.
- Paint over A with a brush and watch its pixels flow into your strokes.
- Paint your own picture as A and watch it slowly crawl apart and turn into B while you're still painting.
- Use a video or webcam as A too, so B is built out of a playing video.
- Cut A into square pieces and move those instead of pixels, like a puzzle put together wrong.
- Build pictures out of Minecraft mobs and play the run in the game with real ones.
- Turn a folder of pictures (emoji, photos, Minecraft blocks, whatever) into a mosaic.
- Choose how pixels pick their places: fast parallel swaps, or an exact solve with the Hungarian method for small grids.
- Tune the physics: presets (liquid, classic, live video), magnet strength and ramp, flocking, max speed, walls.
- Draw pixels as a Voronoi mosaic or as dots/squares.
- Save a PNG or record an mp4 of the whole thing.
- Switch the UI between English and Russian.

## What you need

- Rust (a recent stable toolchain, 1.88 or newer).
- A GPU that wgpu can run on (Vulkan, DX12 or Metal).
- [ffmpeg](https://ffmpeg.org/) in your `PATH` if you want video, webcam or recording. Still pictures work without it.

It's built and tested on Windows. The code has Linux and macOS paths for the webcam too, but nobody has tried them yet.

## Build and run

```sh
cargo run --release -p teekas-pixel
```

The binary ends up in `target/release/teekas-pixel(.exe)`. PNGs and videos are saved to an `output` folder next to it.

Run the tests with:

```sh
cargo test --release
```

## How to use it

1. In **Pictures**, pick A and B. B can be a file, a video, your webcam, a built-in picture, a gradient or your own drawing. A can be any of these too, and also a folder. **cut into pieces** moves square pieces of A instead of pixels.
2. Set **grid width**. That's how many pixels across the picture is built from. Bigger looks nicer but is heavier.
3. In **Direction**, press **Build B** or **Back to A**. **Replay** plays the last transition again from the start.
4. Play with **Assignment** (who goes where) and **Physics** (how they get there).

`Space` pauses the physics.

When A or B is a **Drawing**, the left button paints on the canvas, the right button moves the picture and `Ctrl+Z` undoes the last stroke. If you paint A, **swaps/s** sets how fast your drawing falls apart, and **let me finish drawing first** holds the paint in place until you're ready.

## Mobs in Minecraft

Press **Mobs** for A and every element becomes a mob seen from above, one per block. The program picks mobs whose colours B needs, scatters them at random and works out who runs where. **Export for Minecraft** saves the whole run to a small `.bin` file.

**Floor** is the block they stand on: any full opaque block of the game, seen from above. The textures come from your own copy of Minecraft 1.21.1, the program finds it in the standard launcher folder or asks for its jar. Without the game there is only white and black concrete.

**Palette** decides which mobs take part. **to suit B** finds the few kinds that build B best together, you only set how many. Click a mob to remove it or add another, then the palette becomes your own. **A mob is seen as** sets how many colours a mob is compared by, from one mean colour (1×1) to 4×4. Hover a mob to see it the way the program does. On dark blocks 3×3 often looks best, on light ones 1×1 or 2×2.

**Mobs face** sets how mobs stand in B. **by colour** turns each one so that its colours match its place best, this gives the most accurate picture. **along lines** lays them along the contours like brush strokes, **at random** and **straight** speak for themselves. On the run they always look where they go.

In the game the [mod](minecraft/mob-runner) builds a platform of that block, puts a mob on every block, lifts you high above it and lets the crowd run. Its menu can also make the mobs up to 4 times bigger without moving them. Afterwards it puts everything back.

The mob pictures come from the mob export of [TeekasFigure](https://github.com/biolog-end/TeekasFigure). Put that folder next to the program as `mobs`, or just pick it when asked.

## Tips


- **distance penalty** decides how far a pixel is willing to travel. Low means pixels fly across the whole picture, high means they mostly shuffle locally.
- **importance map** makes edges and details more important than flat background, so faces and outlines come together first.
- The exact mode shows an estimate of how long it will take. On big grids it can be hours, so stick with fast swaps there.

## Headless mode

You can render frames without a window, handy for scripts and quick experiments:

```sh
teekas-pixel --headless --source photo.png --target builtin --width 128 --video out.mp4
```

Any unknown flag, like `--help`, prints the full list of options.

## Project layout

- `crates/core` is the engine with no GPU or UI: cost model, colour conversion, swap solver, Hungarian solver, importance map. It can be reused on its own.
- `crates/app` is the window app: winit + wgpu + egui, the GPU simulation and shaders, video through ffmpeg, recording and headless mode.
- `minecraft/mob-runner` is the Fabric mod for Minecraft 1.21.1 that plays exported mob runs.
- `crates/app/assets` holds the icon (an Aseprite file plus PNG/ICO) and the built-in target picture. `icon_v1_clean` is the older, cleaner version of the icon.
