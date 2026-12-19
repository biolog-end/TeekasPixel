<p align="center"><img src="crates/app/assets/icon.png" width="128" alt="icon"></p>

# TeekasPixel

[Русская версия](README.ru.md)

A toy where one picture turns into another, and no pixel ever appears or disappears. Pixels only move and swap places, flowing like sand or liquid until they form the target. You pick picture A (what to build from) and picture B (what to build), and watch A pour itself into B.

B can be a still image, a video file or your webcam. A can also be a folder of pictures, then every picture becomes a tile and the tiles build a mosaic of B.

## What you can do

- Morph any picture into any other and back again.
- Use a video or webcam as B and watch the pixels chase it live.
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

1. In **Pictures**, pick A and B. B can be a file, a video, your webcam, a built-in picture or a gradient. A can be a file or a folder.
2. Set **grid width**. That's how many pixels across the picture is built from. Bigger looks nicer but is heavier.
3. In **Direction**, press **Build B** or **Back to A**. **Replay** plays the last transition again from the start.
4. Play with **Assignment** (who goes where) and **Physics** (how they get there).

`Space` pauses the physics.

A few tips:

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
- `crates/app/assets` holds the icon (an Aseprite file plus PNG/ICO) and the built-in target picture. `icon_v1_clean` is the older, cleaner version of the icon.
