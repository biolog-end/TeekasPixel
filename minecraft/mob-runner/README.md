# TeekasPixel Mob Runner

A Fabric mod for Minecraft Java 1.21.1 that plays the mob runs exported by TeekasPixel. Fabric API is not needed.

## How to use it

1. Put `teekaspixel-mob-runner-0.4.0.jar` into the game's `mods` folder.
2. In TeekasPixel pick **Mobs** as A, wait until the solver settles and press **Export for Minecraft**.
3. Put the `.bin` file into the `teekaspixel` folder next to `saves`, or drop it onto the mod's screen in the game.
4. Open a singleplayer world, press `Escape`, then **TeekasPixel** in the top left corner, and pick the run.

The same screen runs the show again, pauses it, stops it or changes the **mob size**. At ×1 a mob fits one block; bigger ones keep their places, so less floor shows between them. Stopping (or leaving the world) removes the platform and puts you, your game mode and the time of day back.

## Good to know

- The platform is real blocks at Y=200. The mobs are only drawn, there are no entities behind them, so they don't load the server and never get into the save.
- 4096 mobs run at about 130 FPS on a laptop with an RTX 3050 Ti, and so do 16384. Many different kinds at once are slower, about 70 FPS for 160 of them.
- Shader packs of Iris would tint the colours, so they are switched off during a show and come back after it. A platform too big for your render distance raises it for that time as well.
- It works in singleplayer only.

## Build

Needs Java 21:

```sh
gradlew.bat build
```

The jar ends up in `build/libs`. `gradlew.bat runSmoke` with `TP_SHOW=<run.bin>` plays a run in a hidden game window, saves screenshots to `run/screenshots` and checks that the world is back as it was. Set `onboardAccessibility:false` in `run/options.txt` first.
