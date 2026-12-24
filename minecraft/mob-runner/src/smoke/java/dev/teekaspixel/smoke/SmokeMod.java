package dev.teekaspixel.smoke;

import dev.teekaspixel.runner.Crowd;
import dev.teekaspixel.runner.RunScreen;
import dev.teekaspixel.runner.TeekasPixel;
import java.nio.file.Path;
import net.fabricmc.api.ClientModInitializer;
import net.minecraft.block.Blocks;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.screen.TitleScreen;
import net.minecraft.client.gui.widget.CyclingButtonWidget;
import net.minecraft.client.util.ScreenshotRecorder;
import net.minecraft.resource.DataConfiguration;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Vec3d;
import net.minecraft.world.Difficulty;
import net.minecraft.world.GameMode;
import net.minecraft.world.GameRules;
import net.minecraft.world.gen.GeneratorOptions;
import net.minecraft.world.gen.WorldPresets;
import net.minecraft.world.level.LevelInfo;

/** Plays TP_SHOW=<run.bin> in a new world, takes screenshots, stops and checks that everything is back. */
public final class SmokeMod implements ClientModInitializer {
    private static final double[] SHOTS = {-1.0, 1.5, 3.0, 6.0};

    private final long started = System.currentTimeMillis();
    private int phase;
    private int shot;
    private long since;
    private Vec3d home;
    private boolean running;

    @Override
    public void onInitializeClient() {
        Thread driver = new Thread(() -> {
            while (true) {
                try {
                    Thread.sleep(50);
                } catch (InterruptedException e) {
                    return;
                }
                MinecraftClient client = MinecraftClient.getInstance();
                if (client != null) {
                    client.execute(() -> this.step(client));
                }
            }
        }, "TP smoke driver");
        driver.setDaemon(true);
        driver.start();
    }

    private void step(MinecraftClient client) {
        try {
            if (this.phase < 9 && System.currentTimeMillis() - this.started > 900_000) {
                throw new IllegalStateException("timed out in phase " + this.phase);
            }
            if (this.phase == 0 && client.currentScreen instanceof TitleScreen) {
                this.phase = 1;
                client.options.pauseOnLostFocus = false;
                client.options.getEnableVsync().setValue(false);
                GameRules rules = new GameRules();
                rules.get(GameRules.DO_MOB_SPAWNING).set(false, null);
                LevelInfo level = new LevelInfo("TP smoke", GameMode.CREATIVE, false, Difficulty.PEACEFUL, true, rules, DataConfiguration.SAFE_MODE);
                client.createIntegratedServerLoader()
                    .createAndStart("tp-smoke-" + this.started, level, new GeneratorOptions(42, false, false), WorldPresets::createDemoOptions, client.currentScreen);
            } else if (this.phase == 1 && client.world != null && client.player != null && client.currentScreen == null) {
                this.phase = 2;
                this.since = System.currentTimeMillis();
            } else if (this.phase == 2 && System.currentTimeMillis() - this.since > 5000) {
                this.phase = 3;
                System.out.println("TP_SMOKE empty world: " + Clock.report());
                this.home = client.player.getPos();
                TeekasPixel.play(client, Path.of(System.getenv("TP_SHOW")));
            } else if (this.phase == 3 && Crowd.size() > 0) {
                if (!this.running && Crowd.seconds() > 0.5) {
                    this.running = true;
                    Clock.report();
                }
                if (this.shot < SHOTS.length && Crowd.seconds() >= SHOTS[this.shot]) {
                    this.shoot(client, "run_" + this.shot++);
                } else if (Crowd.finished()) {
                    this.phase = 4;
                    this.since = System.currentTimeMillis();
                }
            } else if (this.phase == 4 && System.currentTimeMillis() - this.since > 3000) {
                this.phase = 5;
                this.shoot(client, "end");
                BlockPos platform = BlockPos.ofFloored(this.home.x, 200, this.home.z);
                System.out.println("TP_SMOKE floor " + client.world.getBlockState(platform) + " on " + client.world.getBlockState(platform.down()));
                System.out.println("TP_SMOKE mobs " + Crowd.size() + ", run " + Crowd.seconds() + " s: " + Clock.report());
                client.setScreen(new RunScreen(null));
                this.since = System.currentTimeMillis();
            } else if (this.phase == 5 && System.currentTimeMillis() - this.since > 3000) {
                this.shoot(client, "zoom_" + Crowd.zoom());
                float before = Crowd.zoom();
                for (var child : client.currentScreen.children()) {
                    if (child instanceof CyclingButtonWidget<?> button) {
                        button.onPress();
                    }
                }
                this.since = System.currentTimeMillis();
                if (Crowd.zoom() > before) {
                    return;
                }
                this.phase = 6;
                client.setScreen(null);
                TeekasPixel.stop(client);
                client.setScreen(new RunScreen(null));
            } else if (this.phase == 6 && System.currentTimeMillis() - this.since > 2000) {
                this.phase = 7;
                this.shoot(client, "menu");
                client.setScreen(null);
                this.since = System.currentTimeMillis();
            } else if (this.phase == 7 && System.currentTimeMillis() - this.since > 3000) {
                this.phase = 9;
                BlockPos platform = BlockPos.ofFloored(this.home.x, 200, this.home.z);
                boolean clean = client.world.getBlockState(platform).isOf(Blocks.AIR)
                    && client.world.getBlockState(platform.down()).isOf(Blocks.AIR);
                boolean back = client.player.getPos().distanceTo(this.home) < 1.0 && !client.player.isSpectator();
                int left = Crowd.size();
                System.out.println("TP_SMOKE " + (clean && back && left == 0 ? "OK" : "FAILED") + " platform gone " + clean + ", player back " + back + ", mobs left " + left);
                client.scheduleStop();
            }
        } catch (RuntimeException e) {
            this.phase = 9;
            System.out.println("TP_SMOKE FAILED " + e);
            client.scheduleStop();
        }
    }

    private void shoot(MinecraftClient client, String name) {
        ScreenshotRecorder.saveScreenshot(client.runDirectory, "tp_" + name + ".png", client.getFramebuffer(), text -> {
        });
    }
}
