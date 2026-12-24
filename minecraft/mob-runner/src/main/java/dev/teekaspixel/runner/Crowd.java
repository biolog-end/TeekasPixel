package dev.teekaspixel.runner;

import com.mojang.brigadier.exceptions.CommandSyntaxException;
import java.util.UUID;
import net.minecraft.block.BlockState;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.world.ClientWorld;
import net.minecraft.command.argument.BlockArgumentParser;
import net.minecraft.registry.Registries;
import net.minecraft.server.integrated.IntegratedServer;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.text.Text;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.MathHelper;
import net.minecraft.util.math.Vec3d;

/**
 * The running show. Its mobs are only drawn, there are no entities behind them:
 * thousands of those would not keep up, and this way none of them can end up in
 * the world's save.
 */
public final class Crowd {
    /** Narrow, so mobs at the edge are seen from above and not from the side. */
    public static final double FOV = 30.0;
    /** Ticks everyone stands still before the run. */
    private static final int HOLD = 40;
    /** Ticks the game gets to draw a finished platform before the mobs come. */
    private static final int BUILT = 20;
    /** Ticks to wait for the platform to reach the client. */
    private static final int BUILD_TIMEOUT = 20 * 20;
    private static final int PLATFORM_Y = 200;
    private static final double VIEW_MARGIN = 1.04;
    private static final float TURN_PER_TICK = 30.0F;
    /** Slower than this, blocks per tick, a mob counts as standing. */
    private static final double STANDING = 0.02;
    /** Closer to its place than this, in blocks, a standing mob turns the way it ends. */
    private static final double ARRIVED = 0.5;

    /** Chunk builders look at it from their own threads. */
    private static volatile Crowd current;
    /** How many times bigger mobs are drawn than what fits a block; kept between runs. */
    private static float zoom = 1.0F;

    private final Show show;
    private final ClientWorld world;
    private final BlockPos corner;
    /** Per mob, now and a tick ago: where it looks, how far its legs have come and how much they swing. */
    private final float[] yaw;
    private final float[] oldYaw;
    private final float[] limb;
    private final float[] oldLimb;
    private final float[] swing;
    private final float[] oldSwing;
    /** What is handed to the painter. */
    private final int[] mesh;
    private final float[] placed;
    /** Null until the client has the platform. */
    private Painter painter;
    private final boolean oldHud;
    private final boolean oldShaders;
    private final int oldDistance;
    private int waited;
    private int built;
    /** Counts from {@code -HOLD}. */
    private int tick = -HOLD;
    /** Tick everyone was placed at last, and the one before. */
    private int shown;
    private int oldShown;
    /** Ticks since the start, for those who stand around. */
    private int age;
    private boolean paused;

    private Crowd(MinecraftClient client, Show show, BlockPos corner, double height) {
        this.show = show;
        this.world = client.world;
        this.corner = corner;
        int n = show.header.mobs();
        this.yaw = show.firstYaw.clone();
        this.oldYaw = show.firstYaw.clone();
        this.limb = new float[n];
        this.oldLimb = new float[n];
        this.swing = new float[n];
        this.oldSwing = new float[n];
        this.mesh = new int[n];
        this.placed = new float[n * 8];
        this.oldHud = client.options.hudHidden;
        client.options.hudHidden = true;
        // The platform is out of sight from high up otherwise.
        this.oldDistance = client.options.getViewDistance().getValue();
        client.options.getViewDistance().setValue(Math.max(this.oldDistance, (int)Math.ceil(height / 16.0) + 1));
        this.oldShaders = ShaderPacks.inUse();
        if (this.oldShaders) {
            ShaderPacks.enable(false);
        }
    }

    static void start(MinecraftClient client, Show show) {
        stop(client);
        IntegratedServer server = client.getServer();
        if (server == null || client.player == null || client.world == null) {
            throw new IllegalStateException(TeekasPixel.text("teekaspixel.local_only").getString());
        }
        Show.Header header = show.header;
        BlockState floor = floor(header);
        BlockPos middle = client.player.getBlockPos();
        int y = Math.min(PLATFORM_Y, client.world.getTopY() - 1);
        BlockPos corner = new BlockPos(middle.getX() - header.width() / 2, y, middle.getZ() - header.height() / 2);
        double aspect = (double)client.getWindow().getFramebufferWidth() / Math.max(1, client.getWindow().getFramebufferHeight());
        double half = Math.max(header.height() / 2.0, header.width() / 2.0 / aspect);
        double height = half / Math.tan(Math.toRadians(FOV / 2.0)) * VIEW_MARGIN;
        current = new Crowd(client, show, corner, height);
        UUID owner = client.player.getUuid();
        server.execute(() -> {
            ServerPlayerEntity player = server.getPlayerManager().getPlayer(owner);
            if (player != null) {
                Stage.build(player, header, floor, corner, height);
            }
        });
    }

    private static BlockState floor(Show.Header header) {
        try {
            return BlockArgumentParser.block(Registries.BLOCK.getReadOnlyWrapper(), header.floor(), false).blockState();
        } catch (CommandSyntaxException e) {
            throw new IllegalStateException(e.getMessage(), e);
        }
    }

    public static void stop(MinecraftClient client) {
        Crowd crowd = current;
        current = null;
        if (crowd == null) {
            return;
        }
        if (crowd.painter != null) {
            crowd.painter.close();
        }
        client.options.hudHidden = crowd.oldHud;
        client.options.getViewDistance().setValue(crowd.oldDistance);
        if (crowd.oldShaders) {
            ShaderPacks.enable(true);
        }
        IntegratedServer server = client.getServer();
        if (server != null) {
            server.execute(() -> Stage.remove(server));
        }
    }

    static void fail(MinecraftClient client, Exception e) {
        TeekasPixel.LOG.error("Mob run failed", e);
        stop(client);
        String reason = e.getMessage() == null ? e.toString() : e.getMessage();
        client.inGameHud.getChatHud().addMessage(TeekasPixel.text("teekaspixel.failed", reason));
    }

    public static boolean running() {
        return current != null;
    }

    static boolean paused() {
        return current != null && current.paused;
    }

    static void togglePause() {
        if (current != null) {
            current.paused = !current.paused;
        }
    }

    static void replay() {
        if (current != null) {
            current.tick = -HOLD;
            current.paused = false;
            current.place(true);
        }
    }

    public static float zoom() {
        return zoom;
    }

    /** Resizes the mobs where they stand. */
    public static void setZoom(float times) {
        zoom = times;
    }

    /** Seconds since the run began; negative while everyone still waits. */
    public static double seconds() {
        return current == null ? 0.0 : current.tick / 20.0;
    }

    public static boolean finished() {
        return current != null && current.tick >= current.show.header.ticks() - 1;
    }

    public static int size() {
        return current == null || current.painter == null ? 0 : current.show.header.mobs();
    }

    /** Whether the block belongs to the show's platform. */
    public static boolean standsOn(BlockPos pos) {
        Crowd crowd = current;
        return crowd != null
            && pos.getY() == crowd.corner.getY()
            && pos.getX() >= crowd.corner.getX() && pos.getX() < crowd.corner.getX() + crowd.show.header.width()
            && pos.getZ() >= crowd.corner.getZ() && pos.getZ() < crowd.corner.getZ() + crowd.show.header.height();
    }

    public static void clientTick(MinecraftClient client) {
        Crowd crowd = current;
        if (crowd == null || client.isPaused()) {
            return;
        }
        if (client.world != crowd.world) {
            stop(client);
            return;
        }
        try {
            if (crowd.painter == null) {
                crowd.gather();
            } else {
                if (!crowd.paused) {
                    crowd.tick = Math.min(crowd.tick + 1, crowd.show.header.ticks() - 1);
                }
                crowd.place(false);
            }
        } catch (RuntimeException e) {
            fail(client, e);
        }
    }

    /** Lets everyone in once the client has the platform. */
    private void gather() {
        Show.Header header = this.show.header;
        boolean ready = true;
        for (int dx : new int[]{0, header.width() - 1}) {
            for (int dz : new int[]{0, header.height() - 1}) {
                ready &= !this.world.getBlockState(this.corner.add(dx, 0, dz)).isAir();
            }
        }
        if (!ready) {
            if (++this.waited > BUILD_TIMEOUT) {
                throw new IllegalStateException("the platform did not load, try a larger render distance");
            }
            return;
        }
        if (++this.built < BUILT) {
            return;
        }
        boolean[] used = new boolean[header.kinds().length];
        for (int kind : this.show.kindOf) {
            used[kind] = true;
        }
        this.painter = new Painter(new Poses(this.world, header.kinds(), used), used.length, header.mobs());
        this.place(true);
    }

    /** Moves everyone to the current tick; {@code jump} skips the glide from where they were. */
    private void place(boolean jump) {
        int now = Math.max(this.tick, 0);
        int last = this.show.header.ticks() - 1;
        this.oldShown = jump ? now : this.shown;
        this.shown = now;
        if (!this.paused) {
            this.age++;
        }
        for (int i = 0; i < this.yaw.length; i++) {
            double x = this.show.x(now, i);
            double z = this.show.z(now, i);
            double dx = x - this.show.x(this.oldShown, i);
            double dz = z - this.show.z(this.oldShown, i);
            double moved = Math.hypot(dx, dz);

            float aim = this.yaw[i];
            if (now == 0) {
                aim = this.show.firstYaw[i];
            } else if (moved > STANDING) {
                aim = (float)Math.toDegrees(Math.atan2(-dx, dz));
            } else if (Math.hypot(this.show.x(last, i) - x, this.show.z(last, i) - z) < ARRIVED) {
                aim = this.show.lastYaw[i];
            }
            float turn = this.paused ? 0.0F : MathHelper.clamp(MathHelper.wrapDegrees(aim - this.yaw[i]), -TURN_PER_TICK, TURN_PER_TICK);
            this.oldYaw[i] = this.yaw[i];
            this.yaw[i] = jump ? this.show.firstYaw[i] : this.yaw[i] + turn;
            if (jump) {
                this.oldYaw[i] = this.yaw[i];
            }

            // As the game does it for its own mobs, for one of this size.
            float scale = this.show.header.kinds()[this.show.kindOf[i]].scale() * zoom;
            this.oldSwing[i] = this.swing[i];
            this.swing[i] += ((float)Math.min(moved * 4.0 / scale, 1.0) - this.swing[i]) * 0.4F;
            this.oldLimb[i] = this.limb[i];
            this.limb[i] += this.swing[i];
        }
    }

    /** Draws everyone, {@code part} of a tick after the last one. */
    public static void draw(MinecraftClient client, float part) {
        Crowd crowd = current;
        if (crowd == null || crowd.painter == null) {
            return;
        }
        Vec3d eye = client.gameRenderer.getCamera().getPos();
        double x0 = crowd.corner.getX() - eye.x;
        double z0 = crowd.corner.getZ() - eye.z;
        float y = (float)(crowd.corner.getY() + 1 - eye.y);
        Show show = crowd.show;
        for (int i = 0; i < crowd.yaw.length; i++) {
            // Wings and tentacles should not all move in step.
            int pose = Poses.of(crowd.age + i % 4 * 7, MathHelper.lerp(part, crowd.oldLimb[i], crowd.limb[i]), MathHelper.lerp(part, crowd.oldSwing[i], crowd.swing[i]));
            crowd.mesh[i] = show.kindOf[i] * Poses.COUNT + pose;
            float turn = (MathHelper.lerp(part, crowd.oldYaw[i], crowd.yaw[i]) - Show.NORTH) * MathHelper.RADIANS_PER_DEGREE;
            crowd.placed[i * 8] = (float)(x0 + MathHelper.lerp(part, show.x(crowd.oldShown, i), show.x(crowd.shown, i)));
            crowd.placed[i * 8 + 1] = y;
            crowd.placed[i * 8 + 2] = (float)(z0 + MathHelper.lerp(part, show.z(crowd.oldShown, i), show.z(crowd.shown, i)));
            crowd.placed[i * 8 + 3] = show.header.kinds()[show.kindOf[i]].scale() * zoom;
            crowd.placed[i * 8 + 4] = MathHelper.sin(turn);
            crowd.placed[i * 8 + 5] = MathHelper.cos(turn);
        }
        crowd.painter.draw(crowd.mesh, crowd.placed);
    }
}
