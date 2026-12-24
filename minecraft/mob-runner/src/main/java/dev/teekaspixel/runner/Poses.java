package dev.teekaspixel.runner;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.render.LightmapTextureManager;
import net.minecraft.client.render.RenderLayer;
import net.minecraft.client.render.VertexConsumer;
import net.minecraft.client.render.VertexConsumerProvider;
import net.minecraft.client.render.entity.EntityRenderer;
import net.minecraft.client.util.math.MatrixStack;
import net.minecraft.client.world.ClientWorld;
import net.minecraft.entity.mob.MobEntity;
import net.minecraft.util.math.MathHelper;

/**
 * The models of a show's mobs, each kind frozen in a few dozen poses. The game
 * animates and draws a mob in about 10 µs, far too long for thousands of them
 * every frame, but it only has to do it once per pose.
 */
final class Poses {
    /** Poses of a mob that stands, two ticks apart, played there and back again. */
    private static final int IDLE = 16;
    /** Poses of one walking cycle, and how far the legs swing in each round of them. */
    private static final int STEPS = 16;
    private static final int SWINGS = 3;
    static final int COUNT = IDLE + STEPS * SWINGS;
    /** Limb position after which vanilla legs are back where they were. */
    private static final float CYCLE = MathHelper.TAU / 0.6662F;

    /** Ints per vertex: x, y, z, u and v as floats, the colour and the normal as bytes. */
    static final int STRIDE = 7;

    /** All vertices with one texture, and where in them each pose of each kind is. */
    static final class Part {
        int[] data = new int[1 << 14];
        int size;
        /** By mesh: its first vertex and the first one after it. */
        final int[] from;
        final int[] to;

        private Part(int meshes) {
            this.from = new int[meshes];
            this.to = new int[meshes];
        }
    }

    final Map<RenderLayer, Part> parts = new LinkedHashMap<>();

    /** Bakes the kinds that are {@code used}. Mesh {@code kind * COUNT + pose} faces north and has its middle at the origin. */
    Poses(ClientWorld world, Show.Kind[] kinds, boolean[] used) {
        for (int kind = 0; kind < kinds.length; kind++) {
            if (used[kind]) {
                MobEntity mob = Looks.create(world, kinds[kind]);
                for (int pose = 0; pose < COUNT; pose++) {
                    this.bake(mob, kinds[kind], pose, kind * COUNT + pose, kinds.length * COUNT);
                }
            }
        }
    }

    /**
     * Which pose suits a mob best.
     *
     * @param age ticks it has been standing around
     * @param limb how far its legs have come
     * @param swing how much they swing, up to 1
     */
    static int of(int age, float limb, float swing) {
        int round = Math.round(swing * SWINGS);
        if (round == 0) {
            int at = Math.floorMod(age / 2, 2 * IDLE - 2);
            return at < IDLE ? at : 2 * IDLE - 2 - at;
        }
        int step = Math.floorMod(Math.round(limb / CYCLE * STEPS), STEPS);
        return IDLE + (Math.min(round, SWINGS) - 1) * STEPS + step;
    }

    private void bake(MobEntity mob, Show.Kind kind, int pose, int mesh, int meshes) {
        float limb = 0.0F;
        float swing = 0.0F;
        mob.age = pose * 2;
        if (pose >= IDLE) {
            limb = (float)((pose - IDLE) % STEPS) / STEPS * CYCLE;
            swing = (float)((pose - IDLE) / STEPS + 1) / SWINGS;
            // Wings beat along with the legs.
            mob.age = Math.round(limb);
        }
        // The first call only brings the legs to where the second one ends right.
        mob.limbAnimator.updateLimbs(limb - swing - mob.limbAnimator.getPos(), 1.0F);
        mob.limbAnimator.updateLimbs(swing, 1.0F);

        MatrixStack matrices = new MatrixStack();
        matrices.translate(-kind.centerX(), -kind.bottom(), -kind.centerZ());
        VertexConsumerProvider paper = layer -> {
            Part part = this.parts.computeIfAbsent(layer, l -> new Part(meshes));
            if (part.to[mesh] == 0) {
                part.from[mesh] = part.size;
            }
            return new Pen(part, mesh);
        };
        EntityRenderer<? super MobEntity> renderer = MinecraftClient.getInstance().getEntityRenderDispatcher().getRenderer(mob);
        renderer.render(mob, mob.getYaw(), 1.0F, matrices, paper, LightmapTextureManager.MAX_LIGHT_COORDINATE);
    }

    /** Writes down what a model draws. */
    private record Pen(Part part, int mesh) implements VertexConsumer {
        private Pen set(int at, int value) {
            this.part.data[(this.part.size - 1) * STRIDE + at] = value;
            return this;
        }

        @Override
        public VertexConsumer vertex(float x, float y, float z) {
            this.part.size++;
            this.part.to[this.mesh] = this.part.size;
            if (this.part.size * STRIDE > this.part.data.length) {
                this.part.data = Arrays.copyOf(this.part.data, this.part.data.length * 2);
            }
            return this.set(0, Float.floatToRawIntBits(x)).set(1, Float.floatToRawIntBits(y)).set(2, Float.floatToRawIntBits(z)).set(5, -1);
        }

        @Override
        public VertexConsumer color(int red, int green, int blue, int alpha) {
            return this.set(5, bytes(red, green, blue, alpha));
        }

        @Override
        public VertexConsumer texture(float u, float v) {
            return this.set(3, Float.floatToRawIntBits(u)).set(4, Float.floatToRawIntBits(v));
        }

        @Override
        public VertexConsumer overlay(int u, int v) {
            return this;
        }

        @Override
        public VertexConsumer light(int u, int v) {
            return this;
        }

        @Override
        public VertexConsumer normal(float x, float y, float z) {
            return this.set(6, bytes(Math.round(x * 127.0F), Math.round(y * 127.0F), Math.round(z * 127.0F), 0));
        }

        private static int bytes(int a, int b, int c, int d) {
            return a & 0xFF | (b & 0xFF) << 8 | (c & 0xFF) << 16 | (d & 0xFF) << 24;
        }
    }
}
