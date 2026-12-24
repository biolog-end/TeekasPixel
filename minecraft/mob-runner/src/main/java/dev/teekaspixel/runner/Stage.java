package dev.teekaspixel.runner;

import java.util.HashMap;
import java.util.Map;
import java.util.UUID;
import net.minecraft.block.Block;
import net.minecraft.block.BlockState;
import net.minecraft.block.Blocks;
import net.minecraft.block.LandingBlock;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.math.BlockPos;
import net.minecraft.util.math.Vec3d;
import net.minecraft.world.GameMode;

/** The real part of a show, on the integrated server: the platform and the player above it. */
public final class Stage {
    private static final int FLAGS = Block.NOTIFY_LISTENERS | Block.FORCE_STATE;
    private static final int NOON = 6000;
    private static Stage current;

    private final UUID owner;
    private final ServerWorld world;
    private final Map<BlockPos, BlockState> replaced = new HashMap<>();
    private final Vec3d position;
    private final float yaw;
    private final float pitch;
    private final GameMode mode;
    private final long time;

    private Stage(ServerPlayerEntity player) {
        this.owner = player.getUuid();
        this.world = player.getServerWorld();
        this.position = player.getPos();
        this.yaw = player.getYaw();
        this.pitch = player.getPitch();
        this.mode = player.interactionManager.getGameMode();
        this.time = this.world.getTimeOfDay();
    }

    /** Builds the platform with its north-west corner at {@code corner} and lifts the player's eyes {@code height} blocks above its middle. */
    static void build(ServerPlayerEntity player, Show.Header show, BlockState floor, BlockPos corner, double height) {
        remove(player.getServer());
        Stage stage = new Stage(player);
        current = stage;
        for (BlockPos pos : BlockPos.iterate(corner, corner.add(show.width() - 1, 0, show.height() - 1))) {
            if (floor.getBlock() instanceof LandingBlock) {
                // Sand and the like would fall.
                stage.put(pos.down(), Blocks.BARRIER.getDefaultState());
            }
            stage.put(pos.toImmutable(), floor);
        }
        stage.world.setTimeOfDay(NOON);
        player.changeGameMode(GameMode.SPECTATOR);
        player.teleport(
            stage.world,
            corner.getX() + show.width() / 2.0,
            corner.getY() + 1 + height - player.getStandingEyeHeight(),
            corner.getZ() + show.height() / 2.0,
            180.0F,
            90.0F
        );
    }

    private void put(BlockPos pos, BlockState state) {
        this.replaced.put(pos, this.world.getBlockState(pos));
        this.world.setBlockState(pos, state, FLAGS);
    }

    /** Puts the blocks, the time and the player back. */
    static void remove(MinecraftServer server) {
        Stage stage = current;
        current = null;
        if (stage == null) {
            return;
        }
        stage.replaced.forEach((pos, state) -> stage.world.setBlockState(pos, state, FLAGS));
        stage.world.setTimeOfDay(stage.time);
        ServerPlayerEntity player = server.getPlayerManager().getPlayer(stage.owner);
        if (player != null) {
            player.teleport(stage.world, stage.position.x, stage.position.y, stage.position.z, stage.yaw, stage.pitch);
            player.changeGameMode(stage.mode);
        }
    }

    /** The player leaves and is about to be saved. */
    public static void leaving(ServerPlayerEntity player) {
        if (current != null && current.owner.equals(player.getUuid())) {
            remove(player.getServer());
        }
    }
}
