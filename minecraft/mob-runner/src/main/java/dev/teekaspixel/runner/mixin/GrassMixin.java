package dev.teekaspixel.runner.mixin;

import dev.teekaspixel.runner.Crowd;
import net.minecraft.client.color.world.BiomeColors;
import net.minecraft.util.math.BlockPos;
import net.minecraft.world.BlockRenderView;
import net.minecraft.world.biome.GrassColors;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/** Grass of the platform has the colour of plains in any biome, the one the mobs were chosen for. */
@Mixin(BiomeColors.class)
public abstract class GrassMixin {
    private static final double TEMPERATURE = 0.8;
    private static final double RAIN = 0.4;

    @Inject(method = "getGrassColor", at = @At("HEAD"), cancellable = true)
    private static void teekaspixel$plains(BlockRenderView world, BlockPos pos, CallbackInfoReturnable<Integer> result) {
        if (Crowd.standsOn(pos)) {
            result.setReturnValue(GrassColors.getColor(TEMPERATURE, RAIN));
        }
    }
}
