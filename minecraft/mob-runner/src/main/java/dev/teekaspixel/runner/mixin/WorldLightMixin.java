package dev.teekaspixel.runner.mixin;

import com.mojang.blaze3d.systems.RenderSystem;
import dev.teekaspixel.runner.Crowd;
import net.minecraft.client.render.WorldRenderer;
import org.joml.Vector3f;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Lights mobs straight from above, as in the pictures the crowd was planned with. */
@Mixin(WorldRenderer.class)
public abstract class WorldLightMixin {
    @Inject(
        method = "render",
        at = {
            @At(value = "INVOKE", target = "Lnet/minecraft/client/render/DiffuseLighting;enableForLevel()V", shift = At.Shift.AFTER),
            @At(value = "INVOKE", target = "Lnet/minecraft/client/render/DiffuseLighting;disableForLevel()V", shift = At.Shift.AFTER)
        }
    )
    private void teekaspixel$light(CallbackInfo ci) {
        if (Crowd.running()) {
            Vector3f up = new Vector3f(0.0F, 1.0F, 0.0F);
            RenderSystem.setShaderLights(up, up);
        }
    }
}
