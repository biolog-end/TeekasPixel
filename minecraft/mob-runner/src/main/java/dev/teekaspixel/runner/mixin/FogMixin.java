package dev.teekaspixel.runner.mixin;

import com.mojang.blaze3d.systems.RenderSystem;
import dev.teekaspixel.runner.Crowd;
import net.minecraft.client.render.BackgroundRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(BackgroundRenderer.class)
public abstract class FogMixin {
    @Inject(method = "applyFog", at = @At("TAIL"))
    private static void teekaspixel$clear(CallbackInfo ci) {
        if (Crowd.running()) {
            RenderSystem.setShaderFogStart(Float.MAX_VALUE);
        }
    }
}
