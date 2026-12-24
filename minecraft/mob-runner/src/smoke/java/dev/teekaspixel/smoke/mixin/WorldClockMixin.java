package dev.teekaspixel.smoke.mixin;

import dev.teekaspixel.smoke.Clock;
import net.minecraft.client.render.WorldRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(WorldRenderer.class)
public abstract class WorldClockMixin {
    @Inject(method = "renderEntity", at = @At("HEAD"))
    private void teekaspixel$start(CallbackInfo ci) {
        Clock.start(0);
    }

    @Inject(method = "renderEntity", at = @At("TAIL"))
    private void teekaspixel$stop(CallbackInfo ci) {
        Clock.stop(0);
    }
}
