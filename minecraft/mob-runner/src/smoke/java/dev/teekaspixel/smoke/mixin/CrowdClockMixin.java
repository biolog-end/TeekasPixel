package dev.teekaspixel.smoke.mixin;

import dev.teekaspixel.runner.Crowd;
import dev.teekaspixel.smoke.Clock;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(value = Crowd.class, remap = false)
public abstract class CrowdClockMixin {
    @Inject(method = "draw", at = @At("HEAD"))
    private static void teekaspixel$start(CallbackInfo ci) {
        Clock.start(1);
    }

    @Inject(method = "draw", at = @At("TAIL"))
    private static void teekaspixel$stop(CallbackInfo ci) {
        Clock.stop(1);
    }
}
