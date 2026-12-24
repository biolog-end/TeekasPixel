package dev.teekaspixel.smoke.mixin;

import dev.teekaspixel.smoke.Clock;
import net.minecraft.client.MinecraftClient;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(MinecraftClient.class)
public abstract class FrameClockMixin {
    @Inject(method = "render", at = @At("HEAD"))
    private void teekaspixel$start(CallbackInfo ci) {
        Clock.start(3);
    }

    @Inject(method = "render", at = @At("TAIL"))
    private void teekaspixel$stop(CallbackInfo ci) {
        Clock.stop(3);
    }

    @Inject(method = "tick", at = @At("HEAD"))
    private void teekaspixel$tickStart(CallbackInfo ci) {
        Clock.start(2);
    }

    @Inject(method = "tick", at = @At("RETURN"))
    private void teekaspixel$tickStop(CallbackInfo ci) {
        Clock.stop(2);
    }
}
