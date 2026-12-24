package dev.teekaspixel.runner.mixin;

import dev.teekaspixel.runner.Crowd;
import net.minecraft.client.MinecraftClient;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(MinecraftClient.class)
public abstract class ClientMixin {
    @Inject(method = "tick", at = @At("TAIL"))
    private void teekaspixel$tick(CallbackInfo ci) {
        Crowd.clientTick((MinecraftClient)(Object)this);
    }

    /** The game is closed during a show. */
    @Inject(method = "stop", at = @At("HEAD"))
    private void teekaspixel$stop(CallbackInfo ci) {
        Crowd.stop((MinecraftClient)(Object)this);
    }
}
