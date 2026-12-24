package dev.teekaspixel.runner.mixin;

import dev.teekaspixel.runner.Stage;
import net.minecraft.server.PlayerManager;
import net.minecraft.server.network.ServerPlayerEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(PlayerManager.class)
public abstract class PlayerLeaveMixin {
    @Inject(method = "remove", at = @At("HEAD"))
    private void teekaspixel$restore(ServerPlayerEntity player, CallbackInfo ci) {
        Stage.leaving(player);
    }
}
