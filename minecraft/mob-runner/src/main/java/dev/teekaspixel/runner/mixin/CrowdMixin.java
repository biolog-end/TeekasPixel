package dev.teekaspixel.runner.mixin;

import dev.teekaspixel.runner.Crowd;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.render.WorldRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Draws the crowd right after the world's entities. */
@Mixin(WorldRenderer.class)
public abstract class CrowdMixin {
    @Inject(
        method = "render",
        at = @At(value = "INVOKE", target = "Lnet/minecraft/client/render/VertexConsumerProvider$Immediate;drawCurrentLayer()V", ordinal = 0)
    )
    private void teekaspixel$draw(CallbackInfo ci) {
        MinecraftClient client = MinecraftClient.getInstance();
        Crowd.draw(client, client.getRenderTickCounter().getTickDelta(true));
    }
}
