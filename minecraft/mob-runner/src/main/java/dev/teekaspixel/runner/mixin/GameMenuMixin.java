package dev.teekaspixel.runner.mixin;

import dev.teekaspixel.runner.RunScreen;
import net.minecraft.client.gui.screen.GameMenuScreen;
import net.minecraft.client.gui.screen.Screen;
import net.minecraft.client.gui.widget.ButtonWidget;
import net.minecraft.text.Text;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(GameMenuScreen.class)
public abstract class GameMenuMixin extends Screen {
    protected GameMenuMixin(Text title) {
        super(title);
    }

    @Inject(method = "initWidgets", at = @At("TAIL"))
    private void teekaspixel$button(CallbackInfo ci) {
        // Top corner: TeekasFigure keeps its buttons at the bottom.
        this.addDrawableChild(
            ButtonWidget.builder(Text.literal("TeekasPixel"), b -> this.client.setScreen(new RunScreen(this))).dimensions(8, 8, 100, 20).build()
        );
    }
}
