package dev.teekaspixel.runner;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;
import net.minecraft.client.gui.DrawContext;
import net.minecraft.client.gui.screen.Screen;
import net.minecraft.client.gui.tooltip.Tooltip;
import net.minecraft.client.gui.widget.ButtonWidget;
import net.minecraft.client.gui.widget.CyclingButtonWidget;
import net.minecraft.screen.ScreenTexts;
import net.minecraft.text.OrderedText;
import net.minecraft.text.Text;
import net.minecraft.util.Util;

/** Lists the exported runs and controls the one being played. */
public final class RunScreen extends Screen {
    private static final int BUTTON_WIDTH = 300;
    /** During a run the buttons keep to the side, so that the crowd can be seen. */
    private static final int SIDE_WIDTH = 150;
    private static final int SIDE_LEFT = 8;
    private static final Float[] ZOOMS = {1.0F, 1.25F, 1.5F, 2.0F, 2.5F, 3.0F, 4.0F};
    private static final int ROW = 24;
    private static final int TOP = 40;

    private final Screen parent;
    private int page;
    private Text note;

    public RunScreen(Screen parent) {
        super(TeekasPixel.text("teekaspixel.title"));
        this.parent = parent;
    }

    @Override
    protected void init() {
        boolean running = Crowd.running();
        int width = running ? SIDE_WIDTH : BUTTON_WIDTH;
        int left = running ? SIDE_LEFT : (this.width - width) / 2;
        if (running) {
            this.button(TeekasPixel.text("teekaspixel.replay"), left, TOP, width, () -> {
                Crowd.replay();
                this.client.setScreen(null);
            });
            String pause = Crowd.paused() ? "teekaspixel.resume" : "teekaspixel.pause";
            this.button(TeekasPixel.text(pause), left, TOP + ROW, width, () -> {
                Crowd.togglePause();
                this.client.setScreen(null);
            });
            this.button(TeekasPixel.text("teekaspixel.stop"), left, TOP + 2 * ROW, width, () -> {
                Crowd.stop(this.client);
                this.client.setScreen(null);
            });
            this.zoomButton(left, TOP + 3 * ROW, width);
        } else {
            this.list(left);
        }
        this.button(ScreenTexts.BACK, left, this.height - 28, width, this::close);
    }

    private void list(int left) {
        List<Path> files = this.scan();
        int rows = Math.max(1, (this.height - TOP - 4 * ROW) / ROW);
        int pages = Math.max(1, (files.size() + rows - 1) / rows);
        this.page = Math.min(this.page, pages - 1);
        int y = TOP;
        for (Path file : files.stream().skip((long)this.page * rows).limit(rows).toList()) {
            ButtonWidget button = this.button(Text.literal(file.getFileName().toString()), left, y, BUTTON_WIDTH, () -> {
                TeekasPixel.play(this.client, file);
                this.client.setScreen(null);
            });
            try {
                Show.Header h = Show.readHeader(file);
                button.setTooltip(Tooltip.of(TeekasPixel.text("teekaspixel.info", h.mobs(), h.width(), h.height(), h.seconds())));
            } catch (IOException e) {
                button.active = false;
                button.setTooltip(Tooltip.of(Text.literal(String.valueOf(e.getMessage()))));
            }
            y += ROW;
        }
        if (files.isEmpty() && this.note == null) {
            this.note = TeekasPixel.text("teekaspixel.empty");
        }

        int bottom = this.height - 52;
        int half = BUTTON_WIDTH / 2 - 2;
        this.button(TeekasPixel.text("teekaspixel.folder"), left, bottom, half, () -> {
            try {
                Util.getOperatingSystem().open(TeekasPixel.folder(this.client));
            } catch (IOException e) {
                this.note = Text.literal(e.toString());
            }
        });
        this.button(TeekasPixel.text("teekaspixel.refresh"), left + BUTTON_WIDTH - half, bottom, half, () -> {
            this.note = null;
            this.clearAndInit();
        });
        this.zoomButton(left, bottom - ROW, pages > 1 ? half : BUTTON_WIDTH);
        if (pages > 1) {
            this.button(TeekasPixel.text("teekaspixel.page", this.page + 1, pages), left + BUTTON_WIDTH - half, bottom - ROW, half, () -> {
                this.page = (this.page + 1) % pages;
                this.clearAndInit();
            });
        }
    }

    /** The newest first. */
    private List<Path> scan() {
        try (Stream<Path> all = Files.list(TeekasPixel.folder(this.client))) {
            return all.filter(p -> p.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".bin"))
                .sorted(Comparator.comparingLong((Path p) -> p.toFile().lastModified()).reversed())
                .toList();
        } catch (IOException e) {
            this.note = Text.literal(e.toString());
            return List.of();
        }
    }

    @Override
    public void filesDragged(List<Path> paths) {
        List<Path> failed = new ArrayList<>();
        for (Path path : paths) {
            try {
                Show.readHeader(path);
                Path to = TeekasPixel.folder(this.client).resolve(path.getFileName());
                if (!path.toAbsolutePath().equals(to.toAbsolutePath())) {
                    Files.copy(path, to, StandardCopyOption.REPLACE_EXISTING);
                }
            } catch (IOException e) {
                failed.add(path.getFileName());
            }
        }
        this.note = failed.isEmpty() ? null : TeekasPixel.text("teekaspixel.failed", failed.toString());
        this.clearAndInit();
    }

    private ButtonWidget button(Text label, int x, int y, int width, Runnable action) {
        return this.addDrawableChild(ButtonWidget.builder(label, b -> action.run()).dimensions(x, y, width, 20).build());
    }

    /** Click for bigger mobs, shift-click or scroll to go back. */
    private void zoomButton(int x, int y, int width) {
        this.addDrawableChild(
            CyclingButtonWidget.<Float>builder(zoom -> Text.literal("×" + (zoom % 1.0F == 0.0F ? String.valueOf(zoom.intValue()) : zoom.toString())))
                .values(ZOOMS)
                .initially(Crowd.zoom())
                .tooltip(zoom -> Tooltip.of(TeekasPixel.text("teekaspixel.zoom_hint")))
                .build(x, y, width, 20, TeekasPixel.text("teekaspixel.zoom"), (button, zoom) -> Crowd.setZoom(zoom))
        );
    }

    @Override
    public void renderBackground(DrawContext context, int mouseX, int mouseY, float delta) {
        if (!Crowd.running()) {
            super.renderBackground(context, mouseX, mouseY, delta);
        }
    }

    @Override
    public void close() {
        this.client.setScreen(this.parent);
    }

    @Override
    public void render(DrawContext context, int mouseX, int mouseY, float delta) {
        super.render(context, mouseX, mouseY, delta);
        int middle = Crowd.running() ? SIDE_LEFT + SIDE_WIDTH / 2 : this.width / 2;
        context.drawCenteredTextWithShadow(this.textRenderer, this.title, middle, 16, 0xFFFFFF);
        if (this.note != null) {
            int y = this.height - 52 - 2 * ROW;
            for (OrderedText line : this.textRenderer.wrapLines(this.note, BUTTON_WIDTH)) {
                context.drawCenteredTextWithShadow(this.textRenderer, line, this.width / 2, y, 0xE0C060);
                y += 10;
            }
        }
    }
}
