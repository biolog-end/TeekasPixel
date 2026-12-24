package dev.teekaspixel.runner;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import net.minecraft.client.MinecraftClient;
import net.minecraft.text.Text;
import net.minecraft.util.Language;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public final class TeekasPixel {
    static final Logger LOG = LoggerFactory.getLogger("TeekasPixel");

    private static final Map<String, Map<String, String>> WORDS = new HashMap<>();

    private TeekasPixel() {
    }

    /** The game reads a mod's translations only when Fabric API is there, so the mod's own are the fallback. */
    static Text text(String key, Object... args) {
        String word = words(MinecraftClient.getInstance().getLanguageManager().getLanguage()).get(key);
        return Text.translatableWithFallback(key, word != null ? word : words("en_us").get(key), args);
    }

    private static Map<String, String> words(String language) {
        return WORDS.computeIfAbsent(language, code -> {
            Map<String, String> words = new HashMap<>();
            try (InputStream in = TeekasPixel.class.getResourceAsStream("/assets/teekaspixel/lang/" + code + ".json")) {
                if (in != null) {
                    Language.load(in, words::put);
                }
            } catch (IOException e) {
                LOG.warn("Cannot read the {} translation", code, e);
            }
            return words;
        });
    }

    /** Where runs are listed from, next to the game's {@code saves}. */
    static Path folder(MinecraftClient client) throws IOException {
        return Files.createDirectories(client.runDirectory.toPath().resolve("teekaspixel"));
    }

    /** Reads a run in the background and starts it. */
    public static void play(MinecraftClient client, Path path) {
        CompletableFuture.supplyAsync(() -> {
            try {
                return Show.read(path);
            } catch (IOException e) {
                throw new IllegalStateException(path.getFileName() + ": " + e.getMessage(), e);
            }
        }).whenCompleteAsync((show, error) -> {
            try {
                if (error != null) {
                    throw error.getCause() instanceof Exception cause ? cause : new IllegalStateException(error);
                }
                Crowd.start(client, show);
            } catch (Exception e) {
                Crowd.fail(client, e);
            }
        }, client);
    }

    public static void stop(MinecraftClient client) {
        Crowd.stop(client);
    }
}
