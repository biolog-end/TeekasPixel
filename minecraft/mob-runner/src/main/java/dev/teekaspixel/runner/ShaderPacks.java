package dev.teekaspixel.runner;

import net.fabricmc.loader.api.FabricLoader;

/** Shader packs of Iris, if it is there. They tint everything and draw a crowd ten times slower. */
final class ShaderPacks {
    private static final String API = "net.irisshaders.iris.api.v0.IrisApi";
    private static final boolean IRIS = FabricLoader.getInstance().isModLoaded("iris");

    private ShaderPacks() {
    }

    static boolean inUse() {
        try {
            return IRIS && (boolean)Class.forName(API).getMethod("isShaderPackInUse").invoke(iris());
        } catch (ReflectiveOperationException e) {
            TeekasPixel.LOG.warn("Cannot ask Iris about its shaders", e);
            return false;
        }
    }

    /** The same as the switch in the menu of Iris. */
    static void enable(boolean on) {
        try {
            Object config = Class.forName(API).getMethod("getConfig").invoke(iris());
            Class.forName(API + "Config").getMethod("setShadersEnabledAndApply", boolean.class).invoke(config, on);
        } catch (ReflectiveOperationException e) {
            TeekasPixel.LOG.warn("Cannot switch the shaders of Iris", e);
        }
    }

    private static Object iris() throws ReflectiveOperationException {
        return Class.forName(API).getMethod("getInstance").invoke(null);
    }
}
