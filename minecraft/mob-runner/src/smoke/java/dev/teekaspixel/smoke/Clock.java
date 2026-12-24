package dev.teekaspixel.smoke;

/** Where the time of a frame goes. */
public final class Clock {
    public static final String[] NAMES = {"entities", "crowd", "tick", "frame"};
    private static final long[] START = new long[NAMES.length];
    private static final long[] TOTAL = new long[NAMES.length];
    private static int frames;

    private Clock() {
    }

    public static void start(int part) {
        START[part] = System.nanoTime();
    }

    public static void stop(int part) {
        TOTAL[part] += System.nanoTime() - START[part];
        if (part == NAMES.length - 1) {
            frames++;
        }
    }

    /** Milliseconds per frame since the last report. */
    static String report() {
        StringBuilder out = new StringBuilder(frames + " frames");
        for (int i = 0; i < NAMES.length; i++) {
            out.append(String.format(java.util.Locale.ROOT, ", %s %.1f ms", NAMES[i], TOTAL[i] / 1e6 / Math.max(1, frames)));
            TOTAL[i] = 0;
        }
        frames = 0;
        return out.toString();
    }
}
