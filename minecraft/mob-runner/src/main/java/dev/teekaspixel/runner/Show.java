package dev.teekaspixel.runner;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.InflaterInputStream;

/** A crowd's run, written by TeekasPixel: who stands on which block and where everyone is each tick. */
final class Show {
    private static final int UNITS = 256;
    private static final int VERSION = 3;
    /** Yaw of the top of the picture. */
    static final float NORTH = 180.0F;
    private static final int MAX_SIDE = 128;
    private static final int MAX_TICKS = 20 * 120;

    /**
     * @param look natural look such as a cat's breed, empty for the plain mob
     * @param centerX middle of the mob seen from above relative to its position when it faces north, unscaled
     * @param bottom lowest point of the model relative to its feet, unscaled
     */
    record Kind(String entity, String look, String dye, float scale, float centerX, float centerZ, float bottom) {
    }

    /** @param floor block state the way commands write it */
    record Header(int version, String floor, int width, int height, int ticks, Kind[] kinds) {
        int mobs() {
            return this.width * this.height;
        }

        int seconds() {
            return Math.round(this.ticks / 20.0F);
        }
    }

    final Header header;
    /** Per mob: index into the kinds. */
    final short[] kindOf;
    /** Per mob: its yaw before the run and in its place after it. */
    final float[] firstYaw;
    final float[] lastYaw;
    /** Per tick and mob, in 1/{@link #UNITS} block from the platform's north-west corner. */
    private final char[] x;
    private final char[] z;

    private Show(Header header, short[] kindOf, float[] firstYaw, float[] lastYaw, char[] x, char[] z) {
        this.header = header;
        this.kindOf = kindOf;
        this.firstYaw = firstYaw;
        this.lastYaw = lastYaw;
        this.x = x;
        this.z = z;
    }

    double x(int tick, int mob) {
        return this.x[tick * this.kindOf.length + mob] / (double)UNITS;
    }

    double z(int tick, int mob) {
        return this.z[tick * this.kindOf.length + mob] / (double)UNITS;
    }

    static Header readHeader(Path path) throws IOException {
        try (DataInputStream in = open(path)) {
            return header(in);
        }
    }

    static Show read(Path path) throws IOException {
        try (DataInputStream in = open(path)) {
            Header header = header(in);
            int n = header.mobs();
            DataInputStream body = new DataInputStream(new BufferedInputStream(new InflaterInputStream(in), 1 << 16));
            short[] kindOf = new short[n];
            for (int i = 0; i < n; i++) {
                int kind = u16(body);
                if (kind >= header.kinds.length) {
                    throw new IOException("unknown mob " + kind);
                }
                kindOf[i] = (short)kind;
            }
            float[] firstYaw = yaws(body, header);
            float[] lastYaw = yaws(body, header);

            char[] x = new char[n * header.ticks];
            char[] z = new char[n * header.ticks];
            for (int i = 0; i < n; i++) {
                x[i] = (char)(i % header.width * UNITS + UNITS / 2);
                z[i] = (char)(i / header.width * UNITS + UNITS / 2);
            }
            for (int tick = 1; tick < header.ticks; tick++) {
                moves(body, x, tick * n, n);
                moves(body, z, tick * n, n);
            }
            return new Show(header, kindOf, firstYaw, lastYaw, x, z);
        }
    }

    /** Stored since version 3, a byte per mob, clockwise from north. */
    private static float[] yaws(DataInputStream in, Header header) throws IOException {
        float[] yaws = new float[header.mobs()];
        for (int i = 0; i < yaws.length; i++) {
            yaws[i] = header.version > 2 ? NORTH + in.readUnsignedByte() * 360.0F / 256.0F : NORTH;
        }
        return yaws;
    }

    private static void moves(InputStream in, char[] to, int at, int n) throws IOException {
        for (int i = at; i < at + n; i++) {
            int zigzag = 0;
            for (int shift = 0; ; shift += 7) {
                int b = in.read();
                if (b < 0 || shift > 28) {
                    throw new IOException("the file is cut off");
                }
                zigzag |= (b & 0x7F) << shift;
                if (b < 0x80) {
                    break;
                }
            }
            to[i] = (char)(to[i - n] + (zigzag >>> 1 ^ -(zigzag & 1)));
        }
    }

    private static DataInputStream open(Path path) throws IOException {
        return new DataInputStream(new BufferedInputStream(Files.newInputStream(path)));
    }

    private static Header header(DataInputStream in) throws IOException {
        byte[] magic = in.readNBytes(4);
        if (!new String(magic, StandardCharsets.US_ASCII).equals("TKPX")) {
            throw new IOException("not a TeekasPixel mob run");
        }
        int version = in.readUnsignedByte();
        if (version < 1 || version > VERSION) {
            throw new IOException("file version " + version + " needs another version of the mod");
        }
        // Version 1 knew only two floors.
        String floor = version > 1 ? text(in) : in.readUnsignedByte() == 1 ? "black_concrete" : "white_concrete";
        int width = u16(in);
        int height = u16(in);
        int ticks = Integer.reverseBytes(in.readInt());
        if (width < 1 || height < 1 || width > MAX_SIDE || height > MAX_SIDE || ticks < 1 || ticks > MAX_TICKS) {
            throw new IOException("bad size " + width + "x" + height + ", " + ticks + " ticks");
        }
        Kind[] kinds = new Kind[u16(in)];
        for (int i = 0; i < kinds.length; i++) {
            kinds[i] = new Kind(text(in), text(in), text(in), f32(in), f32(in), f32(in), f32(in));
        }
        return new Header(version, floor, width, height, ticks, kinds);
    }

    private static int u16(DataInputStream in) throws IOException {
        return Short.toUnsignedInt(Short.reverseBytes(in.readShort()));
    }

    private static float f32(DataInputStream in) throws IOException {
        return Float.intBitsToFloat(Integer.reverseBytes(in.readInt()));
    }

    private static String text(DataInputStream in) throws IOException {
        return new String(in.readNBytes(in.readUnsignedByte()), StandardCharsets.UTF_8);
    }
}
