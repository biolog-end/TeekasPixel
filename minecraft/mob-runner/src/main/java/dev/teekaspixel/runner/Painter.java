package dev.teekaspixel.runner;

import com.mojang.blaze3d.platform.GlStateManager;
import com.mojang.blaze3d.systems.RenderSystem;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import net.minecraft.client.render.BufferBuilder;
import net.minecraft.client.render.BufferRenderer;
import net.minecraft.client.render.BuiltBuffer;
import net.minecraft.client.render.LightmapTextureManager;
import net.minecraft.client.render.OverlayTexture;
import net.minecraft.client.render.RenderLayer;
import net.minecraft.client.util.BufferAllocator;
import org.joml.Matrix4f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL13;
import org.lwjgl.opengl.GL15;
import org.lwjgl.opengl.GL20;
import org.lwjgl.opengl.GL30;
import org.lwjgl.opengl.GL31;
import org.lwjgl.opengl.GL32;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;

/** Draws the whole crowd: every pose of every kind once, as many times over as there are mobs in it. */
public final class Painter implements AutoCloseable {
    /** Layers that differ only in state the game sets up; any other is left to the game's own shaders. */
    private static final Set<String> PLAIN = Set.of(
        "entity_cutout",
        "entity_cutout_no_cull",
        "entity_cutout_no_cull_z_offset",
        "entity_translucent",
        "entity_translucent_cull"
    );
    /** Per mob: x, y, z, scale and the sine and cosine of its turn from north. */
    private static final int FLOATS = 8;

    private static final String VERTEX = """
        #version 150
        in vec3 Position;
        in vec2 TexCoord;
        in vec4 Color;
        in vec4 Normal;
        uniform mat4 Matrix;
        uniform samplerBuffer Mobs;
        uniform int First;
        out vec2 texCoord;
        out vec4 color;
        void main() {
            vec4 place = texelFetch(Mobs, (First + gl_InstanceID) * 2);
            vec4 turn = texelFetch(Mobs, (First + gl_InstanceID) * 2 + 1);
            vec3 p = Position * place.w;
            vec3 turned = vec3(p.x * turn.y - p.z * turn.x, p.y, p.x * turn.x + p.z * turn.y);
            gl_Position = Matrix * vec4(turned + place.xyz, 1.0);
            // What vanilla makes of two lights straight above.
            color = vec4(Color.rgb * min(1.0, max(0.0, Normal.y) * 1.2 + 0.4), Color.a);
            texCoord = TexCoord;
        }
        """;
    private static final String FRAGMENT = """
        #version 150
        uniform sampler2D Skin;
        uniform sampler2D Light;
        in vec2 texCoord;
        in vec4 color;
        out vec4 fragColor;
        void main() {
            vec4 skin = texture(Skin, texCoord);
            if (skin.a < 0.1) {
                discard;
            }
            fragColor = skin * color * texelFetch(Light, ivec2(15), 0);
        }
        """;

    /** One texture's vertices, on the GPU from vertex {@code start} on. */
    private record Skin(RenderLayer layer, Poses.Part part, boolean plain, int start) {
    }

    private final List<Skin> skins = new ArrayList<>();
    private final Map<RenderLayer, BufferAllocator> memory = new HashMap<>();
    private final int program;
    private final int matrix;
    private final int first;
    private final int array;
    private final int vertices;
    private final int indices;
    private final int mobs;
    private final int mobsTexture;
    /** Mobs in the order they are drawn, one mesh after another. */
    private final FloatBuffer sorted;
    /** By mesh: where its mobs begin in {@code sorted}; one more at the end. */
    private final int[] begin;

    Painter(Poses poses, int kinds, int mobs) {
        this.begin = new int[kinds * Poses.COUNT + 1];
        this.sorted = MemoryUtil.memAllocFloat(mobs * FLOATS);
        this.program = link();
        this.matrix = GL20.glGetUniformLocation(this.program, "Matrix");
        this.first = GL20.glGetUniformLocation(this.program, "First");
        this.mobs = GL15.glGenBuffers();
        this.mobsTexture = GL11.glGenTextures();
        this.array = GlStateManager._glGenVertexArrays();
        this.vertices = GL15.glGenBuffers();
        this.indices = GL15.glGenBuffers();

        int longest = 0;
        int size = 0;
        for (Map.Entry<RenderLayer, Poses.Part> e : poses.parts.entrySet()) {
            // Its text goes on with the state: RenderType[entity_cutout:CompositeState[...
            String name = e.getKey().toString().replaceFirst("^RenderType\\[", "").split("[:\\]]", 2)[0];
            Poses.Part part = e.getValue();
            this.skins.add(new Skin(e.getKey(), part, PLAIN.contains(name), size));
            size += part.size;
            for (int m = 0; m < part.from.length; m++) {
                longest = Math.max(longest, part.to[m] - part.from[m]);
            }
        }
        IntBuffer quads = MemoryUtil.memAllocInt(longest / 4 * 6);
        for (int v = 0; v + 3 < longest; v += 4) {
            quads.put(v).put(v + 1).put(v + 2).put(v + 2).put(v + 3).put(v);
        }
        BufferRenderer.reset();
        GlStateManager._glBindVertexArray(this.array);
        GL15.glBindBuffer(GL15.GL_ELEMENT_ARRAY_BUFFER, this.indices);
        GL15.glBufferData(GL15.GL_ELEMENT_ARRAY_BUFFER, quads.flip(), GL15.GL_STATIC_DRAW);
        MemoryUtil.memFree(quads);

        int stride = Poses.STRIDE * 4;
        GlStateManager._glBindBuffer(GL15.GL_ARRAY_BUFFER, this.vertices);
        GL15.glBufferData(GL15.GL_ARRAY_BUFFER, (long)size * stride, GL15.GL_STATIC_DRAW);
        for (Skin skin : this.skins) {
            IntBuffer data = MemoryUtil.memAllocInt(skin.part.size * Poses.STRIDE);
            data.put(skin.part.data, 0, skin.part.size * Poses.STRIDE).flip();
            GL15.glBufferSubData(GL15.GL_ARRAY_BUFFER, (long)skin.start * stride, data);
            MemoryUtil.memFree(data);
        }
        GL20.glVertexAttribPointer(0, 3, GL11.GL_FLOAT, false, stride, 0L);
        GL20.glVertexAttribPointer(1, 2, GL11.GL_FLOAT, false, stride, 12L);
        GL20.glVertexAttribPointer(2, 4, GL11.GL_UNSIGNED_BYTE, true, stride, 20L);
        GL20.glVertexAttribPointer(3, 4, GL11.GL_BYTE, true, stride, 24L);
        for (int i = 0; i < 4; i++) {
            GL20.glEnableVertexAttribArray(i);
        }
        GlStateManager._glBindVertexArray(0);
        GlStateManager._glBindBuffer(GL15.GL_ARRAY_BUFFER, 0);
        // Translucent layers last.
        this.skins.sort(Comparator.comparing((Skin s) -> s.layer.isTranslucent()).thenComparing(s -> s.plain));
    }

    private static int link() {
        int program = GL20.glCreateProgram();
        String[] inputs = {"Position", "TexCoord", "Color", "Normal"};
        for (int i = 0; i < inputs.length; i++) {
            GL20.glBindAttribLocation(program, i, inputs[i]);
        }
        for (int type : new int[]{GL20.GL_VERTEX_SHADER, GL20.GL_FRAGMENT_SHADER}) {
            int shader = GL20.glCreateShader(type);
            GL20.glShaderSource(shader, type == GL20.GL_VERTEX_SHADER ? VERTEX : FRAGMENT);
            GL20.glCompileShader(shader);
            GL20.glAttachShader(program, shader);
            // Only marks it; it lives as long as the program.
            GL20.glDeleteShader(shader);
        }
        GL20.glLinkProgram(program);
        if (GL20.glGetProgrami(program, GL20.GL_LINK_STATUS) == 0) {
            throw new IllegalStateException("the crowd's shader does not work here: " + GL20.glGetProgramInfoLog(program));
        }
        int before = GL11.glGetInteger(GL20.GL_CURRENT_PROGRAM);
        GlStateManager._glUseProgram(program);
        String[] samplers = {"Skin", "Light", "Mobs"};
        for (int i = 0; i < samplers.length; i++) {
            GL20.glUniform1i(GL20.glGetUniformLocation(program, samplers[i]), i);
        }
        GlStateManager._glUseProgram(before);
        return program;
    }

    /**
     * Draws the crowd.
     *
     * @param mesh per mob: which one shows it, see {@link Poses}
     * @param mobs per mob: x, y, z from the camera, scale, sine and cosine of its turn, 2 unused
     */
    public void draw(int[] mesh, float[] mobs) {
        Arrays.fill(this.begin, 0);
        for (int m : mesh) {
            this.begin[m + 1]++;
        }
        for (int m = 1; m < this.begin.length; m++) {
            this.begin[m] += this.begin[m - 1];
        }
        int[] next = this.begin.clone();
        for (int i = 0; i < mesh.length; i++) {
            this.sorted.put(next[mesh[i]]++ * FLOATS, mobs, i * FLOATS, FLOATS);
        }
        if (ShaderPacks.inUse()) {
            // Its own shaders are what everything has to go through.
            this.skins.forEach(this::drawVanilla);
            return;
        }
        GlStateManager._glBindBuffer(GL31.GL_TEXTURE_BUFFER, this.mobs);
        GL15.glBufferData(GL31.GL_TEXTURE_BUFFER, this.sorted, GL15.GL_STREAM_DRAW);
        GlStateManager._glBindBuffer(GL31.GL_TEXTURE_BUFFER, 0);
        for (int i = 0; i < this.skins.size(); ) {
            if (this.skins.get(i).plain) {
                i = this.drawInstanced(i);
            } else {
                this.drawVanilla(this.skins.get(i++));
            }
        }
    }

    /** Draws the plain skins from number {@code i} on and returns the first one that is not. */
    private int drawInstanced(int i) {
        BufferRenderer.reset();
        int before = GL11.glGetInteger(GL20.GL_CURRENT_PROGRAM);
        GlStateManager._glUseProgram(this.program);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            Matrix4f all = new Matrix4f(RenderSystem.getProjectionMatrix()).mul(RenderSystem.getModelViewMatrix());
            GL20.glUniformMatrix4fv(this.matrix, false, all.get(stack.mallocFloat(16)));
        }
        GlStateManager._glBindVertexArray(this.array);
        RenderSystem.activeTexture(GL13.GL_TEXTURE2);
        GL11.glBindTexture(GL31.GL_TEXTURE_BUFFER, this.mobsTexture);
        GL31.glTexBuffer(GL31.GL_TEXTURE_BUFFER, GL30.GL_RGBA32F, this.mobs);
        for (; i < this.skins.size() && this.skins.get(i).plain; i++) {
            Skin skin = this.skins.get(i);
            skin.layer.startDrawing();
            RenderSystem.activeTexture(GL13.GL_TEXTURE1);
            RenderSystem.bindTexture(RenderSystem.getShaderTexture(2));
            RenderSystem.activeTexture(GL13.GL_TEXTURE0);
            RenderSystem.bindTexture(RenderSystem.getShaderTexture(0));
            Poses.Part part = skin.part;
            for (int m = 0; m < part.from.length; m++) {
                int count = this.begin[m + 1] - this.begin[m];
                if (count > 0 && part.to[m] > part.from[m]) {
                    GL20.glUniform1i(this.first, this.begin[m]);
                    int corners = (part.to[m] - part.from[m]) / 4 * 6;
                    GL32.glDrawElementsInstancedBaseVertex(GL11.GL_TRIANGLES, corners, GL11.GL_UNSIGNED_INT, 0L, count, skin.start + part.from[m]);
                }
            }
            skin.layer.endDrawing();
        }
        RenderSystem.activeTexture(GL13.GL_TEXTURE2);
        GL11.glBindTexture(GL31.GL_TEXTURE_BUFFER, 0);
        RenderSystem.activeTexture(GL13.GL_TEXTURE0);
        GlStateManager._glBindVertexArray(0);
        GlStateManager._glUseProgram(before);
        return i;
    }

    /** Slower, but goes through the game and so through whatever mods do to it. */
    private void drawVanilla(Skin skin) {
        RenderLayer layer = skin.layer;
        BufferAllocator memory = this.memory.computeIfAbsent(layer, l -> new BufferAllocator(l.getExpectedBufferSize()));
        BufferBuilder out = new BufferBuilder(memory, layer.getDrawMode(), layer.getVertexFormat());
        Poses.Part part = skin.part;
        int[] data = part.data;
        for (int m = 0; m < part.from.length; m++) {
            for (int i = this.begin[m]; i < this.begin[m + 1]; i++) {
                float x0 = this.sorted.get(i * FLOATS);
                float y0 = this.sorted.get(i * FLOATS + 1);
                float z0 = this.sorted.get(i * FLOATS + 2);
                float scale = this.sorted.get(i * FLOATS + 3);
                float sin = this.sorted.get(i * FLOATS + 4);
                float cos = this.sorted.get(i * FLOATS + 5);
                for (int v = part.from[m] * Poses.STRIDE; v < part.to[m] * Poses.STRIDE; v += Poses.STRIDE) {
                    float x = Float.intBitsToFloat(data[v]) * scale;
                    float y = Float.intBitsToFloat(data[v + 1]) * scale;
                    float z = Float.intBitsToFloat(data[v + 2]) * scale;
                    float nx = (byte)data[v + 6] / 127.0F;
                    float ny = (byte)(data[v + 6] >> 8) / 127.0F;
                    float nz = (byte)(data[v + 6] >> 16) / 127.0F;
                    int rgba = data[v + 5];
                    out.vertex(
                        x * cos - z * sin + x0, y + y0, x * sin + z * cos + z0,
                        rgba & 0xFF00FF00 | (rgba & 0xFF) << 16 | rgba >> 16 & 0xFF,
                        Float.intBitsToFloat(data[v + 3]), Float.intBitsToFloat(data[v + 4]),
                        OverlayTexture.DEFAULT_UV, LightmapTextureManager.MAX_LIGHT_COORDINATE,
                        nx * cos - nz * sin, ny, nx * sin + nz * cos
                    );
                }
            }
        }
        BuiltBuffer built = out.endNullable();
        if (built != null) {
            layer.draw(built);
        }
    }

    @Override
    public void close() {
        this.memory.values().forEach(BufferAllocator::close);
        GlStateManager._glDeleteVertexArrays(this.array);
        GL15.glDeleteBuffers(this.vertices);
        GL15.glDeleteBuffers(this.indices);
        GL15.glDeleteBuffers(this.mobs);
        GL11.glDeleteTextures(this.mobsTexture);
        GL20.glDeleteProgram(this.program);
        MemoryUtil.memFree(this.sorted);
    }
}
