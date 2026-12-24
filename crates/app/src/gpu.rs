/// Picks a high-performance adapter (compatible with `surface` when given) and
/// requests its full limits, so large particle buffers fit.
pub async fn request_device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            force_fallback_adapter: false,
        })
        .await
        .ok_or("No compatible GPU found")?;
    let info = adapter.get_info();
    log::info!(
        "GPU: {} ({:?}, {:?})",
        info.name,
        info.device_type,
        info.backend
    );
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("teekas-pixel"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await
        .map_err(|e| format!("Failed to create GPU device: {e}"))?;
    Ok((adapter, device, queue))
}

pub fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Bytes from one row of an RGBA8 texture to the next in a buffer it is
/// copied to.
fn padded_row(width: u32) -> u32 {
    (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
}

/// A buffer the CPU can read a whole RGBA8 texture from.
pub fn texture_readback(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Buffer {
    let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
    buffer(device, "texture readback", padded_row(width) as u64 * height as u64, usage)
}

pub fn copy_texture(encoder: &mut wgpu::CommandEncoder, texture: &wgpu::Texture, buffer: &wgpu::Buffer) {
    let layout = wgpu::ImageDataLayout {
        offset: 0,
        bytes_per_row: Some(padded_row(texture.width())),
        rows_per_image: Some(texture.height()),
    };
    encoder.copy_texture_to_buffer(texture.as_image_copy(), wgpu::ImageCopyBuffer { buffer, layout }, texture.size());
}

/// The pixels in a mapped `texture_readback`.
pub fn read_pixels(buffer: &wgpu::Buffer, width: u32) -> Vec<u8> {
    let data = buffer.slice(..).get_mapped_range();
    let (row, padded) = (width as usize * 4, padded_row(width) as usize);
    let mut pixels = Vec::with_capacity(data.len() / padded * row);
    data.chunks_exact(padded).for_each(|r| pixels.extend_from_slice(&r[..row]));
    pixels
}
