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
