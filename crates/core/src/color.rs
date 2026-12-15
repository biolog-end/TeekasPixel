use std::sync::OnceLock;

use rayon::prelude::*;

fn linear_lut() -> &'static [f32; 256] {
    static LINEAR: OnceLock<[f32; 256]> = OnceLock::new();
    LINEAR.get_or_init(|| std::array::from_fn(|c| srgb_to_linear(c as u8)))
}

#[inline(always)]
fn srgb8_to_oklab_with(rgb: [u8; 3], lin: &[f32; 256]) -> [f32; 3] {
    let r = lin[rgb[0] as usize];
    let g = lin[rgb[1] as usize];
    let b = lin[rgb[2] as usize];

    let l = 0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;

    let l = l.cbrt();
    let m = m.cbrt();
    let s = s.cbrt();

    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// sRGB 8-bit → OKLab. Euclidean distance in OKLab tracks perceived difference
/// far better than RGB, which keeps the matching from mixing up hues.
pub fn srgb8_to_oklab(rgb: [u8; 3]) -> [f32; 3] {
    srgb8_to_oklab_with(rgb, linear_lut())
}

fn srgb_to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn to_oklab(pixels: &[[u8; 3]]) -> Vec<[f32; 3]> {
    let lin = linear_lut();
    pixels.par_iter().map(|&p| srgb8_to_oklab_with(p, lin)).collect()
}

/// Converts packed `rgb24` bytes (`3 * n`) into OKLab, reusing `out`.
pub fn rgb24_to_oklab_into(rgb: &[u8], out: &mut Vec<[f32; 3]>) {
    let n = rgb.len() / 3;
    let lin = linear_lut();
    out.resize(n, [0.0; 3]);
    out.par_iter_mut()
        .zip(rgb.par_chunks_exact(3))
        .for_each(|(dst, src)| *dst = srgb8_to_oklab_with([src[0], src[1], src[2]], lin));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_and_black() {
        let w = srgb8_to_oklab([255, 255, 255]);
        assert!((w[0] - 1.0).abs() < 1e-3 && w[1].abs() < 1e-3 && w[2].abs() < 1e-3);
        let k = srgb8_to_oklab([0, 0, 0]);
        assert!(k[0].abs() < 1e-6);
    }

    #[test]
    fn rgb24_into_matches_to_oklab() {
        let pixels = vec![[0, 0, 0], [255, 128, 64], [12, 200, 240], [255, 255, 255]];
        let raw: Vec<u8> = pixels.iter().flat_map(|p| *p).collect();
        let mut out = Vec::new();
        rgb24_to_oklab_into(&raw, &mut out);
        assert_eq!(out, to_oklab(&pixels));
    }
}
