//! The vision slots' image contract: decode, then resize to the slot's grid.
//!
//! Port of embroider's `prepare_image` (`python/embroider/_image.py`), with the
//! `image` crate in place of Pillow. Both call the slot's own `(h, w) -> (h, w)`
//! rule first, so an image already at the slot grid is never resampled.
//!
//! Deliberate difference: Pillow resamples with `BICUBIC`, this uses the
//! `image` crate's Catmull-Rom (the same a = -0.5 cubic kernel) which does not
//! antialias on downscale. Image vectors therefore land in the same space
//! (same model, same precision, same grid) but are not bit-identical to a
//! Python host's.

use embroider::{gemma_default_target_size, vision_target_size};

/// Decode image bytes and resize them for *model_id*'s vision slot.
///
/// Returns `(rgb, h, w)`: row-major `[h, w, 3]` bytes, ready for
/// `encode_image(rgb, h, w)`.
pub fn prepare_image(data: &[u8], model_id: &str) -> Result<(Vec<u8>, usize, usize), String> {
    let image =
        image::load_from_memory(data).map_err(|err| format!("image bytes do not decode: {err}"))?.to_rgb8();
    let (height, width) = (image.height(), image.width());
    let target = if model_id.starts_with("google/") {
        gemma_default_target_size(height, width)
    } else {
        vision_target_size(height, width)
    }
    .map_err(|err| format!("{model_id}: no vision grid: {err:#}"))?;
    let (target_h, target_w) = (target.0, target.1);
    if (target_h, target_w) == (height, width) {
        return Ok((image.into_raw(), height as usize, width as usize));
    }
    let resized =
        image::imageops::resize(&image, target_w, target_h, image::imageops::FilterType::CatmullRom);
    Ok((resized.into_raw(), target_h as usize, target_w as usize))
}
