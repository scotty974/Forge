//! Logo de l'application, dessiné en code : deux pièces reliées sur une tuile blanche.
//!
//! Le même fichier sert à l'exécution (icône de fenêtre) et au `build.rs`
//! (fichier .ico intégré à l'exécutable). Aucune dépendance : un petit
//! rastériseur à base de distances signées, anti-crénelé par sur-échantillonnage.

const ACIER: [f32; 3] = [0x3B as f32 / 255.0, 0x7D as f32 / 255.0, 0xD8 as f32 / 255.0];
const BRAISE: [f32; 3] = [0xF2 as f32 / 255.0, 0x5C as f32 / 255.0, 0x1F as f32 / 255.0];
const AMBRE: [f32; 3] = [0xE0 as f32 / 255.0, 0xA1 as f32 / 255.0, 0x00 as f32 / 255.0];
const BLANC: [f32; 3] = [1.0, 1.0, 1.0];
const FILET: [f32; 3] = [0xDE as f32 / 255.0, 0xDE as f32 / 255.0, 0xDA as f32 / 255.0];

/// Distance signée à un rectangle arrondi centré en (cx, cy).
fn rounded_rect(x: f32, y: f32, cx: f32, cy: f32, half: f32, r: f32) -> f32 {
    let qx = (x - cx).abs() - (half - r);
    let qy = (y - cy).abs() - (half - r);
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    outside + qx.max(qy).min(0.0) - r
}

fn segment(x: f32, y: f32, a: (f32, f32), b: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let t = (((x - a.0) * dx + (y - a.1) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
    ((x - a.0 - t * dx).powi(2) + (y - a.1 - t * dy).powi(2)).sqrt()
}

/// Le lien entre les deux pièces : une courbe de Bézier quadratique, en segments.
fn link_points() -> Vec<(f32, f32)> {
    let (p0, c, p1) = ((0.50, 0.34), (0.60, 0.34), (0.60, 0.52));
    (0..=24)
        .map(|i| {
            let t = i as f32 / 24.0;
            let u = 1.0 - t;
            (u * u * p0.0 + 2.0 * u * t * c.0 + t * t * p1.0, u * u * p0.1 + 2.0 * u * t * c.1 + t * t * p1.1)
        })
        .collect()
}

/// Couleur (rgb, couverture) d'un point du carré unité, de bas en haut des calques.
fn sample(x: f32, y: f32, stroke: f32, link: &[(f32, f32)]) -> ([f32; 3], f32) {
    let mut color = [0.0; 3];
    let mut alpha = 0.0f32;
    let mut paint = |c: [f32; 3], inside: bool| {
        if inside {
            color = c;
            alpha = 1.0;
        }
    };

    // tuile blanche bordée d'un filet
    let tile = rounded_rect(x, y, 0.5, 0.5, 0.47, 0.22);
    paint(FILET, tile <= 0.0);
    paint(BLANC, tile <= -0.012);

    // les deux pièces, en contour
    paint(ACIER, rounded_rect(x, y, 0.345, 0.345, 0.155, 0.065).abs() <= stroke / 2.0);
    paint(BRAISE, rounded_rect(x, y, 0.655, 0.655, 0.155, 0.065).abs() <= stroke / 2.0);

    // le lien, puis la pastille ambre à son départ
    let d = link.windows(2).map(|w| segment(x, y, w[0], w[1])).fold(f32::MAX, f32::min);
    paint(BRAISE, d <= stroke / 2.0);
    paint(AMBRE, ((x - 0.50).powi(2) + (y - 0.34).powi(2)).sqrt() <= stroke * 0.95);

    (color, alpha)
}

/// Le logo en RGBA (lignes de haut en bas), côté `size` pixels.
pub fn rgba(size: u32) -> Vec<u8> {
    const SS: u32 = 4;
    let link = link_points();
    // trait plus épais en petite taille pour rester lisible
    let stroke = (0.07f32).max(1.7 / size as f32);
    let mut out = Vec::with_capacity((size * size * 4) as usize);
    for py in 0..size {
        for px in 0..size {
            let (mut r, mut g, mut b, mut a) = (0.0, 0.0, 0.0, 0.0);
            for sy in 0..SS {
                for sx in 0..SS {
                    let x = (px as f32 + (sx as f32 + 0.5) / SS as f32) / size as f32;
                    let y = (py as f32 + (sy as f32 + 0.5) / SS as f32) / size as f32;
                    let (c, cov) = sample(x, y, stroke, &link);
                    r += c[0] * cov;
                    g += c[1] * cov;
                    b += c[2] * cov;
                    a += cov;
                }
            }
            let n = (SS * SS) as f32;
            // couleurs non prémultipliées
            let k = if a > 0.0 { 1.0 / a } else { 0.0 };
            out.extend_from_slice(&[
                (r * k * 255.0).round() as u8,
                (g * k * 255.0).round() as u8,
                (b * k * 255.0).round() as u8,
                (a / n * 255.0).round() as u8,
            ]);
        }
    }
    out
}

/// Fichier .ico multi-tailles (images DIB 32 bits).
#[allow(dead_code)]
pub fn ico(sizes: &[u32]) -> Vec<u8> {
    let images: Vec<Vec<u8>> = sizes
        .iter()
        .map(|&s| {
            let px = rgba(s);
            let mut dib = Vec::new();
            dib.extend_from_slice(&40u32.to_le_bytes());
            dib.extend_from_slice(&(s as i32).to_le_bytes());
            dib.extend_from_slice(&((s * 2) as i32).to_le_bytes()); // image + masque
            dib.extend_from_slice(&1u16.to_le_bytes());
            dib.extend_from_slice(&32u16.to_le_bytes());
            dib.extend_from_slice(&[0; 24]);
            for row in (0..s).rev() {
                for col in 0..s {
                    let i = ((row * s + col) * 4) as usize;
                    dib.extend_from_slice(&[px[i + 2], px[i + 1], px[i], px[i + 3]]);
                }
            }
            let mask_row = (s.div_ceil(32) * 4) as usize;
            dib.extend(std::iter::repeat_n(0u8, mask_row * s as usize));
            dib
        })
        .collect();

    let mut out = Vec::new();
    out.extend_from_slice(&[0, 0, 1, 0]);
    out.extend_from_slice(&(sizes.len() as u16).to_le_bytes());
    let mut offset = 6 + 16 * sizes.len() as u32;
    for (&s, img) in sizes.iter().zip(&images) {
        let dim = if s >= 256 { 0 } else { s as u8 };
        out.extend_from_slice(&[dim, dim, 0, 0]);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&(img.len() as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += img.len() as u32;
    }
    for img in images {
        out.extend_from_slice(&img);
    }
    out
}
