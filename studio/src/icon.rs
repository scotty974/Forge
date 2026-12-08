//! Icône de l'application, dessinée en code : le monogramme FL de Forge Lab
//! (F encre, L cuivre) sur une tuile blanche, pour rester lisible sur une barre
//! des tâches sombre.
//!
//! Le même fichier sert à l'exécution (icône de fenêtre) et au `build.rs`
//! (fichier .ico intégré à l'exécutable). Aucune dépendance : un petit
//! rastériseur à base de distances signées, anti-crénelé par sur-échantillonnage.

const ENCRE: [f32; 3] = [0x1D as f32 / 255.0, 0x1D as f32 / 255.0, 0x1F as f32 / 255.0];
const CUIVRE: [f32; 3] = [0xB4 as f32 / 255.0, 0x57 as f32 / 255.0, 0x2F as f32 / 255.0];
const BLANC: [f32; 3] = [1.0, 1.0, 1.0];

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

/// Traits du monogramme dans son propre carré unité (mêmes proportions que
/// `charts::draw_monogram`) : trait d'un sixième du côté, bouts arrondis.
const W: f32 = 1.0 / 6.0;
const H: f32 = W / 2.0;
const F: [((f32, f32), (f32, f32)); 3] = [((H, H), (1.0 - H, H)), ((H, H), (H, 1.0 - H)), ((H, 0.47), (0.74, 0.47))];
const L: [((f32, f32), (f32, f32)); 2] = [((0.40, 1.0 - H), (1.0 - H, 1.0 - H)), ((1.0 - H, 1.0 - H), (1.0 - H, 0.68))];

/// Couleur (rgb, couverture) d'un point du carré unité, de bas en haut des calques.
fn sample(x: f32, y: f32) -> ([f32; 3], f32) {
    // tuile blanche ; le symbole garde une marge d'au moins un trait tout autour
    if rounded_rect(x, y, 0.5, 0.5, 0.5, 0.22) > 0.0 {
        return ([0.0; 3], 0.0);
    }
    let margin = 0.17;
    let (u, v) = ((x - margin) / (1.0 - 2.0 * margin), (y - margin) / (1.0 - 2.0 * margin));
    let on = |segs: &[((f32, f32), (f32, f32))]| segs.iter().any(|(a, b)| segment(u, v, *a, *b) <= H);
    if on(&L) {
        (CUIVRE, 1.0)
    } else if on(&F) {
        (ENCRE, 1.0)
    } else {
        (BLANC, 1.0)
    }
}

/// Le logo en RGBA (lignes de haut en bas), côté `size` pixels.
pub fn rgba(size: u32) -> Vec<u8> {
    const SS: u32 = 4;
    let mut out = Vec::with_capacity((size * size * 4) as usize);
    for py in 0..size {
        for px in 0..size {
            let (mut r, mut g, mut b, mut a) = (0.0, 0.0, 0.0, 0.0);
            for sy in 0..SS {
                for sx in 0..SS {
                    let x = (px as f32 + (sx as f32 + 0.5) / SS as f32) / size as f32;
                    let y = (py as f32 + (sy as f32 + 0.5) / SS as f32) / size as f32;
                    let (c, cov) = sample(x, y);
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
