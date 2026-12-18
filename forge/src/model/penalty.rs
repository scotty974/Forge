//! Pénalité sur les poids d'un modèle linéaire (régression linéaire multiple, régression
//! logistique) : elle tire les poids vers 0 pour limiter le surapprentissage.
//!
//! Le terme ajouté à la loss, avec `w` les poids (jamais le biais) :
//!
//! ```text
//! alpha · ( l1_ratio · Σ|w| + (1 − l1_ratio) · Σw² )
//! ```
//!
//! - `L2 { alpha }` (Ridge) : `l1_ratio = 0`, soit `alpha · Σw²` ;
//! - `L1 { alpha }` (Lasso) : `l1_ratio = 1`, soit `alpha · Σ|w|`. Des poids deviennent
//!   exactement 0 : la colonne est écartée ;
//! - `ElasticNet { alpha, l1_ratio }` : un mélange des deux, `l1_ratio` entre 0 et 1.
//!
//! La partie L1 n'a pas de gradient en 0 : après chaque pas, un seuil doux (« proximal »,
//! méthode ISTA) ramène vers 0 de `lr · l1`, et met à 0 un poids plus petit. Pour la
//! partie L2, deux façons, qui mènent au même optimum (`l1 = alpha · l1_ratio`,
//! `l2 = alpha · (1 − l1_ratio)`) :
//!
//! - `explicit_step` (régression linéaire) : le gradient `2 · l2 · w` dans le pas, comme
//!   Ridge l'a toujours fait. Il multiplie les poids par `1 − 2 · lr · l2` : à garder petit ;
//! - `proximal_step` (régression logistique) : `w ← seuil(w − lr · g, lr · l1) / (1 + 2 · lr · l2)`.
//!   Stable quel que soit `alpha` : les poids ne changent jamais de signe sous l'effet de L2.

use serde::{Deserialize, Serialize};

use crate::error::error::ForgeError;

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Penalty {
    /// Aucune pénalité.
    #[default]
    None,
    /// Lasso : `alpha · Σ|w|`.
    L1 { alpha: f32 },
    /// Ridge : `alpha · Σw²`.
    L2 { alpha: f32 },
    /// `alpha · (l1_ratio · Σ|w| + (1 − l1_ratio) · Σw²)`. `l1_ratio = 0` est exactement
    /// `L2 { alpha }`, `l1_ratio = 1` exactement `L1 { alpha }`.
    ElasticNet { alpha: f32, l1_ratio: f32 },
}

impl Penalty {
    /// La force de la pénalité (0 sans pénalité).
    pub fn alpha(&self) -> f32 {
        match *self {
            Penalty::None => 0.0,
            Penalty::L1 { alpha } | Penalty::L2 { alpha } | Penalty::ElasticNet { alpha, .. } => alpha,
        }
    }

    /// La part de L1 : 0 pour L2 (et sans pénalité), 1 pour L1.
    pub fn l1_ratio(&self) -> f32 {
        match *self {
            Penalty::None | Penalty::L2 { .. } => 0.0,
            Penalty::L1 { .. } => 1.0,
            Penalty::ElasticNet { l1_ratio, .. } => l1_ratio,
        }
    }

    /// Coefficients (L1, L2) : le terme est `l1 · Σ|w| + l2 · Σw²`.
    pub fn coefficients(&self) -> (f32, f32) {
        match *self {
            Penalty::None => (0.0, 0.0),
            Penalty::L1 { alpha } => (alpha, 0.0),
            Penalty::L2 { alpha } => (0.0, alpha),
            Penalty::ElasticNet { alpha, l1_ratio } => (alpha * l1_ratio, alpha * (1.0 - l1_ratio)),
        }
    }

    /// Vrai si la pénalité ne change rien (aucune, ou de force 0).
    pub fn is_none(&self) -> bool {
        self.coefficients() == (0.0, 0.0)
    }

    /// Refuse une force négative, un `l1_ratio` hors de [0, 1] et les valeurs non finies.
    pub fn check(&self, context: &'static str) -> Result<(), ForgeError> {
        let alpha = self.alpha();
        if !(alpha >= 0.0 && alpha.is_finite()) {
            return Err(ForgeError::InvalidParameter { context, name: "alpha", value: alpha, expected: "a finite value >= 0" });
        }
        let ratio = self.l1_ratio();
        if !(0.0..=1.0).contains(&ratio) {
            return Err(ForgeError::InvalidParameter { context, name: "l1_ratio", value: ratio, expected: "between 0 and 1" });
        }
        Ok(())
    }

    /// Le terme ajouté à la loss pour ces poids.
    pub fn value(&self, weights: &[f32]) -> f32 {
        let (l1, l2) = self.coefficients();
        // même calcul qu'avant pour Ridge : l2 · Σw², rien d'autre si la part L1 est nulle
        let ridge = l2 * weights.iter().map(|w| w * w).sum::<f32>();
        if l1 == 0.0 { ridge } else { ridge + l1 * weights.iter().map(|w| w.abs()).sum::<f32>() }
    }

    /// Un pas de descente explicite, puis le seuil L1 :
    /// `w ← seuil(w − lr · (g + 2 · l2 · w), lr · l1)`, avec `g` le gradient de la perte des
    /// données pour chaque poids. Instable si `lr · l2` approche 1 : réservé à la régression
    /// linéaire, dont Ridge a toujours fait ce calcul.
    pub(crate) fn explicit_step(&self, weights: &mut [f32], gradient: impl Iterator<Item = f32>, lr: f32) {
        let (_, l2) = self.coefficients();
        for (w, g) in weights.iter_mut().zip(gradient) {
            *w -= lr * (g + 2.0 * l2 * *w);
        }
        self.shrink(weights, lr);
    }

    /// Un pas de gradient sur la perte des données, puis toute la pénalité sous forme
    /// proximale : `w ← seuil(w − lr · g, lr · l1) / (1 + 2 · lr · l2)`. Sans pénalité, le pas
    /// de gradient seul, `w − lr · g`, calculé exactement comme avant.
    pub(crate) fn proximal_step(&self, weights: &mut [f32], gradient: impl Iterator<Item = f32>, lr: f32) {
        if self.is_none() {
            for (w, g) in weights.iter_mut().zip(gradient) {
                *w -= lr * g;
            }
            return;
        }
        let (l1, l2) = self.coefficients();
        let (threshold, scale) = (lr * l1, 1.0 + 2.0 * lr * l2);
        for (w, g) in weights.iter_mut().zip(gradient) {
            *w = soft_threshold(*w - lr * g, threshold) / scale;
        }
    }

    /// Partie L1 d'un pas de descente de taux `lr`, déjà fait sur la partie dérivable :
    /// le seuil doux. Ne fait rien sans part L1.
    fn shrink(&self, weights: &mut [f32], lr: f32) {
        let (l1, _) = self.coefficients();
        if l1 == 0.0 {
            return;
        }
        let threshold = lr * l1;
        for w in weights {
            *w = soft_threshold(*w, threshold);
        }
    }
}

/// `signe(w) · max(|w| − t, 0)` : 0 exactement (positif) si `|w| <= t`. NaN reste NaN,
/// pour que la divergence se voie.
pub(crate) fn soft_threshold(w: f32, t: f32) -> f32 {
    if w > t {
        w - t
    } else if w < -t {
        w + t
    } else if w.is_nan() {
        w
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficients_of_each_penalty() {
        assert_eq!(Penalty::None.coefficients(), (0.0, 0.0));
        assert_eq!(Penalty::L1 { alpha: 0.3 }.coefficients(), (0.3, 0.0));
        assert_eq!(Penalty::L2 { alpha: 0.3 }.coefficients(), (0.0, 0.3));
        // les deux bouts de l'Elastic Net sont exactement L2 et L1
        assert_eq!(Penalty::ElasticNet { alpha: 0.3, l1_ratio: 0.0 }.coefficients(), Penalty::L2 { alpha: 0.3 }.coefficients());
        assert_eq!(Penalty::ElasticNet { alpha: 0.3, l1_ratio: 1.0 }.coefficients(), Penalty::L1 { alpha: 0.3 }.coefficients());
        assert_eq!(Penalty::ElasticNet { alpha: 2.0, l1_ratio: 0.25 }.coefficients(), (0.5, 1.5));
        assert!(Penalty::None.is_none() && !Penalty::L1 { alpha: 1e-9 }.is_none());
    }

    #[test]
    fn value_matches_the_formula() {
        let w = [1.0, -2.0, 0.5];
        assert_eq!(Penalty::None.value(&w), 0.0);
        assert_eq!(Penalty::L2 { alpha: 0.1 }.value(&w), 0.1 * 5.25);
        assert_eq!(Penalty::L1 { alpha: 0.1 }.value(&w), 0.1 * 3.5);
        let en = Penalty::ElasticNet { alpha: 0.4, l1_ratio: 0.25 }.value(&w);
        assert!((en - (0.1 * 3.5 + 0.3 * 5.25)).abs() < 1e-6, "{en}");
    }

    #[test]
    fn soft_threshold_gives_exact_zeros() {
        assert_eq!(soft_threshold(0.5, 0.2), 0.3);
        assert_eq!(soft_threshold(-0.5, 0.2), -0.3);
        for w in [0.2, -0.2, 0.1, -0.0, 0.0] {
            assert_eq!(soft_threshold(w, 0.2).to_bits(), 0.0f32.to_bits(), "{w}");
        }
        let mut w = [0.05, -0.5, 1.0];
        Penalty::L1 { alpha: 1.0 }.shrink(&mut w, 0.1);
        assert_eq!(w, [0.0, -0.4, 0.9]);
        let mut same = [0.05, -0.5];
        Penalty::L2 { alpha: 1.0 }.shrink(&mut same, 0.1);
        assert_eq!(same, [0.05, -0.5]);
        // un poids perdu reste visible : NaN ne devient pas 0
        assert!(soft_threshold(f32::NAN, 0.2).is_nan());
    }

    #[test]
    fn proximal_step_shrinks_without_ever_flipping_the_sign() {
        // L2 : w / (1 + 2·lr·l2), même pour lr·l2 >= 1, là où un pas explicite
        // (1 − 2·lr·l2) changerait le signe et grossirait
        let mut w = [1.0f32, -2.0];
        Penalty::L2 { alpha: 1.0 }.proximal_step(&mut w, [0.0, 0.0].into_iter(), 1.0);
        assert_eq!(w, [1.0 / 3.0, -2.0 / 3.0]);
        // Elastic Net : seuil L1 puis division L2
        let mut w = [1.0f32, 0.05];
        Penalty::ElasticNet { alpha: 1.0, l1_ratio: 0.5 }.proximal_step(&mut w, [0.0, 0.0].into_iter(), 0.2);
        assert!((w[0] - 0.75).abs() < 1e-6 && w[1] == 0.0, "{w:?}");
        // sans pénalité : le pas de gradient seul, w − lr·g
        let mut w = [1.0f32];
        Penalty::None.proximal_step(&mut w, [0.5].into_iter(), 0.1);
        assert_eq!(w, [1.0 - 0.1 * 0.5]);
    }

    #[test]
    fn bad_settings_are_typed_errors() {
        let name = |p: Penalty| match p.check("test") {
            Err(ForgeError::InvalidParameter { name, .. }) => name,
            r => panic!("{p:?} : {r:?}"),
        };
        assert_eq!(name(Penalty::L2 { alpha: -0.1 }), "alpha");
        assert_eq!(name(Penalty::L1 { alpha: f32::NAN }), "alpha");
        assert_eq!(name(Penalty::L1 { alpha: f32::INFINITY }), "alpha");
        assert_eq!(name(Penalty::ElasticNet { alpha: 1.0, l1_ratio: 1.5 }), "l1_ratio");
        assert_eq!(name(Penalty::ElasticNet { alpha: 1.0, l1_ratio: -0.1 }), "l1_ratio");
        assert_eq!(name(Penalty::ElasticNet { alpha: 1.0, l1_ratio: f32::NAN }), "l1_ratio");
        for ok in [Penalty::None, Penalty::None, Penalty::ElasticNet { alpha: 3.0, l1_ratio: 1.0 }] {
            assert!(ok.check("test").is_ok());
        }
    }
}
