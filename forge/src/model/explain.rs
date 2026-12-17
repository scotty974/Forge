use crate::error::error::ForgeError;

/// Pourquoi un modèle linéaire donne cette prédiction pour une ligne.
#[derive(Debug, Clone, PartialEq)]
pub struct Explanation {
    /// Prédiction pour la ligne de référence (en général, la ligne moyenne).
    pub base: f32,
    /// Ce que chaque variable ajoute ou retire à `base`, dans l'ordre des colonnes.
    pub contributions: Vec<f32>,
}

impl Explanation {
    /// `base` plus toutes les contributions : la prédiction du modèle.
    pub fn total(&self) -> f32 {
        self.base + self.contributions.iter().sum::<f32>()
    }
}

/// Décompose `bias + Σ poids × valeur` autour d'une ligne de référence :
/// contribution = poids × (valeur − référence).
///
/// Sur des données normalisées, la ligne moyenne vaut 0 partout : `base` est
/// alors le biais, et chaque contribution `poids × valeur normalisée`.
pub fn explain_linear(weights: &[f32], bias: f32, row: &[f32], reference: &[f32]) -> Result<Explanation, ForgeError> {
    for other in [row, reference] {
        if other.len() != weights.len() {
            return Err(ForgeError::LengthMismatch { context: "explain_linear", left: other.len(), right: weights.len() });
        }
    }
    Ok(Explanation {
        base: bias + weights.iter().zip(reference).map(|(w, r)| w * r).sum::<f32>(),
        contributions: weights.iter().zip(row).zip(reference).map(|((w, x), r)| w * (x - r)).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{linear::multiple_linear::MultipleLinearRegression, model::model::Model, preprocessing::scaler::StandardScaler};

    #[test]
    fn contributions_are_measured_from_the_reference() {
        let e = explain_linear(&[3.0, -2.0], 5.0, &[10.0, 4.0], &[6.0, 1.0]).unwrap();
        // ligne de référence : 3×6 − 2×1 + 5
        assert_eq!(e, Explanation { base: 21.0, contributions: vec![12.0, -6.0] });
        assert_eq!(e.total(), 27.0);
    }

    #[test]
    fn bias_plus_contributions_is_the_prediction_of_a_trained_model() {
        let x: Vec<Vec<f32>> = (0..40).map(|i| vec![i as f32, (i % 7) as f32]).collect();
        let y: Vec<f32> = x.iter().map(|r| 3.0 * r[0] - 2.0 * r[1] + 5.0).collect();
        let mut scaler = StandardScaler::new();
        scaler.fit(&x).unwrap();
        let x = scaler.transform(&x).unwrap();
        for alpha in [0.0, 0.1] {
            let mut m = MultipleLinearRegression::new(0.05, 500).with_alpha(alpha);
            m.fit(&x, &y).unwrap();
            for (row, p) in x.iter().zip(m.predict(&x).unwrap()) {
                let e = explain_linear(m.weights(), m.bias(), row, &[0.0, 0.0]).unwrap();
                assert_eq!(e.base, m.bias());
                assert!((e.total() - p).abs() < 1e-3, "{} != {p}", e.total());
            }
        }
    }

    #[test]
    fn wrong_lengths_are_typed_errors() {
        for (row, reference) in [(&[1.0][..], &[0.0, 0.0][..]), (&[1.0, 2.0], &[0.0])] {
            let r = explain_linear(&[1.0, 2.0], 0.0, row, reference);
            assert!(matches!(r, Err(ForgeError::LengthMismatch { context: "explain_linear", left: 1, right: 2 })));
        }
    }
}
