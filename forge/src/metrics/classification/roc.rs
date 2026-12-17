use crate::error::error::ForgeError;

/// Un point de la courbe ROC : ce que donne le classifieur s'il répond « 1 »
/// dès que la probabilité atteint `threshold`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RocPoint {
    /// Part des 0 classés 1 à tort (fp / n).
    pub fpr: f32,
    /// Part des 1 retrouvés (tp / p), c'est-à-dire le rappel.
    pub tpr: f32,
    pub threshold: f32,
}

/// Courbe ROC, de (0, 0) à (1, 1), par seuil décroissant.
#[derive(Debug, Clone, PartialEq)]
pub struct RocCurve {
    pub points: Vec<RocPoint>,
}

impl RocCurve {
    /// Aire sous la courbe (méthode des trapèzes) : 1 = classement parfait,
    /// 0,5 = hasard. C'est aussi la probabilité qu'une ligne de classe 1 reçoive
    /// un score plus élevé qu'une ligne de classe 0 (une égalité compte pour moitié).
    pub fn auc(&self) -> f32 {
        let area: f64 = self
            .points
            .windows(2)
            .map(|w| (w[1].fpr as f64 - w[0].fpr as f64) * (w[1].tpr as f64 + w[0].tpr as f64) / 2.0)
            .sum();
        area as f32
    }
}

/// Courbe ROC à partir des vraies classes (0 / 1) et des scores de la classe 1
/// (`Model::predict_proba`). Seul l'ordre des scores compte.
///
/// `ConstantTarget` si `y_true` ne contient qu'une classe : un des deux taux
/// serait une division par zéro.
pub fn roc_curve(y_true: &[f32], scores: &[f32]) -> Result<RocCurve, ForgeError> {
    const CONTEXT: &str = "roc_curve";
    if y_true.len() != scores.len() {
        return Err(ForgeError::LengthMismatch { context: CONTEXT, left: y_true.len(), right: scores.len() });
    }
    if y_true.is_empty() {
        return Err(ForgeError::EmptyData { context: CONTEXT });
    }
    if let Some(&s) = scores.iter().find(|s| s.is_nan()) {
        return Err(ForgeError::InvalidParameter { context: CONTEXT, name: "score", value: s, expected: "a number" });
    }

    // même règle que `confusion_matrix` pour lire la vraie classe
    let mut ranked: Vec<(f32, bool)> = scores.iter().zip(y_true).map(|(&s, t)| (s, t.round() == 1.0)).collect();
    let p = ranked.iter().filter(|(_, positive)| *positive).count();
    let n = ranked.len() - p;
    if p == 0 || n == 0 {
        return Err(ForgeError::ConstantTarget { context: CONTEXT });
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

    // seuil infini : rien n'est classé 1
    let mut points = vec![RocPoint { fpr: 0.0, tpr: 0.0, threshold: f32::INFINITY }];
    points.extend(count_by_threshold(&ranked).into_iter().map(|(threshold, tp, fp)| RocPoint {
        fpr: fp as f32 / n as f32,
        tpr: tp as f32 / p as f32,
        threshold,
    }));
    Ok(RocCurve { points })
}

/// Parcourt les lignes `(score, est de classe 1)`, déjà triées par score
/// décroissant, et renvoie `(seuil, tp, fp)` pour chaque score DISTINCT : le
/// nombre de 1 et de 0 dont le score est supérieur ou égal au seuil.
fn count_by_threshold(ranked: &[(f32, bool)]) -> Vec<(f32, usize, usize)> {
    let (mut tp, mut fp) = (0, 0);
    let mut out = Vec::new();
    for (i, &(score, positive)) in ranked.iter().enumerate() {
        if positive { tp += 1 } else { fp += 1 }
        // des lignes à égalité forment un seul point : on attend la dernière du groupe,
        // sinon la courbe dépendrait de leur ordre dans le fichier
        if ranked.get(i + 1).is_none_or(|next| next.0 != score) {
            out.push((score, tp, fp));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auc(y: &[f32], s: &[f32]) -> f32 {
        roc_curve(y, s).unwrap().auc()
    }

    fn coords(y: &[f32], s: &[f32]) -> Vec<(f32, f32)> {
        roc_curve(y, s).unwrap().points.iter().map(|p| (p.fpr, p.tpr)).collect()
    }

    #[test]
    fn curve_matches_hand_computation() {
        // l'exemple de la documentation de scikit-learn : AUC = 0.75
        let (y, s) = ([0.0, 0.0, 1.0, 1.0], [0.1, 0.4, 0.35, 0.8]);
        assert_eq!(coords(&y, &s), vec![(0.0, 0.0), (0.0, 0.5), (0.5, 0.5), (0.5, 1.0), (1.0, 1.0)]);
        let thresholds: Vec<f32> = roc_curve(&y, &s).unwrap().points.iter().map(|p| p.threshold).collect();
        assert_eq!(thresholds, vec![f32::INFINITY, 0.8, 0.4, 0.35, 0.1]);
        assert_eq!(auc(&y, &s), 0.75);
    }

    #[test]
    fn perfect_and_inverted_rankings() {
        let y = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(auc(&y, &[0.1, 0.2, 0.8, 0.9]), 1.0);
        assert_eq!(auc(&y, &[0.9, 0.8, 0.2, 0.1]), 0.0);
    }

    #[test]
    fn equal_scores_give_a_single_point_whatever_the_row_order() {
        // toutes les lignes à égalité : la diagonale, donc le hasard
        for y in [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]] {
            assert_eq!(coords(&y, &[0.5; 4]), vec![(0.0, 0.0), (1.0, 1.0)]);
            assert_eq!(auc(&y, &[0.5; 4]), 0.5);
        }
    }

    #[test]
    fn auc_is_the_share_of_well_ordered_pairs() {
        // peu de scores distincts : beaucoup d'égalités, comme avec les k plus proches voisins
        let y: Vec<f32> = (0..60).map(|i| ((i * 7) % 3 == 0) as u8 as f32).collect();
        let s: Vec<f32> = (0..60).map(|i| ((i * 13) % 6) as f32 / 5.0).collect();
        let (mut won, mut pairs) = (0.0, 0.0);
        for (yi, si) in y.iter().zip(&s).filter(|(y, _)| **y == 1.0) {
            for (_, sj) in y.iter().zip(&s).filter(|(y, _)| **y == 0.0) {
                pairs += *yi;
                won += if si > sj { 1.0 } else if si == sj { 0.5 } else { 0.0 };
            }
        }
        assert!((auc(&y, &s) - won / pairs).abs() < 1e-6);
    }

    #[test]
    fn curve_goes_from_the_origin_to_one_without_going_back() {
        let y: Vec<f32> = (0..50).map(|i| (i % 2) as f32).collect();
        let s: Vec<f32> = (0..50).map(|i| ((i * 17) % 23) as f32).collect();
        let c = coords(&y, &s);
        assert_eq!((c[0], c[c.len() - 1]), ((0.0, 0.0), (1.0, 1.0)));
        assert_eq!(c.len(), 24); // 23 scores distincts, plus l'origine
        assert!(c.windows(2).all(|w| w[1].0 >= w[0].0 && w[1].1 >= w[0].1));
    }

    #[test]
    fn invalid_inputs_are_refused() {
        assert!(matches!(roc_curve(&[1.0], &[0.5, 0.2]), Err(ForgeError::LengthMismatch { .. })));
        assert!(matches!(roc_curve(&[], &[]), Err(ForgeError::EmptyData { .. })));
        assert!(matches!(roc_curve(&[1.0, 0.0], &[0.5, f32::NAN]), Err(ForgeError::InvalidParameter { .. })));
        for class in [0.0, 1.0] {
            assert!(matches!(roc_curve(&[class; 2], &[0.5, 0.2]), Err(ForgeError::ConstantTarget { .. })));
        }
    }
}
