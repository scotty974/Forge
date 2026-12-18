use crate::{
    error::error::ForgeError,
    metrics::classification::{
        confusion_matrix::ConfusionMatrix,
        f1::f1_score,
        labels::{class_indices, class_labels, distinct_classes, is_binary, sorted_unique},
    },
};

/// Matrice de confusion à N classes : `counts[i][j]` = lignes de la classe `classes[i]`
/// prédites `classes[j]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassMatrix {
    /// Triées. Une classe connue du modèle y figure même sans aucune ligne évaluée.
    pub classes: Vec<f32>,
    pub counts: Vec<Vec<usize>>,
}

/// Mesures d'une classe contre toutes les autres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassScore {
    pub class: f32,
    pub precision: f32,
    pub recall: f32,
    pub f1: f32,
    /// Lignes qui sont vraiment de cette classe.
    pub support: usize,
    /// Lignes prédites dans cette classe.
    pub predicted: usize,
}

/// Moyennes simples sur les classes : une classe rare y pèse autant qu'une autre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MacroScore {
    pub precision: f32,
    pub recall: f32,
    /// Moyenne des F1 par classe (et non F1 des deux moyennes), comme scikit-learn.
    pub f1: f32,
}

fn ratio(part: usize, total: usize) -> f32 {
    if total == 0 { 0.0 } else { part as f32 / total as f32 }
}

impl ClassMatrix {
    /// Vrai pour un oui / non (classes 0 et 1 seulement).
    pub fn is_binary(&self) -> bool {
        is_binary(&self.classes)
    }

    pub fn accuracy(&self) -> f32 {
        let total = self.counts.iter().flatten().sum();
        ratio((0..self.classes.len()).map(|i| self.counts[i][i]).sum(), total)
    }

    /// Une entrée par classe, dans l'ordre de `classes`.
    pub fn per_class(&self) -> Vec<ClassScore> {
        self.classes
            .iter()
            .enumerate()
            .map(|(i, &class)| {
                let right = self.counts[i][i];
                let support = self.counts[i].iter().sum();
                let predicted = self.counts.iter().map(|row| row[i]).sum();
                let (precision, recall) = (ratio(right, predicted), ratio(right, support));
                ClassScore { class, precision, recall, f1: f1_score(precision, recall), support, predicted }
            })
            .collect()
    }

    /// Moyenne sur les classes vues dans les vraies réponses ou les prédictions
    /// (celles que scikit-learn retient) : une classe absente des deux compterait pour 0.
    pub fn macro_score(&self) -> MacroScore {
        let seen: Vec<ClassScore> = self.per_class().into_iter().filter(|c| c.support + c.predicted > 0).collect();
        let mean = |value: fn(&ClassScore) -> f32| seen.iter().map(value).sum::<f32>() / seen.len().max(1) as f32;
        MacroScore { precision: mean(|c| c.precision), recall: mean(|c| c.recall), f1: mean(|c| c.f1) }
    }
}

impl From<ConfusionMatrix> for ClassMatrix {
    fn from(cm: ConfusionMatrix) -> Self {
        ClassMatrix { classes: vec![0.0, 1.0], counts: vec![vec![cm.tn, cm.fp], vec![cm.false_n, cm.tp]] }
    }
}

/// Matrice de confusion à N classes. `known` : les classes du modèle ou de la cible
/// entière ; celles de `y_true` et `y_pred` s'y ajoutent.
pub fn class_matrix(y_pred: &[f32], y_true: &[f32], known: &[f32]) -> Result<ClassMatrix, ForgeError> {
    const CONTEXT: &str = "class_matrix";
    if y_true.len() != y_pred.len() {
        return Err(ForgeError::LengthMismatch { context: CONTEXT, left: y_true.len(), right: y_pred.len() });
    }
    if y_true.is_empty() {
        return Err(ForgeError::EmptyData { context: CONTEXT });
    }
    let (y_true, y_pred) = (class_labels(CONTEXT, y_true)?, class_labels(CONTEXT, y_pred)?);
    let mut classes = distinct_classes(CONTEXT, known)?;
    // vérifiés à part : la limite vaut pour une cible, pas pour cette réunion
    classes.extend(distinct_classes(CONTEXT, &y_true)?);
    classes.extend(distinct_classes(CONTEXT, &y_pred)?);
    let classes = sorted_unique(classes);

    let mut counts = vec![vec![0; classes.len()]; classes.len()];
    for (t, p) in class_indices(&y_true, &classes).into_iter().zip(class_indices(&y_pred, &classes)) {
        counts[t][p] += 1;
    }
    Ok(ClassMatrix { classes, counts })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    // Valeurs de scikit-learn 1.8 : confusion_matrix et
    // precision_recall_fscore_support(average=None / "macro", zero_division=0)
    #[test]
    fn scores_match_sklearn() {
        let y = [1.0, 1.0, 1.0, 2.0, 2.0, 5.0, 5.0, 5.0, 5.0, 2.0];
        let p = [1.0, 2.0, 1.0, 2.0, 5.0, 5.0, 5.0, 1.0, 5.0, 2.0];
        let m = class_matrix(&p, &y, &[]).unwrap();
        assert_eq!(m.classes, [1.0, 2.0, 5.0]);
        assert_eq!(m.counts, [[2, 1, 0], [0, 2, 1], [1, 0, 3]]);
        assert!(close(m.accuracy(), 0.7));
        let f1: Vec<f32> = m.per_class().iter().map(|c| c.f1).collect();
        assert!(close(f1[0], 2.0 / 3.0) && close(f1[1], 2.0 / 3.0) && close(f1[2], 0.75), "{f1:?}");
        let s = m.macro_score();
        assert!(close(s.precision, 0.694_444_4) && close(s.recall, 0.694_444_4) && close(s.f1, 0.694_444_4), "{s:?}");
    }

    #[test]
    fn a_class_never_seen_stays_in_the_matrix_but_not_in_the_mean() {
        let m = class_matrix(&[0.0, 1.0, 1.0], &[0.0, 1.0, 0.0], &[0.0, 1.0, 2.0]).unwrap();
        assert_eq!(m.counts, [[1, 1, 0], [0, 1, 0], [0, 0, 0]]);
        assert!(!m.is_binary());
        // précision : 1 et 0,5 ; rappel : 0,5 et 1
        let s = m.macro_score();
        assert!(close(s.precision, 0.75) && close(s.recall, 0.75) && close(s.f1, 2.0 / 3.0), "{s:?}");
        // prédite à tort sans jamais être vraie : elle compte, pour 0
        let m = class_matrix(&[0.0, 2.0], &[0.0, 0.0], &[]).unwrap();
        assert!(close(m.macro_score().precision, 0.5), "{:?}", m.macro_score());
    }

    #[test]
    fn bad_inputs_are_typed_errors() {
        assert!(matches!(class_matrix(&[1.0], &[1.0, 2.0], &[]), Err(ForgeError::LengthMismatch { .. })));
        assert!(matches!(class_matrix(&[], &[], &[]), Err(ForgeError::EmptyData { .. })));
        for bad in [f32::NAN, 1.5] {
            assert!(matches!(class_matrix(&[bad], &[1.0], &[]), Err(ForgeError::InvalidParameter { name: "class label", .. })));
            assert!(matches!(class_matrix(&[1.0], &[bad], &[]), Err(ForgeError::InvalidParameter { name: "class label", .. })));
        }
    }
}
