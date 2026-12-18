use crate::{error::error::ForgeError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfusionMatrix {
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub false_n: usize, // `fn` est un mot réservé en Rust
}

/// Texte `expected` de l'erreur « class label » d'une étiquette non binaire
/// (permet à l'appelant de reconnaître ce cas précis).
pub const BINARY_LABEL_EXPECTED: &str = "0 or 1 (binary classification only)";

/// Lit une étiquette binaire : `round(v)` doit valoir 0 ou 1 (true = classe 1).
/// L'arrondi tolère les petites erreurs de flottant (0.9999 -> 1, -0.0 -> 0) ;
/// toute autre valeur (2, -1, NaN, infini...) renvoie `InvalidParameter`,
/// car compter 2 comme « négatif » fausserait silencieusement accuracy / précision /
/// rappel / F1. Au-delà de deux classes, voir `class_matrix` et `labels`.
pub fn binary_label(context: &'static str, v: f32) -> Result<bool, ForgeError> {
    let r = v.round();
    if r == 1.0 {
        Ok(true)
    } else if r == 0.0 {
        Ok(false)
    } else {
        Err(ForgeError::InvalidParameter { context, name: "class label", value: v, expected: BINARY_LABEL_EXPECTED })
    }
}

/// Vérifie que toutes les étiquettes sont binaires (voir `binary_label`).
pub fn check_binary_labels(context: &'static str, y: &[f32]) -> Result<(), ForgeError> {
    y.iter().try_for_each(|&v| binary_label(context, v).map(|_| ()))
}

/// Matrice de confusion binaire (classe positive = 1).
/// Erreur `InvalidParameter` (« class label ») si une valeur de `y_true` ou de
/// `y_pred` ne s'arrondit pas à 0 ou 1 : pour plus de deux classes, utiliser
/// `class_matrix::class_matrix`.
pub fn confusion_matrix(y_pred: &[f32], y_true: &[f32]) -> Result<ConfusionMatrix, ForgeError> {
    const CONTEXT: &str = "confusion_matrix";
    if y_true.len() != y_pred.len() {
        return Err(ForgeError::LengthMismatch {
            context: "confusion_matrix",
            left: y_true.len(),
            right: y_pred.len(),
        });
    }
    if y_true.is_empty() {
        return Err(ForgeError::EmptyData {
            context: "confusion_matrix",
        });
    }

    let mut cm = ConfusionMatrix {
        tp: 0,
        fp: 0,
        tn: 0,
        false_n: 0,
    };

    for (t, p) in y_true.iter().zip(y_pred) {
        let actual = binary_label(CONTEXT, *t)?;
        let predicted = binary_label(CONTEXT, *p)?;

        match (actual, predicted) {
            (true, true) => cm.tp += 1,
            (false, true) => cm.fp += 1,
            (true, false) => cm.false_n += 1,
            (false, false) => cm.tn += 1,
        }
    }

    Ok(cm)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_the_four_cells() {
        let y_true = [1.0, 0.0, 1.0, 1.0, 0.0];
        let y_pred = [1.0, 1.0, 0.0, 1.0, 0.0];
        let cm = confusion_matrix(&y_pred, &y_true).unwrap();
        assert_eq!(cm, ConfusionMatrix { tp: 2, fp: 1, tn: 1, false_n: 1 });
    }

    #[test]
    fn false_positives_and_false_negatives_are_not_swapped() {
        // Prédit 1 alors que la vérité est 0 : faux positif.
        // Prédit 0 alors que la vérité est 1 (deux fois) : faux négatifs.
        let y_true = [0.0, 1.0, 1.0, 1.0];
        let y_pred = [1.0, 0.0, 0.0, 1.0];
        let cm = confusion_matrix(&y_pred, &y_true).unwrap();
        assert_eq!(cm, ConfusionMatrix { tp: 1, fp: 1, tn: 0, false_n: 2 });
    }

    // ---------- étiquettes binaires uniquement ----------

    fn is_class_label_error(r: &Result<ConfusionMatrix, ForgeError>) -> bool {
        matches!(
            r,
            Err(ForgeError::InvalidParameter { name: "class label", expected, .. }) if *expected == BINARY_LABEL_EXPECTED
        )
    }

    #[test]
    fn three_class_label_in_y_true_is_rejected() {
        // l'étiquette 2 n'est plus comptée comme « négative »
        let r = confusion_matrix(&[0.0, 1.0, 1.0], &[0.0, 1.0, 2.0]);
        assert!(is_class_label_error(&r), "{r:?}");
        match r {
            Err(ForgeError::InvalidParameter { context, value, .. }) => {
                assert_eq!(context, "confusion_matrix");
                assert_eq!(value, 2.0);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn three_class_label_in_y_pred_is_rejected() {
        let r = confusion_matrix(&[0.0, 2.0, 1.0], &[0.0, 1.0, 1.0]);
        assert!(is_class_label_error(&r), "{r:?}");
    }

    #[test]
    fn non_binary_labels_are_rejected() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 1.5, 2.0] {
            assert!(is_class_label_error(&confusion_matrix(&[0.0, 1.0], &[bad, 1.0])), "y_true = {bad}");
            assert!(is_class_label_error(&confusion_matrix(&[bad, 1.0], &[0.0, 1.0])), "y_pred = {bad}");
            assert!(binary_label("test", bad).is_err(), "{bad}");
            assert!(check_binary_labels("test", &[0.0, bad, 1.0]).is_err(), "{bad}");
        }
    }

    #[test]
    fn labels_close_to_zero_or_one_are_accepted() {
        assert_eq!(binary_label("test", 0.9999).unwrap(), true);
        assert_eq!(binary_label("test", 1.0).unwrap(), true);
        assert_eq!(binary_label("test", 0.0).unwrap(), false);
        assert_eq!(binary_label("test", -0.0).unwrap(), false);
        assert_eq!(binary_label("test", 0.4).unwrap(), false);
        assert!(check_binary_labels("test", &[0.9999, -0.0, 0.4, 0.0, 1.0]).is_ok());
        assert!(check_binary_labels("test", &[]).is_ok());

        // 0.9999 -> 1, -0.0 et 0.4 -> 0
        let y_true = [0.9999, -0.0, 0.4, 1.0];
        let y_pred = [1.0, 0.0, 0.9999, 0.4];
        let cm = confusion_matrix(&y_pred, &y_true).unwrap();
        assert_eq!(cm, ConfusionMatrix { tp: 1, fp: 1, tn: 1, false_n: 1 });
    }

    #[test]
    fn binary_label_error_keeps_context_and_value() {
        match binary_label("ctx", -1.0) {
            Err(ForgeError::InvalidParameter { context, name, value, expected }) => {
                assert_eq!((context, name, value, expected), ("ctx", "class label", -1.0, BINARY_LABEL_EXPECTED));
            }
            r => panic!("InvalidParameter attendu : {r:?}"),
        }
        assert!(matches!(
            check_binary_labels("ctx", &[0.0, 1.0, 3.0]),
            Err(ForgeError::InvalidParameter { context: "ctx", value, .. }) if value == 3.0
        ));
    }

    #[test]
    fn length_check_comes_before_label_check() {
        assert!(matches!(confusion_matrix(&[2.0], &[0.0, 1.0]), Err(ForgeError::LengthMismatch { .. })));
    }
}
