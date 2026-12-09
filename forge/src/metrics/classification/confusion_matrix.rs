use crate::{error::error::ForgeError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfusionMatrix {
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub false_n: usize, // `fn` est un mot réservé en Rust
}

pub fn confusion_matrix(y_pred: &[f32], y_true: &[f32]) -> Result<ConfusionMatrix, ForgeError> {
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
        let actual = t.round() == 1.0;
        let predicted = p.round() == 1.0;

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
}