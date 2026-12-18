use crate::error::error::ForgeError;

/// Au-delà, la cible ressemble à un nombre à prédire (un prix, une durée), pas à des classes.
pub const MAX_CLASSES: usize = 100;

/// Texte `expected` de l'erreur « class label » d'une étiquette qui n'est pas un nombre entier.
pub const CLASS_LABEL_EXPECTED: &str = "a whole number (a class label)";

/// Texte `expected` de la même erreur pour un nombre entier, mais trop grand.
pub const CLASS_LABEL_TOO_LARGE: &str = "a smaller number (class labels must stay between -16777215 and 16777215)";

// Écart toléré : une erreur de flottant, pas une vraie décimale
const TOLERANCE: f32 = 1e-3;
// À partir de 2^24, deux entiers voisins peuvent donner le même f32
const TOO_LARGE: f32 = 16_777_216.0;

/// Lit une étiquette de classe : un nombre entier, à une petite erreur de flottant près
/// (0.9999 -> 1, -0.0 -> 0). `InvalidParameter` (« class label ») sinon, ou s'il est trop
/// grand pour être distingué de ses voisins.
pub fn class_label(context: &'static str, v: f32) -> Result<f32, ForgeError> {
    let r = v.round();
    let invalid = |expected| Err(ForgeError::InvalidParameter { context, name: "class label", value: v, expected });
    // écrit ainsi pour refuser aussi NaN et l'infini
    if !((v - r).abs() <= TOLERANCE) {
        return invalid(CLASS_LABEL_EXPECTED);
    }
    if r.abs() >= TOO_LARGE {
        return invalid(CLASS_LABEL_TOO_LARGE);
    }
    // + 0.0 : -0.0 devient 0.0, sinon une même classe aurait deux écritures
    Ok(r + 0.0)
}

/// Toutes les étiquettes, arrondies (voir `class_label`).
pub fn class_labels(context: &'static str, y: &[f32]) -> Result<Vec<f32>, ForgeError> {
    y.iter().map(|&v| class_label(context, v)).collect()
}

/// Les classes de `y` : étiquettes distinctes, triées. `TooManyClasses` au-delà de `MAX_CLASSES`.
pub fn distinct_classes(context: &'static str, y: &[f32]) -> Result<Vec<f32>, ForgeError> {
    let classes = sorted_unique(class_labels(context, y)?);
    if classes.len() > MAX_CLASSES {
        return Err(ForgeError::TooManyClasses { context, count: classes.len(), max: MAX_CLASSES });
    }
    Ok(classes)
}

/// Oui / non : aucune autre classe que 0 et 1.
pub fn is_binary(classes: &[f32]) -> bool {
    classes.iter().all(|c| *c == 0.0 || *c == 1.0)
}

/// Les classes d'un modèle entraîné sur `labels` (déjà arrondies). Un oui / non a toujours
/// ses deux classes, même si les lignes d'entraînement n'en montrent qu'une.
pub(crate) fn model_classes(labels: &[f32]) -> Vec<f32> {
    let classes = sorted_unique(labels.to_vec());
    if is_binary(&classes) { vec![0.0, 1.0] } else { classes }
}

/// Les étiquettes lues dans un fichier de modèle. + 0.0 : -0.0004 s'arrondit à -0.0, qui
/// doit s'écrire 0.
pub(crate) fn rounded_labels(y: &[f32]) -> Vec<f32> {
    y.iter().map(|v| v.round() + 0.0).collect()
}

/// Numéro de la classe de chaque étiquette dans `classes` (triées, et qui les contiennent toutes).
pub(crate) fn class_indices(labels: &[f32], classes: &[f32]) -> Vec<usize> {
    labels.iter().map(|l| classes.partition_point(|c| c < l)).collect()
}

/// Position de la plus grande valeur ; à égalité, la première, donc la plus petite classe.
pub(crate) fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best
}

pub(crate) fn sorted_unique(mut labels: Vec<f32>) -> Vec<f32> {
    labels.sort_by(f32::total_cmp);
    labels.dedup();
    labels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_are_whole_numbers_up_to_a_float_error() {
        for (v, expected) in [(0.0, 0.0), (0.9999, 1.0), (3.0001, 3.0), (-2.0, -2.0), (1999.0, 1999.0)] {
            assert_eq!(class_label("t", v).unwrap(), expected);
        }
        assert!(class_label("t", -0.0).unwrap().is_sign_positive());
        for bad in [0.4, 2.5, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let r = class_label("t", bad);
            assert!(
                matches!(r, Err(ForgeError::InvalidParameter { context: "t", name: "class label", expected, .. }) if expected == CLASS_LABEL_EXPECTED),
                "{bad} : {r:?}"
            );
        }
    }

    #[test]
    fn a_label_too_large_says_so() {
        assert_eq!(class_label("t", -16_777_215.0).unwrap(), -16_777_215.0);
        for big in [16_777_216.0, -16_777_216.0, 1e30] {
            let r = class_label("t", big);
            assert!(matches!(r, Err(ForgeError::InvalidParameter { expected: CLASS_LABEL_TOO_LARGE, .. })), "{big} : {r:?}");
        }
    }

    #[test]
    fn classes_are_sorted_and_need_not_be_contiguous() {
        assert_eq!(distinct_classes("t", &[7.0, 1.0, 3.0001, 1.0, 3.0]).unwrap(), [1.0, 3.0, 7.0]);
        assert_eq!(distinct_classes("t", &[0.0, -0.0]).unwrap(), [0.0]);
        assert_eq!(class_indices(&[7.0, 1.0, 3.0], &[1.0, 3.0, 7.0]), [2, 0, 1]);
    }

    #[test]
    fn too_many_classes_look_like_a_number_to_predict() {
        let y: Vec<f32> = (0..101).map(|i| i as f32).collect();
        assert_eq!(distinct_classes("t", &y[..100]).unwrap().len(), 100);
        let e = distinct_classes("t", &y).unwrap_err();
        assert!(matches!(e, ForgeError::TooManyClasses { count: 101, max: 100, .. }));
        assert!(e.to_string().contains("number to predict"), "{e}");
    }

    #[test]
    fn a_yes_no_model_always_has_both_classes() {
        assert_eq!(model_classes(&[0.0, 0.0]), [0.0, 1.0]);
        assert_eq!(model_classes(&[2.0, 0.0]), [0.0, 2.0]);
        assert!(is_binary(&[]) && is_binary(&[1.0]) && !is_binary(&[0.0, 1.0, 2.0]));
        assert_eq!(argmax(&[0.2, 0.4, 0.4]), 1);
    }
}
