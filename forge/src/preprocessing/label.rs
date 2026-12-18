use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fmt::Display,
};

use crate::{
    error::error::{ForgeError, LabelProblem},
    input_treat::dataset::TextColumn,
    metrics::classification::labels::MAX_CLASSES,
};

/// Transforme une cible texte en numéros de classe, et inversement.
///
/// La classe `i` est la i-ème étiquette dans l'ordre alphabétique (majuscules avant
/// minuscules) : avec deux étiquettes, la seconde est donc la classe 1, dite « positive ».
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LabelEncoder {
    names: Vec<String>,
}

impl LabelEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Un encodeur aux noms déjà connus (`names`, `ModelFile::class_names`), pour numéroter
    /// un autre fichier comme celui de l'entraînement : la classe `i` s'appelle `names[i]`,
    /// dans l'ordre donné. `InvalidConfig` sans nom, avec un nom vide ou en double, ou
    /// au-delà de `MAX_CLASSES`.
    pub fn from_names(names: &[String]) -> Result<Self, ForgeError> {
        const CONTEXT: &str = "LabelEncoder::from_names";
        if names.is_empty() {
            return Err(ForgeError::InvalidConfig { context: CONTEXT, reason: "there is no class name".to_string() });
        }
        check_names(CONTEXT, names)?;
        Ok(LabelEncoder { names: names.to_vec() })
    }

    /// Les étiquettes apprises : la classe `i` s'appelle `names()[i]`.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Apprend les étiquettes. Contrairement à une variable, une cible ne peut pas avoir de
    /// case vide (`MissingLabel`) ni être constante (`InvalidConfig`).
    pub fn fit(&mut self, column: &TextColumn) -> Result<(), ForgeError> {
        const CONTEXT: &str = "LabelEncoder::fit";
        if column.is_empty() {
            return Err(ForgeError::EmptyData { context: CONTEXT });
        }
        check_no_blank(CONTEXT, column)?;
        let names: BTreeSet<&String> = column.values().iter().collect();
        if names.len() < 2 {
            return Err(ForgeError::InvalidConfig {
                context: CONTEXT,
                reason: format!("the target column {} always has the same label : at least 2 are needed", column.name()),
            });
        }
        if names.len() > MAX_CLASSES {
            return Err(ForgeError::TooManyCategories {
                context: CONTEXT,
                column: column.name().to_string(),
                count: names.len(),
                max: MAX_CLASSES,
            });
        }
        self.names = names.into_iter().cloned().collect();
        Ok(())
    }

    /// Le numéro de classe de chaque étiquette. Une étiquette jamais apprise est une erreur.
    pub fn transform(&self, labels: &[String]) -> Result<Vec<f32>, ForgeError> {
        if self.names.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        class_numbers("LabelEncoder::transform", &self.names, labels)
    }

    /// Comme `transform`, pour une colonne entière : une case vide donne `MissingLabel`, avec
    /// sa ligne. Une seule étiquette suffit, contrairement à `fit` : rien n'est appris ici.
    pub fn transform_column(&self, column: &TextColumn) -> Result<Vec<f32>, ForgeError> {
        check_no_blank("LabelEncoder::transform", column)?;
        self.transform(column.values())
    }

    pub fn fit_transform(&mut self, column: &TextColumn) -> Result<Vec<f32>, ForgeError> {
        self.fit(column)?;
        self.transform(column.values())
    }

    /// L'étiquette de chaque numéro de classe.
    pub fn inverse_transform(&self, classes: &[f32]) -> Result<Vec<String>, ForgeError> {
        if self.names.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        classes
            .iter()
            .map(|&class| {
                class_name(&self.names, class).map(str::to_string).ok_or(ForgeError::InvalidParameter {
                    context: "LabelEncoder::inverse_transform",
                    name: "class label",
                    value: class,
                    expected: "the number of a learned class",
                })
            })
            .collect()
    }
}

fn check_no_blank(context: &'static str, column: &TextColumn) -> Result<(), ForgeError> {
    match column.values().iter().position(|v| v.trim().is_empty()) {
        Some(i) => Err(ForgeError::MissingLabel { context, column: column.name().to_string(), row: i + 1 }),
        None => Ok(()),
    }
}

/// Des noms de classe utilisables : distincts, non vides, pas trop nombreux.
pub(crate) fn check_names(context: &'static str, names: &[String]) -> Result<(), ForgeError> {
    let mut seen = HashSet::new();
    if names.len() > MAX_CLASSES || names.iter().any(|n| n.trim().is_empty() || !seen.insert(n)) {
        return Err(ForgeError::InvalidConfig {
            context,
            reason: format!("the class names must be distinct, not empty, and at most {MAX_CLASSES}"),
        });
    }
    Ok(())
}

/// Le numéro de chaque étiquette dans `names` ; l'erreur nomme celle qui n'y est pas.
pub(crate) fn class_numbers(context: &'static str, names: &[String], labels: &[String]) -> Result<Vec<f32>, ForgeError> {
    let numbers: HashMap<&String, f32> = names.iter().enumerate().map(|(i, name)| (name, i as f32)).collect();
    labels
        .iter()
        .map(|label| {
            numbers.get(label).copied().ok_or_else(|| ForgeError::ClassLabel {
                context,
                problem: LabelProblem::Unknown { label: label.clone(), known: names.to_vec() },
            })
        })
        .collect()
}

/// Modèle à classes nommées et cible numérique, ou l'inverse : rien ne relie un nom à un numéro.
pub(crate) fn mixed_labels(context: &'static str, model_names: &[String], label: impl Display) -> ForgeError {
    let label = label.to_string();
    let problem = match model_names {
        [] => LabelProblem::Named { label },
        names => LabelProblem::Numbered { label, known: names.to_vec() },
    };
    ForgeError::ClassLabel { context, problem }
}

/// Le nom d'une classe, si c'est bien un numéro dans `names`.
pub fn class_name(names: &[String], class: f32) -> Option<&str> {
    // écrit ainsi pour refuser aussi NaN et l'infini
    if !(class >= 0.0 && class.fract() == 0.0) {
        return None;
    }
    names.get(class as usize).map(String::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(values: &[&str]) -> TextColumn {
        TextColumn::new("espece".into(), values.iter().map(|v| v.to_string()).collect())
    }

    #[test]
    fn labels_become_numbers_in_sorted_order_and_back() {
        let c = column(&["virginica", "setosa", "versicolor", "setosa"]);
        let mut e = LabelEncoder::new();
        assert_eq!(e.fit_transform(&c).unwrap(), [2.0, 0.0, 1.0, 0.0]);
        assert_eq!(e.names(), ["setosa", "versicolor", "virginica"]);
        assert_eq!(e.inverse_transform(&[2.0, 0.0, 1.0, 0.0]).unwrap(), c.values());
        assert!(matches!(e.transform(&["rose".into()]), Err(ForgeError::ClassLabel { .. })));
        for bad in [3.0, -1.0, 0.5, f32::NAN, f32::INFINITY] {
            assert!(matches!(e.inverse_transform(&[bad]), Err(ForgeError::InvalidParameter { .. })), "{bad}");
        }
    }

    #[test]
    fn known_names_keep_their_order() {
        let names = |v: &[&str]| v.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        // un fichier écrit à la main peut avoir des noms non triés
        let e = LabelEncoder::from_names(&names(&["rose", "lys", "tulipe"])).unwrap();
        assert_eq!(e.names(), ["rose", "lys", "tulipe"]);
        assert_eq!(e.transform(&names(&["tulipe", "lys", "rose"])).unwrap(), [2.0, 1.0, 0.0]);
        // une seule étiquette : permis, rien n'est appris
        assert_eq!(e.transform_column(&column(&["lys", "lys"])).unwrap(), [1.0, 1.0]);
        let r = e.transform_column(&column(&["lys", "iris"]));
        assert!(matches!(r, Err(ForgeError::ClassLabel { problem: LabelProblem::Unknown { ref label, .. }, .. }) if label == "iris"), "{r:?}");
        assert!(r.unwrap_err().to_string().contains("unknown label « iris »"));
        assert!(matches!(e.transform_column(&column(&["lys", ""])), Err(ForgeError::MissingLabel { row: 2, .. })));

        let many: Vec<String> = (0..101).map(|i| format!("c{i}")).collect();
        for bad in [names(&[]), names(&["a", " "]), names(&["a", "b", "a"]), many.clone()] {
            assert!(matches!(LabelEncoder::from_names(&bad), Err(ForgeError::InvalidConfig { .. })), "{} noms", bad.len());
        }
        let e = LabelEncoder::from_names(&many[..100]).unwrap();
        assert_eq!(e.transform(&many[99..100]).unwrap(), [99.0]);
    }

    #[test]
    fn unusable_targets_are_typed_errors() {
        let mut e = LabelEncoder::new();
        assert!(matches!(e.transform(&[]), Err(ForgeError::NotFitted)));
        assert!(matches!(e.inverse_transform(&[0.0]), Err(ForgeError::NotFitted)));
        assert!(matches!(e.fit(&column(&[])), Err(ForgeError::EmptyData { .. })));
        assert!(matches!(e.fit(&column(&["a", "b", ""])), Err(ForgeError::MissingLabel { ref column, row: 3, .. }) if column == "espece"));
        assert!(matches!(e.fit(&column(&["a", "a"])), Err(ForgeError::InvalidConfig { .. })));
        let many: Vec<String> = (0..101).map(|i| format!("client{i}")).collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        assert!(matches!(e.fit(&column(&many)), Err(ForgeError::TooManyCategories { count: 101, max: 100, .. })));
        assert!(e.fit(&column(&many[..100])).is_ok());
    }
}
