use std::collections::BTreeSet;

use crate::{
    error::error::ForgeError,
    input_treat::dataset::{Dataset, MISSING_TEXT, TextColumn},
};

// Nombre maximum de catégories par colonne, par défaut.
// Au-delà, la colonne ressemble plutôt à un identifiant ou à une date
// (presque une valeur par ligne) : l'encoder créerait des centaines de colonnes.
pub const DEFAULT_MAX_CATEGORIES: usize = 50;

// Catégories distinctes d'une colonne texte, triées : les valeurs non vides
// (MISSING_TEXT n'est jamais une catégorie). C'est la règle de comptage de
// l'encodeur (voir `fit`) : à utiliser partout où l'on veut prévoir son résultat.
pub fn distinct_categories(col: &TextColumn) -> BTreeSet<&str> {
    col.values()
        .iter()
        .map(String::as_str)
        .filter(|v| *v != MISSING_TEXT)
        .collect()
}

// Ce que l'encodeur a appris pour une colonne texte
struct EncodedColumn {
    name: String,
    // catégories triées et sans doublon.
    // Vide = colonne constante ignorée (voir `fit`) : elle ne produit aucune colonne.
    categories: Vec<String>,
}

// Transforme chaque colonne texte en une colonne 0/1 par catégorie,
// nommée "{colonne}_{catégorie}".
// - fit : les catégories viennent des données passées à `fit`. La bibliothèque
//   permet de fitter sur le train seul puis de transformer le test ; le bloc
//   OneHotEncode du pipeline, lui, fitte sur toutes les lignes car il est placé
//   avant la séparation train / test.
// - catégorie inconnue au transform : ligne de zéros (pas d'erreur).
// - cellule vide (MISSING_TEXT) : jamais apprise comme catégorie, donc ligne de zéros.
// - colonne avec une seule catégorie apprise : ignorée, aucune colonne produite
//   (voir `fit`).
// - plus de `max_categories` catégories dans une colonne : erreur au fit.
pub struct OneHotEncoder {
    columns: Vec<EncodedColumn>,
    max_categories: usize,
}

impl OneHotEncoder {
    pub fn new() -> Self {
        Self::with_max_categories(DEFAULT_MAX_CATEGORIES)
    }

    // Encodeur qui refuse les colonnes de plus de `max` catégories
    pub fn with_max_categories(max: usize) -> Self {
        OneHotEncoder {
            columns: Vec::new(),
            max_categories: max,
        }
    }

    pub fn max_categories(&self) -> usize {
        self.max_categories
    }

    // Cette colonne produira-t-elle des colonnes 0/1 au fit ?
    // Oui si elle a entre 2 et `max_categories` catégories distinctes.
    // Non si elle est vide (erreur au fit), constante (ignorée) ou a trop de
    // catégories (erreur au fit).
    pub fn produces_columns(&self, col: &TextColumn) -> bool {
        (2..=self.max_categories).contains(&distinct_categories(col).len())
    }

    // Colonnes apprises et leurs catégories (vides pour une colonne constante ignorée)
    pub fn categories(&self) -> impl Iterator<Item = (&str, &[String])> {
        self.columns.iter().map(|c| (c.name.as_str(), c.categories.as_slice()))
    }

    // Colonnes apprises mais ignorées car constantes (une seule catégorie)
    pub fn skipped_columns(&self) -> Vec<&str> {
        self.columns
            .iter()
            .filter(|c| c.categories.is_empty())
            .map(|c| c.name.as_str())
            .collect()
    }

    pub fn fit(&mut self, data: &[TextColumn]) -> Result<(), ForgeError> {
        if data.is_empty() {
            return Err(ForgeError::EmptyData {
                context: "OneHotEncoder::fit",
            });
        }

        let n_rows = data[0].len();
        for (i, col) in data.iter().enumerate() {
            if col.len() != n_rows {
                return Err(ForgeError::LengthMismatch {
                    context: "OneHotEncoder::fit",
                    left: col.len(),
                    right: n_rows,
                });
            }
            if data[..i].iter().any(|c| c.name() == col.name()) {
                return Err(ForgeError::DuplicateColumn {
                    context: "OneHotEncoder::fit",
                    name: col.name().to_string(),
                });
            }
        }

        let mut columns = Vec::with_capacity(data.len());
        for col in data {
            // BTreeSet : trie et dédoublonne en une fois
            let categories: Vec<String> = distinct_categories(col)
                .into_iter()
                .map(str::to_string)
                .collect();

            // colonne entièrement vide : rien à apprendre (comme l'Imputer)
            if categories.is_empty() {
                return Err(ForgeError::EmptyData {
                    context: "OneHotEncoder::fit",
                });
            }

            // trop de valeurs différentes : identifiant, date… on refuse plutôt
            // que de créer une colonne par ligne
            if categories.len() > self.max_categories {
                return Err(ForgeError::TooManyCategories {
                    context: "OneHotEncoder::fit",
                    column: col.name().to_string(),
                    count: categories.len(),
                    max: self.max_categories,
                });
            }

            // Une seule catégorie (ex. "pays" toujours "France") : la colonne est
            // ignorée, elle ne produit aucune colonne 0/1. Elle reste apprise (avec
            // une liste vide) pour que transform / transform_dataset la traitent
            // pareil au train et au test : elle est retirée du dataset dans les
            // deux cas, et la largeur de sortie ne dépend que du fit.
            // Compromis : si la colonne a aussi des cases vides, sa colonne 0/1
            // n'était pas tout à fait constante (1 = valeur, 0 = vide) ; on perd
            // cette information "renseigné ou non", jugée négligeable ici, pour
            // éviter une colonne constante (variance nulle, Scaler en erreur).
            let categories = if categories.len() == 1 {
                Vec::new()
            } else {
                categories
            };

            columns.push(EncodedColumn {
                name: col.name().to_string(),
                categories,
            });
        }

        // on ne remplace l'ancien apprentissage qu'une fois le nouveau valide
        self.columns = columns;
        Ok(())
    }

    // Noms des colonnes produites, dans l'ordre de transform
    pub fn feature_names(&self) -> Result<Vec<String>, ForgeError> {
        if self.columns.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        Ok(self
            .columns
            .iter()
            .flat_map(|c| {
                c.categories
                    .iter()
                    .map(move |cat| format!("{}_{}", c.name, cat))
            })
            .collect())
    }

    // Encode les colonnes apprises. Les colonnes sont retrouvées par leur nom :
    // l'ordre de `data` n'a pas d'importance, les colonnes non apprises sont ignorées.
    pub fn transform(&self, data: &[TextColumn]) -> Result<Vec<Vec<f32>>, ForgeError> {
        if self.columns.is_empty() {
            return Err(ForgeError::NotFitted);
        }

        let mut sources: Vec<&TextColumn> = Vec::with_capacity(self.columns.len());
        for encoded in &self.columns {
            let col = data
                .iter()
                .find(|c| c.name() == encoded.name)
                .ok_or_else(|| ForgeError::UnknowColumn {
                    context: "OneHotEncoder::transform",
                    name: encoded.name.clone(),
                })?;
            sources.push(col);
        }

        let n_rows = sources[0].len();
        for col in &sources {
            if col.len() != n_rows {
                return Err(ForgeError::LengthMismatch {
                    context: "OneHotEncoder::transform",
                    left: col.len(),
                    right: n_rows,
                });
            }
        }

        let width: usize = self.columns.iter().map(|c| c.categories.len()).sum();
        let mut result = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let mut row = vec![0.0; width];
            let mut offset = 0;
            for (encoded, col) in self.columns.iter().zip(&sources) {
                // catégories triées : recherche dichotomique.
                // inconnue ou vide -> aucune case à 1
                if let Ok(pos) = encoded.categories.binary_search(&col.values()[i]) {
                    row[offset + pos] = 1.0;
                }
                offset += encoded.categories.len();
            }
            result.push(row);
        }
        Ok(result)
    }

    pub fn fit_transform(&mut self, data: &[TextColumn]) -> Result<Vec<Vec<f32>>, ForgeError> {
        self.fit(data)?;
        self.transform(data)
    }

    // Encode un Dataset : les colonnes texte apprises sont remplacées par leurs
    // colonnes 0/1, ajoutées à la fin des colonnes numériques.
    // Une colonne apprise mais ignorée (constante) est encodée "en rien" : elle
    // disparaît du dataset sans colonne 0/1, au train comme au test.
    // Les colonnes texte non apprises restent des colonnes texte.
    pub fn transform_dataset(&self, dataset: &Dataset) -> Result<Dataset, ForgeError> {
        let encoded = self.transform(dataset.text_columns())?;
        let new_names = self.feature_names()?;

        // colonnes texte non apprises : elles restent dans le dataset.
        // Les colonnes apprises disparaissent, leur nom peut donc être réutilisé.
        let remaining: Vec<TextColumn> = dataset
            .text_columns()
            .iter()
            .filter(|t| !self.columns.iter().any(|c| c.name == t.name()))
            .cloned()
            .collect();

        // un nom produit ne doit pas écraser une colonne qui reste
        for (i, name) in new_names.iter().enumerate() {
            let taken_by_numeric = dataset.headers().iter().any(|h| h == name);
            let taken_by_text = remaining.iter().any(|t| t.name() == name);
            if taken_by_numeric || taken_by_text || new_names[..i].contains(name) {
                return Err(ForgeError::DuplicateColumn {
                    context: "OneHotEncoder::transform_dataset",
                    name: name.clone(),
                });
            }
        }

        let mut headers = dataset.headers().to_vec();
        headers.extend(new_names);

        let rows = dataset
            .rows()
            .iter()
            .zip(encoded)
            .map(|(row, extra)| {
                let mut new_row = row.clone();
                new_row.extend(extra);
                new_row
            })
            .collect();

        Dataset::with_text_columns(headers, rows, remaining)
    }
}

impl Default for OneHotEncoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(name: &str, values: &[&str]) -> TextColumn {
        TextColumn::new(name.to_string(), values.iter().map(|v| v.to_string()).collect())
    }

    fn headers(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    // ville : Paris, Lyon, Paris, Nice -> catégories triées Lyon, Nice, Paris
    fn villes() -> TextColumn {
        text("ville", &["Paris", "Lyon", "Paris", "Nice"])
    }

    fn fitted(data: &[TextColumn]) -> OneHotEncoder {
        let mut encoder = OneHotEncoder::new();
        encoder.fit(data).unwrap();
        encoder
    }

    // ---------- fit ----------

    #[test]
    fn fit_categories_are_sorted_and_deduplicated() {
        let encoder = fitted(&[villes()]);

        assert_eq!(
            encoder.feature_names().unwrap(),
            vec!["ville_Lyon", "ville_Nice", "ville_Paris"]
        );
    }

    #[test]
    fn fit_ignores_missing_text() {
        let encoder = fitted(&[text("ville", &["Paris", MISSING_TEXT, "Lyon", ""])]);

        assert_eq!(
            encoder.feature_names().unwrap(),
            vec!["ville_Lyon", "ville_Paris"]
        );
    }

    #[test]
    fn fit_is_case_sensitive() {
        let encoder = fitted(&[text("ville", &["paris", "Paris"])]);

        assert_eq!(encoder.feature_names().unwrap().len(), 2);
    }

    #[test]
    fn fit_no_column_returns_error() {
        let mut encoder = OneHotEncoder::new();

        let result = encoder.fit(&[]);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn fit_column_with_only_missing_values_returns_error() {
        let mut encoder = OneHotEncoder::new();

        let result = encoder.fit(&[villes(), text("couleur", &["", "", "", ""])]);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn fit_columns_of_different_length_returns_error() {
        let mut encoder = OneHotEncoder::new();

        let result = encoder.fit(&[villes(), text("couleur", &["bleu", "rouge"])]);

        assert!(matches!(
            result,
            Err(ForgeError::LengthMismatch {
                left: 2,
                right: 4,
                ..
            })
        ));
    }

    #[test]
    fn fit_duplicate_column_names_returns_error() {
        let mut encoder = OneHotEncoder::new();

        let result = encoder.fit(&[villes(), villes()]);

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "ville"
        ));
    }

    #[test]
    fn failed_fit_keeps_previous_learning() {
        let mut encoder = fitted(&[villes()]);

        assert!(encoder.fit(&[]).is_err());

        assert_eq!(encoder.feature_names().unwrap().len(), 3);
    }

    #[test]
    fn refit_replaces_the_old_categories() {
        let mut encoder = fitted(&[villes()]);

        encoder.fit(&[text("couleur", &["bleu", "rouge"])]).unwrap();

        assert_eq!(
            encoder.feature_names().unwrap(),
            vec!["couleur_bleu", "couleur_rouge"]
        );
    }

    // ---------- feature_names ----------

    #[test]
    fn feature_names_before_fit_returns_not_fitted() {
        let encoder = OneHotEncoder::new();

        assert!(matches!(encoder.feature_names(), Err(ForgeError::NotFitted)));
    }

    #[test]
    fn feature_names_follow_column_order_then_category_order() {
        let encoder = fitted(&[
            text("ville", &["Paris", "Lyon"]),
            text("couleur", &["rouge", "bleu"]),
        ]);

        assert_eq!(
            encoder.feature_names().unwrap(),
            vec!["ville_Lyon", "ville_Paris", "couleur_bleu", "couleur_rouge"]
        );
    }

    // ---------- transform ----------

    #[test]
    fn transform_gives_the_right_matrix() {
        let encoder = fitted(&[villes()]);

        let encoded = encoder.transform(&[villes()]).unwrap();

        // colonnes : Lyon, Nice, Paris
        assert_eq!(
            encoded,
            vec![
                vec![0.0, 0.0, 1.0],
                vec![1.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0],
                vec![0.0, 1.0, 0.0],
            ]
        );
    }

    #[test]
    fn transform_each_known_row_sums_to_one_per_column() {
        let data = [
            villes(),
            text("couleur", &["bleu", "rouge", "vert", "bleu"]),
        ];
        let encoder = fitted(&data);

        let encoded = encoder.transform(&data).unwrap();

        assert_eq!(encoded.len(), 4);
        for row in &encoded {
            assert_eq!(row.len(), 6);
            // une case à 1 pour la ville (0..3), une pour la couleur (3..6)
            assert_eq!(row[..3].iter().sum::<f32>(), 1.0, "{row:?}");
            assert_eq!(row[3..].iter().sum::<f32>(), 1.0, "{row:?}");
            assert!(row.iter().all(|v| *v == 0.0 || *v == 1.0));
        }
    }

    #[test]
    fn transform_multiple_columns_layout() {
        let data = [
            text("ville", &["Paris", "Lyon"]),
            text("couleur", &["rouge", "bleu"]),
        ];
        let encoder = fitted(&data);

        let encoded = encoder.transform(&data).unwrap();

        // ville_Lyon, ville_Paris, couleur_bleu, couleur_rouge
        assert_eq!(
            encoded,
            vec![vec![0.0, 1.0, 0.0, 1.0], vec![1.0, 0.0, 1.0, 0.0]]
        );
    }

    #[test]
    fn transform_finds_columns_by_name_not_position() {
        let encoder = fitted(&[
            text("ville", &["Paris", "Lyon"]),
            text("couleur", &["rouge", "bleu"]),
        ]);

        // ordre inversé à l'entrée : même résultat
        let encoded = encoder
            .transform(&[
                text("couleur", &["rouge", "bleu"]),
                text("ville", &["Paris", "Lyon"]),
            ])
            .unwrap();

        assert_eq!(
            encoded,
            vec![vec![0.0, 1.0, 0.0, 1.0], vec![1.0, 0.0, 1.0, 0.0]]
        );
    }

    #[test]
    fn transform_unknown_category_gives_zeros() {
        let encoder = fitted(&[villes()]);

        let encoded = encoder.transform(&[text("ville", &["Marseille"])]).unwrap();

        assert_eq!(encoded, vec![vec![0.0, 0.0, 0.0]]);
    }

    #[test]
    fn transform_missing_text_gives_zeros() {
        let encoder = fitted(&[text("ville", &["Paris", "", "Lyon"])]);

        let encoded = encoder.transform(&[text("ville", &["", "Lyon"])]).unwrap();

        assert_eq!(encoded, vec![vec![0.0, 0.0], vec![1.0, 0.0]]);
    }

    #[test]
    fn transform_before_fit_returns_not_fitted() {
        let encoder = OneHotEncoder::new();

        let result = encoder.transform(&[villes()]);

        assert!(matches!(result, Err(ForgeError::NotFitted)));
    }

    #[test]
    fn transform_missing_learned_column_returns_error() {
        let encoder = fitted(&[villes()]);

        let result = encoder.transform(&[text("couleur", &["bleu"])]);

        assert!(matches!(
            result,
            Err(ForgeError::UnknowColumn { ref name, .. }) if name == "ville"
        ));
    }

    #[test]
    fn transform_ignores_unlearned_columns() {
        let encoder = fitted(&[villes()]);

        let encoded = encoder
            .transform(&[text("couleur", &["bleu"]), text("ville", &["Nice"])])
            .unwrap();

        assert_eq!(encoded, vec![vec![0.0, 1.0, 0.0]]);
    }

    #[test]
    fn transform_columns_of_different_length_returns_error() {
        let encoder = fitted(&[
            text("ville", &["Paris", "Lyon"]),
            text("couleur", &["rouge", "bleu"]),
        ]);

        let result = encoder.transform(&[
            text("ville", &["Paris", "Lyon", "Nice"]),
            text("couleur", &["rouge"]),
        ]);

        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    #[test]
    fn transform_on_test_keeps_train_width() {
        // fit sur le train, transform sur un test qui n'a pas toutes les catégories
        let train = [villes(), text("couleur", &["bleu", "rouge", "vert", "bleu"])];
        let test = [
            text("ville", &["Lyon", "Marseille"]),
            text("couleur", &["vert", "noir"]),
        ];
        let encoder = fitted(&train);

        let train_encoded = encoder.transform(&train).unwrap();
        let test_encoded = encoder.transform(&test).unwrap();

        assert_eq!(test_encoded.len(), 2);
        assert!(test_encoded.iter().all(|r| r.len() == train_encoded[0].len()));
        // Lyon, vert -> ville_Lyon et couleur_vert ; Marseille, noir -> zéros
        assert_eq!(test_encoded[0], vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(test_encoded[1], vec![0.0; 6]);
    }

    #[test]
    fn fit_transform_equals_fit_then_transform() {
        let mut a = OneHotEncoder::new();
        let b = fitted(&[villes()]);

        let encoded = a.fit_transform(&[villes()]).unwrap();

        assert_eq!(encoded, b.transform(&[villes()]).unwrap());
        assert_eq!(a.feature_names().unwrap(), b.feature_names().unwrap());
    }

    #[test]
    fn transform_empty_column_gives_no_rows() {
        let encoder = fitted(&[villes()]);

        let encoded = encoder.transform(&[text("ville", &[])]).unwrap();

        assert!(encoded.is_empty());
    }

    // ---------- transform_dataset ----------

    // surface, prix numériques + ville, couleur texte
    fn dataset() -> Dataset {
        Dataset::with_text_columns(
            headers(&["surface", "prix"]),
            vec![vec![50.0, 300.0], vec![80.0, 250.0], vec![30.0, 200.0]],
            vec![
                text("ville", &["Paris", "Lyon", "Paris"]),
                text("couleur", &["bleu", "rouge", ""]),
            ],
        )
        .unwrap()
    }

    #[test]
    fn transform_dataset_appends_encoded_columns_after_numeric() {
        let ds = dataset();
        let encoder = fitted(ds.text_columns());

        let out = encoder.transform_dataset(&ds).unwrap();

        assert_eq!(
            out.headers(),
            &[
                "surface",
                "prix",
                "ville_Lyon",
                "ville_Paris",
                "couleur_bleu",
                "couleur_rouge"
            ]
        );
        assert_eq!(
            out.rows(),
            &[
                vec![50.0, 300.0, 0.0, 1.0, 1.0, 0.0],
                vec![80.0, 250.0, 1.0, 0.0, 0.0, 1.0],
                vec![30.0, 200.0, 0.0, 1.0, 0.0, 0.0],
            ]
        );
        assert!(out.text_columns().is_empty());
        assert_eq!(out.n_row(), ds.n_row());
    }

    #[test]
    fn transform_dataset_keeps_unlearned_text_columns() {
        let ds = dataset();
        let encoder = fitted(&[ds.text_column("ville").unwrap().clone()]);

        let out = encoder.transform_dataset(&ds).unwrap();

        assert_eq!(out.headers(), &["surface", "prix", "ville_Lyon", "ville_Paris"]);
        assert_eq!(out.text_columns().len(), 1);
        assert_eq!(
            out.text_column("couleur").unwrap().values(),
            &["bleu", "rouge", ""]
        );
        assert!(out.text_column("ville").is_err());
    }

    #[test]
    fn transform_dataset_without_numeric_columns() {
        let ds = Dataset::with_text_columns(
            vec![],
            vec![vec![], vec![]],
            vec![text("ville", &["Paris", "Lyon"])],
        )
        .unwrap();
        let encoder = fitted(ds.text_columns());

        let out = encoder.transform_dataset(&ds).unwrap();

        assert_eq!(out.headers(), &["ville_Lyon", "ville_Paris"]);
        assert_eq!(out.rows(), &[vec![0.0, 1.0], vec![1.0, 0.0]]);
    }

    #[test]
    fn transform_dataset_on_test_keeps_train_columns() {
        let train = dataset();
        let encoder = fitted(train.text_columns());
        let test = Dataset::with_text_columns(
            headers(&["surface", "prix"]),
            vec![vec![60.0, 100.0]],
            vec![text("ville", &["Marseille"]), text("couleur", &["rouge"])],
        )
        .unwrap();

        let train_out = encoder.transform_dataset(&train).unwrap();
        let test_out = encoder.transform_dataset(&test).unwrap();

        assert_eq!(test_out.headers(), train_out.headers());
        assert_eq!(test_out.rows(), &[vec![60.0, 100.0, 0.0, 0.0, 0.0, 1.0]]);
    }

    #[test]
    fn transform_dataset_before_fit_returns_not_fitted() {
        let encoder = OneHotEncoder::new();

        let result = encoder.transform_dataset(&dataset());

        assert!(matches!(result, Err(ForgeError::NotFitted)));
    }

    #[test]
    fn transform_dataset_name_taken_by_numeric_returns_error() {
        // colonne numérique "ville_Paris" déjà présente
        let ds = Dataset::with_text_columns(
            headers(&["ville_Paris"]),
            vec![vec![1.0], vec![2.0]],
            vec![text("ville", &["Paris", "Lyon"])],
        )
        .unwrap();
        let encoder = fitted(ds.text_columns());

        let result = encoder.transform_dataset(&ds);

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "ville_Paris"
        ));
    }

    #[test]
    fn transform_dataset_name_taken_by_kept_text_column_returns_error() {
        // "ville_Paris" est une colonne texte non apprise qui reste dans le dataset
        let ds = Dataset::with_text_columns(
            headers(&["a"]),
            vec![vec![1.0], vec![2.0]],
            vec![
                text("ville", &["Paris", "Lyon"]),
                text("ville_Paris", &["x", "y"]),
            ],
        )
        .unwrap();
        let encoder = fitted(&[ds.text_column("ville").unwrap().clone()]);

        let result = encoder.transform_dataset(&ds);

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "ville_Paris"
        ));
    }

    #[test]
    fn transform_dataset_names_colliding_between_columns_returns_error() {
        // "a" + "b_c" et "a_b" + "c" donnent tous les deux "a_b_c"
        // (deux catégories par colonne : une colonne constante serait ignorée)
        let ds = Dataset::with_text_columns(
            headers(&["x"]),
            vec![vec![1.0], vec![2.0]],
            vec![text("a", &["b_c", "z"]), text("a_b", &["c", "z"])],
        )
        .unwrap();
        let encoder = fitted(ds.text_columns());

        let result = encoder.transform_dataset(&ds);

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "a_b_c"
        ));
    }

    #[test]
    fn transform_dataset_does_not_modify_input() {
        let ds = dataset();
        let encoder = fitted(ds.text_columns());

        encoder.transform_dataset(&ds).unwrap();

        assert_eq!(ds.headers(), &["surface", "prix"]);
        assert_eq!(ds.text_columns().len(), 2);
    }

    // ---------- colonnes constantes ----------

    #[test]
    fn fit_constant_column_produces_no_output_column() {
        let encoder = fitted(&[villes(), text("pays", &["France", "France", "France", "France"])]);

        assert_eq!(
            encoder.feature_names().unwrap(),
            vec!["ville_Lyon", "ville_Nice", "ville_Paris"]
        );
        assert_eq!(encoder.skipped_columns(), vec!["pays"]);
    }

    #[test]
    fn fit_single_value_with_missing_cells_is_skipped() {
        let encoder = fitted(&[villes(), text("pays", &["France", "", "France", MISSING_TEXT])]);

        assert_eq!(encoder.skipped_columns(), vec!["pays"]);
        assert_eq!(encoder.feature_names().unwrap().len(), 3);
    }

    #[test]
    fn skipped_columns_empty_when_nothing_is_constant() {
        let encoder = fitted(&[villes()]);

        assert!(encoder.skipped_columns().is_empty());
    }

    #[test]
    fn skipped_columns_before_fit_is_empty() {
        assert!(OneHotEncoder::new().skipped_columns().is_empty());
    }

    #[test]
    fn transform_constant_column_gives_no_values() {
        let pays = text("pays", &["France", "France", "France", "France"]);
        let encoder = fitted(&[villes(), pays.clone()]);

        let encoded = encoder.transform(&[villes(), pays]).unwrap();

        assert_eq!(encoded.len(), 4);
        assert!(encoded.iter().all(|r| r.len() == 3));
        assert_eq!(encoded[0], vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn transform_still_requires_the_skipped_column() {
        let encoder = fitted(&[villes(), text("pays", &["France", "France", "France", "France"])]);

        let result = encoder.transform(&[villes()]);

        assert!(matches!(
            result,
            Err(ForgeError::UnknowColumn { ref name, .. }) if name == "pays"
        ));
    }

    #[test]
    fn all_columns_constant_gives_empty_feature_names() {
        let encoder = fitted(&[text("pays", &["France", "France"])]);

        assert_eq!(encoder.feature_names().unwrap(), Vec::<String>::new());
        assert_eq!(encoder.skipped_columns(), vec!["pays"]);
        // transform : des lignes vides, une par ligne d'entrée
        let encoded = encoder.transform(&[text("pays", &["France", "Italie"])]).unwrap();
        assert_eq!(encoded, vec![Vec::<f32>::new(), Vec::new()]);
    }

    #[test]
    fn transform_dataset_removes_constant_column_on_train_and_test() {
        let train = Dataset::with_text_columns(
            headers(&["surface", "prix"]),
            vec![vec![50.0, 300.0], vec![80.0, 250.0], vec![30.0, 200.0]],
            vec![
                text("ville", &["Paris", "Lyon", "Paris"]),
                text("pays", &["France", "France", "France"]),
            ],
        )
        .unwrap();
        // au test, "pays" a une autre valeur : toujours retirée, même largeur
        let test = Dataset::with_text_columns(
            headers(&["surface", "prix"]),
            vec![vec![60.0, 100.0]],
            vec![text("ville", &["Lyon"]), text("pays", &["Italie"])],
        )
        .unwrap();
        let encoder = fitted(train.text_columns());

        let train_out = encoder.transform_dataset(&train).unwrap();
        let test_out = encoder.transform_dataset(&test).unwrap();

        assert_eq!(train_out.headers(), &["surface", "prix", "ville_Lyon", "ville_Paris"]);
        assert!(train_out.text_columns().is_empty());
        assert!(train_out.text_column("pays").is_err());
        assert_eq!(test_out.headers(), train_out.headers());
        assert!(test_out.text_columns().is_empty());
        assert_eq!(test_out.rows(), &[vec![60.0, 100.0, 1.0, 0.0]]);
    }

    #[test]
    fn transform_dataset_all_constant_keeps_numeric_columns_only() {
        let ds = Dataset::with_text_columns(
            headers(&["surface"]),
            vec![vec![50.0], vec![80.0]],
            vec![text("pays", &["France", "France"])],
        )
        .unwrap();
        let encoder = fitted(ds.text_columns());

        let out = encoder.transform_dataset(&ds).unwrap();

        assert_eq!(out.headers(), &["surface"]);
        assert_eq!(out.rows(), &[vec![50.0], vec![80.0]]);
        assert!(out.text_columns().is_empty());
    }

    #[test]
    fn transform_dataset_all_constant_without_numeric_returns_error() {
        let ds = Dataset::with_text_columns(
            vec![],
            vec![vec![], vec![]],
            vec![text("pays", &["France", "France"])],
        )
        .unwrap();
        let encoder = fitted(ds.text_columns());

        let result = encoder.transform_dataset(&ds);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    // ---------- nombre maximum de catégories ----------

    // colonne "id" avec n valeurs différentes : id0, id1, ...
    fn ids(n: usize) -> TextColumn {
        TextColumn::new("id".to_string(), (0..n).map(|i| format!("id{i}")).collect())
    }

    #[test]
    fn constructors_set_max_categories() {
        assert_eq!(OneHotEncoder::new().max_categories(), DEFAULT_MAX_CATEGORIES);
        assert_eq!(OneHotEncoder::default().max_categories(), DEFAULT_MAX_CATEGORIES);
        assert_eq!(OneHotEncoder::with_max_categories(3).max_categories(), 3);
    }

    #[test]
    fn fit_exactly_max_categories_is_accepted() {
        let mut encoder = OneHotEncoder::with_max_categories(3);

        encoder.fit(&[ids(3)]).unwrap();

        assert_eq!(encoder.feature_names().unwrap().len(), 3);
    }

    #[test]
    fn fit_one_more_than_max_returns_too_many_categories() {
        let mut encoder = OneHotEncoder::with_max_categories(3);

        let result = encoder.fit(&[villes(), ids(4)]);

        assert!(matches!(
            result,
            Err(ForgeError::TooManyCategories { ref column, count: 4, max: 3, .. }) if column == "id"
        ));
    }

    #[test]
    fn fit_default_limit_accepts_50_and_refuses_51() {
        let mut encoder = OneHotEncoder::new();
        encoder.fit(&[ids(50)]).unwrap();
        assert_eq!(encoder.feature_names().unwrap().len(), 50);

        let result = OneHotEncoder::default().fit(&[ids(51)]);
        assert!(matches!(
            result,
            Err(ForgeError::TooManyCategories { count: 51, max: 50, .. })
        ));
    }

    #[test]
    fn fit_limit_ignores_missing_and_duplicate_values() {
        // 3 catégories distinctes, beaucoup de lignes et des cases vides
        let mut encoder = OneHotEncoder::with_max_categories(3);

        encoder
            .fit(&[text("ville", &["Paris", "", "Lyon", "Paris", "Nice", "", "Lyon"])])
            .unwrap();

        assert_eq!(encoder.feature_names().unwrap().len(), 3);
    }

    #[test]
    fn failed_fit_too_many_categories_keeps_previous_learning() {
        let mut encoder = OneHotEncoder::with_max_categories(3);
        encoder.fit(&[villes()]).unwrap();

        assert!(encoder.fit(&[ids(10)]).is_err());

        assert_eq!(
            encoder.feature_names().unwrap(),
            vec!["ville_Lyon", "ville_Nice", "ville_Paris"]
        );
    }

    #[test]
    fn fit_all_missing_is_checked_before_the_limit() {
        // colonne vide : EmptyData, même avec une limite à 0
        let mut encoder = OneHotEncoder::with_max_categories(0);

        let result = encoder.fit(&[text("ville", &["", ""])]);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn too_many_categories_display_names_the_column() {
        let e = ForgeError::TooManyCategories {
            context: "OneHotEncoder::fit",
            column: "id".to_string(),
            count: 51,
            max: 50,
        };

        let msg = e.to_string();
        assert!(msg.contains("id") && msg.contains("51") && msg.contains("50"), "{msg}");
    }

    // ---------- distinct_categories / produces_columns ----------

    #[test]
    fn distinct_categories_ignores_missing_and_duplicates_and_sorts() {
        let col = text("ville", &["Paris", MISSING_TEXT, "Lyon", "Paris", ""]);

        let cats: Vec<&str> = distinct_categories(&col).into_iter().collect();

        assert_eq!(cats, vec!["Lyon", "Paris"]);
    }

    #[test]
    fn distinct_categories_of_empty_or_blank_column_is_empty() {
        assert!(distinct_categories(&text("ville", &[])).is_empty());
        assert!(distinct_categories(&text("ville", &["", ""])).is_empty());
    }

    #[test]
    fn produces_columns_boundaries_with_default_max() {
        let encoder = OneHotEncoder::new();

        assert!(!encoder.produces_columns(&text("v", &["", ""])));
        assert!(!encoder.produces_columns(&text("v", &["a", "a", ""])));
        assert!(encoder.produces_columns(&text("v", &["a", "b", "a", ""])));
        assert!(encoder.produces_columns(&ids(DEFAULT_MAX_CATEGORIES)));
        assert!(!encoder.produces_columns(&ids(DEFAULT_MAX_CATEGORIES + 1)));
    }

    #[test]
    fn produces_columns_follows_custom_max() {
        let encoder = OneHotEncoder::with_max_categories(3);

        assert!(encoder.produces_columns(&ids(2)));
        assert!(encoder.produces_columns(&ids(3)));
        assert!(!encoder.produces_columns(&ids(4)));
        // doublons et cases vides ne comptent pas dans la limite
        assert!(encoder.produces_columns(&text("v", &["a", "b", "c", "a", "", "c"])));
    }

    #[test]
    fn produces_columns_agrees_with_fit() {
        // ce que prévoit produces_columns = ce que fit produit vraiment
        for col in [
            text("v", &["a", ""]),
            text("v", &["a", "b"]),
            ids(3),
            ids(4),
        ] {
            let mut encoder = OneHotEncoder::with_max_categories(3);
            let predicted = encoder.produces_columns(&col);
            let produced = match encoder.fit(std::slice::from_ref(&col)) {
                Ok(()) => !encoder.feature_names().unwrap().is_empty(),
                Err(_) => false,
            };
            assert_eq!(predicted, produced, "{:?}", col.values());
        }
    }

    // ---------- transform_dataset : noms déjà pris par une colonne apprise ----------

    #[test]
    fn transform_dataset_name_of_learned_text_column_can_be_reused() {
        // ville -> ville_a, ville_b ; ville_a (apprise, donc retirée) -> ville_a_x, ville_a_y
        let ds = Dataset::with_text_columns(
            headers(&["n"]),
            vec![vec![1.0], vec![2.0]],
            vec![text("ville", &["a", "b"]), text("ville_a", &["x", "y"])],
        )
        .unwrap();
        let encoder = fitted(ds.text_columns());

        let out = encoder.transform_dataset(&ds).unwrap();

        assert_eq!(
            out.headers(),
            &["n", "ville_a", "ville_b", "ville_a_x", "ville_a_y"]
        );
        assert_eq!(
            out.rows(),
            &[vec![1.0, 1.0, 0.0, 1.0, 0.0], vec![2.0, 0.0, 1.0, 0.0, 1.0]]
        );
        assert!(out.text_columns().is_empty());
    }

    #[test]
    fn transform_dataset_name_of_learned_constant_column_can_be_reused() {
        // ville_a est apprise mais constante : retirée sans colonne, son nom est libre
        let ds = Dataset::with_text_columns(
            headers(&["n"]),
            vec![vec![1.0], vec![2.0]],
            vec![text("ville", &["a", "b"]), text("ville_a", &["x", "x"])],
        )
        .unwrap();
        let encoder = fitted(ds.text_columns());

        let out = encoder.transform_dataset(&ds).unwrap();

        assert_eq!(out.headers(), &["n", "ville_a", "ville_b"]);
        assert!(out.text_columns().is_empty());
    }

    #[test]
    fn transform_dataset_generated_names_still_collide_between_learned_columns() {
        // ville = "a_x" et ville_a = "x" donnent tous les deux "ville_a_x"
        let ds = Dataset::with_text_columns(
            headers(&["n"]),
            vec![vec![1.0], vec![2.0]],
            vec![text("ville", &["a_x", "b"]), text("ville_a", &["x", "y"])],
        )
        .unwrap();
        let encoder = fitted(ds.text_columns());

        let result = encoder.transform_dataset(&ds);

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "ville_a_x"
        ));
    }

    #[test]
    fn transform_dataset_name_of_unlearned_text_column_still_errors() {
        // ville_a reste en texte (non apprise) : ville_a produit par ville la percute
        let ds = Dataset::with_text_columns(
            headers(&["n"]),
            vec![vec![1.0], vec![2.0]],
            vec![text("ville", &["a", "b"]), text("ville_a", &["x", "y"])],
        )
        .unwrap();
        let encoder = fitted(&[ds.text_column("ville").unwrap().clone()]);

        let result = encoder.transform_dataset(&ds);

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "ville_a"
        ));
    }
}
