use crate::{error::error::ForgeError, preprocessing::label::{LabelEncoder, mixed_labels}};

// Valeur d'une cellule texte vide dans le CSV (donnée manquante)
pub const MISSING_TEXT: &str = "";

#[derive(Debug, Clone)]
pub struct Dataset {
    // colonnes numériques : un nom par case de chaque ligne
    headers: Vec<String>,
    rows: Vec<Vec<f32>>,
    // colonnes non numériques, une valeur par ligne de `rows`
    text_columns: Vec<TextColumn>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextColumn {
    name: String,
    values: Vec<String>,
}

impl TextColumn {
    pub fn new(name: String, values: Vec<String>) -> TextColumn {
        TextColumn { name, values }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn values(&self) -> &[String] {
        &self.values
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl Dataset {
    // Dataset purement numérique
    pub fn new(headers: Vec<String>, rows: Vec<Vec<f32>>) -> Result<Dataset, ForgeError> {
        Dataset::with_text_columns(headers, rows, Vec::new())
    }

    // Dataset avec des colonnes texte en plus des colonnes numériques.
    // `rows` donne le nombre de lignes, même s'il n'y a aucune colonne numérique
    // (chaque ligne est alors un Vec vide).
    pub fn with_text_columns(
        headers: Vec<String>,
        rows: Vec<Vec<f32>>,
        text_columns: Vec<TextColumn>,
    ) -> Result<Dataset, ForgeError> {
        if headers.is_empty() && text_columns.is_empty() {
            return Err(ForgeError::EmptyData {
                context: "Dataset : headers is empty",
            });
        }

        if rows.is_empty() {
            return Err(ForgeError::EmptyData {
                context: "Dataset : rows is empty",
            });
        }

        for row in &rows {
            if row.len() != headers.len() {
                return Err(ForgeError::LengthMismatch {
                    context: "Dataset : row and header are not the same length",
                    left: row.len(),
                    right: headers.len(),
                });
            }
        }

        for (i, text) in text_columns.iter().enumerate() {
            if text.len() != rows.len() {
                return Err(ForgeError::LengthMismatch {
                    context: "Dataset : text column and rows are not the same length",
                    left: text.len(),
                    right: rows.len(),
                });
            }
            // un nom ne peut pas être à la fois texte et numérique, ni deux fois texte
            if headers.iter().any(|h| h == &text.name)
                || text_columns[..i].iter().any(|t| t.name == text.name)
            {
                return Err(ForgeError::DuplicateColumn {
                    context: "Dataset : text column name already used",
                    name: text.name.clone(),
                });
            }
        }

        Ok(Dataset {
            headers,
            rows,
            text_columns,
        })
    }

    pub fn text_columns(&self) -> &[TextColumn] {
        &self.text_columns
    }

    pub fn text_column(&self, name: &str) -> Result<&TextColumn, ForgeError> {
        self.text_columns
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| ForgeError::UnknowColumn {
                context: "Dataset::text_column : unknow text column",
                name: name.to_string(),
            })
    }

    // Position d'une colonne numérique (les colonnes texte n'y sont pas)
    pub fn column_index(&self, name: &str) -> Result<usize, ForgeError> {
        let column_index = self
            .headers
            .iter()
            .position(|item| item == name)
            .ok_or_else(|| ForgeError::UnknowColumn {
                context: "Dataset::column_index : unknow column",
                name: name.to_string(),
            });

        column_index
    }

    pub fn column(&self, name: &str) -> Result<Vec<f32>, ForgeError> {
        let mut data = Vec::new();
        let index = self.column_index(name)?;

        for row in &self.rows {
            data.push(row[index]);
        }
        Ok(data)
    }

    pub fn select_features(
        &self,
        features: &[&str],
        target: &str,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>), ForgeError> {
        let x = self.feature_rows(features, target)?;
        Ok((x, self.column(target)?))
    }

    // Les colonnes `features` de chaque ligne ; `target` ne doit pas en faire partie
    fn feature_rows(&self, features: &[&str], target: &str) -> Result<Vec<Vec<f32>>, ForgeError> {
        if features.is_empty() {
            return Err(ForgeError::EmptyData {
                context: "Dataset::select_features : features is empty",
            });
        }

        if features.contains(&target) {
            return Err(ForgeError::DuplicateColumn {
                context: "Dataset::select_features",
                name: target.to_string(),
            });
        }
        for (i, name) in features.iter().enumerate() {
            if features[..i].contains(name) {
                return Err(ForgeError::DuplicateColumn {
                    context: "Dataset::select_features",
                    name: name.to_string(),
                });
            }
        }
        let mut indices = Vec::new();

        for name in features {
            indices.push(self.column_index(name)?);
        }

        let mut x = Vec::new();

        for row in &self.rows {
            let mut x_row = Vec::with_capacity(indices.len());
            for &i in &indices {
                x_row.push(row[i]);
            }
            x.push(x_row);
        }

        Ok(x)
    }

    // Comme `select_features`, pour une classification : la cible peut aussi être une
    // colonne texte. Elle devient alors des numéros de classe, et le dernier élément donne
    // leurs noms (la classe i s'appelle `noms[i]`) ; il est vide pour une cible numérique.
    // `select_features`, lui, refuse une cible texte : ses numéros n'ont pas d'ordre, une
    // régression qui les apprendrait ne voudrait rien dire.
    // Les numéros sont appris sur CE fichier : pour évaluer un modèle sur un autre fichier,
    // voir `select_labels_with`.
    pub fn select_labels(
        &self,
        features: &[&str],
        target: &str,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>, Vec<String>), ForgeError> {
        let Ok(column) = self.text_column(target) else {
            let (x, y) = self.select_features(features, target)?;
            return Ok((x, y, Vec::new()));
        };
        let x = self.feature_rows(features, target)?;
        let mut encoder = LabelEncoder::new();
        let y = encoder.fit_transform(column)?;
        Ok((x, y, encoder.names().to_vec()))
    }

    // Comme `split_target`, pour une classification (voir `select_labels`)
    pub fn split_labels(&self, target: &str) -> Result<(Vec<Vec<f32>>, Vec<f32>, Vec<String>), ForgeError> {
        self.select_labels(&self.features_without(target)?, target)
    }

    // Comme `select_labels`, pour un second fichier (lignes de test) : `class_names` sont les
    // noms rendus par `select_labels` à l'entraînement, ou `ModelFile::class_names`. Une
    // étiquette garde ainsi son numéro même si ce fichier n'a pas toutes les classes.
    // `class_names` vide : le modèle a appris une cible numérique, celle-ci doit l'être aussi.
    // Étiquette inconnue, ou mélange de noms et de nombres : `ClassLabel`, qui la nomme.
    pub fn select_labels_with(
        &self,
        features: &[&str],
        target: &str,
        class_names: &[String],
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>), ForgeError> {
        const CONTEXT: &str = "Dataset::select_labels_with";
        let x = self.feature_rows(features, target)?;
        let y = match self.text_column(target) {
            Ok(column) if class_names.is_empty() => {
                // l'étiquette à nommer est celle qui n'est pas un nombre, pas la première ligne
                let text = |v: &&String| !v.trim().is_empty() && v.trim().parse::<f32>().is_err();
                let label = column.values().iter().find(text).or(column.values().first());
                return Err(mixed_labels(CONTEXT, class_names, label.map_or("", String::as_str)));
            }
            Ok(column) => LabelEncoder::from_names(class_names)?.transform_column(column)?,
            Err(_) => {
                let y = self.column(target)?;
                if !class_names.is_empty() && !y.is_empty() {
                    return Err(match y.iter().find(|v| !v.is_nan()) {
                        Some(label) => mixed_labels(CONTEXT, class_names, label),
                        // colonne entièrement vide : lue comme des nombres manquants
                        None => ForgeError::MissingLabel { context: CONTEXT, column: target.to_string(), row: 1 },
                    });
                }
                y
            }
        };
        Ok((x, y))
    }

    // Comme `split_labels`, pour un second fichier (voir `select_labels_with`). Ses colonnes
    // doivent être dans le même ordre qu'à l'entraînement.
    pub fn split_labels_with(&self, target: &str, class_names: &[String]) -> Result<(Vec<Vec<f32>>, Vec<f32>), ForgeError> {
        self.select_labels_with(&self.features_without(target)?, target, class_names)
    }

    // Toutes les colonnes numériques sauf `target`, qui doit exister (texte ou nombre)
    fn features_without(&self, target: &str) -> Result<Vec<&str>, ForgeError> {
        if self.text_column(target).is_err() {
            self.column_index(target)?;
        }
        Ok(self.headers.iter().map(String::as_str).filter(|h| *h != target).collect())
    }

    pub fn split_target(&self, target: &str) -> Result<(Vec<Vec<f32>>, Vec<f32>), ForgeError> {
        self.column_index(target)?;
        let mut features: Vec<&str> = Vec::new();

        for h in &self.headers {
            if h != target {
                features.push(h.as_str());
            }
        }

        self.select_features(&features, target)
    }

    pub fn n_row(&self) -> usize {
        self.rows.len()
    }
    // nombre de colonnes numériques
    pub fn n_cols(&self) -> usize {
        self.headers.len()
    }

    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    pub fn rows(&self) -> &[Vec<f32>] {
        &self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    // a, b, y sur 3 lignes
    fn sample() -> Dataset {
        Dataset::new(
            headers(&["a", "b", "y"]),
            vec![
                vec![1.0, 10.0, 100.0],
                vec![2.0, 20.0, 200.0],
                vec![3.0, 30.0, 300.0],
            ],
        )
        .unwrap()
    }

    // ---------- cible texte, second fichier ----------

    #[test]
    fn without_names_the_error_gives_the_label_that_is_not_a_number() {
        use crate::input_treat::loader::parse_csv;
        let ds = parse_csv("x,note\n1,3\n2,5\n3,abc\n").unwrap();
        let e = ds.split_labels_with("note", &[]).unwrap_err().to_string();
        assert!(e.contains("« abc »"), "{e}");
    }

    #[test]
    fn a_blank_label_column_is_missing_even_when_it_was_read_as_numbers() {
        use crate::input_treat::loader::parse_csv;
        let ds = parse_csv("x,espece\n1,\n2,\n").unwrap();
        let names = ["lys".to_string(), "rose".to_string()];
        let r = ds.split_labels_with("espece", &names);
        assert!(matches!(r, Err(ForgeError::MissingLabel { ref column, row: 1, .. }) if column == "espece"), "{r:?}");
        // un vrai nombre reste un mélange de noms et de nombres
        let ds = parse_csv("x,espece\n1,7\n2,\n").unwrap();
        let e = ds.split_labels_with("espece", &names).unwrap_err().to_string();
        assert!(e.contains("label 7"), "{e}");
    }

    #[test]
    fn a_second_file_is_numbered_like_the_first() {
        use crate::{
            classification::knn::KNearestNeighbors, input_treat::loader::parse_csv,
            model::{evaluate::{EvaluationReport, evaluate_with_names}, model::Model, persist::ModelFile},
        };
        let train = parse_csv("x,espece\n0,lys\n10,rose\n20,tulipe\n").unwrap();
        // sans « lys » : appris sur ce seul fichier, rose vaudrait 0
        let test = parse_csv("x,espece\n10.5,rose\n20.5,tulipe\n").unwrap();
        let (x, y, names) = train.split_labels("espece").unwrap();
        let mut m = KNearestNeighbors::new(1);
        m.fit(&x, &y).unwrap();
        // les noms viennent de `split_labels`, ou du fichier du modèle relu
        let file = ModelFile::new(&m, vec!["x".into()]).unwrap().with_class_names(&names).to_json().unwrap();
        for names in [names, ModelFile::from_json(&file).unwrap().class_names] {
            let (x, y) = test.split_labels_with("espece", &names).unwrap();
            let EvaluationReport::Classification { accuracy, .. } = evaluate_with_names(&m, &x, &y, &names).unwrap() else { panic!() };
            assert_eq!((accuracy, y), (1.0, vec![1.0, 2.0]));
            assert_eq!(test.select_labels_with(&["x"], "espece", &names).unwrap().1, [1.0, 2.0]);
            // une seule étiquette dans le fichier de test : permis
            let one = parse_csv("x,espece\n10.5,rose\n").unwrap();
            assert_eq!(one.split_labels_with("espece", &names).unwrap().1, [1.0]);
        }
    }

    #[test]
    fn a_second_csv_is_read_with_the_known_names() {
        use crate::input_treat::loader::parse_csv;
        let names = headers(&["lys", "rose", "tulipe"]);
        let y = |csv: &str| parse_csv(csv).unwrap().split_labels_with("e", &names).map(|(_, y)| y);
        // espaces, ordre, classes absentes, autre colonne texte avec des cases vides
        assert_eq!(y("x,v,e\n1,Paris,\" tulipe \"\n2,,  rose\n").unwrap(), [2.0, 1.0]);
        assert_eq!(y("x,e\n1,tulipe\n").unwrap(), [2.0]);
        // la casse compte
        let e = y("x,e\n1,lys\n2,Rose\n").unwrap_err();
        assert!(matches!(e, ForgeError::ClassLabel { .. }) && e.to_string().contains("« Rose »"), "{e}");
        assert!(matches!(y("x,e\n1,lys\n2,\n"), Err(ForgeError::MissingLabel { row: 2, .. })));
    }

    #[test]
    fn a_second_file_with_other_labels_is_an_error_that_names_one() {
        use crate::input_treat::loader::parse_csv;
        let names = ["lys", "rose"].map(String::from);
        let named = parse_csv("x,y\n1,rose\n2,iris\n").unwrap();
        let numeric = parse_csv("x,y\n1,4\n2,7\n").unwrap();
        for (ds, names, label) in [(&named, &names[..], "« iris »"), (&named, &[][..], "« rose »"), (&numeric, &names[..], "label 4")] {
            let r = ds.split_labels_with("y", names);
            assert!(matches!(r, Err(ref e @ ForgeError::ClassLabel { .. }) if e.to_string().contains(label)), "{r:?}");
        }
        // cible numérique des deux côtés : les nombres restent tels quels
        assert_eq!(numeric.split_labels_with("y", &[]).unwrap().1, [4.0, 7.0]);
        assert!(matches!(named.split_labels_with("absente", &names), Err(ForgeError::UnknowColumn { .. })));
        assert!(matches!(named.select_labels_with(&["y"], "y", &names), Err(ForgeError::DuplicateColumn { .. })));
    }

    // ---------- new ----------

    #[test]
    fn new_valid_dataset() {
        let ds = sample();

        assert_eq!(ds.headers.len(), 3);
        assert_eq!(ds.rows.len(), 3);
    }

    #[test]
    fn new_empty_headers_returns_error() {
        let result = Dataset::new(vec![], vec![vec![1.0]]);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn new_empty_rows_returns_error() {
        let result = Dataset::new(headers(&["a"]), vec![]);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn new_row_too_short_returns_error() {
        let result = Dataset::new(
            headers(&["a", "b", "y"]),
            vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0]],
        );

        assert!(matches!(
            result,
            Err(ForgeError::LengthMismatch {
                left: 2,
                right: 3,
                ..
            })
        ));
    }

    #[test]
    fn new_row_too_long_returns_error() {
        let result = Dataset::new(headers(&["a", "y"]), vec![vec![1.0, 2.0, 3.0]]);

        assert!(matches!(
            result,
            Err(ForgeError::LengthMismatch {
                left: 3,
                right: 2,
                ..
            })
        ));
    }

    // ---------- column_index ----------

    #[test]
    fn column_index_finds_each_position() {
        let ds = sample();

        assert_eq!(ds.column_index("a").unwrap(), 0);
        assert_eq!(ds.column_index("b").unwrap(), 1);
        assert_eq!(ds.column_index("y").unwrap(), 2);
    }

    #[test]
    fn column_index_unknown_returns_error_with_name() {
        let ds = sample();

        let result = ds.column_index("z");

        assert!(matches!(
            result,
            Err(ForgeError::UnknowColumn { ref name, .. }) if name == "z"
        ));
    }

    #[test]
    fn column_index_is_case_sensitive() {
        let ds = sample();

        let result = ds.column_index("A");

        assert!(matches!(result, Err(ForgeError::UnknowColumn { .. })));
    }

    // ---------- column ----------

    #[test]
    fn column_returns_values_in_row_order() {
        let ds = sample();

        assert_eq!(ds.column("b").unwrap(), vec![10.0, 20.0, 30.0]);
        assert_eq!(ds.column("y").unwrap(), vec![100.0, 200.0, 300.0]);
    }

    #[test]
    fn column_unknown_returns_error() {
        let ds = sample();

        let result = ds.column("z");

        assert!(matches!(result, Err(ForgeError::UnknowColumn { .. })));
    }

    // ---------- select_features ----------

    #[test]
    fn select_features_returns_x_and_y() {
        let ds = sample();

        let (x, y) = ds.select_features(&["a", "b"], "y").unwrap();

        assert_eq!(x, vec![vec![1.0, 10.0], vec![2.0, 20.0], vec![3.0, 30.0]]);
        assert_eq!(y, vec![100.0, 200.0, 300.0]);
    }

    #[test]
    fn select_features_has_one_x_row_per_dataset_row() {
        let ds = sample();

        let (x, y) = ds.select_features(&["a", "b"], "y").unwrap();

        assert_eq!(x.len(), 3);
        assert_eq!(y.len(), 3);
        assert!(x.iter().all(|row| row.len() == 2));
    }

    #[test]
    fn select_features_respects_requested_order() {
        let ds = sample();

        let (x, _) = ds.select_features(&["b", "a"], "y").unwrap();

        assert_eq!(x[0], vec![10.0, 1.0]);
    }

    #[test]
    fn select_features_can_take_a_subset() {
        let ds = sample();

        let (x, _) = ds.select_features(&["b"], "y").unwrap();

        assert_eq!(x, vec![vec![10.0], vec![20.0], vec![30.0]]);
    }

    #[test]
    fn select_features_target_can_be_any_column() {
        let ds = sample();

        let (x, y) = ds.select_features(&["a", "y"], "b").unwrap();

        assert_eq!(x[0], vec![1.0, 100.0]);
        assert_eq!(y, vec![10.0, 20.0, 30.0]);
    }

    #[test]
    fn select_features_empty_features_returns_error() {
        let ds = sample();

        let result = ds.select_features(&[], "y");

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn select_features_target_in_features_returns_error() {
        let ds = sample();

        let result = ds.select_features(&["a", "y"], "y");

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "y"
        ));
    }

    #[test]
    fn select_features_duplicate_feature_returns_error() {
        let ds = sample();

        let result = ds.select_features(&["a", "b", "a"], "y");

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "a"
        ));
    }

    #[test]
    fn select_features_unknown_feature_returns_error() {
        let ds = sample();

        let result = ds.select_features(&["a", "z"], "y");

        assert!(matches!(
            result,
            Err(ForgeError::UnknowColumn { ref name, .. }) if name == "z"
        ));
    }

    #[test]
    fn select_features_unknown_target_returns_error() {
        let ds = sample();

        let result = ds.select_features(&["a"], "z");

        assert!(matches!(
            result,
            Err(ForgeError::UnknowColumn { ref name, .. }) if name == "z"
        ));
    }

    // ---------- split_target ----------

    #[test]
    fn split_target_uses_all_other_columns() {
        let ds = sample();

        let (x, y) = ds.split_target("y").unwrap();

        assert_eq!(x, vec![vec![1.0, 10.0], vec![2.0, 20.0], vec![3.0, 30.0]]);
        assert_eq!(y, vec![100.0, 200.0, 300.0]);
    }

    #[test]
    fn split_target_works_when_target_is_first() {
        let ds = sample();

        let (x, y) = ds.split_target("a").unwrap();

        assert_eq!(
            x,
            vec![vec![10.0, 100.0], vec![20.0, 200.0], vec![30.0, 300.0]]
        );
        assert_eq!(y, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn split_target_works_when_target_is_in_the_middle() {
        let ds = sample();

        let (x, y) = ds.split_target("b").unwrap();

        assert_eq!(x[0], vec![1.0, 100.0]);
        assert_eq!(y, vec![10.0, 20.0, 30.0]);
    }

    #[test]
    fn split_target_unknown_target_returns_error() {
        let ds = sample();

        let result = ds.split_target("z");

        assert!(matches!(
            result,
            Err(ForgeError::UnknowColumn { ref name, .. }) if name == "z"
        ));
    }

    #[test]
    fn split_target_single_column_returns_error() {
        let ds = Dataset::new(headers(&["y"]), vec![vec![1.0], vec![2.0]]).unwrap();

        let result = ds.split_target("y");

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    // ---------- accesseurs ----------

    #[test]
    fn accessors_return_dimensions_and_content() {
        let ds = sample();

        assert_eq!(ds.n_row(), 3);
        assert_eq!(ds.n_cols(), 3);
        assert_eq!(ds.headers(), &["a", "b", "y"]);
        assert_eq!(ds.rows()[1], vec![2.0, 20.0, 200.0]);
    }

    // ---------- with_text_columns ----------

    fn text(name: &str, values: &[&str]) -> TextColumn {
        TextColumn::new(name.to_string(), values.iter().map(|v| v.to_string()).collect())
    }

    #[test]
    fn with_text_columns_valid_dataset() {
        let ds = Dataset::with_text_columns(
            headers(&["a", "y"]),
            vec![vec![1.0, 10.0], vec![2.0, 20.0]],
            vec![text("ville", &["Paris", "Lyon"])],
        )
        .unwrap();

        assert_eq!(ds.n_row(), 2);
        assert_eq!(ds.n_cols(), 2);
        assert_eq!(ds.text_columns().len(), 1);
        assert_eq!(ds.text_columns()[0].name(), "ville");
        assert_eq!(ds.text_columns()[0].values(), &["Paris", "Lyon"]);
    }

    #[test]
    fn new_has_no_text_columns() {
        let ds = sample();

        assert!(ds.text_columns().is_empty());
    }

    #[test]
    fn with_text_columns_text_too_short_returns_error() {
        let result = Dataset::with_text_columns(
            headers(&["a"]),
            vec![vec![1.0], vec![2.0], vec![3.0]],
            vec![text("ville", &["Paris", "Lyon"])],
        );

        assert!(matches!(
            result,
            Err(ForgeError::LengthMismatch {
                left: 2,
                right: 3,
                ..
            })
        ));
    }

    #[test]
    fn with_text_columns_text_too_long_returns_error() {
        let result = Dataset::with_text_columns(
            headers(&["a"]),
            vec![vec![1.0]],
            vec![text("ville", &["Paris", "Lyon"])],
        );

        assert!(matches!(
            result,
            Err(ForgeError::LengthMismatch {
                left: 2,
                right: 1,
                ..
            })
        ));
    }

    #[test]
    fn with_text_columns_text_name_used_by_numeric_returns_error() {
        let result = Dataset::with_text_columns(
            headers(&["a", "ville"]),
            vec![vec![1.0, 2.0]],
            vec![text("ville", &["Paris"])],
        );

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "ville"
        ));
    }

    #[test]
    fn with_text_columns_two_text_columns_same_name_returns_error() {
        let result = Dataset::with_text_columns(
            headers(&["a"]),
            vec![vec![1.0]],
            vec![text("ville", &["Paris"]), text("ville", &["Lyon"])],
        );

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "ville"
        ));
    }

    #[test]
    fn with_text_columns_without_numeric_columns() {
        // aucune colonne numérique : chaque ligne est un Vec vide
        let ds = Dataset::with_text_columns(
            vec![],
            vec![vec![], vec![], vec![]],
            vec![text("ville", &["Paris", "Lyon", "Paris"])],
        )
        .unwrap();

        assert_eq!(ds.n_row(), 3);
        assert_eq!(ds.n_cols(), 0);
        assert_eq!(ds.text_column("ville").unwrap().len(), 3);
    }

    #[test]
    fn with_text_columns_no_column_at_all_returns_error() {
        let result = Dataset::with_text_columns(vec![], vec![vec![]], vec![]);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn with_text_columns_numeric_row_mismatch_still_checked() {
        let result = Dataset::with_text_columns(
            headers(&["a", "b"]),
            vec![vec![1.0]],
            vec![text("ville", &["Paris"])],
        );

        assert!(matches!(
            result,
            Err(ForgeError::LengthMismatch {
                left: 1,
                right: 2,
                ..
            })
        ));
    }

    // ---------- cible texte ----------

    #[test]
    fn a_text_target_becomes_class_numbers_with_their_names() {
        let ds = Dataset::with_text_columns(
            headers(&["a", "b"]),
            vec![vec![1.0, 5.0], vec![2.0, 6.0], vec![3.0, 7.0]],
            vec![text("espece", &["rose", "lys", "rose"]), text("ville", &["Paris", "", "Lyon"])],
        )
        .unwrap();
        let (x, y, names) = ds.split_labels("espece").unwrap();
        assert_eq!(x, [[1.0, 5.0], [2.0, 6.0], [3.0, 7.0]]);
        assert_eq!((y, names), (vec![1.0, 0.0, 1.0], vec!["lys".to_string(), "rose".to_string()]));
        assert_eq!(ds.select_labels(&["b"], "espece").unwrap().0, [[5.0], [6.0], [7.0]]);
        // cible numérique : comme split_target
        let (x, y) = ds.split_target("a").unwrap();
        assert_eq!(ds.split_labels("a").unwrap(), (x, y, vec![]));

        assert!(matches!(ds.split_labels("ville"), Err(ForgeError::MissingLabel { row: 2, .. })));
        assert!(matches!(ds.split_labels("absente"), Err(ForgeError::UnknowColumn { .. })));
        // une régression ne doit pas apprendre des numéros de classe
        assert!(matches!(ds.split_target("espece"), Err(ForgeError::UnknowColumn { .. })));
    }

    // ---------- text_column ----------

    #[test]
    fn text_column_finds_by_name() {
        let ds = Dataset::with_text_columns(
            headers(&["a"]),
            vec![vec![1.0], vec![2.0]],
            vec![text("ville", &["Paris", "Lyon"]), text("couleur", &["bleu", ""])],
        )
        .unwrap();

        let couleur = ds.text_column("couleur").unwrap();

        assert_eq!(couleur.name(), "couleur");
        assert_eq!(couleur.values(), &["bleu", MISSING_TEXT]);
        assert!(!couleur.is_empty());
    }

    #[test]
    fn text_column_unknown_returns_error_with_name() {
        let ds = sample();

        let result = ds.text_column("ville");

        assert!(matches!(
            result,
            Err(ForgeError::UnknowColumn { ref name, .. }) if name == "ville"
        ));
    }

    #[test]
    fn text_column_is_not_a_numeric_column() {
        let ds = Dataset::with_text_columns(
            headers(&["a"]),
            vec![vec![1.0]],
            vec![text("ville", &["Paris"])],
        )
        .unwrap();

        assert!(matches!(ds.column_index("ville"), Err(ForgeError::UnknowColumn { .. })));
        assert!(matches!(ds.text_column("a"), Err(ForgeError::UnknowColumn { .. })));
    }

    #[test]
    fn text_column_empty_values_is_empty() {
        let col = text("ville", &[]);

        assert!(col.is_empty());
        assert_eq!(col.len(), 0);
    }
}
