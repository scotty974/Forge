use crate::error::error::ForgeError;

pub struct Dataset {
    headers: Vec<String>,
    rows: Vec<Vec<f32>>,
}

impl Dataset {
    pub fn new(headers: Vec<String>, rows: Vec<Vec<f32>>) -> Result<Dataset, ForgeError> {
        if headers.is_empty() {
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

        Ok(Dataset { headers, rows })
    }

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
        let target_index = self.column_index(target)?;

        let mut x = Vec::new();
        let mut y = Vec::new();

        for row in &self.rows {
            let mut x_row = Vec::with_capacity(indices.len());
            for &i in &indices {
                x_row.push(row[i]);
            }
            x.push(x_row);
            y.push(row[target_index]);
        }

        Ok((x, y))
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
}
