use crate::{
    error::error::ForgeError,
    utils::calcul_linear::{get_mean, median},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImputerStrategy {
    Mean,
    Median,
}

pub struct Imputer {
    strategy: ImputerStrategy,
    fill_value: Vec<f32>,
}

impl Imputer {
    pub fn new(strategy: ImputerStrategy) -> Self {
        Imputer {
            strategy: strategy,
            fill_value: Vec::new(),
        }
    }

    /// Valeur de remplacement de chaque colonne. Vide avant `fit`.
    pub fn fill_values(&self) -> &[f32] {
        &self.fill_value
    }

    /// Une étape déjà apprise (la stratégie ne sert qu'à `fit`).
    pub(crate) fn from_parts(fill_value: Vec<f32>) -> Self {
        Imputer { strategy: ImputerStrategy::Mean, fill_value }
    }

    pub fn fit(&mut self, data: &[Vec<f32>]) -> Result<(), ForgeError> {
        if data.is_empty() {
            return Err(ForgeError::EmptyData {
                context: "Imputer::fit",
            });
        }

        let n_features = data[0].len();

        for row in data {
            if row.len() != n_features {
                return Err(ForgeError::LengthMismatch {
                    context: "Imputer::fit",
                    left: row.len(),
                    right: n_features,
                });
            }
        }

        self.fill_value.clear();

        for j in 0..n_features {
            let mut col: Vec<f32> = data
                .iter()
                .map(|row| row[j]) // prend la case j de chaque ligne
                .filter(|v| !v.is_nan())
                .collect();

            if col.is_empty() {
                return Err(ForgeError::EmptyData {
                    context: "Imputer::fit",
                });
            }

            let value = match self.strategy {
                ImputerStrategy::Mean => get_mean(&col)?,
                ImputerStrategy::Median => median(&mut col)?,
            };
            self.fill_value.push(value);
        }
        Ok(())
    }

    pub fn transform(&self, data: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        if self.fill_value.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        let mut result = Vec::with_capacity(data.len());
        for row in data {
            if row.len() != self.fill_value.len() {
                return Err(ForgeError::LengthMismatch {
                    context: "Imputer::transform",
                    left: row.len(),
                    right: self.fill_value.len(),
                });
            }

            let mut new_row = Vec::with_capacity(row.len());
            for j in 0..row.len() {
                if row[j].is_nan(){
                    new_row.push(self.fill_value[j]);
                }else{
                    new_row.push(row[j]);
                }
            }
            result.push(new_row);
        }
        Ok(result)
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f32 = f32::NAN;

    // Colonne 0 : 1, NaN, 3, 10 -> moyenne 14/3, médiane 3
    // Colonne 1 : 2, 4, NaN, 6  -> moyenne 4,    médiane 4
    fn data_with_holes() -> Vec<Vec<f32>> {
        vec![
            vec![1.0, 2.0],
            vec![NAN, 4.0],
            vec![3.0, NAN],
            vec![10.0, 6.0],
        ]
    }

    // ---------- fit ----------

    #[test]
    fn fit_mean_ignores_missing_values() {
        let mut imp = Imputer::new(ImputerStrategy::Mean);
        imp.fit(&data_with_holes()).unwrap();

        let out = imp.transform(&[vec![NAN, NAN]]).unwrap();

        assert!((out[0][0] - 14.0 / 3.0).abs() < 1e-5);
        assert!((out[0][1] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn fit_median_ignores_missing_values() {
        let mut imp = Imputer::new(ImputerStrategy::Median);
        imp.fit(&data_with_holes()).unwrap();

        let out = imp.transform(&[vec![NAN, NAN]]).unwrap();

        assert_eq!(out[0], vec![3.0, 4.0]);
    }

    #[test]
    fn fit_empty_data_returns_error() {
        let mut imp = Imputer::new(ImputerStrategy::Mean);
        let data: Vec<Vec<f32>> = vec![];

        assert!(matches!(imp.fit(&data), Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn fit_rows_of_different_length_returns_error() {
        let mut imp = Imputer::new(ImputerStrategy::Mean);
        let data = vec![vec![1.0, 2.0], vec![3.0]];

        assert!(matches!(
            imp.fit(&data),
            Err(ForgeError::LengthMismatch { left: 1, right: 2, .. })
        ));
    }

    #[test]
    fn fit_column_with_only_missing_values_returns_error() {
        let mut imp = Imputer::new(ImputerStrategy::Median);
        let data = vec![vec![1.0, NAN], vec![2.0, NAN]];

        assert!(matches!(imp.fit(&data), Err(ForgeError::EmptyData { .. })));
    }

    // ---------- transform ----------

    #[test]
    fn transform_fills_only_the_missing_values() {
        let mut imp = Imputer::new(ImputerStrategy::Median);
        imp.fit(&data_with_holes()).unwrap();

        let out = imp.transform(&data_with_holes()).unwrap();

        assert_eq!(
            out,
            vec![
                vec![1.0, 2.0],
                vec![3.0, 4.0],
                vec![3.0, 4.0],
                vec![10.0, 6.0],
            ]
        );
        assert!(out.iter().flatten().all(|v| !v.is_nan()));
    }

    #[test]
    fn transform_uses_values_learned_on_train_not_on_test() {
        // Le test a une moyenne de 100 sur la colonne, mais on doit
        // remplir avec la moyenne du train (2), sinon fuite de données.
        let mut imp = Imputer::new(ImputerStrategy::Mean);
        imp.fit(&[vec![1.0], vec![3.0]]).unwrap();

        let test = vec![vec![100.0], vec![NAN]];
        let out = imp.transform(&test).unwrap();

        assert_eq!(out, vec![vec![100.0], vec![2.0]]);
    }

    #[test]
    fn transform_without_missing_values_changes_nothing() {
        let mut imp = Imputer::new(ImputerStrategy::Mean);
        let data = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        imp.fit(&data).unwrap();

        assert_eq!(imp.transform(&data).unwrap(), data);
    }

    #[test]
    fn transform_before_fit_returns_not_fitted() {
        let imp = Imputer::new(ImputerStrategy::Mean);

        assert!(matches!(
            imp.transform(&[vec![1.0]]),
            Err(ForgeError::NotFitted)
        ));
    }

    #[test]
    fn transform_wrong_number_of_columns_returns_error() {
        let mut imp = Imputer::new(ImputerStrategy::Mean);
        imp.fit(&[vec![1.0, 2.0]]).unwrap();

        assert!(matches!(
            imp.transform(&[vec![1.0, 2.0, 3.0]]),
            Err(ForgeError::LengthMismatch { left: 3, right: 2, .. })
        ));
    }

    #[test]
    fn refit_replaces_the_old_values() {
        let mut imp = Imputer::new(ImputerStrategy::Mean);
        imp.fit(&[vec![1.0], vec![3.0]]).unwrap();
        imp.fit(&[vec![10.0], vec![20.0]]).unwrap();

        assert_eq!(imp.transform(&[vec![NAN]]).unwrap(), vec![vec![15.0]]);
    }
}