use crate::{
    error::error::ForgeError,
    metrics::classification::distance::euclidian_distance,
    model::{
        model::{Model, Task},
        persist::SavedModel,
    },
};

pub struct KNearestNeighbors {
    k: usize,
    x: Vec<Vec<f32>>,
    y: Vec<f32>,
}

impl KNearestNeighbors {
    pub fn new(k: usize) -> Self {
        KNearestNeighbors {
            k,
            x: Vec::new(),
            y: Vec::new(),
        }
    }

    /// Un modèle déjà entraîné, pour prédire.
    pub(crate) fn from_parts(k: usize, x: Vec<Vec<f32>>, y: Vec<f32>) -> Self {
        KNearestNeighbors { k, x, y }
    }

    // Nombre de voisins de classe 1 parmi les k plus proches, pour chaque ligne
    fn votes(&self, x: &[Vec<f32>]) -> Result<Vec<usize>, ForgeError> {
        if self.x.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        x.iter()
            .map(|item| {
                if item.len() != self.x[0].len() {
                    return Err(ForgeError::LengthMismatch {
                        context: "KNearestNeighbors::predict",
                        left: item.len(),
                        right: self.x[0].len(),
                    });
                }
                let mut distances: Vec<(f32, f32)> =
                    self.x.iter().zip(&self.y).map(|(xi, &yi)| (euclidian_distance(item, xi), yi)).collect();
                distances.sort_by(|a, b| a.0.total_cmp(&b.0));
                Ok(distances.iter().take(self.k).filter(|(_, class)| *class == 1.0).count())
            })
            .collect()
    }
}

impl Model for KNearestNeighbors {
    fn name(&self) -> &'static str {
        "KNearestNeighbors"
    }

    fn to_saved(&self) -> Result<SavedModel, ForgeError> {
        if self.x.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        Ok(SavedModel::KNearestNeighbors { k: self.k, x: self.x.clone(), y: self.y.clone() })
    }

    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        if x.is_empty() {
            return Err(ForgeError::EmptyData {
                context: "KNearestNeighbors::fit",
            });
        }

        if x.len() != y.len() {
            return Err(ForgeError::LengthMismatch {
                context: "KNearestNeighbors::fit",
                left: x.len(),
                right: y.len(),
            });
        }

        if self.k == 0 || self.k > x.len() {
            return Err(ForgeError::InvalidParameter {
                context: "KNearestNeighbors::fit",
                name: "k",
                value: self.k as f32,
                expected: "between 1 and the numbers of rows",
            });
        }

        self.x = x.to_vec();
        self.y = y.to_vec();

        Ok(())
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        let votes = self.votes(x)?;
        Ok(votes.into_iter().map(|ones| if ones * 2 > self.k { 1.0 } else { 0.0 }).collect())
    }

    /// Part de voisins de classe 1 : seulement k + 1 valeurs possibles.
    fn predict_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<f32>>, ForgeError> {
        let votes = self.votes(x)?;
        Ok(Some(votes.into_iter().map(|ones| ones as f32 / self.k as f32).collect()))
    }

    fn task(&self) -> crate::model::model::Task {
        Task::Classification
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::evaluate::{evaluate, EvaluationReport};

    /// Deux groupes bien séparés sur 2 colonnes :
    /// classe 0 autour de (0, 0), classe 1 autour de (10, 10).
    fn two_groups() -> (Vec<Vec<f32>>, Vec<f32>) {
        let x = vec![
            vec![0.0, 0.0], vec![1.0, 0.5], vec![0.5, 1.0], vec![1.0, 1.0],
            vec![10.0, 10.0], vec![9.0, 9.5], vec![9.5, 9.0], vec![9.0, 9.0],
        ];
        let y = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        (x, y)
    }

    fn trained(k: usize) -> KNearestNeighbors {
        let (x, y) = two_groups();
        let mut model = KNearestNeighbors::new(k);
        model.fit(&x, &y).unwrap();
        model
    }

    // ---------- probabilités ----------

    #[test]
    fn probability_is_the_share_of_neighbors_of_class_one() {
        let mut model = KNearestNeighbors::new(4);
        model.fit(&[vec![0.1], vec![0.2], vec![0.3], vec![0.4], vec![10.0]], &[0.0, 1.0, 1.0, 1.0, 0.0]).unwrap();
        assert_eq!(model.predict_proba(&[vec![0.0]]).unwrap(), Some(vec![0.75]));
        assert!(matches!(KNearestNeighbors::new(1).predict_proba(&[vec![0.0]]), Err(ForgeError::NotFitted)));
    }

    // ---------- prédiction ----------

    #[test]
    fn new_points_go_to_the_nearest_group() {
        let model = trained(3);
        let pred = model.predict(&[vec![0.8, 0.2], vec![9.7, 9.9]]).unwrap();
        assert_eq!(pred, vec![0.0, 1.0]);
    }

    #[test]
    fn k1_on_train_data_gives_back_y() {
        // Avec k = 1, chaque point du train est son propre voisin (distance 0)
        let (x, y) = two_groups();
        let model = trained(1);
        assert_eq!(model.predict(&x).unwrap(), y);
    }

    #[test]
    fn majority_vote_beats_the_single_nearest_neighbor() {
        // Le plus proche de 0.0 est de classe 0 (à 0.1),
        // mais les deux suivants (0.2 et 0.3) sont de classe 1.
        let x = vec![vec![0.1], vec![0.2], vec![0.3], vec![10.0]];
        let y = vec![0.0, 1.0, 1.0, 0.0];
        let query = [vec![0.0]];

        let mut k1 = KNearestNeighbors::new(1);
        k1.fit(&x, &y).unwrap();
        assert_eq!(k1.predict(&query).unwrap(), vec![0.0], "k = 1 : suit le plus proche");

        let mut k3 = KNearestNeighbors::new(3);
        k3.fit(&x, &y).unwrap();
        assert_eq!(k3.predict(&query).unwrap(), vec![1.0], "k = 3 : le vote l'emporte");
    }

    #[test]
    fn tie_with_even_k_predicts_zero() {
        // k = 2, un voisin de chaque classe : la règle choisie donne 0
        let x = vec![vec![-1.0], vec![1.0]];
        let y = vec![0.0, 1.0];
        let mut model = KNearestNeighbors::new(2);
        model.fit(&x, &y).unwrap();
        assert_eq!(model.predict(&[vec![0.0]]).unwrap(), vec![0.0]);
    }

    #[test]
    fn predict_returns_one_value_per_row() {
        let model = trained(3);
        let rows = vec![vec![0.0, 0.0]; 5];
        assert_eq!(model.predict(&rows).unwrap().len(), 5);
    }

    #[test]
    fn task_is_classification() {
        assert_eq!(KNearestNeighbors::new(3).task(), Task::Classification);
    }

    #[test]
    fn evaluate_gives_classification_report() {
        let (x, y) = two_groups();
        let model = trained(3);
        let report = evaluate(&model, &x, &y).unwrap();
        let EvaluationReport::Classification { accuracy, f1, .. } = report else {
            panic!("rapport de classification attendu");
        };
        assert_eq!(accuracy, 1.0);
        assert_eq!(f1, 1.0);
    }

    // ---------- erreurs ----------

    #[test]
    fn k_zero_returns_error() {
        let (x, y) = two_groups();
        let mut model = KNearestNeighbors::new(0);
        assert!(matches!(model.fit(&x, &y), Err(ForgeError::InvalidParameter { .. })));
    }

    #[test]
    fn k_larger_than_train_returns_error() {
        let (x, y) = two_groups(); // 8 lignes
        let mut model = KNearestNeighbors::new(9);
        assert!(matches!(model.fit(&x, &y), Err(ForgeError::InvalidParameter { .. })));
    }

    #[test]
    fn k_equal_to_train_size_is_accepted() {
        let (x, y) = two_groups();
        let mut model = KNearestNeighbors::new(8);
        assert!(model.fit(&x, &y).is_ok());
    }

    #[test]
    fn predict_before_fit_returns_error() {
        let model = KNearestNeighbors::new(3);
        assert!(matches!(model.predict(&[vec![0.0, 0.0]]), Err(ForgeError::NotFitted)));
    }

    #[test]
    fn empty_data_returns_error() {
        let mut model = KNearestNeighbors::new(1);
        assert!(matches!(model.fit(&[], &[]), Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn different_lengths_return_error() {
        let mut model = KNearestNeighbors::new(1);
        let result = model.fit(&[vec![1.0], vec![2.0]], &[0.0]);
        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    #[test]
    fn predict_with_wrong_number_of_columns_returns_error() {
        let model = trained(3); // entraîné sur 2 colonnes
        let result = model.predict(&[vec![1.0, 2.0, 3.0]]);
        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }
}