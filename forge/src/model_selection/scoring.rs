use crate::{
    error::error::ForgeError,
    metrics::{
        classification::{
            accuracy::accuracy, confusion_matrix::confusion_matrix, f1::f1_score,
            precision::precision, recall::recall,
        },
        error::{mae::mae, mse::mean_squared_error, r2::r2, rmse::rmse},
    },
    model::model::Task,
};

/// Métrique utilisée pour noter chaque pli de la validation croisée.
/// Les valeurs sont rapportées brutes (une MAE reste positive) ;
/// `is_better` tient compte du sens (plus haut ou plus bas = mieux).
///
/// Les métriques de classification sont binaires (classe positive = 1),
/// comme le reste de la crate (`confusion_matrix`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scoring {
    R2,
    Mae,
    Mse,
    Rmse,
    Accuracy,
    Precision,
    Recall,
    F1,
}

impl Scoring {
    /// R² pour la régression, accuracy pour la classification.
    pub fn default_for(task: Task) -> Self {
        match task {
            Task::Regression => Scoring::R2,
            Task::Classification => Scoring::Accuracy,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Scoring::R2 => "R2",
            Scoring::Mae => "MAE",
            Scoring::Mse => "MSE",
            Scoring::Rmse => "RMSE",
            Scoring::Accuracy => "Accuracy",
            Scoring::Precision => "Precision",
            Scoring::Recall => "Recall",
            Scoring::F1 => "F1",
        }
    }

    /// Tâche à laquelle la métrique s'applique.
    pub fn task(&self) -> Task {
        match self {
            Scoring::R2 | Scoring::Mae | Scoring::Mse | Scoring::Rmse => Task::Regression,
            Scoring::Accuracy | Scoring::Precision | Scoring::Recall | Scoring::F1 => {
                Task::Classification
            }
        }
    }

    /// true si une valeur plus grande est meilleure (R², accuracy...),
    /// false pour les erreurs (MAE, MSE, RMSE).
    pub fn greater_is_better(&self) -> bool {
        !matches!(self, Scoring::Mae | Scoring::Mse | Scoring::Rmse)
    }

    /// `a` est-il strictement meilleur que `b` ? (égalité : non, pour garder le premier)
    pub fn is_better(&self, a: f32, b: f32) -> bool {
        if self.greater_is_better() { a > b } else { a < b }
    }

    /// Erreur si la métrique ne correspond pas à la tâche du modèle.
    pub fn check_task(&self, task: Task) -> Result<(), ForgeError> {
        if self.task() != task {
            return Err(ForgeError::InvalidConfig {
                context: "Scoring::check_task",
                reason: format!(
                    "{} is a {} metric but the model does {}",
                    self.name(),
                    task_name(self.task()),
                    task_name(task)
                ),
            });
        }
        Ok(())
    }

    /// Calcule la métrique.
    pub fn score(&self, y_true: &[f32], y_pred: &[f32]) -> Result<f32, ForgeError> {
        match self {
            Scoring::R2 => r2(y_true, y_pred),
            Scoring::Mae => mae(y_true, y_pred),
            Scoring::Mse => mean_squared_error(y_true, y_pred),
            Scoring::Rmse => Ok(rmse(mean_squared_error(y_true, y_pred)?)),
            Scoring::Accuracy | Scoring::Precision | Scoring::Recall | Scoring::F1 => {
                let cm = confusion_matrix(y_pred, y_true)?;
                Ok(match self {
                    Scoring::Accuracy => accuracy(cm),
                    Scoring::Precision => precision(cm),
                    Scoring::Recall => recall(cm),
                    _ => f1_score(precision(cm), recall(cm)),
                })
            }
        }
    }
}

pub fn task_name(task: Task) -> &'static str {
    match task {
        Task::Regression => "regression",
        Task::Classification => "classification",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-6;

    const ALL: [Scoring; 8] = [
        Scoring::R2,
        Scoring::Mae,
        Scoring::Mse,
        Scoring::Rmse,
        Scoring::Accuracy,
        Scoring::Precision,
        Scoring::Recall,
        Scoring::F1,
    ];

    // ---------- score : identique aux fonctions de métriques ----------

    #[test]
    fn regression_scores_match_metric_functions() {
        let y = [1.0, 2.0, 4.0, 7.0];
        let p = [1.5, 1.0, 5.0, 6.0];
        assert_eq!(Scoring::R2.score(&y, &p).unwrap(), r2(&y, &p).unwrap());
        assert_eq!(Scoring::Mae.score(&y, &p).unwrap(), mae(&y, &p).unwrap());
        assert_eq!(Scoring::Mse.score(&y, &p).unwrap(), mean_squared_error(&y, &p).unwrap());
        // MSE = (0.25 + 1 + 1 + 1) / 4 = 0.8125
        assert!((Scoring::Mse.score(&y, &p).unwrap() - 0.8125).abs() < EPS);
        // MAE = (0.5 + 1 + 1 + 1) / 4 = 0.875
        assert!((Scoring::Mae.score(&y, &p).unwrap() - 0.875).abs() < EPS);
    }

    #[test]
    fn rmse_is_sqrt_of_mse() {
        let y = [1.0, 2.0, 4.0, 7.0];
        let p = [1.5, 1.0, 5.0, 6.0];
        let mse = Scoring::Mse.score(&y, &p).unwrap();
        let rmse = Scoring::Rmse.score(&y, &p).unwrap();
        assert!((rmse - mse.sqrt()).abs() < EPS);
    }

    #[test]
    fn classification_scores_match_metric_functions() {
        // tp = 2 (i 0, 1), fp = 1 (i 4), fn = 1 (i 2), tn = 2 (i 3, 5)
        let y = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let p = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
        let cm = confusion_matrix(&p, &y).unwrap();
        assert_eq!(Scoring::Accuracy.score(&y, &p).unwrap(), accuracy(cm));
        assert_eq!(Scoring::Precision.score(&y, &p).unwrap(), precision(cm));
        assert_eq!(Scoring::Recall.score(&y, &p).unwrap(), recall(cm));
        assert_eq!(Scoring::F1.score(&y, &p).unwrap(), f1_score(precision(cm), recall(cm)));
        assert!((Scoring::Accuracy.score(&y, &p).unwrap() - 4.0 / 6.0).abs() < EPS);
    }

    #[test]
    fn precision_and_recall_are_not_swapped() {
        // tp = 1, fp = 3, fn = 0 : précision 0.25, rappel 1
        let y = [1.0, 0.0, 0.0, 0.0];
        let p = [1.0, 1.0, 1.0, 1.0];
        assert!((Scoring::Precision.score(&y, &p).unwrap() - 0.25).abs() < EPS);
        assert!((Scoring::Recall.score(&y, &p).unwrap() - 1.0).abs() < EPS);
        assert!((Scoring::F1.score(&y, &p).unwrap() - 0.4).abs() < EPS);
    }

    #[test]
    fn score_errors_are_propagated() {
        assert!(matches!(Scoring::Mae.score(&[1.0, 2.0], &[1.0]), Err(ForgeError::LengthMismatch { .. })));
        assert!(matches!(Scoring::Accuracy.score(&[], &[]), Err(ForgeError::EmptyData { .. })));
        assert!(matches!(
            Scoring::R2.score(&[3.0, 3.0], &[1.0, 2.0]),
            Err(ForgeError::ConstantTarget { .. })
        ));
    }

    // ---------- sens et égalité ----------

    #[test]
    fn is_better_follows_direction() {
        for s in [Scoring::R2, Scoring::Accuracy, Scoring::Precision, Scoring::Recall, Scoring::F1] {
            assert!(s.greater_is_better(), "{}", s.name());
            assert!(s.is_better(0.9, 0.5));
            assert!(!s.is_better(0.5, 0.9));
        }
        for s in [Scoring::Mae, Scoring::Mse, Scoring::Rmse] {
            assert!(!s.greater_is_better(), "{}", s.name());
            assert!(s.is_better(0.5, 0.9));
            assert!(!s.is_better(0.9, 0.5));
        }
    }

    #[test]
    fn is_better_is_strict_on_ties() {
        for s in ALL {
            assert!(!s.is_better(0.7, 0.7), "{}", s.name());
        }
    }

    // ---------- tâche ----------

    #[test]
    fn default_for_each_task() {
        assert_eq!(Scoring::default_for(Task::Regression), Scoring::R2);
        assert_eq!(Scoring::default_for(Task::Classification), Scoring::Accuracy);
    }

    #[test]
    fn task_of_each_metric() {
        for s in [Scoring::R2, Scoring::Mae, Scoring::Mse, Scoring::Rmse] {
            assert_eq!(s.task(), Task::Regression);
            assert!(s.check_task(Task::Regression).is_ok());
        }
        for s in [Scoring::Accuracy, Scoring::Precision, Scoring::Recall, Scoring::F1] {
            assert_eq!(s.task(), Task::Classification);
            assert!(s.check_task(Task::Classification).is_ok());
        }
    }

    #[test]
    fn check_task_mismatch_returns_invalid_config() {
        assert!(matches!(
            Scoring::R2.check_task(Task::Classification),
            Err(ForgeError::InvalidConfig { .. })
        ));
        match Scoring::Accuracy.check_task(Task::Regression) {
            Err(ForgeError::InvalidConfig { reason, .. }) => {
                assert!(reason.contains("Accuracy"), "{reason}");
            }
            _ => panic!("InvalidConfig attendu"),
        }
    }

    #[test]
    fn names_are_unique() {
        let names: Vec<&str> = ALL.iter().map(|s| s.name()).collect();
        for (i, n) in names.iter().enumerate() {
            assert!(!names[..i].contains(n), "nom en double : {n}");
        }
        assert_eq!(Scoring::Rmse.name(), "RMSE");
    }

    // ---------- classification binaire uniquement ----------

    #[test]
    fn classification_scores_reject_a_third_class() {
        // 3 classes : avant, accuracy valait 1.0 au lieu de 2 / 3
        let y = [0.0, 1.0, 2.0];
        let p = [0.0, 1.0, 1.0];
        for s in [Scoring::Accuracy, Scoring::Precision, Scoring::Recall, Scoring::F1] {
            assert!(
                matches!(s.score(&y, &p), Err(ForgeError::InvalidParameter { name: "class label", .. })),
                "{} (y_true)",
                s.name()
            );
            assert!(
                matches!(s.score(&p, &y), Err(ForgeError::InvalidParameter { name: "class label", .. })),
                "{} (y_pred)",
                s.name()
            );
        }
    }

    #[test]
    fn regression_scores_accept_any_target() {
        let y = [10.0, 20.0, 35.0];
        let p = [11.0, 19.0, 33.0];
        for s in [Scoring::R2, Scoring::Mae, Scoring::Mse, Scoring::Rmse] {
            assert!(s.score(&y, &p).unwrap().is_finite(), "{}", s.name());
        }
    }
}
