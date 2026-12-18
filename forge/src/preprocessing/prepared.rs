use crate::{
    error::error::ForgeError,
    model::{
        callback::{Control, EpochInfo},
        model::{Model, Task},
    },
    preprocessing::{
        imputer::{Imputer, ImputerStrategy},
        scaler::StandardScaler,
    },
};

/// Une étape de prétraitement à recalculer avec le modèle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrepStep {
    Impute(ImputerStrategy),
    Scale,
}

enum Fitted {
    Impute(Imputer),
    Scale(StandardScaler),
}

impl Fitted {
    fn transform(&self, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        match self {
            Fitted::Impute(i) => i.transform(x),
            Fitted::Scale(s) => s.transform(x),
        }
    }
}

/// Un modèle précédé de son prétraitement (le `Pipeline` de scikit-learn) :
/// `fit` apprend les étapes sur les lignes d'entraînement reçues, `predict` les
/// applique sans rien réapprendre. En validation croisée, le pli noté
/// n'influence donc ni les moyennes, ni les valeurs de remplacement.
pub struct Prepared {
    steps: Vec<PrepStep>,
    fitted: Vec<Fitted>,
    model: Box<dyn Model>,
}

impl Prepared {
    /// `steps` dans l'ordre d'application.
    pub fn new(steps: &[PrepStep], model: Box<dyn Model>) -> Self {
        Prepared { steps: steps.to_vec(), fitted: Vec::new(), model }
    }

    fn fit_steps(&mut self, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        self.fitted.clear();
        let mut x = x.to_vec();
        for step in &self.steps {
            let fitted = match step {
                PrepStep::Impute(strategy) => {
                    let mut imputer = Imputer::new(*strategy);
                    imputer.fit(&x)?;
                    Fitted::Impute(imputer)
                }
                // une colonne 0/1 rare peut être constante dans un pli sans
                // l'être dans le fichier : ce n'est pas une erreur ici
                PrepStep::Scale => {
                    let mut scaler = StandardScaler::new().allow_constant();
                    scaler.fit(&x)?;
                    Fitted::Scale(scaler)
                }
            };
            x = fitted.transform(&x)?;
            self.fitted.push(fitted);
        }
        Ok(x)
    }

    fn transform(&self, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        if self.fitted.len() != self.steps.len() {
            return Err(ForgeError::NotFitted);
        }
        let mut x = x.to_vec();
        for step in &self.fitted {
            x = step.transform(&x)?;
        }
        Ok(x)
    }
}

impl Model for Prepared {
    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        let x = self.fit_steps(x)?;
        self.model.fit(&x, y)
    }

    fn fit_with_callback(
        &mut self,
        x: &[Vec<f32>],
        y: &[f32],
        callback: &mut dyn FnMut(EpochInfo) -> Control,
    ) -> Result<(), ForgeError> {
        let x = self.fit_steps(x)?;
        self.model.fit_with_callback(&x, y, callback)
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        self.model.predict(&self.transform(x)?)
    }

    fn predict_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<f32>>, ForgeError> {
        self.model.predict_proba(&self.transform(x)?)
    }

    fn classes(&self) -> &[f32] {
        self.model.classes()
    }

    fn predict_class_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<Vec<f32>>>, ForgeError> {
        self.model.predict_class_proba(&self.transform(x)?)
    }

    fn name(&self) -> &'static str {
        self.model.name()
    }

    fn loss_history(&self) -> &[f32] {
        self.model.loss_history()
    }

    fn task(&self) -> Task {
        self.model.task()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        classification::knn::KNearestNeighbors,
        linear::multiple_linear::MultipleLinearRegression,
        model_selection::{
            cross_validation::cross_validate,
            kfold::{Cv, KFold},
            scoring::Scoring,
        },
    };

    // 22 lignes avec des trous, dont les dernières ont une 2e colonne bien plus grande
    fn data() -> (Vec<Vec<f32>>, Vec<f32>, Vec<f32>) {
        let (mut x, mut class, mut value) = (vec![], vec![], vec![]);
        for i in 0..22usize {
            let a = ((i * 7) % 11) as f32;
            let b = ((i * i * 3) % 17) as f32 * if i >= 16 { 10.0 } else { 1.0 };
            let c = ((i * 5) % 4) as f32;
            class.push(if a + b / 10.0 + c > 8.0 { 1.0 } else { 0.0 });
            value.push(2.0 * a - 0.5 * b + c);
            x.push(vec![if i % 6 == 1 { f32::NAN } else { a }, if i % 8 == 3 { f32::NAN } else { b }]);
        }
        (x, class, value)
    }

    fn close(got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len());
        assert!(got.iter().zip(expected).all(|(a, b)| (a - b).abs() < tol), "{got:?} != {expected:?}");
    }

    // Valeurs de scikit-learn 1.8 :
    // cross_val_score(make_pipeline(SimpleImputer, StandardScaler, modèle), X, y, cv=KFold(4))

    #[test]
    fn knn_folds_match_sklearn_and_differ_from_preparing_first() {
        let (x, y, _) = data();
        let cv = Cv::KFold(KFold::new(4));
        let steps = [PrepStep::Impute(ImputerStrategy::Mean), PrepStep::Scale];
        let r = cross_validate(|| Ok(Box::new(Prepared::new(&steps, Box::new(KNearestNeighbors::new(3))))), &x, &y, &cv, None).unwrap();
        close(&r.fold_scores, &[0.8333333, 0.8333333, 0.6, 0.4], 1e-6);
        close(&[r.mean, r.std], &[0.6666667, 0.1810463], 1e-6);

        // préparer toutes les lignes avant les plis : le 2e pli paraît parfait
        let all = Prepared::new(&steps, Box::new(KNearestNeighbors::new(3))).fit_steps(&x).unwrap();
        let leaky = cross_validate(|| Ok(Box::new(KNearestNeighbors::new(3))), &all, &y, &cv, None).unwrap();
        close(&leaky.fold_scores, &[0.8333333, 1.0, 0.6, 0.4], 1e-6);
    }

    #[test]
    fn linear_folds_match_sklearn_with_the_median() {
        let (x, _, y) = data();
        let steps = [PrepStep::Impute(ImputerStrategy::Median), PrepStep::Scale];
        let r = cross_validate(
            || Ok(Box::new(Prepared::new(&steps, Box::new(MultipleLinearRegression::new(0.1, 5_000))))),
            &x,
            &y,
            &Cv::KFold(KFold::new(4)),
            Some(Scoring::R2),
        )
        .unwrap();
        close(&r.fold_scores, &[0.4160583, 0.2580656, 0.9044752, 0.1740046], 1e-3);
    }

    #[test]
    fn predict_reuses_what_fit_learned() {
        let mut m = Prepared::new(&[PrepStep::Scale], Box::new(KNearestNeighbors::new(1)));
        assert!(matches!(m.predict(&[vec![1.0]]), Err(ForgeError::NotFitted)));
        m.fit(&[vec![0.0], vec![10.0]], &[0.0, 1.0]).unwrap();
        // une seule ligne : ses propres moyennes donneraient toujours 0
        assert_eq!(m.predict(&[vec![9.0]]).unwrap(), [1.0]);
        assert_eq!(m.predict(&[vec![1.0]]).unwrap(), [0.0]);
        assert_eq!(m.task(), Task::Classification);
        assert!(m.predict_proba(&[vec![9.0]]).unwrap().is_some());
    }

    #[test]
    fn classes_and_their_probabilities_go_through_the_preparation() {
        let mut m = Prepared::new(&[PrepStep::Scale], Box::new(KNearestNeighbors::new(1)));
        assert!(m.classes().is_empty());
        m.fit(&[vec![0.0], vec![10.0], vec![20.0]], &[7.0, 3.0, 10.0]).unwrap();
        assert_eq!(m.classes(), [3.0, 7.0, 10.0]);
        // sans la mise à l'échelle, 1, 9 et 19 seraient tous les plus proches de 20
        let x = [vec![1.0], vec![9.0], vec![19.0]];
        assert_eq!(m.predict(&x).unwrap(), [7.0, 3.0, 10.0]);
        assert_eq!(m.predict_class_proba(&x).unwrap().unwrap(), [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        assert!(m.predict_proba(&x).unwrap().is_none());
    }

    #[test]
    fn a_column_constant_in_the_training_rows_becomes_zero() {
        let mut m = Prepared::new(&[PrepStep::Scale], Box::new(KNearestNeighbors::new(1)));
        let x = m.fit_steps(&[vec![0.0, 1.0], vec![0.0, 3.0]]).unwrap();
        assert_eq!(x, [[0.0, -1.0], [0.0, 1.0]]);
        assert_eq!(m.transform(&[vec![1.0, 2.0]]).unwrap(), [[1.0, 0.0]]);
    }

    #[test]
    fn a_column_empty_in_the_training_rows_is_a_typed_error() {
        let mut m = Prepared::new(&[PrepStep::Impute(ImputerStrategy::Mean)], Box::new(KNearestNeighbors::new(1)));
        let r = m.fit(&[vec![f32::NAN], vec![f32::NAN]], &[0.0, 1.0]);
        assert!(matches!(r, Err(ForgeError::EmptyData { context: "Imputer::fit" })));
    }
}
