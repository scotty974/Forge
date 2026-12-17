use crate::{
    error::error::ForgeError,
    model::{
        callback::{Control, EpochInfo},
        model::{Model, Task},
        persist::SavedModel,
    },
    utils::sigmoid::sigmoid,
};

pub struct LogisticRegression {
    weights: Vec<f32>,
    bias: f32,
    lr: f32,
    epoch: usize,
    loss_history: Vec<f32>,
    tol: Option<f32>,
}

impl LogisticRegression {
    pub fn new(lr: f32, epoch: usize) -> Self {
        let w: Vec<f32> = Vec::new();

        LogisticRegression {
            weights: w,
            bias: 0.0,
            lr,
            epoch,
            loss_history: Vec::new(),
            tol: None,
        }
    }

    /// Un modèle déjà entraîné, pour prédire.
    pub(crate) fn from_parts(weights: Vec<f32>, bias: f32) -> Self {
        LogisticRegression { weights, bias, ..Self::new(0.0, 0) }
    }

    pub fn with_tolerance(mut self, tol: f32) -> Self {
        self.tol = Some(tol);
        self
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    pub fn bias(&self) -> f32 {
        self.bias
    }

    pub fn loss_history(&self) -> &[f32] {
        &self.loss_history
    }

    // Probabilité de la classe 1 pour chaque ligne
    fn probabilities(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        x.iter()
            .map(|item| {
                if item.len() != self.weights.len() {
                    return Err(ForgeError::LengthMismatch {
                        context: "LogisticRegression::predict",
                        left: item.len(),
                        right: self.weights.len(),
                    });
                }
                let z = item.iter().zip(&self.weights).map(|(i, w)| i * w).sum::<f32>() + self.bias;
                Ok(sigmoid(z))
            })
            .collect()
    }
}

impl Model for LogisticRegression {
    fn name(&self) -> &'static str {
        "Logistic Regression"
    }

    fn to_saved(&self) -> Result<SavedModel, ForgeError> {
        if self.weights.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        Ok(SavedModel::LogisticRegression { weights: self.weights.clone(), bias: self.bias })
    }

    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        self.fit_with_callback(x, y, &mut |_| Control::Continue)
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        let proba = self.probabilities(x)?;
        Ok(proba.into_iter().map(|p| if p > 0.5 { 1.0 } else { 0.0 }).collect())
    }

    fn predict_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<f32>>, ForgeError> {
        self.probabilities(x).map(Some)
    }

    fn fit_with_callback(
        &mut self,
        x: &[Vec<f32>],
        y: &[f32],
        callback: &mut dyn FnMut(EpochInfo) -> Control,
    ) -> Result<(), ForgeError> {
        if x.is_empty() {
            return Err(ForgeError::EmptyData {
                context: "LogisticRegression::fit",
            });
        }

        if x.len() != y.len() {
            return Err(ForgeError::LengthMismatch {
                context: "LogisticRegression::fit",
                left: x.len(),
                right: y.len(),
            });
        }
        self.loss_history.clear();
        let n_samples = x.len();
        let n_features = x[0].len();

        // Toutes les lignes ont la même largeur : vérifié une fois, pas à chaque epoch
        if let Some(row) = x.iter().find(|row| row.len() != n_features) {
            return Err(ForgeError::LengthMismatch {
                context: "LogisticRegression::fit",
                left: row.len(),
                right: n_features,
            });
        }

        self.weights = vec![0.0; n_features];
        self.bias = 0.0;
        let n = n_samples as f32;
        let mut grad = vec![0.0f32; n_features];

        for epoch in 1..=self.epoch {
            // Un seul passage ligne par ligne : prédiction, erreur, gradients et MSE.
            // Même ordre de sommation qu'avant, donc mêmes résultats, sans allocation.
            grad.fill(0.0);
            let mut sum_error = 0.0f32;
            let mut sum_loss = 0.0f32;
            for (row, &yi) in x.iter().zip(y) {
                let mut p = row
                    .iter()
                    .zip(&self.weights)
                    .map(|(v, w)| v * w)
                    .sum::<f32>()
                    + self.bias;
                p = sigmoid(p);
                p = p.clamp(1e-7, 1.0 - 1e-7);

                let e = p - yi;
                for (g, v) in grad.iter_mut().zip(row) {
                    *g += v * e;
                }
                sum_error += e;
                let loss_row = -(yi * p.ln() + (1.0 - yi) * (1.0 - p).ln());
                sum_loss += loss_row;
            }

            for (w, g) in self.weights.iter_mut().zip(&grad) {
                *w -= self.lr * (g / n);
            }
            self.bias -= self.lr * (sum_error / n);

            let loss = sum_loss / n;
            if !loss.is_finite() {
                return Err(ForgeError::Diverged { epoch });
            }
            self.loss_history.push(loss);
            if matches!(callback(EpochInfo { epoch, loss: loss }), Control::Stop) {
                break;
            }
            if let Some(tol) = self.tol {
                let n = self.loss_history.len();
                if n >= 2 {
                    let amelioration = self.loss_history[n - 2] - self.loss_history[n - 1];
                    if amelioration < tol {
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn loss_history(&self) -> &[f32] {
        &self.loss_history
    }

    fn task(&self) -> Task {
        Task::Classification
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::evaluate::{evaluate, EvaluationReport};

    /// Une colonne x de 0 à 10 par pas de 0.5, y = 1 si x > 5, sinon 0.
    /// Données parfaitement séparables : le modèle doit tout trouver.
    fn separable() -> (Vec<Vec<f32>>, Vec<f32>) {
        let xs: Vec<f32> = (0..=20).map(|i| i as f32 * 0.5).collect();
        let x = xs.iter().map(|&v| vec![v]).collect();
        let y = xs.iter().map(|&v| if v > 5.0 { 1.0 } else { 0.0 }).collect();
        (x, y)
    }

    fn trained() -> LogisticRegression {
        let (x, y) = separable();
        let mut model = LogisticRegression::new(0.1, 5_000);
        model.fit(&x, &y).unwrap();
        model
    }

    // ---------- probabilités ----------

    #[test]
    fn probabilities_are_ordered_and_agree_with_predict() {
        let (x, _) = separable();
        let model = trained();
        let proba = model.predict_proba(&x).unwrap().unwrap();
        assert!(proba.windows(2).all(|w| w[0] <= w[1]), "x croissant, poids positif");
        let pred = model.predict(&x).unwrap();
        assert!(proba.iter().zip(&pred).all(|(p, c)| (0.0..=1.0).contains(p) && (*p > 0.5) == (*c == 1.0)));
        assert!(matches!(model.predict_proba(&[vec![1.0, 2.0]]), Err(ForgeError::LengthMismatch { .. })));
    }

    // ---------- apprentissage ----------

    #[test]
    fn learns_separable_data() {
        let (x, y) = separable();
        let model = trained();
        let pred = model.predict(&x).unwrap();
        let correct = pred.iter().zip(&y).filter(|(p, t)| p == t).count();
        assert_eq!(correct, y.len(), "{correct}/{} justes", y.len());
    }

    #[test]
    fn loss_decreases() {
        let model = trained();
        let history = model.loss_history();
        assert_eq!(history.len(), 5_000);
        // Au départ, poids à 0 : p = 0.5 partout, donc loss = ln(2)
        assert!((history[0] - 2.0_f32.ln()).abs() < 1e-3, "loss initiale = {}", history[0]);
        assert!(history[history.len() - 1] < history[0] / 2.0);
    }

    #[test]
    fn predict_returns_only_zeros_and_ones() {
        let (x, _) = separable();
        let model = trained();
        let pred = model.predict(&x).unwrap();
        assert!(pred.iter().all(|&p| p == 0.0 || p == 1.0), "{pred:?}");
    }

    #[test]
    fn weight_is_positive_and_boundary_near_five() {
        // Plus x est grand, plus la classe 1 est probable : poids positif.
        // La frontière (p = 0.5) est là où w·x + b = 0, donc x = -b / w.
        let model = trained();
        let w = model.weights()[0];
        let boundary = -model.bias() / w;
        assert!(w > 0.0, "w = {w}");
        assert!(boundary > 5.0 && boundary < 5.5, "frontière = {boundary}");
    }

    #[test]
    fn task_is_classification() {
        let model = LogisticRegression::new(0.1, 10);
        assert_eq!(model.task(), Task::Classification);
    }

    #[test]
    fn evaluate_gives_classification_report() {
        let (x, y) = separable();
        let model = trained();
        let report = evaluate(&model, &x, &y).unwrap();
        let EvaluationReport::Classification { accuracy, precision, recall, f1, .. } = report else {
            panic!("rapport de classification attendu");
        };
        assert_eq!(accuracy, 1.0);
        assert_eq!(precision, 1.0);
        assert_eq!(recall, 1.0);
        assert_eq!(f1, 1.0);
    }

    // ---------- callback et tolérance ----------

    #[test]
    fn callback_stop_ends_training() {
        let (x, y) = separable();
        let mut model = LogisticRegression::new(0.1, 5_000);
        model
            .fit_with_callback(&x, &y, &mut |info| {
                if info.epoch == 10 { Control::Stop } else { Control::Continue }
            })
            .unwrap();
        assert_eq!(model.loss_history().len(), 10);
    }

    #[test]
    fn tolerance_stops_before_last_epoch() {
        let (x, y) = separable();
        let mut model = LogisticRegression::new(0.1, 5_000).with_tolerance(1e-4);
        model.fit(&x, &y).unwrap();
        assert!(model.loss_history().len() < 5_000);
    }

    // ---------- erreurs ----------

    #[test]
    fn empty_data_returns_error() {
        let mut model = LogisticRegression::new(0.1, 10);
        let result = model.fit(&[], &[]);
        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn different_lengths_return_error() {
        let mut model = LogisticRegression::new(0.1, 10);
        let result = model.fit(&[vec![1.0], vec![2.0]], &[0.0]);
        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    #[test]
    fn rows_of_different_width_return_error() {
        let mut model = LogisticRegression::new(0.1, 10);
        let result = model.fit(&[vec![1.0], vec![2.0, 3.0]], &[0.0, 1.0]);
        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    #[test]
    fn predict_with_wrong_number_of_columns_returns_error() {
        let model = trained(); // entraîné sur 1 colonne
        let result = model.predict(&[vec![1.0, 2.0]]);
        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }
}