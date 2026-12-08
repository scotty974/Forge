use crate::{
    error::error::ForgeError,
    model::{
        callback::{Control, EpochInfo},
        model::{Model, Task},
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
}

impl Model for LogisticRegression {
    fn name(&self) -> &'static str {
        "Logistic Regression"
    }

    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        self.fit_with_callback(x, y, &mut |_| Control::Continue)
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        let mut pred: Vec<f32> = Vec::new();

        for item in x {
            if item.len() != self.weights.len() {
                return Err(ForgeError::LengthMismatch {
                    context: "LogisticRegression::predict",
                    left: item.len(),
                    right: self.weights.len(),
                });
            }
            let mut y = item
                .iter()
                .zip(&self.weights)
                .map(|(i, w)| i * w)
                .sum::<f32>()
                + self.bias;

            y = sigmoid(y);

            if y > 0.5 {
                y = 1.0
            } else {
                y = 0.0
            }
            pred.push(y);
        }
        Ok(pred)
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
