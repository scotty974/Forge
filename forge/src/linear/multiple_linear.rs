use crate::{
    error::error::ForgeError, model::{
        callback::{Control, EpochInfo}, model::{Model, Task}, penalty::Penalty, persist::SavedModel,
    },
};

pub struct MultipleLinearRegression {
    weights: Vec<f32>,
    bias: f32,
    lr: f32,
    epoch: usize,
    loss_history: Vec<f32>,
    tol: Option<f32>,
    // pénalité sur les poids (Ridge, Lasso, Elastic Net) ; le biais n'est jamais pénalisé
    penalty: Penalty,
}

impl MultipleLinearRegression {
    pub fn new(lr: f32, epoch: usize) -> Self {
        let w: Vec<f32> = Vec::new();
        MultipleLinearRegression {
            weights: w,
            bias: 0.0,
            epoch: epoch,
            lr: lr,
            loss_history: Vec::new(),
            tol: None,
            penalty: Penalty::None,
        }
    }

    /// Un modèle déjà entraîné, pour prédire.
    pub(crate) fn from_parts(weights: Vec<f32>, bias: f32) -> Self {
        MultipleLinearRegression { weights, bias, ..Self::new(0.0, 0) }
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

    /// Régression Ridge : pénalité L2 `alpha · Σw²` (voir `Penalty`). Raccourci de
    /// `with_penalty(Penalty::L2 { alpha })` : remplace la pénalité déjà choisie, et le
    /// dernier appel de `with_alpha` ou `with_penalty` l'emporte.
    pub fn with_alpha(mut self, alpha:f32)-> Self {
        self.penalty = Penalty::L2 { alpha };
        self
    }

    /// Pénalité sur les poids : Ridge (L2), Lasso (L1) ou Elastic Net (voir `Penalty`).
    /// Remplace celle de `with_alpha` : le dernier appel des deux l'emporte.
    pub fn with_penalty(mut self, penalty: Penalty) -> Self {
        self.penalty = penalty;
        self
    }

    pub fn penalty(&self) -> Penalty {
        self.penalty
    }

    pub fn loss_history(&self) -> &[f32] {
        &self.loss_history
    }
}

impl Model for MultipleLinearRegression {
    fn name(&self) -> &'static str {
        "Multiple Linear Regression"
    }

    fn to_saved(&self) -> Result<SavedModel, ForgeError> {
        if self.weights.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        Ok(SavedModel::MultipleLinearRegression { weights: self.weights.clone(), bias: self.bias })
    }

    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        self.fit_with_callback(x, y, &mut |_| Control::Continue)
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        let mut pred: Vec<f32> = Vec::new();

        for item in x {
            if item.len() != self.weights.len() {
                return Err(ForgeError::LengthMismatch {
                    context: "MultipleLinearRegression::predict",
                    left: item.len(),
                    right: self.weights.len(),
                });
            }
            let y = item
                .iter()
                .zip(&self.weights)
                .map(|(i, w)| i * w)
                .sum::<f32>()
                + self.bias;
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
                context: "MultipleLinearRegression::fit",
            });
        }

        if x.len() != y.len() {
            return Err(ForgeError::LengthMismatch {
                context: "MultipleLinearRegression::fit",
                left: x.len(),
                right: y.len(),
            });
        }

        self.penalty.check("MultipleLinearRegression::fit")?;
        self.loss_history.clear();
        let n_samples = x.len();
        let n_features = x[0].len();

        // Toutes les lignes ont la même largeur : vérifié une fois, pas à chaque epoch
        if let Some(row) = x.iter().find(|row| row.len() != n_features) {
            return Err(ForgeError::LengthMismatch {
                context: "MultipleLinearRegression::fit",
                left: row.len(),
                right: n_features,
            });
        }

        self.weights = vec![0.0; n_features];
        self.bias = 0.0;
        let n = n_samples as f32;
        let mut grad = vec![0.0f32; n_features];
        // `with_alpha(a)` donne L2 { alpha: a } : le pas explicite refait les calculs de Ridge

        for epoch in 1..=self.epoch {
            // Un seul passage ligne par ligne : prédiction, erreur, gradients et MSE.
            // Même ordre de sommation qu'avant, donc mêmes résultats, sans allocation.
            grad.fill(0.0);
            let mut sum_error = 0.0f32;
            let mut sum_sq = 0.0f32;
            for (row, &yi) in x.iter().zip(y) {
                let p = row.iter().zip(&self.weights).map(|(v, w)| v * w).sum::<f32>() + self.bias;
                let e = p - yi;
                for (g, v) in grad.iter_mut().zip(row) {
                    *g += v * e;
                }
                sum_error += e;
                sum_sq += e * e;
            }

            // gradient explicite de la part L2 (le calcul de Ridge, inchangé), puis seuil doux
            // de la part L1 (des poids tombent exactement à 0)
            self.penalty.explicit_step(&mut self.weights, grad.iter().map(|g| 2.0 * g / n), self.lr);
            self.bias -= self.lr * (2.0 * (sum_error / n));

            let mse = sum_sq / n;
            let penalty = self.penalty.value(&self.weights);
            let loss = mse + penalty;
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
        Task::Regression
    }

}

#[cfg(test)]
mod test {
    use super::*;

    const EPS: f32 = 1e-3;

    /// Génère n lignes de `weights.len()` colonnes dans [0, 10],
    /// avec y = somme(w_j * x_j) + bias, sans bruit. Même seed = mêmes données.
    fn generate(n: usize, weights: &[f32], bias: f32, seed: u64) -> (Vec<Vec<f32>>, Vec<f32>) {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32) / ((1u64 << 31) as f32)
        };

        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let row: Vec<f32> = weights.iter().map(|_| next() * 10.0).collect();
            let target = row.iter().zip(weights).map(|(xi, wi)| xi * wi).sum::<f32>() + bias;
            x.push(row);
            y.push(target);
        }
        (x, y)
    }

    #[test]
    fn predict_avec_poids_fixes() {
        let mut model = MultipleLinearRegression::new(0.01, 100);
        model.weights = vec![2.0, 3.0];
        model.bias = 1.0;

        let pred = model.predict(&[vec![1.0, 1.0], vec![2.0, 0.0]]).unwrap();

        assert!(
            (pred[0] - 6.0).abs() < 1e-5,
            "attendu 6, obtenu {}",
            pred[0]
        ); // 2×1 + 3×1 + 1
        assert!(
            (pred[1] - 5.0).abs() < 1e-5,
            "attendu 5, obtenu {}",
            pred[1]
        ); // 2×2 + 3×0 + 1
    }

    #[test]
    fn fit_retrouve_les_poids_deux_colonnes() {
        // y = 2·x1 + 3·x2 + 5
        let (x, y) = generate(500, &[2.0, 3.0], 5.0, 42);

        let mut model = MultipleLinearRegression::new(0.01, 5000);
        model.fit(&x, &y).unwrap();

        let w = model.weights();
        assert!((w[0] - 2.0).abs() < EPS, "w1 attendu 2, obtenu {}", w[0]);
        assert!((w[1] - 3.0).abs() < EPS, "w2 attendu 3, obtenu {}", w[1]);
        assert!(
            (model.bias() - 5.0).abs() < EPS,
            "biais attendu 5, obtenu {}",
            model.bias()
        );
    }

    #[test]
    fn fit_une_colonne_comme_regression_simple() {
        // Avec une seule colonne, on doit retrouver y = 4x + 1,
        // comme le ferait get_coefficient.
        let (x, y) = generate(300, &[4.0], 1.0, 7);

        let mut model = MultipleLinearRegression::new(0.01, 5000);
        model.fit(&x, &y).unwrap();

        assert!(
            (model.weights()[0] - 4.0).abs() < EPS,
            "poids attendu 4, obtenu {}",
            model.weights()[0]
        );
        assert!(
            (model.bias() - 1.0).abs() < EPS,
            "biais attendu 1, obtenu {}",
            model.bias()
        );
    }

    #[test]
    fn fit_puis_predict_sur_nouvelles_donnees() {
        let (x_train, y_train) = generate(500, &[2.0, 3.0], 5.0, 42);
        let (x_test, y_test) = generate(50, &[2.0, 3.0], 5.0, 99);

        let mut model = MultipleLinearRegression::new(0.01, 5000);
        model.fit(&x_train, &y_train).unwrap();
        let pred = model.predict(&x_test).unwrap();

        for (p, yt) in pred.iter().zip(&y_test) {
            assert!((p - yt).abs() < 1e-2, "prédiction {p}, attendu {yt}");
        }
    }

    #[test]
    fn fit_x_vide() {
        let x: Vec<Vec<f32>> = vec![];
        let y: Vec<f32> = vec![];

        let result = MultipleLinearRegression::new(0.01, 10).fit(&x, &y);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn fit_longueurs_differentes() {
        let x = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let y = vec![1.0];

        let result = MultipleLinearRegression::new(0.01, 10).fit(&x, &y);

        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    #[test]
    fn predict_avant_fit() {
        let model = MultipleLinearRegression::new(0.01, 10);

        let result = model.predict(&[vec![1.0, 2.0]]);

        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    #[test]
    fn predict_mauvais_nombre_de_colonnes() {
        let (x, y) = generate(100, &[2.0, 3.0], 5.0, 1);
        let mut model = MultipleLinearRegression::new(0.01, 100);
        model.fit(&x, &y).unwrap();

        // Entraîné sur 2 colonnes, on lui en donne 3
        let result = model.predict(&[vec![1.0, 2.0, 3.0]]);

        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    #[test]
    fn early_stopping_arrete_avant_la_fin() {
        let (x, y) = generate(200, &[2.0, 3.0], 5.0, 42);

        let mut model = MultipleLinearRegression::new(0.01, 100_000).with_tolerance(1e-7);
        model.fit(&x, &y).unwrap();

        assert!(
            model.loss_history().len() < 100_000,
            "le modèle aurait dû s'arrêter avant"
        );
        assert!((model.weights()[0] - 2.0).abs() < 1e-2);
    }

        // ---------- Ridge (alpha > 0) ----------

    fn norm(w: &[f32]) -> f32 {
        w.iter().map(|v| v * v).sum::<f32>().sqrt()
    }

    #[test]
    fn alpha_zero_gives_same_model_as_plain_regression() {
        let (x, y) = generate(300, &[2.0, 3.0], 5.0, 42);
        let mut plain = MultipleLinearRegression::new(0.01, 2000);
        plain.fit(&x, &y).unwrap();
        let mut ridge = MultipleLinearRegression::new(0.01, 2000).with_alpha(0.0);
        ridge.fit(&x, &y).unwrap();
        assert_eq!(plain.weights(), ridge.weights());
        assert_eq!(plain.bias(), ridge.bias());
    }

    #[test]
    fn ridge_shrinks_the_weights() {
        let (x, y) = generate(300, &[2.0, 3.0], 5.0, 42);
        let mut plain = MultipleLinearRegression::new(0.01, 5000);
        plain.fit(&x, &y).unwrap();
        let mut ridge = MultipleLinearRegression::new(0.01, 5000).with_alpha(1.0);
        ridge.fit(&x, &y).unwrap();
        assert!(
            norm(ridge.weights()) < norm(plain.weights()),
            "ridge {:?} vs sans pénalité {:?}", ridge.weights(), plain.weights()
        );
    }

    #[test]
    fn larger_alpha_shrinks_more() {
        let (x, y) = generate(300, &[2.0, 3.0], 5.0, 42);
        let mut previous = f32::INFINITY;
        for alpha in [0.0, 0.1, 1.0, 10.0] {
            let mut model = MultipleLinearRegression::new(0.01, 5000).with_alpha(alpha);
            model.fit(&x, &y).unwrap();
            let n = norm(model.weights());
            assert!(n < previous, "alpha = {alpha} : norme {n} >= {previous}");
            previous = n;
        }
    }

    #[test]
    fn bias_is_not_penalized() {
        // Avec un alpha énorme, les poids tendent vers 0 et le modèle prédit
        // une constante : la moyenne de y. Si le biais était pénalisé, il serait
        // lui aussi tiré vers 0.
        // lr petit obligatoire : il faut lr·alpha < 1, sinon ça diverge.
        let (x, y) = generate(300, &[2.0, 3.0], 5.0, 42);
        let mean_y = y.iter().sum::<f32>() / y.len() as f32;
        let mut model = MultipleLinearRegression::new(0.0005, 30_000).with_alpha(1_000.0);
        model.fit(&x, &y).unwrap();
        assert!(norm(model.weights()) < 0.1, "poids = {:?}", model.weights());
        assert!(
            (model.bias() - mean_y).abs() < 0.5,
            "biais {} au lieu de la moyenne {mean_y}", model.bias()
        );
    }

    #[test]
    fn too_large_alpha_for_the_learning_rate_diverges() {
        // lr·alpha = 10 > 1 : chaque poids change de signe et grossit à chaque epoch
        let (x, y) = generate(100, &[2.0, 3.0], 5.0, 42);
        let result = MultipleLinearRegression::new(0.01, 1_000).with_alpha(1_000.0).fit(&x, &y);
        assert!(matches!(result, Err(ForgeError::Diverged { .. })));
    }

    #[test]
    fn matches_closed_form_on_one_column() {
        // Une colonne : w = cov(x, y) / (var(x) + alpha), b = moyenne(y) - w·moyenne(x)
        let (x, y) = generate(300, &[4.0], 1.0, 7);
        let alpha = 2.0;
        let n = y.len() as f32;
        let mx = x.iter().map(|r| r[0]).sum::<f32>() / n;
        let my = y.iter().sum::<f32>() / n;
        let cov = x.iter().zip(&y).map(|(r, yi)| (r[0] - mx) * (yi - my)).sum::<f32>() / n;
        let var = x.iter().map(|r| (r[0] - mx).powi(2)).sum::<f32>() / n;
        let w_expected = cov / (var + alpha);
        let b_expected = my - w_expected * mx;

        let mut model = MultipleLinearRegression::new(0.01, 10_000).with_alpha(alpha);
        model.fit(&x, &y).unwrap();

        assert!((model.weights()[0] - w_expected).abs() < 1e-2, "w = {}, attendu {w_expected}", model.weights()[0]);
        assert!((model.bias() - b_expected).abs() < 1e-1, "b = {}, attendu {b_expected}", model.bias());
    }

    /// 8 lignes, 3 colonnes : y = 2·x0 − x1 + 0.5 + bruit ; x2 ne sert à rien.
    fn sparse_data() -> (Vec<Vec<f32>>, Vec<f32>) {
        let x = [[0.5, 1.0, -0.3], [1.5, -0.5, 0.2], [-1.0, 0.8, 0.1], [2.0, 0.3, -0.2], [-0.5, -1.2, 0.4], [1.0, 1.5, -0.1], [0.0, -0.7, 0.3], [-1.5, 0.2, -0.4]];
        let noise = [0.1, -0.2, 0.05, 0.0, 0.15, -0.1, 0.2, -0.05];
        let y = x.iter().zip(noise).map(|(r, e)| 2.0 * r[0] - r[1] + 0.5 + e).collect();
        (x.map(|r| r.to_vec()).to_vec(), y)
    }

    // Gradient de la MSE au point trouvé, colonne par colonne
    fn mse_gradient(m: &MultipleLinearRegression, x: &[Vec<f32>], y: &[f32]) -> Vec<f32> {
        let pred = m.predict(x).unwrap();
        (0..x[0].len()).map(|j| 2.0 * x.iter().zip(&pred).zip(y).map(|((r, p), t)| (p - t) * r[j]).sum::<f32>() / y.len() as f32).collect()
    }

    #[test]
    fn lasso_and_elastic_net_match_sklearn_and_zero_the_useless_column() {
        let (x, y) = sparse_data();
        // scikit-learn 1.8 : Lasso(alpha = a / 2) ; ElasticNet(alpha = a·r/2 + a·(1 − r),
        // l1_ratio = (a·r/2) / alpha) : sa perte vaut la moitié de la nôtre
        let cases = [
            (Penalty::L1 { alpha: 0.3 }, [1.8263368, -0.8140364, 0.0], 0.5296222),
            (Penalty::ElasticNet { alpha: 0.3, l1_ratio: 0.5 }, [1.6841016, -0.7414887, 0.0], 0.5524851),
        ];
        for (penalty, weights, bias) in cases {
            let mut m = MultipleLinearRegression::new(0.05, 50_000).with_penalty(penalty);
            m.fit(&x, &y).unwrap();
            for (w, e) in m.weights().iter().zip(weights) {
                assert!((w - e).abs() < 1e-3, "{penalty:?} : {:?} != {weights:?}", m.weights());
            }
            assert!((m.bias() - bias).abs() < 1e-3, "{penalty:?} : {}", m.bias());
            // un zéro exact, pas un tout petit nombre
            assert_eq!(m.weights()[2], 0.0, "{penalty:?}");

            // conditions d'optimalité : poids non nul, g + l1·signe(w) + 2·l2·w = 0 ;
            // poids nul, |g| <= l1
            let (l1, l2) = penalty.coefficients();
            for (g, w) in mse_gradient(&m, &x, &y).iter().zip(m.weights()) {
                if *w == 0.0 {
                    assert!(g.abs() <= l1 + 1e-4, "{penalty:?} : |{g}| > {l1}");
                } else {
                    assert!((g + l1 * w.signum() + 2.0 * l2 * w).abs() < 1e-3, "{penalty:?} : {g}, {w}");
                }
            }
            // la perte notée comprend la pénalité
            let last = *m.loss_history().last().unwrap();
            let mse = crate::metrics::error::mse::mean_squared_error(&y, &m.predict(&x).unwrap()).unwrap();
            assert!((last - (mse + penalty.value(m.weights()))).abs() < 1e-4, "{last}");
        }
    }

    #[test]
    fn elastic_net_ends_are_exactly_ridge_and_lasso() {
        let (x, y) = sparse_data();
        let fit = |p| {
            let mut m = MultipleLinearRegression::new(0.05, 300).with_penalty(p);
            m.fit(&x, &y).unwrap();
            (m.weights().iter().map(|w| w.to_bits()).collect::<Vec<_>>(), m.bias().to_bits(), m.loss_history().to_vec())
        };
        let ridge = MultipleLinearRegression::new(0.05, 300).with_alpha(0.3);
        assert_eq!(ridge.penalty(), Penalty::L2 { alpha: 0.3 });
        assert_eq!(fit(Penalty::ElasticNet { alpha: 0.3, l1_ratio: 0.0 }), fit(Penalty::L2 { alpha: 0.3 }));
        assert_eq!(fit(Penalty::ElasticNet { alpha: 0.3, l1_ratio: 1.0 }), fit(Penalty::L1 { alpha: 0.3 }));
        assert_eq!(fit(Penalty::L2 { alpha: 0.0 }), fit(Penalty::None));
    }

    #[test]
    fn bad_penalties_are_refused_before_training() {
        let (x, y) = sparse_data();
        for p in [Penalty::L1 { alpha: -1.0 }, Penalty::L2 { alpha: f32::NAN }, Penalty::ElasticNet { alpha: 1.0, l1_ratio: 1.5 }] {
            let mut m = MultipleLinearRegression::new(0.05, 10).with_penalty(p);
            assert!(matches!(m.fit(&x, &y), Err(ForgeError::InvalidParameter { .. })), "{p:?}");
            assert!(m.loss_history().is_empty());
        }
    }
}
