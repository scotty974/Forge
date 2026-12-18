use crate::{
    error::error::ForgeError,
    metrics::classification::labels::{argmax, class_indices, class_labels, distinct_classes, is_binary},
    model::{
        callback::{Control, EpochInfo},
        model::{Model, Task},
        penalty::Penalty,
        persist::SavedModel,
    },
    utils::sigmoid::sigmoid,
};

/// Régression logistique : sigmoïde pour une cible 0 / 1, softmax (un jeu de poids par
/// classe) pour toute autre cible.
#[derive(Debug, Clone)]
pub struct LogisticRegression {
    weights: Vec<f32>,
    bias: f32,
    lr: f32,
    epoch: usize,
    loss_history: Vec<f32>,
    tol: Option<f32>,
    // pénalité sur les poids (jamais sur les biais) ; sans elle, calculs inchangés
    penalty: Penalty,
    // rempli à la place de `weights` et `bias` quand les classes ne sont pas 0 / 1
    softmax: Option<Softmax>,
    // faux avant `fit`, et après un entraînement en échec
    fitted: bool,
}

// Un jeu de poids et un biais par classe, dans l'ordre des classes
#[derive(Debug, Clone)]
struct Softmax {
    classes: Vec<f32>,
    weights: Vec<Vec<f32>>,
    biases: Vec<f32>,
}

impl Softmax {
    // Remplit `p` (probabilités) et `z` (scores, le plus grand ramené à 0). Renvoie
    // ln(Σ exp(z)) : la log loss d'une ligne de classe c est ce nombre moins z[c]
    fn probabilities(&self, row: &[f32], z: &mut [f32], p: &mut [f32]) -> f32 {
        for ((z, w), b) in z.iter_mut().zip(&self.weights).zip(&self.biases) {
            *z = row.iter().zip(w).map(|(v, w)| v * w).sum::<f32>() + b;
        }
        // scores relatifs au plus grand : exp ne peut pas déborder
        if z.iter().all(|z| z.is_finite()) {
            let max = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            z.iter_mut().for_each(|z| *z -= max);
        } else {
            self.relative_scores_f64(row, z);
        }
        let mut sum = 0.0;
        for (p, z) in p.iter_mut().zip(z.iter()) {
            *p = z.exp();
            sum += *p;
        }
        p.iter_mut().for_each(|p| *p /= sum);
        sum.ln()
    }

    // Un score déborde en f32 (inf - inf donnerait NaN) : refait en f64, où le produit de
    // deux f32 tient toujours
    fn relative_scores_f64(&self, row: &[f32], z: &mut [f32]) {
        let score = |(w, b): (&Vec<f32>, &f32)| {
            row.iter().zip(w).map(|(v, w)| f64::from(*v) * f64::from(*w)).sum::<f64>() + f64::from(*b)
        };
        let scores: Vec<f64> = self.weights.iter().zip(&self.biases).map(score).collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (z, s) in z.iter_mut().zip(scores) {
            *z = (s - max) as f32;
        }
    }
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
            penalty: Penalty::None,
            softmax: None,
            fitted: false,
        }
    }

    /// Un modèle déjà entraîné, pour prédire.
    pub(crate) fn from_parts(weights: Vec<f32>, bias: f32) -> Self {
        LogisticRegression { weights, bias, fitted: true, ..Self::new(0.0, 0) }
    }

    /// Comme `from_parts`, pour d'autres classes que 0 et 1.
    pub(crate) fn from_class_parts(classes: Vec<f32>, weights: Vec<Vec<f32>>, biases: Vec<f32>) -> Self {
        LogisticRegression { softmax: Some(Softmax { classes, weights, biases }), fitted: true, ..Self::new(0.0, 0) }
    }

    pub fn with_tolerance(mut self, tol: f32) -> Self {
        self.tol = Some(tol);
        self
    }

    /// Pénalité sur les poids, la même pour le oui / non et pour chaque classe
    /// (voir `Penalty`). Les biais ne sont jamais pénalisés.
    pub fn with_penalty(mut self, penalty: Penalty) -> Self {
        self.penalty = penalty;
        self
    }

    pub fn penalty(&self) -> Penalty {
        self.penalty
    }

    /// Poids du oui / non. Vide pour d'autres classes que 0 et 1 : voir `class_weights`.
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    pub fn bias(&self) -> f32 {
        self.bias
    }

    /// Un jeu de poids par classe, dans l'ordre de `classes`. Vide pour un oui / non.
    pub fn class_weights(&self) -> &[Vec<f32>] {
        self.softmax.as_ref().map_or(&[], |s| &s.weights)
    }

    /// Un biais par classe, dans l'ordre de `classes`. Vide pour un oui / non.
    pub fn class_biases(&self) -> &[f32] {
        self.softmax.as_ref().map_or(&[], |s| &s.biases)
    }

    pub fn loss_history(&self) -> &[f32] {
        &self.loss_history
    }

    // Oublie ce qui sert à prédire ; la loss reste lisible, elle montre comment ça a divergé
    fn forget(&mut self) {
        self.weights = Vec::new();
        self.bias = 0.0;
        self.softmax = None;
        self.fitted = false;
    }

    // Fin d'une epoch : retient la loss et dit s'il faut s'arrêter là
    fn end_epoch(&mut self, epoch: usize, loss: f32, callback: &mut dyn FnMut(EpochInfo) -> Control) -> Result<bool, ForgeError> {
        if !loss.is_finite() {
            return Err(ForgeError::Diverged { epoch });
        }
        let previous = self.loss_history.last().copied();
        self.loss_history.push(loss);
        if matches!(callback(EpochInfo { epoch, loss }), Control::Stop) {
            return Ok(true);
        }
        Ok(self.tol.zip(previous).is_some_and(|(tol, previous)| previous - loss < tol))
    }

    // Log loss, descente de gradient sur tout le lot, poids nuls au départ
    fn fit_binary(&mut self, x: &[Vec<f32>], y: &[f32], callback: &mut dyn FnMut(EpochInfo) -> Control) -> Result<(), ForgeError> {
        let n_features = x[0].len();
        self.weights = vec![0.0; n_features];
        let n = x.len() as f32;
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

            let mut loss = sum_loss / n;
            // pénalité sous forme proximale : stable quels que soient lr et alpha
            self.penalty.proximal_step(&mut self.weights, grad.iter().map(|g| g / n), self.lr);
            if !self.penalty.is_none() {
                // comme la régression linéaire : la pénalité des poids après ce pas
                loss += self.penalty.value(&self.weights);
            }
            self.bias -= self.lr * (sum_error / n);

            if self.end_epoch(epoch, loss, callback)? {
                break;
            }
        }
        Ok(())
    }

    // Entropie croisée, descente de gradient sur tout le lot, poids nuls au départ
    fn fit_softmax(
        &mut self,
        x: &[Vec<f32>],
        y: &[f32],
        classes: Vec<f32>,
        callback: &mut dyn FnMut(EpochInfo) -> Control,
    ) -> Result<(), ForgeError> {
        let (k, n_features, n) = (classes.len(), x[0].len(), x.len() as f32);
        let target = class_indices(y, &classes);
        self.softmax = Some(Softmax { classes, weights: vec![vec![0.0; n_features]; k], biases: vec![0.0; k] });
        let mut grad = vec![vec![0.0f32; n_features]; k];
        let mut grad_bias = vec![0.0f32; k];
        let (mut z, mut p) = (vec![0.0f32; k], vec![0.0f32; k]);

        for epoch in 1..=self.epoch {
            let Some(model) = &mut self.softmax else { break };
            grad.iter_mut().for_each(|g| g.fill(0.0));
            grad_bias.fill(0.0);
            let mut sum_loss = 0.0f32;
            for (row, &class) in x.iter().zip(&target) {
                sum_loss += model.probabilities(row, &mut z, &mut p) - z[class];
                for (c, (g, gb)) in grad.iter_mut().zip(&mut grad_bias).enumerate() {
                    let e = p[c] - if c == class { 1.0 } else { 0.0 };
                    for (g, v) in g.iter_mut().zip(row) {
                        *g += v * e;
                    }
                    *gb += e;
                }
            }
            let mut loss = sum_loss / n;
            for (w, g) in model.weights.iter_mut().zip(&grad) {
                self.penalty.proximal_step(w, g.iter().map(|g| g / n), self.lr);
            }
            if !self.penalty.is_none() {
                loss += model.weights.iter().map(|w| self.penalty.value(w)).sum::<f32>();
            }
            for (b, g) in model.biases.iter_mut().zip(&grad_bias) {
                *b -= self.lr * (g / n);
            }
            // la loss date d'avant cette mise à jour : elle ne verrait pas des poids perdus ici
            if !model.weights.iter().flatten().chain(&model.biases).all(|w| w.is_finite()) {
                return Err(ForgeError::Diverged { epoch });
            }
            if self.end_epoch(epoch, loss, callback)? {
                break;
            }
        }
        Ok(())
    }

    // Probabilité de la classe 1 pour chaque ligne
    fn probabilities(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        if !self.fitted {
            return Err(ForgeError::NotFitted);
        }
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

    // Probabilité de chaque classe, pour chaque ligne
    fn class_probabilities(&self, model: &Softmax, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        let width = model.weights.first().map_or(0, Vec::len);
        let mut z = vec![0.0; model.classes.len()];
        x.iter()
            .map(|row| {
                if row.len() != width {
                    return Err(ForgeError::LengthMismatch { context: "LogisticRegression::predict", left: row.len(), right: width });
                }
                let mut p = vec![0.0; model.classes.len()];
                model.probabilities(row, &mut z, &mut p);
                Ok(p)
            })
            .collect()
    }
}

impl Model for LogisticRegression {
    fn name(&self) -> &'static str {
        "Logistic Regression"
    }

    fn to_saved(&self) -> Result<SavedModel, ForgeError> {
        if let Some(s) = &self.softmax {
            return Ok(SavedModel::SoftmaxRegression {
                classes: s.classes.clone(),
                weights: s.weights.clone(),
                biases: s.biases.clone(),
            });
        }
        if self.weights.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        Ok(SavedModel::LogisticRegression { weights: self.weights.clone(), bias: self.bias })
    }

    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        self.fit_with_callback(x, y, &mut |_| Control::Continue)
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        if let Some(s) = &self.softmax {
            // égalité : la plus petite classe
            return Ok(self.class_probabilities(s, x)?.iter().map(|p| s.classes[argmax(p)]).collect());
        }
        let proba = self.probabilities(x)?;
        Ok(proba.into_iter().map(|p| if p > 0.5 { 1.0 } else { 0.0 }).collect())
    }

    fn predict_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<f32>>, ForgeError> {
        if self.softmax.is_some() {
            return Ok(None);
        }
        self.probabilities(x).map(Some)
    }

    fn classes(&self) -> &[f32] {
        match &self.softmax {
            Some(s) => &s.classes,
            None if !self.fitted => &[],
            None => &[0.0, 1.0],
        }
    }

    fn predict_class_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<Vec<f32>>>, ForgeError> {
        match &self.softmax {
            Some(s) => self.class_probabilities(s, x).map(Some),
            None => Ok(Some(self.probabilities(x)?.into_iter().map(|p| vec![1.0 - p, p]).collect())),
        }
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
        self.penalty.check("LogisticRegression::fit")?;
        self.loss_history.clear();
        let n_features = x[0].len();

        // Toutes les lignes ont la même largeur : vérifié une fois, pas à chaque epoch
        if let Some(row) = x.iter().find(|row| row.len() != n_features) {
            return Err(ForgeError::LengthMismatch {
                context: "LogisticRegression::fit",
                left: row.len(),
                right: n_features,
            });
        }

        let classes = distinct_classes("LogisticRegression::fit", y)?;
        let y = &class_labels("LogisticRegression::fit", y)?;
        self.forget();
        let result = if is_binary(&classes) { self.fit_binary(x, y, callback) } else { self.fit_softmax(x, y, classes, callback) };
        match result {
            Ok(()) => self.fitted = true,
            // des poids qui ont divergé donneraient des réponses fausses, sans erreur
            Err(_) => self.forget(),
        }
        result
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

    // ---------- plus de deux classes ----------

    /// Trois groupes sur 2 colonnes, étiquetés 1, 2 et 4.
    fn three_groups() -> (Vec<Vec<f32>>, Vec<f32>) {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..36 {
            let (a, b) = ((i * 7 % 11) as f32 / 10.0, (i * 5 % 13) as f32 / 10.0);
            let (cx, cy, class) = [(0.0, 0.0, 1.0), (1.5, 0.3, 2.0), (0.4, 1.8, 4.0)][i % 3];
            x.push(vec![cx + a, cy + b]);
            y.push(class);
        }
        (x, y)
    }

    // Poids d'une descente de gradient écrite avec numpy (mêmes réglages, en f64)
    #[test]
    fn softmax_weights_match_numpy() {
        let (x, y) = three_groups();
        let mut m = LogisticRegression::new(0.5, 200);
        m.fit(&x, &y).unwrap();
        let expected = [[-1.69142, -1.40369], [3.05472, -1.38415], [-1.3633, 2.78784]];
        let close = |a: f32, b: f32| (a - b).abs() < 2e-3;
        assert!(m.class_weights().iter().zip(expected).all(|(w, e)| close(w[0], e[0]) && close(w[1], e[1])), "{:?}", m.class_weights());
        assert!(m.class_biases().iter().zip([3.91193, -1.78082, -2.13111]).all(|(b, e)| close(*b, e)), "{:?}", m.class_biases());
        assert!(close(*m.loss_history().last().unwrap(), 0.08607));
    }

    #[test]
    fn softmax_starts_from_equal_probabilities_and_learns() {
        let (x, y) = three_groups();
        let mut m = LogisticRegression::new(0.5, 3_000);
        m.fit(&x, &y).unwrap();
        assert!((m.loss_history()[0] - 3.0_f32.ln()).abs() < 1e-5);
        assert!(m.loss_history().windows(2).all(|w| w[1] <= w[0] + 1e-5));
        assert_eq!(m.classes(), [1.0, 2.0, 4.0]);
        assert!(m.weights().is_empty() && m.class_weights().len() == 3 && m.class_biases().len() == 3);
        let pred = m.predict(&x).unwrap();
        let hits = pred.iter().zip(&y).filter(|(p, t)| p == t).count();
        assert!(hits >= 33, "{hits}/36");
        let proba = m.predict_class_proba(&x).unwrap().unwrap();
        assert!(proba.iter().all(|p| p.len() == 3 && (p.iter().sum::<f32>() - 1.0).abs() < 1e-5));
        assert!(m.predict_proba(&x).unwrap().is_none());
        assert!(matches!(m.predict(&[vec![1.0]]), Err(ForgeError::LengthMismatch { .. })));
        // réentraîné sur un oui / non, il n'en reste rien
        let (x, y) = separable();
        m.fit(&x, &y).unwrap();
        assert_eq!((m.weights().len(), m.class_weights().len()), (1, 0));
        assert_eq!(m.classes(), [0.0, 1.0]);
        assert!(m.predict_proba(&x).unwrap().is_some());
    }

    #[test]
    fn softmax_ties_go_to_the_smallest_label_and_huge_scores_stay_finite() {
        let m = LogisticRegression::from_class_parts(vec![2.0, 5.0, 9.0], vec![vec![0.0], vec![1e3], vec![1e3]], vec![0.0; 3]);
        assert_eq!(m.predict(&[vec![0.0], vec![1.0], vec![-1.0]]).unwrap(), [2.0, 5.0, 2.0]);
        assert_eq!(m.predict_class_proba(&[vec![1.0]]).unwrap().unwrap(), [[0.0, 0.5, 0.5]]);
    }

    #[test]
    fn softmax_columns_follow_the_classes_whatever_the_labels_are() {
        // mêmes groupes, renommés : 1 -> 10, 2 -> -3, 4 -> 7. Les classes changent d'ordre,
        // chaque groupe doit garder ses probabilités
        let (x, y) = three_groups();
        let renamed: Vec<f32> = y.iter().map(|c| if *c == 1.0 { 10.0 } else if *c == 2.0 { -3.0 } else { 7.0 }).collect();
        let fit = |y: &[f32]| {
            let mut m = LogisticRegression::new(0.5, 200);
            m.fit(&x, y).unwrap();
            m
        };
        let (a, b) = (fit(&y), fit(&renamed));
        assert_eq!(b.classes(), [-3.0, 7.0, 10.0]);
        let (pa, pb) = (a.predict_class_proba(&x).unwrap().unwrap(), b.predict_class_proba(&x).unwrap().unwrap());
        for (p, q) in pa.iter().zip(&pb) {
            assert!([(0, 2), (1, 0), (2, 1)].iter().all(|&(i, j)| (p[i] - q[j]).abs() < 1e-4), "{p:?} {q:?}");
        }
        let hits = b.predict(&x).unwrap().iter().zip(&renamed).filter(|(p, t)| p == t).count();
        assert!(hits >= 33, "{hits}/36");
    }

    #[test]
    fn softmax_scores_beyond_f32_still_give_the_right_class() {
        let m = LogisticRegression::from_class_parts(vec![3.0, 7.0, 10.0], vec![vec![-10.0], vec![0.0], vec![10.0]], vec![0.0; 3]);
        let x = [vec![1e38], vec![-1e38]];
        assert_eq!(m.predict(&x).unwrap(), [10.0, 3.0]);
        let proba = m.predict_class_proba(&x).unwrap().unwrap();
        assert!(proba.iter().flatten().all(|p| p.is_finite()), "{proba:?}");
    }

    #[test]
    fn training_again_after_a_divergence_gives_a_fresh_model() {
        let (good, three) = three_groups();
        let two: Vec<f32> = three.iter().map(|c| f32::from(u8::from(*c == 1.0))).collect();
        let huge: Vec<Vec<f32>> = good.iter().map(|r| r.iter().map(|v| v * 1e30).collect()).collect();
        for y in [two, three] {
            let mut m = LogisticRegression::new(0.5, 200);
            m.lr = 1e10;
            assert!(matches!(m.fit(&huge, &y), Err(ForgeError::Diverged { .. })));
            m.lr = 0.5;
            m.fit(&good, &y).unwrap();
            let mut fresh = LogisticRegression::new(0.5, 200);
            fresh.fit(&good, &y).unwrap();
            assert_eq!(m.predict_class_proba(&good).unwrap(), fresh.predict_class_proba(&good).unwrap());
            assert_eq!((m.classes(), m.loss_history()), (fresh.classes(), fresh.loss_history()));
        }
    }

    #[test]
    fn softmax_reports_weights_lost_at_the_last_epoch() {
        // la loss de la seule epoch est ln(3), mesurée avant que les poids débordent
        let x = [vec![1e30], vec![-1e30], vec![2e30]];
        let mut m = LogisticRegression::new(1e10, 1);
        assert!(matches!(m.fit(&x, &[0.0, 1.0, 2.0]), Err(ForgeError::Diverged { epoch: 1 })));
    }

    #[test]
    fn a_model_that_never_learned_or_diverged_does_not_answer() {
        let silent = |m: &LogisticRegression, what: &str| {
            // aucune ligne, une ligne vide, une ligne normale
            for x in [vec![], vec![vec![]], vec![vec![1.0]]] {
                assert!(matches!(m.predict(&x), Err(ForgeError::NotFitted)), "{what} {x:?}");
                assert!(matches!(m.predict_proba(&x), Err(ForgeError::NotFitted)), "{what} {x:?}");
                assert!(matches!(m.predict_class_proba(&x), Err(ForgeError::NotFitted)), "{what} {x:?}");
            }
            assert!(m.classes().is_empty() && m.weights().is_empty() && m.class_weights().is_empty(), "{what}");
            assert!(matches!(m.to_saved(), Err(ForgeError::NotFitted)), "{what}");
        };
        silent(&LogisticRegression::new(0.1, 5), "jamais entraîné");
        // la ligne à 0 fait apparaître NaN (0 x infini) dès que le poids déborde
        let x = [vec![0.0], vec![1e30], vec![-1e30], vec![2e30]];
        for (y, what) in [([0.0, 1.0, 0.0, 1.0], "oui / non"), ([0.0, 1.0, 0.0, 2.0], "softmax")] {
            let mut m = LogisticRegression::new(1e10, 5);
            // un premier modèle correct : il ne doit pas survivre au second entraînement
            m.fit(&vec![vec![0.0]; 4], &y).unwrap();
            assert!(m.predict(&[vec![1.0]]).is_ok());
            assert!(matches!(m.fit(&x, &y), Err(ForgeError::Diverged { .. })), "{what}");
            silent(&m, what);
        }
    }

    #[test]
    fn softmax_stops_like_the_binary_model() {
        let (x, y) = three_groups();
        let mut m = LogisticRegression::new(0.1, 500);
        m.fit_with_callback(&x, &y, &mut |i| if i.epoch == 7 { Control::Stop } else { Control::Continue }).unwrap();
        assert_eq!(m.loss_history().len(), 7);
        let mut m = LogisticRegression::new(0.1, 5_000).with_tolerance(1e-3);
        m.fit(&x, &y).unwrap();
        assert!((2..5_000).contains(&m.loss_history().len()));
        let huge: Vec<Vec<f32>> = x.iter().map(|r| r.iter().map(|v| v * 1e30).collect()).collect();
        assert!(matches!(LogisticRegression::new(1e10, 50).fit(&huge, &y), Err(ForgeError::Diverged { .. })));
    }

    // ---------- erreurs ----------

    #[test]
    fn a_target_that_is_not_a_class_is_refused() {
        let x: Vec<Vec<f32>> = (0..101).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..101).map(|i| i as f32).collect();
        assert!(matches!(LogisticRegression::new(0.1, 5).fit(&x, &y), Err(ForgeError::TooManyClasses { .. })));
        for bad in [0.5, f32::NAN] {
            let r = LogisticRegression::new(0.1, 5).fit(&x[..2], &[0.0, bad]);
            assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "class label", .. })));
        }
    }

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

    /// 8 lignes, 3 colonnes : y = 2·x0 − x1 + 0.5 + bruit ; x2 ne sert à rien.
    fn sparse_data() -> (Vec<Vec<f32>>, Vec<f32>) {
        let x = [[0.5, 1.0, -0.3], [1.5, -0.5, 0.2], [-1.0, 0.8, 0.1], [2.0, 0.3, -0.2], [-0.5, -1.2, 0.4], [1.0, 1.5, -0.1], [0.0, -0.7, 0.3], [-1.5, 0.2, -0.4]];
        let noise = [0.1, -0.2, 0.05, 0.0, 0.15, -0.1, 0.2, -0.05];
        let y = x.iter().zip(noise).map(|(r, e)| 2.0 * r[0] - r[1] + 0.5 + e).collect();
        (x.map(|r| r.to_vec()).to_vec(), y)
    }

    #[test]
    fn penalised_logistic_matches_sklearn() {
        let (x, y) = sparse_data();
        let y: Vec<f32> = y.iter().map(|v| f32::from(u8::from(*v > 0.5))).collect();
        // scikit-learn 1.8, n = 8 lignes, a = 0.05 : sa perte est C × la somme des pertes
        // + pénalité, la nôtre la moyenne + pénalité. L1 : C = 1 / (a·n), saga ;
        // L2 : C = 1 / (2·a·n) (il pénalise ½‖w‖²), lbfgs
        let cases = [
            (Penalty::L1 { alpha: 0.05 }, [2.5649479, -0.6369055, 0.0], 1.9741150),
            (Penalty::L2 { alpha: 0.05 }, [1.3324464, -0.4777270, 0.1786528], 1.3449852),
        ];
        for (penalty, weights, bias) in cases {
            let mut m = LogisticRegression::new(0.5, 60_000).with_penalty(penalty);
            m.fit(&x, &y).unwrap();
            for (w, e) in m.weights().iter().zip(weights) {
                assert!((w - e).abs() < 2e-3, "{penalty:?} : {:?} != {weights:?}", m.weights());
            }
            assert!((m.bias() - bias).abs() < 2e-3, "{penalty:?} : {}", m.bias());
        }
    }

    #[test]
    fn elastic_net_and_penalised_softmax_match_sklearn() {
        // scikit-learn 1.8, solver saga : elasticnet avec C = 1 / (n·a·(2 − r)) et
        // l1_ratio = r / (2 − r) ; L1 avec C = 1 / (n·a). Biais softmax centrés.
        let (x, y) = sparse_data();
        let close = |got: &[f32], want: &[f32], what: &str| {
            assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 2e-3), "{what} : {got:?} != {want:?}");
        };
        let yb: Vec<f32> = y.iter().map(|v| f32::from(u8::from(*v > 0.5))).collect();
        let mut m = LogisticRegression::new(0.5, 60_000).with_penalty(Penalty::ElasticNet { alpha: 0.05, l1_ratio: 0.5 });
        m.fit(&x, &yb).unwrap();
        close(m.weights(), &[1.6189526, -0.5302587, 0.0], "binaire EN");
        close(&[m.bias()], &[1.4702480], "biais EN");
        assert_eq!(m.weights()[2], 0.0);

        let y3: Vec<f32> = y.iter().map(|v| if *v < 0.0 { 0.0 } else if *v < 2.0 { 1.0 } else { 2.0 }).collect();
        let cases = [
            (Penalty::L1 { alpha: 0.05 }, [[-2.4779520, 0.6446728, 0.0], [0.0, 0.0, 0.0], [2.5206484, -0.5933789, 0.0]], [-0.2658844, 1.6155680, -1.3496836]),
            (Penalty::ElasticNet { alpha: 0.05, l1_ratio: 0.5 }, [[-1.5193013, 0.5184699, 0.0], [0.0, 0.0, 0.0], [1.5334543, -0.4690308, 0.0]], [-0.2309545, 1.0663235, -0.8353691]),
        ];
        for (penalty, weights, biases) in cases {
            let mut m = LogisticRegression::new(0.5, 60_000).with_penalty(penalty);
            m.fit(&x, &y3).unwrap();
            for (got, want) in m.class_weights().iter().zip(weights) {
                close(got, &want, &format!("{penalty:?}"));
            }
            let mean = m.class_biases().iter().sum::<f32>() / 3.0;
            close(&m.class_biases().iter().map(|b| b - mean).collect::<Vec<_>>(), &biases, &format!("{penalty:?} biais"));
            // les zéros de scikit-learn sont des zéros exacts ici aussi
            assert!(m.class_weights()[1].iter().all(|w| *w == 0.0) && m.class_weights().iter().all(|w| w[2] == 0.0), "{:?}", m.class_weights());
        }
    }

    #[test]
    fn a_strong_l1_leaves_only_the_unpenalised_bias() {
        // tous les poids à 0 : le biais seul, au logit de la part de 1 (6 sur 8)
        let (x, y) = sparse_data();
        let yb: Vec<f32> = y.iter().map(|v| f32::from(u8::from(*v > 0.5))).collect();
        for lr in [0.5, 5.0] {
            let mut m = LogisticRegression::new(lr, 20_000).with_penalty(Penalty::L1 { alpha: 3.0 });
            m.fit(&x, &yb).unwrap();
            assert_eq!(m.weights(), &[0.0; 3]);
            assert!((m.bias() - 3.0f32.ln()).abs() < 1e-4, "lr {lr} : {}", m.bias());
            // la loss notée : log loss du biais seul, sans pénalité puisque les poids sont nuls
            let p = 0.75f32;
            let logloss = -(0.75 * p.ln() + 0.25 * (1.0 - p).ln());
            assert!((m.loss_history().last().unwrap() - logloss).abs() < 1e-4);
        }
        // avec une tolérance, l'arrêt vient tôt, et les poids restent nuls
        let mut early = LogisticRegression::new(0.5, 20_000).with_tolerance(1e-7).with_penalty(Penalty::L1 { alpha: 3.0 });
        early.fit(&x, &yb).unwrap();
        assert!(early.loss_history().len() < 20_000 && early.weights() == [0.0; 3], "{}", early.loss_history().len());
    }

    #[test]
    fn each_softmax_class_is_penalised_and_l1_gives_exact_zeros() {
        let (x, y) = sparse_data();
        // trois classes selon y
        let y: Vec<f32> = y.iter().map(|v| if *v < 0.0 { 0.0 } else if *v < 2.0 { 1.0 } else { 2.0 }).collect();
        let fit = |p| {
            let mut m = LogisticRegression::new(0.5, 5_000).with_penalty(p);
            m.fit(&x, &y).unwrap();
            m
        };
        let free = fit(Penalty::None);
        let lasso = fit(Penalty::L1 { alpha: 0.1 });
        let norm = |m: &LogisticRegression| m.class_weights().iter().flatten().map(|w| w.abs()).sum::<f32>();
        assert!(norm(&lasso) < norm(&free), "{} >= {}", norm(&lasso), norm(&free));
        assert!(lasso.class_weights().iter().flatten().any(|w| *w == 0.0), "{:?}", lasso.class_weights());
        // la perte notée comprend la pénalité de chaque classe
        let penalty: f32 = lasso.class_weights().iter().map(|w| Penalty::L1 { alpha: 0.1 }.value(w)).sum();
        assert!(*lasso.loss_history().last().unwrap() > penalty);
        let mut bad = LogisticRegression::new(0.5, 5).with_penalty(Penalty::L1 { alpha: f32::INFINITY });
        assert!(matches!(bad.fit(&x, &y), Err(ForgeError::InvalidParameter { .. })));
    }

    #[test]
    fn a_strong_l2_never_ends_worse_than_zero_weights() {
        // 20 lignes. Un pas explicite multiplie les poids par (1 − 2·lr·l2) : vers −1, ils
        // oscillent et grossissent sans jamais déborder, et `fit` réussit avec un modèle pire
        // que rien. La loss (pénalité comprise) au point optimal ne dépasse jamais celle des
        // poids nuls avec le meilleur biais, elle-même <= ln(nombre de classes).
        let x: Vec<Vec<f32>> = (0..20).map(|i| vec![(i as f32 * 0.7).sin() * 2.0, (i as f32 * 0.3).cos()]).collect();
        let yb: Vec<f32> = x.iter().map(|r| f32::from(u8::from(r[0] + 0.5 * r[1] > 0.2))).collect();
        let y3: Vec<f32> = x.iter().map(|r| if r[0] < -0.7 { 0.0 } else if r[0] < 0.7 { 1.0 } else { 2.0 }).collect();
        for (y, classes) in [(&yb, 2.0f32), (&y3, 3.0)] {
            for (lr, alpha) in [(1.0, 0.9), (1.0, 0.99), (1.0, 1.0), (0.1, 10.0), (0.5, 2.0)] {
                for penalty in [Penalty::L2 { alpha }, Penalty::ElasticNet { alpha, l1_ratio: 0.3 }] {
                    let mut m = LogisticRegression::new(lr, 5_000).with_penalty(penalty);
                    m.fit(&x, y).unwrap();
                    let last = *m.loss_history().last().unwrap();
                    assert!(last <= classes.ln() + 1e-4, "{classes} classes, lr {lr}, {penalty:?} : loss {last}");
                    let weights: Vec<f32> = m.weights().iter().chain(m.class_weights().iter().flatten()).copied().collect();
                    assert!(weights.iter().all(|w| w.abs() < 1.0), "{penalty:?} : {weights:?}");
                }
            }
        }
    }
}