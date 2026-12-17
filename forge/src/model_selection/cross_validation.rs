use crate::{
    error::error::ForgeError,
    metrics::classification::confusion_matrix::check_binary_labels,
    model::{
        callback::Control,
        model::{Model, Task},
    },
    model_selection::{
        kfold::{Cv, Fold, SplitKind},
        scoring::Scoring,
    },
};

const CONTEXT: &str = "cross_validate";

/// Résultat d'une validation croisée.
#[derive(Debug, Clone, PartialEq)]
pub struct CvReport {
    pub scoring: Scoring,
    /// Un score par pli, dans l'ordre des plis.
    pub fold_scores: Vec<f32>,
    pub mean: f32,
    /// Écart-type de population (divisé par n, comme numpy / sklearn).
    pub std: f32,
}

impl CvReport {
    fn from_scores(scoring: Scoring, fold_scores: Vec<f32>) -> Self {
        let n = fold_scores.len() as f32;
        let mean = fold_scores.iter().sum::<f32>() / n;
        let var = fold_scores.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / n;
        CvReport { scoring, fold_scores, mean, std: var.sqrt() }
    }
}

/// Un pli terminé : son score et ce qu'il contenait.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldReport {
    pub score: f32,
    /// Lignes d'entraînement / de test du pli.
    pub n_train: usize,
    pub n_test: usize,
    /// Classification : part de la classe 1 dans les lignes de test (0 à 1).
    pub positive_share: Option<f32>,
}

/// Résultat détaillé d'une validation croisée, pli par pli
/// (`cross_validate_detailed`, bloc `CrossValidate`).
#[derive(Debug, Clone, PartialEq)]
pub struct CrossValidationReport {
    pub scoring: Scoring,
    /// Le découpage utilisé : jamais `SplitKind::Auto`.
    pub split: SplitKind,
    /// Nombre de plis prévus (voir `folds` pour ceux qui sont terminés).
    pub n_splits: usize,
    /// Les plis terminés, dans l'ordre.
    pub folds: Vec<FoldReport>,
    /// Moyenne et écart-type de population des plis terminés.
    pub mean: f32,
    pub std: f32,
    /// Arrêtée (`Control::Stop`) avant le dernier pli.
    pub stopped_early: bool,
}

// Copie les lignes choisies
fn take_rows<T: Clone>(data: &[T], idx: &[usize]) -> Vec<T> {
    idx.iter().map(|&i| data[i].clone()).collect()
}

/// Validation croisée : pour chaque pli, un modèle NEUF est construit par
/// `factory`, entraîné sur la partie train et noté sur la partie test.
/// Aucun état ne passe d'un pli à l'autre.
///
/// - `cv` : `Cv::Auto` choisit le découpage stratifié pour un modèle de
///   classification et le k-fold classique pour la régression.
/// - `scoring` : `None` = `Scoring::default_for(task)` (R² / accuracy).
///   Une métrique d'une autre tâche que le modèle renvoie `InvalidConfig`.
/// - classification : `y` doit être binaire (0 / 1) ; c'est vérifié avant
///   tout pli (`InvalidParameter` « class label » sinon).
pub fn cross_validate<F>(
    factory: F,
    x: &[Vec<f32>],
    y: &[f32],
    cv: &Cv,
    scoring: Option<Scoring>,
) -> Result<CvReport, ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError>,
{
    let (_, scoring, folds) = prepare(&factory, x, y, cv, scoring)?;
    cross_validate_folds(factory, x, y, &folds, scoring, &mut || Control::Continue)
}

/// Comme `cross_validate`, avec le détail de chaque pli et la possibilité de
/// s'arrêter en route.
///
/// `before_fold(done, total)` est appelé avant chaque pli. `Control::Stop`
/// garde les plis terminés s'il y en a au moins 2 (`stopped_early`) : en
/// dessous, un écart-type n'a pas de sens, et l'erreur est `Cancelled`.
pub fn cross_validate_detailed<F>(
    factory: F,
    x: &[Vec<f32>],
    y: &[f32],
    cv: &Cv,
    scoring: Option<Scoring>,
    before_fold: &mut dyn FnMut(usize, usize) -> Control,
) -> Result<CrossValidationReport, ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError>,
{
    let (task, scoring, folds) = prepare(&factory, x, y, cv, scoring)?;
    let mut done = 0;
    let (scores, stopped_early) = score_folds(factory, x, y, &folds, scoring, &mut || {
        let answer = before_fold(done, folds.len());
        done += 1;
        answer
    })?;
    if stopped_early && scores.len() < 2 {
        return Err(ForgeError::Cancelled { context: CONTEXT });
    }

    let CvReport { fold_scores, mean, std, .. } = CvReport::from_scores(scoring, scores);
    let folds = fold_scores
        .into_iter()
        .zip(&folds)
        .map(|(score, (train, test))| FoldReport {
            score,
            n_train: train.len(),
            n_test: test.len(),
            positive_share: (task == Task::Classification)
                .then(|| test.iter().filter(|&&i| y[i] == 1.0).count() as f32 / test.len() as f32),
        })
        .collect();
    Ok(CrossValidationReport { scoring, split: cv.resolve(task), n_splits: cv.n_splits(), folds, mean, std, stopped_early })
}

// Vérifie les entrées et les réglages, puis calcule les plis : rien n'est entraîné
fn prepare<F>(
    factory: &F,
    x: &[Vec<f32>],
    y: &[f32],
    cv: &Cv,
    scoring: Option<Scoring>,
) -> Result<(Task, Scoring, Vec<Fold>), ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError>,
{
    if x.is_empty() {
        return Err(ForgeError::EmptyData { context: CONTEXT });
    }
    if x.len() != y.len() {
        return Err(ForgeError::LengthMismatch { context: CONTEXT, left: x.len(), right: y.len() });
    }

    // un modèle « sonde » pour connaître la tâche (il n'est pas entraîné)
    let task = factory()?.task();
    let scoring = scoring.unwrap_or_else(|| Scoring::default_for(task));
    check_setup(CONTEXT, task, scoring, y)?;

    Ok((task, scoring, cv.split(y, task)?))
}

/// Vérifications communes à tous les plis (et à tous les candidats d'une
/// recherche sur grille) : métrique de la bonne tâche, étiquettes binaires
/// pour la classification.
pub(crate) fn check_setup(
    context: &'static str,
    task: Task,
    scoring: Scoring,
    y: &[f32],
) -> Result<(), ForgeError> {
    scoring.check_task(task)?;
    if task == Task::Classification {
        check_binary_labels(context, y)?;
    }
    Ok(())
}

/// Validation croisée sur des plis déjà calculés (voir `score_folds`).
/// `Control::Stop` interrompt la validation : `Cancelled`, rien n'est gardé.
pub(crate) fn cross_validate_folds<F>(
    factory: F,
    x: &[Vec<f32>],
    y: &[f32],
    folds: &[Fold],
    scoring: Scoring,
    before_fold: &mut dyn FnMut() -> Control,
) -> Result<CvReport, ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError>,
{
    let (scores, stopped) = score_folds(factory, x, y, folds, scoring, before_fold)?;
    if stopped {
        return Err(ForgeError::Cancelled { context: CONTEXT });
    }
    Ok(CvReport::from_scores(scoring, scores))
}

/// Cœur de la validation croisée, sur des plis déjà calculés (et une
/// métrique déjà vérifiée) : un modèle neuf par pli. Les entrées sont
/// supposées valides (`prepare` / `GridSearch` les vérifient).
/// `before_fold` est appelé avant chaque pli. Renvoie les scores des plis
/// terminés, et `true` si `Control::Stop` a interrompu la suite.
fn score_folds<F>(
    factory: F,
    x: &[Vec<f32>],
    y: &[f32],
    folds: &[Fold],
    scoring: Scoring,
    before_fold: &mut dyn FnMut() -> Control,
) -> Result<(Vec<f32>, bool), ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError>,
{
    let mut scores = Vec::with_capacity(folds.len());
    for (train_idx, test_idx) in folds {
        if matches!(before_fold(), Control::Stop) {
            return Ok((scores, true));
        }
        let x_train = take_rows(x, train_idx);
        let y_train = take_rows(y, train_idx);
        let x_test = take_rows(x, test_idx);
        let y_test = take_rows(y, test_idx);

        let mut model = factory()?;
        model.fit(&x_train, &y_train)?;
        let y_pred = model.predict(&x_test)?;
        scores.push(scoring.score(&y_test, &y_pred)?);
    }

    Ok((scores, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    use crate::{
        linear::multiple_linear::MultipleLinearRegression,
        model_selection::kfold::{KFold, StratifiedKFold},
    };

    const EPS: f32 = 1e-5;

    // Faux modèle : prédit toujours `value`, n'apprend rien.
    struct Constant {
        value: f32,
        task: Task,
        fitted: bool,
    }

    impl Model for Constant {
        fn fit(&mut self, _x: &[Vec<f32>], _y: &[f32]) -> Result<(), ForgeError> {
            // un modèle neuf à chaque pli : jamais entraîné deux fois
            assert!(!self.fitted, "modèle réutilisé entre deux plis");
            self.fitted = true;
            Ok(())
        }
        fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
            if !self.fitted {
                return Err(ForgeError::NotFitted);
            }
            Ok(vec![self.value; x.len()])
        }
        fn name(&self) -> &'static str {
            "Constant"
        }
        fn task(&self) -> Task {
            self.task
        }
    }

    fn constant(value: f32, task: Task) -> Result<Box<dyn Model>, ForgeError> {
        Ok(Box::new(Constant { value, task, fitted: false }))
    }

    // 4 lignes ; 2 plis consécutifs : test {0, 1} puis test {2, 3}
    fn four_rows() -> (Vec<Vec<f32>>, Vec<f32>) {
        let x = (0..4).map(|i| vec![i as f32]).collect();
        (x, vec![1.0, 1.0, 3.0, 3.0])
    }

    fn two_folds() -> Cv {
        Cv::KFold(KFold::new(2))
    }

    // ---------- scores, moyenne, écart-type ----------

    #[test]
    fn mean_and_std_are_hand_computed_mae() {
        // prédit 0 : MAE pli 1 = 1, pli 2 = 3 -> moyenne 2, écart-type 1
        let (x, y) = four_rows();
        let r = cross_validate(|| constant(0.0, Task::Regression), &x, &y, &two_folds(), Some(Scoring::Mae))
            .unwrap();
        assert_eq!(r.scoring, Scoring::Mae);
        assert_eq!(r.fold_scores, vec![1.0, 3.0]);
        assert!((r.mean - 2.0).abs() < EPS);
        assert!((r.std - 1.0).abs() < EPS);
    }

    #[test]
    fn mean_and_std_are_hand_computed_mse_three_folds() {
        // 6 lignes, 3 plis ; prédit 0 ; y = [1,1,2,2,4,4] -> MSE 1, 4, 16
        // moyenne 7, variance de population ((36 + 9 + 81) / 3) = 42
        let x: Vec<Vec<f32>> = (0..6).map(|i| vec![i as f32]).collect();
        let y = [1.0, 1.0, 2.0, 2.0, 4.0, 4.0];
        let r = cross_validate(
            || constant(0.0, Task::Regression),
            &x,
            &y,
            &Cv::KFold(KFold::new(3)),
            Some(Scoring::Mse),
        )
        .unwrap();
        assert_eq!(r.fold_scores, vec![1.0, 4.0, 16.0]);
        assert!((r.mean - 7.0).abs() < EPS);
        assert!((r.std - 42.0f32.sqrt()).abs() < 1e-4);
    }

    #[test]
    fn one_score_per_fold() {
        let x: Vec<Vec<f32>> = (0..20).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..20).map(|i| i as f32).collect();
        for k in [2, 4, 5, 10] {
            let r = cross_validate(
                || constant(0.0, Task::Regression),
                &x,
                &y,
                &Cv::KFold(KFold::new(k).with_shuffle(1)),
                Some(Scoring::Mae),
            )
            .unwrap();
            assert_eq!(r.fold_scores.len(), k);
        }
    }

    #[test]
    fn default_scoring_follows_the_task() {
        let (x, y) = four_rows();
        let r = cross_validate(|| constant(2.0, Task::Regression), &x, &y, &two_folds(), None);
        // R² sur un pli de test constant ({1, 1}) : erreur
        assert!(matches!(r, Err(ForgeError::ConstantTarget { .. })));

        let yc = [0.0, 1.0, 0.0, 1.0];
        let r = cross_validate(
            || constant(1.0, Task::Classification),
            &x,
            &yc,
            &Cv::Stratified(StratifiedKFold::new(2)),
            None,
        )
        .unwrap();
        assert_eq!(r.scoring, Scoring::Accuracy);
        assert_eq!(r.fold_scores, vec![0.5, 0.5]);
    }

    #[test]
    fn real_model_scores_well_on_a_line() {
        let x: Vec<Vec<f32>> = (0..20).map(|i| vec![i as f32 / 10.0]).collect();
        let y: Vec<f32> = x.iter().map(|r| 2.0 * r[0] + 1.0).collect();
        let r = cross_validate(
            || Ok(Box::new(MultipleLinearRegression::new(0.1, 2_000)) as Box<dyn Model>),
            &x,
            &y,
            &Cv::default(),
            None,
        )
        .unwrap();
        assert_eq!(r.scoring, Scoring::R2);
        assert_eq!(r.fold_scores.len(), 5);
        assert!(r.mean > 0.99, "{r:?}");
    }

    // ---------- détail par pli ----------

    // 3 plis consécutifs ; prédit toujours 1
    fn detailed(
        y: &[f32],
        task: Task,
        scoring: Scoring,
        before: &mut dyn FnMut(usize, usize) -> Control,
    ) -> Result<CrossValidationReport, ForgeError> {
        let x: Vec<Vec<f32>> = (0..y.len()).map(|i| vec![i as f32]).collect();
        cross_validate_detailed(|| constant(1.0, task), &x, y, &Cv::KFold(KFold::new(3)), Some(scoring), before)
    }

    #[test]
    fn detailed_report_describes_every_fold() {
        let y = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut calls = Vec::new();
        let r = detailed(&y, Task::Classification, Scoring::Accuracy, &mut |done, total| {
            calls.push((done, total));
            Control::Continue
        })
        .unwrap();
        assert_eq!(calls, vec![(0, 3), (1, 3), (2, 3)]);
        assert_eq!((r.split, r.n_splits, r.stopped_early), (SplitKind::KFold, 3, false));
        // plis de test : {1, 1, 1}, {0, 0}, {0, 1}
        let sizes: Vec<_> = r.folds.iter().map(|f| (f.n_train, f.n_test)).collect();
        assert_eq!(sizes, vec![(4, 3), (5, 2), (5, 2)]);
        let shares: Vec<_> = r.folds.iter().map(|f| f.positive_share.unwrap()).collect();
        assert_eq!(shares, vec![1.0, 0.0, 0.5]);
        assert_eq!(r.folds.iter().map(|f| f.score).collect::<Vec<_>>(), vec![1.0, 0.0, 0.5]);
        assert!((r.mean - 0.5).abs() < EPS);
        assert!((r.std - (1.0f32 / 6.0).sqrt()).abs() < EPS);
    }

    #[test]
    fn detailed_regression_has_no_class_share_and_matches_cross_validate() {
        let y = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0];
        let x: Vec<Vec<f32>> = (0..6).map(|i| vec![i as f32]).collect();
        let r = detailed(&y, Task::Regression, Scoring::Mae, &mut |_, _| Control::Continue).unwrap();
        let plain =
            cross_validate(|| constant(1.0, Task::Regression), &x, &y, &Cv::KFold(KFold::new(3)), Some(Scoring::Mae)).unwrap();
        assert!(r.folds.iter().all(|f| f.positive_share.is_none()));
        assert_eq!(r.folds.iter().map(|f| f.score).collect::<Vec<_>>(), plain.fold_scores);
        assert_eq!((r.mean, r.std), (plain.mean, plain.std));
    }

    #[test]
    fn stop_keeps_at_least_two_folds_or_cancels() {
        let y = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0];
        let stop_at = |n: usize| {
            detailed(&y, Task::Regression, Scoring::Mae, &mut |done, _| {
                if done == n { Control::Stop } else { Control::Continue }
            })
        };
        for n in [0, 1] {
            assert!(matches!(stop_at(n), Err(ForgeError::Cancelled { context: "cross_validate" })), "{n}");
        }
        let r = stop_at(2).unwrap();
        assert!(r.stopped_early);
        assert_eq!((r.folds.len(), r.n_splits), (2, 3));
        // |1 - 1|, |2 - 1| puis |3 - 1|, |5 - 1| : moyenne de 0.5 et 3
        assert!((r.mean - 1.75).abs() < EPS);
    }

    // ---------- erreurs ----------

    #[test]
    fn empty_input_returns_error() {
        let r = cross_validate(|| constant(0.0, Task::Regression), &[], &[], &two_folds(), None);
        assert!(matches!(r, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn length_mismatch_returns_error() {
        let (x, _) = four_rows();
        let r = cross_validate(|| constant(0.0, Task::Regression), &x, &[1.0, 2.0], &two_folds(), None);
        assert!(matches!(r, Err(ForgeError::LengthMismatch { left: 4, right: 2, .. })));
    }

    #[test]
    fn wrong_task_metric_returns_invalid_config() {
        let (x, y) = four_rows();
        let r = cross_validate(|| constant(0.0, Task::Regression), &x, &y, &two_folds(), Some(Scoring::Accuracy));
        assert!(matches!(r, Err(ForgeError::InvalidConfig { .. })));
        let r = cross_validate(
            || constant(0.0, Task::Classification),
            &x,
            &[0.0, 1.0, 0.0, 1.0],
            &two_folds(),
            Some(Scoring::Mae),
        );
        assert!(matches!(r, Err(ForgeError::InvalidConfig { .. })));
    }

    #[test]
    fn factory_error_is_propagated() {
        let (x, y) = four_rows();
        let r = cross_validate(
            || Err(ForgeError::InvalidParameter { context: "test", name: "lr", value: -1.0, expected: "> 0" }),
            &x,
            &y,
            &two_folds(),
            None,
        );
        assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "lr", .. })));
    }

    #[test]
    fn factory_error_after_probe_is_propagated() {
        // la sonde réussit, le 2e appel (1er pli) échoue
        let (x, y) = four_rows();
        let calls = Cell::new(0);
        let r = cross_validate(
            || {
                calls.set(calls.get() + 1);
                if calls.get() >= 2 {
                    Err(ForgeError::NotFitted)
                } else {
                    constant(0.0, Task::Regression)
                }
            },
            &x,
            &y,
            &two_folds(),
            Some(Scoring::Mae),
        );
        assert!(matches!(r, Err(ForgeError::NotFitted)));
    }

    #[test]
    fn constant_test_fold_with_r2_returns_error() {
        // pli de test {0, 1} = [5, 5] : R² non défini
        let x: Vec<Vec<f32>> = (0..4).map(|i| vec![i as f32]).collect();
        let y = [5.0, 5.0, 1.0, 2.0];
        let r = cross_validate(|| constant(0.0, Task::Regression), &x, &y, &two_folds(), Some(Scoring::R2));
        assert!(matches!(r, Err(ForgeError::ConstantTarget { .. })));
    }

    #[test]
    fn invalid_n_splits_returns_error() {
        let (x, y) = four_rows();
        let r = cross_validate(
            || constant(0.0, Task::Regression),
            &x,
            &y,
            &Cv::KFold(KFold::new(5)),
            Some(Scoring::Mae),
        );
        assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "n_splits", .. })));
    }

    // ---------- un modèle neuf par pli ----------

    #[test]
    fn factory_is_called_n_splits_plus_one_times() {
        let x: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..10).map(|i| i as f32).collect();
        for k in [2, 5] {
            let calls = Cell::new(0);
            cross_validate(
                || {
                    calls.set(calls.get() + 1);
                    constant(0.0, Task::Regression)
                },
                &x,
                &y,
                &Cv::KFold(KFold::new(k)),
                Some(Scoring::Mae),
            )
            .unwrap();
            // une sonde (tâche) + un modèle par pli
            assert_eq!(calls.get(), k + 1);
        }
    }

    // ---------- classification binaire uniquement ----------

    use crate::metrics::classification::confusion_matrix::BINARY_LABEL_EXPECTED;

    // compte les appels à la factory
    fn counting(calls: &Cell<usize>, value: f32, task: Task) -> Result<Box<dyn Model>, ForgeError> {
        calls.set(calls.get() + 1);
        constant(value, task)
    }

    #[test]
    fn three_class_target_is_rejected_before_any_fold() {
        let x: Vec<Vec<f32>> = (0..9).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..9).map(|i| (i % 3) as f32).collect();
        for cv in [Cv::Stratified(StratifiedKFold::new(3)), two_folds(), Cv::default()] {
            for scoring in [None, Some(Scoring::Accuracy), Some(Scoring::F1)] {
                let calls = Cell::new(0);
                let r = cross_validate(|| counting(&calls, 0.0, Task::Classification), &x, &y, &cv, scoring);
                assert!(
                    matches!(
                        r,
                        Err(ForgeError::InvalidParameter { context: "cross_validate", name: "class label", value, expected })
                            if value == 2.0 && expected == BINARY_LABEL_EXPECTED
                    ),
                    "{r:?}"
                );
                // seule la sonde a été construite
                assert_eq!(calls.get(), 1);
            }
        }
    }

    #[test]
    fn non_finite_classification_label_gets_the_binary_error() {
        // vérifié avant StratifiedKFold (qui aurait dit « a finite value »)
        let (x, _) = four_rows();
        for bad in [f32::NAN, f32::INFINITY] {
            let r = cross_validate(
                || constant(0.0, Task::Classification),
                &x,
                &[0.0, 1.0, bad, 1.0],
                &Cv::Stratified(StratifiedKFold::new(2)),
                None,
            );
            assert!(
                matches!(r, Err(ForgeError::InvalidParameter { name: "class label", expected, .. }) if expected == BINARY_LABEL_EXPECTED),
                "{bad} : {r:?}"
            );
        }
    }

    #[test]
    fn wrong_task_metric_is_reported_before_labels() {
        // métrique de régression sur un classifieur et y à 3 classes : InvalidConfig d'abord
        let (x, _) = four_rows();
        let r = cross_validate(|| constant(0.0, Task::Classification), &x, &[0.0, 1.0, 2.0, 1.0], &two_folds(), Some(Scoring::Mae));
        assert!(matches!(r, Err(ForgeError::InvalidConfig { .. })), "{r:?}");
    }

    #[test]
    fn regression_target_outside_zero_one_is_accepted() {
        let (x, y) = four_rows(); // y = [1, 1, 3, 3]
        let y: Vec<f32> = y.iter().map(|v| v * 10.0).collect();
        let r = cross_validate(|| constant(0.0, Task::Regression), &x, &y, &two_folds(), Some(Scoring::Mae)).unwrap();
        assert_eq!(r.fold_scores, vec![10.0, 30.0]);
    }

    #[test]
    fn classification_n_splits_and_r2_errors_are_unchanged() {
        // classe 1 : 2 lignes < 3 plis stratifiés
        let x: Vec<Vec<f32>> = (0..6).map(|i| vec![i as f32]).collect();
        let r = cross_validate(
            || constant(0.0, Task::Classification),
            &x,
            &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            &Cv::Stratified(StratifiedKFold::new(3)),
            None,
        );
        assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "n_splits", .. })), "{r:?}");

        // R² sur un pli de test constant : message explicite
        let y = [5.0, 5.0, 1.0, 2.0];
        let e = cross_validate(|| constant(0.0, Task::Regression), &x[..4], &y, &two_folds(), None).unwrap_err();
        assert!(matches!(e, ForgeError::ConstantTarget { .. }));
        assert!(e.to_string().contains("r2 : the target is constant"), "{e}");
    }
}
