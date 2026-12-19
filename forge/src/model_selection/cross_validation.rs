use crate::{
    parallel::{Parallelism, Step, StopSignal, run_ordered},
    error::error::ForgeError,
    metrics::classification::labels::{class_labels, distinct_classes, is_binary, sorted_unique},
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
    pub(crate) fn from_scores(scoring: Scoring, fold_scores: Vec<f32>) -> Self {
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
    /// Oui / non : part de la classe 1 dans les lignes de test (0 à 1). `None` pour une
    /// régression ou d'autres classes que 0 et 1.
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
/// - classification : `y` doit contenir des nombres entiers ; c'est vérifié avant
///   tout pli (`InvalidParameter` « class label » ou `TooManyClasses` sinon).
pub fn cross_validate<F>(
    factory: F,
    x: &[Vec<f32>],
    y: &[f32],
    cv: &Cv,
    scoring: Option<Scoring>,
) -> Result<CvReport, ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError> + Sync,
{
    let (target, scoring, folds) = prepare(&factory, x, y, cv, scoring, &[])?;
    let (scores, _) = score_folds(&factory, x, &target, &folds, scoring, Parallelism::default(), &mut |_| Control::Continue)?;
    Ok(CvReport::from_scores(scoring, scores))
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
    F: Fn() -> Result<Box<dyn Model>, ForgeError> + Sync,
{
    cross_validate_with_names(factory, x, y, cv, scoring, &[], before_fold, Parallelism::default())
}

/// Comme `cross_validate_detailed`, pour une cible texte : `class_names[i]` est le nom de la
/// classe `i`. Une classe nommée compte même si `y` (les seules lignes d'entraînement,
/// souvent) n'en contient aucune : avec trois noms, on ne note jamais comme un oui / non.
///
/// `parallelism` : combien de plis peuvent s'entraîner en même temps (`cross_validate` et
/// `cross_validate_detailed` prennent tous les cœurs). Le rapport ne dépend pas de ce
/// réglage. `before_fold(done, total)` est toujours appelé sur le thread appelant, dans
/// l'ordre des plis, une fois les `done` premiers plis terminés : mêmes appels, mêmes
/// valeurs que sur un seul thread. Les plis suivants peuvent déjà tourner : après
/// `Control::Stop`, ils sont coupés et oubliés, et le rapport est celui d'un seul thread.
#[allow(clippy::too_many_arguments)]
pub fn cross_validate_with_names<F>(
    factory: F,
    x: &[Vec<f32>],
    y: &[f32],
    cv: &Cv,
    scoring: Option<Scoring>,
    class_names: &[String],
    before_fold: &mut dyn FnMut(usize, usize) -> Control,
    parallelism: Parallelism,
) -> Result<CrossValidationReport, ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError> + Sync,
{
    let (target, scoring, folds) = prepare(&factory, x, y, cv, scoring, class_names)?;
    let (scores, stopped_early) =
        score_folds(&factory, x, &target, &folds, scoring, parallelism, &mut |done| before_fold(done, folds.len()))?;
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
            // la part de « 1 » : seulement pour un oui / non, pas pour deux noms
            positive_share: (target.task == Task::Classification && is_binary(&target.classes) && !target.named)
                .then(|| test.iter().filter(|&&i| target.y[i] == 1.0).count() as f32 / test.len() as f32),
        })
        .collect();
    Ok(CrossValidationReport { scoring, split: cv.resolve(target.task), n_splits: cv.n_splits(), folds, mean, std, stopped_early })
}

// Vérifie les entrées et les réglages, puis calcule les plis : rien n'est entraîné
fn prepare<F>(
    factory: &F,
    x: &[Vec<f32>],
    y: &[f32],
    cv: &Cv,
    scoring: Option<Scoring>,
    class_names: &[String],
) -> Result<(Target, Scoring, Vec<Fold>), ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError> + Sync,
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
    let target = check_setup(CONTEXT, task, scoring, y, class_names)?;
    let folds = cv.split(&target.y, task)?;

    Ok((target, scoring, folds))
}

/// La cible entière, vérifiée : étiquettes arrondies et classes (vides en régression),
/// y compris celles qui ont un nom mais aucune ligne. `named` : une cible texte.
pub(crate) struct Target {
    pub(crate) task: Task,
    pub(crate) y: Vec<f32>,
    pub(crate) classes: Vec<f32>,
    pub(crate) named: bool,
}

/// Vérifications communes à tous les plis (et à tous les candidats d'une
/// recherche sur grille) : métrique de la bonne tâche, étiquettes entières
/// pour la classification.
pub(crate) fn check_setup(
    context: &'static str,
    task: Task,
    scoring: Scoring,
    y: &[f32],
    class_names: &[String],
) -> Result<Target, ForgeError> {
    scoring.check_task(task)?;
    Ok(match task {
        Task::Regression => Target { task, y: y.to_vec(), classes: Vec::new(), named: false },
        Task::Classification => {
            let mut classes = distinct_classes(context, y)?;
            classes.extend((0..class_names.len()).map(|i| i as f32));
            Target { task, y: class_labels(context, y)?, classes: sorted_unique(classes), named: !class_names.is_empty() }
        }
    })
}

/// Un pli : un modèle neuf entraîné sur la partie train, noté sur la partie test. Les
/// lignes du pli sont copiées ici, le temps de ce pli : avec `n` threads, au plus `n`
/// copies existent à la fois.
///
/// L'entraînement s'arrête dès que `stop` est levé (entre deux epochs, pour un modèle
/// qui en a) ; son résultat n'a alors pas de sens et doit être jeté par l'appelant.
pub(crate) fn score_fold<F>(factory: &F, x: &[Vec<f32>], target: &Target, fold: &Fold, scoring: Scoring, stop: &StopSignal) -> Result<f32, ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError>,
{
    let (train_idx, test_idx) = fold;
    let x_train = take_rows(x, train_idx);
    let y_train = take_rows(&target.y, train_idx);
    let x_test = take_rows(x, test_idx);
    let y_test = take_rows(&target.y, test_idx);

    let mut model = factory()?;
    // sans arrêt demandé, exactement `fit` (chaque `fit` est `fit_with_callback` sans arrêt) ;
    // pendant une pause, l'entraînement attend à l'epoch suivante
    model.fit_with_callback(&x_train, &y_train, &mut |_| if stop.hold() { Control::Stop } else { Control::Continue })?;
    let y_pred = model.predict(&x_test)?;
    // les classes de la cible entière : ce pli peut ne pas toutes les contenir
    scoring.score_with_names(&y_test, &y_pred, &target.classes, target.named)
}

/// Cœur de la validation croisée, sur des plis déjà calculés (et une
/// métrique déjà vérifiée) : un modèle neuf par pli, jusqu'à `parallelism`
/// plis à la fois. Les entrées sont supposées valides (`prepare` les vérifie).
///
/// `before_fold(i)` est appelé sur le thread appelant, dans l'ordre, une fois les plis
/// d'avant terminés : comme dans une boucle (voir `run_ordered`). Renvoie les scores des plis terminés, dans l'ordre, et `true` si
/// `Control::Stop` a interrompu la suite. L'erreur est celle du premier pli en échec,
/// comme pour une boucle.
fn score_folds<F>(
    factory: &F,
    x: &[Vec<f32>],
    target: &Target,
    folds: &[Fold],
    scoring: Scoring,
    parallelism: Parallelism,
    before_fold: &mut dyn FnMut(usize) -> Control,
) -> Result<(Vec<f32>, bool), ForgeError>
where
    F: Fn() -> Result<Box<dyn Model>, ForgeError> + Sync,
{
    let mut stopped = false;
    let results = run_ordered(
        &parallelism,
        folds.len(),
        &mut |i, results: &[Option<Result<f32, ForgeError>>]| {
            // un pli d'avant a échoué : c'est son erreur qui sera renvoyée
            if results[..i].iter().any(|r| matches!(r, Some(Err(_)))) {
                return Step::StopFrom(i);
            }
            if matches!(before_fold(i), Control::Stop) {
                stopped = true;
                return Step::StopFrom(i);
            }
            Step::Run
        },
        &|i, stop| score_fold(factory, x, target, &folds[i], scoring, &stop),
    )
    // annulé (`Parallelism::with_cancel`) : rien n'est gardé
    .map_err(|_| ForgeError::Cancelled { context: CONTEXT })?;
    // dans l'ordre des plis : le premier qui manque est celui où tout s'est arrêté
    let mut scores = Vec::with_capacity(folds.len());
    for result in results {
        match result {
            Some(r) => scores.push(r?),
            None => break,
        }
    }
    Ok((scores, stopped))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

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
        let calls = AtomicUsize::new(0);
        let r = cross_validate(
            || {
                if calls.fetch_add(1, SeqCst) + 1 >= 2 {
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
            let calls = AtomicUsize::new(0);
            cross_validate(
                || {
                    calls.fetch_add(1, SeqCst);
                    constant(0.0, Task::Regression)
                },
                &x,
                &y,
                &Cv::KFold(KFold::new(k)),
                Some(Scoring::Mae),
            )
            .unwrap();
            // une sonde (tâche) + un modèle par pli
            assert_eq!(calls.load(SeqCst), k + 1);
        }
    }

    // ---------- étiquettes de classe ----------

    use crate::metrics::classification::labels::CLASS_LABEL_EXPECTED;

    // compte les appels à la factory
    fn counting(calls: &AtomicUsize, value: f32, task: Task) -> Result<Box<dyn Model>, ForgeError> {
        calls.fetch_add(1, SeqCst);
        constant(value, task)
    }

    #[test]
    fn a_target_that_is_not_a_class_is_rejected_before_any_fold() {
        let x: Vec<Vec<f32>> = (0..9).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..9).map(|i| (i % 3) as f32 * 1.25).collect();
        for cv in [Cv::Stratified(StratifiedKFold::new(3)), two_folds(), Cv::default()] {
            for scoring in [None, Some(Scoring::Accuracy), Some(Scoring::F1)] {
                let calls = AtomicUsize::new(0);
                let r = cross_validate(|| counting(&calls, 0.0, Task::Classification), &x, &y, &cv, scoring);
                assert!(
                    matches!(
                        r,
                        Err(ForgeError::InvalidParameter { context: "cross_validate", name: "class label", value, expected })
                            if value == 1.25 && expected == CLASS_LABEL_EXPECTED
                    ),
                    "{r:?}"
                );
                // seule la sonde a été construite
                assert_eq!(calls.load(SeqCst), 1);
            }
        }
    }

    #[test]
    fn three_classes_are_stratified_and_scored_with_macro_averages() {
        let x: Vec<Vec<f32>> = (0..9).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..9).map(|i| (i % 3) as f32).collect();
        let cv = Cv::Auto(KFold::new(3));
        let r = cross_validate_detailed(
            || constant(0.0, Task::Classification),
            &x,
            &y,
            &cv,
            Some(Scoring::Recall),
            &mut |_, _| Control::Continue,
        )
        .unwrap();
        assert_eq!(r.split, SplitKind::Stratified);
        // toujours 0 : rappel 1 pour la classe 0, 0 pour les deux autres
        assert!(r.folds.iter().all(|f| (f.score - 1.0 / 3.0).abs() < 1e-6 && f.positive_share.is_none()), "{r:?}");
    }

    #[test]
    fn a_fold_without_the_third_class_is_not_scored_as_yes_no() {
        // les deux premiers plis ne contiennent que des 0 et des 1
        let x: Vec<Vec<f32>> = (0..6).map(|i| vec![i as f32]).collect();
        let y = [0.0, 1.0, 0.0, 1.0, 2.0, 2.0];
        let cv = Cv::KFold(KFold::new(3));
        let r = cross_validate(|| constant(0.0, Task::Classification), &x, &y, &cv, Some(Scoring::Recall)).unwrap();
        // noté comme un oui / non, le rappel (celui de la classe 1) serait 0
        assert_eq!(r.fold_scores, [0.5, 0.5, 0.0]);
    }

    #[test]
    fn a_class_absent_from_the_training_rows_of_a_fold_still_counts() {
        use crate::classification::knn::KNearestNeighbors;
        // dernier pli : tous les 2 y sont, le modèle n'a appris que des 0 et des 1
        let x: Vec<Vec<f32>> = [0.0, 10.0, 1.0, 11.0, 0.5, 20.0].iter().map(|v| vec![*v]).collect();
        let y = [0.0, 1.0, 0.0, 1.0, 0.0, 2.0];
        let cv = Cv::KFold(KFold::new(3));
        let score = |s| cross_validate(|| Ok(Box::new(KNearestNeighbors::new(1))), &x, &y, &cv, Some(s)).unwrap().fold_scores;
        // classe 1 prédite à tort : précision 0, comme la classe 2 jamais prédite
        assert_eq!(score(Scoring::Precision), [1.0, 1.0, 1.0 / 3.0]);
        assert_eq!(score(Scoring::F1), [1.0, 1.0, 1.0 / 3.0]);
        assert_eq!(score(Scoring::Accuracy), [1.0, 1.0, 0.5]);
    }

    #[test]
    fn non_finite_classification_label_gets_the_class_label_error() {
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
                matches!(r, Err(ForgeError::InvalidParameter { name: "class label", expected, .. }) if expected == CLASS_LABEL_EXPECTED),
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
