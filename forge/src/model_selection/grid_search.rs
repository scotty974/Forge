use std::fmt;

use crate::{
    error::error::ForgeError,
    model::{
        callback::{Control, EpochInfo},
        model::Model,
    },
    parallel::{Parallelism, Step, run_ordered},
    model_selection::{
        cross_validation::{CvReport, check_setup, score_fold},
        kfold::{Cv, SplitKind},
        scoring::{Scoring, task_name},
    },
};

/// Valeur d'un hyperparamètre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParamValue {
    F32(f32),
    Usize(usize),
}

impl fmt::Display for ParamValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParamValue::F32(v) => write!(f, "{v}"),
            ParamValue::Usize(v) => write!(f, "{v}"),
        }
    }
}

/// Un jeu d'hyperparamètres (un candidat de la grille), dans l'ordre de la grille.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Params {
    values: Vec<(&'static str, ParamValue)>,
}

impl Params {
    pub fn new() -> Self {
        Params { values: Vec::new() }
    }

    /// Ajoute (ou remplace) un paramètre.
    pub fn set(&mut self, name: &'static str, value: ParamValue) {
        match self.values.iter_mut().find(|(n, _)| *n == name) {
            Some((_, v)) => *v = value,
            None => self.values.push((name, value)),
        }
    }

    pub fn get(&self, name: &str) -> Option<ParamValue> {
        self.values.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
    }

    pub fn iter(&self) -> impl Iterator<Item = &(&'static str, ParamValue)> {
        self.values.iter()
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Lit un paramètre f32 (un `Usize` est converti).
    pub fn get_f32(&self, name: &'static str) -> Result<f32, ForgeError> {
        match self.get(name) {
            Some(ParamValue::F32(v)) => Ok(v),
            Some(ParamValue::Usize(v)) => Ok(v as f32),
            None => Err(missing_param(name)),
        }
    }

    /// Lit un paramètre entier (un `F32` est refusé).
    pub fn get_usize(&self, name: &'static str) -> Result<usize, ForgeError> {
        match self.get(name) {
            Some(ParamValue::Usize(v)) => Ok(v),
            Some(ParamValue::F32(v)) => Err(ForgeError::InvalidParameter {
                context: "Params::get_usize",
                name,
                value: v,
                expected: "an integer parameter",
            }),
            None => Err(missing_param(name)),
        }
    }
}

impl fmt::Display for Params {
    /// « alpha=0.1, k=3 »
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (name, value)) in self.values.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{name}={value}")?;
        }
        Ok(())
    }
}

fn missing_param(name: &'static str) -> ForgeError {
    ForgeError::InvalidConfig {
        context: "Params",
        reason: format!("missing parameter '{name}'"),
    }
}

/// Grille d'hyperparamètres : une liste de valeurs par nom.
/// Les candidats sont le produit cartésien, le DERNIER paramètre variant le
/// plus vite (comme des boucles imbriquées dans l'ordre d'ajout).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParamGrid {
    entries: Vec<(&'static str, Vec<ParamValue>)>,
}

impl ParamGrid {
    pub fn new() -> Self {
        ParamGrid { entries: Vec::new() }
    }

    pub fn add(mut self, name: &'static str, values: Vec<ParamValue>) -> Self {
        self.entries.push((name, values));
        self
    }

    pub fn add_f32(self, name: &'static str, values: &[f32]) -> Self {
        self.add(name, values.iter().map(|&v| ParamValue::F32(v)).collect())
    }

    pub fn add_usize(self, name: &'static str, values: &[usize]) -> Self {
        self.add(name, values.iter().map(|&v| ParamValue::Usize(v)).collect())
    }

    pub fn entries(&self) -> &[(&'static str, Vec<ParamValue>)] {
        &self.entries
    }

    /// Tous les candidats. Erreur si la grille est vide, si une liste de
    /// valeurs est vide ou si un nom apparaît deux fois.
    pub fn candidates(&self) -> Result<Vec<Params>, ForgeError> {
        const CONTEXT: &str = "ParamGrid::candidates";
        if self.entries.is_empty() {
            return Err(ForgeError::InvalidConfig {
                context: CONTEXT,
                reason: "the parameter grid is empty".to_string(),
            });
        }
        for (i, (name, values)) in self.entries.iter().enumerate() {
            if values.is_empty() {
                return Err(ForgeError::InvalidConfig {
                    context: CONTEXT,
                    reason: format!("parameter '{name}' has no value to try"),
                });
            }
            if self.entries[..i].iter().any(|(n, _)| n == name) {
                return Err(ForgeError::DuplicateColumn {
                    context: CONTEXT,
                    name: name.to_string(),
                });
            }
        }

        let mut out = vec![Params::new()];
        for (name, values) in &self.entries {
            let mut next = Vec::with_capacity(out.len() * values.len());
            for base in &out {
                for &value in values {
                    let mut p = base.clone();
                    p.set(name, value);
                    next.push(p);
                }
            }
            out = next;
        }
        Ok(out)
    }
}

/// Score d'un candidat. `report` vaut None si sa validation croisée a échoué
/// (modèle qui diverge, k trop grand pour un pli...) : `error` dit pourquoi.
/// `error` vaut aussi « mean score is NaN » si le rapport existe mais que sa
/// moyenne n'est pas un nombre. Un candidat en échec ne peut pas être le meilleur.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateResult {
    pub params: Params,
    pub report: Option<CvReport>,
    pub error: Option<String>,
}

impl CandidateResult {
    /// Score moyen, s'il existe et est un nombre.
    pub fn mean(&self) -> Option<f32> {
        self.report.as_ref().map(|r| r.mean).filter(|m| !m.is_nan())
    }
}

/// Bilan de la recherche (sans le modèle ré-entraîné).
#[derive(Debug, Clone, PartialEq)]
pub struct GridSearchReport {
    pub scoring: Scoring,
    /// Le découpage utilisé : jamais `SplitKind::Auto`.
    pub split: SplitKind,
    pub n_splits: usize,
    /// Les candidats évalués, dans l'ordre de `ParamGrid::candidates` : tous,
    /// sauf si la recherche a été arrêtée (`stopped_early`), auquel cas seuls
    /// ceux dont la validation croisée est allée au bout y figurent.
    pub candidates: Vec<CandidateResult>,
    /// Nombre de candidats de la grille (évalués ou non).
    pub n_candidates: usize,
    /// La recherche a été arrêtée (`Control::Stop` sur un `SearchEvent::Training`)
    /// avant d'avoir évalué tous les candidats.
    pub stopped_early: bool,
    pub best_index: usize,
    pub best_params: Params,
    /// Score moyen (valeur brute) du meilleur candidat.
    pub best_score: f32,
}

/// Ce que la recherche raconte pendant qu'elle travaille (`fit_with_events`).
pub enum SearchEvent {
    /// Un entraînement de validation croisée (un candidat, un pli) va
    /// commencer : `done` entraînements sur `total` (candidats × plis) sont
    /// déjà faits ou sautés. Répondre `Control::Stop` arrête la recherche :
    /// seuls les candidats déjà évalués sur tous leurs plis sont gardés, et
    /// le meilleur d'entre eux est ré-entraîné. S'il n'y en a aucun : `Cancelled`,
    /// ou l'erreur du premier candidat en échec s'il y en a déjà eu un.
    ///
    /// Un dernier événement `done == total` est envoyé juste avant le
    /// ré-entraînement final ; sa réponse est ignorée.
    Training { done: usize, total: usize },
    /// Une epoch du ré-entraînement final (pas celles des plis). `Stop`
    /// arrête seulement ce ré-entraînement, comme pour un bloc modèle.
    Epoch(EpochInfo),
}

pub struct GridSearchResult {
    pub report: GridSearchReport,
    /// Meilleur modèle ré-entraîné sur toutes les données (si `refit`).
    pub best_model: Option<Box<dyn Model>>,
}

/// Recherche sur grille avec validation croisée.
///
/// `factory` construit un modèle neuf (non entraîné) à partir d'un candidat ;
/// elle est appelée une fois pour connaître la tâche (premier candidat
/// constructible), puis pour chaque pli de chaque candidat, puis une
/// dernière fois pour le ré-entraînement du meilleur.
///
/// Les réglages communs (métrique, étiquettes entières en classification,
/// découpage en plis) sont vérifiés avant tout candidat : leur erreur est
/// renvoyée immédiatement. Les plis sont calculés une seule fois et partagés
/// par tous les candidats. Si tous les candidats échouent, l'erreur
/// d'origine du premier en échec est renvoyée.
pub struct GridSearch<F>
where
    F: Fn(&Params) -> Result<Box<dyn Model>, ForgeError> + Sync,
{
    grid: ParamGrid,
    factory: F,
    cv: Cv,
    scoring: Option<Scoring>,
    refit: bool,
    class_names: Vec<String>,
    parallelism: Parallelism,
}

impl<F> GridSearch<F>
where
    F: Fn(&Params) -> Result<Box<dyn Model>, ForgeError> + Sync,
{
    /// Par défaut : `Cv::default()` (5 plis mélangés, stratifiés si
    /// classification), métrique par défaut de la tâche, refit activé.
    pub fn new(grid: ParamGrid, factory: F) -> Self {
        GridSearch { grid, factory, cv: Cv::default(), scoring: None, refit: true, class_names: Vec::new(), parallelism: Parallelism::default() }
    }

    /// Combien d'entraînements (un pli d'un candidat) peuvent tourner en même temps : tous
    /// les cœurs par défaut. Le rapport et le modèle final n'en dépendent pas.
    pub fn with_parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;
        self
    }

    pub fn with_cv(mut self, cv: Cv) -> Self {
        self.cv = cv;
        self
    }

    pub fn with_scoring(mut self, scoring: Scoring) -> Self {
        self.scoring = Some(scoring);
        self
    }

    pub fn with_refit(mut self, refit: bool) -> Self {
        self.refit = refit;
        self
    }

    /// Cible texte : les noms de ses classes, qui comptent même sans aucune ligne
    /// (voir `cross_validate_with_names`). Sans effet si vide.
    pub fn with_class_names(mut self, names: &[String]) -> Self {
        self.class_names = names.to_vec();
        self
    }

    pub fn fit(&self, x: &[Vec<f32>], y: &[f32]) -> Result<GridSearchResult, ForgeError> {
        self.fit_with_callback(x, y, &mut |_| Control::Continue)
    }

    /// Comme `fit` ; `callback` ne reçoit que les epochs du ré-entraînement
    /// final (pas celles des plis).
    pub fn fit_with_callback(
        &self,
        x: &[Vec<f32>],
        y: &[f32],
        callback: &mut dyn FnMut(EpochInfo) -> Control,
    ) -> Result<GridSearchResult, ForgeError> {
        self.fit_with_events(x, y, &mut |event| match event {
            SearchEvent::Epoch(info) => callback(info),
            SearchEvent::Training { .. } => Control::Continue,
        })
    }

    /// Comme `fit`, en racontant la progression (voir `SearchEvent`) : un
    /// événement avant chaque entraînement de pli, puis les epochs du
    /// ré-entraînement final. Permet d'afficher « entraînement 12 / 45 » et
    /// d'arrêter la recherche entre deux entraînements.
    pub fn fit_with_events(
        &self,
        x: &[Vec<f32>],
        y: &[f32],
        on_event: &mut dyn FnMut(SearchEvent) -> Control,
    ) -> Result<GridSearchResult, ForgeError> {
        const CONTEXT: &str = "GridSearch::fit";
        if x.is_empty() {
            return Err(ForgeError::EmptyData { context: CONTEXT });
        }
        if x.len() != y.len() {
            return Err(ForgeError::LengthMismatch { context: CONTEXT, left: x.len(), right: y.len() });
        }

        let candidates = self.grid.candidates()?;

        // tâche : celle du premier candidat constructible (modèle « sonde »,
        // non entraîné). Si aucun ne l'est, l'erreur du premier est renvoyée.
        let mut first_build_error = None;
        let mut task = None;
        for p in &candidates {
            match (self.factory)(p) {
                Ok(model) => {
                    task = Some(model.task());
                    break;
                }
                Err(e) => {
                    first_build_error.get_or_insert(e);
                }
            }
        }
        let Some(task) = task else {
            return Err(first_build_error.unwrap_or_else(|| ForgeError::InvalidConfig {
                context: CONTEXT,
                reason: "no candidate could build a model".to_string(),
            }));
        };

        // réglages communs à tous les candidats : vérifiés une seule fois,
        // avant la boucle ; l'erreur d'origine est renvoyée telle quelle
        // (métrique d'une autre tâche, étiquettes non entières, n_splits
        // invalide, classe trop petite pour la stratification...)
        let scoring = self.scoring.unwrap_or_else(|| Scoring::default_for(task));
        let target = check_setup(CONTEXT, task, scoring, y, &self.class_names)?;
        let folds = self.cv.split(&target.y, task)?;

        let n_candidates = candidates.len();
        let n_folds = folds.len();
        let total = n_candidates * n_folds;
        // le candidat pendant lequel la recherche a été arrêtée
        let mut stopped_at: Option<usize> = None;

        // un modèle du candidat `c`, de la tâche de la recherche
        let build = |c: usize| {
            let model = (self.factory)(&candidates[c])?;
            // une factory maison pourrait mélanger les tâches
            if model.task() != task {
                return Err(ForgeError::InvalidConfig {
                    context: CONTEXT,
                    reason: format!(
                        "candidate builds a {} model but the search does {}",
                        task_name(model.task()),
                        task_name(task)
                    ),
                });
            }
            Ok(model)
        };

        // un travail par pli de chaque candidat : le travail `j` est le pli `j % n_folds`
        // du candidat `j / n_folds`. Les décisions (et donc les événements) arrivent ici,
        // dans l'ordre, une fois tous les travaux d'avant finis : exactement comme une
        // boucle, avec `done = j`, quel que soit le nombre de threads.
        let mut scores = run_ordered(
            &self.parallelism,
            total,
            &mut |j, results: &[Option<Result<f32, ForgeError>>]| {
                let first = j - j % n_folds;
                // un pli d'avant du même candidat a échoué : ses plis restants sont sautés
                if results[first..j].iter().any(|r| matches!(r, Some(Err(_)))) {
                    return Step::Skip;
                }
                if matches!(on_event(SearchEvent::Training { done: j, total }), Control::Stop) {
                    stopped_at = Some(j / n_folds);
                    // le candidat interrompu n'est pas gardé ; les candidats d'avant le sont
                    return Step::StopFrom(first);
                }
                Step::Run
            },
            &|j, stop| score_fold(&|| build(j / n_folds), x, &target, &folds[j % n_folds], scoring, &stop),
        )
        // annulé (`Parallelism::with_cancel`) : rien n'est gardé
        .map_err(|_| ForgeError::Cancelled { context: CONTEXT })?
        .into_iter();

        let mut results = Vec::with_capacity(n_candidates);
        let mut best: Option<(usize, f32)> = None;
        // erreur du premier candidat en échec, renvoyée si aucun ne réussit
        let mut first_error: Option<ForgeError> = None;
        for (i, params) in candidates.into_iter().enumerate() {
            // candidat interrompu en cours de route : il n'est pas gardé, ni ceux d'après
            if stopped_at == Some(i) {
                break;
            }
            // ses plis, dans l'ordre : le premier en échec donne l'erreur du candidat, et
            // ceux d'après ont été sautés
            let mut fold_scores = Vec::with_capacity(n_folds);
            let mut outcome = Ok(());
            for _ in 0..n_folds {
                match scores.next().flatten() {
                    Some(Ok(score)) if outcome.is_ok() => fold_scores.push(score),
                    Some(Err(e)) if outcome.is_ok() => outcome = Err(e),
                    _ => debug_assert!(outcome.is_err(), "a fold of a finished candidate is missing"),
                }
            }
            let result = match outcome {
                Ok(()) => {
                    let report = CvReport::from_scores(scoring, fold_scores);
                    let error = report.mean.is_nan().then(|| "mean score is NaN".to_string());
                    CandidateResult { params, report: Some(report), error }
                }
                Err(e) => {
                    let text = e.to_string();
                    first_error.get_or_insert(e);
                    CandidateResult { params, report: None, error: Some(text) }
                }
            };
            if let Some(mean) = result.mean() {
                // égalité : on garde le premier candidat
                if best.is_none_or(|(_, b)| scoring.is_better(mean, b)) {
                    best = Some((i, mean));
                }
            }
            results.push(result);
        }

        let Some((best_index, best_score)) = best else {
            // arrêtée avant qu'un candidat soit allé au bout : rien à garder
            if stopped_at.is_some() && first_error.is_none() {
                return Err(ForgeError::Cancelled { context: CONTEXT });
            }
            // tous en échec : l'erreur d'origine du premier ; s'il n'y en a
            // aucune, c'est que tous les scores moyens sont NaN
            return Err(first_error.unwrap_or_else(|| ForgeError::InvalidConfig {
                context: CONTEXT,
                reason: "every candidate has a NaN mean score".to_string(),
            }));
        };
        let best_params = results[best_index].params.clone();

        // fin des plis : le ré-entraînement commence (réponse ignorée)
        on_event(SearchEvent::Training { done: total, total });

        let best_model = if self.refit {
            let mut model = (self.factory)(&best_params)?;
            model.fit_with_callback(x, y, &mut |info| on_event(SearchEvent::Epoch(info)))?;
            Some(model)
        } else {
            None
        };

        Ok(GridSearchResult {
            report: GridSearchReport {
                scoring,
                split: self.cv.resolve(task),
                n_splits: self.cv.n_splits(),
                candidates: results,
                n_candidates,
                stopped_early: stopped_at.is_some(),
                best_index,
                best_params,
                best_score,
            },
            best_model,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        classification::knn::KNearestNeighbors, model_selection::search_space::SearchSpace,
    };

    // deux nuages séparés : x < 10 -> classe 0, x >= 10 -> classe 1
    fn blobs() -> (Vec<Vec<f32>>, Vec<f32>) {
        let x: Vec<Vec<f32>> = (0..20).map(|i| vec![i as f32]).collect();
        let y = (0..20).map(|i| if i < 10 { 0.0 } else { 1.0 }).collect();
        (x, y)
    }

    #[test]
    fn candidates_are_the_cartesian_product() {
        let grid = ParamGrid::new().add_f32("a", &[1.0, 2.0]).add_usize("b", &[3, 4, 5]);
        let c = grid.candidates().unwrap();
        assert_eq!(c.len(), 6);
        assert_eq!(c[0].to_string(), "a=1, b=3");
        assert_eq!(c[1].to_string(), "a=1, b=4");
        assert_eq!(c[5].to_string(), "a=2, b=5");
    }

    #[test]
    fn empty_grid_and_empty_values_are_rejected() {
        assert!(ParamGrid::new().candidates().is_err());
        assert!(ParamGrid::new().add_f32("a", &[]).candidates().is_err());
    }

    #[test]
    fn knn_search_picks_a_working_k_and_refits() {
        let (x, y) = blobs();
        let space = SearchSpace::KNearestNeighbors { k: vec![1, 3, 15] };
        let result = GridSearch::new(space.param_grid(), |p| space.build(p))
            .with_cv(Cv::Auto(crate::model_selection::kfold::KFold::new(4).with_shuffle(1)))
            .fit(&x, &y)
            .unwrap();

        assert_eq!(result.report.scoring, Scoring::Accuracy);
        assert_eq!(result.report.candidates.len(), 3);
        assert!(result.report.best_score >= 0.9);
        let model = result.best_model.unwrap();
        assert_eq!(model.predict(&[vec![0.0], vec![19.0]]).unwrap(), vec![0.0, 1.0]);
    }

    // (« plus bas = mieux » pour MAE / MSE / RMSE : voir
    // error_metrics_pick_the_lowest_score, qui connaît l'indice attendu)

    #[test]
    fn failing_candidates_are_recorded_not_fatal() {
        let (x, y) = blobs();
        // k = 100 > lignes d'entraînement : ce candidat échoue, k = 1 gagne
        let grid = ParamGrid::new().add_usize("k", &[100, 1]);
        let result = GridSearch::new(grid, |p| {
            Ok(Box::new(KNearestNeighbors::new(p.get_usize("k")?)) as Box<dyn Model>)
        })
        .fit(&x, &y)
        .unwrap();
        assert!(result.report.candidates[0].error.is_some());
        assert_eq!(result.report.best_index, 1);
    }

    use crate::{
        model::model::Task,
        model_selection::kfold::{KFold, StratifiedKFold},
    };
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    // ---------- faux modèle ----------

    // Prédit x[0] + offset (offset = paramètre « offset » du candidat).
    // Sur y = x, l'erreur vaut exactement |offset| : on sait d'avance qui gagne.
    // `fail` = 1 : fit renvoie une erreur. `epochs` : nombre d'epochs envoyées
    // au callback par fit_with_callback. `fail_on_rows` : fit échoue s'il
    // reçoit exactement ce nombre de lignes (sert à faire échouer le refit).
    struct Shifted {
        offset: f32,
        task: Task,
        fail: bool,
        epochs: usize,
        fail_on_rows: Option<usize>,
    }

    impl Model for Shifted {
        fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
            self.fit_with_callback(x, y, &mut |_| Control::Continue)
        }
        fn fit_with_callback(
            &mut self,
            x: &[Vec<f32>],
            _y: &[f32],
            callback: &mut dyn FnMut(EpochInfo) -> Control,
        ) -> Result<(), ForgeError> {
            if self.fail || self.fail_on_rows == Some(x.len()) {
                return Err(ForgeError::Diverged { epoch: 1 });
            }
            for epoch in 1..=self.epochs {
                if matches!(callback(EpochInfo { epoch, loss: 0.0 }), Control::Stop) {
                    break;
                }
            }
            Ok(())
        }
        fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
            Ok(x.iter().map(|r| r[0] + self.offset).collect())
        }
        fn name(&self) -> &'static str {
            "Shifted"
        }
        fn task(&self) -> Task {
            self.task
        }
    }

    fn shifted(p: &Params) -> Result<Box<dyn Model>, ForgeError> {
        Ok(Box::new(Shifted {
            offset: p.get_f32("offset")?,
            task: Task::Regression,
            fail: p.get("fail").is_some_and(|v| v == ParamValue::Usize(1)),
            epochs: p.get("epochs").map_or(Ok(0), |_| p.get_usize("epochs"))?,
            fail_on_rows: None,
        }))
    }

    // y = x sur 12 points (non constant dans chaque pli)
    fn identity() -> (Vec<Vec<f32>>, Vec<f32>) {
        let x: Vec<Vec<f32>> = (0..12).map(|i| vec![i as f32]).collect();
        let y = (0..12).map(|i| i as f32).collect();
        (x, y)
    }

    fn offsets(values: &[f32]) -> ParamGrid {
        ParamGrid::new().add_f32("offset", values)
    }

    fn three_folds() -> Cv {
        Cv::KFold(KFold::new(3).with_shuffle(5))
    }

    // ---------- Params ----------

    #[test]
    fn params_set_replaces_and_keeps_order() {
        let mut p = Params::new();
        assert!(p.is_empty());
        p.set("a", ParamValue::F32(1.0));
        p.set("b", ParamValue::Usize(2));
        p.set("a", ParamValue::F32(5.0));
        assert_eq!(p.len(), 2);
        assert_eq!(p.get("a"), Some(ParamValue::F32(5.0)));
        assert_eq!(p.get("z"), None);
        assert_eq!(p.to_string(), "a=5, b=2");
        let names: Vec<&str> = p.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, vec!["a", "b"]);
    }

    #[test]
    fn params_display() {
        let mut p = Params::new();
        assert_eq!(p.to_string(), "");
        p.set("alpha", ParamValue::F32(0.1));
        p.set("k", ParamValue::Usize(3));
        assert_eq!(p.to_string(), "alpha=0.1, k=3");
    }

    #[test]
    fn params_typed_getters() {
        let mut p = Params::new();
        p.set("lr", ParamValue::F32(0.5));
        p.set("k", ParamValue::Usize(3));
        assert_eq!(p.get_f32("lr").unwrap(), 0.5);
        // un entier peut se lire en f32
        assert_eq!(p.get_f32("k").unwrap(), 3.0);
        assert_eq!(p.get_usize("k").unwrap(), 3);
        // un f32 ne se lit pas en entier
        assert!(matches!(p.get_usize("lr"), Err(ForgeError::InvalidParameter { name: "lr", .. })));
        // paramètre absent
        assert!(matches!(p.get_f32("x"), Err(ForgeError::InvalidConfig { .. })));
        assert!(matches!(p.get_usize("x"), Err(ForgeError::InvalidConfig { .. })));
    }

    // ---------- ParamGrid ----------

    #[test]
    fn candidates_order_last_param_fastest_three_params() {
        let grid = ParamGrid::new()
            .add_usize("a", &[1, 2])
            .add_usize("b", &[3, 4])
            .add_f32("c", &[0.5, 1.5, 2.5]);
        let c = grid.candidates().unwrap();
        assert_eq!(c.len(), 12);
        let text: Vec<String> = c.iter().map(|p| p.to_string()).collect();
        assert_eq!(text[0], "a=1, b=3, c=0.5");
        assert_eq!(text[1], "a=1, b=3, c=1.5");
        assert_eq!(text[3], "a=1, b=4, c=0.5");
        assert_eq!(text[6], "a=2, b=3, c=0.5");
        assert_eq!(text[11], "a=2, b=4, c=2.5");
        // tous différents
        for (i, t) in text.iter().enumerate() {
            assert!(!text[..i].contains(t), "candidat en double : {t}");
        }
    }

    #[test]
    fn single_param_grid() {
        let c = ParamGrid::new().add_usize("k", &[1, 3, 5]).candidates().unwrap();
        assert_eq!(c.len(), 3);
        assert_eq!(c[2].get_usize("k").unwrap(), 5);
    }

    #[test]
    fn empty_grid_or_value_list_is_invalid_config() {
        assert!(matches!(ParamGrid::new().candidates(), Err(ForgeError::InvalidConfig { .. })));
        assert!(matches!(
            ParamGrid::new().add_f32("a", &[1.0]).add_usize("b", &[]).candidates(),
            Err(ForgeError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn duplicate_param_name_is_rejected() {
        let grid = ParamGrid::new().add_f32("a", &[1.0]).add_usize("a", &[2]);
        assert!(matches!(
            grid.candidates(),
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "a"
        ));
    }

    // ---------- choix du meilleur ----------

    #[test]
    fn r2_picks_the_highest_score() {
        // meilleur = offset 0 (R² = 1), placé au milieu
        let (x, y) = identity();
        let result = GridSearch::new(offsets(&[5.0, 0.0, 2.0]), shifted)
            .with_cv(three_folds())
            .with_refit(false)
            .fit(&x, &y)
            .unwrap();
        let r = &result.report;
        assert_eq!(r.scoring, Scoring::R2);
        assert_eq!(r.best_index, 1);
        assert_eq!(r.best_params.get_f32("offset").unwrap(), 0.0);
        assert!((r.best_score - 1.0).abs() < 1e-6);
        assert_eq!(r.best_score, r.candidates[1].mean().unwrap());
    }

    #[test]
    fn error_metrics_pick_the_lowest_score() {
        let (x, y) = identity();
        for scoring in [Scoring::Mae, Scoring::Mse, Scoring::Rmse] {
            let result = GridSearch::new(offsets(&[5.0, 0.5, 2.0]), shifted)
                .with_cv(three_folds())
                .with_scoring(scoring)
                .with_refit(false)
                .fit(&x, &y)
                .unwrap();
            let r = &result.report;
            assert_eq!(r.scoring, scoring);
            assert_eq!(r.best_index, 1, "{}", scoring.name());
            // valeurs brutes : MAE = 0.5, MSE = 0.25, RMSE = 0.5
            let expected = match scoring {
                Scoring::Mse => 0.25,
                _ => 0.5,
            };
            assert!((r.best_score - expected).abs() < 1e-5, "{} : {}", scoring.name(), r.best_score);
            // le pire candidat a bien un score plus grand
            assert!(r.candidates[0].mean().unwrap() > r.best_score);
        }
    }

    #[test]
    fn ties_keep_the_first_candidate() {
        let (x, y) = identity();
        // +1 et -1 : même erreur
        for scoring in [Scoring::R2, Scoring::Mae] {
            let result = GridSearch::new(offsets(&[3.0, 1.0, -1.0]), shifted)
                .with_cv(three_folds())
                .with_scoring(scoring)
                .with_refit(false)
                .fit(&x, &y)
                .unwrap();
            assert_eq!(result.report.best_index, 1, "{}", scoring.name());
        }
    }

    #[test]
    fn report_lists_every_candidate_in_grid_order() {
        let (x, y) = identity();
        let grid = ParamGrid::new().add_f32("offset", &[1.0, 2.0]).add_usize("epochs", &[0, 1, 2]);
        let result = GridSearch::new(grid.clone(), shifted)
            .with_cv(three_folds())
            .with_refit(false)
            .fit(&x, &y)
            .unwrap();
        let r = &result.report;
        assert_eq!(r.n_splits, 3);
        assert_eq!(r.candidates.len(), 6);
        let expected = grid.candidates().unwrap();
        for (c, p) in r.candidates.iter().zip(&expected) {
            assert_eq!(&c.params, p);
            assert!(c.error.is_none());
            assert_eq!(c.report.as_ref().unwrap().fold_scores.len(), 3);
        }
    }

    // ---------- échecs ----------

    #[test]
    fn failing_candidates_are_recorded_and_never_best() {
        let (x, y) = identity();
        // le candidat parfait (offset 0) échoue : le meilleur restant est offset 1
        let grid = ParamGrid::new()
            .add_f32("offset", &[0.0, 1.0, 4.0])
            .add_usize("fail", &[1, 0]);
        let result = GridSearch::new(grid, shifted).with_cv(three_folds()).fit(&x, &y).unwrap();
        let r = &result.report;
        // ordre : (0,fail) (0,ok) (1,fail) (1,ok) (4,fail) (4,ok)
        for (i, c) in r.candidates.iter().enumerate() {
            if i % 2 == 0 {
                assert!(c.report.is_none() && c.error.is_some(), "{}", c.params);
                assert_eq!(c.mean(), None);
            } else {
                assert!(c.report.is_some() && c.error.is_none(), "{}", c.params);
            }
        }
        assert_eq!(r.best_index, 1);
        assert_eq!(r.best_params.to_string(), "offset=0, fail=0");
    }

    #[test]
    fn factory_error_for_some_candidates_is_recorded() {
        let (x, y) = identity();
        // offset négatif refusé par la factory
        let factory = |p: &Params| -> Result<Box<dyn Model>, ForgeError> {
            let o = p.get_f32("offset")?;
            if o < 0.0 {
                return Err(ForgeError::InvalidParameter { context: "test", name: "offset", value: o, expected: ">= 0" });
            }
            shifted(p)
        };
        let result = GridSearch::new(offsets(&[-1.0, 2.0, 1.0]), factory)
            .with_cv(three_folds())
            .fit(&x, &y)
            .unwrap();
        assert!(result.report.candidates[0].error.is_some());
        assert_eq!(result.report.best_index, 2);
        // la métrique par défaut vient du premier candidat constructible
        assert_eq!(result.report.scoring, Scoring::R2);
    }

    #[test]
    fn all_candidates_failing_returns_first_original_error() {
        let (x, y) = identity();
        let grid = ParamGrid::new().add_f32("offset", &[0.0, 1.0]).add_usize("fail", &[1]);
        let r = GridSearch::new(grid, shifted).with_cv(three_folds()).fit(&x, &y);
        assert!(matches!(r, Err(ForgeError::Diverged { epoch: 1 })));
    }

    #[test]
    fn no_buildable_candidate_returns_factory_error() {
        let (x, y) = identity();
        let factory = |_: &Params| -> Result<Box<dyn Model>, ForgeError> { Err(ForgeError::NotFitted) };
        let r = GridSearch::new(offsets(&[0.0]), factory).fit(&x, &y);
        assert!(matches!(r, Err(ForgeError::NotFitted)));
    }

    #[test]
    fn wrong_task_scoring_fails_every_candidate() {
        let (x, y) = identity();
        let r = GridSearch::new(offsets(&[0.0, 1.0]), shifted)
            .with_cv(three_folds())
            .with_scoring(Scoring::Accuracy)
            .fit(&x, &y);
        assert!(matches!(r, Err(ForgeError::InvalidConfig { .. })));
    }

    #[test]
    fn empty_or_mismatched_input_and_bad_grid_return_errors() {
        let (x, y) = identity();
        assert!(matches!(
            GridSearch::new(offsets(&[0.0]), shifted).fit(&[], &[]),
            Err(ForgeError::EmptyData { .. })
        ));
        assert!(matches!(
            GridSearch::new(offsets(&[0.0]), shifted).fit(&x, &y[..5]),
            Err(ForgeError::LengthMismatch { .. })
        ));
        assert!(matches!(
            GridSearch::new(ParamGrid::new(), shifted).fit(&x, &y),
            Err(ForgeError::InvalidConfig { .. })
        ));
    }

    // ---------- refit ----------

    #[test]
    fn refit_false_gives_no_model() {
        let (x, y) = identity();
        let result = GridSearch::new(offsets(&[0.0]), shifted)
            .with_cv(three_folds())
            .with_refit(false)
            .fit(&x, &y)
            .unwrap();
        assert!(result.best_model.is_none());
    }

    #[test]
    fn refit_model_uses_best_params_and_predicts_well() {
        // vraie régression ridge sur une droite propre : alpha 0 doit gagner
        let x: Vec<Vec<f32>> = (0..30).map(|i| vec![i as f32 / 10.0]).collect();
        let y: Vec<f32> = x.iter().map(|r| 2.0 * r[0] + 1.0).collect();
        let space = SearchSpace::MultipleLinearRegression {
            lr: vec![0.1],
            epochs: vec![1_000],
            alpha: vec![1.0, 0.0, 0.5],
            l1_ratio: None,
            tol: None,
        };
        for scoring in [Scoring::R2, Scoring::Mae, Scoring::Rmse] {
            let result = GridSearch::new(space.param_grid(), |p| space.build(p))
                .with_cv(Cv::Auto(KFold::new(3).with_shuffle(0)))
                .with_scoring(scoring)
                .fit(&x, &y)
                .unwrap();
            assert_eq!(result.report.best_params.get_f32("alpha").unwrap(), 0.0, "{}", scoring.name());
            let model = result.best_model.unwrap();
            let p = model.predict(&[vec![0.5], vec![2.5]]).unwrap();
            assert!((p[0] - 2.0).abs() < 0.05 && (p[1] - 6.0).abs() < 0.05, "{p:?}");
        }
    }

    #[test]
    fn refit_trains_on_all_rows() {
        // KNN k = 1 ré-entraîné sur tout : prédire les points d'entraînement rend y
        let (x, y) = blobs();
        let space = SearchSpace::KNearestNeighbors { k: vec![1] };
        let result = GridSearch::new(space.param_grid(), |p| space.build(p))
            .with_cv(Cv::Auto(KFold::new(5)))
            .fit(&x, &y)
            .unwrap();
        assert_eq!(result.best_model.unwrap().predict(&x).unwrap(), y);
    }

    #[test]
    fn refit_failure_is_returned() {
        // réussit en validation croisée (fit sur 8 des 12 lignes) mais pas
        // sur toutes : seul le refit voit 12 lignes et échoue
        let (x, y) = identity();
        let factory = |p: &Params| -> Result<Box<dyn Model>, ForgeError> {
            Ok(Box::new(Shifted {
                offset: p.get_f32("offset")?,
                task: Task::Regression,
                fail: false,
                epochs: 0,
                fail_on_rows: Some(x.len()),
            }))
        };
        let refit_off = GridSearch::new(offsets(&[0.0]), factory)
            .with_cv(three_folds())
            .with_refit(false)
            .fit(&x, &y);
        assert!(refit_off.is_ok());
        let r = GridSearch::new(offsets(&[0.0]), factory).with_cv(three_folds()).fit(&x, &y);
        assert!(matches!(r, Err(ForgeError::Diverged { .. })));
    }

    // ---------- callback ----------

    #[test]
    fn callback_only_receives_refit_epochs() {
        let (x, y) = identity();
        // chaque pli « fait » 4 epochs, le refit aussi : 4 attendues, pas 4 * (3 + 1)
        let grid = ParamGrid::new().add_f32("offset", &[0.0, 1.0]).add_usize("epochs", &[4]);
        let mut seen = Vec::new();
        GridSearch::new(grid, shifted)
            .with_cv(three_folds())
            .fit_with_callback(&x, &y, &mut |info| {
                seen.push(info.epoch);
                Control::Continue
            })
            .unwrap();
        assert_eq!(seen, vec![1, 2, 3, 4]);
    }

    #[test]
    fn callback_with_real_model_counts_refit_epochs() {
        let x: Vec<Vec<f32>> = (0..12).map(|i| vec![i as f32 / 10.0]).collect();
        let y: Vec<f32> = x.iter().map(|r| 3.0 * r[0]).collect();
        let space = SearchSpace::MultipleLinearRegression {
            lr: vec![0.1, 0.05],
            epochs: vec![7],
            alpha: vec![0.0],
            l1_ratio: None,
            tol: None,
        };
        let mut count = 0;
        GridSearch::new(space.param_grid(), |p| space.build(p))
            .with_cv(Cv::Auto(KFold::new(3)))
            .fit_with_callback(&x, &y, &mut |_| {
                count += 1;
                Control::Continue
            })
            .unwrap();
        assert_eq!(count, 7);
    }

    #[test]
    fn no_callback_without_refit() {
        let (x, y) = identity();
        let grid = ParamGrid::new().add_f32("offset", &[0.0]).add_usize("epochs", &[4]);
        let mut count = 0;
        GridSearch::new(grid, shifted)
            .with_cv(three_folds())
            .with_refit(false)
            .fit_with_callback(&x, &y, &mut |_| {
                count += 1;
                Control::Continue
            })
            .unwrap();
        assert_eq!(count, 0);
    }

    // ---------- déterminisme et découpage ----------

    #[test]
    fn same_seed_same_report_different_seed_different_folds() {
        let x: Vec<Vec<f32>> = (0..30).map(|i| vec![i as f32 / 10.0]).collect();
        let y: Vec<f32> = x.iter().map(|r| (r[0] * 3.0).sin()).collect();
        let space = SearchSpace::MultipleLinearRegression {
            lr: vec![0.1],
            epochs: vec![50],
            alpha: vec![0.0, 0.3],
            l1_ratio: None,
            tol: None,
        };
        let run = |seed| {
            GridSearch::new(space.param_grid(), |p| space.build(p))
                .with_cv(Cv::Auto(KFold::new(3).with_shuffle(seed)))
                .with_refit(false)
                .fit(&x, &y)
                .unwrap()
                .report
        };
        assert_eq!(run(7), run(7));
        let (a, b) = (run(7), run(8));
        assert_ne!(
            a.candidates[0].report.as_ref().unwrap().fold_scores,
            b.candidates[0].report.as_ref().unwrap().fold_scores
        );
    }

    #[test]
    fn default_cv_is_stratified_for_classification() {
        // 20 zéros puis 5 uns, 5 plis sans mélange. KFold classique : le
        // dernier pli de test ne contient que les 5 uns, absents du train,
        // donc KNN k=1 s'y trompe partout (score 0). Cv::Auto stratifie :
        // chaque pli a 1 un et le score reste parfait.
        let x: Vec<Vec<f32>> = (0..25).map(|i| vec![if i < 20 { i as f32 } else { 100.0 + i as f32 }]).collect();
        let y: Vec<f32> = (0..25).map(|i| if i < 20 { 0.0 } else { 1.0 }).collect();
        let space = SearchSpace::KNearestNeighbors { k: vec![1] };
        let fold_scores = |cv: Cv| {
            let result = GridSearch::new(space.param_grid(), |p| space.build(p))
                .with_cv(cv)
                .with_refit(false)
                .fit(&x, &y)
                .unwrap();
            result.report.candidates[0].report.as_ref().unwrap().fold_scores.clone()
        };
        assert_eq!(fold_scores(Cv::KFold(KFold::new(5))), vec![1.0, 1.0, 1.0, 1.0, 0.0]);
        assert_eq!(fold_scores(Cv::Auto(KFold::new(5))), vec![1.0; 5]);

        // Cv::default (Auto, mélangé) : 5 plis stratifiés, score parfait
        let result = GridSearch::new(space.param_grid(), |p| space.build(p)).fit(&x, &y).unwrap();
        assert_eq!(result.report.n_splits, 5);
        assert_eq!(result.report.best_score, 1.0);

        // stratifié explicite avec une classe trop petite : erreur d'origine
        let r = GridSearch::new(space.param_grid(), |p| space.build(p))
            .with_cv(Cv::Stratified(StratifiedKFold::new(6)))
            .fit(&x, &y);
        assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "n_splits", .. })));
    }

    #[test]
    fn explicit_scoring_overrides_default_for_classification() {
        let (x, y) = blobs();
        let space = SearchSpace::KNearestNeighbors { k: vec![1, 3] };
        let result = GridSearch::new(space.param_grid(), |p| space.build(p))
            .with_cv(Cv::Auto(KFold::new(4).with_shuffle(1)))
            .with_scoring(Scoring::F1)
            .with_refit(false)
            .fit(&x, &y)
            .unwrap();
        assert_eq!(result.report.scoring, Scoring::F1);
        assert_eq!(result.report.candidates[0].report.as_ref().unwrap().scoring, Scoring::F1);
    }

    #[test]
    fn factory_calls_per_candidate() {
        // 1 sonde (tâche) + n_candidats * n_splits + refit
        let (x, y) = identity();
        let calls = AtomicUsize::new(0);
        let factory = |p: &Params| {
            calls.fetch_add(1, SeqCst);
            shifted(p)
        };
        GridSearch::new(offsets(&[0.0, 1.0, 2.0]), factory)
            .with_cv(three_folds())
            .with_scoring(Scoring::Mae)
            .fit(&x, &y)
            .unwrap();
        assert_eq!(calls.load(SeqCst), 1 + 3 * 3 + 1);
    }

    #[test]
    fn real_ridge_model_ranks_alpha_correctly_on_r2() {
        // y = 2x + 1 : plus alpha est grand, plus le poids est rétréci, pire est le R²
        let x: Vec<Vec<f32>> = (0..30).map(|i| vec![i as f32 / 10.0]).collect();
        let y: Vec<f32> = x.iter().map(|r| 2.0 * r[0] + 1.0).collect();
        let space = SearchSpace::MultipleLinearRegression {
            lr: vec![0.1],
            epochs: vec![500],
            alpha: vec![2.0, 0.5, 0.0],
            l1_ratio: None,
            tol: None,
        };
        let result = GridSearch::new(space.param_grid(), |p| space.build(p))
            .with_cv(Cv::Auto(KFold::new(3).with_shuffle(4)))
            .with_refit(false)
            .fit(&x, &y)
            .unwrap();
        let means: Vec<f32> = result.report.candidates.iter().map(|c| c.mean().unwrap()).collect();
        assert!(means[0] < means[1] && means[1] < means[2], "{means:?}");
        assert_eq!(result.report.best_index, 2);
    }

    // ---------- réglages communs : échec immédiat ----------

    use crate::metrics::classification::labels::CLASS_LABEL_EXPECTED;

    // factory Shifted qui compte ses appels
    fn counted<'a>(calls: &'a AtomicUsize) -> impl Fn(&Params) -> Result<Box<dyn Model>, ForgeError> + 'a {
        move |p| {
            calls.fetch_add(1, SeqCst);
            shifted(p)
        }
    }

    // factory KNN qui compte ses appels
    fn counted_knn<'a>(calls: &'a AtomicUsize) -> impl Fn(&Params) -> Result<Box<dyn Model>, ForgeError> + 'a {
        move |p| {
            calls.fetch_add(1, SeqCst);
            Ok(Box::new(KNearestNeighbors::new(p.get_usize("k")?)) as Box<dyn Model>)
        }
    }

    #[test]
    fn three_classes_are_searched_and_refitted() {
        let x: Vec<Vec<f32>> = (0..30).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..30).map(|i| (i / 10) as f32).collect();
        for scoring in [Scoring::Accuracy, Scoring::Precision, Scoring::Recall, Scoring::F1] {
            let calls = AtomicUsize::new(0);
            // k = toutes les lignes d'entraînement d'un pli : toujours la même réponse
            let r = GridSearch::new(ParamGrid::new().add_usize("k", &[20, 1]), counted_knn(&calls))
                .with_cv(Cv::Auto(KFold::new(3).with_shuffle(2)))
                .with_scoring(scoring)
                .fit(&x, &y)
                .unwrap();
            assert_eq!((r.report.best_index, r.report.split), (1, SplitKind::Stratified));
            assert!(r.report.best_score > 0.8, "{} : {}", scoring.name(), r.report.best_score);
            let model = r.best_model.unwrap();
            assert_eq!(model.classes(), [0.0, 1.0, 2.0]);
            assert_eq!(model.predict(&x).unwrap(), y);
        }
    }

    #[test]
    fn a_target_that_is_not_a_class_fails_fast() {
        let x: Vec<Vec<f32>> = (0..30).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..30).map(|i| (i / 10) as f32 * 1.25).collect();
        for scoring in [None, Some(Scoring::Accuracy), Some(Scoring::Precision), Some(Scoring::Recall), Some(Scoring::F1)] {
            let calls = AtomicUsize::new(0);
            let mut search = GridSearch::new(ParamGrid::new().add_usize("k", &[1, 3, 5]), counted_knn(&calls))
                .with_cv(Cv::Auto(KFold::new(3).with_shuffle(2)));
            if let Some(s) = scoring {
                search = search.with_scoring(s);
            }
            let r = search.fit(&x, &y);
            assert!(
                matches!(
                    r,
                    Err(ForgeError::InvalidParameter { context: "GridSearch::fit", name: "class label", value, expected })
                        if value == 1.25 && expected == CLASS_LABEL_EXPECTED
                ),
                "{:?}",
                r.err()
            );
            assert_eq!(calls.load(SeqCst), 1, "seule la sonde est construite");
        }
    }

    #[test]
    fn bad_n_splits_fails_fast_with_the_original_error() {
        let (x, y) = identity();
        for k in [1, 0, 13] {
            let calls = AtomicUsize::new(0);
            let r = GridSearch::new(offsets(&[0.0, 1.0]), counted(&calls))
                .with_cv(Cv::KFold(KFold::new(k)))
                .fit(&x, &y);
            assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "n_splits", .. })), "k = {k} : {:?}", r.err());
            assert_eq!(calls.load(SeqCst), 1, "k = {k}");
        }
    }

    #[test]
    fn too_small_stratified_class_fails_fast() {
        // blobs : 10 lignes par classe, 11 plis stratifiés impossibles
        let (x, y) = blobs();
        for cv in [Cv::Stratified(StratifiedKFold::new(11)), Cv::Auto(KFold::new(11))] {
            let calls = AtomicUsize::new(0);
            let r = GridSearch::new(ParamGrid::new().add_usize("k", &[1, 3]), counted_knn(&calls))
                .with_cv(cv)
                .fit(&x, &y);
            assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "n_splits", .. })), "{:?}", r.err());
            assert_eq!(calls.load(SeqCst), 1);
        }
    }

    #[test]
    fn wrong_task_metric_fails_fast() {
        let (x, y) = identity();
        let calls = AtomicUsize::new(0);
        let r = GridSearch::new(offsets(&[0.0, 1.0, 2.0]), counted(&calls))
            .with_cv(three_folds())
            .with_scoring(Scoring::F1)
            .fit(&x, &y);
        assert!(matches!(r, Err(ForgeError::InvalidConfig { context: "Scoring::check_task", .. })), "{:?}", r.err());
        assert_eq!(calls.load(SeqCst), 1);

        let (x, y) = blobs();
        let calls = AtomicUsize::new(0);
        let r = GridSearch::new(ParamGrid::new().add_usize("k", &[1]), counted_knn(&calls))
            .with_scoring(Scoring::Mae)
            .fit(&x, &y);
        assert!(matches!(r, Err(ForgeError::InvalidConfig { .. })), "{:?}", r.err());
        assert_eq!(calls.load(SeqCst), 1);
    }

    // ---------- tous en échec / NaN ----------

    // Shifted : offset négatif refusé par la factory, `fail` = 1 fait échouer fit
    fn picky(p: &Params) -> Result<Box<dyn Model>, ForgeError> {
        let o = p.get_f32("offset")?;
        if o < 0.0 {
            return Err(ForgeError::InvalidParameter { context: "test", name: "offset", value: o, expected: ">= 0" });
        }
        shifted(p)
    }

    #[test]
    fn all_failing_returns_the_first_failing_candidates_error() {
        let (x, y) = identity();
        // 1er candidat : fit diverge ; 2e : factory refuse
        let grid = ParamGrid::new().add_f32("offset", &[0.0, -1.0]).add_usize("fail", &[1]);
        let r = GridSearch::new(grid, picky).with_cv(three_folds()).fit(&x, &y);
        assert!(matches!(r, Err(ForgeError::Diverged { epoch: 1 })), "{:?}", r.err());

        // ordre inverse : la sonde saute -1, mais la boucle le note en premier
        let grid = ParamGrid::new().add_f32("offset", &[-1.0, 0.0]).add_usize("fail", &[1]);
        let r = GridSearch::new(grid, picky).with_cv(three_folds()).fit(&x, &y);
        assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "offset", .. })), "{:?}", r.err());
    }

    // Shifted régression ; fit échoue si offset == 1 (offset NaN -> prédictions NaN)
    fn nan_or_fail(p: &Params) -> Result<Box<dyn Model>, ForgeError> {
        let offset = p.get_f32("offset")?;
        Ok(Box::new(Shifted { offset, task: Task::Regression, fail: offset == 1.0, epochs: 0, fail_on_rows: None }))
    }

    #[test]
    fn nan_first_then_failure_returns_the_failure() {
        let (x, y) = identity();
        for scoring in [Scoring::R2, Scoring::Mae] {
            let r = GridSearch::new(offsets(&[f32::NAN, 1.0]), nan_or_fail)
                .with_cv(three_folds())
                .with_scoring(scoring)
                .fit(&x, &y);
            assert!(matches!(r, Err(ForgeError::Diverged { .. })), "{} : {:?}", scoring.name(), r.err());
        }
    }

    #[test]
    fn all_nan_returns_invalid_config() {
        let (x, y) = identity();
        for scoring in [Scoring::R2, Scoring::Mae, Scoring::Rmse] {
            let r = GridSearch::new(offsets(&[f32::NAN, f32::NAN]), nan_or_fail)
                .with_cv(three_folds())
                .with_scoring(scoring)
                .fit(&x, &y);
            match r {
                Err(ForgeError::InvalidConfig { reason, .. }) => {
                    assert_eq!(reason, "every candidate has a NaN mean score", "{}", scoring.name())
                }
                other => panic!("{} : InvalidConfig attendu, {:?}", scoring.name(), other.err()),
            }
        }
    }

    #[test]
    fn nan_candidate_is_recorded_when_others_succeed() {
        let (x, y) = identity();
        for scoring in [Scoring::R2, Scoring::Mae] {
            let result = GridSearch::new(offsets(&[f32::NAN, 2.0, 0.5, f32::NAN]), nan_or_fail)
                .with_cv(three_folds())
                .with_scoring(scoring)
                .fit(&x, &y)
                .unwrap();
            let r = &result.report;
            for i in [0, 3] {
                let c = &r.candidates[i];
                assert_eq!(c.error.as_deref(), Some("mean score is NaN"), "{}", scoring.name());
                assert!(c.report.as_ref().unwrap().mean.is_nan());
                assert_eq!(c.mean(), None);
            }
            assert!(r.candidates[1].error.is_none() && r.candidates[2].error.is_none());
            assert_eq!(r.best_index, 2, "{}", scoring.name());
            assert!(!r.best_score.is_nan());
            assert!(result.best_model.is_some());
        }
    }

    // ---------- nombre d'appels à la factory ----------

    #[test]
    fn factory_calls_with_and_without_refit() {
        let (x, y) = identity();
        for (n_cand, k) in [(1usize, 2usize), (2, 3), (4, 4)] {
            let values: Vec<f32> = (0..n_cand).map(|i| i as f32).collect();
            for refit in [true, false] {
                let calls = AtomicUsize::new(0);
                GridSearch::new(offsets(&values), counted(&calls))
                    .with_cv(Cv::KFold(KFold::new(k).with_shuffle(1)))
                    .with_scoring(Scoring::Mae)
                    .with_refit(refit)
                    .fit(&x, &y)
                    .unwrap();
                assert_eq!(calls.load(SeqCst), 1 + n_cand * k + usize::from(refit), "{n_cand} candidats, {k} plis, refit {refit}");
            }
        }
    }

    // ---------- factory qui mélange les tâches ----------

    #[test]
    fn mixed_task_factory_marks_candidates_and_still_succeeds() {
        let (x, y) = identity();
        // clf = 1 : modèle de classification (la recherche fait de la régression)
        let factory = |p: &Params| -> Result<Box<dyn Model>, ForgeError> {
            let task = if p.get_usize("clf")? == 1 { Task::Classification } else { Task::Regression };
            Ok(Box::new(Shifted { offset: p.get_f32("offset")?, task, fail: false, epochs: 0, fail_on_rows: None }))
        };
        let grid = ParamGrid::new().add_f32("offset", &[1.0, 0.0]).add_usize("clf", &[0, 1]);
        let result = GridSearch::new(grid, factory)
            .with_cv(three_folds())
            .with_scoring(Scoring::Mae)
            .fit(&x, &y)
            .unwrap();
        let r = &result.report;
        // ordre : (1,0) (1,1) (0,0) (0,1)
        for i in [1, 3] {
            let c = &r.candidates[i];
            assert!(c.report.is_none(), "{}", c.params);
            let e = c.error.as_deref().unwrap();
            assert!(e.contains("candidate builds a classification model but the search does regression"), "{e}");
            assert!(e.starts_with("GridSearch::fit"), "{e}");
        }
        assert!(r.candidates[0].error.is_none() && r.candidates[2].error.is_none());
        assert_eq!(r.best_index, 2);
        assert_eq!(result.best_model.unwrap().task(), Task::Regression);
    }

    #[test]
    fn task_comes_from_the_first_buildable_candidate() {
        // le premier candidat ne se construit pas : la sonde passe au suivant
        let (x, y) = identity();
        let calls = AtomicUsize::new(0);
        let factory = |p: &Params| {
            calls.fetch_add(1, SeqCst);
            picky(p)
        };
        for threads in [1, 4] {
            calls.store(0, SeqCst);
            let result = GridSearch::new(offsets(&[-1.0, 1.0]), &factory)
                .with_cv(three_folds())
                .with_refit(false)
                .with_parallelism(Parallelism::new(threads))
                .fit(&x, &y)
                .unwrap();
            assert_eq!(result.report.scoring, Scoring::R2);
            // sonde : 2 essais ; candidats : 1 (échec immédiat) + 3 plis. Sur plusieurs
            // threads, les 2 autres plis du candidat en échec peuvent partir avant que
            // l'échec soit connu (puis être sautés).
            let calls = calls.load(SeqCst);
            if threads == 1 {
                assert_eq!(calls, 2 + 1 + 3);
            } else {
                assert!((2 + 1 + 3..=2 + 3 + 3).contains(&calls), "{calls}");
            }
        }
    }

    // ---------- progression et arrêt (fit_with_events) ----------

    // Lance la recherche en notant les événements Training ; `stop_at` :
    // répondre Stop quand `done` vaut cette valeur.
    fn search_with_events(
        grid: ParamGrid,
        stop_at: Option<usize>,
    ) -> (Result<GridSearchResult, ForgeError>, Vec<(usize, usize)>, usize) {
        search_with_events_on(grid, stop_at, Parallelism::default())
    }

    fn search_with_events_on(
        grid: ParamGrid,
        stop_at: Option<usize>,
        parallelism: Parallelism,
    ) -> (Result<GridSearchResult, ForgeError>, Vec<(usize, usize)>, usize) {
        let (x, y) = identity();
        let mut trainings = Vec::new();
        let mut epochs = 0;
        let search = GridSearch::new(grid, shifted).with_cv(three_folds()).with_parallelism(parallelism);
        let result = search.fit_with_events(&x, &y, &mut |e| {
            match e {
                SearchEvent::Training { done, total } => {
                    trainings.push((done, total));
                    if Some(done) == stop_at {
                        return Control::Stop;
                    }
                }
                SearchEvent::Epoch(_) => epochs += 1,
            }
            Control::Continue
        });
        (result, trainings, epochs)
    }

    #[test]
    fn progress_counts_every_fold_then_the_refit() {
        let grid = offsets(&[3.0, 1.0, 2.0]).add_usize("epochs", &[7]);
        let (result, trainings, epochs) = search_with_events(grid, None);
        let result = result.unwrap();

        // 3 candidats x 3 plis : done = 0..8 avant chaque pli, puis 9 / 9 avant le refit
        let expected: Vec<(usize, usize)> = (0..=9).map(|d| (d, 9)).collect();
        assert_eq!(trainings, expected);
        // seules les epochs du refit sont envoyées
        assert_eq!(epochs, 7);
        assert!(!result.report.stopped_early);
        assert_eq!(result.report.n_candidates, 3);
        assert_eq!(result.report.candidates.len(), 3);
    }

    #[test]
    fn progress_skips_the_remaining_folds_of_a_failing_candidate() {
        // candidat 0 : échec au premier pli, ses 2 autres plis sont sautés
        let grid = offsets(&[1.0]).add_usize("fail", &[1, 0]);
        let (result, trainings, _) = search_with_events_on(grid.clone(), None, Parallelism::SEQUENTIAL);
        let sequential = result.unwrap().report;
        let dones: Vec<usize> = trainings.iter().map(|t| t.0).collect();
        assert_eq!(dones, vec![0, 3, 4, 5, 6]);
        assert!(trainings.iter().all(|t| t.1 == 6));
        // sur plusieurs threads, les plis 1 et 2 peuvent partir avant que l'échec du pli 0
        // soit connu, mais ils ne sont annoncés qu'après : mêmes événements, même rapport
        for threads in [0, 2, 4, 16] {
            let (result, other, _) = search_with_events_on(grid.clone(), None, Parallelism::new(threads));
            assert_eq!(format!("{:?}", result.unwrap().report), format!("{sequential:?}"));
            assert_eq!(other, trainings, "{threads} threads");
        }
    }

    #[test]
    fn stop_keeps_only_fully_evaluated_candidates_and_refits_the_best() {
        // offsets 3, 1, 2 : on arrête au 2e pli du 3e candidat (done = 7)
        let grid = offsets(&[3.0, 1.0, 2.0]).add_usize("epochs", &[4]);
        let (result, trainings, epochs) = search_with_events(grid, Some(7));
        let result = result.unwrap();

        // aucun pli après l'arrêt ; l'événement de refit est quand même envoyé
        let dones: Vec<usize> = trainings.iter().map(|t| t.0).collect();
        assert_eq!(dones, vec![0, 1, 2, 3, 4, 5, 6, 7, 9]);
        assert!(result.report.stopped_early);
        assert_eq!(result.report.n_candidates, 3);
        // le 3e candidat, interrompu, n'est pas gardé
        assert_eq!(result.report.candidates.len(), 2);
        assert_eq!(result.report.best_index, 1);
        assert_eq!(result.report.best_params.get_f32("offset").unwrap(), 1.0);
        // le meilleur est ré-entraîné (ses epochs sont envoyées)
        assert_eq!(epochs, 4);
        assert!(result.best_model.is_some());
    }

    #[test]
    fn stop_before_any_candidate_finishes_is_cancelled() {
        let (result, trainings, epochs) = search_with_events(offsets(&[1.0, 2.0]), Some(2));
        assert!(matches!(result, Err(ForgeError::Cancelled { context: "GridSearch::fit" })));
        assert_eq!(trainings.len(), 3);
        assert_eq!(epochs, 0);
    }

    #[test]
    fn stop_on_the_first_training_is_cancelled() {
        let (result, trainings, _) = search_with_events(offsets(&[1.0]), Some(0));
        assert!(matches!(result, Err(ForgeError::Cancelled { .. })));
        assert_eq!(trainings, vec![(0, 3)]);
    }

    #[test]
    fn stop_after_only_failures_returns_the_original_error() {
        // candidat 0 en échec, arrêt pendant le candidat 1 : l'erreur du 0 est renvoyée
        let grid = offsets(&[1.0]).add_usize("fail", &[1, 0]);
        let (result, _, _) = search_with_events(grid, Some(4));
        assert!(matches!(result, Err(ForgeError::Diverged { .. })));
    }

    #[test]
    fn fit_with_callback_ignores_progress() {
        let (x, y) = identity();
        let grid = offsets(&[3.0, 1.0]).add_usize("epochs", &[5]);
        let mut count = 0;
        let result = GridSearch::new(grid, shifted)
            .with_cv(three_folds())
            .fit_with_callback(&x, &y, &mut |_| {
                count += 1;
                Control::Continue
            })
            .unwrap();
        assert_eq!(count, 5);
        assert!(!result.report.stopped_early);
    }

    #[test]
    fn stop_with_a_lower_is_better_metric_keeps_the_smallest_error() {
        // offsets 3, 1, 2, 0 : MAE 3, 1, 2 ; le 4e (parfait) n'est pas évalué
        let (x, y) = identity();
        for scoring in [Scoring::Mae, Scoring::Mse, Scoring::Rmse] {
            let report = GridSearch::new(offsets(&[3.0, 1.0, 2.0, 0.0]), shifted)
                .with_cv(three_folds())
                .with_scoring(scoring)
                .fit_with_events(&x, &y, &mut |e| match e {
                    SearchEvent::Training { done: 9, .. } => Control::Stop,
                    _ => Control::Continue,
                })
                .unwrap()
                .report;
            assert!(report.stopped_early);
            assert_eq!(report.candidates.len(), 3, "{}", scoring.name());
            assert_eq!(report.best_index, 1, "{}", scoring.name());
            assert_eq!(report.candidates[1].mean(), Some(report.best_score));
            assert!((report.best_score - 1.0).abs() < 1e-6, "{}", report.best_score);
        }
    }

    #[test]
    fn stop_on_the_refit_announcement_is_ignored() {
        // Stop sur done == total : la recherche est finie, rien n'est perdu
        let grid = offsets(&[3.0, 1.0]).add_usize("epochs", &[4]);
        let (result, _, epochs) = search_with_events(grid, Some(6));
        let result = result.unwrap();
        assert!(!result.report.stopped_early);
        assert_eq!(result.report.candidates.len(), 2);
        assert_eq!(epochs, 4);
    }
}
