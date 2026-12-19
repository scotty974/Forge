//! Exécution d'un graphe visuel avec le moteur `ml`, dans un thread à part.
//!
//! 1. `compile` traduit chaque bloc visuel en bloc moteur et chaque fil en lien
//!    (correspondance 1:1, les ports sont ceux du moteur).
//! 2. `run` exécute le pipeline avec `execute_with_events` et renvoie la
//!    progression à l'interface par un canal.
//! 3. Les résultats sont extraits en données simples (`Send`) : les modèles
//!    eux-mêmes (`Box<dyn Model>`) ne quittent pas le thread.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use iced::futures::channel::mpsc::UnboundedSender;
use ml::model::evaluate::EvaluationReport;
use ml::parallel::Parallelism;
use ml::{
    classification::{
        knn::{Ballot, KNearestNeighbors, nearest},
        regression_logistic::LogisticRegression,
    },
    cluster::{Clusterer, kmeans::{ElbowPoint, KMeans, elbow_curve}},
    input_treat::{dataset::{Dataset, TextColumn}, loader::load_csv},
    metrics::{
        classification::{
            class_matrix::{ClassMatrix, ClassScore},
            labels::{CLASS_LABEL_EXPECTED, CLASS_LABEL_TOO_LARGE, MAX_CLASSES, class_labels, distinct_classes, is_binary},
            roc::RocCurve,
        },
        error::r2::r2,
    },
    model::{
        callback::Control,
        evaluate::evaluate_clusters,
        explain::{Explanation, explain_linear},
        model::Model,
        penalty::Penalty,
        persist::ModelFile,
    },
    model_selection::{
        cross_validation::CrossValidationReport,
        grid_search::{GridSearchReport, ParamValue},
        kfold::SplitKind,
        scoring::Scoring,
        search_space::{ALPHA, EPOCHS, K, L1_RATIO, LR, MAX_DEPTH, MIN_SAMPLES_SPLIT},
    },
    pipelines::{
        block::{BlockKind, CLUSTERER, DATASET, MODEL, REPORT, SEARCH, VALIDATION, X, X_RAW, Y, Y_TEST, Y_TRAIN},
        executor::{ExecEvent, execute_with},
        graph::{NodeId as LibId, Pipeline},
        value::Value,
    },
    preprocessing::{imputer::Imputer, label::LabelEncoder, one_hot::{OneHotEncoder, distinct_categories}, prepared::PrepStep, scaler::StandardScaler},
    tree::decision_tree::{DecisionTree, Split},
};

use crate::classes::{Classes, averaged};
use crate::graph::{BlockType, FoldPrep, Graph, Node, Params, PenaltyChoice};

/// Pause, arrêt de l'entraînement et annulation, partagés avec l'interface.
#[derive(Debug, Default)]
pub struct Controls {
    // lu par le moteur ; écrit par `set_paused`, qui tient aussi le compte du temps en pause
    paused: AtomicBool,
    pause_clock: Mutex<PauseClock>,
    /// Arrête l'entraînement en cours ; la suite du pipeline s'exécute.
    pub stop: AtomicBool,
    /// Annule tout le pipeline.
    pub cancel: AtomicBool,
    /// Threads pour les entraînements indépendants (plis, candidats, essais de KMeans,
    /// courbes) : tous les cœurs par défaut ; Forge Lab en laisse un à la fenêtre. Les
    /// résultats n'en dépendent pas.
    pub parallelism: Parallelism,
}

// Le temps passé en pause depuis le début de l'exécution : les pauses finies, et le
// début de celle en cours
#[derive(Debug, Default)]
struct PauseClock {
    since: Option<Instant>,
    total: Duration,
}

impl Controls {
    /// Sans pause, arrêt ni annulation, avec ces threads pour les entraînements indépendants.
    pub fn with_parallelism(parallelism: Parallelism) -> Self {
        Controls { parallelism, ..Controls::default() }
    }

    /// « Arrêter » lève aussi la pause : la recherche consomme `stop` avant de
    /// ré-entraîner le meilleur réglage, qui attendrait sinon une pause que
    /// l'interface n'affiche plus.
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        self.set_paused(false);
    }

    /// Met en pause (ou reprend) et compte le temps passé en pause : il ne compte pas dans
    /// la durée d'entraînement d'un bloc, que ce soit l'appelant ou des entraînements
    /// parallèles qui attendent.
    pub fn set_paused(&self, paused: bool) {
        let mut clock = self.pause_clock.lock().unwrap_or_else(|e| e.into_inner());
        self.paused.store(paused, Ordering::Relaxed);
        match (paused, clock.since) {
            (true, None) => clock.since = Some(Instant::now()),
            (false, Some(since)) => {
                clock.total += since.elapsed();
                clock.since = None;
            }
            _ => {}
        }
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    /// Temps passé en pause depuis le début, pause en cours comprise.
    fn paused_total(&self) -> Duration {
        let clock = self.pause_clock.lock().unwrap_or_else(|e| e.into_inner());
        clock.total + clock.since.map_or(Duration::ZERO, |s| s.elapsed())
    }
}

#[derive(Debug, Clone)]
pub enum RunEvent {
    Started(usize),
    Losses { node: usize, chunk: Vec<f32> },
    /// « Optimiser les paramètres » : `done` entraînements sur `total` sont faits
    /// (`done == total` : ré-entraînement du meilleur en cours).
    /// « Validation croisée » : `done` plis sur `total` sont notés, jamais `done == total`.
    Progress { node: usize, done: usize, total: usize },
    /// « K-moyennes », après son entraînement : la courbe des k (inertie et silhouette de
    /// chaque nombre de groupes) en est à `done` calculs sur `total`. Le bloc repasse « en
    /// cours » jusqu'à son `Finished`.
    Curve { node: usize, done: usize, total: usize },
    Finished(usize),
    Done(Arc<RunResult>),
    Failed(String),
    Cancelled,
}

#[derive(Debug, Default)]
pub struct RunResult {
    pub nodes: HashMap<usize, NodeOutput>,
}

impl RunResult {
    /// Le modèle d'un bloc modèle, ou le meilleur modèle ré-entraîné d'« Optimiser les paramètres ».
    pub fn model(&self, id: usize) -> Option<&ModelOut> {
        match self.nodes.get(&id) {
            Some(NodeOutput::Model(m)) => Some(m),
            Some(NodeOutput::Search(s)) => Some(&s.model),
            _ => None,
        }
    }

    pub fn search(&self, id: usize) -> Option<&SearchOut> {
        match self.nodes.get(&id) {
            Some(NodeOutput::Search(s)) => Some(s),
            _ => None,
        }
    }

    pub fn validation(&self, id: usize) -> Option<&ValidationOut> {
        match self.nodes.get(&id) {
            Some(NodeOutput::Validation(v)) => Some(v),
            _ => None,
        }
    }

    pub fn eval(&self, id: usize) -> Option<&EvalOut> {
        match self.nodes.get(&id) {
            Some(NodeOutput::Eval(e)) => Some(e),
            _ => None,
        }
    }

    /// Les groupes d'un bloc « K-moyennes ».
    pub fn clusters(&self, id: usize) -> Option<&ClusterOut> {
        match self.nodes.get(&id) {
            Some(NodeOutput::Clusters(c)) => Some(c),
            _ => None,
        }
    }

    /// Le fichier d'un modèle de regroupement, comme `model_json`.
    pub fn clusters_json(&self, id: usize) -> Result<String, String> {
        #[derive(serde::Serialize)]
        struct Export<'a> {
            #[serde(flatten)]
            file: &'a ml::model::persist::ModelFile,
            #[serde(flatten)]
            about: serde_json::Value,
        }
        let c = self.clusters(id).ok_or("aucun regroupement")?;
        let file = c.file.as_deref().map_err(String::clone)?;
        let about = serde_json::json!({
            "training": {
                "block": BlockType::KMeans.key(),
                "k": c.centers.len(),
                "n_init": c.n_init,
                "inertia": c.inertia,
                "silhouette": c.silhouette,
                "sizes": c.sizes,
                "n_train": c.x.len(),
            },
        });
        serde_json::to_string_pretty(&Export { file, about }).map_err(|e| e.to_string())
    }

    /// L'évaluation du modèle du bloc `model`.
    pub fn eval_of(&self, graph: &Graph, model: usize) -> Option<&EvalOut> {
        graph.nodes.iter().find_map(|n| self.eval(n.id).filter(|e| e.model == model))
    }

    /// Le fichier du modèle (format du moteur, relu par `ModelFile::load`), et comment il a
    /// été obtenu : ces champs en plus sont ignorés à la lecture.
    pub fn model_json(&self, graph: &Graph, id: usize) -> Result<String, String> {
        #[derive(serde::Serialize)]
        struct Export<'a> {
            #[serde(flatten)]
            file: &'a ml::model::persist::ModelFile,
            #[serde(flatten)]
            about: serde_json::Value,
        }
        let m = self.model(id).ok_or("aucun modèle entraîné")?;
        let file = m.file.as_deref().map_err(String::clone)?;
        let about = serde_json::json!({
            "training": {
                "block": m.kind.key(),
                "epochs": m.epochs,
                "max_epochs": m.max_epochs,
                "stop": m.stop.label(),
                "score_train": { "name": m.score_name(), "value": m.train_score },
                "n_train": m.n_train,
            },
            "search": self.search(id).map(|s| {
                use ml::model_selection::grid_search::ParamValue;
                let best: serde_json::Map<String, serde_json::Value> = s
                    .report
                    .best_params
                    .iter()
                    .map(|(name, v)| {
                        let v = match v {
                            ParamValue::F32(v) => serde_json::json!(v),
                            ParamValue::Usize(v) => serde_json::json!(v),
                        };
                        (name.to_string(), v)
                    })
                    .collect();
                serde_json::json!({
                    "best_params": best,
                    "scoring": format!("{:?}", s.report.scoring).to_lowercase(),
                    "best_score": s.report.best_score,
                    "n_splits": s.report.n_splits,
                    "evaluated": s.report.candidates.len(),
                    "candidates": s.report.n_candidates,
                    "stopped_early": s.report.stopped_early,
                })
            }),
            "evaluation": self.eval_of(graph, id).map(|e| {
                let mut v = match e.metrics {
                    Metrics::Regression { r2, mae, rmse } => serde_json::json!({ "r2": r2, "mae": mae, "rmse": rmse }),
                    Metrics::Classification { accuracy, precision, recall, f1, auc, averaged } => {
                        let mut v = serde_json::json!({
                            "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "auc": auc,
                        });
                        if averaged {
                            // précision, rappel et F1 ci-dessus : moyennes sur ces classes
                            v["average"] = "macro".into();
                            // comme `forge serve` : un nom en texte, un numéro en nombre
                            let class = |c: f32| match e.classes.names().is_empty() {
                                true => serde_json::json!(c as i64),
                                false => serde_json::json!(e.classes.label(c)),
                            };
                            v["classes"] = e.scores().iter().map(|s| serde_json::json!({
                                "class": class(s.class), "precision": s.precision, "recall": s.recall, "f1": s.f1, "n_test": s.support,
                            })).collect();
                        }
                        v
                    }
                };
                v["n_test"] = e.y_true.len().into();
                v
            }),
        });
        serde_json::to_string_pretty(&Export { file, about }).map_err(|e| e.to_string())
    }
}

#[derive(Debug)]
pub enum NodeOutput {
    Load { rows: usize, cols: usize },
    Target { features: usize },
    Split { train: usize, test: usize },
    Norm,
    /// Nombre de cases vides remplies.
    Impute { filled: usize },
    /// Colonnes de texte encodées, et colonnes 0 / 1 créées à leur place.
    /// `skipped` : colonnes de texte retirées sans colonne 0 / 1 car constantes
    /// (une seule valeur), comptées dans `columns`.
    OneHot { columns: usize, added: usize, skipped: usize },
    Model(ModelOut),
    /// « Optimiser les paramètres » : le bilan et le meilleur modèle ré-entraîné.
    Search(SearchOut),
    /// « Validation croisée » : le score de chaque pli, sans modèle.
    Validation(ValidationOut),
    Eval(EvalOut),
    /// « Choisir les colonnes » : colonnes gardées, et l'étiquette écartée s'il y en a une.
    Features { features: usize, label: Option<String> },
    /// « K-moyennes » : les groupes, leur bilan et la courbe des k.
    Clusters(ClusterOut),
    /// « Bilan des groupes » : le bilan des groupes du bloc `model`, sur les lignes reçues.
    ClusterReport { model: usize, inertia: f32, silhouette: Option<f32>, sizes: Vec<usize> },
}

/// Résultat de « K-moyennes ».
#[derive(Debug, Clone)]
pub struct ClusterOut {
    pub n_init: usize,
    pub duration: Duration,
    /// Noms des colonnes, dans l'ordre de `x` et des centres.
    pub features: Vec<String>,
    /// Les lignes regroupées et leurs centres, dans l'espace d'entrée du modèle (normalisé
    /// si une normalisation précède : voir `scaling`).
    pub x: Vec<Vec<f32>>,
    pub centers: Vec<Vec<f32>>,
    /// Le groupe de chaque ligne de `x`.
    pub clusters: Vec<usize>,
    pub sizes: Vec<usize>,
    pub inertia: f32,
    /// Silhouette moyenne (au plus 2 000 lignes), `None` si elle n'a pas de sens.
    pub silhouette: Option<f32>,
    /// Moyenne et écart-type de chaque colonne, si les données ont été normalisées : les
    /// axes du nuage de points sont alors gradués en valeurs du fichier.
    pub scaling: Option<(Vec<f32>, Vec<f32>)>,
    /// Inertie et silhouette pour k = 2 à 10 (moins s'il y a peu de lignes différentes), ou
    /// pourquoi la courbe manque.
    pub curve: Result<Vec<ElbowPoint>, String>,
    /// Groupes × étiquette connue ; `None` sans étiquette, `Some(Err)` si le tableau n'a pas
    /// pu être fait.
    pub labels: Option<Result<LabelTable, String>>,
    /// Le modèle et sa préparation, prêts à enregistrer (fichier version 3).
    pub file: Result<Arc<ModelFile>, String>,
}

impl ClusterOut {
    pub fn k(&self) -> usize {
        self.centers.len()
    }

    /// Un centre en valeurs du fichier (ramené de l'échelle normalisée s'il le faut).
    pub fn unscaled(&self, row: &[f32]) -> Vec<f32> {
        match &self.scaling {
            Some((mean, std)) => row.iter().zip(mean).zip(std).map(|((v, m), s)| v * s + m).collect(),
            None => row.to_vec(),
        }
    }
}

/// Combien de lignes de chaque étiquette dans chaque groupe.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelTable {
    pub column: String,
    /// Les étiquettes, triées (texte), ou en ordre croissant (nombres).
    pub names: Vec<String>,
    /// `counts[groupe][étiquette]`.
    pub counts: Vec<Vec<usize>>,
}

/// Résultat de « Validation croisée ».
#[derive(Debug, Clone)]
pub struct ValidationOut {
    /// Le modèle noté (ridge, logistique, voisins).
    pub model: BlockType,
    /// Ses réglages, en clair.
    pub settings: String,
    pub features: Vec<String>,
    /// Les réponses possibles ; vide pour une régression.
    pub classes: Classes,
    pub report: CrossValidationReport,
    pub duration: Duration,
}

impl ValidationOut {
    /// Nom de la mesure : « Bonnes réponses », « F1 moyen »…
    pub fn score_name(&self) -> String {
        self.classes.scoring_label(self.report.scoring)
    }

    /// « 86,2 % ± 1,3 »
    pub fn score(&self) -> String {
        score_pm(self.report.scoring, self.report.mean, self.report.std)
    }

    /// Titre de la part de la classe 1 dans chaque pli. `None` si le moteur ne la donne pas :
    /// régression, ou autre chose qu'un oui / non (deux noms compris).
    pub fn share_name(&self) -> Option<String> {
        self.report.folds.iter().any(|f| f.positive_share.is_some()).then(|| "Part de 1".into())
    }

    /// La moyenne ne porte que sur une partie des plis prévus : ce qu'il faut en dire.
    pub fn cut(&self) -> Option<String> {
        self.report.stopped_early.then(|| {
            format!(
                "Validation arrêtée avant la fin : la moyenne porte sur {} sur {}.",
                crate::fmt::count(self.report.folds.len(), "pli"),
                self.report.n_splits
            )
        })
    }
}

/// « 5 plis stratifiés », « 5 plis k-fold »
pub fn split_text(split: SplitKind, n_splits: usize) -> String {
    format!("{n_splits} plis {}", if split == SplitKind::Stratified { "stratifiés" } else { "k-fold" })
}

/// Résultat d'« Optimiser les paramètres ».
#[derive(Debug, Clone)]
pub struct SearchOut {
    /// Le meilleur réglage, ré-entraîné sur toutes les lignes d'apprentissage.
    /// `kind` est le modèle cherché (ridge, logistique, voisins).
    pub model: ModelOut,
    pub report: GridSearchReport,
    /// Les combinaisons classées de la meilleure à la moins bonne ; les échecs à la fin.
    pub ranked: Vec<Candidate>,
}

/// Une combinaison essayée, prête à afficher.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// « vitesse 0,01 · passes 1 000 · pénalité 0,1 »
    pub params: String,
    /// Moyenne et écart-type du score sur les plis, si la validation a réussi.
    pub score: Option<(f32, f32)>,
    /// Pourquoi la combinaison a échoué, en français.
    pub error: Option<String>,
    pub best: bool,
}

impl SearchOut {
    fn new(model: ModelOut, report: GridSearchReport) -> SearchOut {
        let mut ranked: Vec<Candidate> = report
            .candidates
            .iter()
            .enumerate()
            .map(|(i, c)| Candidate {
                params: params_label(c.params.iter().map(|(n, v)| (*n, *v))),
                score: c.mean().map(|m| (m, c.report.as_ref().map_or(0.0, |r| r.std))),
                error: c.error.as_deref().map(candidate_error),
                best: i == report.best_index,
            })
            .collect();
        let scoring = report.scoring;
        // meilleur d'abord (le sens dépend de la mesure) ; tri stable : à égalité, l'ordre de la grille
        ranked.sort_by(|a, b| match (a.score, b.score) {
            (Some((x, _)), Some((y, _))) => {
                if scoring.greater_is_better() { y.total_cmp(&x) } else { x.total_cmp(&y) }
            }
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        });
        // à égalité de score, le meilleur retenu par le moteur (le premier de la grille) reste en tête
        if let Some(i) = ranked.iter().position(|c| c.best) {
            let best = ranked.remove(i);
            ranked.insert(0, best);
        }
        SearchOut { model, report, ranked }
    }

    /// Nom de la mesure qui départage les réglages.
    pub fn score_name(&self) -> String {
        self.model.classes.scoring_label(self.report.scoring)
    }

    /// Nombre d'entraînements de validation croisée prévus (combinaisons × plis).
    pub fn trainings(&self) -> usize {
        self.report.n_candidates * self.report.n_splits
    }

    /// Le ré-entraînement du meilleur réglage a été arrêté à la main : ce qu'il faut en dire.
    pub fn refit_cut(&self) -> Option<String> {
        (self.model.stop == StopReason::Manual).then(|| {
            format!(
                "Son ré-entraînement a été arrêté à la main après {} sur {}.",
                crate::fmt::count(self.model.epochs, "epoch"),
                crate::fmt::int(self.model.max_epochs)
            )
        })
    }

    /// Les meilleurs réglages, en clair.
    pub fn best_params(&self) -> String {
        params_label(self.report.best_params.iter().map(|(n, v)| (*n, *v)))
    }
}

/// Nom d'un réglage en mots simples.
pub fn param_name(name: &str) -> &str {
    match name {
        LR => "lr",
        EPOCHS => "epochs",
        ALPHA => "alpha",
        L1_RATIO => "part L1",
        K => "k",
        MAX_DEPTH => "profondeur",
        MIN_SAMPLES_SPLIT => "découpe dès",
        other => other,
    }
}

/// « vitesse 0,01 · passes 1 000 · pénalité 0,1 »
fn params_label<'a>(params: impl Iterator<Item = (&'a str, ParamValue)>) -> String {
    params
        .map(|(name, value)| {
            let v = match value {
                ParamValue::F32(v) => crate::fmt::exact(v),
                ParamValue::Usize(v) => crate::fmt::int(v),
            };
            let unit = if name == MIN_SAMPLES_SPLIT { " lignes" } else { "" };
            format!("{} {v}{unit}", param_name(name))
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

/// Les réglages du modèle d'un bloc, en clair. Vide si le modèle n'en a pas, ou pour
/// « Optimiser les paramètres », qui ne les connaît qu'à la fin (`SearchOut::best_params`).
pub fn settings_label(node: &Node) -> String {
    let (p, kind) = (&node.params, node.model_kind());
    if node.kind == BlockType::GridSearch {
        return String::new();
    }
    let mut params = Vec::new();
    if kind.is_iterative() {
        params.extend([(LR, ParamValue::F32(p.lr)), (EPOCHS, ParamValue::Usize(p.epochs))]);
    }
    if kind == BlockType::RidgeRegression {
        params.push((ALPHA, ParamValue::F32(p.alpha)));
    }
    if kind == BlockType::KNearestNeighbors || kind == BlockType::KMeans {
        params.push((K, ParamValue::Usize(p.k)));
    }
    if kind.is_tree() {
        params.extend(p.depth_limit().map(|d| (MAX_DEPTH, ParamValue::Usize(d))));
        params.push((MIN_SAMPLES_SPLIT, ParamValue::Usize(p.min_split)));
    }
    let mut s = params_label(params.into_iter());
    if kind.is_tree() && p.deep {
        s.insert_str(0, "profondeur sans limite · ");
    }
    // sans pénalité, le libellé reste celui d'avant
    if kind.has_penalty() && p.penalty != PenaltyChoice::None {
        s.push_str(&format!(" · pénalité {}", crate::graph::penalty_text(p.model_penalty(kind))));
    }
    if kind == BlockType::KMeans {
        s.push_str(&format!(" · essais {} · graine {}", crate::fmt::int(p.n_init), p.seed));
    }
    if kind.is_iterative()
        && let Some(tol) = p.tol()
    {
        s.push_str(&format!(" · early stopping {}", crate::fmt::exact(tol)));
    }
    s
}

/// Nom français d'une mesure de la recherche.
pub fn scoring_label(scoring: Scoring) -> &'static str {
    match scoring {
        Scoring::R2 => "Part expliquée (R²)",
        Scoring::Accuracy => "Bonnes réponses",
        Scoring::Mae => "Écart moyen (MAE)",
        Scoring::Rmse => "Écart quadratique (RMSE)",
        Scoring::Mse => "Erreur quadratique (MSE)",
        Scoring::Precision => "Précision",
        Scoring::Recall => "Rappel",
        Scoring::F1 => "F1",
    }
}

/// Une valeur de score : pourcentage pour les parts (R², bonnes réponses…), nombre pour les écarts.
pub fn score_text(scoring: Scoring, v: f32) -> String {
    if scoring.greater_is_better() {
        format!("{} %", crate::fmt::compact(v * 100.0, 1))
    } else {
        crate::fmt::compact(v, 3)
    }
}

/// « 86,2 % ± 1,3 » ou « 2,415 ± 0,210 »
pub fn score_pm(scoring: Scoring, mean: f32, std: f32) -> String {
    if scoring.greater_is_better() {
        format!("{} ± {}", score_text(scoring, mean), crate::fmt::compact(std * 100.0, 1))
    } else {
        format!("{} ± {}", score_text(scoring, mean), crate::fmt::compact(std, 3))
    }
}

/// Raison d'échec d'une combinaison (texte du moteur) en français, pour les cas connus.
pub fn candidate_error(text: &str) -> String {
    if text.contains("diverged") {
        "l'apprentissage a divergé : learning rate (ou learning rate × alpha) trop élevé".into()
    } else if text.contains("invalid k") {
        "plus de voisins que de lignes d'apprentissage dans un pli".into()
    } else if text.contains("R² is undefined") {
        "cible constante dans un pli : R² indéfini".into()
    } else if text.contains("mean score is NaN") {
        "score indéfini sur les plis".into()
    } else {
        text.trim().to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Tolerance,
    MaxEpochs,
    Manual,
    Direct,
}

impl StopReason {
    pub fn label(self) -> &'static str {
        match self {
            StopReason::Tolerance => "early stopping",
            StopReason::MaxEpochs => "limite atteinte",
            StopReason::Manual => "arrêt manuel",
            StopReason::Direct => "calcul direct",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelOut {
    pub kind: BlockType,
    /// La pénalité appliquée aux poids (`Penalty::None` pour les modèles sans pénalité).
    pub penalty: Penalty,
    pub epochs: usize,
    pub max_epochs: usize,
    pub stop: StopReason,
    pub duration: Duration,
    pub losses: Vec<f32>,
    pub features: Vec<String>,
    /// Poids dans l'espace d'entrée du modèle (normalisé si une normalisation précède).
    /// Pour un classifieur : poids du logit (avant la sigmoïde).
    /// Vide pour une régression logistique à plus de deux classes : voir `class_weights`.
    pub weights: Vec<f32>,
    pub bias: f32,
    /// Classifieurs : toutes les réponses de la cible, et comment les nommer.
    pub classes: Classes,
    /// Classifieurs : les classes que le modèle peut prédire, triées. Il en manque une si
    /// aucune ligne d'apprentissage ne la portait. Toujours 0 et 1 pour deux classes 0 / 1.
    pub learned: Vec<f32>,
    /// Régression logistique à plus de deux classes (softmax) : les poids et le biais de
    /// chaque classe de `learned`.
    pub class_weights: Vec<Vec<f32>>,
    pub class_biases: Vec<f32>,
    /// Moyenne et écart-type de chaque variable, si les données ont été normalisées.
    pub scaling: Option<(Vec<f32>, Vec<f32>)>,
    /// La ligne moyenne, dans l'espace d'entrée du modèle : point de départ des explications.
    pub center: Vec<f32>,
    /// Score sur le train : R² pour une régression, accuracy pour une classification.
    pub train_score: f32,
    pub n_train: usize,
    /// Plus proches voisins : le modèle du moteur, avec ses lignes mémorisées (pas de poids).
    pub neighbors: Option<Arc<Neighbors>>,
    /// Arbre de décision : ses questions, dans l'espace d'entrée du modèle (pas de poids).
    pub tree: Option<DecisionTree>,
    /// Classifieurs : le modèle entraîné du moteur, dans l'espace d'entrée du modèle. Ses
    /// réponses et ses probabilités sont celles affichées : Forge Lab n'en refait pas le
    /// calcul. `None` pour une régression, ou une régression logistique sans aucune epoch.
    pub engine: Option<Engine>,
    /// Le modèle du moteur et toute sa préparation, prêts à enregistrer ; ou pourquoi
    /// ils ne peuvent pas l'être (l'entraînement, lui, est valable).
    pub file: Result<Arc<ModelFile>, String>,
}

/// Les plus proches voisins du moteur : ses lignes mémorisées (`rows`, dans l'espace
/// d'entrée du modèle), leur classe (`labels`) et le vote (`ballots`).
pub type Neighbors = KNearestNeighbors;

/// Un modèle entraîné du moteur, partagé entre l'exécution et l'affichage.
#[derive(Clone)]
pub struct Engine(pub Arc<dyn Model + Send + Sync>);

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.name())
    }
}

/// Pourquoi un modèle répond ce qu'il répond pour une ligne.
#[derive(Debug, Clone)]
pub enum Why {
    /// Régressions : une somme de contributions.
    Sum(Explanation),
    /// Régression logistique à deux classes : la même somme, mais avant la sigmoïde. Elle
    /// donne le sens et la force relative de chaque colonne, pas des points de probabilité.
    Push(Explanation),
    /// Régression logistique à plus de deux classes.
    Lean(Lean),
    /// Plus proches voisins : les lignes qui ont voté, la plus proche d'abord.
    Votes(Votes),
    /// Arbre de décision : les questions posées, de la racine à la feuille.
    Path(TreePath),
}

/// Ce qui a avantagé ou desservi la classe prédite, face à la moyenne des autres.
///
/// Un score softmax ne veut rien dire seul : ajouter la même chose à toutes les classes ne
/// change aucune probabilité. On explique donc l'écart entre le score de la classe prédite
/// et le score moyen des classes. Une contribution positive avantage la classe prédite.
#[derive(Debug, Clone, PartialEq)]
pub struct Lean {
    /// La classe prédite.
    pub class: f32,
    pub effect: Explanation,
    /// Probabilités pour la ligne moyenne, puis pour cette ligne : la plus probable d'abord.
    pub base: Vec<(f32, f32)>,
    pub chances: Vec<(f32, f32)>,
}

/// Le trajet d'une ligne dans un arbre.
#[derive(Debug, Clone, PartialEq)]
pub struct TreePath {
    pub steps: Vec<TreeStep>,
    /// Lignes d'apprentissage du groupe d'arrivée, et leur moyenne (part de « oui » ; la
    /// classe la plus fréquente s'il y en a plus de deux).
    pub rows: usize,
    pub value: f32,
    /// Classifieurs : la part de chaque classe dans ce groupe, la plus grande d'abord.
    pub shares: Vec<(f32, f32)>,
}

/// Une question posée à la ligne. Valeur et seuil en unités du fichier.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeStep {
    pub column: String,
    pub value: f32,
    pub threshold: f32,
    /// La valeur est sous le seuil (ou égale).
    pub below: bool,
    /// Lignes d'apprentissage qui restent après la réponse.
    pub rows: usize,
}

/// Le vote d'un k-NN pour une ligne.
#[derive(Debug, Clone, PartialEq)]
pub struct Votes {
    /// Les lignes qui ont voté, la plus proche d'abord.
    pub voters: Vec<Voter>,
    /// La part des voix de chaque classe apprise, selon le modèle : sa réponse d'abord, puis
    /// la plus fréquente (voir `ModelOut::chances`).
    pub chances: Vec<(f32, f32)>,
}

/// Une ligne d'apprentissage qui a voté.
#[derive(Debug, Clone, PartialEq)]
pub struct Voter {
    /// Sa réponse.
    pub class: f32,
    /// Distance, dans l'espace d'entrée du modèle (normalisé si besoin).
    pub distance: f32,
    /// Valeurs brutes, dans l'ordre des colonnes du modèle.
    pub values: Vec<f32>,
}

/// Une catégorie d'une colonne de texte, proposée dans le formulaire de prédiction.
#[derive(Debug, Clone, PartialEq)]
pub struct CategoryOption {
    pub label: String,
    /// Sa colonne 0 / 1 parmi celles du modèle.
    pub feature: usize,
}

impl std::fmt::Display for CategoryOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label)
    }
}

impl ModelOut {
    /// Les colonnes de texte et leurs catégories, au lieu d'une colonne 0 / 1 chacune.
    pub fn text_inputs(&self) -> Vec<(String, Vec<CategoryOption>)> {
        let Ok(file) = &self.file else { return Vec::new() };
        file.text_columns
            .iter()
            .map(|t| {
                let find = |c: &String| {
                    let name = format!("{}_{c}", t.name);
                    let feature = self.features.iter().position(|f| *f == name)?;
                    Some(CategoryOption { label: c.clone(), feature })
                };
                (t.name.clone(), t.categories.iter().filter_map(find).collect())
            })
            .collect()
    }

    pub fn early_stopped(&self) -> bool {
        self.stop == StopReason::Tolerance
    }

    pub fn is_classifier(&self) -> bool {
        self.kind.is_classifier()
    }

    /// Nom du score affiché pour ce modèle.
    pub fn score_name(&self) -> &'static str {
        if self.is_classifier() { "Accuracy" } else { "R²" }
    }

    /// Nom de la loss suivie pendant l'entraînement.
    pub fn loss_name(&self) -> &'static str {
        loss_name(self.kind)
    }

    /// Valeurs brutes ramenées dans l'espace d'entrée du modèle.
    pub fn scaled(&self, raw: &[f32]) -> Vec<f32> {
        raw.iter()
            .enumerate()
            .map(|(i, &v)| match &self.scaling {
                Some((mean, std)) => (v - mean[i]) / std[i],
                None => v,
            })
            .collect()
    }

    /// L'inverse de `scaled` : des valeurs du modèle aux valeurs du fichier.
    pub fn unscaled(&self, row: &[f32]) -> Vec<f32> {
        match &self.scaling {
            Some((mean, std)) => row.iter().zip(mean).zip(std).map(|((v, m), s)| v * s + m).collect(),
            None => row.to_vec(),
        }
    }

    /// Le modèle sépare plus de deux classes, ou deux classes autres que 0 et 1.
    pub fn is_multi(&self) -> bool {
        !is_binary(&self.learned)
    }

    /// Les poids de `class` dans un softmax, par rapport à la moyenne des classes (voir
    /// `Lean`), et son biais. `None` pour les autres modèles ou une classe jamais apprise.
    pub fn leaning(&self, class: f32) -> Option<(Vec<f32>, f32)> {
        if self.class_weights.is_empty() {
            return None;
        }
        let c = self.learned.iter().position(|v| *v == class)?;
        let n = self.class_weights.len() as f32;
        let mean = |j: usize| self.class_weights.iter().map(|w| w[j]).sum::<f32>() / n;
        let weights = self.class_weights[c].iter().enumerate().map(|(j, w)| w - mean(j)).collect();
        Some((weights, self.class_biases[c] - self.class_biases.iter().sum::<f32>() / n))
    }

    /// Le modèle a un poids par colonne (ni voisins, ni arbre).
    pub fn has_weights(&self) -> bool {
        self.neighbors.is_none() && self.tree.is_none()
    }

    /// Le seuil d'une question de l'arbre, en unités du fichier.
    pub fn threshold(&self, split: &Split) -> f32 {
        match &self.scaling {
            Some((mean, std)) => split.threshold * std[split.feature] + mean[split.feature],
            None => split.threshold,
        }
    }

    /// Pourquoi `predict` donne ce résultat. `None` si `raw` n'a pas une valeur par colonne.
    pub fn explain(&self, raw: &[f32]) -> Option<Why> {
        self.explain_row(&self.scaled(raw))
    }

    /// Comme `explain`, pour une ligne déjà dans l'espace d'entrée du modèle.
    pub fn explain_row(&self, row: &[f32]) -> Option<Why> {
        if let Some(n) = &self.neighbors {
            let voter = |(i, distance): (usize, f32)| Voter { class: n.labels()[i], distance, values: self.unscaled(&n.rows()[i]) };
            let voters = n.nearest(row).ok()?.into_iter().map(voter).collect();
            return Some(Why::Votes(Votes { voters, chances: self.chances_row(row) }));
        }
        if let Some(tree) = &self.tree {
            let path = tree.path(row).ok()?;
            let raw = self.unscaled(row);
            let steps = path.windows(2).filter_map(|w| {
                let split = tree.nodes()[w[0]].split.as_ref()?;
                Some(TreeStep {
                    column: self.features.get(split.feature)?.clone(),
                    value: raw[split.feature],
                    threshold: self.threshold(split),
                    below: w[1] == split.left,
                    rows: tree.nodes()[w[1]].n_samples,
                })
            });
            let leaf = &tree.nodes()[*path.last()?];
            return Some(Why::Path(TreePath { steps: steps.collect(), rows: leaf.n_samples, value: leaf.value, shares: self.chances_row(row) }));
        }
        if !self.class_weights.is_empty() {
            let chances = self.chances_row(row);
            let class = chances.first()?.0;
            let (weights, bias) = self.leaning(class)?;
            let effect = explain_linear(&weights, bias, row, &self.center).ok()?;
            return Some(Why::Lean(Lean { class, effect, base: self.chances_row(&self.center), chances }));
        }
        let sum = explain_linear(&self.weights, self.bias, row, &self.center).ok()?;
        Some(if self.is_classifier() { Why::Push(sum) } else { Why::Sum(sum) })
    }

    /// Classifieurs : la probabilité de chaque classe apprise, selon le modèle du moteur. La
    /// première est sa réponse, puis la plus probable ; à égalité, l'ordre des classes.
    /// Vide pour une régression, ou si la ligne n'est pas lisible.
    pub fn chances(&self, raw: &[f32]) -> Vec<(f32, f32)> {
        self.chances_row(&self.scaled(raw))
    }

    /// Comme `chances`, pour une ligne déjà dans l'espace d'entrée du modèle.
    pub fn chances_row(&self, row: &[f32]) -> Vec<(f32, f32)> {
        if !self.is_classifier() {
            return Vec::new();
        }
        let rows = [row.to_vec()];
        let (shares, answer) = match &self.engine {
            Some(Engine(model)) => match (model.predict_class_proba(&rows), model.predict(&rows)) {
                (Ok(Some(mut p)), Ok(answer)) if p.len() == 1 && answer.len() == 1 => (p.remove(0), answer[0]),
                _ => return Vec::new(),
            },
            // régression logistique sans aucune epoch : poids nuls, classes à égalité
            None => (vec![1.0 / self.learned.len() as f32; self.learned.len()], self.learned.first().copied().unwrap_or(f32::NAN)),
        };
        if shares.len() != self.learned.len() || shares.iter().any(|s| s.is_nan()) || !self.learned.contains(&answer) {
            return Vec::new();
        }
        let mut chances: Vec<(f32, f32)> = self.learned.iter().copied().zip(shares).collect();
        // tri stable : à égalité, l'ordre des classes ; la réponse du modèle en tête
        chances.sort_by(|a, b| b.1.total_cmp(&a.1));
        if let Some(i) = chances.iter().position(|c| c.0 == answer) {
            chances[..=i].rotate_right(1);
        }
        chances
    }

    /// Prédiction à partir de valeurs brutes (non normalisées).
    /// Pour un classifieur : probabilité de la classe 1 avec deux classes 0 / 1, sinon la
    /// classe prédite (voir aussi `chances`).
    pub fn predict(&self, raw: &[f32]) -> f32 {
        self.predict_row(&self.scaled(raw))
    }

    /// Comme `predict`, pour une ligne déjà dans l'espace d'entrée du modèle.
    pub fn predict_row(&self, row: &[f32]) -> f32 {
        if self.is_classifier() && self.is_multi() {
            return self.chances_row(row).first().map_or(f32::NAN, |c| c.0);
        }
        if let (true, Some(Engine(model))) = (self.is_classifier(), &self.engine) {
            // probabilité du « oui », celle du modèle ; NaN si la ligne n'est pas lisible
            return model.predict_proba(&[row.to_vec()]).ok().flatten().and_then(|p| p.first().copied()).unwrap_or(f32::NAN);
        }
        if let Some(tree) = &self.tree {
            // part de « oui » ou moyenne du groupe d'arrivée ; NaN si la ligne n'est pas lisible
            return tree.path(row).ok().and_then(|p| p.last().copied()).map_or(f32::NAN, |leaf| tree.nodes()[leaf].value);
        }
        let mut y = self.bias;
        for (&w, &x) in self.weights.iter().zip(row) {
            y += w * x;
        }
        if self.is_classifier() { ml::utils::sigmoid::sigmoid(y) } else { y }
    }
}

/// Nom de la loss d'un bloc modèle.
pub fn loss_name(kind: BlockType) -> &'static str {
    if kind.is_classifier() { "log loss" } else { "MSE" }
}

/// Métriques d'un bloc « Évaluer », selon le type de modèle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Metrics {
    Regression { r2: f32, mae: f32, rmse: f32 },
    /// `auc` : absente si les lignes de vérification sont toutes de la même classe, ou s'il
    /// y a plus de deux classes. `averaged` : précision, rappel et F1 sont des moyennes sur
    /// les classes, pas ceux du « oui ».
    Classification { accuracy: f32, precision: f32, recall: f32, f1: f32, auc: Option<f32>, averaged: bool },
}

impl Metrics {
    /// Le score principal : R² ou accuracy.
    pub fn score(&self) -> f32 {
        match *self {
            Metrics::Regression { r2, .. } => r2,
            Metrics::Classification { accuracy, .. } => accuracy,
        }
    }

    pub fn score_name(&self) -> &'static str {
        match self {
            Metrics::Regression { .. } => "R²",
            Metrics::Classification { .. } => "Accuracy",
        }
    }

    /// Toutes les métriques, en (nom, valeur formatée).
    pub fn all(&self) -> Vec<(&'static str, String)> {
        use crate::fmt::num;
        match *self {
            Metrics::Regression { r2, mae, rmse } => vec![("R²", num(r2, 3)), ("MAE", num(mae, 2)), ("RMSE", num(rmse, 2))],
            Metrics::Classification { accuracy, precision, recall, f1, auc, averaged: mean } => {
                let name = if mean { averaged } else { scoring_label };
                let mut all = vec![
                    ("Accuracy", num(accuracy, 3)),
                    (name(Scoring::Precision), num(precision, 3)),
                    (name(Scoring::Recall), num(recall, 3)),
                    (name(Scoring::F1), num(f1, 3)),
                ];
                all.extend(auc.map(|a| ("AUC", num(a, 3))));
                all
            }
        }
    }

    /// La métrique secondaire : MAE ou F1.
    pub fn second(&self) -> (&'static str, String) {
        match *self {
            Metrics::Regression { mae, .. } => ("MAE", crate::fmt::num(mae, 2)),
            Metrics::Classification { f1, averaged: mean, .. } => {
                (if mean { averaged(Scoring::F1) } else { "F1" }, crate::fmt::num(f1, 3))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct EvalOut {
    pub model: usize,
    pub metrics: Metrics,
    pub y_true: Vec<f32>,
    pub y_pred: Vec<f32>,
    /// Lignes de vérification, dans l'espace d'entrée du modèle.
    pub x_test: Vec<Vec<f32>>,
    /// Plus proches voisins : taux de bonnes réponses selon le nombre de voisins.
    pub k_curve: Option<KCurve>,
    /// Arbres : score (bonnes réponses ou R²) selon la profondeur maximale.
    pub depth_curve: Option<KCurve>,
    /// Deux classes : la courbe ROC sur les lignes de vérification.
    pub roc: Option<RocCurve>,
    /// Classifieurs : toutes les réponses possibles, et comment les nommer.
    pub classes: Classes,
    /// Classifieurs : réel (lignes) et prédit (colonnes), pour toutes les classes.
    pub matrix: Option<ClassMatrix>,
}

/// Score pour k = 1, 2, … voisins ou niveaux de questions (indice `i` ↔ `k = i + 1`).
#[derive(Debug, Clone)]
pub struct KCurve {
    /// La valeur du modèle entraîné.
    pub k: usize,
    pub train: Vec<f32>,
    pub test: Vec<f32>,
}

/// Au plus ce nombre de lignes interrogées par courbe : le calcul reste rapide.
const K_CURVE_ROWS: usize = 400;

/// Taux de bonnes réponses du vote des `k` plus proches (k = 1..=`k_max`) pour les
/// lignes `(xq, yq)`, comparées aux lignes mémorisées `(xr, yr)`. Les voisins et le vote
/// sont ceux du moteur (`nearest`, `Ballot`) : la réponse pour un k est celle du modèle.
///
/// Les lignes interrogées sont indépendantes : elles se répartissent sur `parallelism`
/// threads, et les bonnes réponses (des entiers) sont additionnées ensuite, dans l'ordre.
fn accuracy_by_k(xr: &[Vec<f32>], yr: &[f32], xq: &[Vec<f32>], yq: &[f32], k_max: usize, parallelism: &Parallelism) -> Vec<f32> {
    let mut classes = yr.to_vec();
    classes.sort_by(f32::total_cmp);
    classes.dedup();
    let numbers: Vec<usize> = yr.iter().map(|y| classes.partition_point(|c| c < y)).collect();
    let step = (xq.len() / K_CURVE_ROWS).max(1);
    let rows: Vec<(&Vec<f32>, f32)> = xq.iter().zip(yq.iter().copied()).step_by(step).collect();
    let answers = parallelism.map(&rows, |&(row, truth)| {
        // voisin après voisin, la tête du vote est la réponse pour k = 1, 2, …
        let mut ballot = Ballot::new(classes.len());
        nearest(xr, row, k_max).into_iter().map(|(r, _)| classes[ballot.add(numbers[r])] == truth).collect::<Vec<bool>>()
    });
    let mut hits = vec![0usize; k_max];
    for right in &answers {
        for (h, &ok) in hits.iter_mut().zip(right) {
            *h += ok as usize;
        }
    }
    hits.iter().map(|h| *h as f32 / rows.len().max(1) as f32).collect()
}

/// Un arbre entraîné hors du moteur de blocs : `fit` est déterministe, on retrouve donc
/// exactement celui du bloc avec les mêmes réglages.
fn fit_tree(kind: BlockType, max_depth: Option<usize>, min_split: usize, x: &[Vec<f32>], y: &[f32]) -> Result<DecisionTree, String> {
    let mut tree = DecisionTree::new(kind.task()).with_min_samples_split(min_split);
    if let Some(d) = max_depth {
        tree = tree.with_max_depth(d);
    }
    tree.fit(x, y).map_err(err)?;
    Ok(tree)
}

/// La courbe va au moins jusqu'à cette profondeur, si les données le permettent.
const DEPTH_CURVE: usize = 15;

/// Score selon la profondeur maximale. Un seul arbre suffit : chaque question est choisie
/// sans connaître la limite, donc un arbre limité à `d` est l'arbre profond coupé au niveau `d`.
/// `None` si l'arbre n'a aucune question, ou si un score est indéfini.
/// Les profondeurs sont notées en parallèle (`parallelism`), chacune indépendamment.
fn depth_curve(
    kind: BlockType,
    params: &Params,
    train: (&[Vec<f32>], &[f32]),
    test: (&[Vec<f32>], &[f32]),
    parallelism: &Parallelism,
) -> Result<Option<KCurve>, String> {
    let limit = params.depth_limit().map(|d| d.max(DEPTH_CURVE));
    let deep = fit_tree(kind, limit, params.min_split, train.0, train.1)?;
    if deep.depth() == 0 {
        return Ok(None);
    }
    let depths: Vec<usize> = (1..=deep.depth()).collect();
    let scores = |(x, y): (&[Vec<f32>], &[f32])| -> Option<Vec<f32>> {
        parallelism
            .map(&depths, |&d| {
                // les réponses du moteur, l'arbre coupé à cette profondeur
                let pred = deep.predict_at_depth(x, d).ok()?;
                if kind.is_classifier() {
                    let hits = pred.iter().zip(y).filter(|(p, y)| p == y).count();
                    Some(hits as f32 / y.len().max(1) as f32)
                } else {
                    r2(y, &pred).ok()
                }
            })
            .into_iter()
            .collect()
    };
    let k = params.depth_limit().map_or(deep.depth(), |d| d.min(deep.depth()));
    Ok(scores(train).zip(scores(test)).map(|(train, test)| KCurve { k, train, test }))
}

impl EvalOut {
    /// Au plus `max` lignes de vérification à montrer : les premières, ou celles où le
    /// modèle se trompe le plus. Une classe bien prédite n'est pas une erreur ; deux classes
    /// mal prédites se valent (leurs numéros n'ont pas d'ordre) : celles du début du fichier.
    pub fn rows_to_show(&self, errors: bool, max: usize) -> Vec<usize> {
        let mut rows: Vec<usize> = (0..self.y_true.len()).collect();
        if errors {
            let gap = |i: usize| (self.y_true[i] - self.y_pred[i]).abs();
            if matches!(self.metrics, Metrics::Classification { .. }) {
                rows.retain(|&i| gap(i) > 0.0);
                rows.truncate(max);
                return rows;
            }
            rows.sort_by(|&a, &b| gap(b).total_cmp(&gap(a)));
        }
        rows.truncate(max);
        rows
    }

    /// Matrice de confusion à deux classes 0 / 1 : [[VN, FP], [FN, VP]] (ligne = réel,
    /// colonne = prédit). `None` avec d'autres classes : voir `matrix`.
    pub fn confusion(&self) -> Option<[[usize; 2]; 2]> {
        let m = self.matrix.as_ref().filter(|m| m.classes == [0.0, 1.0])?;
        Some([[m.counts[0][0], m.counts[0][1]], [m.counts[1][0], m.counts[1][1]]])
    }

    /// Précision, rappel et F1 de chaque classe, dans l'ordre des classes. Vide pour une régression.
    pub fn scores(&self) -> Vec<ClassScore> {
        self.matrix.as_ref().map(ClassMatrix::per_class).unwrap_or_default()
    }

    /// Les erreurs les plus fréquentes : (classe réelle, classe prédite, lignes).
    pub fn confusions(&self) -> Vec<(f32, f32, usize)> {
        let Some(m) = &self.matrix else { return Vec::new() };
        let mut out = Vec::new();
        for (i, row) in m.counts.iter().enumerate() {
            out.extend(row.iter().enumerate().filter(|(j, n)| *j != i && **n > 0).map(|(j, n)| (m.classes[i], m.classes[j], *n)));
        }
        out.sort_by_key(|c| std::cmp::Reverse(c.2));
        out
    }
}

// ---------- compilation ----------

struct Compiled {
    pipeline: Pipeline,
    gui_to_lib: HashMap<usize, LibId>,
    lib_to_gui: HashMap<LibId, usize>,
    /// Colonnes numériques de chaque bloc « Charger CSV » (après exclusion).
    headers: HashMap<usize, Vec<String>>,
    /// Colonnes de texte de chaque bloc « Charger CSV » (après exclusion).
    texts: HashMap<usize, Vec<String>>,
    rows: HashMap<usize, usize>,
    /// CSV filtrés écrits pour cette exécution, supprimés à la fin.
    _temp_files: TempFiles,
}

/// Fichiers temporaires supprimés quand l'exécution se termine (ou si la compilation échoue).
#[derive(Default)]
struct TempFiles(Vec<String>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn compile(graph: &Graph) -> Result<Compiled, String> {
    if graph.nodes.is_empty() {
        return Err("Le plan de travail est vide : ajoutez un bloc « Charger CSV ».".into());
    }
    if let Some((id, port)) = graph.unconnected_inputs().first() {
        let title = graph.kind(*id).map_or("?", BlockType::title);
        return Err(format!("Entrée « {port} » de « {title} » non reliée."));
    }

    let mut p = Pipeline::new();
    let mut gui_to_lib = HashMap::new();
    let mut lib_to_gui = HashMap::new();
    let mut headers = HashMap::new();
    let mut texts = HashMap::new();
    let mut rows = HashMap::new();
    // le contenu des cibles, par bloc « Charger CSV » et par colonne
    let mut targets_read: HashMap<(usize, String), TargetColumn> = HashMap::new();
    let mut temp_files = TempFiles::default();

    // les fichiers d'abord : « Encoder le texte » a besoin de connaître leurs colonnes
    let is_load = |n: &&Node| n.kind == BlockType::LoadCsv;
    for node in graph.nodes.iter().filter(is_load).chain(graph.nodes.iter().filter(|n| !is_load(n))) {
        let mut params = node.params.clone();
        match node.kind {
            BlockType::LoadCsv => {
                if params.path.is_empty() {
                    return Err("Le bloc « Charger CSV » n'a pas de fichier.".into());
                }
                let dataset = load_csv(&params.path)
                    .map_err(|e| format!("Lecture de {} impossible : {e}", params.path))?;
                let all = dataset.headers().to_vec();
                let all_texts: Vec<String> = dataset.text_columns().iter().map(|t| t.name().to_string()).collect();
                // les cibles en aval (directement ou après « Encoder le texte ») ne sont jamais retirées
                // (les étiquettes écartées par « Choisir les colonnes » non plus)
                let targets: Vec<String> = graph
                    .nodes
                    .iter()
                    .filter(|n| n.kind == BlockType::SelectTarget || (n.kind == BlockType::SelectFeatures && !n.params.target.is_empty()))
                    .filter(|n| graph.upstream(n.id, |k| k == BlockType::LoadCsv) == Some(node.id))
                    .map(|n| n.params.target.clone())
                    .collect();
                for t in &targets {
                    let column = match dataset.text_column(t) {
                        Ok(text) => TargetColumn::Text(text.clone()),
                        Err(_) => match dataset.column(t) {
                            Ok(values) => TargetColumn::Numbers(values),
                            Err(_) => continue,
                        },
                    };
                    targets_read.insert((node.id, t.clone()), column);
                }
                let excluded: Vec<&String> = params
                    .excluded
                    .iter()
                    .filter(|c| (all.contains(c) || all_texts.contains(c)) && !targets.contains(c))
                    .collect();
                if !excluded.is_empty() {
                    params.path = write_filtered_csv(node.id, &dataset, &excluded)?;
                    temp_files.0.push(params.path.clone());
                }
                let kept = |names: &[String]| -> Vec<String> {
                    names.iter().filter(|h| !excluded.contains(h)).cloned().collect()
                };
                headers.insert(node.id, kept(&all));
                texts.insert(node.id, kept(&all_texts));
                rows.insert(node.id, dataset.n_row());
            }
            BlockType::SelectTarget => {
                if params.target.is_empty() {
                    return Err("Le bloc « Choisir la cible » n'a pas de colonne cible.".into());
                }
            }
            _ => {}
        }
        let mut kind = params.engine(node.kind);
        if let BlockKind::OneHotEncode { target } = &mut kind {
            *target = kept_target(graph, &texts, node.id)?;
        }
        if let (BlockKind::GridSearch { fold_prep, .. } | BlockKind::CrossValidate { fold_prep, .. }, Some(prep)) =
            (&mut kind, graph.fold_prep(node.id))
        {
            *fold_prep = prep
                .steps
                .iter()
                .filter_map(|id| graph.node(*id))
                .map(|n| match n.kind {
                    BlockType::Impute => PrepStep::Impute(n.params.fill.engine()),
                    _ => PrepStep::Scale,
                })
                .collect();
        }
        let id = p.add_blocks(kind);
        gui_to_lib.insert(node.id, id);
        lib_to_gui.insert(id, node.id);
    }

    let preps: HashMap<usize, FoldPrep> = graph
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, BlockType::GridSearch | BlockType::CrossValidate))
        .filter_map(|n| Some((n.id, graph.fold_prep(n.id)?)))
        .collect();
    for e in &graph.edges {
        // « Validation croisée » ne lit que les lignes non préparées, reliées plus bas
        if e.to_port == X && preps.contains_key(&e.to) && graph.kind(e.to) == Some(BlockType::CrossValidate) {
            continue;
        }
        p.connect(
            gui_to_lib[&e.from],
            e.from_port,
            gui_to_lib[&e.to],
            e.to_port,
        )
        .map_err(|err| err.to_string())?;
    }
    for (id, prep) in &preps {
        connect_raw_rows(graph, &mut p, &gui_to_lib, *id, prep)?;
    }

    // l'étiquette connue doit exister dans le fichier
    for node in graph.nodes.iter().filter(|n| n.kind == BlockType::SelectFeatures && !n.params.target.is_empty()) {
        if let Some(load) = graph.upstream(node.id, |k| k == BlockType::LoadCsv)
            && !texts[&load].contains(&node.params.target)
            && !headers[&load].contains(&node.params.target)
        {
            return Err(format!("Colonne étiquette « {} » introuvable.", node.params.target));
        }
    }
    // la cible doit exister dans le fichier
    for node in graph
        .nodes
        .iter()
        .filter(|n| n.kind == BlockType::SelectTarget)
    {
        if let Some(load) = graph.upstream(node.id, |k| k == BlockType::LoadCsv) {
            if !texts[&load].contains(&node.params.target) && !headers[&load].contains(&node.params.target) {
                return Err(format!(
                    "Colonne cible « {} » introuvable.",
                    node.params.target
                ));
            }
        }
    }

    // les réponses elles-mêmes, avant tout entraînement : la colonne entière, pour que le
    // message ne dépende pas des lignes tirées au sort par « Séparer »
    for node in &graph.nodes {
        // « Évaluer » peut lire les réponses d'un second fichier
        let model = match node.kind {
            BlockType::Evaluate => graph.input_link(node.id, MODEL).and_then(|l| graph.model_kind(l.from)),
            _ if node.kind.trains() && !node.kind.is_clustering() => Some(node.model_kind()),
            _ => None,
        };
        let (Some(model), Some(select)) = (model, graph.target_of(node.id)) else { continue };
        let Some(load) = graph.upstream(select.id, |k| k == BlockType::LoadCsv) else { continue };
        let Some(column) = targets_read.get(&(load, select.params.target.clone())) else { continue };
        check_target(&select.params.target, column, model).map_err(|e| match node.kind {
            BlockType::GridSearch | BlockType::CrossValidate => format!("« {} » : {e}", node.kind.title()),
            _ => e,
        })?;
    }

    Ok(Compiled {
        pipeline: p,
        gui_to_lib,
        lib_to_gui,
        headers,
        texts,
        rows,
        _temp_files: temp_files,
    })
}

/// La colonne à prédire, telle que lue dans le fichier.
enum TargetColumn {
    Numbers(Vec<f32>),
    Text(TextColumn),
}

/// Le modèle peut-il apprendre cette colonne ? Sinon, pourquoi, en français.
fn check_target(name: &str, column: &TargetColumn, model: BlockType) -> Result<(), String> {
    use ml::error::error::ForgeError;
    let missing = |i: usize| err(ForgeError::MissingLabel { context: "Studio::target", column: name.to_string(), row: i + 1 });
    match column {
        TargetColumn::Text(_) if !model.is_classifier() => Err(format!(
            "La colonne « {name} » contient du texte : « {} » ne prédit que des nombres. Choisissez « {} », « {} » ou « {} », qui prédisent une catégorie.",
            model.title(),
            BlockType::LogisticRegression.title(),
            BlockType::KNearestNeighbors.title(),
            BlockType::ClassificationTree.title(),
        )),
        TargetColumn::Text(text) => {
            if let Some(i) = text.values().iter().position(|v| v.trim().is_empty()) {
                return Err(missing(i));
            }
            match distinct_categories(text).len() {
                0 | 1 => Err(format!("La colonne « {name} » a le même texte sur toutes les lignes : il n'y a rien à prédire.")),
                n if n > MAX_CLASSES => Err(err(ForgeError::TooManyCategories {
                    context: "LabelEncoder::fit",
                    column: name.to_string(),
                    count: n,
                    max: MAX_CLASSES,
                })),
                _ => Ok(()),
            }
        }
        TargetColumn::Numbers(y) if model.is_classifier() => {
            if let Some(i) = y.iter().position(|v| v.is_nan()) {
                return Err(missing(i));
            }
            distinct_classes("Studio::target", y).map(|_| ()).map_err(err)
        }
        TargetColumn::Numbers(_) => Ok(()),
    }
}

/// La cible de texte qu'un bloc « Encoder le texte » doit laisser intacte. Il n'en garde
/// qu'une : deux modèles qui prédisent deux textes ont besoin chacun du leur.
fn kept_target(graph: &Graph, texts: &HashMap<usize, Vec<String>>, encoder: usize) -> Result<Option<String>, String> {
    let names = graph.upstream(encoder, |k| k == BlockType::LoadCsv).and_then(|l| texts.get(&l));
    let mut targets = graph.targets_after(encoder).into_iter().filter(|t| names.is_some_and(|n| n.contains(t)));
    match (targets.next(), targets.next()) {
        (Some(a), Some(b)) => Err(format!(
            "« {} » est relié à deux cibles de texte, « {a} » et « {b} ». Ajoutez un bloc « {} » pour chacune.",
            BlockType::OneHotEncode.title(),
            BlockType::OneHotEncode.title(),
        )),
        (target, _) => Ok(target),
    }
}

/// Relie un bloc à plis aux lignes non préparées. Les blocs « Séparer » traversés sont
/// rejoués à l'identique (même graine, donc mêmes lignes) par des blocs moteur sans
/// équivalent à l'écran : absents de `lib_to_gui`, ils n'envoient aucun événement.
fn connect_raw_rows(
    graph: &Graph,
    p: &mut Pipeline,
    gui_to_lib: &HashMap<usize, LibId>,
    id: usize,
    prep: &FoldPrep,
) -> Result<(), String> {
    let (mut from, mut port) = (gui_to_lib[&prep.source.0], prep.source.1);
    for (split, out) in &prep.splits {
        let node = graph.node(*split).ok_or("Bloc « Séparer » introuvable")?;
        let y = graph.input_link(*split, Y).ok_or("Entrée « y » de « Séparer » non reliée.")?;
        let copy = p.add_blocks(node.params.engine(node.kind));
        p.connect(from, port, copy, X).map_err(|e| e.to_string())?;
        p.connect(gui_to_lib[&y.from], y.from_port, copy, Y).map_err(|e| e.to_string())?;
        (from, port) = (copy, *out);
    }
    let to_port = if graph.kind(id) == Some(BlockType::GridSearch) { X_RAW } else { X };
    p.connect(from, port, gui_to_lib[&id], to_port).map_err(|e| e.to_string())
}

/// Champ CSV entre guillemets s'il contient un séparateur, un guillemet ou un saut de ligne.
fn csv_field(s: &str) -> String {
    if s.contains([',', ';', '\t', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Réécrit le CSV sans les colonnes exclues. Les colonnes de texte restantes suivent
/// les colonnes numériques (« Encoder le texte » les traite par leur nom).
fn write_filtered_csv(id: usize, dataset: &Dataset, excluded: &[&String]) -> Result<String, String> {
    let headers = dataset.headers();
    let keep: Vec<usize> = (0..headers.len())
        .filter(|&i| !excluded.contains(&&headers[i]))
        .collect();
    let texts: Vec<_> = dataset
        .text_columns()
        .iter()
        .filter(|t| !excluded.iter().any(|e| e.as_str() == t.name()))
        .collect();
    let mut out = keep
        .iter()
        .map(|&i| csv_field(&headers[i]))
        .chain(texts.iter().map(|t| csv_field(t.name())))
        .collect::<Vec<_>>()
        .join(",");
    out.push('\n');
    for (r, row) in dataset.rows().iter().enumerate() {
        let line: Vec<String> = keep
            .iter()
            .map(|&i| row[i].to_string())
            .chain(texts.iter().map(|t| csv_field(&t.values()[r])))
            .collect();
        // une seule colonne, vide : une ligne vide serait sautée à la relecture
        if let [only] = line.as_slice() {
            if only.is_empty() {
                out.push_str("\"\"\n");
                continue;
            }
        }
        out.push_str(&line.join(","));
        out.push('\n');
    }
    // compteur global : deux exécutions en parallèle (tests) n'écrivent jamais le même fichier
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("forge_studio_{}_{id}_{n}.csv", std::process::id()));
    std::fs::write(&path, out).map_err(|e| format!("Écriture du CSV filtré impossible : {e}"))?;
    Ok(path.to_string_lossy().to_string())
}

// ---------- exécution ----------

pub fn run(graph: Graph, controls: Arc<Controls>, tx: UnboundedSender<RunEvent>) {
    // pendant une pause, les entraînements déjà lancés en parallèle attendent eux aussi, à
    // leur epoch suivante (« Arrêter » et « Annuler » les libèrent)
    let parallelism = controls.parallelism.clone().with_pause({
        let c = controls.clone();
        Arc::new(move || c.paused.load(Ordering::Relaxed) && !c.stop.load(Ordering::Relaxed) && !c.cancel.load(Ordering::Relaxed))
    })
    // « Annuler » arrête aussi les entraînements parallèles en cours, sans attendre la fin
    // de celui que les autres attendent
    .with_cancel({
        let c = controls.clone();
        Arc::new(move || c.cancel.load(Ordering::Relaxed))
    });
    let last = match run_with_parallelism(&graph, &controls, parallelism, &|ev| {
        let _ = tx.unbounded_send(ev);
    }) {
        Ok(_) if controls.cancel.load(Ordering::Relaxed) => RunEvent::Cancelled,
        Ok(result) => RunEvent::Done(Arc::new(result)),
        Err(_) if controls.cancel.load(Ordering::Relaxed) => RunEvent::Cancelled,
        Err(e) => RunEvent::Failed(e),
    };
    let _ = tx.unbounded_send(last);
}

fn run_inner(
    graph: &Graph,
    controls: &Controls,
    tx: &UnboundedSender<RunEvent>,
) -> Result<RunResult, String> {
    run_with(graph, controls, &|ev| {
        let _ = tx.unbounded_send(ev);
    })
}

/// Exécute le graphe ; `send` reçoit chaque événement sur le thread du moteur,
/// avant que les commandes (pause, arrêt, annulation) soient relues.
pub fn run_with(graph: &Graph, controls: &Controls, send: &dyn Fn(RunEvent)) -> Result<RunResult, String> {
    run_with_parallelism(graph, controls, controls.parallelism.clone(), send)
}

/// Comme `run_with`, avec ces threads (et leur pause) pour les entraînements indépendants.
fn run_with_parallelism(graph: &Graph, controls: &Controls, parallelism: Parallelism, send: &dyn Fn(RunEvent)) -> Result<RunResult, String> {
    let c = compile(graph)?;

    let mut started: HashMap<LibId, Instant> = HashMap::new();
    // temps en pause au début de chaque bloc, et les blocs qui peuvent attendre une pause
    // (ceux qui racontent des epochs ou une progression)
    let mut paused_at_start: HashMap<LibId, Duration> = HashMap::new();
    let mut pausable: std::collections::HashSet<LibId> = std::collections::HashSet::new();
    let mut durations: HashMap<LibId, Duration> = HashMap::new();
    let mut losses: HashMap<LibId, Vec<f32>> = HashMap::new();
    let mut manual_stop: Vec<LibId> = Vec::new();
    let mut pending: Vec<f32> = Vec::new();
    let mut last_flush = Instant::now();
    // le bloc en cours : une erreur du moteur le concerne
    let mut current: Option<LibId> = None;
    // « Arrêter » a mis fin à la recherche du bloc en cours
    let mut search_stopped = false;

    let shop = execute_with(&c.pipeline, parallelism.clone(), &mut |event| match event {
        ExecEvent::BlockStarted { node } => {
            if controls.cancel.load(Ordering::Relaxed) {
                return Control::Stop;
            }
            started.insert(node, Instant::now());
            paused_at_start.insert(node, controls.paused_total());
            current = Some(node);
            search_stopped = false;
            if let Some(&g) = c.lib_to_gui.get(&node) {
                // un « Arrêter » visait l'entraînement précédent : il ne doit pas couper celui-ci
                if graph.kind(g).is_some_and(BlockType::trains) {
                    controls.stop.store(false, Ordering::Relaxed);
                }
                send(RunEvent::Started(g));
            }
            Control::Continue
        }
        ExecEvent::Progress { node, done, total } => {
            if let Some(&g) = c.lib_to_gui.get(&node) {
                send(RunEvent::Progress { node: g, done, total });
            }
            // la recherche est finie : un « Arrêter » reçu pendant le dernier pli la
            // visait, pas le ré-entraînement ; un arrêt demandé ensuite vaut pour ses passes
            if done >= total {
                controls.stop.store(false, Ordering::Relaxed);
                return Control::Continue;
            }
            // pause entre deux entraînements (sa durée est décomptée à la fin du bloc)
            pausable.insert(node);
            wait_while_paused(controls);
            if controls.cancel.load(Ordering::Relaxed) {
                return Control::Stop;
            }
            // « Arrêter » met fin à la recherche : le meilleur réglage déjà évalué est
            // ré-entraîné en entier, puis la suite du pipeline s'exécute normalement.
            // Pour « Validation croisée », les plis déjà notés sont gardés (au moins 2).
            if controls.stop.swap(false, Ordering::Relaxed) {
                search_stopped = true;
                return Control::Stop;
            }
            Control::Continue
        }
        ExecEvent::Epoch { node, info } => {
            losses.entry(node).or_default().push(info.loss);
            pending.push(info.loss);
            if last_flush.elapsed() > Duration::from_millis(50) {
                if let Some(&g) = c.lib_to_gui.get(&node) {
                    send(RunEvent::Losses {
                        node: g,
                        chunk: std::mem::take(&mut pending),
                    });
                }
                last_flush = Instant::now();
            }
            // pause : on attend sans rendre la main au moteur ; le temps passé en
            // pause ne compte pas dans la durée d'entraînement
            pausable.insert(node);
            wait_while_paused(controls);
            if controls.stop.load(Ordering::Relaxed) || controls.cancel.load(Ordering::Relaxed) {
                manual_stop.push(node);
                Control::Stop
            } else {
                Control::Continue
            }
        }
        ExecEvent::BlockFinished { node } => {
            current = None;
            if let Some(t) = started.get(&node) {
                // le temps en pause pendant le bloc ne compte pas, s'il a pu attendre (les plis
                // parallèles attendent dans le moteur, l'appelant dans les rappels)
                let paused = if pausable.contains(&node) {
                    controls.paused_total().saturating_sub(paused_at_start.get(&node).copied().unwrap_or_default())
                } else {
                    Duration::ZERO
                };
                durations.insert(node, t.elapsed().saturating_sub(paused));
            }
            if let Some(&g) = c.lib_to_gui.get(&node) {
                if !pending.is_empty() {
                    send(RunEvent::Losses {
                        node: g,
                        chunk: std::mem::take(&mut pending),
                    });
                }
                send(RunEvent::Finished(g));
            }
            Control::Continue
        }
    })
    .map_err(|e| {
        match current.and_then(|n| c.lib_to_gui.get(&n)).and_then(|g| graph.node(*g)) {
            // arrêtée sans réglage évalué : le moteur peut renvoyer l'échec d'une
            // combinaison précédente, mais toutes n'ont pas été essayées
            Some(n) if n.kind == BlockType::GridSearch && search_stopped => {
                err(ml::error::error::ForgeError::Cancelled { context: "GridSearch::fit" })
            }
            Some(n) if matches!(n.kind, BlockType::GridSearch | BlockType::CrossValidate) => folds_err(e, n.kind, n.model_kind()),
            _ => err(e),
        }
    })?;

    let ctx = Extract {
        graph,
        c: &c,
        shop: &shop,
    };
    let mut result = RunResult::default();
    for node in &graph.nodes {
        let lib = c.gui_to_lib[&node.id];
        let out = match node.kind {
            BlockType::LoadCsv => NodeOutput::Load {
                rows: c.rows[&node.id],
                cols: c.headers[&node.id].len() + c.texts[&node.id].len(),
            },
            BlockType::SelectTarget => NodeOutput::Target {
                features: ctx.features(node.id).len(),
            },
            BlockType::TrainTestSplit => NodeOutput::Split {
                train: ctx.value(lib, Y_TRAIN)?.as_target().map_err(err)?.len(),
                test: ctx.value(lib, Y_TEST)?.as_target().map_err(err)?.len(),
            },
            BlockType::Normalisation => NodeOutput::Norm,
            BlockType::SelectFeatures => NodeOutput::Features {
                features: ctx.value(lib, X)?.as_features().map_err(err)?.first().map_or(0, Vec::len),
                label: (!node.params.target.is_empty()).then(|| node.params.target.clone()),
            },
            BlockType::KMeans => {
                let mut out = ctx.clusters(node.id, durations.get(&lib))?;
                out.curve = ctx.curve(node, &parallelism, controls, send)?;
                send(RunEvent::Finished(node.id));
                NodeOutput::Clusters(out)
            }
            BlockType::ClusterReport => {
                let report = ctx.value(lib, REPORT)?.as_cluster_report().map_err(err)?;
                let model = graph.input_link(node.id, CLUSTERER).ok_or("Aucun regroupement relié")?;
                NodeOutput::ClusterReport {
                    model: model.from,
                    inertia: report.inertia,
                    silhouette: report.silhouette,
                    sizes: report.sizes.clone(),
                }
            }
            BlockType::OneHotEncode => {
                let before = ctx.input(node.id, DATASET)?.as_dataset().map_err(err)?;
                let after = ctx.value(lib, DATASET)?.as_dataset().map_err(err)?;
                // colonnes constantes : on refait le fit (même réglage que le bloc) et
                // on demande à l'encodeur lui-même, seule source de la règle
                let skipped = ctx.encoder(node.id)?.map_or(0, |e| e.skipped_columns().len());
                NodeOutput::OneHot {
                    columns: before.text_columns().len() - after.text_columns().len(),
                    added: after.n_cols() - before.n_cols(),
                    skipped,
                }
            }
            BlockType::Impute => NodeOutput::Impute {
                filled: ctx.input(node.id, X)?.as_features().map_err(err)?.iter().flatten().filter(|v| v.is_nan()).count(),
            },
            BlockType::SimpleRegression
            | BlockType::MultipleRegression
            | BlockType::RidgeRegression
            | BlockType::LogisticRegression
            | BlockType::KNearestNeighbors
            | BlockType::RegressionTree
            | BlockType::ClassificationTree => {
                let stop = if !node.kind.is_iterative() {
                    StopReason::Direct
                } else if manual_stop.contains(&lib) {
                    StopReason::Manual
                } else if losses.get(&lib).map_or(0, Vec::len) < node.params.epochs {
                    StopReason::Tolerance
                } else {
                    StopReason::MaxEpochs
                };
                let l = losses.remove(&lib).unwrap_or_default();
                NodeOutput::Model(ctx.model(node.id, node.kind, &node.params, stop, l, durations.get(&lib))?)
            }
            BlockType::GridSearch => {
                let report = ctx.value(lib, SEARCH)?.as_search().map_err(err)?.clone();
                let kind = node.model_kind();
                let params = ctx.effective_params(node.id)?;
                let l = losses.remove(&lib).unwrap_or_default();
                // les passes envoyées sont celles du ré-entraînement du meilleur réglage
                let stop = if !kind.is_iterative() {
                    StopReason::Direct
                } else if manual_stop.contains(&lib) {
                    StopReason::Manual
                } else {
                    StopReason::MaxEpochs
                };
                let model = ctx.model(node.id, kind, &params, stop, l, durations.get(&lib))?;
                NodeOutput::Search(SearchOut::new(model, report))
            }
            BlockType::CrossValidate => {
                let n_features = ctx.input(node.id, X)?.as_features().map_err(err)?.first().map_or(0, Vec::len);
                NodeOutput::Validation(ValidationOut {
                    model: node.model_kind(),
                    settings: settings_label(node),
                    features: ctx.feature_names(node.id, n_features),
                    classes: if node.model_kind().is_classifier() { ctx.classes(node.id)? } else { Classes::default() },
                    report: ctx.value(lib, VALIDATION)?.as_validation().map_err(err)?.clone(),
                    duration: durations.get(&lib).copied().unwrap_or_default(),
                })
            }
            BlockType::Evaluate => {
                let report = ctx.value(lib, REPORT)?.as_report().map_err(err)?;
                let model = graph.input_link(node.id, MODEL).ok_or("Aucun modèle relié")?;
                let mut classes = Classes::default();
                let (metrics, roc, matrix) = match report {
                    &EvaluationReport::Regression { r2, mae, rmse, .. } => (Metrics::Regression { r2, mae, rmse }, None, None),
                    EvaluationReport::Classification { accuracy, precision, recall, f1, roc, matrix, .. } => {
                        classes = ctx.classes(model.from)?;
                        if classes.yes_no() && !matrix.is_binary() {
                            let other = matrix.classes.iter().find(|c| !is_binary(&[**c])).copied().unwrap_or_default();
                            return Err(format!(
                                "Les lignes de vérification contiennent la classe {other}, alors que le modèle n'a appris que 0 et 1. Vérifiez que les deux fichiers ont la même colonne à prédire."
                            ));
                        }
                        // un second fichier peut avoir des classes de plus : après celles du
                        // modèle, qui gardent leur place et leur couleur
                        classes = classes.with_extra(&matrix.classes);
                        let auc = roc.as_ref().map(RocCurve::auc);
                        // hors oui / non (deux noms compris), le moteur donne la moyenne des classes
                        let m = Metrics::Classification { accuracy: *accuracy, precision: *precision, recall: *recall, f1: *f1, auc, averaged: !classes.yes_no() };
                        (m, roc.clone(), Some(matrix.clone()))
                    }
                };
                let y_test = &ctx.answers(node.id, model.from)?[..];
                let x_test = ctx.input(node.id, X)?.as_features().map_err(err)?;
                let k_curve = match graph.node(model.from) {
                    Some(m) if m.model_kind() == BlockType::KNearestNeighbors => {
                        let k = ctx.effective_params(m.id)?.k;
                        let x_train = ctx.input(m.id, X)?.as_features().map_err(err)?;
                        let y_train = &ctx.answers(m.id, m.id)?[..];
                        let k_max = k.max(25).min(y_train.len());
                        Some(KCurve {
                            k,
                            train: accuracy_by_k(x_train, y_train, x_train, y_train, k_max, &parallelism),
                            test: accuracy_by_k(x_train, y_train, x_test, y_test, k_max, &parallelism),
                        })
                    }
                    _ => None,
                };
                let depth_curve = match graph.node(model.from) {
                    Some(m) if m.model_kind().is_tree() => {
                        let x_train = ctx.input(m.id, X)?.as_features().map_err(err)?;
                        let y_train = &ctx.answers(m.id, m.id)?[..];
                        depth_curve(m.model_kind(), &ctx.effective_params(m.id)?, (x_train, y_train), (x_test, y_test), &parallelism)?
                    }
                    _ => None,
                };
                NodeOutput::Eval(EvalOut {
                    model: model.from,
                    metrics,
                    y_true: y_test.to_vec(),
                    y_pred: report.predictions().to_vec(),
                    x_test: x_test.to_vec(),
                    k_curve,
                    depth_curve,
                    roc,
                    classes,
                    matrix,
                })
            }
        };
        result.nodes.insert(node.id, out);
    }
    Ok(result)
}

/// Message d'erreur du moteur, en français pour les cas que l'utilisateur peut corriger.
fn err(e: ml::error::error::ForgeError) -> String {
    use ml::error::error::ForgeError;
    match e {
        ForgeError::TooManyCategories { context: "LabelEncoder::fit", column, count, max } => format!(
            "La colonne « {column} » a {count} textes différents (max {max} classes) : elle ressemble à un identifiant, pas à une catégorie à prédire. Choisissez une autre colonne."
        ),
        ForgeError::TooManyCategories { column, count, max, .. } => format!(
            "La colonne « {column} » a {count} valeurs différentes : trop pour l'encoder (max {max}). Excluez-la dans la page Données."
        ),
        ForgeError::InvalidConfig { context: "BlockKind::target", .. } => {
            "La cible contient du texte : ce modèle ne prédit que des nombres. Choisissez un modèle qui prédit une catégorie.".to_string()
        }
        ForgeError::ClassLabel { context: "BlockKind::evaluate", problem } => {
            use ml::error::error::LabelProblem;
            // l'étiquette vient telle quelle du moteur : citée sans relire son message anglais
            let quoted = |names: &[String]| {
                let mut shown: Vec<String> = names.iter().take(5).map(|n| format!("« {} »", crate::fmt::clip(n, 24))).collect();
                if names.len() > 5 {
                    shown.push("…".into());
                }
                shown.join(", ")
            };
            match problem {
                LabelProblem::Unknown { label: l, .. } => format!(
                    "Les lignes de vérification contiennent « {l} », une réponse que le modèle n'a jamais vue. Corrigez le fichier, ou ajoutez des exemples de « {l} » à l'apprentissage."
                ),
                LabelProblem::Named { label: l } => format!(
                    "Le modèle a appris des nombres, mais la cible des lignes de vérification contient du texte (« {l} »). Les deux fichiers doivent avoir la même colonne à prédire."
                ),
                LabelProblem::Numbered { label, known } => format!(
                    "Le modèle a appris des textes ({}), mais la cible des lignes de vérification contient des nombres ({label}). Les deux fichiers doivent avoir la même colonne à prédire.",
                    quoted(&known)
                ),
                LabelProblem::Unnamed { class, .. } => format!(
                    "La cible des lignes de vérification contient la classe {}, qui n'a aucun nom dans son fichier. Vérifiez que les deux fichiers ont la même colonne à prédire.",
                    crate::fmt::num(class, 0)
                ),
            }
        }
        ForgeError::InvalidParameter { name: "class label", expected, value, .. } if expected == CLASS_LABEL_EXPECTED => format!(
            "La cible contient {} : une classe doit être un nombre entier. Choisissez une autre colonne, ou un modèle qui prédit une valeur numérique.",
            // écrit à la française, sans arrondi : 2,0004 n'est pas un entier
            if value.is_finite() { crate::fmt::exact(value) } else { "une valeur illisible".into() }
        ),
        ForgeError::InvalidParameter { name: "class label", expected, value, .. } if expected == CLASS_LABEL_TOO_LARGE => format!(
            "La cible contient {} : c'est trop grand pour un numéro de classe. Vérifiez que vous avez choisi la bonne colonne.",
            crate::fmt::num(value, 0)
        ),
        ForgeError::TooManyClasses { count, max, .. } => format!(
            "La cible a {count} valeurs différentes (max {max} classes) : elle ressemble à un nombre à prédire. Choisissez un modèle qui prédit une valeur numérique."
        ),
        ForgeError::MissingLabel { column, row, .. } => format!(
            "La colonne cible « {column} » est vide à la ligne {row} (sans compter l'en-tête). Complétez cette case ou supprimez la ligne dans le fichier."
        ),
        ForgeError::InvalidParameter { name: "feature value", .. } => {
            "Une colonne contient une case vide ou un nombre illisible. Ajoutez « Compléter les manques » après « Choisir la cible », ou excluez la colonne dans la page Données.".to_string()
        }
        ForgeError::Cancelled { context: "GridSearch::fit" } => "Recherche arrêtée avant qu'une seule combinaison ait été évaluée sur tous ses plis : aucun réglage à garder. Relancez-la et laissez-la avancer davantage.".to_string(),
        ForgeError::Cancelled { context: "cross_validate" } => "Validation croisée arrêtée trop tôt : il faut au moins 2 plis notés pour donner une moyenne et un écart. Relancez-la et laissez-la avancer davantage.".to_string(),
        ForgeError::InvalidParameter { name: "n_splits", expected, value, .. } if expected.contains("smallest class") => format!(
            "Trop de plis ({value}) : la classe la plus rare n'a pas assez de lignes pour en placer une dans chaque pli. Réduisez le nombre de plis ou choisissez le découpage « K-fold »."
        ),
        ForgeError::InvalidParameter { name: "n_splits", value, .. } => format!(
            "Nombre de plis invalide ({value}) : il en faut au moins 2, et pas plus que de lignes reçues par le bloc."
        ),
        ForgeError::InvalidConfig { context: "SplitKind::check_task", .. } => {
            "Le découpage stratifié ne vaut que pour une catégorie : pour une valeur numérique, choisissez « Automatique » ou « K-fold ».".to_string()
        }
        ForgeError::InvalidConfig { context: "ParamGrid::candidates", .. } => {
            "Chaque réglage à optimiser doit avoir au moins une valeur à essayer.".to_string()
        }
        ForgeError::InvalidConfig { context: "Scoring::check_task", .. } => {
            "La mesure choisie ne correspond pas au modèle : une mesure d'écart pour une valeur numérique, précision, rappel ou F1 pour une catégorie.".to_string()
        }
        ForgeError::ConstantTarget { .. } => "La cible est constante dans les données notées (jeu de test ou pli de validation croisée) : le R² est indéfini. Agrandissez le jeu de test, réduisez le nombre de plis ou choisissez MAE.".to_string(),
        e => e.to_string(),
    }
}

/// Erreur d'un bloc à validation croisée (« Optimiser les paramètres », « Validation
/// croisée »). Les réglages communs (plis, découpage, mesure, cible) sont vérifiés
/// avant tout entraînement ; sinon, l'erreur est celle d'un pli. Pour la recherche,
/// c'est celle de la première combinaison en échec : toutes ont échoué.
fn folds_err(e: ml::error::error::ForgeError, block: BlockType, model: BlockType) -> String {
    use ml::error::error::ForgeError;
    let title = block.title();
    let search = block == BlockType::GridSearch;
    let ridge = model == BlockType::RidgeRegression;
    match e {
        ForgeError::Diverged { .. } if search => format!(
            "« {title} » : l'apprentissage a divergé pour toutes les combinaisons. Essayez des learning rates plus faibles{}.",
            if ridge { " ou des alphas plus petits" } else { "" }
        ),
        ForgeError::Diverged { .. } => format!(
            "« {title} » : l'apprentissage a divergé sur un pli. Choisissez un learning rate plus faible{}.",
            if ridge { " ou un alpha plus petit" } else { "" }
        ),
        ForgeError::InvalidParameter { context: "KNearestNeighbors::fit", name: "k", .. } if search => format!(
            "« {title} » : chaque nombre de voisins essayé dépasse les lignes d'apprentissage d'un pli. Essayez des valeurs plus petites."
        ),
        ForgeError::InvalidParameter { context: "KNearestNeighbors::fit", name: "k", value, .. } => format!(
            "« {title} » : {value} voisins, c'est plus que les lignes d'apprentissage d'un pli. Choisissez un nombre plus petit."
        ),
        ForgeError::InvalidParameter { context: "SearchSpace::build", name, value, .. } => format!(
            "« {title} » : valeur invalide pour « {} » ({value}).",
            param_name(name)
        ),
        ForgeError::EmptyData { context: "Imputer::fit" } => format!(
            "« {title} » : une colonne n'a aucune valeur dans les lignes d'apprentissage d'un pli. Réduisez le nombre de plis ou excluez cette colonne dans la page Données."
        ),
        // se suffit à lui-même : il nomme déjà le bloc
        e @ ForgeError::Cancelled { .. } => err(e),
        e => format!("« {title} » : {}", err(e)),
    }
}

/// Attend la fin de la pause (ou un arrêt).
fn wait_while_paused(controls: &Controls) {
    while controls.paused.load(Ordering::Relaxed)
        && !controls.stop.load(Ordering::Relaxed)
        && !controls.cancel.load(Ordering::Relaxed)
    {
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Lecture des sorties du moteur, en suivant les fils du graphe visuel.
struct Extract<'a> {
    graph: &'a Graph,
    c: &'a Compiled,
    shop: &'a HashMap<(LibId, String), Value>,
}

impl Extract<'_> {
    fn value(&self, lib: LibId, port: &str) -> Result<&Value, String> {
        self.shop
            .get(&(lib, port.to_string()))
            .ok_or_else(|| format!("Sortie « {port} » absente"))
    }

    /// La valeur qui arrive sur une entrée d'un bloc visuel.
    fn input(&self, gui: usize, port: &str) -> Result<&Value, String> {
        let e = self
            .graph
            .input_link(gui, port)
            .ok_or_else(|| format!("Entrée « {port} » non reliée"))?;
        self.value(self.c.gui_to_lib[&e.from], e.from_port)
    }

    /// Les réponses possibles d'un bloc modèle : celles de toute la colonne à prédire, pas
    /// seulement des lignes d'apprentissage.
    fn classes(&self, gui: usize) -> Result<Classes, String> {
        let y = self.input(gui, Y)?;
        let whole = self.graph.target_of(gui).and_then(|s| self.value(self.c.gui_to_lib[&s.id], Y).ok()).unwrap_or(y);
        let values = distinct_classes("Studio::classes", whole.as_target().map_err(err)?).map_err(err)?;
        Ok(Classes::new(values, y.class_names()))
    }

    /// Les réponses que lit `gui`, avec les numéros de classe du modèle `model` : dans un
    /// second fichier, le même texte peut avoir un autre numéro. Inchangées pour une régression.
    fn answers(&self, gui: usize, model: usize) -> Result<Vec<f32>, String> {
        let value = self.input(gui, Y)?;
        let y = value.as_target().map_err(err)?;
        if !self.graph.model_kind(model).is_some_and(BlockType::is_classifier) {
            return Ok(y.to_vec());
        }
        let y = class_labels("Studio::answers", y).map_err(err)?;
        let known = self.input(model, Y)?.class_names();
        if value.class_names() == known {
            return Ok(y);
        }
        let here = LabelEncoder::from_names(value.class_names()).map_err(err)?;
        let there = LabelEncoder::from_names(known).map_err(err)?;
        there.transform(&here.inverse_transform(&y).map_err(err)?).map_err(err)
    }

    /// L'encodeur d'un bloc « Encoder le texte », réappris à l'identique : le moteur ne le
    /// rend pas. `None` s'il n'a rien à encoder. La cible de texte n'en fait jamais partie.
    fn encoder(&self, gui: usize) -> Result<Option<OneHotEncoder>, String> {
        let target = kept_target(self.graph, &self.c.texts, gui)?;
        let columns = self.input(gui, DATASET)?.as_dataset().map_err(err)?.text_columns();
        let columns: Vec<TextColumn> = columns.iter().filter(|c| target.as_deref() != Some(c.name())).cloned().collect();
        if columns.is_empty() {
            return Ok(None);
        }
        let mut encoder = OneHotEncoder::new();
        encoder.fit(&columns).map_err(err)?;
        Ok(Some(encoder))
    }

    /// Noms des variables d'un bloc « Choisir la cible » : les colonnes numériques du
    /// dataset qu'il reçoit (colonnes 0 / 1 comprises après « Encoder le texte »), sauf la cible.
    fn features(&self, select: usize) -> Vec<String> {
        let target = self
            .graph
            .node(select)
            .map(|n| n.params.target.clone())
            .unwrap_or_default();
        let headers = match self.input(select, DATASET).and_then(|v| v.as_dataset().map_err(err)) {
            Ok(dataset) => dataset.headers().to_vec(),
            Err(_) => self
                .graph
                .upstream(select, |k| k == BlockType::LoadCsv)
                .and_then(|l| self.c.headers.get(&l))
                .cloned()
                .unwrap_or_default(),
        };
        headers.into_iter().filter(|c| *c != target).collect()
    }

    /// Noms des `n` variables reçues par un bloc, dans l'ordre des colonnes de `x`.
    fn feature_names(&self, gui: usize, n: usize) -> Vec<String> {
        self.graph
            .upstream(gui, |k| matches!(k, BlockType::SelectTarget | BlockType::SelectFeatures))
            .map(|s| self.features(s))
            .filter(|f| f.len() == n)
            .unwrap_or_else(|| (1..=n).map(|i| format!("x{i}")).collect())
    }

    /// Réglages réellement utilisés par le modèle d'un bloc : ceux du bloc, ou pour
    /// « Optimiser les paramètres », ceux de la meilleure combinaison.
    fn effective_params(&self, gui: usize) -> Result<Params, String> {
        let node = self.graph.node(gui).ok_or("Bloc introuvable")?;
        let mut params = node.params.clone();
        if node.kind == BlockType::GridSearch {
            let report = self.value(self.c.gui_to_lib[&gui], SEARCH)?.as_search().map_err(err)?;
            let best = &report.best_params;
            if let Ok(v) = best.get_f32(LR) {
                params.lr = v;
            }
            if let Ok(v) = best.get_usize(EPOCHS) {
                params.epochs = v;
            }
            if let Ok(v) = best.get_f32(ALPHA) {
                params.alpha = v;
            }
            // la pénalité de la meilleure combinaison (régressions multiple et logistique)
            if matches!(params.search_model, crate::graph::SearchModel::Ridge | crate::graph::SearchModel::Logistic)
                && let Ok(alpha) = best.get_f32(ALPHA)
            {
                let ratio = best.get_f32(L1_RATIO).ok();
                params.penalty = PenaltyChoice::from_search(alpha, ratio);
                params.l1_ratio = ratio.unwrap_or(0.0);
                // alpha 0 sur une ridge : « aucune », pas la L2 par défaut du bloc
                if params.penalty == PenaltyChoice::None && params.search_model == crate::graph::SearchModel::Ridge {
                    params.penalty = PenaltyChoice::L2;
                }
            }
            if let Ok(v) = best.get_usize(K) {
                params.k = v;
            }
            if let Ok(v) = best.get_usize(MAX_DEPTH) {
                (params.max_depth, params.deep) = (v, false);
            }
            if let Ok(v) = best.get_usize(MIN_SAMPLES_SPLIT) {
                params.min_split = v;
            }
            params.early_stop = false;
        }
        Ok(params)
    }

    /// Le fichier du modèle de `gui` : il reçoit des lignes telles que dans le CSV. Les
    /// étapes sont réapprises sur les mêmes lignes que leurs blocs, donc à l'identique.
    fn model_file(&self, gui: usize, model: &dyn Model, features: Vec<String>) -> Result<ModelFile, String> {
        let file = ModelFile::new(model, features).map_err(err)?.with_class_names(self.input(gui, Y)?.class_names());
        self.with_preparation(gui, file)
    }

    /// Le fichier d'un regroupement de `gui` (version 3), avec la même préparation.
    fn clusterer_file(&self, gui: usize, model: &dyn Clusterer, features: Vec<String>) -> Result<ModelFile, String> {
        let file = ModelFile::new_clusterer(model, features).map_err(err)?;
        self.with_preparation(gui, file)
    }

    /// Ajoute au fichier de `gui` ses étapes de préparation, sa cible et ses encodeurs.
    fn with_preparation(&self, gui: usize, mut file: ModelFile) -> Result<ModelFile, String> {
        for id in self.graph.fold_prep(gui).map(|p| p.steps).unwrap_or_default() {
            let node = self.graph.node(id).ok_or("Bloc introuvable")?;
            let x = self.input(id, X)?.as_features().map_err(err)?;
            file = if node.kind == BlockType::Impute {
                let mut imputer = Imputer::new(node.params.fill.engine());
                imputer.fit(x).map_err(err)?;
                file.with_step(&imputer)
            } else {
                let mut scaler = StandardScaler::new();
                scaler.fit(x).map_err(err)?;
                file.with_step(&scaler)
            };
        }
        let Some(select) = self.graph.upstream(gui, |k| matches!(k, BlockType::SelectTarget | BlockType::SelectFeatures)) else { return Ok(file) };
        // une étiquette écartée par « Choisir les colonnes » n'est pas une cible
        if let Some(n) = self.graph.node(select).filter(|n| n.kind == BlockType::SelectTarget) {
            file = file.with_target(n.params.target.clone());
        }
        // les blocs « Encoder le texte » entre le CSV et la cible
        let mut link = self.graph.input_link(select, DATASET);
        while let Some(id) = link.map(|l| l.from).filter(|id| self.graph.kind(*id) == Some(BlockType::OneHotEncode)) {
            if let Some(encoder) = self.encoder(id)? {
                file = file.with_encoder(&encoder);
            }
            link = self.graph.input_link(id, DATASET);
        }
        Ok(file)
    }

    /// Le modèle sorti par `gui`, entraîné comme un bloc `kind` avec `params`.
    fn model(
        &self,
        gui: usize,
        kind: BlockType,
        params: &Params,
        stop: StopReason,
        losses: Vec<f32>,
        duration: Option<&Duration>,
    ) -> Result<ModelOut, String> {
        let lib = self.c.gui_to_lib[&gui];
        let model = self.value(lib, MODEL)?.as_model().map_err(err)?;
        let x_train = self.input(gui, X)?.as_features().map_err(err)?;
        let y_train = &self.answers(gui, gui)?[..];
        let n_features = x_train.first().map_or(0, Vec::len);
        let (classes, learned) = match kind.is_classifier() {
            true => (self.classes(gui)?, model.classes().to_vec()),
            false => Default::default(),
        };
        let (mut class_weights, mut class_biases) = (Vec::new(), Vec::new());
        let mut logistic = None;

        let tree = match kind.is_tree() {
            true => Some(fit_tree(kind, params.depth_limit(), params.min_split, x_train, y_train)?),
            false => None,
        };
        let (weights, bias) = if kind == BlockType::KNearestNeighbors || tree.is_some() {
            // pas de poids : des lignes mémorisées, ou des questions
            (Vec::new(), 0.0)
        } else if kind.is_classifier() {
            // la sortie est une classe : les sondes ne donnent pas les poids.
            // L'entraînement est déterministe (poids nuls au départ, gradient sur tout le
            // lot) : le rejouer sur le même nombre d'epochs redonne exactement le modèle,
            // y compris après un arrêt anticipé ou manuel.
            let multi = !is_binary(&learned);
            if losses.is_empty() {
                if multi {
                    class_weights = vec![vec![0.0; n_features]; learned.len()];
                    class_biases = vec![0.0; learned.len()];
                }
                (vec![0.0; if multi { 0 } else { n_features }], 0.0)
            } else {
                let mut replay = LogisticRegression::new(params.lr, losses.len()).with_penalty(params.model_penalty(kind));
                replay.fit(x_train, y_train).map_err(err)?;
                class_weights = replay.class_weights().to_vec();
                class_biases = replay.class_biases().to_vec();
                let found = (replay.weights().to_vec(), replay.bias());
                logistic = Some(replay);
                found
            }
        } else {
            // modèle linéaire : on retrouve biais et poids en le sondant
            let mut probes = vec![vec![0.0; n_features]];
            for i in 0..n_features {
                let mut e = vec![0.0; n_features];
                e[i] = 1.0;
                probes.push(e);
            }
            let out = model.predict(&probes).map_err(err)?;
            let bias = out[0];
            (out[1..].iter().map(|v| v - bias).collect(), bias)
        };

        // x vient-il d'une normalisation (en amont de la séparation) ? alors on garde moyenne et écart-type
        let scaling = match self.graph.normalizer_of(gui, X) {
            Some(norm) => Some(mean_std(self.input(norm, X)?.as_features().map_err(err)?)),
            None => None,
        };

        // normalisées, les colonnes ont déjà une moyenne nulle
        let center = match scaling {
            Some(_) => vec![0.0; n_features],
            None => mean_std(x_train).0,
        };

        let neighbors = match kind == BlockType::KNearestNeighbors {
            true => {
                // `fit` ne fait que mémoriser : le même modèle que celui du bloc
                let mut knn = KNearestNeighbors::new(params.k);
                knn.fit(x_train, y_train).map_err(err)?;
                Some(Arc::new(knn))
            }
            false => None,
        };
        let engine: Option<Arc<dyn Model + Send + Sync>> = match (&neighbors, &tree, logistic) {
            (Some(n), _, _) => Some(n.clone()),
            (_, Some(t), _) if kind.is_classifier() => Some(Arc::new(t.clone())),
            (_, _, Some(l)) => Some(Arc::new(l)),
            _ => None,
        };

        let pred = model.predict(x_train).map_err(err)?;
        let features = self.feature_names(gui, n_features);
        let file = self.model_file(gui, model, features.clone()).map(Arc::new);

        Ok(ModelOut {
            kind,
            penalty: params.model_penalty(kind),
            epochs: if kind.is_iterative() {
                losses.len()
            } else {
                1
            },
            max_epochs: params.epochs,
            stop,
            duration: duration.copied().unwrap_or_default(),
            losses,
            features,
            weights,
            bias,
            classes,
            learned,
            class_weights,
            class_biases,
            scaling,
            center,
            train_score: if kind.is_classifier() {
                let hits = pred.iter().zip(y_train).filter(|(p, y)| p == y).count();
                hits as f32 / y_train.len().max(1) as f32
            } else {
                r2(y_train, &pred).map_err(err)?
            },
            n_train: y_train.len(),
            neighbors,
            tree,
            engine: engine.map(Engine),
            file,
        })
    }
}

impl Extract<'_> {
    /// Les groupes d'un bloc « K-moyennes » : centres, bilan, étiquettes et fichier. La
    /// courbe des k est calculée à part (`curve`).
    fn clusters(&self, gui: usize, duration: Option<&Duration>) -> Result<ClusterOut, String> {
        let lib = self.c.gui_to_lib[&gui];
        let value = self.value(lib, CLUSTERER)?;
        let model = value.as_clusterer().map_err(err)?;
        let x = self.input(gui, X)?.as_features().map_err(err)?;
        let report = evaluate_clusters(model, x).map_err(err)?;
        let n_features = x.first().map_or(0, Vec::len);
        let features = self.feature_names(gui, n_features);
        let scaling = match self.graph.normalizer_of(gui, X) {
            Some(norm) => Some(mean_std(self.input(norm, X)?.as_features().map_err(err)?)),
            None => None,
        };
        let params = &self.graph.node(gui).ok_or("Bloc introuvable")?.params;
        let labels = match self.graph.cluster_label(gui) {
            Ok(None) => None,
            Ok(Some((column, select))) => Some(self.label_table(select, &column, &report.clusters, report.sizes.len())),
            Err(why) => Some(Err(why)),
        };
        let file = self.clusterer_file(gui, model, features.clone()).map(Arc::new);
        Ok(ClusterOut {
            n_init: params.n_init,
            duration: duration.copied().unwrap_or_default(),
            features,
            x: x.to_vec(),
            centers: model.centers().to_vec(),
            clusters: report.clusters,
            sizes: report.sizes,
            inertia: report.inertia,
            silhouette: report.silhouette,
            scaling,
            curve: Err(String::new()),
            labels,
            file,
        })
    }

    /// Groupes × étiquette : la colonne `column` du dataset que reçoit `select`, ligne à
    /// ligne avec les groupes (même nombre de lignes : rien ne les a séparées).
    fn label_table(&self, select: usize, column: &str, clusters: &[usize], k: usize) -> Result<LabelTable, String> {
        let dataset = self.input(select, DATASET)?.as_dataset().map_err(err)?;
        let values: Vec<String> = match dataset.text_column(column) {
            Ok(text) => text.values().iter().map(|v| v.trim().to_string()).collect(),
            Err(_) => dataset.column(column).map_err(err)?.iter().map(|v| if v.is_nan() { String::new() } else { crate::fmt::exact(*v) }).collect(),
        };
        if values.len() != clusters.len() {
            return Err(format!("« {column} » n'a pas autant de lignes que les groupes : le tableau ne peut pas les apparier."));
        }
        let numeric = dataset.text_column(column).is_err();
        let mut names: Vec<String> = values.clone();
        names.sort();
        names.dedup();
        // des nombres : dans l'ordre croissant (les cases vides en dernier)
        if numeric {
            let number = |s: &String| if s.is_empty() { f64::INFINITY } else { crate::fmt::parse(s).map_or(f64::INFINITY, f64::from) };
            names.sort_by(|a, b| number(a).total_cmp(&number(b)));
        }
        const MAX_LABELS: usize = 30;
        if names.len() > MAX_LABELS {
            return Err(format!(
                "« {column} » a {} valeurs différentes : le tableau en compare au plus {MAX_LABELS}.",
                crate::fmt::int(names.len())
            ));
        }
        let index: HashMap<&str, usize> = names.iter().enumerate().map(|(j, n)| (n.as_str(), j)).collect();
        let mut counts = vec![vec![0; names.len()]; k];
        for (v, &c) in values.iter().zip(clusters) {
            if let (Some(row), Some(&j)) = (counts.get_mut(c), index.get(v.as_str())) {
                row[j] += 1;
            }
        }
        // les cases vides : nommées
        let names = names.into_iter().map(|n| if n.is_empty() { "(vide)".to_string() } else { n }).collect();
        Ok(LabelTable { column: column.to_string(), names, counts })
    }

    /// La courbe des k d'un bloc « K-moyennes » : mêmes réglages, k = 2 à 10 (jusqu'au k
    /// choisi s'il est plus grand, 20 au plus), sans dépasser le nombre de lignes
    /// différentes. Racontée par `RunEvent::Curve` ; la pause l'attend, « Arrêter » la
    /// coupe (le reste du résultat est gardé), « Annuler » arrête tout.
    fn curve(&self, node: &Node, parallelism: &Parallelism, controls: &Controls, send: &dyn Fn(RunEvent)) -> Result<Result<Vec<ElbowPoint>, String>, String> {
        let x = self.input(node.id, X)?.as_features().map_err(err)?;
        let distinct = {
            let mut seen = std::collections::HashSet::new();
            for r in x {
                seen.insert(r.iter().map(|v| if *v == 0.0 { 0 } else { v.to_bits() }).collect::<Vec<u32>>());
                if seen.len() > CURVE_K_MAX {
                    break;
                }
            }
            seen.len()
        };
        let p = &node.params;
        let k_max = p.k.clamp(CURVE_K, CURVE_K_MAX).min(distinct);
        if k_max < 2 {
            return Ok(Err("Moins de deux lignes différentes : pas de courbe à tracer.".into()));
        }
        let ks: Vec<usize> = (2..=k_max).collect();
        let template = KMeans::new(1).with_max_iter(p.max_iter).with_n_init(p.n_init).with_seed(p.seed).with_parallelism(parallelism.clone());
        let mut stopped = false;
        // un « Arrêter » resté levé visait l'entraînement, déjà fini : pas la courbe
        controls.stop.store(false, Ordering::Relaxed);
        let curve = elbow_curve(&template, x, &ks, &mut |done, total| {
            send(RunEvent::Curve { node: node.id, done, total });
            wait_while_paused(controls);
            if controls.cancel.load(Ordering::Relaxed) {
                return Control::Stop;
            }
            if controls.stop.swap(false, Ordering::Relaxed) {
                stopped = true;
                return Control::Stop;
            }
            Control::Continue
        });
        match curve {
            Ok(points) => Ok(Ok(points)),
            Err(e) if controls.cancel.load(Ordering::Relaxed) => Err(err(e)),
            Err(_) if stopped => Ok(Err("Courbe arrêtée avant la fin : relancez l'entraînement pour la voir.".into())),
            Err(e) => Ok(Err(err(e))),
        }
    }
}

/// La courbe des k va au moins jusqu'à 10 groupes, au plus jusqu'à 20.
pub const CURVE_K: usize = 10;
pub const CURVE_K_MAX: usize = 20;

/// Moyenne et écart-type (population), comme `StandardScaler`.
fn mean_std(x: &[Vec<f32>]) -> (Vec<f32>, Vec<f32>) {
    let n = x.len() as f32;
    let cols = x.first().map_or(0, Vec::len);
    let mut mean = vec![0.0; cols];
    let mut std = vec![0.0; cols];
    for j in 0..cols {
        let m = x.iter().map(|r| r[j]).sum::<f32>() / n;
        let v = x.iter().map(|r| (r[j] - m).powi(2)).sum::<f32>() / n;
        mean[j] = m;
        std[j] = v.sqrt();
    }
    (mean, std)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::futures::channel::mpsc;

    /// Temps de la courbe des k (train et test) selon le nombre de threads :
    /// cargo test --release --lib bench_k_curve -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_k_curve() {
        let mut seed = 1u64;
        let mut noise = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let x: Vec<Vec<f32>> = (0..60_000).map(|_| (0..6).map(|_| noise() * 10.0).collect()).collect();
        let y: Vec<f32> = x.iter().map(|r| ((r[0] + r[1]) / 7.0).floor().min(2.0)).collect();
        // les threads de chaque réglage démarrent une fois par processus, puis sont gardés
        for parallelism in [Parallelism::leave_one_core(), Parallelism::ALL_CORES] {
            let start = std::time::Instant::now();
            parallelism.map(&vec![0u8; 64], |v| *v);
            println!("démarrage des {} threads : {:.1} ms", parallelism.threads(), start.elapsed().as_secs_f64() * 1e3);
        }
        for memorised in [10_000, 50_000] {
            let (train, test) = ((&x[..memorised], &y[..memorised]), (&x[50_000..], &y[50_000..]));
            let mut reference = None;
            for (name, parallelism) in [("1 thread", Parallelism::SEQUENTIAL), ("cœurs − 1", Parallelism::leave_one_core()), ("tous les cœurs", Parallelism::ALL_CORES)] {
                let start = std::time::Instant::now();
                let curves = (
                    accuracy_by_k(train.0, train.1, train.0, train.1, 25, &parallelism),
                    accuracy_by_k(train.0, train.1, test.0, test.1, 25, &parallelism),
                );
                println!("courbe des k, {memorised} lignes mémorisées, {name} ({} threads) : {:.0} ms", parallelism.threads(), start.elapsed().as_secs_f64() * 1e3);
                assert!(reference.get_or_insert_with(|| curves.clone()) == &curves);
            }
        }
    }

    #[test]
    fn k_and_depth_curves_do_not_depend_on_the_number_of_threads() {
        // des lignes bruitées sur 3 classes, assez nombreuses pour échantillonner la courbe des k
        let mut seed = 5u64;
        let mut noise = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let x: Vec<Vec<f32>> = (0..900).map(|_| vec![noise() * 10.0, noise() * 10.0]).collect();
        let y: Vec<f32> = x.iter().map(|r| ((r[0] + r[1] + noise() * 3.0) / 8.0).floor().min(2.0)).collect();
        let (train, test) = ((&x[..600], &y[..600]), (&x[600..], &y[600..]));
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        let k_curve = |threads| bits(&accuracy_by_k(train.0, train.1, test.0, test.1, 25, &Parallelism::new(threads)));
        let params = Params::default();
        let depth = |kind, threads| {
            let target: Vec<f32> = if kind == BlockType::RegressionTree { x.iter().map(|r| r[0] * 2.0 - r[1]).collect() } else { y.clone() };
            let c = depth_curve(kind, &params, (train.0, &target[..600]), (test.0, &target[600..]), &Parallelism::new(threads)).unwrap().unwrap();
            (c.k, bits(&c.train), bits(&c.test))
        };
        let reference = (k_curve(1), depth(BlockType::ClassificationTree, 1), depth(BlockType::RegressionTree, 1));
        assert_eq!(reference.0.len(), 25);
        for threads in [0, 2, 3, 64] {
            let other = (k_curve(threads), depth(BlockType::ClassificationTree, threads), depth(BlockType::RegressionTree, threads));
            assert_eq!(other, reference, "{threads} threads");
        }
    }

    fn csv(name: &str) -> String {
        let mut s = String::from("a,b,y\n");
        for i in 0..40 {
            let a = i as f32;
            let b = (i % 7) as f32;
            s.push_str(&format!("{a},{b},{}\n", 3.0 * a - 2.0 * b + 5.0));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    fn run_sync(graph: Graph) -> Result<RunResult, String> {
        let (tx, _rx) = mpsc::unbounded();
        run_inner(&graph, &Controls::default(), &tx)
    }

    fn demo(name: &str) -> Graph {
        let mut g = Graph::demo(csv(name), "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        g.node_mut(reg).unwrap().params.lr = 0.05;
        g.node_mut(reg).unwrap().params.epochs = 5_000;
        g
    }

    #[test]
    fn demo_pipeline_runs_and_recovers_raw_predictions() {
        let g = demo("forge_studio_demo.csv");
        let reg = g.first(BlockType::is_model).unwrap();
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();

        let r = run_sync(g).unwrap();
        let m = r.model(reg).unwrap();
        assert!(r.eval(eval).unwrap().metrics.score() > 0.99);
        assert_eq!(m.features, vec!["a".to_string(), "b".to_string()]);
        // la prédiction depuis les valeurs brutes retrouve y = 3a - 2b + 5
        let y = m.predict(&[10.0, 3.0]);
        assert!((y - 29.0).abs() < 0.5, "prédit {y}");
    }

    #[test]
    fn explanations_start_from_the_average_row_with_or_without_scaling() {
        let explain = |scaled: bool| {
            let mut g = demo(if scaled { "forge_studio_explain_scaled.csv" } else { "forge_studio_explain_raw.csv" });
            let reg = g.first(BlockType::is_model).unwrap();
            // les mêmes lignes pour la moyenne : toutes, ou celles d'apprentissage
            if !scaled {
                let norm = g.first(|k| k == BlockType::Normalisation).unwrap();
                let select = g.first(|k| k == BlockType::SelectTarget).unwrap();
                let split = g.first(|k| k == BlockType::TrainTestSplit).unwrap();
                g.remove(norm);
                g.connect(select, X, split, X).unwrap();
                let p = &mut g.node_mut(reg).unwrap().params;
                (p.lr, p.epochs) = (0.001, 50_000);
            }
            let r = run_sync(g).unwrap();
            let m = r.model(reg).unwrap();
            assert_eq!(m.scaling.is_some(), scaled);
            let Some(Why::Sum(e)) = m.explain(&[30.0, 1.0]) else { panic!("une régression s'explique par une somme") };
            assert!((e.total() - m.predict(&[30.0, 1.0])).abs() < 1e-2, "{e:?}");
            e
        };
        // y = 3a − 2b + 5, moyennes proches de 19,5 et 2,9
        for scaled in [true, false] {
            let e = explain(scaled);
            assert!((e.base - 57.8).abs() < 8.0, "{scaled} : {e:?}");
            assert!((e.contributions[0] - 31.5).abs() < 8.0, "{scaled} : {e:?}");
            assert!((e.contributions[1] - 3.8).abs() < 2.0, "{scaled} : {e:?}");
        }
    }

    #[test]
    fn logistic_is_explained_before_the_sigmoid() {
        let g = logistic_demo("forge_studio_explain_logistic.csv", false);
        let reg = g.first(BlockType::is_model).unwrap();
        let r = run_sync(g).unwrap();
        let m = r.model(reg).unwrap();
        // y = 1 si a + b > 20 : au-dessus de la moyenne, a pousse vers oui ; en dessous, vers non
        for (raw, yes) in [([35.0, 3.0], true), ([2.0, 3.0], false)] {
            let Some(Why::Push(e)) = m.explain(&raw) else { panic!("la logistique s'explique avant la sigmoïde") };
            assert!((ml::utils::sigmoid::sigmoid(e.total()) - m.predict(&raw)).abs() < 1e-4, "{e:?}");
            assert_eq!(e.contributions[0] > 0.0, yes, "{e:?}");
            assert!(e.contributions[0].abs() > e.contributions[1].abs(), "{e:?}");
        }
    }

    #[test]
    fn knn_is_explained_by_the_rows_that_voted() {
        for scaled in [true, false] {
            let path = binary_csv(&format!("forge_studio_explain_knn_{scaled}.csv"));
            let mut g = Graph::demo(path.clone(), "y".into());
            let reg = g.first(BlockType::is_model).unwrap();
            g.node_mut(reg).unwrap().kind = BlockType::KNearestNeighbors;
            g.node_mut(reg).unwrap().params.k = 4;
            if !scaled {
                let id = |k| g.first(|b| b == k).unwrap();
                let (norm, select, split) = (id(BlockType::Normalisation), id(BlockType::SelectTarget), id(BlockType::TrainTestSplit));
                g.remove(norm);
                g.connect(select, X, split, X).unwrap();
            }
            let r = run_sync(g).unwrap();
            let m = r.model(reg).unwrap();
            let file = load_csv(&path).unwrap();
            for raw in [[5.0, 1.0], [17.0, 3.0], [35.0, 6.0]] {
                let Some(Why::Votes(Votes { voters, .. })) = m.explain(&raw) else { panic!("k-NN s'explique par ses voisins") };
                assert_eq!(voters.len(), 4);
                assert!(voters.is_sorted_by(|a, b| a.distance <= b.distance), "{voters:?}");
                // les votants redonnent exactement la prédiction
                assert_eq!(voters.iter().filter(|v| v.class == 1.0).count() as f32 / 4.0, m.predict(&raw));
                // et ce sont de vraies lignes du fichier, avec leur vraie réponse
                for v in &voters {
                    let same = |r: &&Vec<f32>| (r[0] - v.values[0]).abs() < 1e-2 && (r[1] - v.values[1]).abs() < 1e-2;
                    let row = file.rows().iter().find(same).unwrap_or_else(|| panic!("{v:?} absent du fichier"));
                    assert_eq!(row[2], v.class);
                }
            }
        }
    }

    #[test]
    fn ridge_block_shrinks_weights_and_zero_penalty_matches_plain_regression() {
        let norm = |w: &[f32]| w.iter().map(|v| v * v).sum::<f32>().sqrt();
        let with = |alpha: Option<f32>| {
            let mut g = demo("forge_studio_ridge.csv");
            let reg = g.first(BlockType::is_model).unwrap();
            if let Some(a) = alpha {
                let n = g.node_mut(reg).unwrap();
                n.kind = BlockType::RidgeRegression;
                n.params.alpha = a;
            }
            run_sync(g).unwrap().model(reg).unwrap().clone()
        };

        let plain = with(None);
        let zero = with(Some(0.0));
        let ridge = with(Some(1.0));
        assert_eq!(plain.weights, zero.weights);
        assert_eq!(zero.kind, BlockType::RidgeRegression);
        assert!(norm(&ridge.weights) < norm(&plain.weights), "ridge {:?} vs {:?}", ridge.weights, plain.weights);
    }

    #[test]
    fn ridge_block_round_trips_through_its_key() {
        assert_eq!(BlockType::from_key("ridge_regression"), Some(BlockType::RidgeRegression));
        assert!(BlockType::RidgeRegression.is_iterative() && !BlockType::RidgeRegression.is_classifier());
    }

    /// Le pipeline de démonstration, sur un CSV à trous, avec « Compléter les manques »
    /// inséré entre « Choisir la cible » et « Normaliser ».
    fn impute_demo(name: &str, fill: crate::graph::Fill) -> (Graph, usize) {
        use ml::pipelines::block::X;
        let mut s = String::from("a,b,y\n");
        for i in 0..40 {
            let a = i as f32;
            let b = (i % 7) as f32;
            let y = 3.0 * a - 2.0 * b + 5.0;
            // une case vide sur 5 dans a, une sur 6 dans b
            let a = if i % 5 == 2 { String::new() } else { a.to_string() };
            let b = if i % 6 == 3 { String::new() } else { b.to_string() };
            s.push_str(&format!("{a},{b},{y}\n"));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();

        let mut g = demo(&format!("{name}.base"));
        g.node_mut(g.first(|k| k == BlockType::LoadCsv).unwrap()).unwrap().params.path = path.to_string_lossy().to_string();
        let select = g.first(|k| k == BlockType::SelectTarget).unwrap();
        let norm = g.first(|k| k == BlockType::Normalisation).unwrap();
        let imp = g.add(BlockType::Impute, iced::Point::new(60.0, 660.0));
        g.node_mut(imp).unwrap().params.fill = fill;
        g.connect(select, X, imp, X).unwrap();
        g.connect(imp, X, norm, X).unwrap();
        (g, imp)
    }

    #[test]
    fn impute_block_fills_blank_cells_and_the_pipeline_trains() {
        for fill in crate::graph::Fill::ALL {
            let (g, imp) = impute_demo("forge_studio_impute.csv", fill);
            let reg = g.first(BlockType::is_model).unwrap();
            let eval = g.first(|k| k == BlockType::Evaluate).unwrap();

            let r = run_sync(g).unwrap();
            // a : i % 5 == 2 → 8 cases ; b : i % 6 == 3 → 7 cases
            assert!(matches!(r.nodes[&imp], NodeOutput::Impute { filled: 15 }), "{:?}", r.nodes[&imp]);
            let m = r.model(reg).unwrap();
            assert!(m.weights.iter().all(|w| w.is_finite()), "{fill:?} : {:?}", m.weights);
            assert!(r.eval(eval).unwrap().metrics.score().is_finite());
            // la normalisation en aval de l'imputation donne une échelle exploitable
            assert!(m.scaling.as_ref().unwrap().0.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn impute_block_round_trips_through_its_key_and_project_params() {
        assert_eq!(BlockType::from_key("impute"), Some(BlockType::Impute));
        assert_eq!(BlockType::Impute.category(), crate::graph::Category::Prep);
        let p = crate::graph::Params { fill: crate::graph::Fill::Median, ..Default::default() };
        let json = serde_json::to_string(&p).unwrap();
        assert!(json.contains("\"fill\":\"median\""), "{json}");
        assert_eq!(serde_json::from_str::<crate::graph::Params>(&json).unwrap(), p);
        // anciens projets, sans le champ : moyenne par défaut
        assert_eq!(serde_json::from_str::<crate::graph::Params>("{}").unwrap().fill, crate::graph::Fill::Mean);
    }

    /// y = 1 si a + b > 20, sinon 0.
    fn binary_csv(name: &str) -> String {
        let mut s = String::from("a,b,y\n");
        for i in 0..60 {
            let a = (i % 40) as f32;
            let b = (i % 7) as f32;
            s.push_str(&format!("{a},{b},{}\n", u8::from(a + b > 20.0)));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    fn logistic_demo(name: &str, early_stop: bool) -> Graph {
        let mut g = Graph::demo(binary_csv(name), "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        let n = g.node_mut(reg).unwrap();
        n.kind = BlockType::LogisticRegression;
        n.params.lr = 0.5;
        n.params.epochs = 3_000;
        n.params.early_stop = early_stop;
        n.params.tol = 1e-5;
        g
    }

    #[test]
    fn logistic_pipeline_gives_classification_metrics_and_weights() {
        let g = logistic_demo("forge_studio_logistic.csv", false);
        let reg = g.first(BlockType::is_model).unwrap();
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();

        let r = run_sync(g).unwrap();
        let e = r.eval(eval).unwrap();
        let Metrics::Classification { accuracy, .. } = e.metrics else {
            panic!("métriques de classification attendues : {:?}", e.metrics);
        };
        assert!(accuracy > 0.9, "accuracy = {accuracy}");
        // la courbe ROC passe par le point donné par les réponses du modèle (seuil de 50 %)
        let [[tn, fp], [fn_, tp]] = e.confusion().unwrap();
        let (fpr, tpr) = (fp as f32 / (fp + tn) as f32, tp as f32 / (tp + fn_) as f32);
        let roc = e.roc.as_ref().expect("courbe ROC attendue");
        assert!(roc.points.iter().any(|p| (p.fpr, p.tpr) == (fpr, tpr)), "({fpr}, {tpr})");
        assert!(e.metrics.all().iter().any(|(name, _)| *name == "AUC"));
        let total: usize = e.confusion().unwrap().iter().flatten().sum();
        assert_eq!(total, e.y_true.len());

        let m = r.model(reg).unwrap();
        assert!(m.is_classifier());
        assert_eq!(m.epochs, 3_000);
        assert!(m.train_score > 0.9, "accuracy train = {}", m.train_score);
        // poids rejoués : a et b poussent tous deux vers la classe 1
        assert!(m.weights.iter().all(|w| *w > 0.0), "{:?}", m.weights);
        assert!(m.predict(&[35.0, 5.0]) > 0.9);
        assert!(m.predict(&[2.0, 1.0]) < 0.1);
    }

    #[test]
    fn trees_give_a_path_and_a_depth_curve_that_match_the_engine() {
        for (kind, file) in [(BlockType::RegressionTree, csv("forge_studio_tree_reg.csv")), (BlockType::ClassificationTree, binary_csv("forge_studio_tree_cls.csv"))] {
            for (max_depth, deep) in [(2, false), (4, true)] {
                let mut g = Graph::demo(file.clone(), "y".into());
                let id = g.first(BlockType::is_model).unwrap();
                let n = g.node_mut(id).unwrap();
                n.kind = kind;
                (n.params.max_depth, n.params.deep) = (max_depth, deep);
                let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
                let r = run_sync(g).unwrap();
                let (m, e) = (r.model(id).unwrap(), r.eval(eval).unwrap());
                assert!(m.weights.is_empty() && !m.has_weights() && m.stop == StopReason::Direct);
                let depth = m.tree.as_ref().unwrap().depth();
                if deep {
                    assert!((m.train_score - 1.0).abs() < 1e-6, "{kind:?} : {}", m.train_score);
                } else {
                    assert!(depth <= max_depth);
                }

                // la courbe, tirée d'un seul arbre profond, retrouve les scores du modèle
                let c = e.depth_curve.as_ref().unwrap();
                assert_eq!((c.k, c.train.len()), (depth, c.test.len()));
                assert!((c.test[depth - 1] - e.metrics.score()).abs() < 1e-5, "{kind:?} {} != {}", c.test[depth - 1], e.metrics.score());
                assert!((c.train[depth - 1] - m.train_score).abs() < 1e-5);

                for (row, pred) in e.x_test.iter().zip(&e.y_pred) {
                    let p = m.predict_row(row);
                    let got = if kind.is_classifier() { f32::from(u8::from(p > 0.5)) } else { p };
                    assert_eq!(got, *pred);
                    let Some(Why::Path(path)) = m.explain_row(row) else { panic!("trajet attendu") };
                    assert_eq!(path.value, p);
                    assert!(!path.steps.is_empty() && path.steps.len() <= depth);
                    assert_eq!(path.steps.last().unwrap().rows, path.rows);
                    // valeurs et seuils sont remis en unités du fichier : le sens reste vrai
                    // (pile sur le seuil, l'arrondi de « Normaliser » décide)
                    let fits = |s: &TreeStep| (s.value - s.threshold).abs() < 1e-3 || (s.value < s.threshold) == s.below;
                    assert!(path.steps.iter().all(fits), "{path:?}");
                }
            }
        }
    }

    /// Relit le fichier d'un modèle et prédit les lignes de vérification en repartant du
    /// CSV, sans rien de Studio : mêmes réponses que « Évaluer », au bit près.
    fn assert_file_predicts_like_evaluate(g: Graph) -> ModelFile {
        let model = g.first(BlockType::is_model).unwrap();
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
        let split = g.node(g.first(|k| k == BlockType::TrainTestSplit).unwrap()).unwrap().params.clone();
        let path = g.node(g.first(|k| k == BlockType::LoadCsv).unwrap()).unwrap().params.path.clone();
        let r = run_sync(g).unwrap();
        let json = r.model(model).unwrap().file.as_ref().unwrap().to_json().unwrap();
        let file = ModelFile::from_json(&json).unwrap();

        let csv = std::fs::read_to_string(path).unwrap();
        let mut lines = csv.lines();
        let headers: Vec<&str> = lines.next().unwrap().split(',').collect();
        let mut rows = Vec::new();
        for line in lines {
            let record = headers.iter().zip(line.split(',')).map(|(h, v)| (h.to_string(), v.to_string())).collect();
            rows.push(file.row(&record).unwrap());
        }
        let y = vec![0.0; rows.len()];
        let (_, x_test, _, _) = ml::utils::split::train_test_split(&rows, &y, split.test_size, split.shuffle.then_some(42)).unwrap();
        let e = r.eval(eval).unwrap();
        assert_eq!(file.build().unwrap().predict(&x_test).unwrap(), e.y_pred);
        assert_eq!(file.target.as_deref(), Some("y"));
        file
    }

    #[test]
    fn an_exported_model_predicts_from_the_raw_csv_like_evaluate() {
        for (i, kind) in [
            BlockType::MultipleRegression,
            BlockType::RidgeRegression,
            BlockType::RegressionTree,
            BlockType::LogisticRegression,
            BlockType::KNearestNeighbors,
            BlockType::ClassificationTree,
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("forge_studio_file_{i}.csv");
            let mut g = Graph::demo(if kind.is_classifier() { binary_csv(&name) } else { csv(&name) }, "y".into());
            let id = g.first(BlockType::is_model).unwrap();
            g.node_mut(id).unwrap().kind = kind;
            assert_eq!(assert_file_predicts_like_evaluate(g).prep.len(), 1, "{kind:?}");
        }
        // cases vides puis normalisation : deux étapes, dans l'ordre
        let (g, _) = impute_demo("forge_studio_file_impute.csv", crate::graph::Fill::Median);
        use ml::model::persist::SavedStep;
        let file = assert_file_predicts_like_evaluate(g);
        assert!(matches!(file.prep[..], [SavedStep::Impute { .. }, SavedStep::Scale { .. }]), "{:?}", file.prep);
        // colonne texte : demandée telle quelle, pas en colonnes 0 / 1
        let (g, _) = one_hot_demo("forge_studio_file_one_hot.csv");
        assert_eq!(assert_file_predicts_like_evaluate(g).text_columns.len(), 1);
        // modèle retenu par une recherche
        let (g, _, _) = search_demo(csv("forge_studio_file_search.csv"), crate::graph::SearchModel::RegressionTree);
        assert_file_predicts_like_evaluate(g);
    }

    #[test]
    fn knn_pipeline_gives_classification_metrics_and_predicts_by_vote() {
        let mut g = Graph::demo(binary_csv("forge_studio_knn.csv"), "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        let n = g.node_mut(reg).unwrap();
        n.kind = BlockType::KNearestNeighbors;
        n.params.k = 3;
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();

        let r = run_sync(g).unwrap();
        let Metrics::Classification { accuracy, .. } = r.eval(eval).unwrap().metrics else {
            panic!("métriques de classification attendues");
        };
        assert!(accuracy > 0.8, "accuracy = {accuracy}");

        let m = r.model(reg).unwrap();
        assert!(m.is_classifier());
        assert_eq!(m.stop, StopReason::Direct);
        assert!(m.weights.is_empty());
        assert_eq!(m.neighbors.as_ref().unwrap().k(), 3);
        // la courbe par nombre de voisins retrouve, pour k = 3, le score de l'évaluation
        let c = r.eval(eval).unwrap().k_curve.as_ref().expect("courbe des voisins attendue");
        assert_eq!(c.k, 3);
        assert!(c.test.len() >= 3 && c.train.len() == c.test.len());
        assert!((c.test[2] - accuracy).abs() < 1e-6, "courbe {} ≠ accuracy {accuracy}", c.test[2]);
        // avec un seul voisin, chaque ligne d'apprentissage se retrouve elle-même
        assert!((c.train[0] - 1.0).abs() < 1e-6);
        // la prédiction depuis les valeurs brutes passe par la normalisation puis le vote
        assert!(m.predict(&[35.0, 5.0]) > 0.5);
        assert!(m.predict(&[2.0, 1.0]) < 0.5);
    }

    #[test]
    fn two_models_on_the_same_split_are_both_evaluated() {
        use ml::pipelines::block::{MODEL, X, X_TEST, X_TRAIN, Y, Y_TEST, Y_TRAIN};
        let mut g = logistic_demo("forge_studio_compare.csv", false);
        let logit = g.first(BlockType::is_model).unwrap();
        let split = g.first(|k| k == BlockType::TrainTestSplit).unwrap();
        let knn = g.add(BlockType::KNearestNeighbors, iced::Point::new(340.0, 660.0));
        g.node_mut(knn).unwrap().params.k = 3;
        let eval2 = g.add(BlockType::Evaluate, iced::Point::new(620.0, 660.0));
        for (a, ap, b, bp) in [
            (split, X_TRAIN, knn, X),
            (split, Y_TRAIN, knn, Y),
            (knn, MODEL, eval2, MODEL),
            (split, X_TEST, eval2, X),
            (split, Y_TEST, eval2, Y),
        ] {
            g.connect(a, ap, b, bp).unwrap();
        }

        let r = run_sync(g).unwrap();
        let evals: Vec<&EvalOut> = r.nodes.values().filter_map(|n| match n {
            NodeOutput::Eval(e) => Some(e),
            _ => None,
        }).collect();
        assert_eq!(evals.len(), 2);
        assert!(evals.iter().any(|e| e.model == logit) && evals.iter().any(|e| e.model == knn));
        // mêmes lignes de test pour les deux modèles
        assert_eq!(evals[0].y_true, evals[1].y_true);
        assert!(evals.iter().all(|e| e.metrics.score() > 0.8));
    }

    #[test]
    fn logistic_replay_matches_engine_after_early_stop() {
        let g = logistic_demo("forge_studio_logistic_tol.csv", true);
        let reg = g.first(BlockType::is_model).unwrap();
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();

        let r = run_sync(g).unwrap();
        let m = r.model(reg).unwrap();
        assert_eq!(m.stop, StopReason::Tolerance);
        assert!(m.epochs < 3_000);

        // les poids rejoués (sur le nombre d'epochs effectuées) classent comme le moteur
        let e = r.eval(eval).unwrap();
        let mut agree = 0;
        let rows: Vec<(f32, f32)> = (0..60).map(|i| ((i % 40) as f32, (i % 7) as f32)).collect();
        for (a, b) in &rows {
            let p = m.predict(&[*a, *b]);
            agree += usize::from((p > 0.5) == (a + b > 20.0));
        }
        assert!(agree as f32 / rows.len() as f32 > 0.9);
        assert!(e.metrics.score() > 0.9);
    }

    /// y = 3a + effet de la ville (Paris +10, Lyon -5, Nantes 0) ; quelques villes vides.
    fn city_csv(name: &str) -> String {
        let mut s = String::from("a,b,ville,y\n");
        for i in 0..60 {
            let a = (i % 20) as f32;
            let b = (i % 7) as f32;
            let (ville, effet) = [("Paris", 10.0), ("Lyon", -5.0), ("Nantes", 0.0)][i % 3];
            // une ville sur 13 manque : ligne de zéros, effet 0 comme Nantes
            let ville = if i % 13 == 4 && ville == "Nantes" { "" } else { ville };
            s.push_str(&format!("{a},{b},{ville},{}\n", 3.0 * a + effet));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    /// Le pipeline de démonstration, avec « Encoder le texte » entre « Charger CSV »
    /// et « Choisir la cible ».
    fn one_hot_demo(name: &str) -> (Graph, usize) {
        use ml::pipelines::block::DATASET;
        let mut g = Graph::demo(city_csv(name), "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        g.node_mut(reg).unwrap().params.lr = 0.05;
        g.node_mut(reg).unwrap().params.epochs = 5_000;
        let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
        let select = g.first(|k| k == BlockType::SelectTarget).unwrap();
        let enc = g.add(BlockType::OneHotEncode, iced::Point::new(60.0, 660.0));
        g.connect(load, DATASET, enc, DATASET).unwrap();
        // remplace le fil « Charger CSV » → « Choisir la cible »
        g.connect(enc, DATASET, select, DATASET).unwrap();
        (g, enc)
    }

    #[test]
    fn one_hot_block_encodes_text_columns_and_the_pipeline_trains() {
        let (g, enc) = one_hot_demo("forge_studio_one_hot.csv");
        let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
        let select = g.first(|k| k == BlockType::SelectTarget).unwrap();
        let reg = g.first(BlockType::is_model).unwrap();
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();

        let r = run_sync(g).unwrap();
        // la colonne texte compte dans les colonnes lues
        assert!(matches!(r.nodes[&load], NodeOutput::Load { rows: 60, cols: 4 }), "{:?}", r.nodes[&load]);
        assert!(matches!(r.nodes[&enc], NodeOutput::OneHot { columns: 1, added: 3, skipped: 0 }), "{:?}", r.nodes[&enc]);
        assert!(matches!(r.nodes[&select], NodeOutput::Target { features: 5 }), "{:?}", r.nodes[&select]);
        let m = r.model(reg).unwrap();
        assert_eq!(m.features, ["a", "b", "ville_Lyon", "ville_Nantes", "ville_Paris"]);
        assert!(r.eval(eval).unwrap().metrics.score() > 0.99, "{:?}", r.eval(eval).unwrap().metrics);
        // prédiction depuis les valeurs brutes : a = 10, à Paris → 40
        let y = m.predict(&[10.0, 3.0, 0.0, 0.0, 1.0]);
        assert!((y - 40.0).abs() < 1.0, "prédit {y}");
    }

    #[test]
    fn one_hot_block_keeps_text_columns_when_other_columns_are_excluded() {
        let (mut g, enc) = one_hot_demo("forge_studio_one_hot_excl.csv");
        let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
        g.node_mut(load).unwrap().params.excluded = vec!["b".into()];
        let reg = g.first(BlockType::is_model).unwrap();

        let r = run_sync(g).unwrap();
        assert!(matches!(r.nodes[&enc], NodeOutput::OneHot { columns: 1, added: 3, skipped: 0 }), "{:?}", r.nodes[&enc]);
        assert_eq!(r.model(reg).unwrap().features, ["a", "ville_Lyon", "ville_Nantes", "ville_Paris"]);
    }

    #[test]
    fn one_hot_block_can_drop_an_excluded_text_column_and_passes_through() {
        let (mut g, enc) = one_hot_demo("forge_studio_one_hot_drop.csv");
        let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
        g.node_mut(load).unwrap().params.excluded = vec!["ville".into()];
        let reg = g.first(BlockType::is_model).unwrap();

        let r = run_sync(g).unwrap();
        assert!(matches!(r.nodes[&enc], NodeOutput::OneHot { columns: 0, added: 0, skipped: 0 }), "{:?}", r.nodes[&enc]);
        assert_eq!(r.model(reg).unwrap().features, ["a", "b"]);
    }

    #[test]
    fn text_columns_are_ignored_without_the_one_hot_block() {
        let g = Graph::demo(city_csv("forge_studio_text_ignored.csv"), "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        let r = run_sync(g).unwrap();
        assert_eq!(r.model(reg).unwrap().features, ["a", "b"]);
    }

    #[test]
    fn text_target_is_reported_before_running() {
        let (mut g, _) = one_hot_demo("forge_studio_text_target.csv");
        let select = g.first(|k| k == BlockType::SelectTarget).unwrap();
        g.node_mut(select).unwrap().params.target = "ville".into();
        let e = run_sync(g).unwrap_err();
        assert!(e.starts_with("La colonne « ville » contient du texte : « Régression multiple » ne prédit que des nombres."), "{e}");
        assert!(e.contains("« Arbre de catégories »"), "{e}");
    }

    #[test]
    fn filtered_csv_quotes_text_fields() {
        assert_eq!(csv_field("Paris"), "Paris");
        assert_eq!(csv_field("Saint-Denis, 93"), "\"Saint-Denis, 93\"");
        assert_eq!(csv_field("dit \"le grand\""), "\"dit \"\"le grand\"\"\"");
    }

    #[test]
    fn excluded_columns_are_dropped() {
        let mut g = demo("forge_studio_excl.csv");
        let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
        g.node_mut(load).unwrap().params.excluded = vec!["b".into()];
        let reg = g.first(BlockType::is_model).unwrap();

        let r = run_sync(g).unwrap();
        assert_eq!(r.model(reg).unwrap().features, vec!["a".to_string()]);
    }

    #[test]
    fn unconnected_input_is_reported_before_running() {
        let mut g = demo("forge_studio_unplugged.csv");
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
        g.disconnect_input(eval, Y);
        let e = run_sync(g).unwrap_err();
        assert!(e.contains("non reliée"), "{e}");
    }

    #[test]
    fn missing_file_is_reported() {
        let g = Graph::demo("introuvable.csv".into(), "y".into());
        assert!(run_sync(g).is_err());
    }

    // ---------- one-hot : colonnes constantes, limite, fichier filtré ----------

    /// Comme `city_csv`, avec une colonne `pays` donnée par `pays(i)`.
    fn country_csv(name: &str, pays: impl Fn(usize) -> &'static str) -> String {
        let mut s = String::from("a,b,ville,pays,y\n");
        for i in 0..60 {
            let a = (i % 20) as f32;
            let b = (i % 7) as f32;
            let (ville, effet) = [("Paris", 10.0), ("Lyon", -5.0), ("Nantes", 0.0)][i % 3];
            s.push_str(&format!("{a},{b},{ville},{},{}\n", pays(i), 3.0 * a + effet));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    /// `one_hot_demo` sur un autre fichier (la démo contient « Normaliser »).
    fn one_hot_graph(path: String) -> (Graph, usize) {
        let mut g = Graph::demo(path, "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        g.node_mut(reg).unwrap().params.lr = 0.05;
        g.node_mut(reg).unwrap().params.epochs = 5_000;
        let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
        let select = g.first(|k| k == BlockType::SelectTarget).unwrap();
        let enc = g.add(BlockType::OneHotEncode, iced::Point::new(60.0, 660.0));
        g.connect(load, DATASET, enc, DATASET).unwrap();
        g.connect(enc, DATASET, select, DATASET).unwrap();
        (g, enc)
    }

    #[test]
    fn one_hot_constant_column_is_skipped_and_normaliser_runs() {
        let (g, enc) = one_hot_graph(country_csv("forge_studio_one_hot_const.csv", |_| "France"));
        assert!(g.first(|k| k == BlockType::Normalisation).is_some());
        let reg = g.first(BlockType::is_model).unwrap();
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();

        let r = run_sync(g).unwrap();
        assert!(matches!(r.nodes[&enc], NodeOutput::OneHot { columns: 2, added: 3, skipped: 1 }), "{:?}", r.nodes[&enc]);
        assert_eq!(r.model(reg).unwrap().features, ["a", "b", "ville_Lyon", "ville_Nantes", "ville_Paris"]);
        assert!(r.eval(eval).unwrap().metrics.score() > 0.99);
    }

    #[test]
    fn one_hot_constant_column_with_blank_cells_is_skipped() {
        let (g, enc) = one_hot_graph(country_csv("forge_studio_one_hot_const_blank.csv", |i| if i % 5 == 0 { "" } else { "France" }));
        let reg = g.first(BlockType::is_model).unwrap();

        let r = run_sync(g).unwrap();
        assert!(matches!(r.nodes[&enc], NodeOutput::OneHot { columns: 2, added: 3, skipped: 1 }), "{:?}", r.nodes[&enc]);
        assert_eq!(r.model(reg).unwrap().features, ["a", "b", "ville_Lyon", "ville_Nantes", "ville_Paris"]);
    }

    #[test]
    fn one_hot_skipped_matches_the_encoder_with_several_constant_columns() {
        // pays constant, zone constante avec des cases vides, ville à 3 valeurs
        let mut s = String::from("a,b,ville,pays,zone,y\n");
        for i in 0..60 {
            let a = (i % 20) as f32;
            let b = (i % 7) as f32;
            let ville = ["Paris", "Lyon", "Nantes"][i % 3];
            let zone = if i % 4 == 0 { "" } else { "Nord" };
            s.push_str(&format!("{a},{b},{ville},France,{zone},{}\n", 3.0 * a));
        }
        let path = std::env::temp_dir().join("forge_studio_one_hot_two_const.csv");
        std::fs::write(&path, &s).unwrap();
        let path = path.to_string_lossy().to_string();

        // ce que dit l'encodeur lui-même
        let ds = ml::input_treat::loader::parse_csv(&s).unwrap();
        let mut encoder = OneHotEncoder::new();
        encoder.fit(ds.text_columns()).unwrap();
        let expected = encoder.skipped_columns().len();
        assert_eq!(expected, 2);

        let (g, enc) = one_hot_graph(path);
        let r = run_sync(g).unwrap();
        match &r.nodes[&enc] {
            NodeOutput::OneHot { columns, added, skipped } => {
                assert_eq!(*skipped, expected);
                assert_eq!((*columns, *added), (3, 3));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn one_hot_two_valued_column_is_not_skipped() {
        let (g, enc) = one_hot_graph(country_csv("forge_studio_one_hot_two.csv", |i| if i % 2 == 0 { "France" } else { "Italie" }));

        let r = run_sync(g).unwrap();
        assert!(matches!(r.nodes[&enc], NodeOutput::OneHot { columns: 2, added: 5, skipped: 0 }), "{:?}", r.nodes[&enc]);
    }

    #[test]
    fn one_hot_excluding_every_text_column_still_runs() {
        let (mut g, enc) = one_hot_graph(country_csv("forge_studio_one_hot_no_text.csv", |_| "France"));
        let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
        g.node_mut(load).unwrap().params.excluded = vec!["ville".into(), "pays".into()];
        let reg = g.first(BlockType::is_model).unwrap();

        let r = run_sync(g).unwrap();
        assert!(matches!(r.nodes[&load], NodeOutput::Load { rows: 60, cols: 3 }), "{:?}", r.nodes[&load]);
        assert!(matches!(r.nodes[&enc], NodeOutput::OneHot { columns: 0, added: 0, skipped: 0 }), "{:?}", r.nodes[&enc]);
        assert_eq!(r.model(reg).unwrap().features, ["a", "b"]);
    }

    #[test]
    fn err_explains_too_many_categories_in_french() {
        let e = err(ml::error::error::ForgeError::TooManyCategories {
            context: "OneHotEncoder::fit",
            column: "id".into(),
            count: 60,
            max: 50,
        });
        assert_eq!(
            e,
            "La colonne « id » a 60 valeurs différentes : trop pour l'encoder (max 50). Excluez-la dans la page Données."
        );
    }

    #[test]
    fn err_keeps_other_engine_messages() {
        let e = ml::error::error::ForgeError::NotFitted;
        let expected = e.to_string();
        assert_eq!(err(ml::error::error::ForgeError::NotFitted), expected);
    }

    #[test]
    fn id_like_text_column_fails_the_run_with_a_french_message() {
        let mut s = String::from("a,id,y\n");
        for i in 0..60 {
            s.push_str(&format!("{i},client{i},{}\n", 2 * i + 1));
        }
        let path = std::env::temp_dir().join("forge_studio_one_hot_ids.csv");
        std::fs::write(&path, s).unwrap();
        let (g, _) = one_hot_graph(path.to_string_lossy().to_string());

        let e = run_sync(g).unwrap_err();
        assert_eq!(
            e,
            "La colonne « id » a 60 valeurs différentes : trop pour l'encoder (max 50). Excluez-la dans la page Données."
        );
    }

    #[test]
    fn id_like_text_column_can_be_excluded_and_the_run_succeeds() {
        let mut s = String::from("a,id,y\n");
        for i in 0..60 {
            s.push_str(&format!("{i},client{i},{}\n", 2 * i + 1));
        }
        let path = std::env::temp_dir().join("forge_studio_one_hot_ids_excl.csv");
        std::fs::write(&path, s).unwrap();
        let (mut g, _) = one_hot_graph(path.to_string_lossy().to_string());
        let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
        g.node_mut(load).unwrap().params.excluded = vec!["id".into()];
        let reg = g.first(BlockType::is_model).unwrap();

        let r = run_sync(g).unwrap();
        assert_eq!(r.model(reg).unwrap().features, ["a"]);
    }

    /// Un identifiant de bloc propre à chaque appel : le fichier filtré
    /// (`forge_studio_{pid}_{id}.csv`) n'est partagé avec aucun autre test.
    fn unique_id() -> usize {
        use std::sync::atomic::AtomicUsize;
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        // loin des identifiants des graphes de test (petits entiers)
        usize::MAX / 2 + NEXT.fetch_add(1, Ordering::Relaxed)
    }

    /// Écrit le CSV filtré, le relit, puis supprime le fichier.
    fn filtered_round_trip(dataset: &Dataset, excluded: &[&String]) -> Dataset {
        let path = write_filtered_csv(unique_id(), dataset, excluded).unwrap();
        let content = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        ml::input_treat::loader::parse_csv(&content).unwrap()
    }

    #[test]
    fn filtered_csv_single_text_column_with_blank_cells_keeps_every_row() {
        let ds = ml::input_treat::loader::parse_csv("a,ville\n1,Paris\n2,\n3,\n4,Lyon").unwrap();
        let a = "a".to_string();

        let back = filtered_round_trip(&ds, &[&a]);

        assert_eq!(back.n_row(), 4);
        assert!(back.headers().is_empty());
        assert_eq!(back.text_column("ville").unwrap().values(), &["Paris", "", "", "Lyon"]);
    }

    #[test]
    fn filtered_csv_round_trips_numbers_and_quoted_text() {
        let content = "a;nom;\"prix; en €\";ville\n1,5;\"Dupont, Jean\";300,5;Paris\n2;\"dit \"\"le grand\"\"\";;\n;x;7;Lyon\n";
        let ds = ml::input_treat::loader::parse_csv(content).unwrap();
        assert_eq!(ds.headers(), &["a", "prix; en €"]);

        let back = filtered_round_trip(&ds, &[]);

        assert_eq!(back.headers(), ds.headers());
        assert_eq!(back.n_row(), 3);
        assert_eq!(back.rows()[0], vec![1.5, 300.5]);
        assert!(back.rows()[1][1].is_nan());
        assert!(back.rows()[2][0].is_nan());
        assert_eq!(back.text_columns(), ds.text_columns());
        assert_eq!(back.text_column("nom").unwrap().values(), &["Dupont, Jean", "dit \"le grand\"", "x"]);
    }

    #[test]
    fn filtered_csv_drops_excluded_text_and_numeric_columns() {
        let ds = ml::input_treat::loader::parse_csv("a,b,ville,pays\n1,2,Paris,France\n3,4,Lyon,France").unwrap();
        let (b, pays) = ("b".to_string(), "pays".to_string());

        let back = filtered_round_trip(&ds, &[&b, &pays]);

        assert_eq!(back.headers(), &["a"]);
        assert_eq!(back.rows(), &[vec![1.0], vec![3.0]]);
        assert_eq!(back.text_columns().len(), 1);
        assert_eq!(back.text_column("ville").unwrap().values(), &["Paris", "Lyon"]);
    }

    // ---------- plus de deux classes ----------

    /// Trois groupes bien séparés sur a et b ; `labels` : la réponse de chacun. Une ligne
    /// sur quinze contredit la règle, pour avoir des erreurs à montrer.
    fn groups_csv(name: &str, labels: &[&str]) -> String {
        let n = labels.len();
        let rows: String = (0..60 * n)
            .map(|i| {
                let g = i % n;
                let (a, b) = (10 * g + (i / n) % 7, (g * g) % 5 * 6 + (i / 11) % 4);
                format!("{a},{b},{}\n", labels[if i % 15 == 4 { (g + 1) % n } else { g }])
            })
            .collect();
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
        path.to_string_lossy().to_string()
    }

    const CLASSIFIERS: [BlockType; 3] = [BlockType::LogisticRegression, BlockType::KNearestNeighbors, BlockType::ClassificationTree];

    fn groups_demo(path: String, kind: BlockType) -> (Graph, usize, usize) {
        let mut g = Graph::demo(path, "y".into());
        let model = g.first(BlockType::is_model).unwrap();
        let n = g.node_mut(model).unwrap();
        (n.kind, n.params) = (kind, Params { lr: 0.5, epochs: 400, k: 4, ..Params::for_kind(kind) });
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
        (g, model, eval)
    }

    /// Les étiquettes, et si la cible n'a que deux classes (courbe ROC possible).
    const TARGETS: [(&str, &[&str]); 5] = [
        ("texte", &["tulipe", "lys", "rose"]),
        ("nombres", &["3", "7", "10"]),
        ("zero", &["0", "1", "2"]),
        ("deux", &["Paris", "Lyon"]),
        ("onze", &["20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30"]),
    ];

    #[test]
    fn every_classifier_answers_like_the_engine_with_any_classes() {
        for (name, labels) in TARGETS {
            for kind in CLASSIFIERS {
                let path = groups_csv(&format!("forge_studio_groups_{name}_{}.csv", kind.key()), labels);
                let (g, id, eval) = groups_demo(path, kind);
                let r = run_sync(g.clone()).unwrap();
                let (m, e) = (r.model(id).unwrap(), r.eval(eval).unwrap());
                let what = format!("{} {name}", kind.title());
                assert!(!m.classes.yes_no() && m.classes == e.classes && m.learned.len() == labels.len(), "{what}");
                let mut shown: Vec<String> = m.classes.values().iter().map(|c| m.classes.label(*c)).collect();
                let mut expected = labels.iter().map(|l| l.to_string()).collect::<Vec<_>>();
                shown.sort();
                expected.sort();
                assert_eq!(shown, expected, "{what}");

                // Studio refait les calculs du moteur : mêmes réponses, mêmes probabilités
                let engine = m.file.as_ref().unwrap().build().unwrap();
                let raw: Vec<Vec<f32>> = e.x_test.iter().map(|x| m.unscaled(x)).collect();
                let proba = engine.predict_class_proba(&raw).unwrap().unwrap();
                for ((row, pred), p) in e.x_test.iter().zip(&e.y_pred).zip(&proba) {
                    let chances = m.chances_row(row);
                    assert_eq!(chances[0].0, *pred, "{what} {chances:?}");
                    assert!(chances.is_sorted_by(|a, b| a.1 >= b.1));
                    assert!((chances.iter().map(|c| c.1).sum::<f32>() - 1.0).abs() < 1e-5);
                    for (class, share) in &chances {
                        let i = m.learned.iter().position(|c| c == class).unwrap();
                        assert!((share - p[i]).abs() < 1e-3, "{what} {share} {p:?}");
                    }
                    match m.explain_row(row).unwrap() {
                        Why::Votes(Votes { voters: v, .. }) => {
                            let votes = v.iter().filter(|v| v.class == *pred).count();
                            assert_eq!((v.len(), votes as f32 / 4.0), (4, chances[0].1));
                        }
                        Why::Path(p) => assert_eq!(p.shares, chances),
                        Why::Push(push) => assert_eq!((labels.len(), push.total() > 0.0), (2, *pred == 1.0)),
                        Why::Lean(l) => {
                            // l'écart expliqué est bien celui des probabilités : log(p / moyenne géométrique)
                            let mean = chances.iter().map(|c| c.1.max(1e-30).ln()).sum::<f32>() / chances.len() as f32;
                            assert_eq!((l.class, &l.chances), (*pred, &chances));
                            assert!((l.effect.total() - (chances[0].1.ln() - mean)).abs() < 1e-2, "{what} {l:?}");
                        }
                        Why::Sum(_) => panic!("{what}"),
                    }
                }

                // mesures
                let Metrics::Classification { accuracy, precision, averaged, .. } = e.metrics else { panic!("{what}") };
                assert!(averaged && accuracy > 0.7 && m.train_score > 0.7, "{what} {accuracy} {}", m.train_score);
                let matrix = e.matrix.as_ref().unwrap();
                assert_eq!(matrix.counts.iter().flatten().sum::<usize>(), e.y_true.len());
                assert!((matrix.accuracy() - accuracy).abs() < 1e-6 && (matrix.macro_score().precision - precision).abs() < 1e-6);
                assert_eq!((e.roc.is_some(), e.confusion().is_some()), (labels.len() == 2, labels.len() == 2), "{what}");
                let wrong = e.confusions().iter().map(|c| c.2).sum::<usize>();
                assert_eq!(wrong, e.y_true.iter().zip(&e.y_pred).filter(|(t, p)| t != p).count());
                assert!(e.rows_to_show(true, 100).len() == wrong && e.confusions().is_sorted_by(|a, b| a.2 >= b.2));
                for (curve, k) in [(&e.k_curve, 4), (&e.depth_curve, m.tree.as_ref().map_or(1, DecisionTree::depth))] {
                    let Some(c) = curve else { continue };
                    assert_eq!(c.k, k);
                    assert!((c.test[k - 1] - accuracy).abs() < 1e-6 && (c.train[k - 1] - m.train_score).abs() < 1e-6, "{what}");
                }

                // le fichier enregistré garde les noms
                let json = r.model_json(&g, id).unwrap();
                let back = ModelFile::from_json(&json).unwrap();
                assert_eq!(back.class_names, m.classes.names(), "{what}");
                let json: serde_json::Value = serde_json::from_str(&json).unwrap();
                assert_eq!((json["evaluation"]["average"].as_str(), json["evaluation"]["classes"].as_array().unwrap().len()), (Some("macro"), labels.len()));
                // comme `forge serve` : un numéro de classe s'écrit en nombre, un nom en texte
                let named = labels.iter().any(|l| l.parse::<i64>().is_err());
                for c in json["evaluation"]["classes"].as_array().unwrap() {
                    let class = &c["class"];
                    assert!(if named { class.is_string() } else { class.is_i64() && labels.contains(&class.to_string().as_str()) }, "{what} {class}");
                }
            }
        }
    }

    /// `groups_demo` sans « Normaliser » : les lignes demandées gardent l'échelle du fichier.
    fn raw_demo(path: String, kind: BlockType) -> (Graph, usize, usize) {
        let (mut g, id, eval) = groups_demo(path, kind);
        let find = |g: &Graph, k| g.first(|b| b == k).unwrap();
        let (norm, select, split) = (find(&g, BlockType::Normalisation), find(&g, BlockType::SelectTarget), find(&g, BlockType::TrainTestSplit));
        g.remove(norm);
        g.connect(select, X, split, X).unwrap();
        (g, id, eval)
    }

    #[test]
    fn knn_ties_between_scattered_classes_answer_like_the_engine() {
        // une ligne par abscisse, 10, 3, 7 à tour de rôle : à mi-chemin, k = 2 donne une égalité
        let rows: String = (0..90).map(|i| format!("{i},0,{}\n", [10, 3, 7][i % 3])).collect();
        let path = std::env::temp_dir().join("forge_studio_knn_ties.csv");
        std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
        for k in [2, 4] {
            let (mut g, id, _) = raw_demo(path.to_string_lossy().to_string(), BlockType::KNearestNeighbors);
            g.node_mut(id).unwrap().params.k = k;
            let r = run_sync(g).unwrap();
            let m = r.model(id).unwrap();
            let engine = m.file.as_ref().unwrap().build().unwrap();
            let queries: Vec<Vec<f32>> = (0..89).map(|i| vec![i as f32 + 0.5, 0.0]).collect();
            let (pred, proba) = (engine.predict(&queries).unwrap(), engine.predict_class_proba(&queries).unwrap().unwrap());
            let mut ties = 0;
            for ((q, p), pp) in queries.iter().zip(&pred).zip(&proba) {
                let chances = m.chances(q);
                ties += usize::from(chances.len() > 1 && chances[0].1 == chances[1].1);
                // à égalité, la plus petite classe, comme le moteur
                assert_eq!((m.predict(q), chances[0].0), (*p, *p), "k = {k}, a = {} : {chances:?}", q[0]);
                for (class, share) in &chances {
                    assert_eq!(*share, pp[m.learned.iter().position(|c| c == class).unwrap()]);
                }
                let Some(Why::Votes(Votes { voters: v, .. })) = m.explain(q) else { panic!() };
                assert_eq!(v.iter().filter(|v| v.class == *p).count() as f32 / k as f32, chances[0].1);
            }
            assert!(k == 4 || ties > 20, "{ties}");
        }
    }

    #[test]
    fn softmax_leanings_are_the_weights_minus_their_mean_times_the_gap_to_the_average_row() {
        for (scaled, labels) in [(true, &["3", "-7", "10"][..]), (false, &["tulipe", "lys", "rose", "iris"])] {
            let path = groups_csv(&format!("forge_studio_lean_{scaled}.csv"), labels);
            let (g, id, eval) = if scaled { groups_demo(path, BlockType::LogisticRegression) } else { raw_demo(path, BlockType::LogisticRegression) };
            let r = run_sync(g).unwrap();
            let (m, e) = (r.model(id).unwrap(), r.eval(eval).unwrap());
            let (w, b) = (&m.class_weights, &m.class_biases);
            let n = w.len() as f32;
            // refait à la main : score de chaque classe, écart à la moyenne des classes
            let score = |c: usize, row: &[f32]| b[c] + w[c].iter().zip(row).map(|(w, x)| w * x).sum::<f32>();
            for row in &e.x_test {
                let Some(Why::Lean(l)) = m.explain_row(row) else { panic!() };
                let c = m.learned.iter().position(|v| *v == l.class).unwrap();
                for (j, got) in l.effect.contributions.iter().enumerate() {
                    let mean = w.iter().map(|w| w[j]).sum::<f32>() / n;
                    let by_hand = (w[c][j] - mean) * (row[j] - m.center[j]);
                    assert!((got - by_hand).abs() <= 1e-4 * by_hand.abs().max(1.0), "{got} {by_hand}");
                }
                // le total (base comprise) : écart du score de la classe prédite à la moyenne des scores
                let gap = |row: &[f32]| score(c, row) - (0..w.len()).map(|k| score(k, row)).sum::<f32>() / n;
                assert!((l.effect.total() - gap(row)).abs() < 1e-3, "{l:?}");
                assert!((l.effect.base - gap(&m.center)).abs() < 1e-3);
                // la classe prédite a le plus grand écart : c'est elle que donne le moteur
                assert!((0..w.len()).all(|k| score(k, row) <= score(c, row)));
                let engine = m.file.as_ref().unwrap().build().unwrap();
                assert_eq!(engine.predict(&[m.unscaled(row)]).unwrap()[0], l.class);
                assert_eq!(l.base, m.chances_row(&m.center));
            }
        }
    }

    #[test]
    fn two_named_classes_are_scored_by_their_average_everywhere() {
        // « Zurich » vient d'abord dans le fichier, mais « Annecy » est la classe 0
        let labels = ["Zurich", "Annecy"];
        let path = groups_csv("forge_studio_two_names.csv", &labels);
        for kind in CLASSIFIERS {
            let (g, id, eval) = groups_demo(path.clone(), kind);
            let r = run_sync(g).unwrap();
            let (m, e) = (r.model(id).unwrap(), r.eval(eval).unwrap());
            assert_eq!((m.classes.label(0.0), m.classes.label(1.0)), ("Annecy".to_string(), "Zurich".to_string()));
            assert_eq!(m.classes.scoring_label(ml::model_selection::scoring::Scoring::F1), "F1 moyen");
            // le moteur fait la moyenne des deux noms : c'est elle que montre Forge Lab
            let engine = m.file.as_ref().unwrap().build().unwrap();
            let raw: Vec<Vec<f32>> = e.x_test.iter().map(|x| m.unscaled(x)).collect();
            let report = ml::model::evaluate::evaluate_with_names(&engine, &raw, &e.y_true, m.classes.names()).unwrap();
            let ml::model::evaluate::EvaluationReport::Classification { f1, accuracy, .. } = report else { panic!() };
            let Metrics::Classification { f1: shown, accuracy: shown_accuracy, averaged, .. } = e.metrics else { panic!() };
            let mean = e.scores().iter().map(|s| s.f1).sum::<f32>() / 2.0;
            assert!(averaged && (shown - mean).abs() < 1e-6 && (f1 - mean).abs() < 1e-6, "{kind:?} {f1} {mean}");
            assert!((shown_accuracy - accuracy).abs() < 1e-6);
            // la courbe ROC reste, à leurs noms
            assert!(e.roc.is_some(), "{kind:?}");
        }
    }

    /// Chaque point des courbes k et profondeur est le score d'un modèle réellement entraîné
    /// avec ce réglage.
    #[test]
    fn each_curve_point_is_the_score_of_a_model_trained_with_that_setting() {
        for (name, labels) in [("nombres", &["3", "7", "10"][..]), ("negatifs", &["-4", "0", "6", "-1"]), ("texte", &["tulipe", "lys", "rose"]), ("oui", &["0", "1"])] {
            let path = groups_csv(&format!("forge_studio_curve_{name}.csv"), labels);
            for kind in [BlockType::KNearestNeighbors, BlockType::ClassificationTree] {
                let scores = |set: &dyn Fn(&mut Params)| {
                    let (mut g, id, eval) = groups_demo(path.clone(), kind);
                    set(&mut g.node_mut(id).unwrap().params);
                    let r = run_sync(g).unwrap();
                    let e = r.eval(eval).unwrap();
                    let curve = e.k_curve.clone().or(e.depth_curve.clone());
                    (r.model(id).unwrap().train_score, e.metrics.score(), curve)
                };
                let (_, _, curve) = scores(&|_| {});
                let curve = curve.unwrap();
                let last = if kind == BlockType::KNearestNeighbors { 12 } else { curve.test.len() };
                for v in 1..=last {
                    let (train, test, _) = scores(&|p: &mut Params| if kind == BlockType::KNearestNeighbors { p.k = v } else { p.max_depth = v });
                    assert_eq!((curve.train[v - 1], curve.test[v - 1]), (train, test), "{name} {kind:?} {v}");
                }
            }
        }
    }

    #[test]
    fn search_and_cross_validation_accept_any_classes() {
        for (name, labels) in TARGETS {
            let path = groups_csv(&format!("forge_studio_folds_{name}.csv"), labels);
            for model in [SearchModel::Logistic, SearchModel::Knn, SearchModel::ClassificationTree] {
                let (mut g, id, eval) = search_demo(path.clone(), model);
                let p = &mut g.node_mut(id).unwrap().params;
                (p.grid_lr, p.grid_epochs, p.scoring) = (vec![0.5], vec![100], ScoreChoice::F1);
                let r = run_sync(g).unwrap();
                let s = r.search(id).unwrap();
                assert!(s.report.best_score > 0.6 && r.eval(eval).unwrap().metrics.score() > 0.6, "{name} {model} {}", s.report.best_score);
                // deux noms compris : aucun n'est le « oui »
                assert_eq!(s.score_name(), "F1 moyen", "{name}");

                let (mut g, id) = validation_demo(path.clone(), model);
                let p = &mut g.node_mut(id).unwrap().params;
                (p.lr, p.epochs) = (0.5, 100);
                let r = run_sync(g).unwrap();
                let v = r.validation(id).unwrap();
                assert!(v.report.mean > 0.6 && v.report.folds.len() == 5, "{name} {model}");
                // la part de la classe 1 n'existe que pour un oui / non, jamais pour deux noms
                assert_eq!(v.share_name(), None, "{name}");
                assert_eq!((v.classes.values().len(), v.score_name().as_str()), (labels.len(), "Bonnes réponses"));
            }
        }
    }

    #[test]
    fn the_text_target_is_never_encoded() {
        // « ville » aide à prédire « y » ; l'encodeur reçoit les deux colonnes
        for kind in CLASSIFIERS {
            let rows: String = (0..90).map(|i| format!("{},{},{}\n", i % 10, ["Paris", "Lyon", "Nice"][i % 3], ["lys", "rose", "tulipe"][i % 3])).collect();
            let path = std::env::temp_dir().join(format!("forge_studio_text_both_{}.csv", kind.key()));
            std::fs::write(&path, format!("a,ville,y\n{rows}")).unwrap();
            let (mut g, id, eval) = groups_demo(path.to_string_lossy().to_string(), kind);
            let (load, select) = (g.first(|k| k == BlockType::LoadCsv).unwrap(), g.first(|k| k == BlockType::SelectTarget).unwrap());
            let enc = g.add(BlockType::OneHotEncode, iced::Point::ORIGIN);
            g.connect(load, DATASET, enc, DATASET).unwrap();
            g.connect(enc, DATASET, select, DATASET).unwrap();
            let r = run_sync(g.clone()).unwrap();
            let m = r.model(id).unwrap();
            assert_eq!(m.features, ["a", "ville_Lyon", "ville_Nice", "ville_Paris"]);
            assert!(matches!(r.nodes[&enc], NodeOutput::OneHot { columns: 1, added: 3, skipped: 0 }), "{:?}", r.nodes[&enc]);
            assert_eq!(r.eval(eval).unwrap().metrics.score(), 1.0);
            let file = m.file.as_ref().unwrap();
            assert_eq!((file.target.as_deref(), file.text_columns.len()), (Some("y"), 1));
            let row = file.row(&HashMap::from([("a".to_string(), "4".to_string()), ("ville".to_string(), "Nice".to_string())])).unwrap();
            assert_eq!(file.class_name(file.build().unwrap().predict(&[row]).unwrap()[0]), Some("tulipe"));

            // deux cibles de texte derrière le même encodeur : il ne peut en garder qu'une
            let other = g.add(BlockType::SelectTarget, iced::Point::ORIGIN);
            g.node_mut(other).unwrap().params.target = "ville".into();
            g.connect(enc, DATASET, other, DATASET).unwrap();
            assert!(run_sync(g).unwrap_err().contains("deux cibles de texte, « y » et « ville »"));
        }
    }

    #[test]
    fn a_class_seen_only_in_the_test_rows_keeps_its_name_out_of_yes_or_no() {
        // sans mélange, la classe 2 n'est que dans les dernières lignes
        let rows: String = (0..50).map(|i| format!("{i},{},{}\n", i % 7, if i >= 45 { 2 } else { i / 20 % 2 })).collect();
        let path = std::env::temp_dir().join("forge_studio_late_class.csv");
        std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
        for kind in CLASSIFIERS {
            let (mut g, id, eval) = groups_demo(path.to_string_lossy().to_string(), kind);
            let split = g.first(|k| k == BlockType::TrainTestSplit).unwrap();
            g.node_mut(split).unwrap().params.shuffle = false;
            let r = run_sync(g).unwrap();
            let (m, e) = (r.model(id).unwrap(), r.eval(eval).unwrap());
            assert_eq!((m.learned.as_slice(), m.classes.values()), (&[0.0, 1.0][..], &[0.0, 1.0, 2.0][..]));
            assert_eq!((m.classes.label(0.0).as_str(), e.classes.label(2.0).as_str()), ("0", "2"));
            assert_eq!(e.scores()[2].support, 5);
        }
    }

    #[test]
    fn each_unusable_training_target_has_its_own_french_message() {
        let cases: [(&str, fn(usize) -> String, &str); 7] = [
            ("fractions", |i| (i as f32 / 4.0).to_string(), "La cible contient 0,25 : une classe doit être un nombre entier"),
            ("dates", |i| (20_240_101 + i % 2).to_string(), "trop grand pour un numéro de classe"),
            ("prix", |i| i.to_string(), "La cible a 120 valeurs différentes (max 100 classes)"),
            ("vide", |i| if i == 6 { String::new() } else { (i % 2).to_string() }, "La colonne cible « y » est vide à la ligne 7"),
            ("texte_vide", |i| if i == 6 { String::new() } else { ["lys", "rose"][i % 2].into() }, "La colonne cible « y » est vide à la ligne 7"),
            ("identifiants", |i| format!("client{i}"), "La colonne « y » a 120 textes différents (max 100 classes)"),
            ("constante", |_| "lys".into(), "le même texte sur toutes les lignes"),
        ];
        for (name, target, says) in cases {
            let rows: String = (0..120).map(|i| format!("{i},{},{}\n", i % 7, target(i))).collect();
            let path = std::env::temp_dir().join(format!("forge_studio_bad_{name}.csv"));
            std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
            let path = path.to_string_lossy().to_string();
            let mut graphs: Vec<Graph> = CLASSIFIERS.iter().map(|k| groups_demo(path.clone(), *k).0).collect();
            graphs.push(search_demo(path.clone(), SearchModel::Knn).0);
            graphs.push(validation_demo(path, SearchModel::Knn).0);
            for g in graphs {
                let e = run_sync(g).unwrap_err();
                assert!(e.contains(says) && !e.contains("multi"), "{name} : {e}");
            }
        }
    }

    /// Un modèle appris sur `train`, évalué sur les lignes de `test` (même échelle : pas de
    /// normalisation). Renvoie le graphe, le modèle et l'évaluation.
    fn second_file_demo(train: String, test: String, kind: BlockType) -> (Graph, usize, usize) {
        let (mut g, model, eval) = groups_demo(train, kind);
        let id = |g: &Graph, k| g.first(|b| b == k).unwrap();
        let (norm, select, split) = (id(&g, BlockType::Normalisation), id(&g, BlockType::SelectTarget), id(&g, BlockType::TrainTestSplit));
        g.remove(norm);
        g.connect(select, X, split, X).unwrap();
        let load = g.add(BlockType::LoadCsv, iced::Point::ORIGIN);
        g.node_mut(load).unwrap().params.path = test;
        let select = g.add(BlockType::SelectTarget, iced::Point::ORIGIN);
        g.node_mut(select).unwrap().params.target = "y".into();
        g.connect(load, DATASET, select, DATASET).unwrap();
        g.connect(select, X, eval, X).unwrap();
        g.connect(select, Y, eval, Y).unwrap();
        (g, model, eval)
    }

    #[test]
    fn a_class_keeps_its_colour_when_the_test_file_has_one_more() {
        let dir = std::env::temp_dir();
        let write = |name: &str, labels: &[u8]| {
            let rows: String = (0..60).map(|i| format!("{},{},{}\n", 10 * (i % labels.len()) + i % 4, i % 7, labels[i % labels.len()])).collect();
            let path = dir.join(name);
            std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
            path.to_string_lossy().to_string()
        };
        // 5 tombe entre 3 et 7 : trié avec les autres, il décalerait 7 et 10
        let (train, test) = (write("forge_studio_colour_train.csv", &[3, 7, 10]), write("forge_studio_colour_test.csv", &[3, 5, 7, 10]));
        for kind in CLASSIFIERS {
            let (g, model, eval) = second_file_demo(train.clone(), test.clone(), kind);
            let r = run_sync(g).unwrap();
            let (m, e) = (r.model(model).unwrap(), r.eval(eval).unwrap());
            assert_eq!((m.classes.values(), e.classes.values()), (&[3.0, 7.0, 10.0][..], &[3.0, 7.0, 10.0, 5.0][..]), "{kind:?}");
            for c in m.classes.values() {
                assert_eq!(e.classes.position(*c), m.classes.position(*c), "{kind:?} {c}");
            }
            assert_eq!(e.classes.label(5.0), "5");
        }
    }

    #[test]
    fn a_second_file_is_read_with_the_names_of_the_model() {
        let dir = std::env::temp_dir();
        let write = |name: &str, label: &dyn Fn(usize) -> &'static str| {
            let rows: String = (0..60).map(|i| format!("{},{},{}\n", 10 * (i % 3) + i % 4, i % 7, label(i % 3))).collect();
            let path = dir.join(name);
            std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
            path.to_string_lossy().to_string()
        };
        let train = write("forge_studio_names_a.csv", &|g| ["lys", "rose", "tulipe"][g]);
        let with_second = |test: String, kind| {
            let (g, _, eval) = second_file_demo(train.clone(), test, kind);
            run_sync(g).map(|r| r.eval(eval).unwrap().clone())
        };
        // sans « lys », rose et tulipe auraient d'autres numéros dans ce fichier
        let rows: String = (0..60).map(|i| format!("{},{},{}\n", 10 * (1 + i % 2) + i % 4, i % 7, ["rose", "tulipe"][i % 2])).collect();
        let two = dir.join("forge_studio_names_b.csv");
        std::fs::write(&two, format!("a,b,y\n{rows}")).unwrap();
        for kind in [BlockType::KNearestNeighbors, BlockType::ClassificationTree] {
            let e = with_second(two.to_string_lossy().to_string(), kind).unwrap();
            assert_eq!((e.metrics.score(), e.y_true == e.y_pred), (1.0, true));
            assert_eq!(e.classes.label(e.y_true[1]), "tulipe");
            let curve = e.k_curve.or(e.depth_curve).unwrap();
            assert_eq!(curve.test[curve.k - 1], 1.0);
        }
        let tree = BlockType::ClassificationTree;
        let e = with_second(write("forge_studio_names_c.csv", &|g| ["lys", "rose", "iris"][g]), tree).unwrap_err();
        assert!(e.contains("contiennent « iris », une réponse que le modèle n'a jamais vue"), "{e}");
        let e = with_second(write("forge_studio_names_d.csv", &|g| ["1", "2", "3"][g]), tree).unwrap_err();
        assert!(e.contains("Le modèle a appris des textes"), "{e}");
        // un nom avec des guillemets et des mots anglais : cité tel quel
        let odd = with_second(write("forge_studio_names_e.csv", &|g| ["lys", "rose", "\"« rose » and | \"\"blanche\"\"\""][g]), tree).unwrap_err();
        assert!(odd.starts_with("Les lignes de vérification contiennent « « rose » and | \"blanche\" », une réponse"), "{odd}");
        assert!(odd.contains("ajoutez des exemples de « « rose » and | \"blanche\" »"), "{odd}");
    }

    #[test]
    fn a_target_value_that_is_not_a_class_is_written_the_french_way() {
        let say = |value, expected| err(ml::error::error::ForgeError::InvalidParameter { context: "Studio::classes", name: "class label", value, expected });
        let half = say(2.5, CLASS_LABEL_EXPECTED);
        assert!(half.starts_with("La cible contient 2,5 : une classe doit être un nombre entier."), "{half}");
        // sans arrondi trompeur : 2,0004 n'est pas « 2,0 »
        assert!(say(2.0004, CLASS_LABEL_EXPECTED).starts_with("La cible contient 2,0004 :"));
        assert!(say(f32::NAN, CLASS_LABEL_EXPECTED).starts_with("La cible contient une valeur illisible :"));
        let large = say(3e7, CLASS_LABEL_TOO_LARGE);
        assert!(large.starts_with(&format!("La cible contient {} :", crate::fmt::num(3e7, 0))), "{large}");
    }

    #[test]
    fn every_class_label_error_has_its_own_french_message() {
        use ml::error::error::{ForgeError, LabelProblem};
        let say = |problem| err(ForgeError::ClassLabel { context: "BlockKind::evaluate", problem });
        let known = vec!["lys".to_string(), "rose".to_string()];
        let named = say(LabelProblem::Named { label: "« x » and y".into() });
        assert!(named.contains("contient du texte (« « x » and y »)"), "{named}");
        let numbered = say(LabelProblem::Numbered { label: "4".into(), known: known.clone() });
        assert!(numbered.starts_with("Le modèle a appris des textes") && numbered.contains("(« lys », « rose »)") && numbered.contains("4"), "{numbered}");
        let unnamed = say(LabelProblem::Unnamed { class: 3.0, names: 2 });
        assert!(unnamed.contains("classe 3") && unnamed.contains("aucun nom"), "{unnamed}");
        let unknown = say(LabelProblem::Unknown { label: "iris".into(), known });
        assert!(unknown.contains("« iris »") && unknown.contains("jamais vue"), "{unknown}");
    }

    #[test]
    fn a_second_file_with_three_classes_is_refused_at_evaluation() {
        let dir = std::env::temp_dir();
        let two: String = (0..60).map(|i| format!("{},{},{}\n", i, i % 7, i / 30)).collect();
        let (a, b) = (dir.join("forge_studio_two.csv"), dir.join("forge_studio_then_three.csv"));
        std::fs::write(&a, format!("a,b,y\n{two}")).unwrap();
        let three: String = (0..60).map(|i| format!("{},{},{}\n", i, i % 7, i / 20)).collect();
        std::fs::write(&b, format!("a,b,y\n{three}")).unwrap();
        let mut g = Graph::demo(a.to_string_lossy().to_string(), "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        let node = g.node_mut(reg).unwrap();
        (node.kind, node.params) = (BlockType::ClassificationTree, Params::for_kind(BlockType::ClassificationTree));
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
        let load = g.add(BlockType::LoadCsv, iced::Point::ORIGIN);
        g.node_mut(load).unwrap().params.path = b.to_string_lossy().to_string();
        let target = g.add(BlockType::SelectTarget, iced::Point::ORIGIN);
        g.node_mut(target).unwrap().params.target = "y".into();
        g.connect(load, DATASET, target, DATASET).unwrap();
        g.connect(target, X, eval, X).unwrap();
        g.connect(target, Y, eval, Y).unwrap();
        match run_sync(g) {
            Err(e) => assert!(e.contains("contiennent la classe 2, alors que le modèle n'a appris que 0 et 1"), "{e}"),
            Ok(r) => panic!("{:?} {:?}", r.eval(eval).unwrap().metrics.score(), r.eval(eval).unwrap().matrix),
        }
    }

    #[test]
    fn an_unusable_target_in_a_second_file_is_explained_in_french() {
        let write = |name: &str, target: fn(usize) -> String| {
            let rows: String = (0..120).map(|i| format!("{i},{},{}\n", i % 7, target(i))).collect();
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
            path.to_string_lossy().to_string()
        };
        let train = write("forge_studio_first_file.csv", |i| (i / 60).to_string());
        let cases: [(&str, fn(usize) -> String, &str); 3] = [
            ("forge_studio_second_quarters.csv", |i| (i as f32 / 4.0).to_string(), "La cible contient 0,25 : une classe doit être un nombre entier"),
            ("forge_studio_second_dates.csv", |i| (20_240_101 + i % 2).to_string(), "trop grand pour un numéro de classe"),
            ("forge_studio_second_prices.csv", |i| i.to_string(), "La cible a 120 valeurs différentes (max 100 classes)"),
        ];
        for (name, target, says) in cases {
            let mut g = Graph::demo(train.clone(), "y".into());
            let reg = g.first(BlockType::is_model).unwrap();
            let node = g.node_mut(reg).unwrap();
            (node.kind, node.params) = (BlockType::ClassificationTree, Params::for_kind(BlockType::ClassificationTree));
            let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
            let load = g.add(BlockType::LoadCsv, iced::Point::ORIGIN);
            g.node_mut(load).unwrap().params.path = write(name, target);
            let select = g.add(BlockType::SelectTarget, iced::Point::ORIGIN);
            g.node_mut(select).unwrap().params.target = "y".into();
            g.connect(load, DATASET, select, DATASET).unwrap();
            g.connect(select, X, eval, X).unwrap();
            g.connect(select, Y, eval, Y).unwrap();
            let e = run_sync(g).unwrap_err();
            assert!(e.contains(says), "{name} : {e}");
        }
    }

    #[test]
    fn err_explains_unusable_class_targets_in_french() {
        use ml::{
            error::error::ForgeError, input_treat::dataset::TextColumn, metrics::classification::labels::distinct_classes,
            preprocessing::label::LabelEncoder,
        };
        // erreurs produites par la bibliothèque, pour suivre ses textes
        let text = |r: Result<Vec<f32>, ForgeError>| err(r.unwrap_err());
        assert!(text(distinct_classes("t", &[0.0, 2.5])).contains("La cible contient 2,5 : une classe doit être un nombre entier"));
        assert!(text(distinct_classes("t", &[0.0, 16_777_216.0])).contains("trop grand pour un numéro de classe"));
        let many: Vec<f32> = (0..101).map(|i| i as f32).collect();
        assert!(text(distinct_classes("t", &many)).starts_with("La cible a 101 valeurs différentes (max 100 classes)"));
        let column = TextColumn::new("espece".into(), vec!["lys".into(), "".into()]);
        assert!(text(LabelEncoder::new().fit_transform(&column)).starts_with("La colonne cible « espece » est vide à la ligne 2"));
    }

    #[test]
    fn a_fractional_target_is_explained_in_french() {
        // 0,2 et 0,9 s'arrondissent à 0 et 1, mais ce ne sont pas des classes
        let rows: String = (0..60).map(|i| format!("{i},{},{}\n", i % 7, if i < 30 { 0.2 } else { 0.9 })).collect();
        let path = std::env::temp_dir().join("forge_studio_fractional.csv");
        std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
        let path = path.to_string_lossy().to_string();
        let mut graphs: Vec<Graph> = [BlockType::LogisticRegression, BlockType::KNearestNeighbors, BlockType::ClassificationTree]
            .into_iter()
            .map(|kind| {
                let mut g = Graph::demo(path.clone(), "y".into());
                let reg = g.first(BlockType::is_model).unwrap();
                let node = g.node_mut(reg).unwrap();
                (node.kind, node.params) = (kind, Params::for_kind(kind));
                g
            })
            .collect();
        graphs.push(search_demo(path.clone(), crate::graph::SearchModel::Knn).0);
        graphs.push(validation_demo(path, crate::graph::SearchModel::Knn).0);
        for g in graphs {
            let e = run_sync(g).unwrap_err();
            assert!(e.contains("une classe doit être un nombre entier"), "{e}");
        }
    }

    #[test]
    fn only_the_target_of_the_y_wire_is_checked() {
        // y (0 / 1) vient du premier fichier, x d'un second dont la cible a trois classes
        let dir = std::env::temp_dir();
        let write = |name: &str, per_class: usize| {
            let rows: String = (0..60).map(|i| format!("{},{},{}\n", i, i % 7, i / per_class)).collect();
            let path = dir.join(name);
            std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
            path.to_string_lossy().to_string()
        };
        let mut g = Graph::demo(write("forge_studio_y_two.csv", 30), "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        let node = g.node_mut(reg).unwrap();
        (node.kind, node.params) = (BlockType::ClassificationTree, Params::for_kind(BlockType::ClassificationTree));
        let split = g.first(|k| k == BlockType::TrainTestSplit).unwrap();
        let load = g.add(BlockType::LoadCsv, iced::Point::ORIGIN);
        g.node_mut(load).unwrap().params.path = write("forge_studio_x_three.csv", 20);
        let target = g.add(BlockType::SelectTarget, iced::Point::ORIGIN);
        g.node_mut(target).unwrap().params.target = "y".into();
        g.connect(load, DATASET, target, DATASET).unwrap();
        g.connect(target, X, split, X).unwrap();
        assert!(run_sync(g).is_ok());
    }

    #[test]
    fn err_keeps_the_stratified_non_finite_label_message() {
        use ml::error::error::ForgeError;
        // même nom « class label » mais autre `expected` : message moteur inchangé
        let make = || ForgeError::InvalidParameter {
            context: "StratifiedKFold::split",
            name: "class label",
            value: f32::NAN,
            expected: "a finite value",
        };
        let expected = make().to_string();
        assert_eq!(err(make()), expected);
        // une autre erreur InvalidParameter n'est pas touchée non plus
        let other = ForgeError::InvalidParameter { context: "x", name: "lr", value: -1.0, expected: CLASS_LABEL_EXPECTED };
        let text = other.to_string();
        assert_eq!(err(other), text);
    }

    #[test]
    fn err_explains_constant_target_in_french() {
        let e = err(ml::error::error::ForgeError::ConstantTarget { context: "r2" });
        assert_eq!(
            e,
            "La cible est constante dans les données notées (jeu de test ou pli de validation croisée) : le R² est indéfini. Agrandissez le jeu de test, réduisez le nombre de plis ou choisissez MAE."
        );
    }

    /// y à 3 classes (0, 1, 2) selon a.
    fn three_class_csv(name: &str) -> String {
        let mut s = String::from("a,b,y\n");
        for i in 0..60 {
            let a = (i % 30) as f32;
            let b = (i % 7) as f32;
            s.push_str(&format!("{a},{b},{}\n", i % 30 / 10));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    fn three_class_graph(name: &str, kind: BlockType, with_eval: bool) -> Graph {
        let mut g = Graph::demo(three_class_csv(name), "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        let n = g.node_mut(reg).unwrap();
        n.kind = kind;
        n.params.k = 3;
        n.params.lr = 0.1;
        n.params.epochs = 200;
        n.params.early_stop = false;
        if !with_eval {
            let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
            g.remove(eval);
            assert!(g.first(|k| k == BlockType::Evaluate).is_none());
        }
        g
    }

    #[test]
    fn three_classes_train_with_or_without_an_evaluation() {
        for kind in CLASSIFIERS {
            for with_eval in [true, false] {
                let name = format!("forge_studio_three_class_{}_{with_eval}.csv", kind.key());
                let g = three_class_graph(&name, kind, with_eval);
                let id = g.first(BlockType::is_model).unwrap();
                let r = run_sync(g).unwrap();
                let m = r.model(id).unwrap();
                assert!(m.is_multi() && m.train_score > 0.6, "{kind:?} {}", m.train_score);
            }
        }
    }

    #[test]
    fn regression_on_large_targets_still_evaluates() {
        // y = 3a - 2b + 5 (bien au-delà de 0 / 1) : pas d'erreur d'étiquette
        let g = demo("forge_studio_regression_large_y.csv");
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
        let r = run_sync(g).unwrap();
        assert!(r.eval(eval).unwrap().metrics.score() > 0.99);
    }

    // ---------- optimiser les paramètres ----------

    /// La démo, avec « Optimiser les paramètres » à la place du modèle.
    fn search_demo(path: String, model: crate::graph::SearchModel) -> (Graph, usize, usize) {
        let mut g = Graph::demo(path, "y".into());
        let reg = g.first(BlockType::is_model).unwrap();
        let n = g.node_mut(reg).unwrap();
        n.kind = BlockType::GridSearch;
        n.params = crate::graph::Params::for_kind(BlockType::GridSearch).with_preset(model, crate::graph::Preset::Quick);
        n.params.n_splits = 3;
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
        (g, reg, eval)
    }

    #[test]
    fn grid_search_ridge_feeds_evaluate_and_recovers_weights() {
        let (g, gs, eval) = search_demo(csv("forge_studio_search_ridge.csv"), crate::graph::SearchModel::Ridge);
        assert!(g.unconnected_inputs().is_empty());
        let r = run_sync(g).unwrap();

        let sr = r.search(gs).unwrap();
        // préréglage rapide : 2 vitesses x 1 passe x 2 pénalités
        assert_eq!(sr.report.n_candidates, 4);
        assert_eq!(sr.ranked.len(), 4);
        assert!(sr.ranked[0].best);
        assert_eq!(sr.trainings(), 12);
        let m = r.model(gs).unwrap();
        assert_eq!(m.kind, BlockType::RidgeRegression);
        assert_eq!(m.losses.len(), m.max_epochs);
        assert_eq!(m.weights.len(), 2);
        assert!(r.eval(eval).unwrap().metrics.score() > 0.9);
    }

    #[test]
    fn grid_search_knn_gives_a_k_curve_with_the_best_k() {
        let (g, gs, eval) = search_demo(binary_csv("forge_studio_search_knn.csv"), crate::graph::SearchModel::Knn);
        let r = run_sync(g).unwrap();
        let sr = r.search(gs).unwrap();
        let best_k = sr.report.best_params.get_usize(K).unwrap();
        let m = r.model(gs).unwrap();
        assert!(m.is_classifier());
        assert_eq!(m.neighbors.as_ref().unwrap().k(), best_k);
        assert_eq!(r.eval(eval).unwrap().k_curve.as_ref().unwrap().k, best_k);
    }

    #[test]
    fn grid_search_finds_the_settings_of_a_tree_for_both_tasks() {
        use crate::graph::SearchModel;
        for (model, file) in [
            (SearchModel::RegressionTree, csv("forge_studio_search_tree_reg.csv")),
            (SearchModel::ClassificationTree, binary_csv("forge_studio_search_tree_cls.csv")),
        ] {
            let (mut g, gs, eval) = search_demo(file, model);
            // le réglage du bloc ne doit pas se mélanger à celui trouvé
            g.node_mut(gs).unwrap().params.deep = true;
            assert_eq!(g.node(gs).unwrap().params.combinations(), 3);
            let r = run_sync(g).unwrap();
            let s = r.search(gs).unwrap();
            let best = &s.report.best_params;
            let (depth, min) = (best.get_usize(MAX_DEPTH).unwrap(), best.get_usize(MIN_SAMPLES_SPLIT).unwrap());
            assert_eq!(s.best_params(), format!("profondeur {depth} · découpe dès {min} lignes"));

            let (m, e) = (r.model(gs).unwrap(), r.eval(eval).unwrap());
            let t = m.tree.as_ref().unwrap();
            assert_eq!(m.kind, model.kind());
            assert!(t.depth() <= depth && t.nodes().iter().all(|n| n.split.is_none() || n.n_samples >= min));
            // l'arbre rejoué pour l'affichage est bien celui noté par « Évaluer »
            for (row, pred) in e.x_test.iter().zip(&e.y_pred) {
                let p = m.predict_row(row);
                assert_eq!(if m.is_classifier() { f32::from(u8::from(p > 0.5)) } else { p }, *pred);
            }
            let c = e.depth_curve.as_ref().unwrap();
            assert_eq!(c.k, t.depth());
            assert!((c.test[c.k - 1] - e.metrics.score()).abs() < 1e-5);
        }
    }

    #[test]
    fn cross_validation_scores_a_tree_with_or_without_a_depth_limit() {
        use crate::graph::SearchModel;
        let score = |max_depth, deep| {
            let (mut g, cv) = validation_demo(csv("forge_studio_cv_tree.csv"), SearchModel::RegressionTree);
            let p = &mut g.node_mut(cv).unwrap().params;
            (p.max_depth, p.deep) = (max_depth, deep);
            let r = run_sync(g).unwrap();
            let v = r.validation(cv).unwrap();
            (v.report.mean, v.settings.clone())
        };
        let (short, label) = score(1, false);
        assert_eq!(label, "profondeur 1 · découpe dès 2 lignes");
        let (free, label) = score(1, true);
        assert_eq!(label, "profondeur sans limite · découpe dès 2 lignes");
        assert!(free > short, "{free} <= {short}");
        // assez profond pour ne rien couper : même score que sans limite
        assert_eq!(score(40, false).0, free);
    }

    #[test]
    fn grid_search_logistic_replays_the_best_weights() {
        let (g, gs, _) = search_demo(binary_csv("forge_studio_search_logit.csv"), crate::graph::SearchModel::Logistic);
        let r = run_sync(g).unwrap();
        let m = r.model(gs).unwrap();
        assert_eq!(m.kind, BlockType::LogisticRegression);
        assert!(m.weights.iter().any(|w| *w != 0.0));
        assert!(m.train_score > 0.8);
    }

    #[test]
    fn grid_search_errors_are_explained_in_french() {
        // tous les k dépassent les lignes d'un pli
        let (mut g, gs, _) = search_demo(binary_csv("forge_studio_search_k_too_big.csv"), crate::graph::SearchModel::Knn);
        g.node_mut(gs).unwrap().params.grid_k = vec![500, 1000];
        let e = run_sync(g).unwrap_err();
        assert!(e.starts_with("« Optimiser les paramètres »"), "{e}");
        assert!(e.contains("voisins"), "{e}");

        // plus de plis que de lignes d'apprentissage
        let (mut g, gs, _) = search_demo(csv("forge_studio_search_splits.csv"), crate::graph::SearchModel::Ridge);
        g.node_mut(gs).unwrap().params.n_splits = 1000;
        let e = run_sync(g).unwrap_err();
        assert!(e.contains("plis"), "{e}");
    }

    #[test]
    fn grid_search_params_round_trip_and_old_projects_get_defaults() {
        let p = crate::graph::Params::for_kind(BlockType::GridSearch)
            .with_preset(crate::graph::SearchModel::Logistic, crate::graph::Preset::Wide);
        let p = crate::graph::Params { scoring: crate::graph::ScoreChoice::F1, n_splits: 4, ..p };
        let json = serde_json::to_string(&p).unwrap();
        assert!(json.contains("\"search_model\":\"logistic\""), "{json}");
        assert_eq!(serde_json::from_str::<crate::graph::Params>(&json).unwrap(), p);
        let old: crate::graph::Params = serde_json::from_str("{}").unwrap();
        assert_eq!(old.search_model, crate::graph::SearchModel::Ridge);
        assert_eq!(old.combinations(), 9);
        assert_eq!(old.n_splits, 5);
        assert_eq!(BlockType::from_key("grid_search"), Some(BlockType::GridSearch));
    }

    #[test]
    fn candidate_errors_are_translated() {
        assert!(candidate_error("the training has diverged at 3 epoch : reduce the learning rate").contains("divergé"));
        assert!(candidate_error("KNearestNeighbors::fit : invalid k (50), expected between 1 and the numbers of rows").contains("voisins"));
        assert_eq!(candidate_error("autre chose"), "autre chose");
    }

    #[test]
    fn grid_search_ignores_a_stop_pressed_before_it_starts() {
        let (g, gs, _) = search_demo(csv("forge_studio_search_early_stop.csv"), crate::graph::SearchModel::Ridge);
        let controls = Controls::default();
        controls.stop.store(true, Ordering::Relaxed);
        let (tx, _rx) = mpsc::unbounded();
        let r = run_inner(&g, &controls, &tx).unwrap();
        let sr = r.search(gs).unwrap();
        assert!(!sr.report.stopped_early);
        assert_eq!(sr.report.candidates.len(), sr.report.n_candidates);
    }

    #[test]
    fn the_pause_clock_counts_each_pause_once_and_never_blocks() {
        let c = Controls::default();
        assert_eq!(c.paused_total(), Duration::ZERO);
        c.set_paused(true);
        std::thread::sleep(Duration::from_millis(40));
        // une 2e pause pendant la 1re ne la redémarre pas
        c.set_paused(true);
        let during = c.paused_total();
        assert!(during >= Duration::from_millis(40), "{during:?}");
        // « Arrêter » lève la pause et arrête l'horloge
        c.request_stop();
        assert!(!c.is_paused());
        let after = c.paused_total();
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(c.paused_total(), after);
        // reprendre sans pause ne compte rien
        c.set_paused(false);
        assert_eq!(c.paused_total(), after);

        // l'interface et le moteur en même temps : ni blocage, ni temps négatif
        let c = Arc::new(Controls::default());
        let start = Instant::now();
        let workers: Vec<_> = (0..4)
            .map(|w| {
                let c = c.clone();
                std::thread::spawn(move || {
                    let mut last = Duration::ZERO;
                    for i in 0..20_000 {
                        if w % 2 == 0 {
                            c.set_paused(i % 2 == 0);
                        } else {
                            let now = c.paused_total();
                            assert!(now >= last, "{now:?} < {last:?}");
                            last = now;
                        }
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        assert!(start.elapsed() < Duration::from_secs(30));
        assert!(c.paused_total() <= start.elapsed());
    }

    #[test]
    fn stop_while_paused_ends_the_search_without_waiting_forever() {
        // pause demandée avant le 1er pli, puis « Arrêter » une fois un réglage évalué :
        // le ré-entraînement ne doit pas rester bloqué sur la pause
        let (mut g, gs, _) = search_demo(csv("forge_studio_search_paused_stop.csv"), crate::graph::SearchModel::Ridge);
        g.node_mut(gs).unwrap().params.grid_epochs = vec![20_000];
        // un thread : sur plusieurs, toute la recherche (0,3 s) est souvent finie avant que
        // ce test lise l'événement 3 dans le canal ; il n'y a plus rien à arrêter. La pause
        // et l'arrêt sur plusieurs threads sont vérifiés dans la bibliothèque
        // (`during_a_pause_running_folds_wait_and_the_stop_keeps_what_one_thread_keeps`)
        let controls = Arc::new(Controls::with_parallelism(Parallelism::SEQUENTIAL));
        let (tx, mut rx) = mpsc::unbounded();
        let worker = std::thread::spawn({
            let controls = controls.clone();
            move || run(g, controls, tx)
        });
        let deadline = Instant::now() + Duration::from_secs(120);
        let mut stopped = false;
        let result = loop {
            assert!(Instant::now() < deadline, "la recherche est restée bloquée");
            match rx.try_recv() {
                // 1er réglage évalué sur ses 3 plis
                Ok(RunEvent::Progress { done: 3, .. }) => {
                    controls.set_paused(true);
                    std::thread::sleep(Duration::from_millis(60));
                    controls.request_stop();
                    stopped = true;
                }
                Ok(RunEvent::Done(r)) => break r,
                Ok(RunEvent::Failed(e)) => panic!("{e}"),
                Ok(_) => {}
                Err(_) => std::thread::sleep(Duration::from_millis(1)),
            }
        };
        worker.join().unwrap();
        assert!(stopped);
        assert!(result.search(gs).unwrap().report.stopped_early);
    }

    #[test]
    fn grid_search_sends_progress_events() {
        let (g, gs, _) = search_demo(csv("forge_studio_search_progress.csv"), crate::graph::SearchModel::Ridge);
        let (tx, mut rx) = mpsc::unbounded();
        run_inner(&g, &Controls::default(), &tx).unwrap();
        drop(tx);
        let mut progress = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if let RunEvent::Progress { node, done, total } = ev {
                assert_eq!(node, gs);
                progress.push((done, total));
            }
        }
        // 4 combinaisons x 3 plis, puis le ré-entraînement
        let expected: Vec<(usize, usize)> = (0..=12).map(|d| (d, 12)).collect();
        assert_eq!(progress, expected);
    }

    // ---------- classement ----------

    use crate::graph::{ScoreChoice, SearchModel, SplitChoice};
    use ml::model_selection::{
        cross_validation::CvReport,
        grid_search::{CandidateResult, Params as Combo},
    };

    /// Un bilan fabriqué : une moyenne par candidat (`None` : échec, NaN : score indéfini).
    /// Le meilleur est choisi comme dans le moteur (strictement meilleur, premier à égalité).
    fn ranked(scoring: Scoring, means: &[Option<f32>]) -> SearchOut {
        let mut best: Option<(usize, f32)> = None;
        let mut candidates = Vec::new();
        for (i, mean) in means.iter().enumerate() {
            let mut params = Combo::new();
            params.set(K, ParamValue::Usize(i));
            let error = match mean {
                None => Some("the training has diverged at 3 epoch : reduce the learning rate".to_string()),
                Some(m) if m.is_nan() => Some("mean score is NaN".to_string()),
                Some(m) => {
                    if best.is_none_or(|(_, b)| scoring.is_better(*m, b)) {
                        best = Some((i, *m));
                    }
                    None
                }
            };
            let report = mean.map(|m| CvReport { scoring, fold_scores: vec![m, m], mean: m, std: 0.1 });
            candidates.push(CandidateResult { params, report, error });
        }
        let (best_index, best_score) = best.unwrap();
        let report = GridSearchReport {
            scoring,
            split: SplitKind::KFold,
            n_splits: 2,
            n_candidates: candidates.len(),
            stopped_early: false,
            best_index,
            best_params: candidates[best_index].params.clone(),
            best_score,
            candidates,
        };
        let model = ModelOut {
            kind: BlockType::KNearestNeighbors,
            penalty: Penalty::None,
            epochs: 1,
            max_epochs: 1,
            stop: StopReason::Direct,
            duration: Duration::ZERO,
            losses: vec![],
            features: vec![],
            weights: vec![],
            bias: 0.0,
            classes: Classes::default(),
            learned: vec![],
            class_weights: vec![],
            class_biases: vec![],
            scaling: None,
            center: vec![],
            train_score: 0.0,
            n_train: 0,
            neighbors: None,
            engine: None,
            tree: None,
            file: Err(String::new()),
        };
        SearchOut::new(model, report)
    }

    /// Les numéros des candidats, dans l'ordre du classement.
    fn order(s: &SearchOut) -> Vec<usize> {
        s.ranked.iter().map(|c| c.params.strip_prefix("k ").unwrap().parse().unwrap()).collect()
    }

    #[test]
    fn ranking_follows_the_direction_of_the_metric() {
        let means = [Some(0.5), Some(0.2), Some(0.9)];
        for scoring in [Scoring::Mae, Scoring::Rmse, Scoring::Mse] {
            assert_eq!(order(&ranked(scoring, &means)), vec![1, 0, 2], "{scoring:?}");
        }
        for scoring in [Scoring::R2, Scoring::Accuracy, Scoring::Precision, Scoring::Recall, Scoring::F1] {
            assert_eq!(order(&ranked(scoring, &means)), vec![2, 0, 1], "{scoring:?}");
        }
    }

    #[test]
    fn ranking_puts_failed_and_nan_candidates_last_with_a_single_best() {
        let means = [None, Some(f32::NAN), Some(0.4), Some(0.1), None, Some(0.4), Some(f32::INFINITY), Some(0.1)];
        for (scoring, expected) in [(Scoring::Mae, [3, 7, 2, 5, 6]), (Scoring::R2, [6, 2, 5, 3, 7])] {
            let s = ranked(scoring, &means);
            let order = order(&s);
            // à égalité, l'ordre de la grille ; puis les échecs, dans l'ordre de la grille
            assert_eq!(order[..5], expected, "{scoring:?}");
            assert_eq!(order[5..], [0, 1, 4], "{scoring:?}");
            assert_eq!(order[0], s.report.best_index);
            let best: Vec<bool> = s.ranked.iter().map(|c| c.best).collect();
            assert_eq!(best, [true, false, false, false, false, false, false, false]);
            assert!(s.ranked[5..].iter().all(|c| c.score.is_none() && c.error.is_some()));
            assert!(s.ranked[6].error.as_deref().unwrap().contains("indéfini"));
        }
    }

    #[test]
    fn ranking_keeps_the_grid_order_when_everything_is_tied() {
        for scoring in [Scoring::Mae, Scoring::Accuracy] {
            assert_eq!(order(&ranked(scoring, &[Some(0.5); 4])), vec![0, 1, 2, 3]);
        }
    }

    #[test]
    fn every_error_metric_retains_the_candidate_of_the_engine() {
        for (choice, scoring) in [(ScoreChoice::Mae, Scoring::Mae), (ScoreChoice::Rmse, Scoring::Rmse), (ScoreChoice::Mse, Scoring::Mse)] {
            let (mut g, gs, eval) = search_demo(csv(&format!("forge_studio_search_{scoring:?}.csv")), SearchModel::Ridge);
            let p = &mut g.node_mut(gs).unwrap().params;
            p.scoring = choice;
            p.grid_lr = vec![0.001, 0.05, 0.01];
            p.grid_epochs = vec![200];
            p.grid_alpha = vec![0.0];
            let r = run_sync(g).unwrap();
            let sr = r.search(gs).unwrap();
            assert_eq!(sr.report.scoring, scoring);
            assert_eq!(sr.report.best_index, 1);
            let scores: Vec<f32> = sr.ranked.iter().map(|c| c.score.unwrap().0).collect();
            assert!(scores.windows(2).all(|w| w[0] <= w[1]), "{scores:?}");
            assert_eq!(scores[0], sr.report.best_score);
            assert!(sr.ranked[0].best && sr.ranked[0].params.contains("lr 0,05"), "{:?}", sr.ranked[0]);
            assert!(r.eval(eval).is_some());
        }
    }

    // ---------- pause, arrêt, annulation ----------

    /// Exécute le graphe dans un thread et appelle `react` à chaque événement.
    /// Renvoie le dernier (Done, Failed ou Cancelled) ; échoue si rien n'arrive à temps.
    fn drive(graph: Graph, controls: Arc<Controls>, mut react: impl FnMut(&RunEvent, &Controls)) -> RunEvent {
        let (tx, mut rx) = mpsc::unbounded();
        let worker = std::thread::spawn({
            let controls = controls.clone();
            move || run(graph, controls, tx)
        });
        let deadline = Instant::now() + Duration::from_secs(120);
        let last = loop {
            assert!(Instant::now() < deadline, "exécution bloquée");
            match rx.try_recv() {
                Ok(ev) => {
                    react(&ev, &controls);
                    if matches!(ev, RunEvent::Done(_) | RunEvent::Failed(_) | RunEvent::Cancelled) {
                        break ev;
                    }
                }
                Err(_) => std::thread::sleep(Duration::from_millis(1)),
            }
        };
        worker.join().unwrap();
        last
    }

    /// Comme `drive`, mais `react` est appelé sur le thread du moteur, avant qu'il
    /// relise les commandes : l'ordre ne dépend pas de la vitesse de la machine.
    /// (Une pause y bloquerait le moteur : pour cela, `drive`.)
    fn drive_sync(graph: Graph, react: impl Fn(&RunEvent, &Controls)) -> Result<RunResult, String> {
        let controls = Controls::default();
        run_with(&graph, &controls, &|ev| react(&ev, &controls))
    }

    fn done(ev: RunEvent) -> Arc<RunResult> {
        match ev {
            RunEvent::Done(r) => r,
            other => panic!("résultat attendu : {other:?}"),
        }
    }

    /// Une recherche longue (60 réglages x 3 plis) : un arrêt demandé au début
    /// arrive toujours avant la fin.
    fn long_search(name: &str) -> (Graph, usize, usize) {
        let (mut g, gs, eval) = search_demo(csv(name), SearchModel::Ridge);
        let p = &mut g.node_mut(gs).unwrap().params;
        p.grid_lr = (1..=60).map(|i| i as f32 / 1000.0).collect();
        p.grid_epochs = vec![2_000];
        p.grid_alpha = vec![0.0];
        (g, gs, eval)
    }

    /// Un seul réglage, 2 plis, un ré-entraînement long.
    fn long_refit(name: &str) -> (Graph, usize, usize) {
        let (mut g, gs, eval) = search_demo(csv(name), SearchModel::Ridge);
        let p = &mut g.node_mut(gs).unwrap().params;
        p.grid_lr = vec![0.01];
        p.grid_epochs = vec![200_000];
        p.grid_alpha = vec![0.0];
        p.n_splits = 2;
        (g, gs, eval)
    }

    #[test]
    fn stop_during_the_search_still_evaluates_the_fully_retrained_best() {
        let (g, gs, eval) = long_search("forge_studio_search_stop_eval.csv");
        let r = drive_sync(g, |ev, c| {
            if let RunEvent::Progress { done: 3, .. } = ev {
                c.request_stop();
            }
        })
        .unwrap();
        let sr = r.search(gs).unwrap();
        assert!(sr.report.stopped_early);
        assert_eq!(sr.report.n_candidates, 60);
        // 3 plis par réglage : seul le premier est complet
        assert_eq!(sr.report.candidates.len(), 1);
        assert_eq!(sr.ranked.len(), sr.report.candidates.len());
        // l'arrêt a mis fin à la recherche, pas au ré-entraînement
        assert_eq!(sr.model.epochs, 2_000);
        assert_eq!(sr.model.stop, StopReason::MaxEpochs);
        assert_eq!(r.eval(eval).unwrap().model, gs);
    }

    #[test]
    fn stop_while_the_refit_is_paused_is_a_manual_stop_and_still_evaluates() {
        let (g, gs, eval) = long_refit("forge_studio_search_stop_refit.csv");
        let r = done(drive(g, Arc::default(), |ev, c| {
            if matches!(ev, RunEvent::Progress { done, total, .. } if done == total) {
                c.set_paused(true);
                // laisse le ré-entraînement entrer en pause
                std::thread::sleep(Duration::from_millis(60));
                c.request_stop();
            }
        }));
        let sr = r.search(gs).unwrap();
        assert_eq!(sr.model.stop, StopReason::Manual);
        assert!((1..200_000).contains(&sr.model.epochs), "{}", sr.model.epochs);
        // la recherche, elle, est allée au bout
        assert!(!sr.report.stopped_early);
        assert_eq!(sr.report.candidates.len(), 1);
        assert!(r.eval(eval).is_some());
    }

    #[test]
    fn cancel_during_the_search_cancels_the_run() {
        for paused in [false, true] {
            let (g, _, _) = long_search(&format!("forge_studio_search_cancel_{paused}.csv"));
            let controls = Arc::new(Controls::default());
            controls.set_paused(paused);
            // en pause, la recherche reste sur l'annonce du 1er pli : on annule là
            let at = if paused { 0 } else { 4 };
            let last = drive(g, controls, |ev, c| {
                if matches!(ev, RunEvent::Progress { done, .. } if *done == at) {
                    c.cancel.store(true, Ordering::Relaxed);
                }
            });
            assert!(matches!(last, RunEvent::Cancelled), "pause {paused} : {last:?}");
        }
    }

    #[test]
    fn cancel_during_the_refit_cancels_the_run() {
        let (g, _, _) = long_refit("forge_studio_search_cancel_refit.csv");
        let last = drive(g, Arc::default(), |ev, c| {
            if matches!(ev, RunEvent::Progress { done, total, .. } if done == total) {
                c.cancel.store(true, Ordering::Relaxed);
            }
        });
        assert!(matches!(last, RunEvent::Cancelled), "{last:?}");
    }

    #[test]
    fn stop_before_any_candidate_is_complete_is_explained_in_french() {
        // en pause dès le départ : l'arrêt arrive à coup sûr avant le 1er entraînement
        let (g, _, _) = long_search("forge_studio_search_stop_first.csv");
        let controls = Arc::new(Controls::default());
        controls.set_paused(true);
        let last = drive(g, controls, |ev, c| {
            if let RunEvent::Progress { done: 0, .. } = ev {
                c.request_stop();
            }
        });
        let RunEvent::Failed(e) = last else { panic!("échec attendu : {last:?}") };
        assert!(e.contains("Recherche arrêtée avant qu'une seule combinaison ait été évaluée"), "{e}");
    }

    #[test]
    fn pause_then_resume_gives_the_same_search_as_without_a_pause() {
        let (g, gs, eval) = search_demo(csv("forge_studio_search_resume.csv"), SearchModel::Ridge);
        let plain = run_sync(g.clone()).unwrap();

        let controls = Arc::new(Controls::default());
        controls.set_paused(true);
        let mut resumed = false;
        let r = done(drive(g, controls, |ev, c| {
            if let RunEvent::Progress { done, .. } = ev {
                // rien n'avance pendant la pause
                assert!(resumed || *done == 0, "done = {done} pendant la pause");
                c.set_paused(false);
                resumed = true;
            }
        }));
        assert!(resumed);
        let sr = r.search(gs).unwrap();
        assert_eq!(sr.report, plain.search(gs).unwrap().report);
        assert_eq!(sr.model.weights, plain.model(gs).unwrap().weights);
        assert_eq!(r.eval(eval).unwrap().metrics, plain.eval(eval).unwrap().metrics);
    }

    #[test]
    fn stop_during_the_last_fold_does_not_cut_the_refit() {
        // demandé pendant la recherche, l'arrêt doit laisser le meilleur se ré-entraîner en entier
        let (g, gs, _) = long_refit("forge_studio_search_stop_last_fold.csv");
        let r = drive_sync(g, |ev, c| {
            if matches!(ev, RunEvent::Progress { done, total, .. } if done == total) {
                // le moteur n'a pas relu les commandes depuis le début du dernier pli
                c.request_stop();
            }
        })
        .unwrap();
        let m = r.model(gs).unwrap();
        assert_eq!(m.epochs, m.max_epochs, "{:?}", m.stop);
    }

    #[test]
    fn stopping_a_model_leaves_the_next_one_alone() {
        // deux modèles dans le même plan ; « Arrêter » pendant le premier
        let mut g = demo("forge_studio_stop_next_model.csv");
        let first = g.first(BlockType::is_model).unwrap();
        let p = &mut g.node_mut(first).unwrap().params;
        (p.lr, p.epochs, p.early_stop) = (0.001, 50_000_000, false);
        let (x, y) = (g.input_link(first, X).unwrap().clone(), g.input_link(first, Y).unwrap().clone());
        let second = g.add(BlockType::RidgeRegression, iced::Point::ORIGIN);
        let p = &mut g.node_mut(second).unwrap().params;
        (p.lr, p.epochs, p.early_stop) = (0.01, 300, false);
        g.connect(x.from, x.from_port, second, X).unwrap();
        g.connect(y.from, y.from_port, second, Y).unwrap();

        let stopped = std::cell::Cell::new(false);
        let r = drive_sync(g, |ev, c| match ev {
            RunEvent::Losses { node, .. } if *node == first => {
                c.request_stop();
                stopped.set(true);
            }
            RunEvent::Started(node) if *node == second => assert!(stopped.get(), "le second modèle est passé en premier"),
            _ => {}
        })
        .unwrap();
        assert_eq!(r.model(first).unwrap().stop, StopReason::Manual);
        let m = r.model(second).unwrap();
        assert_eq!((m.epochs, m.stop), (300, StopReason::MaxEpochs));
    }

    #[test]
    fn a_refit_stopped_by_hand_is_reported() {
        let (mut g, gs, _) = search_demo(csv("forge_studio_search_refit_cut.csv"), SearchModel::Ridge);
        g.node_mut(gs).unwrap().params.grid_epochs = vec![300];
        let mut sr = run_sync(g).unwrap().search(gs).unwrap().clone();
        assert_eq!(sr.refit_cut(), None);
        (sr.model.stop, sr.model.epochs) = (StopReason::Manual, 12);
        assert_eq!(sr.refit_cut().unwrap(), "Son ré-entraînement a été arrêté à la main après 12 epochs sur 300.");
    }

    #[test]
    fn scores_stay_short_when_they_are_huge() {
        assert_eq!(score_pm(Scoring::Mse, 2_512_345_600.0, 210_000_128.0), "2,51e9 ± 2,10e8");
        assert_eq!(score_text(Scoring::R2, 0.8625), "86,2 %");
    }

    // ---------- même résultat que le bloc modèle ----------

    #[test]
    fn a_single_candidate_search_matches_the_plain_model_block() {
        for model in SearchModel::ALL {
            let name = format!("forge_studio_search_parity_{}.csv", model.short());
            let path = if model.is_classifier() { binary_csv(&name) } else { csv(&name) };
            let (mut g, id, eval) = search_demo(path, model);
            let p = &mut g.node_mut(id).unwrap().params;
            p.grid_lr = vec![0.05];
            p.grid_epochs = vec![400];
            p.grid_alpha = vec![0.1];
            p.grid_k = vec![3];
            (p.grid_depth, p.grid_split) = (vec![p.max_depth], vec![p.min_split]);
            (p.lr, p.epochs, p.alpha, p.k, p.early_stop) = (0.05, 400, 0.1, 3, false);
            let mut plain = g.clone();
            plain.node_mut(id).unwrap().kind = model.kind();

            let (s, n) = (run_sync(g).unwrap(), run_sync(plain).unwrap());
            assert_eq!(s.search(id).unwrap().report.n_candidates, 1);
            assert!(n.search(id).is_none());
            let (a, b) = (s.model(id).unwrap(), n.model(id).unwrap());
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.weights, b.weights, "{model:?}");
            assert_eq!(a.bias, b.bias, "{model:?}");
            assert_eq!(a.losses, b.losses, "{model:?}");
            assert_eq!((a.epochs, a.max_epochs, a.stop), (b.epochs, b.max_epochs, b.stop), "{model:?}");
            assert_eq!(a.train_score, b.train_score, "{model:?}");
            assert_eq!(a.scaling, b.scaling, "{model:?}");
            assert_eq!(a.neighbors.as_ref().map(|n| n.k()), b.neighbors.as_ref().map(|n| n.k()));
            let (ea, eb) = (s.eval(eval).unwrap(), n.eval(eval).unwrap());
            assert_eq!(ea.metrics, eb.metrics, "{model:?}");
            assert_eq!(ea.y_pred, eb.y_pred, "{model:?}");
            assert_eq!(ea.k_curve.is_some(), eb.k_curve.is_some());
        }
    }

    // ---------- échecs partiels, mesures, cibles ----------

    #[test]
    fn diverging_candidates_are_ranked_last_with_a_french_reason() {
        let (mut g, gs, eval) = search_demo(csv("forge_studio_search_partial.csv"), SearchModel::Ridge);
        let p = &mut g.node_mut(gs).unwrap().params;
        p.grid_lr = vec![1000.0, 0.05];
        p.grid_epochs = vec![500];
        p.grid_alpha = vec![0.0, 0.1];
        let r = run_sync(g).unwrap();
        let sr = r.search(gs).unwrap();
        assert_eq!(sr.ranked.len(), 4);
        assert!(sr.ranked[..2].iter().all(|c| c.score.is_some() && c.error.is_none()));
        for c in &sr.ranked[2..] {
            assert!(c.params.starts_with("lr 1000 "), "{}", c.params);
            assert!(c.score.is_none() && !c.best);
            assert!(c.error.as_deref().unwrap().contains("a divergé"), "{:?}", c.error);
        }
        assert!(r.eval(eval).unwrap().metrics.score() > 0.9);
    }

    #[test]
    fn only_diverging_candidates_fail_with_a_french_message() {
        let (mut g, gs, _) = search_demo(csv("forge_studio_search_all_diverge.csv"), SearchModel::Ridge);
        g.node_mut(gs).unwrap().params.grid_lr = vec![1000.0, 2000.0];
        let e = run_sync(g).unwrap_err();
        assert!(e.contains("a divergé pour toutes les combinaisons"), "{e}");
    }

    #[test]
    fn stop_after_a_failure_does_not_claim_that_everything_diverged() {
        // le 1er réglage diverge, le 2e (valable) est interrompu avant la fin de ses plis
        let (mut g, gs, _) = search_demo(csv("forge_studio_search_stop_after_fail.csv"), SearchModel::Ridge);
        let p = &mut g.node_mut(gs).unwrap().params;
        p.grid_lr = vec![1000.0, 0.01];
        p.grid_epochs = vec![500];
        p.grid_alpha = vec![0.0];
        let e = drive_sync(g, |ev, c| {
            if let RunEvent::Progress { done: 3, .. } = ev {
                c.request_stop();
            }
        })
        .unwrap_err();
        assert!(!e.contains("toutes les combinaisons"), "{e}");
        assert!(e.contains("Recherche arrêtée"), "{e}");
    }

    #[test]
    fn classification_metrics_drive_the_search() {
        for (choice, scoring) in [
            (ScoreChoice::Auto, Scoring::Accuracy),
            (ScoreChoice::Precision, Scoring::Precision),
            (ScoreChoice::Recall, Scoring::Recall),
            (ScoreChoice::F1, Scoring::F1),
        ] {
            for model in [SearchModel::Knn, SearchModel::Logistic] {
                let path = binary_csv(&format!("forge_studio_search_{}_{scoring:?}.csv", model.short()));
                let (mut g, gs, eval) = search_demo(path, model);
                g.node_mut(gs).unwrap().params.scoring = choice;
                let r = run_sync(g).unwrap();
                let sr = r.search(gs).unwrap();
                assert_eq!(sr.report.scoring, scoring);
                let max = sr.ranked.iter().filter_map(|c| c.score).map(|s| s.0).fold(f32::MIN, f32::max);
                assert_eq!(sr.ranked[0].score.unwrap().0, max, "{model:?} {scoring:?}");
                assert_eq!(sr.report.best_score, max);
                assert!((0.0..=1.0).contains(&max));
                assert!(matches!(r.eval(eval).unwrap().metrics, Metrics::Classification { .. }));
            }
        }
    }

    #[test]
    fn too_many_folds_for_the_rarest_class_is_explained_in_french() {
        // 5 oui sur 60 lignes, 10 plis
        let mut s = String::from("a,b,y\n");
        for i in 0..60 {
            s.push_str(&format!("{i},{},{}\n", i % 7, u8::from(i % 12 == 0)));
        }
        let path = std::env::temp_dir().join("forge_studio_search_rare.csv");
        std::fs::write(&path, s).unwrap();
        let (mut g, gs, _) = search_demo(path.to_string_lossy().to_string(), SearchModel::Knn);
        g.node_mut(gs).unwrap().params.n_splits = 10;
        let e = run_sync(g).unwrap_err();
        assert!(e.contains("Trop de plis (10)") && e.contains("classe la plus rare"), "{e}");
    }

    #[test]
    fn a_score_of_the_other_task_is_explained_in_french() {
        // réglage impossible dans l'interface, possible dans un projet modifié à la main
        let (mut g, gs, _) = search_demo(csv("forge_studio_search_bad_score.csv"), SearchModel::Ridge);
        g.node_mut(gs).unwrap().params.scoring = ScoreChoice::F1;
        let e = run_sync(g).unwrap_err();
        assert!(e.contains("La mesure choisie ne correspond pas au modèle"), "{e}");
    }

    // ---------- validation croisée ----------

    /// CSV -> cible -> normaliser -> « Validation croisée » : ni « Séparer », ni modèle, ni « Évaluer ».
    fn validation_demo(path: String, model: SearchModel) -> (Graph, usize) {
        let mut g = Graph::default();
        let mut add = |kind| g.add(kind, iced::Point::ORIGIN);
        let (load, select, norm) = (add(BlockType::LoadCsv), add(BlockType::SelectTarget), add(BlockType::Normalisation));
        let cv = add(BlockType::CrossValidate);
        g.node_mut(load).unwrap().params.path = path;
        g.node_mut(select).unwrap().params.target = "y".into();
        let p = &mut g.node_mut(cv).unwrap().params;
        (p.search_model, p.lr, p.epochs, p.alpha, p.k, p.n_splits) = (model, 0.05, 400, 0.1, 3, 5);
        g.connect(load, DATASET, select, DATASET).unwrap();
        g.connect(select, X, norm, X).unwrap();
        g.connect(norm, X, cv, X).unwrap();
        g.connect(select, Y, cv, Y).unwrap();
        (g, cv)
    }

    /// 60 lignes, dont 10 oui.
    fn rare_csv(name: &str) -> String {
        let mut s = String::from("a,b,y\n");
        for i in 0..60 {
            s.push_str(&format!("{i},{},{}\n", i % 7, u8::from(i >= 50)));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    #[test]
    fn cross_validation_alone_runs_for_every_model() {
        for model in SearchModel::ALL {
            let name = format!("forge_studio_cv_{}.csv", model.short());
            let path = if model.is_classifier() { binary_csv(&name) } else { csv(&name) };
            let (g, cv) = validation_demo(path, model);
            let n = if model.is_classifier() { 60 } else { 40 };
            let r = run_sync(g).unwrap();
            assert!(r.model(cv).is_none() && r.eval(cv).is_none());
            let v = r.validation(cv).unwrap();
            assert_eq!(v.model, model.kind());
            assert_eq!(v.features, ["a", "b"]);
            assert_eq!(v.report.folds.len(), 5);
            assert!(v.report.folds.iter().all(|f| f.n_train + f.n_test == n), "{model:?}");
            assert_eq!(v.report.folds.iter().all(|f| f.positive_share.is_some()), model.is_classifier());
            assert!(v.report.mean > 0.8, "{model:?} : {}", v.report.mean);
            assert_eq!(v.cut(), None);
        }
    }

    #[test]
    fn cross_validation_scores_like_a_search_with_the_same_single_setting() {
        let (mut g, id) = validation_demo(binary_csv("forge_studio_cv_parity.csv"), SearchModel::Knn);
        for split in [SplitChoice::Auto, SplitChoice::KFold] {
            g.node_mut(id).unwrap().kind = BlockType::CrossValidate;
            g.node_mut(id).unwrap().params.split = split;
            let v = run_sync(g.clone()).unwrap().validation(id).unwrap().report.clone();
            let n = g.node_mut(id).unwrap();
            n.kind = BlockType::GridSearch;
            n.params.grid_k = vec![3];
            let s = run_sync(g.clone()).unwrap().search(id).unwrap().report.clone();
            assert_eq!(v.split, s.split);
            let cv = s.candidates[0].report.as_ref().unwrap();
            assert_eq!(v.folds.iter().map(|f| f.score).collect::<Vec<_>>(), cv.fold_scores, "{split:?}");
            assert_eq!((v.mean, v.std), (cv.mean, cv.std));
        }
    }

    /// Deux colonnes avec des cases vides ; les dernières lignes sont très différentes.
    fn gaps_csv(name: &str) -> String {
        let mut s = String::from("a,b,y\n");
        for i in 0..40 {
            let a = if i % 9 == 4 { String::new() } else { ((i * 7) % 11).to_string() };
            let b = if i % 7 == 2 { String::new() } else { (((i * i * 3) % 17) * if i % 10 == 9 { 30 } else { 1 }).to_string() };
            s.push_str(&format!("{a},{b},{}\n", u8::from((i * 7) % 11 + (i * 5) % 4 > 6)));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    /// CSV -> cible -> compléter -> normaliser -> « Séparer » -> bloc à plis.
    fn prepared_demo(path: String, kind: BlockType) -> (Graph, usize) {
        let mut g = Graph::default();
        let mut add = |kind| g.add(kind, iced::Point::ORIGIN);
        let (load, select, fill, norm) =
            (add(BlockType::LoadCsv), add(BlockType::SelectTarget), add(BlockType::Impute), add(BlockType::Normalisation));
        let (split, folds) = (add(BlockType::TrainTestSplit), add(kind));
        g.node_mut(load).unwrap().params.path = path;
        g.node_mut(select).unwrap().params.target = "y".into();
        g.node_mut(fill).unwrap().params.fill = crate::graph::Fill::Median;
        let p = &mut g.node_mut(folds).unwrap().params;
        (p.search_model, p.k, p.grid_k, p.n_splits) = (SearchModel::Knn, 3, vec![3], 4);
        for (from, out, to, input) in [
            (load, DATASET, select, DATASET),
            (select, X, fill, X),
            (fill, X, norm, X),
            (norm, X, split, X),
            (select, Y, split, Y),
            (split, "x_train", folds, X),
            (split, Y_TRAIN, folds, Y),
        ] {
            g.connect(from, out, to, input).unwrap();
        }
        (g, folds)
    }

    #[test]
    fn folds_relearn_the_preparation_made_before_the_split() {
        use ml::{
            classification::knn::KNearestNeighbors,
            model_selection::cross_validation::cross_validate,
            preprocessing::{imputer::ImputerStrategy, prepared::Prepared},
            utils::split::train_test_split,
        };
        let path = gaps_csv("forge_studio_cv_prep.csv");
        let data = load_csv(&path).unwrap();
        let x: Vec<Vec<f32>> = data.rows().iter().map(|r| r[..2].to_vec()).collect();
        let y: Vec<f32> = data.rows().iter().map(|r| r[2]).collect();

        let (g, cv) = prepared_demo(path.clone(), BlockType::CrossValidate);
        let p = &g.node(cv).unwrap().params;
        let split_cv = p.split.engine().cv(p.n_splits, crate::graph::SEARCH_SEED);
        let steps = [PrepStep::Impute(ImputerStrategy::Median), PrepStep::Scale];
        let (x_train, _, y_train, _) = train_test_split(&x, &y, 0.2, Some(42)).unwrap();
        let expected = cross_validate(
            || Ok(Box::new(Prepared::new(&steps, Box::new(KNearestNeighbors::new(3))))),
            &x_train,
            &y_train,
            &split_cv,
            None,
        )
        .unwrap();

        let (tx, mut rx) = mpsc::unbounded();
        let r = run_inner(&g, &Controls::default(), &tx).unwrap();
        let v = r.validation(cv).unwrap();
        assert_eq!(v.report.folds.iter().map(|f| f.score).collect::<Vec<_>>(), expected.fold_scores);
        assert_eq!(v.features, ["a", "b"]);
        // le « Séparer » rejoué reste invisible : un démarrage par bloc affiché
        let mut started = 0;
        while let Ok(ev) = rx.try_recv() {
            started += usize::from(matches!(ev, RunEvent::Started(_)));
        }
        assert_eq!(started, g.nodes.len());

        let (g, gs) = prepared_demo(path, BlockType::GridSearch);
        let r = run_sync(g).unwrap();
        assert_eq!(r.search(gs).unwrap().report.candidates[0].report.as_ref().unwrap().fold_scores, expected.fold_scores);
    }

    #[test]
    fn fold_prep_follows_the_preparation_blocks() {
        let (mut g, cv) = prepared_demo(String::new(), BlockType::CrossValidate);
        let id = |g: &Graph, k| g.first(|b| b == k).unwrap();
        let (select, fill, norm) = (id(&g, BlockType::SelectTarget), id(&g, BlockType::Impute), id(&g, BlockType::Normalisation));
        let split = id(&g, BlockType::TrainTestSplit);
        assert_eq!(
            g.fold_prep(cv),
            Some(FoldPrep { steps: vec![fill, norm], splits: vec![(split, "x_train")], source: (select, X) })
        );
        // rien à recalculer : « Séparer » relié directement à la cible
        g.remove(norm);
        g.remove(fill);
        g.connect(select, X, split, X).unwrap();
        assert_eq!(g.fold_prep(cv), None);
    }

    #[test]
    fn the_split_choice_reaches_the_engine() {
        let (mut g, cv) = validation_demo(rare_csv("forge_studio_cv_split.csv"), SearchModel::Knn);
        let mut shares = |split| {
            g.node_mut(cv).unwrap().params.split = split;
            let r = run_sync(g.clone()).unwrap().validation(cv).unwrap().report.clone();
            (r.split, r.folds.iter().map(|f| f.positive_share.unwrap()).collect::<Vec<_>>())
        };
        let (kind, stratified) = shares(SplitChoice::Auto);
        assert_eq!(kind, SplitKind::Stratified);
        assert!(stratified.iter().all(|s| (s - 1.0 / 6.0).abs() < 1e-6), "{stratified:?}");
        let (kind, kfold) = shares(SplitChoice::KFold);
        assert_eq!(kind, SplitKind::KFold);
        assert_ne!(kfold, stratified);
    }

    #[test]
    fn stopping_a_cross_validation_keeps_the_finished_folds() {
        for (at, kept) in [(0, None), (1, None), (2, Some(2)), (4, Some(4))] {
            let (g, cv) = validation_demo(csv("forge_studio_cv_stop.csv"), SearchModel::Ridge);
            let r = drive_sync(g, |ev, c| {
                if matches!(ev, RunEvent::Progress { done, .. } if *done == at) {
                    c.request_stop();
                }
            });
            match (kept, r) {
                (Some(n), Ok(r)) => {
                    let v = r.validation(cv).unwrap();
                    assert!(v.report.stopped_early);
                    assert_eq!(v.report.folds.len(), n);
                    assert!(v.cut().unwrap().contains(&format!("{n} plis sur 5")));
                }
                (None, Err(e)) => assert!(e.starts_with("Validation croisée arrêtée trop tôt"), "{e}"),
                (_, r) => panic!("arrêt à {at} : {r:?}"),
            }
        }
    }

    #[test]
    fn stopping_a_cross_validation_leaves_the_next_model_alone_and_the_reverse() {
        // un modèle et une validation croisée branchés sur les mêmes lignes
        let mut g = demo("forge_studio_cv_next.csv");
        let model = g.first(BlockType::is_model).unwrap();
        g.node_mut(model).unwrap().params.epochs = 300;
        g.node_mut(model).unwrap().params.early_stop = false;
        let (x, y) = (g.input_link(model, X).unwrap().clone(), g.input_link(model, Y).unwrap().clone());
        let cv = g.add(BlockType::CrossValidate, iced::Point::ORIGIN);
        g.connect(x.from, x.from_port, cv, X).unwrap();
        g.connect(y.from, y.from_port, cv, Y).unwrap();
        g.node_mut(cv).unwrap().params.epochs = 100;

        // « Arrêter » pendant le dernier pli (reçu trop tard pour lui) puis à la fin de chaque bloc
        let r = drive_sync(g, |ev, c| {
            if matches!(ev, RunEvent::Progress { done: 4, .. }) {
                c.stop.store(false, Ordering::Relaxed);
            }
            if matches!(ev, RunEvent::Finished(_)) {
                c.request_stop();
            }
        })
        .unwrap();
        let m = r.model(model).unwrap();
        assert_eq!((m.epochs, m.stop), (300, StopReason::MaxEpochs));
        let v = r.validation(cv).unwrap();
        assert!(!v.report.stopped_early);
        assert_eq!(v.report.folds.len(), 5);
        assert!(g_has_eval(&r));
    }

    fn g_has_eval(r: &RunResult) -> bool {
        r.nodes.values().any(|o| matches!(o, NodeOutput::Eval(_)))
    }

    #[test]
    fn cancelling_a_cross_validation_cancels_the_run() {
        let (g, _) = validation_demo(csv("forge_studio_cv_cancel.csv"), SearchModel::Ridge);
        let controls = Arc::new(Controls::default());
        // en pause : le moteur attend sur l'annonce du 1er pli
        controls.set_paused(true);
        let last = drive(g, controls, |ev, c| {
            if matches!(ev, RunEvent::Progress { done: 0, .. }) {
                c.cancel.store(true, Ordering::Relaxed);
            }
        });
        assert!(matches!(last, RunEvent::Cancelled), "{last:?}");
    }

    #[test]
    fn cross_validation_errors_are_explained_in_french() {
        let fail = |path: String, model, change: fn(&mut Params)| {
            let (mut g, cv) = validation_demo(path, model);
            change(&mut g.node_mut(cv).unwrap().params);
            let e = run_sync(g).unwrap_err();
            assert!(e.starts_with("« Validation croisée » : "), "{e}");
            e
        };
        let line = || csv("forge_studio_cv_err_line.csv");
        let rare = || rare_csv("forge_studio_cv_err_rare.csv");

        let e = fail(rare(), SearchModel::Knn, |p| (p.n_splits, p.split) = (11, SplitChoice::Stratified));
        assert!(e.contains("Trop de plis (11)") && e.contains("classe la plus rare"), "{e}");
        let e = fail(line(), SearchModel::Ridge, |p| p.n_splits = 1000);
        assert!(e.contains("Nombre de plis invalide (1000)"), "{e}");
        // une seule ligne par pli : R² indéfini
        let e = fail(line(), SearchModel::Ridge, |p| p.n_splits = 40);
        assert!(e.contains("R² est indéfini"), "{e}");
        let e = fail(line(), SearchModel::Ridge, |p| p.lr = 1000.0);
        assert!(e.contains("a divergé sur un pli"), "{e}");
        let e = fail(line(), SearchModel::Ridge, |p| p.scoring = ScoreChoice::F1);
        assert!(e.contains("La mesure choisie ne correspond pas au modèle"), "{e}");
        let e = fail(line(), SearchModel::Ridge, |p| p.split = SplitChoice::Stratified);
        assert!(e.contains("Le découpage stratifié ne vaut que pour une catégorie"), "{e}");
        let e = fail(rare(), SearchModel::Knn, |p| p.k = 55);
        assert!(e.contains("55 voisins"), "{e}");
    }

    // ---------- k-moyennes ----------

    /// Trois paquets de lignes bien séparés, une espèce en texte et un lot en nombre.
    fn flowers_csv(name: &str) -> String {
        let mut s = String::from("longueur,largeur,lot,espece\n");
        for i in 0..60 {
            let (cx, cy, name) = [(1.0, 1.0, "lys"), (6.0, 2.0, "rose"), (3.0, 8.0, "tulipe")][i % 3];
            let jitter = (i as f32 * 0.37).sin() * 0.4;
            s.push_str(&format!("{},{},{},{name}\n", cx + jitter, cy - jitter, i % 2));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    /// Charger → Choisir les colonnes (étiquette `label`) → Normaliser → K-moyennes → Bilan.
    fn kmeans_graph(path: String, label: &str, k: usize) -> (Graph, usize, usize) {
        use ml::pipelines::block::CLUSTERER;
        let mut g = Graph::default();
        let load = g.add(BlockType::LoadCsv, iced::Point::ORIGIN);
        let select = g.add(BlockType::SelectFeatures, iced::Point::ORIGIN);
        let norm = g.add(BlockType::Normalisation, iced::Point::ORIGIN);
        let kmeans = g.add(BlockType::KMeans, iced::Point::ORIGIN);
        let report = g.add(BlockType::ClusterReport, iced::Point::ORIGIN);
        g.node_mut(load).unwrap().params.path = path;
        g.node_mut(select).unwrap().params.target = label.into();
        g.node_mut(kmeans).unwrap().params.k = k;
        for (a, ap, b, bp) in [
            (load, DATASET, select, DATASET),
            (select, X, norm, X),
            (norm, X, kmeans, X),
            (kmeans, CLUSTERER, report, CLUSTERER),
            (norm, X, report, X),
        ] {
            g.connect(a, ap, b, bp).unwrap();
        }
        (g, kmeans, report)
    }

    #[test]
    fn kmeans_gives_groups_a_curve_a_label_table_and_a_version_3_file() {
        let (g, kmeans, report) = kmeans_graph(flowers_csv("forge_studio_kmeans.csv"), "espece", 3);
        let curve_events = Mutex::new(Vec::new());
        let r = run_with(&g, &Controls::default(), &|e| {
            if let RunEvent::Curve { node, done, total } = e {
                curve_events.lock().unwrap().push((node, done, total));
            }
        })
        .unwrap();
        let c = r.clusters(kmeans).unwrap();
        // l'étiquette texte n'entre pas dans le calcul : les deux colonnes et le lot
        assert_eq!(c.features, ["longueur", "largeur", "lot"]);
        assert_eq!((c.k(), c.x.len(), c.sizes.iter().sum::<usize>()), (3, 60, 60));
        assert!(c.scaling.is_some());
        // chaque groupe ne contient qu'une espèce
        let t = c.labels.as_ref().unwrap().as_ref().unwrap();
        assert_eq!((t.column.as_str(), t.names.clone()), ("espece", vec!["lys".to_string(), "rose".into(), "tulipe".into()]));
        for row in &t.counts {
            assert_eq!(row.iter().filter(|n| **n > 0).count(), 1, "{:?}", t.counts);
        }
        // la courbe : k = 2 à 10, mêmes réglages ; son point k = 3 est le modèle du bloc
        let curve = c.curve.as_ref().unwrap();
        assert_eq!(curve.iter().map(|p| p.k).collect::<Vec<_>>(), (2..=10).collect::<Vec<_>>());
        let three = curve.iter().find(|p| p.k == 3).unwrap();
        assert_eq!(three.inertia, c.inertia);
        assert_eq!(three.silhouette, c.silhouette);
        assert!(c.silhouette.unwrap() > curve[0].silhouette.unwrap(), "trois groupes valent mieux que deux");
        // progression : 9 k × 10 essais, puis 9 silhouettes, dans l'ordre
        let events = curve_events.into_inner().unwrap();
        assert_eq!(events, (0..99).map(|d| (kmeans, d, 99)).collect::<Vec<_>>());
        // le bilan relié dit la même chose
        match r.nodes.get(&report) {
            Some(NodeOutput::ClusterReport { model, inertia, silhouette, sizes }) => {
                assert_eq!((*model, *inertia, *silhouette, sizes), (kmeans, c.inertia, c.silhouette, &c.sizes));
            }
            other => panic!("{other:?}"),
        }
        // le fichier : version 3, relu comme un regroupement, qui reprend les lignes brutes
        let json = r.clusters_json(kmeans).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!((v["version"].as_u64(), v["model"]["type"].as_str()), (Some(3), Some("k_means")));
        assert_eq!(v["training"]["k"], 3);
        let file = ModelFile::from_json(&json).unwrap();
        assert!(file.target.is_none());
        let ml::model::persist::LoadedEstimator::Clusterer(model) = file.build_estimator().unwrap() else { panic!("un regroupement") };
        let prepared: Vec<Vec<f32>> = (0..60)
            .map(|i| {
                let (cx, cy) = [(1.0_f32, 1.0_f32), (6.0, 2.0), (3.0, 8.0)][i % 3];
                let jitter = (i as f32 * 0.37).sin() * 0.4;
                let record = HashMap::from([
                    ("longueur".to_string(), (cx + jitter).to_string()),
                    ("largeur".to_string(), (cy - jitter).to_string()),
                    ("lot".to_string(), (i % 2).to_string()),
                    ("espece".to_string(), "ignorée".to_string()),
                ]);
                file.row(&record).unwrap()
            })
            .collect();
        assert_eq!(model.predict(&prepared).unwrap(), c.clusters);
    }

    #[test]
    fn kmeans_labels_can_be_numbers_absent_or_unavailable_after_a_split() {
        // le lot (0 / 1) comme étiquette : des nombres, triés
        let (g, kmeans, _) = kmeans_graph(flowers_csv("forge_studio_kmeans_num.csv"), "lot", 3);
        let r = run_sync(g).unwrap();
        let c = r.clusters(kmeans).unwrap();
        assert_eq!(c.features, ["longueur", "largeur"]);
        let t = c.labels.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(t.names, ["0", "1"]);
        assert_eq!(t.counts.iter().flatten().sum::<usize>(), 60);
        // sans étiquette : pas de tableau ; l'étiquette texte reste hors des nombres
        let (g, kmeans, _) = kmeans_graph(flowers_csv("forge_studio_kmeans_none.csv"), "", 2);
        let r = run_sync(g).unwrap();
        assert!(r.clusters(kmeans).unwrap().labels.is_none());
        assert_eq!(r.clusters(kmeans).unwrap().features, ["longueur", "largeur", "lot"]);
        // une étiquette absente du fichier : refusée avant tout calcul
        let (g, ..) = kmeans_graph(flowers_csv("forge_studio_kmeans_missing.csv"), "couleur", 2);
        assert_eq!(run_sync(g).unwrap_err(), "Colonne étiquette « couleur » introuvable.");
        // après « Séparer », les lignes ne sont plus toutes là : le tableau le dit
        let (mut g, kmeans, _) = kmeans_graph(flowers_csv("forge_studio_kmeans_split.csv"), "espece", 3);
        let norm = g.first(|k| k == BlockType::Normalisation).unwrap();
        let select = g.first(|k| k == BlockType::SelectFeatures).unwrap();
        let split = g.add(BlockType::TrainTestSplit, iced::Point::ORIGIN);
        // une cible pour « Séparer » : la même colonne, choisie à côté
        let target = g.add(BlockType::SelectTarget, iced::Point::ORIGIN);
        let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
        g.node_mut(target).unwrap().params.target = "lot".into();
        g.connect(load, DATASET, target, DATASET).unwrap();
        g.connect(select, X, split, X).unwrap();
        g.connect(target, Y, split, Y).unwrap();
        g.connect(split, ml::pipelines::block::X_TRAIN, norm, X).unwrap();
        let r = run_sync(g).unwrap();
        let why = r.clusters(kmeans).unwrap().labels.as_ref().unwrap().as_ref().unwrap_err();
        assert!(why.contains("« Séparer » ne garde qu'une partie des lignes"), "{why}");
    }

    #[test]
    fn kmeans_stop_keeps_the_best_restart_and_the_curve_can_be_stopped_or_cancelled() {
        // « Arrêter » au 3e essai : le meilleur des deux premiers, et la courbe quand même
        let (g, kmeans, _) = kmeans_graph(flowers_csv("forge_studio_kmeans_stop.csv"), "espece", 3);
        let controls = Controls::default();
        let r = run_with(&g, &controls, &|e| {
            if let RunEvent::Progress { done: 2, .. } = e {
                controls.request_stop();
            }
        })
        .unwrap();
        let c = r.clusters(kmeans).unwrap();
        let mut two = KMeans::new(3).with_n_init(2).with_seed(42);
        two.fit(&c.x).unwrap();
        assert_eq!(c.inertia, two.inertia());
        assert!(c.curve.is_ok(), "l'arrêt visait l'entraînement, pas la courbe");

        // « Arrêter » pendant la courbe : le reste du résultat est gardé
        let controls = Controls::default();
        let r = run_with(&g, &controls, &|e| {
            if let RunEvent::Curve { done: 5, .. } = e {
                controls.request_stop();
            }
        })
        .unwrap();
        let why = r.clusters(kmeans).unwrap().curve.as_ref().unwrap_err();
        assert!(why.starts_with("Courbe arrêtée"), "{why}");
        assert_eq!(r.clusters(kmeans).unwrap().k(), 3);

        // « Annuler » pendant la courbe : tout le run est annulé
        let controls = Controls::default();
        let cancelled = run_with(&g, &controls, &|e| {
            if let RunEvent::Curve { done: 5, .. } = e {
                controls.cancel.store(true, Ordering::Relaxed);
            }
        });
        assert!(cancelled.is_err());
    }

    #[test]
    fn cancel_stops_running_kmeans_restarts_through_the_parallelism() {
        let (g, _, _) = kmeans_graph(flowers_csv("forge_studio_kmeans_cancel.csv"), "espece", 3);
        let controls = Arc::new(Controls::with_parallelism(Parallelism::new(4)));
        let (tx, mut rx) = mpsc::unbounded();
        let c = controls.clone();
        // l'annulation arrive dès le premier essai
        let watcher = std::thread::spawn(move || {
            while let Some(e) = iced::futures::executor::block_on(iced::futures::StreamExt::next(&mut rx)) {
                if matches!(e, RunEvent::Progress { .. }) {
                    c.cancel.store(true, Ordering::Relaxed);
                }
                if matches!(e, RunEvent::Done(_) | RunEvent::Failed(_) | RunEvent::Cancelled) {
                    return e;
                }
            }
            RunEvent::Failed("fin".into())
        });
        run(g, controls, tx);
        assert!(matches!(watcher.join().unwrap(), RunEvent::Cancelled));
    }

    #[test]
    fn a_penalized_logistic_regression_is_replayed_with_its_penalty() {
        use crate::graph::PenaltyChoice;
        for (choice, alpha, ratio) in [(PenaltyChoice::L1, 0.05, 0.5), (PenaltyChoice::L2, 0.2, 0.5), (PenaltyChoice::ElasticNet, 0.1, 0.3)] {
            let mut g = logistic_demo(&format!("forge_studio_logistic_penalty_{}.csv", choice.label().len()), false);
            let id = g.first(BlockType::is_model).unwrap();
            let p = &mut g.node_mut(id).unwrap().params;
            (p.penalty, p.alpha, p.l1_ratio, p.epochs) = (choice, alpha, ratio, 300);
            let r = run_sync(g).unwrap();
            let m = r.model(id).unwrap();
            assert_eq!(m.penalty, choice.engine(alpha, ratio));
            // les poids affichés sont ceux du modèle du moteur (enregistré dans le fichier)
            let v: serde_json::Value = serde_json::from_str(&r.model_json(&Graph::default(), id).unwrap()).unwrap();
            let saved: Vec<f32> = v["model"]["weights"].as_array().unwrap().iter().map(|w| w.as_f64().unwrap() as f32).collect();
            assert_eq!(m.weights, saved, "{choice:?}");
            assert!(settings_label(&Node { id, kind: BlockType::LogisticRegression, pos: iced::Point::ORIGIN, params: Params { penalty: choice, alpha, l1_ratio: ratio, ..Params::default() } }).contains("pénalité"));
        }
        // sans pénalité : le libellé d'avant
        assert!(!settings_label(&Node { id: 1, kind: BlockType::LogisticRegression, pos: iced::Point::ORIGIN, params: Params::default() }).contains("pénalité"));
    }

    #[test]
    fn a_multiple_regression_penalty_reaches_the_engine_and_shrinks_the_weights() {
        use crate::graph::PenaltyChoice;
        let mut g = demo("forge_studio_multiple_l1.csv");
        let id = g.first(BlockType::is_model).unwrap();
        let p = &mut g.node_mut(id).unwrap().params;
        (p.penalty, p.alpha, p.epochs, p.early_stop) = (PenaltyChoice::L1, 1.0, 3_000, false);
        let strong = run_sync(g.clone()).unwrap();
        g.node_mut(id).unwrap().params.penalty = PenaltyChoice::None;
        let free = run_sync(g).unwrap();
        let (a, b) = (strong.model(id).unwrap(), free.model(id).unwrap());
        assert_eq!(a.penalty, Penalty::L1 { alpha: 1.0 });
        assert_eq!(b.penalty, Penalty::None);
        let size = |w: &[f32]| w.iter().map(|v| v.abs()).sum::<f32>();
        assert!(size(&a.weights) < size(&b.weights), "{:?} {:?}", a.weights, b.weights);
    }

    #[test]
    fn grid_search_tunes_the_penalty_type_through_the_l1_part() {
        use crate::graph::{PenaltyChoice, SearchModel};
        let (mut g, gs, _) = search_demo(binary_csv("forge_studio_search_l1.csv"), SearchModel::Logistic);
        let p = &mut g.node_mut(gs).unwrap().params;
        p.grid_lr = vec![0.5];
        p.grid_epochs = vec![200];
        p.grid_logistic_alpha = vec![0.0, 0.01];
        p.grid_l1 = vec![0.0, 1.0];
        assert_eq!(p.combinations(), 4);
        let r = run_sync(g.clone()).unwrap();
        let sr = r.search(gs).unwrap();
        assert_eq!(sr.report.n_candidates, 4);
        assert!(sr.best_params().contains("part L1") || sr.best_params().contains("alpha"), "{}", sr.best_params());
        // la pénalité retenue est celle de la meilleure combinaison
        let best = &sr.report.best_params;
        let alpha = best.get_f32(ALPHA).unwrap();
        let expected = PenaltyChoice::from_search(alpha, best.get_f32(L1_RATIO).ok());
        assert_eq!(sr.model.penalty, expected.engine(alpha, best.get_f32(L1_RATIO).unwrap_or(0.0)));
        // un ancien projet, qui n'a pas de forces pour la logistique : aucune pénalité cherchée
        let p = &mut g.node_mut(gs).unwrap().params;
        p.grid_logistic_alpha.clear();
        p.grid_alpha = vec![0.0, 0.1, 1.0];
        assert_eq!(p.combinations(), 1);
        assert!(matches!(p.search_space(), ml::model_selection::search_space::SearchSpace::LogisticRegression { alpha: None, l1_ratio: None, .. }));
    }
}
