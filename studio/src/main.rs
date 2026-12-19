#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! Forge Lab : le data scientist que vous n'avez pas. Un atelier visuel de
//! machine learning, bloc par bloc, propulsé par le moteur Forge.

mod charts;
mod editor;
mod files;
mod guide;
mod icon;
#[cfg(debug_assertions)]
mod shots;
mod style;
mod views;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use iced::futures::channel::mpsc;
use iced::keyboard::{self, key};
use iced::{Color, Element, Point, Size, Subscription, Task, Vector};
use ml::input_treat::{dataset::Dataset, stats::describe};
use ml::model_selection::cross_validation::CrossValidationReport;
use ml::pipelines::value::ValueType;
use ml::preprocessing::one_hot::{OneHotEncoder, distinct_categories};

use forge_studio::{classes, fmt, graph, project, runner};
use graph::{BlockType, Fill, Graph, PenaltyChoice, Preset, ScoreChoice, SearchModel, SplitChoice};
use runner::{Controls, ModelOut, RunEvent, RunResult};

/// Valeurs proposées par le curseur du learning rate (échelle logarithmique).
pub const LRS: [f32; 13] = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0];

pub fn lr_index(lr: f32) -> usize {
    LRS.iter()
        .enumerate()
        .min_by(|a, b| (a.1.ln() - lr.ln()).abs().total_cmp(&(b.1.ln() - lr.ln()).abs()))
        .map_or(6, |(i, _)| i)
}

pub const SEARCH_ID: &str = "block-search";

fn main() -> iced::Result {
    // les threads des entraînements démarrent pendant l'ouverture de la fenêtre, pas au
    // premier « Lancer » (un cœur reste à la fenêtre, comme pendant les entraînements)
    std::thread::spawn(|| ml::parallel::Parallelism::leave_one_core().start_threads());
    iced::application(App::new, App::update, views::view)
        .title(App::title)
        .theme(|_: &App| style::theme())
        .font(style::INTER_REGULAR)
        .font(style::INTER_SEMIBOLD)
        .default_font(style::REGULAR)
        .subscription(App::subscription)
        .window(iced::window::Settings {
            size: shots::window_size(),
            position: iced::window::Position::Centered,
            icon: iced::window::icon::from_rgba(icon::rgba(64), 64, 64).ok(),
            ..Default::default()
        })
        .antialiasing(true)
        .run()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Editeur,
    Resultats,
    Donnees,
    Essais,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeRun {
    Idle,
    Pending,
    Running,
    Done,
}

/// Le fichier chargé, pour la page Données et les blocs « Charger CSV ».
pub struct DataInfo {
    pub path: String,
    pub name: String,
    pub separator: &'static str,
    pub dataset: Dataset,
    pub stats: Vec<ml::input_treat::stats::ColumnStats>,
    pub hist: Vec<Vec<u32>>,
}

impl DataInfo {
    fn load(path: &str) -> Result<DataInfo, String> {
        let content = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let dataset = ml::input_treat::loader::parse_csv(&content).map_err(|e| e.to_string())?;
        let mut stats = describe(&dataset).map_err(|e| e.to_string())?;
        // une case vide ne doit pas rendre toute la moyenne illisible
        for (j, s) in stats.iter_mut().enumerate() {
            let known: Vec<f32> = dataset.rows().iter().map(|r| r[j]).filter(|v| v.is_finite()).collect();
            if known.len() < s.count && !known.is_empty() {
                s.mean = known.iter().sum::<f32>() / known.len() as f32;
            }
        }
        let first_line = content.lines().next().unwrap_or_default();
        let separator = if first_line.contains(';') {
            "point-virgule"
        } else if first_line.contains('\t') {
            "tabulation"
        } else {
            "virgule"
        };
        let hist = stats
            .iter()
            .enumerate()
            .map(|(j, s)| {
                let mut bins = vec![0u32; 8];
                let span = (s.max - s.min).max(1e-9);
                for row in dataset.rows().iter().filter(|r| r[j].is_finite()) {
                    let b = (((row[j] - s.min) / span) * 8.0) as usize;
                    bins[b.min(7)] += 1;
                }
                bins
            })
            .collect();
        Ok(DataInfo {
            path: path.to_string(),
            name: Path::new(path).file_name().map_or(path.to_string(), |n| n.to_string_lossy().to_string()),
            separator,
            dataset,
            stats,
            hist,
        })
    }

    pub fn mean_of(&self, column: &str) -> Option<f32> {
        self.stats.iter().find(|s| s.name == column).map(|s| s.mean)
    }
}

/// Résultat de « Prédire », figé avec les valeurs saisies à ce moment-là.
#[derive(Debug, Clone)]
pub struct Prediction {
    /// Voir `ModelOut::predict_row`.
    pub value: f32,
    /// Classifieurs : la probabilité de chaque réponse, la plus probable d'abord.
    pub chances: Vec<(f32, f32)>,
    pub why: Option<runner::Why>,
}

impl Prediction {
    /// `row` : dans l'espace d'entrée du modèle.
    fn of(m: &ModelOut, row: &[f32]) -> Prediction {
        Prediction { value: m.predict_row(row), chances: m.chances_row(row), why: m.explain_row(row) }
    }
}

/// Une réponse possible, dans la liste qui choisit les poids affichés.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassOption {
    pub class: f32,
    pub label: String,
}

impl std::fmt::Display for ClassOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label)
    }
}

/// Ligne de vérification dont l'explication est ouverte.
#[derive(Debug, Clone)]
pub struct ExplainedRow {
    /// Son numéro dans les lignes de vérification, à partir de 0.
    pub index: usize,
    pub prediction: Prediction,
}

/// Valeurs en cours de saisie dans l'inspecteur.
#[derive(Debug, Clone, Default)]
pub struct Draft {
    pub lr: String,
    pub epochs: String,
    pub early_stop: bool,
    pub tol: String,
    pub alpha: String,
    // Régressions multiple et logistique : la pénalité et sa part L1 (Elastic Net)
    pub penalty: PenaltyChoice,
    pub l1_ratio: String,
    pub k: String,
    // K-moyennes : essais, itérations au plus, graine
    pub n_init: String,
    pub max_iter: String,
    pub seed: String,
    pub max_depth: String,
    pub deep: bool,
    pub min_split: String,
    pub fill: Fill,
    pub test_size: f32,
    pub shuffle: bool,
    pub target: Option<String>,
    // Optimiser les paramètres : listes de valeurs telles que saisies
    pub search_model: SearchModel,
    pub grid_lr: String,
    pub grid_epochs: String,
    pub grid_alpha: String,
    pub grid_l1: String,
    pub grid_k: String,
    pub grid_depth: String,
    pub grid_split: String,
    // Optimiser les paramètres et Validation croisée
    pub n_splits: usize,
    pub split: SplitChoice,
    pub scoring: ScoreChoice,
    pub error: Option<String>,
}

/// Listes de valeurs d'« Optimiser les paramètres » relues depuis la saisie :
/// les valeurs, ou ce qui ne va pas (en français).
#[derive(Debug, Clone, PartialEq)]
pub struct GridDraft {
    pub lr: Result<Vec<f32>, String>,
    pub epochs: Result<Vec<usize>, String>,
    pub alpha: Result<Vec<f32>, String>,
    /// Parts L1 à essayer : vide permis (pas de recherche sur la part L1).
    pub l1: Result<Vec<f32>, String>,
    pub k: Result<Vec<usize>, String>,
    pub depth: Result<Vec<usize>, String>,
    pub split: Result<Vec<usize>, String>,
}

/// Vérifie une liste : au moins une valeur, chacune acceptée par `ok`.
fn check_list<T: Copy>(values: Result<Vec<T>, String>, ok: impl Fn(T) -> bool, show: impl Fn(T) -> String, rule: &str) -> Result<Vec<T>, String> {
    let values = values?;
    if values.is_empty() {
        return Err("Indiquez au moins une valeur.".into());
    }
    match values.iter().find(|v| !ok(**v)) {
        Some(v) => Err(format!("« {} » : {rule}.", show(*v))),
        None => Ok(values),
    }
}

impl GridDraft {
    /// Nombre de combinaisons, si toutes les listes utiles au modèle sont valides.
    pub fn combinations(&self, model: SearchModel) -> Option<usize> {
        fn len<T>(r: &Result<Vec<T>, String>) -> Option<usize> {
            r.as_ref().map(Vec::len).ok()
        }
        if model.is_tree() {
            return Some(graph::combinations(model, 1, 1, (1, 0), 1, (len(&self.depth)?, len(&self.split)?)));
        }
        let (lr, epochs, alpha, k) = match model {
            SearchModel::Ridge => (len(&self.lr)?, len(&self.epochs)?, (len(&self.alpha)?, len(&self.l1)?), 1),
            SearchModel::Logistic => {
                // sans force > 0, la logistique n'essaie aucune pénalité : alpha et part L1 ne comptent pas
                let alphas = self.alpha.as_ref().ok()?;
                let penalized = alphas.iter().any(|a| *a > 0.0);
                let alpha = if penalized { (alphas.len(), len(&self.l1)?) } else { (0, 0) };
                (len(&self.lr)?, len(&self.epochs)?, alpha, 1)
            }
            _ => (1, 1, (1, 0), len(&self.k)?),
        };
        Some(graph::combinations(model, lr, epochs, alpha, k, (1, 1)))
    }
}

impl Draft {
    /// Relit les listes de valeurs à essayer.
    pub fn grid(&self) -> GridDraft {
        GridDraft {
            lr: check_list(fmt::parse_list(&self.grid_lr), |v: f32| v > 0.0, fmt::exact, "le learning rate doit être supérieur à 0"),
            epochs: check_list(fmt::parse_int_list(&self.grid_epochs), |v: usize| v > 0, fmt::int, "il faut au moins 1 epoch"),
            alpha: check_list(fmt::parse_list(&self.grid_alpha), |v: f32| v >= 0.0, fmt::exact, "alpha doit être positif ou nul"),
            // vide : pas de recherche sur la part L1
            l1: match fmt::parse_list(&self.grid_l1) {
                Ok(v) if v.is_empty() => Ok(v),
                v => check_list(v, |v: f32| (0.0..=1.0).contains(&v), fmt::exact, "la part L1 va de 0 (tout L2) à 1 (tout L1)"),
            },
            k: check_list(fmt::parse_int_list(&self.grid_k), |v: usize| v > 0, fmt::int, "il faut au moins 1 voisin"),
            depth: check_list(fmt::parse_int_list(&self.grid_depth), |v: usize| v > 0, fmt::int, "il faut au moins 1 niveau"),
            split: check_list(fmt::parse_int_list(&self.grid_split), |v: usize| v > 1, fmt::int, "il faut au moins 2 lignes"),
        }
    }

    /// Relit vitesse, passes, arrêt automatique et, pour une ridge, la pénalité.
    fn apply_training(&self, p: &mut graph::Params, ridge: bool) -> Result<(), String> {
        let lr = fmt::parse(&self.lr).filter(|v| *v > 0.0);
        let epochs = self.epochs.trim().replace(['\u{a0}', ' '], "").parse::<usize>().ok().filter(|e| *e > 0);
        let tol = fmt::parse(&self.tol).filter(|v| *v >= 0.0);
        // la pénalité ne concerne que la ridge : ailleurs on garde la valeur actuelle
        let alpha = if ridge { fmt::parse(&self.alpha).filter(|v| *v >= 0.0) } else { Some(p.alpha) };
        match (lr, epochs, tol, alpha) {
            (Some(lr), Some(e), Some(t), Some(a)) => {
                (p.lr, p.epochs, p.early_stop, p.tol, p.alpha) = (lr, e, self.early_stop, t, a);
                Ok(())
            }
            _ if ridge => Err("Valeurs attendues : learning rate supérieur à 0, nombre d'epochs entier, seuil d'arrêt positif (ex. 1e-6), alpha positif ou nul (ex. 1).".into()),
            _ => Err("Valeurs attendues : learning rate supérieur à 0, nombre d'epochs entier, seuil d'arrêt positif (ex. 1e-6).".into()),
        }
    }

    /// Relit la pénalité d'une régression multiple ou logistique : sa force, et sa part L1
    /// pour Elastic Net. Sans pénalité, les valeurs saisies sont gardées telles quelles.
    fn apply_penalty(&self, p: &mut graph::Params) -> Result<(), String> {
        if self.penalty == PenaltyChoice::None {
            p.penalty = PenaltyChoice::None;
            return Ok(());
        }
        let alpha = fmt::parse(&self.alpha).filter(|v| v.is_finite() && *v > 0.0);
        let ratio = match self.penalty {
            PenaltyChoice::ElasticNet => fmt::parse(&self.l1_ratio).filter(|v| (0.0..=1.0).contains(v)),
            _ => Some(p.l1_ratio),
        };
        match (alpha, ratio) {
            (Some(a), Some(r)) => {
                (p.penalty, p.alpha, p.l1_ratio) = (self.penalty, a, r);
                Ok(())
            }
            (None, _) => Err("Valeur attendue : une force de pénalité (alpha) supérieure à 0 (ex. 0,1). Sans pénalité, choisissez « Aucune ».".into()),
            (_, None) => Err("Valeur attendue : une part L1 entre 0 (tout L2) et 1 (tout L1), par exemple 0,5.".into()),
        }
    }

    /// Relit les réglages de « K-moyennes ».
    fn apply_kmeans(&self, p: &mut graph::Params) -> Result<(), String> {
        let int = |s: &str| s.trim().replace(['\u{a0}', ' '], "").parse::<usize>().ok();
        let k = int(&self.k).filter(|k| *k >= 2);
        let n_init = int(&self.n_init).filter(|n| (1..=1_000).contains(n));
        let max_iter = int(&self.max_iter).filter(|n| *n >= 1);
        let seed = self.seed.trim().parse::<u64>().ok();
        match (k, n_init, max_iter, seed) {
            (Some(k), Some(n), Some(m), Some(s)) => {
                (p.k, p.n_init, p.max_iter, p.seed) = (k, n, m, s);
                Ok(())
            }
            (None, ..) => Err("Valeur attendue : un nombre entier de groupes, au moins 2 (ex. 3).".into()),
            (_, None, ..) => Err("Valeur attendue : un nombre entier d'essais entre 1 et 1 000 (ex. 10).".into()),
            (_, _, None, _) => Err("Valeur attendue : un nombre entier d'itérations, au moins 1 (ex. 300).".into()),
            (.., None) => Err("Valeur attendue : une graine entière positive ou nulle (ex. 42).".into()),
        }
    }

    /// Relit le nombre de voisins.
    fn apply_neighbors(&self, p: &mut graph::Params) -> Result<(), String> {
        match self.k.trim().parse::<usize>().ok().filter(|k| *k > 0) {
            Some(k) => {
                p.k = k;
                Ok(())
            }
            None => Err("Valeur attendue : un nombre entier de voisins supérieur à 0 (ex. 5).".into()),
        }
    }

    /// Relit la profondeur et la taille minimale d'un groupe à découper.
    fn apply_tree(&self, p: &mut graph::Params) -> Result<(), String> {
        let read = |s: &str, min: usize| s.trim().parse::<usize>().ok().filter(|v| *v >= min);
        // sans limite, le champ est masqué : on garde la valeur actuelle
        let depth = if self.deep { Some(p.max_depth) } else { read(&self.max_depth, 1) };
        match (depth, read(&self.min_split, 2)) {
            (Some(d), Some(m)) => {
                (p.max_depth, p.deep, p.min_split) = (d, self.deep, m);
                Ok(())
            }
            (None, _) => Err("Valeur attendue : une profondeur entière supérieure à 0 (ex. 4).".into()),
            (_, None) => Err("Valeur attendue : un nombre entier de lignes, au moins 2.".into()),
        }
    }

    /// Relit le modèle, les plis, le découpage et la mesure d'« Optimiser les
    /// paramètres » et de « Validation croisée ».
    fn apply_folds(&self, p: &mut graph::Params) -> Result<(), String> {
        let classifier = self.search_model.is_classifier();
        if !self.scoring.fits(classifier) || !self.split.fits(classifier) {
            return Err("La mesure ou le découpage choisi ne convient pas à ce modèle.".into());
        }
        p.search_model = self.search_model;
        p.n_splits = self.n_splits.clamp(2, 10);
        p.split = self.split;
        p.scoring = self.scoring;
        Ok(())
    }

    /// Relit les valeurs à essayer d'« Optimiser les paramètres ».
    fn apply_grid(&self, p: &mut graph::Params) -> Result<(), String> {
        let grid = self.grid();
        let model = self.search_model;
        if grid.combinations(model).is_none() {
            return Err("Corrigez les valeurs signalées avant d'appliquer.".into());
        }
        // seules les listes du modèle sont relues : les autres restent telles quelles
        if matches!(model, SearchModel::Ridge | SearchModel::Logistic) {
            p.grid_lr = grid.lr.unwrap_or_default();
            p.grid_epochs = grid.epochs.unwrap_or_default();
        }
        if model == SearchModel::Ridge {
            p.grid_alpha = grid.alpha.clone().unwrap_or_default();
        }
        if model == SearchModel::Logistic {
            p.grid_logistic_alpha = grid.alpha.clone().unwrap_or_default();
        }
        if matches!(model, SearchModel::Ridge | SearchModel::Logistic) {
            p.grid_l1 = grid.l1.unwrap_or_default();
        }
        if model == SearchModel::Knn {
            p.grid_k = grid.k.unwrap_or_default();
        }
        if model.is_tree() {
            p.grid_depth = grid.depth.unwrap_or_default();
            p.grid_split = grid.split.unwrap_or_default();
        }
        Ok(())
    }

    /// Remplit les listes avec un jeu tout prêt pour le modèle choisi.
    fn set_preset(&mut self, preset: Preset) {
        let (lr, epochs, alpha, k) = preset.values(self.search_model);
        self.grid_lr = fmt::list(&lr);
        self.grid_epochs = fmt::int_list(&epochs);
        self.grid_alpha = fmt::list(&alpha);
        // les jeux tout prêts n'essaient pas de part L1 : à ajouter soi-même
        self.grid_l1 = String::new();
        self.grid_k = fmt::int_list(&k);
        let (depth, split) = preset.tree_values();
        self.grid_depth = fmt::int_list(&depth);
        self.grid_split = fmt::int_list(&split);
    }
}

/// Le regroupement : colonnes, groupes, mesures, courbe des k et étiquettes.
fn clusters_markdown(c: &runner::ClusterOut) -> String {
    let mut s = format!("\n## Regroupement (k-moyennes)\n\n- Colonnes : {}\n", c.features.join(", "));
    s += &format!("- Groupes : {} ({} essais)\n", c.k(), c.n_init);
    s += &format!("- Inertie : {}\n", fmt::num(c.inertia, 3));
    s += &format!("- Silhouette : {}\n", c.silhouette.map_or("—".into(), |v| fmt::num(v, 3)));
    s += &format!("- Tailles : {}\n", c.sizes.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "));
    if let Ok(curve) = &c.curve {
        s += "\n| k | Inertie | Silhouette |\n|---|---|---|\n";
        for p in curve {
            s += &format!("| {}{} | {} | {} |\n", p.k, if p.k == c.k() { " (retenu)" } else { "" }, fmt::num(p.inertia, 3), p.silhouette.map_or("—".into(), |v| fmt::num(v, 3)));
        }
    }
    if let Some(Ok(t)) = &c.labels {
        s += &format!("\n| Groupe | {} |\n|---|{}\n", t.names.iter().map(|n| md(n)).collect::<Vec<_>>().join(" | "), "---|".repeat(t.names.len()));
        for (g, row) in t.counts.iter().enumerate() {
            s += &format!("| {} | {} |\n", g + 1, row.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" | "));
        }
    }
    s
}

/// Un lien en cours de tracé.
#[derive(Debug, Clone, Copy)]
pub struct Wiring {
    pub from: usize,
    pub from_port: &'static str,
    pub ty: ValueType,
    pub hover: Option<(usize, &'static str)>,
}

/// Une ligne du journal d'exécution.
#[derive(Debug, Clone)]
pub struct JournalLine {
    pub label: String,
    pub status: String,
    pub color: Color,
    pub sub: bool,
}

/// Une ligne de l'historique des exécutions.
#[derive(Debug, Clone)]
pub struct RunRecord {
    /// Numéro de l'entraînement (1, 2, …) : plusieurs modèles peuvent partager le même.
    pub run: usize,
    /// Bloc modèle ou « Validation croisée » concerné.
    pub node: usize,
    /// Nom du modèle (« Régression multiple ») ; pour « Optimiser les paramètres », celui du modèle cherché.
    pub model: &'static str,
    /// Réglages du modèle, en clair ; ceux retenus pour « Optimiser les paramètres ».
    /// Vide si le modèle n'en a pas.
    pub settings: String,
    /// Réglages trouvés par « Optimiser les paramètres ».
    pub searched: bool,
    /// Comment l'entraînement s'est terminé (« arrêté tout seul »).
    pub stop: Option<&'static str>,
    pub normalized: bool,
    pub epochs: usize,
    pub metrics: Option<runner::Metrics>,
    /// Le score pli par pli, pour une « Validation croisée » (`metrics` reste vide).
    pub validation: Option<CrossValidationReport>,
    /// Le nom de ce score : « Bonnes réponses », « F1 moyen »… Vide sans validation croisée.
    pub measure: String,
}

impl RunRecord {
    /// Comment l'essai s'est terminé : « 1 000 passes, nombre maximal de passes atteint ».
    pub fn end(&self) -> String {
        match (&self.validation, self.stop) {
            (Some(v), _) => {
                format!("{} sur {}{}", fmt::count(v.folds.len(), "pli"), v.n_splits, if v.stopped_early { ", arrêt manuel" } else { "" })
            }
            (None, Some(s)) if self.epochs > 0 => format!("{}, {s}", fmt::count(self.epochs, "epoch")),
            (None, Some(s)) => s.to_string(),
            (None, None) => "—".into(),
        }
    }

    pub fn settings_or_dash(&self) -> &str {
        if self.settings.is_empty() { "—" } else { &self.settings }
    }
}

#[derive(Debug, Clone)]
pub enum Message {
    Nav(Page),
    /// Page Résultats : afficher le détail de ce modèle.
    PickModel(usize),
    Escape,
    Enter,
    FocusSearch,
    DeleteKey,
    // toile
    CanvasResized(Size),
    NodeMoved(usize, Point),
    Pan(Vector),
    ZoomAt(f32, Point),
    ZoomStep(f32),
    Fit,
    WireStart(usize, &'static str),
    WireHover(Option<(usize, &'static str)>),
    WireEnd(Option<(usize, &'static str)>),
    Detach(usize, &'static str),
    Select(Option<usize>),
    Place(BlockType, Point),
    // bibliothèque
    LibraryQuery(String),
    LibraryPress(BlockType),
    // inspecteur
    DraftLr(String),
    DraftLrIndex(usize),
    DraftEpochs(String),
    DraftEarlyStop(bool),
    DraftTol(String),
    DraftAlpha(String),
    DraftPenalty(PenaltyChoice),
    DraftL1Ratio(String),
    DraftK(String),
    DraftNInit(String),
    DraftMaxIter(String),
    DraftSeed(String),
    /// « Choisir les colonnes » : l'étiquette à écarter (`None` : aucune).
    DraftLabel(Option<String>),
    DraftMaxDepth(String),
    DraftDeep(bool),
    DraftMinSplit(String),
    DraftFill(Fill),
    DraftTestSize(f32),
    DraftShuffle(bool),
    DraftTarget(String),
    DraftSearchModel(SearchModel),
    DraftGridLr(String),
    DraftGridEpochs(String),
    DraftGridAlpha(String),
    DraftGridL1(String),
    DraftGridK(String),
    DraftGridDepth(String),
    DraftGridSplit(String),
    DraftSplits(usize),
    DraftSplit(SplitChoice),
    DraftScoring(ScoreChoice),
    DraftPreset(Preset),
    ApplyDraft,
    ResetDraft,
    DeleteSelected,
    Duplicate,
    ChooseFile(usize),
    FileChosen(usize, Option<PathBuf>),
    LoadPath(usize, String),
    /// Choisir un CSV sans passer par un bloc : même suite qu'un fichier déposé.
    OpenCsv,
    OpenExample,
    FileHovered(bool),
    FileDropped(PathBuf),
    // page Données
    SetTarget(String),
    ToggleFeature(String, bool),
    /// Parcours guidé : prédire une catégorie plutôt qu'un nombre, ou l'inverse.
    GuideCategory(bool),
    /// Construire le pipeline proposé ; `true` : puis l'entraîner.
    BuildGuide(bool),
    /// Parcours guidé, sans colonne à prédire : chercher des groupes (k-moyennes).
    BuildGroups(bool),
    // exécution
    Launch,
    TogglePause,
    StopTraining,
    CancelAll,
    Run(RunEvent),
    CloseRunPanel,
    // résultats
    ToggleDetails,
    KnnAxisX(String),
    KnnAxisY(String),
    /// Nuage des groupes de « K-moyennes » : les colonnes en abscisse et en ordonnée.
    ClusterAxisX(String),
    ClusterAxisY(String),
    /// Régression logistique à plusieurs classes : celle dont on montre les poids.
    PickWeightClass(f32),
    PredictInput(usize, String),
    /// Choisir une catégorie de texte, par sa colonne 0 / 1.
    PredictCategory(usize),
    /// Ouvre l'explication d'une ligne de vérification, ou la ferme si elle est ouverte.
    ExplainRow(usize),
    ShowErrors(bool),
    Predict,
    ExportModel,
    ExportReport,
    // projet
    SaveProject,
    SaveProjectAs,
    ProjectSaveTo(Option<PathBuf>),
    /// Ouvrir un projet : `None` passe par le sélecteur de fichiers.
    OpenProject(Option<String>),
    OpenProjectConfirmed(Option<String>),
    ProjectChosen(Option<PathBuf>),
    CopyReport,
    Exported(Result<String, String>),
    DismissToast,
    #[cfg(debug_assertions)]
    Shot(shots::Shot),
}

pub struct App {
    pub page: Page,
    pub graph: Graph,
    pub offset: Vector,
    pub zoom: f32,
    pub canvas_size: Size,
    /// Recentrer quand la toile change de taille, tant que l'utilisateur n'a rien déplacé.
    refit: bool,
    /// Colonne choisie dans le parcours guidé, avant que les blocs existent.
    pub guide_target: Option<String>,
    /// Catégorie (`true`) ou nombre, quand l'utilisateur a choisi ; sinon, la proposition.
    pub guide_category: Option<bool>,
    pub selected: Option<usize>,
    pub library_query: String,
    pub library_pick: Option<BlockType>,
    pub placing: Option<BlockType>,
    pub wiring: Option<Wiring>,
    pub draft: Draft,
    pub datasets: HashMap<String, DataInfo>,
    /// Fichiers récents et CSV voisins : chargement en un clic, sans sélecteur Windows.
    pub recent: Vec<String>,
    pub nearby: Vec<String>,
    pub drop_hover: bool,
    pub controls: Option<Arc<Controls>>,
    pub paused: bool,
    pub node_runs: HashMap<usize, NodeRun>,
    pub live_losses: HashMap<usize, Vec<f32>>,
    /// « Optimiser les paramètres » et « Validation croisée » en cours :
    /// (entraînements faits, total) par bloc.
    pub search_progress: HashMap<usize, (usize, usize)>,
    /// « K-moyennes » : la courbe des k en cours, (calculs faits, total) par bloc.
    pub curve_progress: HashMap<usize, (usize, usize)>,
    /// « Arrêter » a été cliqué et le moteur ne l'a pas encore pris en compte.
    pub stop_requested: bool,
    /// Moment où le dernier arrêt a été pris en compte (voir `stop_allowed`).
    stop_done_at: Option<std::time::Instant>,
    pub journal: Vec<JournalLine>,
    journal_index: HashMap<usize, usize>,
    pub run_panel: bool,
    pub result: Option<Arc<RunResult>>,
    pub dirty: bool,
    pub error: Option<String>,
    pub notice: Option<String>,
    pub history: Vec<RunRecord>,
    pending_records: Vec<RunRecord>,
    /// Modèle affiché en détail sur la page Résultats, quand plusieurs sont comparés.
    pub active_model: Option<usize>,
    pub predict_inputs: Vec<String>,
    pub prediction: Option<Prediction>,
    pub explained_row: Option<ExplainedRow>,
    /// Le tableau des prédictions montre les plus grandes erreurs, pas les premières lignes.
    pub show_errors: bool,
    /// Le fichier `.forge` du pipeline affiché, s'il a été enregistré ou ouvert.
    pub project_path: Option<PathBuf>,
    pub recent_projects: Vec<String>,
    /// La construction a changé depuis le dernier enregistrement.
    pub unsaved: bool,
    /// Fin du dernier entraînement réussi, pour « Entraîné il y a … ».
    pub trained_at: Option<std::time::Instant>,
    /// Page Résultats : les détails techniques (courbes, mesures) sont dépliés.
    pub show_details: bool,
    /// Plus proches voisins : colonnes en abscisse et en ordonnée du plan des classes.
    pub knn_axes: (usize, usize),
    pub cluster_axes: (usize, usize),
    /// Régression logistique à plusieurs classes : celle dont les poids sont affichés.
    pub weight_class: Option<f32>,
}

impl App {
    fn new() -> (Self, Task<Message>) {
        #[cfg(debug_assertions)]
        if shots::dir().is_some() {
            let mut app = Self::init();
            app.load_demo();
            let first = std::env::var("FORGE_SHOTS_FROM").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            return (app, Task::done(Message::Shot(shots::Shot::Step(first))));
        }
        let mut app = Self::init();
        app.recent = files::load_recent();
        app.recent_projects = files::load_recent_projects();
        app.refresh_nearby();
        (app, Task::none())
    }

    /// Pipeline immobilier des maquettes, pour les captures scriptées.
    #[cfg(debug_assertions)]
    fn load_demo(&mut self) {
        let Some(path) = ["data/immobilier.csv", "../data/immobilier.csv", "../../data/immobilier.csv"]
            .into_iter()
            .find(|p| Path::new(p).exists())
        else {
            return;
        };
        if let Ok(info) = DataInfo::load(path) {
            let target = info.dataset.headers().last().cloned().unwrap_or_default();
            self.datasets.insert(path.to_string(), info);
            self.graph = Graph::demo(path.to_string(), target);
        }
    }

    /// L'atelier démarre vide : aucun bloc, aucun fichier.
    fn init() -> Self {
        App {
            page: Page::Editeur,
            graph: Graph::default(),
            offset: Vector::new(0.0, 0.0),
            zoom: 1.0,
            canvas_size: Size::new(900.0, 700.0),
            refit: false,
            guide_target: None,
            guide_category: None,
            selected: None,
            library_query: String::new(),
            library_pick: None,
            placing: None,
            wiring: None,
            draft: Draft::default(),
            datasets: HashMap::new(),
            recent: Vec::new(),
            nearby: Vec::new(),
            drop_hover: false,
            controls: None,
            paused: false,
            node_runs: HashMap::new(),
            live_losses: HashMap::new(),
            search_progress: HashMap::new(),
            curve_progress: HashMap::new(),
            stop_requested: false,
            stop_done_at: None,
            journal: Vec::new(),
            journal_index: HashMap::new(),
            run_panel: false,
            result: None,
            dirty: false,
            error: None,
            notice: None,
            history: Vec::new(),
            pending_records: Vec::new(),
            active_model: None,
            predict_inputs: Vec::new(),
            prediction: None,
            explained_row: None,
            show_errors: false,
            project_path: None,
            recent_projects: Vec::new(),
            unsaved: false,
            trained_at: None,
            show_details: false,
            knn_axes: (0, 1),
            cluster_axes: (0, 1),
            weight_class: None,
        }
    }

    fn title(&self) -> String {
        let mark = if self.unsaved { "• " } else { "" };
        format!("Forge Lab · {mark}{}", self.project_name())
    }

    fn subscription(&self) -> Subscription<Message> {
        let files = iced::event::listen_with(|event, _, _| match event {
            iced::Event::Window(iced::window::Event::FileHovered(_)) => Some(Message::FileHovered(true)),
            iced::Event::Window(iced::window::Event::FilesHoveredLeft) => Some(Message::FileHovered(false)),
            iced::Event::Window(iced::window::Event::FileDropped(path)) => Some(Message::FileDropped(path)),
            _ => None,
        });
        let keys = keyboard::listen().filter_map(|event| {
            let keyboard::Event::KeyPressed { key, modifiers, .. } = event else { return None };
            match key.as_ref() {
                keyboard::Key::Named(key::Named::Escape) => Some(Message::Escape),
                keyboard::Key::Named(key::Named::Enter) if modifiers.control() => Some(Message::Launch),
                keyboard::Key::Named(key::Named::Enter) => Some(Message::Enter),
                keyboard::Key::Named(key::Named::Delete) => Some(Message::DeleteKey),
                keyboard::Key::Character("/") => Some(Message::FocusSearch),
                keyboard::Key::Character(c) if modifiers.control() && c.eq_ignore_ascii_case("s") => {
                    Some(if modifiers.shift() { Message::SaveProjectAs } else { Message::SaveProject })
                }
                keyboard::Key::Character(c) if modifiers.control() && c.eq_ignore_ascii_case("o") => Some(Message::OpenProject(None)),
                _ => None,
            }
        });
        Subscription::batch([keys, files])
    }

    // ---------- lecture de l'état ----------

    pub fn project_name(&self) -> String {
        if let Some(stem) = self.project_path.as_deref().and_then(Path::file_stem) {
            return stem.to_string_lossy().to_string();
        }
        self.load_node()
            .and_then(|n| Path::new(&n.params.path).file_stem().map(|s| s.to_string_lossy().to_string()))
            .map(|s| views::pretty(&s))
            .unwrap_or_else(|| "Sans titre".into())
    }

    pub fn is_running(&self) -> bool {
        self.controls.is_some()
    }

    pub fn load_node(&self) -> Option<&graph::Node> {
        self.graph.first(|k| k == BlockType::LoadCsv).and_then(|i| self.graph.node(i))
    }

    pub fn target_node(&self) -> Option<&graph::Node> {
        self.graph.first(|k| k == BlockType::SelectTarget).and_then(|i| self.graph.node(i))
    }

    /// Le fichier du premier bloc « Charger CSV ».
    pub fn data(&self) -> Option<&DataInfo> {
        self.datasets.get(&self.load_node()?.params.path)
    }

    /// Un fichier est chargé et rien n'est encore construit : on propose de le faire.
    pub fn guiding(&self) -> bool {
        self.graph.nodes.len() == 1 && self.data().is_some()
    }

    /// Le pipeline proposé pour la colonne choisie, ou ce qui l'empêche.
    pub fn guide_plan(&self) -> Option<Result<guide::Plan, String>> {
        let target = self.guide_target.as_ref().filter(|_| self.guiding())?;
        Some(guide::plan_as(self.data()?, &self.load_node()?.params.excluded, target, self.guide_category))
    }

    fn build_guide(&mut self, train: bool) -> Task<Message> {
        if self.is_running() {
            return Task::none();
        }
        let Some(Ok(plan)) = self.guide_plan() else { return Task::none() };
        let Some(load) = self.load_node().map(|n| n.params.clone()) else { return Task::none() };
        self.graph = plan.build(load.path, load.excluded);
        self.guide_target = None;
        self.selected = None;
        self.active_model = None;
        self.page = Page::Editeur;
        self.refit = true;
        self.touch();
        let fit = Task::done(Message::Fit);
        if train { Task::batch([fit, self.launch()]) } else { fit }
    }

    /// Le regroupement proposé par le parcours guidé : la colonne cliquée, s'il y en a une,
    /// devient l'étiquette à comparer.
    pub fn guide_groups(&self) -> Option<Result<guide::Groups, String>> {
        if !self.guiding() {
            return None;
        }
        Some(guide::groups(self.data()?, &self.load_node()?.params.excluded, self.guide_target.as_deref()))
    }

    fn build_groups(&mut self, train: bool) -> Task<Message> {
        if self.is_running() {
            return Task::none();
        }
        let Some(Ok(groups)) = self.guide_groups() else { return Task::none() };
        let Some(load) = self.load_node().map(|n| n.params.clone()) else { return Task::none() };
        self.graph = groups.build(load.path, load.excluded);
        self.guide_target = None;
        self.selected = None;
        self.active_model = None;
        self.page = Page::Editeur;
        self.refit = true;
        self.touch();
        let fit = Task::done(Message::Fit);
        if train { Task::batch([fit, self.launch()]) } else { fit }
    }

    /// Colonnes du fichier qui alimente un bloc (en remontant les fils).
    pub fn headers_for(&self, id: usize) -> Vec<String> {
        let load = if self.graph.kind(id) == Some(BlockType::LoadCsv) {
            Some(id)
        } else {
            self.graph.upstream(id, |k| k == BlockType::LoadCsv)
        };
        load.and_then(|l| self.graph.node(l))
            .and_then(|n| self.datasets.get(&n.params.path))
            .map(|d| d.dataset.headers().to_vec())
            .unwrap_or_default()
    }

    /// Colonnes que ce bloc peut prédire : les nombres, puis les textes.
    pub fn target_choices(&self, id: usize) -> Vec<String> {
        let mut out = self.headers_for(id);
        let load = self.graph.upstream(id, |k| k == BlockType::LoadCsv).and_then(|l| self.graph.node(l));
        if let Some(d) = load.and_then(|n| self.datasets.get(&n.params.path)) {
            out.extend(d.dataset.text_columns().iter().map(|t| t.name().to_string()));
        }
        out
    }

    /// Les blocs « Choisir la cible » alimentés (même indirectement) par ce « Charger CSV ».
    fn targets_of(&self, load: usize) -> Vec<&graph::Node> {
        self.graph
            .nodes
            .iter()
            .filter(|n| n.kind == BlockType::SelectTarget)
            .filter(|n| self.graph.upstream(n.id, |k| k == BlockType::LoadCsv) == Some(load))
            .collect()
    }

    /// Les colonnes de texte de ce « Charger CSV » arrivent-elles encodées à la cible ?
    /// Vrai si au moins un « Choisir la cible » est alimenté par ce fichier, et chacun à
    /// travers un bloc « Encoder le texte ». Un encodeur branché sur le fichier mais pas
    /// sur le chemin de la cible (la cible encore reliée directement au fichier) ne compte pas.
    pub fn text_is_encoded(&self, load: usize) -> bool {
        let targets = self.targets_of(load);
        !targets.is_empty()
            && targets
                .iter()
                .all(|t| self.graph.upstream(t.id, |k| k == BlockType::OneHotEncode).is_some())
    }

    /// Colonnes de texte de ce « Charger CSV » qui deviendront des variables : encodées
    /// jusqu'à la cible (voir `text_is_encoded`), non exclues, pas la cible, et qui
    /// produisent des colonnes 0 / 1 selon la règle de l'encodeur (ni vides, ni
    /// constantes, ni trop de valeurs différentes).
    fn encoded_text_features(&self, load: &graph::Node) -> Vec<String> {
        if !self.text_is_encoded(load.id) {
            return Vec::new();
        }
        let Some(d) = self.datasets.get(&load.params.path) else { return Vec::new() };
        let targets: Vec<&str> = self.targets_of(load.id).iter().map(|t| t.params.target.as_str()).collect();
        // même réglage que le bloc du moteur
        let encoder = OneHotEncoder::new();
        d.dataset
            .text_columns()
            .iter()
            .filter(|t| !load.params.excluded.iter().any(|e| e == t.name()))
            .filter(|t| !targets.contains(&t.name()))
            .filter(|t| encoder.produces_columns(t))
            .map(|t| t.name().to_string())
            .collect()
    }

    /// Colonnes de texte du fichier qui alimente un bloc, avec leur nombre de valeurs
    /// distinctes (les cases vides ne comptent pas) : ce qu'« Encoder le texte » va créer.
    pub fn text_columns_for(&self, id: usize) -> Vec<(String, usize)> {
        let Some(load) = self.graph.upstream(id, |k| k == BlockType::LoadCsv) else { return Vec::new() };
        let Some(node) = self.graph.node(load) else { return Vec::new() };
        let Some(d) = self.datasets.get(&node.params.path) else { return Vec::new() };
        d.dataset
            .text_columns()
            .iter()
            .filter(|t| !node.params.excluded.iter().any(|e| e == t.name()))
            .map(|t| (t.name().to_string(), distinct_categories(t).len()))
            .collect()
    }

    /// Le modèle affiché : celui choisi dans la comparaison, sinon le premier du graphe.
    pub fn model_id(&self) -> Option<usize> {
        self.active_model
            .filter(|id| self.graph.kind(*id).is_some_and(BlockType::is_model))
            .or_else(|| self.graph.first(BlockType::is_model))
    }

    /// Tous les modèles évalués du dernier run, dans l'ordre du graphe.
    pub fn compared(&self) -> Vec<(usize, &ModelOut, &runner::EvalOut)> {
        let Some(r) = self.result.as_deref() else { return Vec::new() };
        self.graph
            .nodes
            .iter()
            .filter(|n| n.kind.is_model())
            .filter_map(|n| {
                let m = r.model(n.id)?;
                let e = self.graph.nodes.iter().find_map(|x| r.eval(x.id).filter(|e| e.model == n.id))?;
                Some((n.id, m, e))
            })
            .collect()
    }

    /// Les validations croisées du dernier run, dans l'ordre du graphe.
    pub fn validations(&self) -> Vec<(usize, &runner::ValidationOut)> {
        let Some(r) = self.result.as_deref() else { return Vec::new() };
        self.graph.nodes.iter().filter_map(|n| Some((n.id, r.validation(n.id)?))).collect()
    }

    /// « Validation croisée » en cours : « pli 3 / 5 ».
    pub fn fold_progress(&self, id: usize) -> Option<String> {
        self.search_progress.get(&id).map(|(done, total)| format!("pli {} / {total}", done + 1))
    }

    /// Résultat du dernier run, s'il correspond encore au graphe affiché.
    pub fn fresh_result(&self) -> Option<&RunResult> {
        self.result.as_deref().filter(|_| !self.dirty)
    }

    /// Le premier regroupement (« K-moyennes ») du dernier run, et son bloc.
    pub fn clusters_out(&self) -> Option<(usize, &runner::ClusterOut)> {
        let r = self.result.as_deref()?;
        self.graph.nodes.iter().find_map(|n| Some((n.id, r.clusters(n.id)?)))
    }

    pub fn model_out(&self) -> Option<&ModelOut> {
        self.result.as_deref().and_then(|r| r.model(self.model_id()?))
    }

    pub fn eval_out(&self) -> Option<&runner::EvalOut> {
        self.result.as_deref()?.eval_of(&self.graph, self.model_id()?)
    }

    pub fn node_run(&self, id: usize) -> NodeRun {
        if self.is_running() {
            return self.node_runs.get(&id).copied().unwrap_or(NodeRun::Pending);
        }
        match self.fresh_result() {
            Some(r) if r.nodes.contains_key(&id) => NodeRun::Done,
            _ => NodeRun::Idle,
        }
    }

    /// Les losses à afficher : en direct pendant un run, sinon le dernier résultat.
    pub fn losses_of(&self, model: usize) -> Option<&[f32]> {
        if self.is_running() {
            return self.live_losses.get(&model).map(Vec::as_slice);
        }
        self.result.as_deref().and_then(|r| r.model(model)).map(|m| m.losses.as_slice())
    }

    /// Le bloc en cours d'exécution et le nombre de blocs commencés.
    pub fn run_progress(&self) -> (usize, usize, Option<usize>) {
        let done = self.node_runs.values().filter(|r| **r == NodeRun::Done).count();
        let current = self.node_runs.iter().find(|(_, r)| **r == NodeRun::Running).map(|(id, _)| *id);
        (done, self.graph.nodes.len(), current)
    }

    /// L'état affiché à droite de la barre du haut, et sa couleur.
    pub fn status(&self) -> (String, Color) {
        if self.is_running() {
            if self.paused {
                ("En pause".into(), style::MUTED)
            } else {
                ("Entraînement en cours".into(), style::COPPER)
            }
        } else if self.error.is_some() && self.result.is_none() {
            ("Le dernier entraînement a échoué".into(), style::COPPER)
        } else if self.result.is_some() && self.dirty {
            ("Modifié : entraînement à relancer".into(), style::COPPER)
        } else if let Some(t) = self.trained_at.filter(|_| self.result.is_some()) {
            let min = t.elapsed().as_secs() / 60;
            let ago = match min {
                0 => "à l'instant".to_string(),
                1 => "il y a 1 minute".to_string(),
                2..60 => format!("il y a {min} minutes"),
                _ => format!("il y a {} h", min / 60),
            };
            (format!("Entraîné {ago}"), style::MUTED)
        } else {
            let (label, color) = self.validation();
            (if color == style::INK { "Prêt".into() } else { label }, style::MUTED)
        }
    }

    /// Ce qui empêche d'entraîner, en phrases simples (vide : tout est prêt).
    pub fn issues(&self) -> Vec<String> {
        self.graph.issues()
    }

    /// État de vérification pour la barre du bas : encre si tout va bien, cuivre sinon.
    pub fn validation(&self) -> (String, Color) {
        if self.graph.nodes.is_empty() {
            return ("Plan de travail vide".into(), style::MUTED);
        }
        if self.guiding() {
            return ("Choisissez quoi prédire".into(), style::MUTED);
        }
        match self.issues().len() {
            0 => ("Vérification : tous les blocs sont reliés".into(), style::INK),
            1 => ("1 point à corriger".into(), style::COPPER),
            n => (format!("{n} points à corriger"), style::COPPER),
        }
    }

    pub fn features(&self) -> Vec<String> {
        let (Some(load), Some(target)) = (self.load_node(), self.target_node()) else { return Vec::new() };
        self.headers_for(load.id)
            .into_iter()
            .filter(|h| *h != target.params.target && !load.params.excluded.contains(h))
            .collect()
    }

    /// Point du monde au centre de la vue.
    fn view_center(&self) -> Point {
        let c = Point::new(self.canvas_size.width / 2.0, self.canvas_size.height / 2.0);
        Point::new((c.x - self.offset.x) / self.zoom, (c.y - self.offset.y) / self.zoom)
    }

    // ---------- modifications ----------

    fn touch(&mut self) {
        self.dirty = true;
        self.unsaved = true;
    }

    fn open_draft(&mut self, id: usize) {
        let Some(node) = self.graph.node(id) else { return };
        let p = &node.params;
        self.draft = Draft {
            lr: fmt::short(p.lr),
            epochs: p.epochs.to_string(),
            early_stop: p.early_stop,
            tol: fmt::short(p.tol),
            alpha: fmt::short(p.alpha),
            penalty: p.penalty,
            l1_ratio: fmt::short(p.l1_ratio),
            k: p.k.to_string(),
            n_init: p.n_init.to_string(),
            max_iter: p.max_iter.to_string(),
            seed: p.seed.to_string(),
            max_depth: p.max_depth.to_string(),
            deep: p.deep,
            min_split: p.min_split.to_string(),
            fill: p.fill,
            test_size: p.test_size,
            shuffle: p.shuffle,
            target: (!p.target.is_empty()).then(|| p.target.clone()),
            search_model: p.search_model,
            grid_lr: fmt::list(&p.grid_lr),
            grid_epochs: fmt::int_list(&p.grid_epochs),
            grid_alpha: fmt::list(p.grid_alphas()),
            grid_l1: fmt::list(&p.grid_l1),
            grid_k: fmt::int_list(&p.grid_k),
            grid_depth: fmt::int_list(&p.grid_depth),
            grid_split: fmt::int_list(&p.grid_split),
            n_splits: p.n_splits,
            split: p.split,
            scoring: p.scoring,
            error: None,
        };
    }

    fn load_file(&mut self, id: usize, path: String) {
        // chemin absolu : les récents restent valides quel que soit le dossier de lancement
        let path = std::path::absolute(&path).map_or(path, |p| p.to_string_lossy().to_string());
        match DataInfo::load(&path) {
            Ok(info) => {
                let headers = info.dataset.headers().to_vec();
                let texts: Vec<String> = info.dataset.text_columns().iter().map(|t| t.name().to_string()).collect();
                self.datasets.insert(path.clone(), info);
                files::remember(&mut self.recent, &path);
                self.refresh_nearby();
                if let Some(node) = self.graph.node_mut(id) {
                    node.params.path = path;
                    node.params.excluded.clear();
                }
                // nouveau fichier : la cible et le choix catégorie / nombre sont à refaire, même
                // pour une colonne du même nom
                self.guide_target = None;
                self.guide_category = None;
                // une cible vide en aval prend la dernière colonne
                let targets: Vec<usize> = self
                    .graph
                    .nodes
                    .iter()
                    .filter(|n| n.kind == BlockType::SelectTarget)
                    .filter(|n| self.graph.upstream(n.id, |k| k == BlockType::LoadCsv) == Some(id))
                    .map(|n| n.id)
                    .collect();
                for t in targets {
                    if let Some(n) = self.graph.node_mut(t) {
                        if !headers.contains(&n.params.target) && !texts.contains(&n.params.target) {
                            n.params.target = headers.last().or(texts.last()).cloned().unwrap_or_default();
                        }
                    }
                }
                self.touch();
            }
            Err(e) => self.error = Some(format!("Impossible de lire ce fichier : {e}")),
        }
    }

    /// Les CSV du dossier du dernier fichier utilisé.
    fn refresh_nearby(&mut self) {
        self.nearby = self
            .recent
            .first()
            .and_then(|p| Path::new(p).parent())
            .map(files::csv_in_dir)
            .unwrap_or_default();
    }

    /// Le bloc « Charger CSV » qui reçoit un fichier déposé : le bloc sélectionné,
    /// sinon le premier, sinon un nouveau au centre de la vue.
    fn drop_target(&mut self) -> usize {
        if let Some(id) = self.selected.filter(|id| self.graph.kind(*id) == Some(BlockType::LoadCsv)) {
            return id;
        }
        if let Some(id) = self.graph.first(|k| k == BlockType::LoadCsv) {
            return id;
        }
        let c = self.view_center();
        self.add_block(BlockType::LoadCsv, Point::new(c.x - graph::NODE_W / 2.0, c.y - 60.0));
        self.selected.unwrap_or_default()
    }

    fn add_block(&mut self, kind: BlockType, pos: Point) {
        let id = self.graph.add(kind, pos);
        self.placing = None;
        self.library_pick = None;
        self.selected = Some(id);
        self.open_draft(id);
        self.touch();
    }

    fn launch(&mut self) -> Task<Message> {
        if self.is_running() {
            return Task::none();
        }
        if self.guiding() {
            self.page = Page::Donnees;
            return Task::none();
        }
        if let Err(e) = self.ready() {
            self.notice = Some(e);
            return Task::none();
        }
        self.error = None;
        self.notice = None;
        self.dirty = false;
        self.paused = false;
        self.node_runs.clear();
        self.live_losses.clear();
        self.search_progress.clear();
        self.curve_progress.clear();
        self.stop_requested = false;
        self.stop_done_at = None;
        self.journal.clear();
        self.journal_index.clear();
        self.run_panel = true;
        self.prediction = None;
        self.explained_row = None;

        let run = self.history.last().map_or(0, |r| r.run) + 1;
        self.pending_records = self.graph.nodes.iter().filter(|n| n.kind.trains()).map(|n| RunRecord {
            run,
            node: n.id,
            model: n.model_kind().title(),
            // ceux retenus par une recherche ne sont connus qu'à la fin
            settings: runner::settings_label(n),
            searched: false,
            stop: None,
            normalized: self.graph.normalizer_of(n.id, ml::pipelines::block::X).is_some(),
            epochs: 0,
            metrics: None,
            validation: None,
            measure: String::new(),
        }).collect();

        // un cœur reste à la fenêtre : elle répond pendant les entraînements parallèles
        let controls = Arc::new(Controls::with_parallelism(ml::parallel::Parallelism::leave_one_core()));
        self.controls = Some(controls.clone());
        let (tx, rx) = mpsc::unbounded();
        let graph = self.graph.clone();
        std::thread::spawn(move || runner::run(graph, controls, tx));
        Task::run(rx, Message::Run)
    }

    fn ready(&self) -> Result<(), String> {
        let issues = self.issues();
        if issues.is_empty() { Ok(()) } else { Err(format!("Avant d'entraîner : {}.", issues.join(" · "))) }
    }

    fn journal_step(epochs: usize) -> usize {
        match epochs {
            0..1_000 => 100,
            1_000..10_000 => 1_000,
            _ => 10_000,
        }
    }

    fn on_run_event(&mut self, event: RunEvent) {
        match event {
            RunEvent::Started(id) => {
                self.node_runs.insert(id, NodeRun::Running);
                let title = self.graph.kind(id).map_or("?", BlockType::title);
                self.journal_index.insert(id, self.journal.len());
                self.journal.push(JournalLine { label: title.into(), status: "en cours".into(), color: style::COPPER, sub: false });
            }
            RunEvent::Finished(id) => {
                self.stop_taken();
                self.node_runs.insert(id, NodeRun::Done);
                if let Some(line) = self.journal_index.get(&id).and_then(|&i| self.journal.get_mut(i)) {
                    line.status = "terminé".into();
                    line.color = style::MUTED;
                }
            }
            RunEvent::Curve { node, done, total } => {
                // le bloc repasse en cours, le temps de la courbe des k
                self.node_runs.insert(node, NodeRun::Running);
                if done == 0 {
                    // l'entraînement est fini : un « Arrêter » cliqué pendant ses essais l'a visé
                    self.stop_taken();
                }
                self.curve_progress.insert(node, (done, total));
                if let Some(line) = self.journal_index.get(&node).and_then(|&i| self.journal.get_mut(i)) {
                    line.status = format!("courbe des k : {} / {}", fmt::int(done + 1), fmt::int(total));
                    line.color = style::COPPER;
                }
            }
            RunEvent::Progress { node, done, total } => {
                self.search_progress.insert(node, (done, total));
                // « K-moyennes » : un essai après l'autre
                if self.graph.kind(node) == Some(BlockType::KMeans) {
                    if let Some(line) = self.journal_index.get(&node).and_then(|&i| self.journal.get_mut(i)) {
                        line.status = format!("essai {} / {}", fmt::int(done + 1), fmt::int(total));
                    }
                    return;
                }
                if done >= total {
                    self.stop_taken();
                }
                let fold = self.fold_progress(node).filter(|_| self.graph.kind(node) == Some(BlockType::CrossValidate));
                if let Some(line) = self.journal_index.get(&node).and_then(|&i| self.journal.get_mut(i)) {
                    line.status = if let Some(fold) = fold {
                        fold
                    } else if done < total {
                        format!("entraînement {} / {}", fmt::int(done + 1), fmt::int(total))
                    } else {
                        "ré-entraînement du meilleur".into()
                    };
                }
            }
            RunEvent::Losses { node, chunk } => {
                let losses = self.live_losses.entry(node).or_default();
                let before = losses.len();
                losses.extend(chunk);
                let after = losses.len();
                let mut e = before + 1;
                while e <= after {
                    let step = Self::journal_step(e);
                    if e % step == 0 {
                        let loss = self.live_losses[&node][e - 1];
                        self.journal.push(JournalLine {
                            label: format!("epoch {}", fmt::int(e)),
                            status: format!("loss {}", fmt::num(loss, 1)),
                            color: style::MUTED,
                            sub: true,
                        });
                    }
                    e += 1;
                }
            }
            RunEvent::Done(result) => {
                self.controls = None;
                self.paused = false;
                self.result = Some(result);
                self.trained_at = Some(std::time::Instant::now());
                let mut records = std::mem::take(&mut self.pending_records);
                for rec in &mut records {
                    if let Some((_, m, e)) = self.compared().into_iter().find(|(id, ..)| *id == rec.node) {
                        rec.epochs = m.epochs;
                        rec.stop = Some(m.stop.label());
                        rec.metrics = Some(e.metrics);
                    }
                    if let Some(s) = self.result.as_deref().and_then(|r| r.search(rec.node)) {
                        rec.model = s.model.kind.title();
                        rec.settings = s.best_params();
                        rec.searched = true;
                    }
                    if let Some(v) = self.result.as_deref().and_then(|r| r.validation(rec.node)) {
                        (rec.validation, rec.measure) = (Some(v.report.clone()), v.score_name());
                    }
                }
                self.history.extend(records);
                self.journal.push(JournalLine {
                    label: "Entraînement".into(),
                    status: "terminé".into(),
                    color: style::INK,
                    sub: false,
                });
                self.reset_prediction_inputs();
            }
            RunEvent::Failed(e) => {
                self.finish_failed();
                self.journal.push(JournalLine { label: "Entraînement".into(), status: "échec".into(), color: style::COPPER, sub: false });
                self.error = Some(e);
            }
            RunEvent::Cancelled => {
                self.finish_failed();
                self.journal.push(JournalLine { label: "Entraînement".into(), status: "annulé".into(), color: style::MUTED, sub: false });
                self.notice = Some("Entraînement annulé.".into());
            }
        }
    }

    /// Le moteur est passé à la suite : l'arrêt demandé, s'il y en avait un, est pris en compte.
    fn stop_taken(&mut self) {
        if std::mem::take(&mut self.stop_requested) {
            self.stop_done_at = Some(std::time::Instant::now());
        }
    }

    /// Un double-clic sur « Arrêter » ne doit pas couper aussi l'entraînement qui
    /// suit (ré-entraînement du meilleur réglage, autre modèle) : les clics sont
    /// ignorés tant que l'arrêt est en attente, puis pendant une seconde.
    fn stop_allowed(&self) -> bool {
        !self.stop_requested && self.stop_done_at.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(1))
    }

    fn finish_failed(&mut self) {
        self.controls = None;
        self.paused = false;
        self.pending_records.clear();
        self.dirty = true;
    }

    fn reset_prediction_inputs(&mut self) {
        let Some(m) = self.model_out() else { return };
        let mut inputs: Vec<String> = m
            .features
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let mean = self
                    .data()
                    .and_then(|d| d.mean_of(f))
                    .or_else(|| m.scaling.as_ref().map(|(mu, _)| mu[i]))
                    .unwrap_or(0.0);
                let decimals = if mean.abs() >= 100.0 { 0 } else { 1 };
                fmt::num(mean, decimals).replace('\u{a0}', "")
            })
            .collect();
        // colonne de texte : la catégorie la plus fréquente, pas « 0,2 Paris et 0,3 Lyon »
        let share = |i: usize| m.scaling.as_ref().map_or(0.0, |(mu, _)| mu[i]);
        for (_, options) in m.text_inputs() {
            let usual = options.iter().map(|o| o.feature).reduce(|a, b| if share(b) > share(a) { b } else { a });
            for o in &options {
                inputs[o.feature] = if Some(o.feature) == usual { "1" } else { "0" }.into();
            }
        }
        self.predict_inputs = inputs;
        self.prediction = None;
        self.explained_row = None;
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Nav(page) => {
                self.page = page;
                self.placing = None;
                self.wiring = None;
            }
            Message::Escape => {
                if self.wiring.take().is_none() && self.placing.take().is_none() && self.library_pick.take().is_none() {
                    self.selected = None;
                }
            }
            Message::Enter => {
                if let (Some(kind), Page::Editeur) = (self.library_pick, self.page) {
                    let c = self.view_center();
                    self.add_block(kind, Point::new(c.x - graph::NODE_W / 2.0, c.y - 60.0));
                }
            }
            Message::FocusSearch => {
                if self.page == Page::Editeur {
                    return iced::widget::operation::focus(iced::widget::Id::new(SEARCH_ID));
                }
            }
            Message::DeleteKey => {
                if self.page == Page::Editeur && !self.is_running() {
                    return self.update(Message::DeleteSelected);
                }
            }

            // ---------- toile ----------
            Message::CanvasResized(size) => {
                self.canvas_size = size;
                if self.refit {
                    return Task::done(Message::Fit);
                }
            }
            Message::NodeMoved(id, pos) => {
                self.refit = false;
                if let Some(n) = self.graph.node_mut(id) {
                    n.pos = pos;
                    self.unsaved = true;
                }
            }
            Message::Pan(delta) => {
                self.refit = false;
                self.offset = self.offset + delta;
            }
            Message::ZoomAt(factor, screen) => {
                self.refit = false;
                let zoom = (self.zoom * factor).clamp(0.4, 2.0);
                // le point sous le curseur reste immobile
                let world = Point::new((screen.x - self.offset.x) / self.zoom, (screen.y - self.offset.y) / self.zoom);
                self.offset = Vector::new(screen.x - world.x * zoom, screen.y - world.y * zoom);
                self.zoom = zoom;
            }
            Message::ZoomStep(factor) => {
                let c = Point::new(self.canvas_size.width / 2.0, self.canvas_size.height / 2.0);
                return self.update(Message::ZoomAt(factor, c));
            }
            Message::Fit => {
                if let Some(b) = self.graph.bounds() {
                    let pad = 36.0;
                    let zoom = ((self.canvas_size.width - pad * 2.0) / b.width)
                        .min((self.canvas_size.height - pad * 2.0) / b.height)
                        .clamp(0.4, 1.0);
                    self.zoom = zoom;
                    self.offset = Vector::new(
                        (self.canvas_size.width - b.width * zoom) / 2.0 - b.x * zoom,
                        (self.canvas_size.height - b.height * zoom) / 2.0 - b.y * zoom,
                    );
                }
            }
            Message::WireStart(from, port) => {
                let ty = self.graph.kind(from).and_then(|k| k.outputs().into_iter().find(|p| p.name == port));
                if let Some(p) = ty {
                    self.wiring = Some(Wiring { from, from_port: p.name, ty: p.ty, hover: None });
                    self.selected = None;
                }
            }
            Message::WireHover(target) => {
                if let Some(w) = &mut self.wiring {
                    w.hover = target;
                }
            }
            Message::WireEnd(target) => {
                if let (Some(w), Some((to, port))) = (self.wiring.take(), target) {
                    match self.graph.connect(w.from, w.from_port, to, port) {
                        Ok(()) => self.touch(),
                        Err(e) => self.notice = Some(e),
                    }
                }
            }
            Message::Detach(to, port) => {
                if let Some(edge) = self.graph.disconnect_input(to, port) {
                    self.touch();
                    return self.update(Message::WireStart(edge.from, edge.from_port));
                }
            }
            Message::PickModel(id) => {
                self.active_model = Some(id);
                self.prediction = None;
                self.reset_prediction_inputs();
            }
            Message::Select(id) => {
                self.selected = id;
                self.library_pick = None;
                if let Some(id) = id {
                    self.graph.raise(id);
                    self.open_draft(id);
                }
            }
            Message::Place(kind, pos) => self.add_block(kind, pos),

            // ---------- bibliothèque ----------
            Message::LibraryQuery(q) => self.library_query = q,
            Message::LibraryPress(kind) => {
                self.library_pick = Some(kind);
                self.placing = Some(kind);
                self.selected = None;
            }

            // ---------- inspecteur ----------
            Message::DraftLr(s) => self.draft.lr = s,
            Message::DraftLrIndex(i) => self.draft.lr = fmt::short(LRS[i]),
            Message::DraftEpochs(s) => self.draft.epochs = s,
            Message::DraftEarlyStop(b) => self.draft.early_stop = b,
            Message::DraftTol(s) => self.draft.tol = s,
            Message::DraftAlpha(s) => self.draft.alpha = s,
            Message::DraftPenalty(c) => self.draft.penalty = c,
            Message::DraftL1Ratio(s) => self.draft.l1_ratio = s,
            Message::DraftK(s) => self.draft.k = s,
            Message::DraftNInit(s) => self.draft.n_init = s,
            Message::DraftMaxIter(s) => self.draft.max_iter = s,
            Message::DraftSeed(s) => self.draft.seed = s,
            Message::DraftLabel(t) => self.draft.target = t,
            Message::DraftMaxDepth(s) => self.draft.max_depth = s,
            Message::DraftDeep(b) => self.draft.deep = b,
            Message::DraftMinSplit(s) => self.draft.min_split = s,
            Message::DraftFill(f) => self.draft.fill = f,
            Message::DraftTestSize(v) => self.draft.test_size = v,
            Message::DraftShuffle(b) => self.draft.shuffle = b,
            Message::DraftTarget(t) => self.draft.target = Some(t),
            Message::DraftSearchModel(m) => {
                if m != self.draft.search_model {
                    // un autre modèle : ses valeurs de départ, et une mesure de son type de prédiction
                    self.draft.search_model = m;
                    self.draft.set_preset(Preset::Standard);
                    let start = graph::Params::for_kind(m.kind());
                    self.draft.lr = fmt::short(start.lr);
                    self.draft.epochs = start.epochs.to_string();
                    self.draft.alpha = fmt::short(start.alpha);
                    self.draft.penalty = start.penalty;
                    self.draft.l1_ratio = fmt::short(start.l1_ratio);
                    self.draft.k = start.k.to_string();
                    self.draft.max_depth = start.max_depth.to_string();
                    self.draft.deep = start.deep;
                    self.draft.min_split = start.min_split.to_string();
                    if !self.draft.scoring.fits(m.is_classifier()) {
                        self.draft.scoring = ScoreChoice::Auto;
                    }
                    if !self.draft.split.fits(m.is_classifier()) {
                        self.draft.split = SplitChoice::Auto;
                    }
                }
            }
            Message::DraftGridLr(s) => self.draft.grid_lr = s,
            Message::DraftGridEpochs(s) => self.draft.grid_epochs = s,
            Message::DraftGridAlpha(s) => self.draft.grid_alpha = s,
            Message::DraftGridL1(s) => self.draft.grid_l1 = s,
            Message::DraftGridK(s) => self.draft.grid_k = s,
            Message::DraftGridDepth(s) => self.draft.grid_depth = s,
            Message::DraftGridSplit(s) => self.draft.grid_split = s,
            Message::DraftSplits(n) => self.draft.n_splits = n.clamp(2, 10),
            Message::DraftSplit(s) => self.draft.split = s,
            Message::DraftScoring(c) => self.draft.scoring = c,
            Message::DraftPreset(p) => self.draft.set_preset(p),
            Message::ResetDraft => {
                if let Some(id) = self.selected {
                    self.open_draft(id);
                }
            }
            Message::ApplyDraft => {
                let Some(id) = self.selected else { return Task::none() };
                let d = self.draft.clone();
                let Some(node) = self.graph.node_mut(id) else { return Task::none() };
                // sur une copie : une saisie refusée ne change rien
                let mut p = node.params.clone();
                let read = match node.kind {
                    BlockType::RidgeRegression => d.apply_training(&mut p, true),
                    BlockType::MultipleRegression | BlockType::LogisticRegression => {
                        d.apply_training(&mut p, false).and_then(|_| d.apply_penalty(&mut p))
                    }
                    BlockType::KMeans => d.apply_kmeans(&mut p),
                    BlockType::SelectFeatures => {
                        p.target = d.target.clone().unwrap_or_default();
                        Ok(())
                    }
                    BlockType::KNearestNeighbors => d.apply_neighbors(&mut p),
                    BlockType::RegressionTree | BlockType::ClassificationTree => d.apply_tree(&mut p),
                    BlockType::GridSearch => d.apply_grid(&mut p).and_then(|_| d.apply_folds(&mut p)),
                    BlockType::CrossValidate => match d.search_model {
                        SearchModel::Knn => d.apply_neighbors(&mut p),
                        m if m.is_tree() => d.apply_tree(&mut p),
                        SearchModel::Logistic => d.apply_training(&mut p, false).and_then(|_| d.apply_penalty(&mut p)),
                        m => d.apply_training(&mut p, m == SearchModel::Ridge),
                    }
                    .and_then(|_| d.apply_folds(&mut p)),
                    BlockType::Impute => {
                        p.fill = d.fill;
                        Ok(())
                    }
                    BlockType::TrainTestSplit => {
                        p.test_size = d.test_size;
                        p.shuffle = d.shuffle;
                        Ok(())
                    }
                    BlockType::SelectTarget => {
                        if let Some(t) = d.target {
                            p.target = t;
                        }
                        Ok(())
                    }
                    _ => Ok(()),
                };
                self.draft.error = read.err();
                if self.draft.error.is_none() && node.params != p {
                    node.params = p;
                    self.touch();
                }
            }
            Message::DeleteSelected => {
                if let Some(id) = self.selected.take() {
                    self.graph.remove(id);
                    self.touch();
                }
            }
            Message::Duplicate => {
                if let Some(node) = self.selected.and_then(|id| self.graph.node(id)).cloned() {
                    let id = self.graph.add_with(node.kind, node.pos + Vector::new(28.0, 28.0), node.params);
                    self.selected = Some(id);
                    self.open_draft(id);
                    self.touch();
                }
            }
            Message::ChooseFile(id) => {
                let dir = self.recent.first().and_then(|p| Path::new(p).parent().map(Path::to_path_buf));
                return pick_csv(dir).map(move |f| Message::FileChosen(id, f));
            }
            Message::OpenCsv => {
                let dir = self.recent.first().and_then(|p| Path::new(p).parent().map(Path::to_path_buf));
                return pick_csv(dir).then(|f| f.map_or_else(Task::none, |p| Task::done(Message::FileDropped(p))));
            }
            Message::OpenExample => match guide::example_file() {
                Ok(path) => return self.update(Message::FileDropped(path)),
                Err(e) => self.error = Some(format!("Impossible de créer le fichier d'exemple : {e}")),
            },
            Message::LoadPath(id, path) => self.load_file(id, path),
            Message::FileHovered(on) => self.drop_hover = on,
            Message::FileDropped(path) => {
                self.drop_hover = false;
                if project::is_project(&path) {
                    return self.update(Message::OpenProject(Some(path.to_string_lossy().to_string())));
                }
                if !files::is_csv(&path) {
                    self.notice = Some("Seuls les fichiers .csv, .txt ou .forge (projet) peuvent être chargés.".into());
                } else if !self.is_running() {
                    let id = self.drop_target();
                    self.load_file(id, path.to_string_lossy().to_string());
                    // fichier illisible : ne pas laisser un bloc vide derrière l'erreur
                    if self.graph.nodes.len() == 1 && self.graph.node(id).is_some_and(|n| n.params.path.is_empty()) {
                        self.graph.remove(id);
                        self.selected = None;
                        return Task::none();
                    }
                    self.selected = Some(id);
                    self.open_draft(id);
                    if self.guiding() {
                        self.page = Page::Donnees;
                    }
                }
            }
            Message::FileChosen(id, Some(path)) => self.load_file(id, path.to_string_lossy().to_string()),
            Message::FileChosen(_, None) => {}

            // ---------- page Données ----------
            Message::BuildGuide(train) => return self.build_guide(train),
            Message::BuildGroups(train) => return self.build_groups(train),
            Message::GuideCategory(on) => self.guide_category = Some(on),
            Message::SetTarget(t) => {
                if self.guiding() {
                    if let Some(n) = self.load_node().map(|n| n.id).and_then(|l| self.graph.node_mut(l)) {
                        n.params.excluded.retain(|c| *c != t);
                    }
                    // le choix d'une colonne ne vaut pas pour une autre
                    if self.guide_target.as_ref() != Some(&t) {
                        self.guide_category = None;
                    }
                    self.guide_target = Some(t);
                    return Task::none();
                }
                if let Some(id) = self.target_node().map(|n| n.id) {
                    if let Some(n) = self.graph.node_mut(id) {
                        n.params.target = t.clone();
                    }
                    if let Some(load) = self.load_node().map(|n| n.id).and_then(|l| self.graph.node_mut(l)) {
                        load.params.excluded.retain(|c| *c != t);
                    }
                    self.touch();
                }
            }
            Message::ToggleFeature(col, on) => {
                // variables réellement utilisées : colonnes numériques, plus les colonnes
                // de texte qu'« Encoder le texte » transforme en colonnes 0 / 1 sur le
                // chemin de la cible (voir `encoded_text_features`)
                let load_id = self.load_node().map(|n| n.id);
                let encoded_texts = self.load_node().map(|l| self.encoded_text_features(l)).unwrap_or_default();
                let is_text = self.data().is_some_and(|d| d.dataset.text_column(&col).is_ok());
                let n_features = self.features().len() + encoded_texts.len();
                // une colonne de texte qui ne produit aucune variable (pas d'encodeur sur le
                // chemin, constante, trop de valeurs…) peut toujours être exclue
                // avant la construction, c'est le plan proposé qui vérifie qu'il en reste une
                let counts = !self.guiding() && (!is_text || encoded_texts.contains(&col));
                if let Some(load) = load_id.and_then(|l| self.graph.node_mut(l)) {
                    if on {
                        load.params.excluded.retain(|c| *c != col);
                    } else if load.params.excluded.contains(&col) {
                        return Task::none();
                    } else if !counts || n_features > 1 {
                        load.params.excluded.push(col);
                    } else {
                        self.notice = Some("Conservez au moins une variable.".into());
                        return Task::none();
                    }
                    self.touch();
                }
            }

            // ---------- exécution ----------
            Message::Launch => return self.launch(),
            Message::TogglePause => {
                if let Some(c) = &self.controls {
                    self.paused = !self.paused;
                    c.set_paused(self.paused);
                }
            }
            Message::StopTraining => {
                if let Some(c) = self.controls.as_ref().filter(|_| self.stop_allowed()) {
                    c.request_stop();
                    self.stop_requested = true;
                    self.paused = false;
                }
            }
            Message::CancelAll => {
                if let Some(c) = &self.controls {
                    c.cancel.store(true, Ordering::Relaxed);
                    c.set_paused(false);
                    self.paused = false;
                }
            }
            Message::Run(event) => self.on_run_event(event),
            Message::CloseRunPanel => self.run_panel = false,
            Message::ToggleDetails => self.show_details = !self.show_details,
            Message::KnnAxisX(name) => {
                if let Some(i) = self.model_out().and_then(|m| m.features.iter().position(|f| *f == name)) {
                    self.knn_axes.0 = i;
                }
            }
            Message::KnnAxisY(name) => {
                if let Some(i) = self.model_out().and_then(|m| m.features.iter().position(|f| *f == name)) {
                    self.knn_axes.1 = i;
                }
            }
            Message::ClusterAxisX(name) => {
                if let Some(i) = self.clusters_out().and_then(|(_, c)| c.features.iter().position(|f| *f == name)) {
                    self.cluster_axes.0 = i;
                }
            }
            Message::ClusterAxisY(name) => {
                if let Some(i) = self.clusters_out().and_then(|(_, c)| c.features.iter().position(|f| *f == name)) {
                    self.cluster_axes.1 = i;
                }
            }

            Message::PickWeightClass(class) => self.weight_class = Some(class),

            // ---------- résultats ----------
            Message::PredictInput(i, s) => {
                if let Some(v) = self.predict_inputs.get_mut(i) {
                    *v = s;
                }
            }
            Message::PredictCategory(chosen) => {
                let groups = self.model_out().map(ModelOut::text_inputs).unwrap_or_default();
                if let Some((_, options)) = groups.iter().find(|(_, o)| o.iter().any(|o| o.feature == chosen)) {
                    for o in options {
                        if let Some(v) = self.predict_inputs.get_mut(o.feature) {
                            *v = if o.feature == chosen { "1" } else { "0" }.into();
                        }
                    }
                }
            }
            Message::Predict => {
                let values: Option<Vec<f32>> = self.predict_inputs.iter().map(|s| fmt::parse(s)).collect();
                match (values, self.model_out()) {
                    (Some(v), Some(m)) => self.prediction = Some(Prediction::of(m, &m.scaled(&v))),
                    (None, _) => self.notice = Some("Chaque champ doit contenir une valeur numérique.".into()),
                    _ => {}
                }
            }
            Message::ExplainRow(index) => {
                let opened = self.explained_row.as_ref().is_some_and(|r| r.index == index);
                self.explained_row = match (self.model_out(), self.eval_out().and_then(|e| e.x_test.get(index))) {
                    (Some(m), Some(row)) if !opened => {
                        Some(ExplainedRow { index, prediction: Prediction::of(m, row) })
                    }
                    _ => None,
                };
            }
            Message::ShowErrors(on) => self.show_errors = on,
            Message::ExportModel => {
                // un regroupement seul : son fichier (version 3)
                if self.model_out().is_none()
                    && let Some((id, c)) = self.clusters_out()
                {
                    if let Err(e) = &c.file {
                        self.notice = Some(format!("Ce modèle ne peut pas être exporté : {e}"));
                        return Task::none();
                    }
                    let Some(json) = self.result.as_deref().and_then(|r| r.clusters_json(id).ok()) else { return Task::none() };
                    return save_file("groupes.json", json);
                }
                if let Some(Err(e)) = self.model_out().map(|m| &m.file) {
                    self.notice = Some(format!("Ce modèle ne peut pas être exporté : {e}"));
                    return Task::none();
                }
                let Some(json) = self.model_json() else { return Task::none() };
                return save_file("modele.json", json);
            }
            Message::ExportReport => {
                let Some(report) = self.report_markdown() else { return Task::none() };
                return save_file("rapport.md", report);
            }
            Message::CopyReport => {
                let Some(report) = self.report_markdown() else { return Task::none() };
                self.notice = Some("Rapport copié dans le presse-papiers.".into());
                return iced::clipboard::write(report);
            }
            // ---------- projet ----------
            Message::SaveProject => match self.project_path.clone() {
                Some(path) => self.save_project(path),
                None => return self.update(Message::SaveProjectAs),
            },
            Message::SaveProjectAs => {
                let dir = self.project_dir();
                let name = format!("{}.{}", self.project_name(), project::EXTENSION);
                return file_dialog(move |dialog| {
                    let dialog = dialog
                        .add_filter("Projet Forge Lab", &[project::EXTENSION])
                        .set_title("Enregistrer le projet")
                        .set_file_name(name);
                    match dir {
                        Some(d) => dialog.set_directory(d),
                        None => dialog,
                    }
                    .save_file()
                })
                .map(|f| Message::ProjectSaveTo(f.map(|h| h.path().to_path_buf())));
            }
            Message::ProjectSaveTo(Some(path)) => self.save_project(project::with_extension(path)),
            Message::ProjectSaveTo(None) => {}
            Message::OpenProject(path) => {
                if self.is_running() {
                    self.notice = Some("Arrêtez l'entraînement avant d'ouvrir un autre projet.".into());
                } else if self.unsaved && !self.graph.nodes.is_empty() {
                    let dialog = rfd::AsyncMessageDialog::new()
                        .set_level(rfd::MessageLevel::Warning)
                        .set_title("Modifications non enregistrées")
                        .set_description("Les modifications de ce projet ne sont pas enregistrées. Voulez-vous les abandonner et ouvrir un autre projet ?")
                        .set_buttons(rfd::MessageButtons::YesNo);
                    return Task::future(dialog.show()).map(move |answer| match answer {
                        rfd::MessageDialogResult::Yes => Message::OpenProjectConfirmed(path.clone()),
                        _ => Message::ProjectChosen(None),
                    });
                } else {
                    return self.update(Message::OpenProjectConfirmed(path));
                }
            }
            Message::OpenProjectConfirmed(Some(path)) => return self.open_project(PathBuf::from(path)),
            Message::OpenProjectConfirmed(None) => {
                let dir = self.project_dir();
                return file_dialog(move |dialog| {
                    let dialog = dialog.add_filter("Projet Forge Lab", &[project::EXTENSION]).set_title("Ouvrir un projet");
                    match dir {
                        Some(d) => dialog.set_directory(d),
                        None => dialog,
                    }
                    .pick_file()
                })
                .map(|f| Message::ProjectChosen(f.map(|h| h.path().to_path_buf())));
            }
            Message::ProjectChosen(Some(path)) => return self.open_project(path),
            Message::ProjectChosen(None) => {}

            Message::Exported(Ok(path)) => self.notice = Some(format!("Enregistré : {path}")),
            Message::Exported(Err(e)) => {
                if !e.is_empty() {
                    self.error = Some(e);
                }
            }
            Message::DismissToast => {
                self.error = None;
                self.notice = None;
            }
            #[cfg(debug_assertions)]
            Message::Shot(shot) => return self.shot(shot),
        }
        Task::none()
    }

    // ---------- projet ----------

    /// Dossier proposé par les sélecteurs : celui du projet, sinon du dernier projet ou CSV.
    fn project_dir(&self) -> Option<PathBuf> {
        self.project_path
            .as_deref()
            .or(self.recent_projects.first().map(Path::new))
            .or(self.recent.first().map(Path::new))
            .and_then(Path::parent)
            .map(Path::to_path_buf)
    }

    fn save_project(&mut self, path: PathBuf) {
        let path = std::path::absolute(&path).unwrap_or(path);
        match project::save(&self.graph, &path) {
            Ok(()) => {
                let shown = path.to_string_lossy().to_string();
                files::remember_project(&mut self.recent_projects, &shown);
                self.project_path = Some(path);
                self.unsaved = false;
                self.notice = Some(format!("Projet enregistré : {shown}"));
            }
            Err(e) => self.error = Some(e),
        }
    }

    /// Remplace le pipeline affiché par celui du fichier. Les résultats ne sont pas
    /// enregistrés : le projet rouvert est à relancer.
    fn open_project(&mut self, path: PathBuf) -> Task<Message> {
        let path = std::path::absolute(&path).unwrap_or(path);
        let loaded = match project::open(&path) {
            Ok(l) => l,
            Err(e) => {
                self.error = Some(format!("{} : {e}", files::file_name(&path.to_string_lossy())));
                return Task::none();
            }
        };
        let mut warnings = loaded.warnings;

        // les CSV référencés, pour les colonnes et la page Données
        let paths: Vec<String> = loaded
            .graph
            .nodes
            .iter()
            .filter(|n| n.kind == BlockType::LoadCsv && !n.params.path.is_empty())
            .map(|n| n.params.path.clone())
            .collect();
        for p in paths {
            if self.datasets.contains_key(&p) {
                continue;
            }
            match DataInfo::load(&p) {
                Ok(info) => {
                    self.datasets.insert(p, info);
                }
                Err(e) => warnings.push(format!("CSV « {} » illisible : {e}.", files::file_name(&p))),
            }
        }

        self.graph = loaded.graph;
        self.guide_target = None;
        self.refit = false;
        self.selected = None;
        self.placing = None;
        self.library_pick = None;
        self.wiring = None;
        self.draft = Draft::default();
        self.node_runs.clear();
        self.live_losses.clear();
        self.journal.clear();
        self.journal_index.clear();
        self.run_panel = false;
        self.result = None;
        self.dirty = false;
        self.error = None;
        self.history.clear();
        self.trained_at = None;
        self.pending_records.clear();
        self.active_model = None;
        self.predict_inputs.clear();
        self.prediction = None;
        self.explained_row = None;
        self.page = Page::Editeur;

        let shown = path.to_string_lossy().to_string();
        files::remember_project(&mut self.recent_projects, &shown);
        self.project_path = Some(path);
        self.unsaved = false;
        self.notice = Some(match warnings.len() {
            0 => format!("Projet ouvert : {}", files::file_name(&shown)),
            n => {
                let more = if n > 3 { format!(" (+{} autres)", n - 3) } else { String::new() };
                let s = if n > 1 { "s" } else { "" };
                format!("Projet ouvert avec {n} avertissement{s} : {}{more}", warnings[..n.min(3)].join(" "))
            }
        });
        Task::done(Message::Fit)
    }

    // ---------- exports ----------

    pub fn target_name(&self) -> Option<String> {
        self.target_node().map(|n| n.params.target.clone()).filter(|t| !t.is_empty())
    }

    /// Le fichier du modèle affiché, et comment il a été obtenu.
    fn model_json(&self) -> Option<String> {
        self.result.as_deref()?.model_json(&self.graph, self.model_id()?).ok()
    }

    fn report_markdown(&self) -> Option<String> {
        let model = self.model_out();
        let validations = self.validations();
        let clusters = self.clusters_out();
        if model.is_none() && validations.is_empty() && clusters.is_none() {
            return None;
        }
        let mut s = format!("# Rapport Forge Lab · {}\n\n", self.project_name());
        if let Some(d) = self.data() {
            s += &format!("- Fichier : `{}` ({} lignes)\n", d.name, d.dataset.n_row());
        }
        if let Some(t) = self.target_name() {
            s += &format!("- Cible : {t}\n");
        }
        if let Some(m) = model {
            s += &self.model_markdown(m);
        } else if let Some((_, v)) = validations.first() {
            s += &format!("- Variables : {}\n", v.features.join(", "));
        }
        for (_, v) in &validations {
            s += &validation_markdown(v);
        }
        if let Some((_, c)) = clusters {
            s += &clusters_markdown(c);
        }
        if !self.history.is_empty() {
            s += "\n## Historique des exécutions\n\n| Essai | Modèle | Réglages | Normalisation | Fin | Score (vérification) | Autre mesure |\n|---|---|---|---|---|---|---|\n";
            for (i, r) in self.history.iter().enumerate() {
                s += &format!(
                    "| {} | {} | {} | {} | {} | {} | {} |\n",
                    i + 1,
                    match (r.searched, &r.validation) {
                        (true, _) => format!("{} (optimisé)", r.model),
                        (false, Some(_)) => format!("{} (validation croisée)", r.model),
                        (false, None) => r.model.to_string(),
                    },
                    r.settings_or_dash(),
                    if r.normalized { "Oui" } else { "Non" },
                    r.end(),
                    match &r.validation {
                        // pas une mesure sur les lignes de vérification : le dire
                        Some(v) => format!("{} {} (plis)", r.measure, runner::score_pm(v.scoring, v.mean, v.std)),
                        None => r.metrics.map_or("—".into(), |m| format!("{} {}", m.score_name(), fmt::num(m.score(), 3))),
                    },
                    r.metrics.map_or("—".into(), |m| {
                        let (n, v) = m.second();
                        format!("{n} {v}")
                    }),
                );
            }
        }
        Some(s)
    }

    /// Le modèle affiché : entraînement, scores, recherche éventuelle et poids.
    fn model_markdown(&self, m: &ModelOut) -> String {
        let mut s = format!("- Variables : {}\n", m.features.join(", "));
        s += &format!("- Epochs : {} (maximum {}, {})\n", m.epochs, m.max_epochs, m.stop.label());
        s += &format!("- Temps d'entraînement : {}\n", fmt::duration_ms(m.duration));
        s += &format!("- Modèle : {}\n", m.kind.title());
        if m.kind.has_penalty() || m.kind == BlockType::RidgeRegression {
            s += &format!("- Pénalité : {}\n", graph::penalty_text(m.penalty));
        }
        s += &format!("- {} (apprentissage) : {}\n", m.score_name(), fmt::num(m.train_score, 4));
        if let Some(e) = self.eval_out() {
            for (name, value) in e.metrics.all() {
                s += &format!("- {name} (vérification) : {value}\n");
            }
            if !e.classes.is_empty() && !e.classes.yes_no() {
                s += &classes_markdown(e);
            }
        }
        if let Some(search) = self.model_id().and_then(|id| self.result.as_deref()?.search(id)) {
            let scoring = search.report.scoring;
            s += &format!(
                "\n## Recherche des meilleurs paramètres\n\n- Meilleurs réglages : {}\n- {}, moyenne sur {} plis : {}\n- Découpage : {}\n- Combinaisons évaluées : {} sur {}{}\n{}\n| Réglages | {} (moyenne ± écart-type) |\n|---|---|\n",
                search.best_params(),
                search.score_name(),
                search.report.n_splits,
                runner::score_text(scoring, search.report.best_score),
                runner::split_text(search.report.split, search.report.n_splits),
                search.report.candidates.len(),
                search.report.n_candidates,
                if search.report.stopped_early { " (recherche arrêtée avant la fin)" } else { "" },
                search.refit_cut().map_or(String::new(), |s| format!("- {s}\n")),
                search.score_name(),
            );
            for c in &search.ranked {
                let score = match (c.score, &c.error) {
                    (Some((mean, std)), _) => runner::score_pm(scoring, mean, std),
                    (None, Some(e)) => format!("échec : {e}"),
                    (None, None) => "—".into(),
                };
                s += &format!("| {}{} | {score} |\n", c.params, if c.best { " (retenu)" } else { "" });
            }
        }
        if let Some(n) = &m.neighbors {
            s += &format!(
                "\n## Plus proches voisins\n\nChaque prédiction est le vote majoritaire des {} lignes d'apprentissage les plus proches (distance euclidienne), parmi {} lignes mémorisées.\n",
                n.k(),
                n.labels().len()
            );
        } else if let Some(t) = &m.tree {
            s += &format!("\n## Arbre de décision\n\n{}\n\n{}", views::tree_sentence(t), views::tree_outline(m));
        } else if !m.class_weights.is_empty() {
            // une colonne par réponse ; le softmax ne compare que des écarts entre elles
            let columns: Vec<(Vec<f32>, f32)> = m.learned.iter().filter_map(|c| m.leaning(*c)).collect();
            s += "\n## Poids appris, par réponse\n\nÉcart à la moyenne des réponses : un poids positif avantage la réponse quand la variable augmente.\n\n| Variable |";
            s += &m.learned.iter().map(|c| format!(" {} |", md(&m.classes.label(*c)))).collect::<String>();
            s += &format!("\n|---|{}\n", "---|".repeat(columns.len()));
            let line = |name: &str, v: &dyn Fn(&(Vec<f32>, f32)) -> f32| {
                format!("| {} |{}\n", md(name), columns.iter().map(|c| format!(" {} |", fmt::num(v(c), 3))).collect::<String>())
            };
            for (j, f) in m.features.iter().enumerate() {
                s += &line(f, &|c| c.0[j]);
            }
            s += &line("(biais)", &|c| c.1);
        } else {
            s += if m.is_classifier() { "\n## Poids appris (logit)\n\n" } else { "\n## Poids appris\n\n" };
            if m.is_classifier() && !m.classes.yes_no() {
                s += &format!("Un poids positif favorise « {} », un poids négatif « {} ».\n\n", m.classes.label(1.0), m.classes.label(0.0));
            }
            s += "| Variable | Poids |\n|---|---|\n";
            for (f, w) in m.features.iter().zip(&m.weights) {
                s += &format!("| {f} | {} |\n", fmt::num(*w, 3));
            }
            s += &format!("| (biais) | {} |\n", fmt::num(m.bias, 3));
        }
        s
    }
}

/// Un texte dans une case de tableau Markdown.
fn md(s: &str) -> String {
    s.replace('|', "\\|").replace(['\n', '\r'], " ")
}

/// Section du rapport pour plusieurs classes : toutes les mesures, puis les confusions, en
/// grille tant qu'elle se lit.
fn classes_markdown(e: &runner::EvalOut) -> String {
    let name = |c: f32| md(&e.classes.label(c));
    let mut s = "\n## Réponse par réponse\n\n| Réponse | Précision | Rappel | F1 | Lignes vérifiées |\n|---|---|---|---|---|\n".to_string();
    for c in e.scores() {
        let of = |v: f32, n: usize| if n == 0 { "—".into() } else { fmt::num(v, 3) };
        s += &format!("| {} | {} | {} | {} | {} |\n", name(c.class), of(c.precision, c.predicted), of(c.recall, c.support), of(c.f1, c.support + c.predicted), c.support);
    }
    let Some(m) = &e.matrix else { return s };
    if m.classes.len() <= charts::MATRIX_CLASSES {
        s += "\n## Réel (lignes) et prédit (colonnes)\n\n| |";
        s += &m.classes.iter().map(|c| format!(" {} |", name(*c))).collect::<String>();
        s += &format!("\n|---|{}\n", "---|".repeat(m.classes.len()));
        for (c, counts) in m.classes.iter().zip(&m.counts) {
            s += &format!("| {} |{}\n", name(*c), counts.iter().map(|n| format!(" {n} |")).collect::<String>());
        }
    } else {
        s += "\n## Confusions\n\n| Réel | Prédit | Lignes |\n|---|---|---|\n";
        for (real, predicted, n) in e.confusions() {
            s += &format!("| {} | {} | {n} |\n", name(real), name(predicted));
        }
    }
    s
}

/// Section du rapport pour une « Validation croisée » : la moyenne, puis chaque pli.
fn validation_markdown(v: &runner::ValidationOut) -> String {
    let r = &v.report;
    let part = v.share_name();
    let mut s = format!(
        "\n## Validation croisée · {}\n\n- Réglages : {}\n- {}, moyenne ± écart-type : {}\n- Découpage : {}\n- Temps de calcul : {}\n",
        v.model.title(),
        v.settings,
        v.score_name(),
        v.score(),
        runner::split_text(r.split, r.n_splits),
        fmt::duration_ms(v.duration),
    );
    if let Some(cut) = v.cut() {
        s += &format!("- {cut}\n");
    }
    s += &format!(
        "\n| Pli | Score | Lignes apprises | Lignes notées |{}\n|---|---|---|---|{}\n",
        part.as_ref().map_or(String::new(), |p| format!(" {} |", md(p))),
        if part.is_some() { "---|" } else { "" },
    );
    for (i, fold) in r.folds.iter().enumerate() {
        s += &format!("| {} | {} | {} | {} |", i + 1, runner::score_text(r.scoring, fold.score), fold.n_train, fold.n_test);
        if let Some(share) = fold.positive_share {
            s += &format!(" {} % |", fmt::num(share * 100.0, 1));
        }
        s += "\n";
    }
    s
}

fn save_file(name: &'static str, content: String) -> Task<Message> {
    file_dialog(move |dialog| dialog.set_file_name(name).save_file()).map(move |handle| {
        let Some(handle) = handle else { return Message::Exported(Err(String::new())) };
        let path = handle.path().to_path_buf();
        Message::Exported(
            std::fs::write(&path, &content).map(|_| path.to_string_lossy().to_string()).map_err(|e| e.to_string()),
        )
    })
}

/// Ouvre un sélecteur de fichiers (asynchrone : l'interface reste réactive).
///
/// Le sélecteur n'est pas rattaché à la fenêtre : rfd l'affiche depuis un thread
/// à part, et Windows refuse alors un propriétaire appartenant au thread principal
/// (le dialogue ne s'ouvre pas du tout).
fn file_dialog<F, Fut, T>(build: F) -> Task<T>
where
    F: FnOnce(rfd::AsyncFileDialog) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    Task::future(build(rfd::AsyncFileDialog::new()))
}

/// Le sélecteur de CSV, ouvert dans `dir`.
fn pick_csv(dir: Option<PathBuf>) -> Task<Option<PathBuf>> {
    file_dialog(move |dialog| {
        let dialog = dialog.add_filter("CSV", &["csv", "txt"]).set_title("Choisir un fichier CSV");
        match dir {
            Some(d) => dialog.set_directory(d),
            None => dialog,
        }
        .pick_file()
    })
    .map(|f| f.map(|h| h.path().to_path_buf()))
}

pub type El<'a> = Element<'a, Message>;

#[cfg(test)]
mod tests {
    use super::*;
    use ml::model::model::Model;
    use ml::pipelines::block::DATASET;

    // ---------- parcours guidé ----------

    #[test]
    fn a_dropped_file_leads_to_a_trained_model_in_three_clicks() {
        let mut app = App::init();
        send(&mut app, Message::FileDropped(text_csv("forge_main_guide.csv").into()));
        assert!(app.page == Page::Donnees && app.guiding() && app.guide_plan().is_none());
        let _ = views::view(&app);
        // rien à entraîner : on ne fait plus semblant d'être prêt
        assert_ne!(app.status().0, "Prêt");
        send(&mut app, Message::Nav(Page::Editeur));
        let _ = views::view(&app);
        send(&mut app, Message::Launch);
        assert!(!app.is_running() && app.page == Page::Donnees);

        send(&mut app, Message::ToggleFeature("pays".into(), false));
        send(&mut app, Message::SetTarget("y".into()));
        assert_eq!(app.guide_plan().unwrap().unwrap().texts, ["ville"]);
        let _ = views::view(&app);
        send(&mut app, Message::BuildGuide(false));
        assert!(app.page == Page::Editeur && !app.guiding() && app.issues().is_empty(), "{:?}", app.issues());
        assert_eq!(excluded(&app), ["pays"]);
        assert_eq!(app.target_name().as_deref(), Some("y"));
        launch_sync(&mut app);
        let _ = views::view(&app);

        // le formulaire demande la ville, pas trois colonnes 0 / 1
        let m = app.model_out().unwrap();
        let (name, options) = m.text_inputs().remove(0);
        assert_eq!((name.as_str(), options.len()), ("ville", 3));
        let nice = options.iter().find(|o| o.label == "Nice").unwrap().feature;
        let chosen = |app: &App| options.iter().filter(|o| app.predict_inputs[o.feature] == "1").map(|o| o.label.clone()).collect::<Vec<_>>();
        assert_eq!(chosen(&app).len(), 1);
        send(&mut app, Message::PredictCategory(nice));
        assert_eq!(chosen(&app), ["Nice"]);
        let a = app.model_out().unwrap().features.iter().position(|f| f == "a").unwrap();
        send(&mut app, Message::PredictInput(a, "4".into()));
        send(&mut app, Message::Predict);
        // même réponse que le modèle exporté, interrogé avec la ligne d'origine
        let file = app.model_out().unwrap().file.clone().unwrap();
        let row = file.row(&HashMap::from([("a".to_string(), "4".to_string()), ("ville".to_string(), "Nice".to_string())])).unwrap();
        assert_eq!(app.prediction.as_ref().unwrap().value, ml::model::model::Model::predict(&file.build().unwrap(), &[row]).unwrap()[0]);
    }

    #[test]
    fn the_guide_explains_an_unusable_target_and_builds_nothing() {
        let mut app = App::init();
        let path = std::env::temp_dir().join("forge_main_guide_refused.csv");
        std::fs::write(&path, format!("ville,y\n{}", rows(12, |i| format!("client{i},{i}")))).unwrap();
        send(&mut app, Message::FileDropped(path));
        // un texte différent sur chaque ligne
        send(&mut app, Message::SetTarget("ville".into()));
        assert!(app.guide_plan().unwrap().is_err());
        let _ = views::view(&app);
        send(&mut app, Message::BuildGuide(true));
        assert!(app.guiding() && !app.is_running());
    }

    /// Trois groupes nets selon `a` ; une ligne sur neuf contredit la règle.
    fn groups(name: &str, labels: &[&str]) -> PathBuf {
        let n = labels.len();
        let line = |i: usize| {
            let g = i % n;
            format!("{},{},{},{}\n", g * 10 + i % 7, i % 5, ["France", "Italie"][i % 2], labels[if i % 9 == 4 { (g + 1) % n } else { g }])
        };
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, format!("a,b,pays,y\n{}", (0..40 * n).map(line).collect::<String>())).unwrap();
        path
    }

    /// Après un modèle à trois textes, un nouveau fichier 0 / 1 : rien de l'ancien ne reste.
    #[test]
    fn a_new_yes_no_file_after_three_texts_leaves_no_old_class_behind() {
        let mut app = App::init();
        send(&mut app, Message::FileDropped(groups("forge_main_stale_texts.csv", &["tulipe", "lys", "rose"])));
        send(&mut app, Message::SetTarget("y".into()));
        send(&mut app, Message::GuideCategory(true));
        send(&mut app, Message::BuildGuide(false));
        let id = app.graph.first(BlockType::is_model).unwrap();
        let n = app.graph.node_mut(id).unwrap();
        (n.kind, n.params) = (BlockType::LogisticRegression, graph::Params { lr: 0.5, epochs: 300, ..graph::Params::for_kind(BlockType::LogisticRegression) });
        launch_sync(&mut app);
        app.page = Page::Resultats;
        send(&mut app, Message::Predict);
        send(&mut app, Message::ExplainRow(0));
        send(&mut app, Message::PickWeightClass(2.0));
        let _ = views::view(&app);
        assert_eq!(app.prediction.as_ref().unwrap().chances.len(), 3);

        // même colonnes, réponse 0 / 1, et un autre modèle
        let path = std::env::temp_dir().join("forge_main_stale_yes_no.csv");
        let rows: String = (0..120).map(|i| format!("{},{},{},{}\n", i % 30, i % 5, ["France", "Italie"][i % 2], u8::from(i % 30 >= 15))).collect();
        std::fs::write(&path, format!("a,b,pays,y\n{rows}")).unwrap();
        let load = app.graph.first(|k| k == BlockType::LoadCsv).unwrap();
        app.graph.node_mut(load).unwrap().params.path = path.to_string_lossy().to_string();
        let n = app.graph.node_mut(id).unwrap();
        (n.kind, n.params) = (BlockType::KNearestNeighbors, graph::Params::for_kind(BlockType::KNearestNeighbors));
        launch_sync(&mut app);
        let m = app.model_out().unwrap();
        assert!(m.classes.yes_no() && app.eval_out().unwrap().classes.yes_no());
        // une prédiction de l'ancien modèle ne doit pas rester affichée avec ses trois classes
        assert!(app.prediction.as_ref().is_none_or(|p| p.chances.len() == 2));
        assert!(app.explained_row.as_ref().is_none_or(|r| r.prediction.chances.len() == 2));
        for page in [Page::Resultats, Page::Donnees, Page::Essais, Page::Editeur] {
            app.page = page;
            let _ = views::view(&app);
        }
        app.page = Page::Resultats;
        send(&mut app, Message::Predict);
        send(&mut app, Message::ExplainRow(0));
        let _ = views::view(&app);
        assert_eq!(app.prediction.as_ref().unwrap().chances.len(), 2);
        let md = app.report_markdown().unwrap();
        assert!(!["tulipe", "lys", "rose", "Réponse par réponse"].iter().any(|w| md.contains(w)), "{md}");
    }

    /// Du fichier déposé au rapport : aucun écran ne dit « oui » ou « non » d'une autre réponse.
    #[test]
    fn any_classes_go_from_the_file_to_the_report() {
        const ELEVEN: [&str; 11] = ["20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30"];
        for (name, labels) in [("texte", &["tulipe", "lys | blanc", "rose"][..]), ("nombres", &["3", "7", "10"]), ("deux", &["Paris", "Lyon"]), ("onze", &ELEVEN)] {
            for kind in [BlockType::LogisticRegression, BlockType::KNearestNeighbors, BlockType::ClassificationTree] {
                let what = format!("{name} {}", kind.title());
                let mut app = App::init();
                send(&mut app, Message::FileDropped(groups(&format!("forge_main_groups_{name}_{}.csv", kind.key()), labels)));
                send(&mut app, Message::SetTarget("y".into()));
                send(&mut app, Message::GuideCategory(true));
                let _ = views::view(&app);
                send(&mut app, Message::BuildGuide(false));
                let id = app.graph.first(BlockType::is_model).unwrap();
                let n = app.graph.node_mut(id).unwrap();
                (n.kind, n.params) = (kind, graph::Params { lr: 0.5, epochs: 400, ..graph::Params::for_kind(kind) });
                let select = app.target_node().unwrap().id;
                assert!(app.target_choices(select).contains(&"y".to_string()));
                launch_sync(&mut app);
                for id in app.graph.nodes.iter().map(|n| n.id).collect::<Vec<_>>() {
                    send(&mut app, Message::Select(Some(id)));
                    let _ = views::view(&app);
                }

                app.page = Page::Resultats;
                app.show_details = true;
                send(&mut app, Message::Predict);
                let p = app.prediction.clone().unwrap();
                assert!(p.chances.len() == labels.len() && p.why.is_some() && p.chances.is_sorted_by(|a, b| a.1 >= b.1), "{what}");
                assert!((p.chances.iter().map(|c| c.1).sum::<f32>() - 1.0).abs() < 1e-4);
                let e = app.eval_out().unwrap().clone();
                for i in 0..e.y_pred.len() {
                    send(&mut app, Message::ExplainRow(i));
                    assert_eq!(app.explained_row.as_ref().unwrap().prediction.chances[0].0, e.y_pred[i], "{what}");
                }
                send(&mut app, Message::ShowErrors(true));
                let last = *app.model_out().unwrap().learned.last().unwrap();
                send(&mut app, Message::PickWeightClass(last));
                let _ = views::view(&app);
                // une classe d'un autre modèle : on retombe sur une classe connue
                send(&mut app, Message::PickWeightClass(99.0));
                let _ = views::view(&app);

                let md = app.report_markdown().unwrap();
                assert!(md.contains("## Réponse par réponse") && md.contains("F1 moyen"), "{md}");
                assert_eq!(md.contains("## Confusions"), labels.len() > charts::MATRIX_CLASSES, "{md}");
                assert_eq!(md.contains("## Poids appris, par réponse"), kind == BlockType::LogisticRegression && labels.len() > 2, "{md}");
                assert!(!md.contains("oui"), "{md}");
                // un tableau dont les lignes n'ont pas le même nombre de cases est illisible
                for table in md.split("\n\n").filter(|t| t.starts_with('|')) {
                    let cells = |l: &str| l.replace("\\|", "").matches('|').count();
                    let widths: Vec<usize> = table.lines().take_while(|l| l.starts_with('|')).map(cells).collect();
                    assert!(widths.iter().all(|w| *w == widths[0]), "{table}");
                }
                for page in [Page::Donnees, Page::Essais, Page::Editeur] {
                    app.page = page;
                    let _ = views::view(&app);
                }
            }
        }
    }

    /// Une app entraînée par le parcours guidé, `kind` à la place du modèle proposé.
    fn trained(file: PathBuf, kind: BlockType) -> App {
        let mut app = App::init();
        send(&mut app, Message::FileDropped(file));
        send(&mut app, Message::SetTarget("y".into()));
        send(&mut app, Message::GuideCategory(true));
        send(&mut app, Message::BuildGuide(false));
        let id = app.graph.first(BlockType::is_model).unwrap();
        let n = app.graph.node_mut(id).unwrap();
        (n.kind, n.params) = (kind, graph::Params { lr: 0.5, epochs: 100, ..graph::Params::for_kind(kind) });
        launch_sync(&mut app);
        app
    }

    #[test]
    fn the_sign_of_the_weights_is_explained_under_their_header() {
        let app = trained(groups("forge_main_sign_two_names.csv", &["Paris", "Lyon"]), BlockType::LogisticRegression);
        let md = app.report_markdown().unwrap();
        let (header, sentence) = (md.find("## Poids appris (logit)").unwrap(), md.find("Un poids positif favorise « Paris »").unwrap());
        assert!(header < sentence && md[header..sentence].lines().count() <= 3, "{md}");
        assert!(md[sentence..].contains("| Variable | Poids |"), "{md}");
    }

    /// Ce que montre Forge Lab (réponse, probabilités, vote, trajet, fond du plan, courbes)
    /// est la réponse du modèle du moteur, y compris à égalité et avec des classes éparses.
    #[test]
    fn what_forge_lab_shows_is_the_models_answer_even_on_a_tie() {
        // trois lignes identiques par abscisse, 10, 3 et 7 : des égalités partout
        let rows: String = (0..150).map(|i| format!("{},{},{}\n", i / 3, (i / 3) % 4, [10, 3, 7][i % 3])).collect();
        let path = std::env::temp_dir().join("forge_main_ties_3_7_10.csv");
        std::fs::write(&path, format!("a,b,y\n{rows}")).unwrap();
        let yes_no: String = (0..120).map(|i| format!("{},{},{}\n", i / 2, (i / 2) % 4, i % 2)).collect();
        let yes_no_path = std::env::temp_dir().join("forge_main_ties_0_1.csv");
        std::fs::write(&yes_no_path, format!("a,b,y\n{yes_no}")).unwrap();
        let cases = [(BlockType::LogisticRegression, 1), (BlockType::KNearestNeighbors, 2), (BlockType::KNearestNeighbors, 3), (BlockType::ClassificationTree, 1)];
        for (file, multi) in [(&path, true), (&yes_no_path, false)] {
            for (kind, k) in cases {
                let what = format!("{} k = {k} {}", kind.title(), if multi { "3/7/10" } else { "0/1" });
                let mut app = App::init();
                send(&mut app, Message::FileDropped(file.clone()));
                send(&mut app, Message::SetTarget("y".into()));
                send(&mut app, Message::GuideCategory(true));
                send(&mut app, Message::BuildGuide(false));
                let id = app.graph.first(BlockType::is_model).unwrap();
                let n = app.graph.node_mut(id).unwrap();
                (n.kind, n.params) = (kind, graph::Params { lr: 0.5, epochs: 50, k, ..graph::Params::for_kind(kind) });
                launch_sync(&mut app);
                app.page = Page::Resultats;
                let (m, e) = (app.model_out().unwrap().clone(), app.eval_out().unwrap().clone());
                let engine = m.file.as_ref().unwrap().build().unwrap();
                let mut ties = 0;
                for (i, x) in e.x_test.iter().enumerate() {
                    send(&mut app, Message::ExplainRow(i));
                    let _ = views::view(&app);
                    let p = app.explained_row.as_ref().unwrap().prediction.clone();
                    let raw = [m.unscaled(x)];
                    let (answer, proba) = (engine.predict(&raw).unwrap()[0], engine.predict_class_proba(&raw).unwrap().unwrap().remove(0));
                    assert_eq!((p.chances[0].0, e.y_pred[i]), (answer, answer), "{what} ligne {i} {:?}", p.chances);
                    // 0 / 1 : la probabilité du « oui », comme avant
                    let value = if multi { answer } else { proba[1] };
                    assert_eq!(p.value, value, "{what}");
                    for (class, share) in &p.chances {
                        assert_eq!(*share, proba[m.learned.iter().position(|c| c == class).unwrap()], "{what}");
                    }
                    ties += usize::from(p.chances[1].1 == p.chances[0].1);
                    match p.why.unwrap() {
                        runner::Why::Votes(v) => {
                            assert_eq!(v.chances, p.chances, "{what}");
                            assert_eq!(v.voters.iter().filter(|v| v.class == answer).count() as f32 / k as f32, p.chances[0].1, "{what}");
                        }
                        runner::Why::Path(t) => assert_eq!(t.shares, p.chances, "{what}"),
                        runner::Why::Lean(l) => assert_eq!((l.class, &l.chances), (answer, &p.chances), "{what}"),
                        runner::Why::Push(push) => assert_eq!(push.total() > 0.0, answer == 1.0, "{what}"),
                        runner::Why::Sum(_) => panic!("{what}"),
                    }
                    // le fond du plan des voisins
                    if let Some(n) = &m.neighbors {
                        let b = &n.ballots(std::slice::from_ref(x)).unwrap()[0];
                        assert_eq!(n.classes()[b.leader()], answer, "{what}");
                    }
                }
                // un vote de 3 voisins entre deux classes ne peut pas être à égalité
                assert!(kind == BlockType::LogisticRegression || (!multi && k == 3) || ties > 0, "{what} : aucune égalité");
                let runner::Metrics::Classification { accuracy, .. } = e.metrics else { panic!() };
                for (curve, at) in [(&e.k_curve, k), (&e.depth_curve, m.tree.as_ref().map_or(1, |t| t.depth()))] {
                    if let Some(c) = curve {
                        assert!((c.test[at - 1] - accuracy).abs() < 1e-6 && (c.train[at - 1] - m.train_score).abs() < 1e-6, "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_choice_between_a_category_and_a_number_is_kept_for_its_column_only() {
        let mut app = App::init();
        send(&mut app, Message::FileDropped(groups("forge_main_guide_choice.csv", &["3", "7", "10"])));
        send(&mut app, Message::SetTarget("y".into()));
        let kind = |app: &App| app.guide_plan().unwrap().unwrap().kind;
        assert_eq!(kind(&app), BlockType::LogisticRegression);
        send(&mut app, Message::GuideCategory(false));
        assert_eq!(kind(&app), BlockType::MultipleRegression);
        send(&mut app, Message::SetTarget("y".into()));
        assert_eq!(kind(&app), BlockType::MultipleRegression);
        send(&mut app, Message::SetTarget("b".into()));
        assert!(app.guide_category.is_none() && kind(&app) == BlockType::LogisticRegression);
        let _ = views::view(&app);
    }

    #[test]
    fn a_new_file_forgets_the_choice_between_a_category_and_a_number() {
        let mut app = App::init();
        send(&mut app, Message::FileDropped(groups("forge_main_choice_a.csv", &["3", "7", "10"])));
        send(&mut app, Message::SetTarget("y".into()));
        send(&mut app, Message::GuideCategory(false));
        let kind = |app: &App| app.guide_plan().unwrap().unwrap().kind;
        assert_eq!(kind(&app), BlockType::MultipleRegression);
        // une autre colonne « y », dans un autre fichier
        send(&mut app, Message::FileDropped(groups("forge_main_choice_b.csv", &["2", "4", "8"])));
        assert_eq!(app.guide_category, None);
        send(&mut app, Message::SetTarget("y".into()));
        assert_eq!(kind(&app), BlockType::LogisticRegression);
        // le même fichier, déposé à nouveau : un nouveau départ aussi
        send(&mut app, Message::GuideCategory(false));
        send(&mut app, Message::FileDropped(groups("forge_main_choice_b.csv", &["2", "4", "8"])));
        assert_eq!(app.guide_category, None);
    }

    #[test]
    fn a_text_target_survives_reloading_its_file() {
        let path = text_csv("forge_main_text_target.csv");
        let mut app = App::init();
        send(&mut app, Message::FileDropped(path.clone().into()));
        send(&mut app, Message::SetTarget("ville".into()));
        send(&mut app, Message::BuildGuide(false));
        assert_eq!(app.target_name().as_deref(), Some("ville"));
        send(&mut app, Message::FileDropped(path.into()));
        assert_eq!(app.target_name().as_deref(), Some("ville"));
        assert!(app.issues().is_empty(), "{:?}", app.issues());
    }

    #[test]
    fn an_unreadable_file_leaves_no_empty_block() {
        let path = std::env::temp_dir().join("forge_main_guide_bad.csv");
        std::fs::write(&path, "a,b\n1\n").unwrap();
        let mut app = App::init();
        send(&mut app, Message::FileDropped(path));
        assert!(app.error.is_some() && app.graph.nodes.is_empty());
    }

    #[test]
    fn a_file_dropped_on_an_existing_pipeline_keeps_it() {
        let mut app = app("forge_main_guide_keep.csv");
        send(&mut app, Message::FileDropped(text_csv("forge_main_guide_keep2.csv").into()));
        assert!(app.page == Page::Editeur && app.graph.nodes.len() == 6);
    }

    #[test]
    fn empty_cells_do_not_hide_the_mean() {
        let path = std::env::temp_dir().join("forge_main_mean.csv");
        std::fs::write(&path, "a,y\n1,2\n,3\n3,4\n").unwrap();
        let d = DataInfo::load(&path.to_string_lossy()).unwrap();
        assert_eq!(d.mean_of("a"), Some(2.0));
        assert_eq!(d.hist[0].iter().sum::<u32>(), 2);
    }

    // ---------- text_is_encoded / ToggleFeature ----------

    /// a numérique, ville et pays texte, y cible.
    fn text_csv(name: &str) -> String {
        let mut s = String::from("a,ville,pays,y\n");
        for i in 0..12 {
            let ville = ["Paris", "Lyon", "Nice"][i % 3];
            let pays = ["France", "Italie"][i % 2];
            s.push_str(&format!("{i},{ville},{pays},{}\n", 2 * i));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    /// Une app avec la démo (« Charger CSV » → « Choisir la cible »), fichier chargé.
    fn app(name: &str) -> App {
        let path = text_csv(name);
        let mut app = App::init();
        app.datasets.insert(path.clone(), DataInfo::load(&path).unwrap());
        app.graph = Graph::demo(path, "y".into());
        app
    }

    fn load_id(app: &App) -> usize {
        app.load_node().unwrap().id
    }

    /// Ajoute « Encoder le texte » entre « Charger CSV » et « Choisir la cible ».
    fn wire_encoder(app: &mut App) -> usize {
        let load = load_id(app);
        let select = app.graph.first(|k| k == BlockType::SelectTarget).unwrap();
        let enc = app.graph.add(BlockType::OneHotEncode, Point::new(0.0, 0.0));
        app.graph.connect(load, DATASET, enc, DATASET).unwrap();
        app.graph.connect(enc, DATASET, select, DATASET).unwrap();
        enc
    }

    fn excluded(app: &App) -> Vec<String> {
        app.load_node().unwrap().params.excluded.clone()
    }

    #[test]
    fn text_is_encoded_is_false_without_encoder() {
        let app = app("forge_main_enc_none.csv");
        assert!(!app.text_is_encoded(load_id(&app)));
    }

    #[test]
    fn text_is_encoded_ignores_an_unconnected_encoder() {
        let mut app = app("forge_main_enc_loose.csv");
        app.graph.add(BlockType::OneHotEncode, Point::new(0.0, 0.0));
        assert!(!app.text_is_encoded(load_id(&app)));
    }

    #[test]
    fn text_is_encoded_is_true_when_wired_downstream() {
        let mut app = app("forge_main_enc_wired.csv");
        wire_encoder(&mut app);
        assert!(app.text_is_encoded(load_id(&app)));
    }

    #[test]
    fn text_is_encoded_is_per_load_block() {
        let mut app = app("forge_main_enc_other.csv");
        let load = load_id(&app);
        let other = app.graph.add(BlockType::LoadCsv, Point::new(0.0, 0.0));
        let enc = app.graph.add(BlockType::OneHotEncode, Point::new(0.0, 0.0));
        let select = app.graph.add(BlockType::SelectTarget, Point::new(0.0, 0.0));
        app.graph.connect(other, DATASET, enc, DATASET).unwrap();
        app.graph.connect(enc, DATASET, select, DATASET).unwrap();
        assert!(!app.text_is_encoded(load));
        assert!(app.text_is_encoded(other));
    }

    #[test]
    fn toggle_text_without_encoder_is_always_allowed() {
        let mut app = app("forge_main_toggle_noenc.csv");
        let _ = app.update(Message::ToggleFeature("ville".into(), false));
        let _ = app.update(Message::ToggleFeature("pays".into(), false));
        assert_eq!(excluded(&app), ["ville", "pays"]);
        assert!(app.notice.is_none());
    }

    #[test]
    fn toggle_last_numeric_without_encoder_is_refused() {
        // sans encodeur, les colonnes de texte ne comptent pas : « a » est la seule variable
        let mut app = app("forge_main_toggle_last.csv");
        let _ = app.update(Message::ToggleFeature("a".into(), false));
        assert!(excluded(&app).is_empty());
        assert!(app.notice.is_some());
    }

    #[test]
    fn toggle_numeric_with_encoder_counts_text_columns() {
        let mut app = app("forge_main_toggle_enc.csv");
        wire_encoder(&mut app);
        let _ = app.update(Message::ToggleFeature("a".into(), false));
        assert_eq!(excluded(&app), ["a"]);
        assert!(app.notice.is_none());
    }

    #[test]
    fn toggle_with_encoder_keeps_at_least_one_variable() {
        let mut app = app("forge_main_toggle_guard.csv");
        wire_encoder(&mut app);
        let _ = app.update(Message::ToggleFeature("a".into(), false));
        let _ = app.update(Message::ToggleFeature("ville".into(), false));
        assert_eq!(excluded(&app), ["a", "ville"]);
        // « pays » est la dernière variable
        let _ = app.update(Message::ToggleFeature("pays".into(), false));
        assert_eq!(excluded(&app), ["a", "ville"]);
        assert!(app.notice.is_some());
    }

    #[test]
    fn toggle_twice_does_not_duplicate_the_exclusion() {
        let mut app = app("forge_main_toggle_dup.csv");
        let _ = app.update(Message::ToggleFeature("ville".into(), false));
        let _ = app.update(Message::ToggleFeature("ville".into(), false));
        assert_eq!(excluded(&app), ["ville"]);

        wire_encoder(&mut app);
        let _ = app.update(Message::ToggleFeature("pays".into(), false));
        let _ = app.update(Message::ToggleFeature("pays".into(), false));
        assert_eq!(excluded(&app), ["ville", "pays"]);
    }

    #[test]
    fn toggle_text_back_on_removes_the_exclusion() {
        let mut app = app("forge_main_toggle_on.csv");
        wire_encoder(&mut app);
        let _ = app.update(Message::ToggleFeature("ville".into(), false));
        let _ = app.update(Message::ToggleFeature("ville".into(), true));
        assert!(excluded(&app).is_empty());
    }

    #[test]
    fn text_columns_for_counts_distinct_values_after_exclusion() {
        let mut app = app("forge_main_text_for.csv");
        let enc = wire_encoder(&mut app);
        assert_eq!(app.text_columns_for(enc), [("ville".to_string(), 3), ("pays".to_string(), 2)]);
        let _ = app.update(Message::ToggleFeature("pays".into(), false));
        assert_eq!(app.text_columns_for(enc), [("ville".to_string(), 3)]);
    }

    // ---------- encodeur à moitié branché, plusieurs cibles ----------

    #[test]
    fn half_wired_encoder_does_not_count() {
        // Charger → Encoder, mais « Choisir la cible » reste relié directement au fichier
        let mut app = app("forge_main_half_wired.csv");
        let load = load_id(&app);
        let enc = app.graph.add(BlockType::OneHotEncode, Point::new(0.0, 0.0));
        app.graph.connect(load, DATASET, enc, DATASET).unwrap();
        assert!(!app.text_is_encoded(load));

        // les colonnes de texte ne comptent pas : « a » reste la dernière variable
        let _ = app.update(Message::ToggleFeature("a".into(), false));
        assert!(excluded(&app).is_empty());
        assert!(app.notice.is_some());
    }

    #[test]
    fn text_is_encoded_requires_every_target_to_go_through_an_encoder() {
        let mut app = app("forge_main_two_selects.csv");
        let load = load_id(&app);
        // la démo garde Charger → Choisir la cible ; on ajoute Charger → Encoder → 2e cible
        let enc = app.graph.add(BlockType::OneHotEncode, Point::new(0.0, 0.0));
        let select2 = app.graph.add(BlockType::SelectTarget, Point::new(0.0, 0.0));
        app.graph.node_mut(select2).unwrap().params.target = "y".into();
        app.graph.connect(load, DATASET, enc, DATASET).unwrap();
        app.graph.connect(enc, DATASET, select2, DATASET).unwrap();
        assert!(!app.text_is_encoded(load));

        // la première cible passe aussi par un encodeur : maintenant oui
        let select1 = app.graph.first(|k| k == BlockType::SelectTarget).unwrap();
        let enc1 = app.graph.add(BlockType::OneHotEncode, Point::new(0.0, 0.0));
        app.graph.connect(load, DATASET, enc1, DATASET).unwrap();
        app.graph.connect(enc1, DATASET, select1, DATASET).unwrap();
        assert!(app.text_is_encoded(load));
    }

    // ---------- colonnes de texte qui ne produisent rien ----------

    /// Écrit `content` dans un fichier temporaire, charge la démo dessus, branche l'encodeur.
    fn encoded_app(name: &str, content: &str, target: &str) -> App {
        let path = std::env::temp_dir().join(name).to_string_lossy().to_string();
        std::fs::write(&path, content).unwrap();
        let mut app = App::init();
        app.datasets.insert(path.clone(), DataInfo::load(&path).unwrap());
        app.graph = Graph::demo(path, target.into());
        wire_encoder(&mut app);
        app
    }

    fn rows(n: usize, line: impl Fn(usize) -> String) -> String {
        (0..n).map(line).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn constant_text_column_does_not_count_as_a_variable() {
        let content = format!("a,pays,y\n{}", rows(12, |i| format!("{i},France,{}", 2 * i)));
        let mut app = encoded_app("forge_main_const_text.csv", &content, "y");
        assert!(app.text_is_encoded(load_id(&app)));

        let _ = app.update(Message::ToggleFeature("a".into(), false));
        assert!(excluded(&app).is_empty());
        assert!(app.notice.is_some());

        // la colonne constante elle-même peut toujours être retirée
        app.notice = None;
        let _ = app.update(Message::ToggleFeature("pays".into(), false));
        assert_eq!(excluded(&app), ["pays"]);
        assert!(app.notice.is_none());
    }

    #[test]
    fn too_many_categories_column_does_not_count_as_a_variable() {
        let content = format!("a,id,y\n{}", rows(60, |i| format!("{i},id{i},{}", 2 * i)));
        let mut app = encoded_app("forge_main_many_text.csv", &content, "y");

        let _ = app.update(Message::ToggleFeature("a".into(), false));
        assert!(excluded(&app).is_empty());
        assert!(app.notice.is_some());

        app.notice = None;
        let _ = app.update(Message::ToggleFeature("id".into(), false));
        assert_eq!(excluded(&app), ["id"]);
        assert!(app.notice.is_none());
    }

    #[test]
    fn all_empty_text_column_does_not_count_as_a_variable() {
        // un fichier ne peut pas donner une colonne texte vide (elle serait numérique) :
        // on remplace le dataset chargé
        let content = format!("a,y\n{}", rows(3, |i| format!("{i},{}", 2 * i)));
        let mut app = encoded_app("forge_main_empty_text.csv", &content, "y");
        let path = app.load_node().unwrap().params.path.clone();
        app.datasets.get_mut(&path).unwrap().dataset = Dataset::with_text_columns(
            vec!["a".into(), "y".into()],
            vec![vec![0.0, 0.0], vec![1.0, 2.0], vec![2.0, 4.0]],
            vec![ml::input_treat::dataset::TextColumn::new("vide".into(), vec![String::new(); 3])],
        )
        .unwrap();

        let _ = app.update(Message::ToggleFeature("a".into(), false));
        assert!(excluded(&app).is_empty());
        assert!(app.notice.is_some());

        app.notice = None;
        let _ = app.update(Message::ToggleFeature("vide".into(), false));
        assert_eq!(excluded(&app), ["vide"]);
        assert!(app.notice.is_none());
    }

    #[test]
    fn text_target_does_not_count_as_a_variable() {
        // cible = « ville » (texte) : features numériques a et y, ville ne compte pas
        let content = format!(
            "a,ville,y\n{}",
            rows(12, |i| format!("{i},{},{}", ["Paris", "Lyon", "Nice"][i % 3], 2 * i))
        );
        let mut app = encoded_app("forge_main_text_target.csv", &content, "ville");
        assert!(app.text_is_encoded(load_id(&app)));

        let _ = app.update(Message::ToggleFeature("a".into(), false));
        assert_eq!(excluded(&app), ["a"]);
        // « y » est la dernière variable : la cible texte ne la remplace pas
        let _ = app.update(Message::ToggleFeature("y".into(), false));
        assert_eq!(excluded(&app), ["a"]);
        assert!(app.notice.is_some());
    }

    // ---------- optimiser les paramètres : saisie ----------

    /// La démo avec « Optimiser les paramètres » à la place du modèle, bloc sélectionné.
    fn search_app(path: String, model: SearchModel) -> (App, usize) {
        let mut app = App::init();
        app.graph = Graph::demo(path, "y".into());
        let id = app.graph.first(BlockType::is_model).unwrap();
        let n = app.graph.node_mut(id).unwrap();
        n.kind = BlockType::GridSearch;
        n.params = graph::Params::for_kind(BlockType::GridSearch).with_preset(model, Preset::Quick);
        n.params.n_splits = 3;
        send(&mut app, Message::Select(Some(id)));
        (app, id)
    }

    fn send(app: &mut App, message: Message) {
        let _ = app.update(message);
    }

    fn params(app: &App, id: usize) -> graph::Params {
        app.graph.node(id).unwrap().params.clone()
    }

    #[test]
    fn invalid_lists_are_rejected_and_leave_the_params_untouched() {
        type Field = fn(String) -> Message;
        let cases: Vec<(SearchModel, Field, Vec<&str>)> = vec![
            (SearchModel::Ridge, Message::DraftGridLr, vec!["", " ; ", "0", "-0,1 ; 0,1", "abc", "0,01 ; NaN", "inf", "0,5"]),
            (SearchModel::Ridge, Message::DraftGridEpochs, vec!["", "0 ; 10", "1,5 ; 2", "-5", "1 000 ; 2"]),
            (SearchModel::Ridge, Message::DraftGridAlpha, vec!["", "-1", "0 ; x"]),
            (SearchModel::Logistic, Message::DraftGridLr, vec!["", "0"]),
            (SearchModel::Logistic, Message::DraftGridEpochs, vec!["", "0"]),
            (SearchModel::Knn, Message::DraftGridK, vec!["", "0", "1 ; 2,5", "-3", "trois"]),
            (SearchModel::RegressionTree, Message::DraftGridDepth, vec!["", "0 ; 3", "2 ; 2,5"]),
            (SearchModel::ClassificationTree, Message::DraftGridSplit, vec!["", "1 ; 2"]),
        ];
        for (model, field, texts) in cases {
            for text in texts {
                let (mut app, id) = search_app(String::new(), model);
                let before = params(&app, id);
                // un autre réglage valable de la même saisie ne doit pas passer non plus
                send(&mut app, Message::DraftSplits(7));
                send(&mut app, field(text.into()));
                send(&mut app, Message::ApplyDraft);
                assert_eq!(params(&app, id), before, "{model:?} « {text} »");
                assert!(app.draft.error.is_some(), "{model:?} « {text} »");
                assert!(!app.unsaved && !app.dirty, "{model:?} « {text} »");

                // la valeur corrigée passe, et l'erreur disparaît
                send(&mut app, field("2 ; 3".into()));
                send(&mut app, Message::ApplyDraft);
                assert_eq!(app.draft.error, None);
                assert_eq!(params(&app, id).n_splits, 7);
                assert!(app.unsaved);
            }
        }
    }

    #[test]
    fn list_errors_are_explained_in_french() {
        let d = Draft { grid_lr: "0 ; 1".into(), grid_alpha: "-1".into(), grid_k: "0".into(), ..Draft::default() };
        let g = d.grid();
        assert_eq!(g.lr, Err("« 0 » : le learning rate doit être supérieur à 0.".into()));
        assert_eq!(g.epochs, Err("Indiquez au moins une valeur.".into()));
        assert_eq!(g.alpha, Err("« -1 » : alpha doit être positif ou nul.".into()));
        assert_eq!(g.k, Err("« 0 » : il faut au moins 1 voisin.".into()));
        assert!(SearchModel::ALL.iter().all(|m| g.combinations(*m).is_none()));
    }

    #[test]
    fn applying_one_model_keeps_the_lists_of_the_others() {
        let (mut app, id) = search_app(String::new(), SearchModel::Ridge);
        send(&mut app, Message::DraftGridLr("0,02 ; 0,03".into()));
        send(&mut app, Message::DraftGridEpochs("40 ; 50".into()));
        send(&mut app, Message::DraftGridAlpha("0,7 ;".into()));
        send(&mut app, Message::ApplyDraft);

        // passage aux voisins : les listes de la ridge restent dans les réglages
        send(&mut app, Message::DraftSearchModel(SearchModel::Knn));
        send(&mut app, Message::DraftGridK("2 ; 4".into()));
        // une liste inutile à ce modèle, même illisible, ne bloque pas
        send(&mut app, Message::DraftGridLr("abc".into()));
        send(&mut app, Message::ApplyDraft);
        assert_eq!(app.draft.error, None);
        let p = params(&app, id);
        assert_eq!(p.search_model, SearchModel::Knn);
        assert_eq!(p.grid_k, vec![2, 4]);
        assert_eq!(p.grid_lr, vec![0.02, 0.03]);
        assert_eq!(p.grid_epochs, vec![40, 50]);
        assert_eq!(p.grid_alpha, vec![0.7]);
        assert_eq!(p.combinations(), 2);

        // la logistique ne touche ni la pénalité ni les voisins
        send(&mut app, Message::DraftSearchModel(SearchModel::Logistic));
        send(&mut app, Message::DraftGridLr("0.3".into()));
        send(&mut app, Message::ApplyDraft);
        let p = params(&app, id);
        assert_eq!(p.grid_lr, vec![0.3]);
        assert_eq!(p.grid_alpha, vec![0.7]);
        assert_eq!(p.grid_k, vec![2, 4]);
    }

    #[test]
    fn switching_the_model_resets_the_values_and_an_unfitting_score() {
        let (mut app, _) = search_app(String::new(), SearchModel::Ridge);
        send(&mut app, Message::DraftGridLr("0.9".into()));
        send(&mut app, Message::DraftScoring(ScoreChoice::Mae));
        // re-choisir le même modèle ne perd pas la saisie
        send(&mut app, Message::DraftSearchModel(SearchModel::Ridge));
        assert_eq!(app.draft.grid_lr, "0.9");
        assert_eq!(app.draft.scoring, ScoreChoice::Mae);

        // MAE n'a pas de sens pour un oui / non
        send(&mut app, Message::DraftSearchModel(SearchModel::Logistic));
        let (lr, epochs, ..) = Preset::Standard.values(SearchModel::Logistic);
        assert_eq!(app.draft.grid().lr, Ok(lr));
        assert_eq!(app.draft.grid().epochs, Ok(epochs));
        assert_eq!(app.draft.scoring, ScoreChoice::Auto);

        // F1 convient aux deux classifieurs, pas à la ridge
        send(&mut app, Message::DraftScoring(ScoreChoice::F1));
        send(&mut app, Message::DraftSearchModel(SearchModel::Knn));
        assert_eq!(app.draft.scoring, ScoreChoice::F1);
        send(&mut app, Message::DraftSearchModel(SearchModel::Ridge));
        assert_eq!(app.draft.scoring, ScoreChoice::Auto);
    }

    #[test]
    fn a_score_of_the_other_task_is_not_applied() {
        let (mut app, id) = search_app(String::new(), SearchModel::Ridge);
        let before = params(&app, id);
        send(&mut app, Message::DraftScoring(ScoreChoice::Precision));
        send(&mut app, Message::ApplyDraft);
        assert!(app.draft.error.is_some());
        assert_eq!(params(&app, id), before);
    }

    #[test]
    fn splits_are_clamped_between_2_and_10() {
        let (mut app, id) = search_app(String::new(), SearchModel::Ridge);
        for (asked, kept) in [(0, 2), (1, 2), (2, 2), (6, 6), (10, 10), (11, 10), (999, 10)] {
            send(&mut app, Message::DraftSplits(asked));
            assert_eq!(app.draft.n_splits, kept);
            // même sans passer par le curseur (projet modifié à la main)
            app.draft.n_splits = asked;
            send(&mut app, Message::ApplyDraft);
            assert_eq!(params(&app, id).n_splits, kept);
        }
    }

    #[test]
    fn reopening_and_applying_an_unchanged_draft_changes_nothing() {
        for (model, scoring) in [
            (SearchModel::Ridge, ScoreChoice::Rmse),
            (SearchModel::Logistic, ScoreChoice::F1),
            (SearchModel::Knn, ScoreChoice::Recall),
        ] {
            let (mut app, id) = search_app(String::new(), model);
            let p = &mut app.graph.node_mut(id).unwrap().params;
            p.grid_lr = vec![1.5e-6, 0.12345678, 1234.5678, 1.0 / 3.0];
            p.grid_epochs = vec![1, 12_345, 1_000_000];
            p.grid_alpha = vec![0.0, 1.5e-7, 0.1];
            p.grid_k = vec![1, 1_001];
            p.n_splits = 4;
            p.scoring = scoring;
            let before = params(&app, id);
            for _ in 0..2 {
                send(&mut app, Message::Select(None));
                send(&mut app, Message::Select(Some(id)));
                send(&mut app, Message::ApplyDraft);
                assert_eq!(app.draft.error, None);
                assert_eq!(params(&app, id), before, "{model:?}");
            }
            assert!(!app.dirty && !app.unsaved, "{model:?} : rien n'a changé");
        }
    }

    #[test]
    fn a_single_decimal_value_survives_a_reopened_draft() {
        // une seule pénalité, 1,5 : rouvrir puis appliquer sans rien changer
        let (mut app, id) = search_app(String::new(), SearchModel::Ridge);
        app.graph.node_mut(id).unwrap().params.grid_alpha = vec![1.5];
        let before = params(&app, id);
        send(&mut app, Message::Select(Some(id)));
        send(&mut app, Message::ApplyDraft);
        assert_eq!(app.draft.error, None);
        assert_eq!(params(&app, id), before);
    }

    #[test]
    fn presets_fill_valid_lists_for_every_model() {
        for model in SearchModel::ALL {
            for preset in Preset::ALL {
                let (mut app, id) = search_app(String::new(), model);
                send(&mut app, Message::DraftPreset(preset));
                send(&mut app, Message::ApplyDraft);
                assert_eq!(app.draft.error, None, "{model:?} {preset:?}");
                let expected = graph::Params::default().with_preset(model, preset);
                assert_eq!(params(&app, id).search_space(), expected.search_space(), "{model:?} {preset:?}");
            }
        }
    }

    // ---------- optimiser les paramètres : exécution et export ----------

    #[test]
    fn a_pause_does_not_count_in_the_duration_of_a_search() {
        // le bouton « Pause » pendant que les plis tournent (sur 1 et sur 4 threads) : la
        // durée affichée du bloc ne compte pas les 600 ms de pause
        for threads in [1, 4] {
            let (mut app, id) = search_app(line_csv("forge_main_pause_duration.csv"), SearchModel::Ridge);
            let p = &mut app.graph.node_mut(id).unwrap().params;
            p.grid_lr = vec![0.0001, 0.0002];
            p.grid_epochs = vec![2_000_000];
            p.grid_alpha = vec![0.0];
            let controls = Arc::new(Controls::with_parallelism(ml::parallel::Parallelism::new(threads)));
            app.controls = Some(controls.clone());
            let (tx, mut rx) = mpsc::unbounded();
            let start = std::time::Instant::now();
            let worker = std::thread::spawn({
                let (graph, controls) = (app.graph.clone(), controls.clone());
                move || runner::run(graph, controls, tx)
            });
            let mut paused = false;
            let result = loop {
                assert!(start.elapsed() < std::time::Duration::from_secs(300), "exécution bloquée");
                match rx.try_recv() {
                    Ok(RunEvent::Progress { done: 0, .. }) if !paused => {
                        paused = true;
                        // le 1er pli a démarré : pause, puis reprise
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        send(&mut app, Message::TogglePause);
                        std::thread::sleep(std::time::Duration::from_millis(600));
                        send(&mut app, Message::TogglePause);
                    }
                    Ok(RunEvent::Done(r)) => break r,
                    Ok(RunEvent::Failed(e)) => panic!("{e}"),
                    Ok(_) => {}
                    Err(_) => std::thread::sleep(std::time::Duration::from_millis(1)),
                }
            };
            let wall = start.elapsed();
            worker.join().unwrap();
            let duration = result.search(id).unwrap().model.duration;
            assert!(paused);
            assert!(duration + std::time::Duration::from_millis(450) < wall, "{threads} threads : {duration:?} sur {wall:?}");
        }
    }

    #[test]
    fn stop_and_cancel_buttons_release_the_pause() {
        let (mut app, _) = search_app(String::new(), SearchModel::Ridge);
        let controls = Arc::new(Controls::default());
        app.controls = Some(controls.clone());
        send(&mut app, Message::TogglePause);
        assert!(app.paused && controls.is_paused());
        send(&mut app, Message::StopTraining);
        assert!(!app.paused && !controls.is_paused());
        assert!(controls.stop.load(Ordering::Relaxed) && !controls.cancel.load(Ordering::Relaxed));
        send(&mut app, Message::CancelAll);
        assert!(controls.cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn a_double_click_on_stop_does_not_reach_the_next_training() {
        let (mut app, id) = search_app(String::new(), SearchModel::Ridge);
        let controls = Arc::new(Controls::default());
        app.controls = Some(controls.clone());
        let stopped = || controls.stop.swap(false, Ordering::Relaxed);

        send(&mut app, Message::StopTraining);
        assert!(app.stop_requested && stopped());
        // l'arrêt est en attente : un second clic ne fait rien
        send(&mut app, Message::StopTraining);
        assert!(!stopped());
        // le ré-entraînement commence ; la fin du double-clic est encore ignorée
        send(&mut app, Message::Run(RunEvent::Progress { node: id, done: 12, total: 12 }));
        assert!(!app.stop_requested);
        send(&mut app, Message::StopTraining);
        assert!(!stopped());
        // plus tard, « Arrêter » vaut pour le ré-entraînement
        app.stop_done_at = std::time::Instant::now().checked_sub(std::time::Duration::from_secs(2));
        send(&mut app, Message::StopTraining);
        assert!(stopped());
    }

    #[test]
    fn history_and_json_keep_the_settings_found_by_the_search() {
        let mut s = String::from("a,y\n");
        for i in 0..30 {
            s.push_str(&format!("{i},{}\n", 3 * i + 1));
        }
        let path = std::env::temp_dir().join("forge_studio_search_history.csv");
        std::fs::write(&path, s).unwrap();
        let path = path.to_string_lossy().to_string();
        let (mut app, id) = search_app(path.clone(), SearchModel::Ridge);
        app.datasets.insert(path.clone(), DataInfo::load(&path).unwrap());
        // ce que `start_run` prépare, puis le vrai résultat du moteur
        app.pending_records = vec![RunRecord {
            run: 1,
            node: id,
            model: "?",
            settings: String::new(),
            searched: false,
            stop: None,
            normalized: true,
            epochs: 0,
            metrics: None,
            validation: None,
            measure: String::new(),
        }];
        let (tx, mut rx) = mpsc::unbounded();
        runner::run(app.graph.clone(), Arc::default(), tx);
        while let Ok(ev) = rx.try_recv() {
            send(&mut app, Message::Run(ev));
        }

        assert_eq!(app.error, None);
        let rec = app.history.last().unwrap();
        assert_eq!(rec.model, BlockType::RidgeRegression.title());
        let best = app.result.as_deref().unwrap().search(id).unwrap().best_params();
        assert!(rec.searched && rec.epochs > 0);
        assert_eq!(rec.settings, best);
        assert!(app.report_markdown().unwrap().contains(&format!("(optimisé) | {best} |")));
        let json: serde_json::Value = serde_json::from_str(&app.model_json().unwrap()).unwrap();
        assert!(json["search"]["best_params"]["lr"].is_number(), "{json}");
        assert_eq!(json["search"]["n_splits"], 3);
        // le bloc change de modèle après coup : le résultat reste celui d'une ridge
        app.graph.node_mut(id).unwrap().params.search_model = SearchModel::Knn;
        assert!(views::model_label(&app, id).starts_with(BlockType::RidgeRegression.title()));
    }

    #[test]
    fn progress_is_shown_in_the_journal() {
        let (mut app, id) = search_app(String::new(), SearchModel::Ridge);
        send(&mut app, Message::Run(RunEvent::Started(id)));
        send(&mut app, Message::Run(RunEvent::Progress { node: id, done: 4, total: 12 }));
        assert_eq!(app.search_progress.get(&id), Some(&(4, 12)));
        assert_eq!(app.journal.last().unwrap().status, "entraînement 5 / 12");
        send(&mut app, Message::Run(RunEvent::Progress { node: id, done: 12, total: 12 }));
        assert_eq!(app.journal.last().unwrap().status, "ré-entraînement du meilleur");
        send(&mut app, Message::Run(RunEvent::Finished(id)));
        assert_eq!(app.journal.last().unwrap().status, "terminé");
    }

    /// 40 lignes, y = 3a - 2b + 5.
    fn line_csv(name: &str) -> String {
        let mut s = String::from("a,b,y\n");
        for i in 0..40 {
            s.push_str(&format!("{i},{},{}\n", i % 7, 3 * i - 2 * (i % 7) + 5));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path.to_string_lossy().to_string()
    }

    /// Exécute le graphe de l'app jusqu'au bout ; « Arrêter » quand `done` vaut `stop_at`.
    fn run_app(app: &mut App, stop_at: Option<usize>) {
        let controls = Arc::new(Controls::default());
        let (tx, mut rx) = mpsc::unbounded();
        let worker = std::thread::spawn({
            let (graph, controls) = (app.graph.clone(), controls.clone());
            move || runner::run(graph, controls, tx)
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while app.result.is_none() {
            assert!(std::time::Instant::now() < deadline, "exécution bloquée");
            match rx.try_recv() {
                Ok(ev) => {
                    if matches!(ev, RunEvent::Progress { done, .. } if Some(done) == stop_at) {
                        controls.request_stop();
                    }
                    send(app, Message::Run(ev));
                    assert_eq!(app.error, None);
                }
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(1)),
            }
        }
        worker.join().unwrap();
    }

    /// Lignes du tableau « Réglages » du rapport.
    fn search_rows(md: &str) -> Vec<&str> {
        let section = md.split("## Recherche des meilleurs paramètres").nth(1).expect("section de recherche attendue");
        let section = section.split("\n## ").next().unwrap();
        section.lines().skip_while(|l| !l.starts_with("|---")).skip(1).filter(|l| l.starts_with('|')).collect()
    }

    #[test]
    fn markdown_report_lists_the_search_candidates_best_first() {
        let (mut app, id) = search_app(line_csv("forge_main_md_search.csv"), SearchModel::Ridge);
        let p = &mut app.graph.node_mut(id).unwrap().params;
        // la première vitesse diverge
        p.grid_lr = vec![1000.0, 0.05, 0.001];
        p.grid_epochs = vec![300];
        p.grid_alpha = vec![0.0];
        p.scoring = ScoreChoice::Mae;
        run_app(&mut app, None);

        let md = app.report_markdown().unwrap();
        assert!(md.contains("- Modèle : Régression ridge\n"), "{md}");
        assert!(md.contains("- Meilleurs réglages : lr 0,05 · epochs 300 · alpha 0\n"), "{md}");
        assert!(md.contains("- Combinaisons évaluées : 3 sur 3\n"), "{md}");
        assert!(!md.contains("arrêtée"), "{md}");
        let rows = search_rows(&md);
        assert_eq!(rows.len(), 3, "{md}");
        assert!(rows[0].starts_with("| lr 0,05 · epochs 300 · alpha 0 (retenu) | "), "{}", rows[0]);
        assert!(rows[0].contains(" ± ") && !rows[0].contains('%'), "{}", rows[0]);
        assert!(rows[1].contains("lr 0,001"), "{}", rows[1]);
        assert!(rows[2].contains("échec : l'apprentissage a divergé"), "{}", rows[2]);
        assert_eq!(md.matches("(retenu)").count(), 1);
        // chaque ligne a bien deux cellules
        assert!(rows.iter().all(|r| r.matches('|').count() == 3), "{md}");
        assert!(md.contains("## Poids appris\n") && md.contains("| a | "), "{md}");
        // l'export JSON décrit le modèle retenu, pas le bloc de recherche
        let json: serde_json::Value = serde_json::from_str(&app.model_json().unwrap()).unwrap();
        assert_eq!(json["training"]["block"], "ridge_regression");
        assert_eq!(json["model"]["type"], "multiple_linear_regression");
    }

    #[test]
    fn markdown_report_says_when_the_search_was_stopped() {
        let (mut app, id) = search_app(line_csv("forge_main_md_search_stop.csv"), SearchModel::Ridge);
        let p = &mut app.graph.node_mut(id).unwrap().params;
        // 60 réglages x 3 plis : l'arrêt après le 1er arrive largement avant la fin
        p.grid_lr = (1..=60).map(|i| i as f32 / 1000.0).collect();
        p.grid_epochs = vec![2_000];
        p.grid_alpha = vec![0.0];
        run_app(&mut app, Some(3));

        let md = app.report_markdown().unwrap();
        let done = app.result.as_ref().unwrap().search(id).unwrap().report.candidates.len();
        assert!((1..60).contains(&done), "{done}");
        assert!(md.contains(&format!("- Combinaisons évaluées : {done} sur 60 (recherche arrêtée avant la fin)\n")), "{md}");
        assert_eq!(search_rows(&md).len(), done);
    }

    #[test]
    fn markdown_report_without_a_search_has_no_search_section() {
        let (mut app, id) = search_app(line_csv("forge_main_md_plain.csv"), SearchModel::Ridge);
        let n = app.graph.node_mut(id).unwrap();
        n.kind = BlockType::RidgeRegression;
        n.params.epochs = 50;
        run_app(&mut app, None);
        assert!(!app.report_markdown().unwrap().contains("Recherche"));
    }

    // ---------- validation croisée ----------

    /// Seul point d'arrivée : « Validation croisée », ni modèle ni « Évaluer ». Bloc sélectionné.
    fn validation_app(path: String) -> (App, usize) {
        let mut app = App::init();
        app.graph = Graph::demo(path, "y".into());
        for kind in [BlockType::MultipleRegression, BlockType::Evaluate, BlockType::TrainTestSplit] {
            let id = app.graph.first(|k| k == kind).unwrap();
            app.graph.remove(id);
        }
        let cv = app.graph.add(BlockType::CrossValidate, Point::ORIGIN);
        let norm = app.graph.first(|k| k == BlockType::Normalisation).unwrap();
        let select = app.target_node().unwrap().id;
        app.graph.connect(norm, "x", cv, "x").unwrap();
        app.graph.connect(select, "y", cv, "y").unwrap();
        send(&mut app, Message::Select(Some(cv)));
        (app, cv)
    }

    /// Lance comme le bouton « Entraîner » (historique compris), moteur sur ce thread.
    fn launch_sync(app: &mut App) {
        let _ = app.launch();
        assert!(app.is_running(), "{:?}", app.notice);
        let (tx, mut rx) = mpsc::unbounded();
        runner::run(app.graph.clone(), Arc::default(), tx);
        while let Ok(ev) = rx.try_recv() {
            send(app, Message::Run(ev));
        }
        assert_eq!(app.error, None);
    }

    #[test]
    fn a_graph_ending_on_a_cross_validation_runs_and_is_reported() {
        let (mut app, cv) = validation_app(line_csv("forge_main_cv_alone.csv"));
        assert!(app.issues().is_empty(), "{:?}", app.issues());
        send(&mut app, Message::DraftScoring(ScoreChoice::Mae));
        send(&mut app, Message::ApplyDraft);
        launch_sync(&mut app);

        assert!(app.model_out().is_none() && app.eval_out().is_none());
        let score = app.validations()[0].1.score();
        let rec = app.history.last().unwrap();
        assert_eq!((rec.run, rec.node, rec.model), (1, cv, BlockType::RidgeRegression.title()));
        assert_eq!(rec.validation.as_ref().unwrap().folds.len(), 5);
        assert!(rec.metrics.is_none());

        let md = app.report_markdown().unwrap();
        assert!(md.contains("## Validation croisée · Régression ridge\n"), "{md}");
        assert!(md.contains(&format!("- Écart moyen (MAE), moyenne ± écart-type : {score}\n")), "{md}");
        assert!(md.contains("- Découpage : 5 plis k-fold\n") && md.contains("- Variables : a, b\n"), "{md}");
        assert!(md.contains("| 5 | ") && md.contains(" | 32 | 8 |\n"), "{md}");
        assert!(md.contains("(validation croisée) | lr ") && md.contains(" | 5 plis sur 5 | "), "{md}");
        assert!(!md.contains("Poids appris"), "{md}");
        // les vues se construisent sans modèle
        app.page = Page::Resultats;
        let _ = views::view(&app);
        app.page = Page::Editeur;
        let _ = views::view(&app);
    }

    #[test]
    fn every_history_line_names_its_model_settings_and_end() {
        let mut app = App::init();
        app.graph = Graph::demo(line_csv("forge_main_history_settings.csv"), "y".into());
        let id = app.graph.first(BlockType::is_model).unwrap();
        let mut launch = |kind, set: fn(&mut graph::Params)| {
            let n = app.graph.node_mut(id).unwrap();
            n.kind = kind;
            n.params = graph::Params { lr: 0.05, epochs: 300, ..Default::default() };
            set(&mut n.params);
            launch_sync(&mut app);
            let r = app.history.last().unwrap();
            (r.settings.clone(), r.end())
        };
        let max = "300 epochs, limite atteinte".to_string();
        assert_eq!(launch(BlockType::MultipleRegression, |_| ()), ("lr 0,05 · epochs 300".into(), max.clone()));
        assert_eq!(launch(BlockType::RidgeRegression, |p| p.alpha = 0.1), ("lr 0,05 · epochs 300 · alpha 0,1".into(), max));
        let (settings, end) = launch(BlockType::MultipleRegression, |p| (p.epochs, p.early_stop, p.tol) = (50_000, true, 1e-3));
        assert!(settings.contains(" · early stopping 0,001"), "{settings}");
        assert!(end.ends_with(" epochs, early stopping"), "{end}");

        let md = app.report_markdown().unwrap();
        assert!(md.contains("| 2 | Régression ridge | lr 0,05 · epochs 300 · alpha 0,1 | Oui | 300 epochs, "), "{md}");
        app.page = Page::Resultats;
        let _ = views::view(&app);
    }

    #[test]
    fn a_tree_is_set_trained_reported_and_exported() {
        let mut app = App::init();
        app.graph = Graph::demo(line_csv("forge_main_tree.csv"), "y".into());
        let id = app.graph.first(BlockType::is_model).unwrap();
        app.graph.node_mut(id).unwrap().kind = BlockType::RegressionTree;
        send(&mut app, Message::Select(Some(id)));
        for (msg, part) in [(Message::DraftMaxDepth("0".into()), "profondeur"), (Message::DraftMinSplit("1".into()), "au moins 2")] {
            send(&mut app, msg);
            send(&mut app, Message::ApplyDraft);
            assert!(app.draft.error.as_ref().unwrap().contains(part), "{:?}", app.draft.error);
            let _ = views::view(&app);
            send(&mut app, Message::ResetDraft);
        }
        send(&mut app, Message::DraftMaxDepth("3".into()));
        send(&mut app, Message::DraftMinSplit("6".into()));
        send(&mut app, Message::ApplyDraft);
        let p = app.graph.node(id).unwrap().params.clone();
        assert_eq!((p.depth_limit(), p.min_split), (Some(3), 6));
        launch_sync(&mut app);
        assert_eq!(app.history.last().unwrap().settings, "profondeur 3 · découpe dès 6 lignes");

        let md = app.report_markdown().unwrap();
        assert!(md.contains("## Arbre de décision\n\nAu plus 3 questions") && md.contains("\n- a ≤ "), "{md}");
        assert!(!md.contains("Poids appris"), "{md}");
        let json: serde_json::Value = serde_json::from_str(&app.model_json().unwrap()).unwrap();
        assert_eq!(json["training"]["block"], "regression_tree");
        let m = app.model_out().unwrap();
        assert_eq!(json["model"]["nodes"].as_array().unwrap().len(), m.tree.as_ref().unwrap().nodes().len());
        // les champs ajoutés par Studio ne gênent pas la relecture par le moteur
        let back = ml::model::persist::ModelFile::from_json(&app.model_json().unwrap()).unwrap();
        assert_eq!(&back, m.file.as_ref().unwrap().as_ref());

        app.show_details = true;
        for page in [Page::Resultats, Page::Editeur] {
            app.page = page;
            let _ = views::view(&app);
        }
        send(&mut app, Message::Select(Some(id)));
        send(&mut app, Message::DraftDeep(true));
        send(&mut app, Message::ApplyDraft);
        assert_eq!(app.graph.node(id).unwrap().params.depth_limit(), None);
        let _ = views::view(&app);
    }

    #[test]
    fn a_tree_can_be_searched_and_cross_validated_from_the_inspector() {
        for kind in [BlockType::GridSearch, BlockType::CrossValidate] {
            let mut app = App::init();
            let id = app.graph.add(kind, Point::ORIGIN);
            send(&mut app, Message::Select(Some(id)));
            send(&mut app, Message::DraftSearchModel(SearchModel::ClassificationTree));
            send(&mut app, Message::DraftGridDepth("3 ; 5".into()));
            send(&mut app, Message::DraftGridSplit("4".into()));
            send(&mut app, Message::DraftMaxDepth("7".into()));
            let _ = views::view(&app);
            send(&mut app, Message::ApplyDraft);
            assert_eq!(app.draft.error, None);
            let p = &app.graph.node(id).unwrap().params;
            assert_eq!(p.search_model, SearchModel::ClassificationTree);
            if kind == BlockType::GridSearch {
                assert_eq!((p.grid_depth.clone(), p.grid_split.clone(), p.combinations()), (vec![3, 5], vec![4], 2));
            } else {
                assert_eq!((p.depth_limit(), p.min_split), (Some(7), 2));
            }
        }
    }

    #[test]
    fn explaining_a_test_row_gives_the_engine_prediction() {
        for (kind, k) in [(BlockType::RidgeRegression, 5), (BlockType::LogisticRegression, 5), (BlockType::KNearestNeighbors, 4), (BlockType::RegressionTree, 5), (BlockType::ClassificationTree, 5)] {
            let mut s = String::from("a,b,y\n");
            for i in 0..80 {
                let (a, b) = ((i * 37) % 40, (i * 11) % 7);
                // une ligne sur quatre contredit la règle : il y a des erreurs à expliquer
                let yes = (a + b > 20) != (i % 4 == 0);
                s.push_str(&format!("{a},{b},{}\n", if kind.is_classifier() { i32::from(yes) } else { 3 * a - 2 * b + i % 5 }));
            }
            let path = std::env::temp_dir().join(format!("forge_main_explain_{}.csv", kind.key()));
            std::fs::write(&path, s).unwrap();
            let mut app = App::init();
            app.graph = Graph::demo(path.to_string_lossy().to_string(), "y".into());
            let id = app.graph.first(BlockType::is_model).unwrap();
            let n = app.graph.node_mut(id).unwrap();
            n.kind = kind;
            n.params = graph::Params { lr: 0.1, epochs: 500, k, ..Default::default() };
            launch_sync(&mut app);
            app.page = Page::Resultats;

            let e = app.eval_out().unwrap().clone();
            assert_eq!(e.x_test.len(), e.y_true.len());
            for i in 0..e.x_test.len() {
                send(&mut app, Message::ExplainRow(i));
                let r = app.explained_row.as_ref().unwrap();
                assert!(r.index == i && r.prediction.why.is_some());
                let v = r.prediction.value;
                if kind.is_classifier() {
                    assert_eq!(f32::from(u8::from(v > 0.5)), e.y_pred[i], "{kind:?}, ligne {i} : {v}");
                } else {
                    assert!((v - e.y_pred[i]).abs() < 1e-2, "ligne {i} : {v} != {}", e.y_pred[i]);
                }
            }
            let _ = views::view(&app);

            send(&mut app, Message::ShowErrors(true));
            let gap = |i: &usize| (e.y_true[*i] - e.y_pred[*i]).abs();
            let worst = e.rows_to_show(true, 5);
            assert!(!worst.is_empty() && worst.iter().all(|i| gap(i) > 0.0), "{kind:?} : {worst:?}");
            assert!(worst.is_sorted_by(|a, b| gap(a) >= gap(b)));
            assert_eq!(e.rows_to_show(false, 5), [0, 1, 2, 3, 4]);
            let _ = views::view(&app);

            // le même bouton referme ; une ligne absente n'ouvre rien ; un nouvel entraînement ferme
            send(&mut app, Message::ExplainRow(0));
            assert!(app.explained_row.is_some());
            send(&mut app, Message::ExplainRow(0));
            assert!(app.explained_row.is_none());
            send(&mut app, Message::ExplainRow(9_999));
            assert!(app.explained_row.is_none());
            send(&mut app, Message::ExplainRow(1));
            launch_sync(&mut app);
            assert!(app.explained_row.is_none());
        }
    }

    #[test]
    fn a_cross_validation_can_sit_next_to_an_evaluated_model() {
        let mut app = App::init();
        app.graph = Graph::demo(line_csv("forge_main_cv_both.csv"), "y".into());
        let model = app.graph.first(BlockType::is_model).unwrap();
        app.graph.node_mut(model).unwrap().params.epochs = 200;
        let split = app.graph.first(|k| k == BlockType::TrainTestSplit).unwrap();
        let cv = app.graph.add(BlockType::CrossValidate, Point::ORIGIN);
        app.graph.connect(split, "x_train", cv, "x").unwrap();
        app.graph.connect(split, "y_train", cv, "y").unwrap();
        launch_sync(&mut app);

        assert_eq!(app.model_id(), Some(model));
        assert!(app.eval_out().is_some());
        assert_eq!(app.compared().len(), 1);
        assert_eq!(app.history.len(), 2);
        assert_eq!(app.history.iter().filter(|r| r.validation.is_some()).count(), 1);
        let md = app.report_markdown().unwrap();
        assert!(md.contains("## Poids appris\n") && md.contains("## Validation croisée · "), "{md}");
        app.page = Page::Resultats;
        let _ = views::view(&app);
    }

    #[test]
    fn cross_validation_settings_are_applied_or_refused_as_a_whole() {
        let (mut app, cv) = validation_app(String::new());
        send(&mut app, Message::DraftSearchModel(SearchModel::Logistic));
        // valeurs de départ du bloc modèle correspondant
        assert_eq!(app.draft.lr, "0,1");
        send(&mut app, Message::DraftSplit(SplitChoice::Stratified));
        send(&mut app, Message::DraftSplits(4));
        send(&mut app, Message::DraftEpochs("250".into()));
        send(&mut app, Message::ApplyDraft);
        assert_eq!(app.draft.error, None);
        let p = params(&app, cv);
        assert_eq!((p.search_model, p.split, p.n_splits, p.epochs), (SearchModel::Logistic, SplitChoice::Stratified, 4, 250));

        // une valeur illisible : rien ne change, pas même les plis
        send(&mut app, Message::DraftSplits(8));
        send(&mut app, Message::DraftLr("abc".into()));
        send(&mut app, Message::ApplyDraft);
        assert!(app.draft.error.is_some());
        assert_eq!(params(&app, cv), p);
    }

    #[test]
    fn switching_to_a_regression_resets_a_stratified_split() {
        let (mut search, _) = search_app(String::new(), SearchModel::Knn);
        let (mut validation, _) = validation_app(String::new());
        send(&mut validation, Message::DraftSearchModel(SearchModel::Knn));
        for app in [&mut search, &mut validation] {
            send(app, Message::DraftSplit(SplitChoice::Stratified));
            send(app, Message::DraftSearchModel(SearchModel::Logistic));
            assert_eq!(app.draft.split, SplitChoice::Stratified);
            send(app, Message::DraftSearchModel(SearchModel::Ridge));
            assert_eq!(app.draft.split, SplitChoice::Auto);
            // forcé malgré tout : refusé
            send(app, Message::DraftSplit(SplitChoice::Stratified));
            send(app, Message::ApplyDraft);
            assert!(app.draft.error.is_some());
        }
    }

    #[test]
    fn the_fold_in_progress_is_shown_in_the_journal() {
        let (mut app, cv) = validation_app(String::new());
        send(&mut app, Message::Run(RunEvent::Started(cv)));
        send(&mut app, Message::Run(RunEvent::Progress { node: cv, done: 2, total: 5 }));
        assert_eq!(app.fold_progress(cv).as_deref(), Some("pli 3 / 5"));
        assert_eq!(app.journal.last().unwrap().status, "pli 3 / 5");
        // les vues pendant l'exécution, sans aucun modèle dans le graphe
        app.controls = Some(Arc::default());
        app.run_panel = true;
        let _ = views::view(&app);
    }

    // ---------- pénalités et k-moyennes ----------

    /// Trois paquets de fleurs, une espèce en texte.
    fn flowers(name: &str) -> std::path::PathBuf {
        let mut s = String::from("longueur,largeur,espece\n");
        for i in 0..45 {
            let (cx, cy, name) = [(1.0, 1.0, "lys"), (6.0, 2.0, "rose"), (3.0, 8.0, "tulipe")][i % 3];
            let jitter = (i as f32 * 0.37).sin() * 0.4;
            s.push_str(&format!("{},{},{name}\n", cx + jitter, cy - jitter));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path
    }

    #[test]
    fn the_penalty_picker_checks_alpha_and_the_l1_part_in_french() {
        let mut app = App::init();
        app.graph = Graph::demo(String::new(), "y".into());
        let id = app.graph.first(BlockType::is_model).unwrap();
        send(&mut app, Message::Select(Some(id)));
        let before = params(&app, id);
        for (choice, alpha, ratio, says) in [
            (PenaltyChoice::L1, "0", "0,5", "alpha) supérieure à 0"),
            (PenaltyChoice::L2, "-1", "0,5", "alpha) supérieure à 0"),
            (PenaltyChoice::ElasticNet, "0,1", "1,5", "part L1 entre 0"),
            (PenaltyChoice::ElasticNet, "abc", "0,5", "alpha"),
        ] {
            send(&mut app, Message::DraftPenalty(choice));
            send(&mut app, Message::DraftAlpha(alpha.into()));
            send(&mut app, Message::DraftL1Ratio(ratio.into()));
            send(&mut app, Message::ApplyDraft);
            assert!(app.draft.error.as_deref().unwrap_or_default().contains(says), "{choice:?} : {:?}", app.draft.error);
            assert_eq!(params(&app, id), before);
        }
        send(&mut app, Message::DraftAlpha("0,1".into()));
        send(&mut app, Message::DraftL1Ratio("0,25".into()));
        send(&mut app, Message::ApplyDraft);
        assert_eq!(app.draft.error, None);
        let p = params(&app, id);
        assert_eq!((p.penalty, p.alpha, p.l1_ratio), (PenaltyChoice::ElasticNet, 0.1, 0.25));
        let _ = views::view(&app);
        // « Aucune » : alpha n'est plus lu
        send(&mut app, Message::DraftPenalty(PenaltyChoice::None));
        send(&mut app, Message::DraftAlpha("n'importe quoi".into()));
        send(&mut app, Message::ApplyDraft);
        assert_eq!((app.draft.error.clone(), params(&app, id).penalty), (None, PenaltyChoice::None));
        // la ridge n'a pas de choix de pénalité : son alpha reste sa force L2
        let ridge = app.graph.add(BlockType::RidgeRegression, iced::Point::ORIGIN);
        send(&mut app, Message::Select(Some(ridge)));
        send(&mut app, Message::DraftPenalty(PenaltyChoice::L1));
        send(&mut app, Message::DraftAlpha("2".into()));
        send(&mut app, Message::ApplyDraft);
        assert_eq!((params(&app, ridge).penalty, params(&app, ridge).alpha), (PenaltyChoice::None, 2.0));
    }

    #[test]
    fn grid_search_reads_logistic_alphas_and_l1_parts() {
        let (mut app, id) = search_app(String::new(), SearchModel::Logistic);
        send(&mut app, Message::DraftGridAlpha("0 ; 0,1".into()));
        send(&mut app, Message::DraftGridL1("2".into()));
        send(&mut app, Message::ApplyDraft);
        assert!(app.draft.error.is_some());
        assert!(app.draft.grid().l1.unwrap_err().contains("la part L1 va de 0"));
        send(&mut app, Message::DraftGridL1("0 ; 1".into()));
        send(&mut app, Message::ApplyDraft);
        assert_eq!(app.draft.error, None);
        let p = params(&app, id);
        assert_eq!((p.grid_logistic_alpha.clone(), p.grid_l1.clone()), (vec![0.0, 0.1], vec![0.0, 1.0]));
        assert_eq!(app.draft.grid().combinations(SearchModel::Logistic), Some(p.combinations()));
        let _ = views::view(&app);
        // vide : pas de recherche sur la part L1
        send(&mut app, Message::DraftGridL1(String::new()));
        send(&mut app, Message::ApplyDraft);
        assert!(params(&app, id).grid_l1.is_empty());
        // rouvert : les forces de la logistique, pas celles de la ridge
        send(&mut app, Message::Select(None));
        send(&mut app, Message::Select(Some(id)));
        assert_eq!(app.draft.grid_alpha, fmt::list(&[0.0, 0.1]));
    }

    #[test]
    fn kmeans_settings_are_checked_and_the_label_is_picked() {
        let mut app = App::init();
        let kmeans = app.graph.add(BlockType::KMeans, iced::Point::ORIGIN);
        send(&mut app, Message::Select(Some(kmeans)));
        for (k, n_init, max_iter, seed, says) in [
            ("1", "10", "300", "42", "au moins 2"),
            ("3", "0", "300", "42", "entre 1 et 1 000"),
            ("3", "10", "0", "42", "itérations"),
            ("3", "10", "300", "-1", "graine"),
        ] {
            send(&mut app, Message::DraftK(k.into()));
            send(&mut app, Message::DraftNInit(n_init.into()));
            send(&mut app, Message::DraftMaxIter(max_iter.into()));
            send(&mut app, Message::DraftSeed(seed.into()));
            send(&mut app, Message::ApplyDraft);
            assert!(app.draft.error.as_deref().unwrap_or_default().contains(says), "{k} {n_init} {max_iter} {seed} : {:?}", app.draft.error);
        }
        send(&mut app, Message::DraftSeed("7".into()));
        send(&mut app, Message::ApplyDraft);
        let p = params(&app, kmeans);
        assert_eq!((p.k, p.n_init, p.max_iter, p.seed), (3, 10, 300, 7));
        let _ = views::view(&app);
        // « Choisir les colonnes » : une étiquette, puis aucune
        let select = app.graph.add(BlockType::SelectFeatures, iced::Point::ORIGIN);
        send(&mut app, Message::Select(Some(select)));
        send(&mut app, Message::DraftLabel(Some("espece".into())));
        send(&mut app, Message::ApplyDraft);
        assert_eq!(params(&app, select).target, "espece");
        let _ = views::view(&app);
        send(&mut app, Message::DraftLabel(None));
        send(&mut app, Message::ApplyDraft);
        assert_eq!(params(&app, select).target, "");
    }

    #[test]
    fn the_guide_finds_groups_and_the_results_page_shows_them() {
        let mut app = App::init();
        send(&mut app, Message::FileDropped(flowers("forge_main_groups.csv")));
        assert!(app.guiding());
        // sans colonne cliquée : toutes les colonnes, pas d'étiquette
        assert_eq!(app.guide_groups().unwrap().unwrap().label, None);
        send(&mut app, Message::SetTarget("espece".into()));
        let groups = app.guide_groups().unwrap().unwrap();
        assert_eq!(groups.label.as_deref(), Some("espece"));
        assert!(groups.steps().iter().any(|s| s.contains("Écarter « espece »")));
        let _ = views::view(&app);
        send(&mut app, Message::BuildGroups(false));
        assert!(app.page == Page::Editeur && app.issues().is_empty(), "{:?}", app.issues());
        let kmeans = app.graph.first(|k| k == BlockType::KMeans).unwrap();
        assert_eq!(app.graph.cluster_label(kmeans), Ok(Some(("espece".into(), app.graph.first(|k| k == BlockType::SelectFeatures).unwrap()))));
        let _ = views::view(&app);
        launch_sync(&mut app);
        let (id, c) = app.clusters_out().unwrap();
        assert_eq!((id, c.k()), (kmeans, guide::START_K));
        assert!(matches!(c.labels, Some(Ok(_))) && c.curve.is_ok());
        // la page Résultats, le nuage sur d'autres colonnes, le rapport et le journal
        send(&mut app, Message::Nav(Page::Resultats));
        let _ = views::view(&app);
        send(&mut app, Message::ClusterAxisX("largeur".into()));
        assert_eq!(app.cluster_axes.0, 1);
        let _ = views::view(&app);
        let report = app.report_markdown().unwrap();
        assert!(report.contains("## Regroupement (k-moyennes)") && report.contains("| 3 (retenu) |"), "{report}");
        assert!(app.journal.iter().any(|l| l.label == BlockType::KMeans.title() && l.status == "terminé"));
        assert!(!app.is_running() && app.node_run(kmeans) == NodeRun::Done);
    }

    #[test]
    fn kmeans_progress_shows_restarts_then_the_curve() {
        let mut app = App::init();
        let kmeans = app.graph.add(BlockType::KMeans, iced::Point::ORIGIN);
        app.controls = Some(Arc::default());
        send(&mut app, Message::Run(RunEvent::Started(kmeans)));
        send(&mut app, Message::Run(RunEvent::Progress { node: kmeans, done: 3, total: 10 }));
        let line = |app: &App| app.journal.last().unwrap().status.clone();
        assert_eq!(line(&app), "essai 4 / 10");
        let _ = views::view(&app);
        send(&mut app, Message::Run(RunEvent::Finished(kmeans)));
        send(&mut app, Message::Run(RunEvent::Curve { node: kmeans, done: 0, total: 99 }));
        assert_eq!((line(&app), app.node_runs[&kmeans]), ("courbe des k : 1 / 99".to_string(), NodeRun::Running));
        assert_eq!(app.curve_progress[&kmeans], (0, 99));
        let _ = views::view(&app);
        send(&mut app, Message::Run(RunEvent::Finished(kmeans)));
        assert_eq!(line(&app), "terminé");
    }
}
