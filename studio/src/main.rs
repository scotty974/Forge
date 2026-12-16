#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! Forge Lab : le data scientist que vous n'avez pas. Un atelier visuel de
//! machine learning, bloc par bloc, propulsé par le moteur Forge.

mod charts;
mod editor;
mod files;
mod fmt;
mod graph;
mod icon;
mod project;
mod runner;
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
use ml::pipelines::value::ValueType;
use ml::preprocessing::one_hot::{OneHotEncoder, distinct_categories};

use graph::{BlockType, Fill, Graph};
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
    iced::application(App::new, App::update, views::view)
        .title(App::title)
        .theme(|_: &App| style::theme())
        .font(style::INTER_REGULAR)
        .font(style::INTER_SEMIBOLD)
        .default_font(style::REGULAR)
        .subscription(App::subscription)
        .window(iced::window::Settings {
            size: Size::new(1440.0, 900.0),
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
        let stats = describe(&dataset).map_err(|e| e.to_string())?;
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
                for row in dataset.rows() {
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

/// Valeurs en cours de saisie dans l'inspecteur.
#[derive(Debug, Clone, Default)]
pub struct Draft {
    pub lr: String,
    pub epochs: String,
    pub early_stop: bool,
    pub tol: String,
    pub alpha: String,
    pub k: String,
    pub fill: Fill,
    pub test_size: f32,
    pub shuffle: bool,
    pub target: Option<String>,
    pub error: Option<String>,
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
    /// Bloc modèle concerné.
    pub node: usize,
    /// Nom du bloc modèle (« Régression multiple »).
    pub model: &'static str,
    /// Comment l'entraînement s'est terminé (« arrêté tout seul »).
    pub stop: Option<&'static str>,
    pub lr: Option<f32>,
    pub normalized: bool,
    pub epochs: usize,
    pub metrics: Option<runner::Metrics>,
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
    DraftK(String),
    DraftFill(Fill),
    DraftTestSize(f32),
    DraftShuffle(bool),
    DraftTarget(String),
    ApplyDraft,
    ResetDraft,
    DeleteSelected,
    Duplicate,
    ChooseFile(usize),
    FileChosen(usize, Option<PathBuf>),
    LoadPath(usize, String),
    FileHovered(bool),
    FileDropped(PathBuf),
    // page Données
    SetTarget(String),
    ToggleFeature(String, bool),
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
    PredictInput(usize, String),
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
    pub prediction: Option<f32>,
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
            project_path: None,
            recent_projects: Vec::new(),
            unsaved: false,
            trained_at: None,
            show_details: false,
            knn_axes: (0, 1),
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

    /// Résultat du dernier run, s'il correspond encore au graphe affiché.
    pub fn fresh_result(&self) -> Option<&RunResult> {
        self.result.as_deref().filter(|_| !self.dirty)
    }

    pub fn model_out(&self) -> Option<&ModelOut> {
        self.result.as_deref().and_then(|r| r.model(self.model_id()?))
    }

    pub fn eval_out(&self) -> Option<&runner::EvalOut> {
        let r = self.result.as_deref()?;
        let model = self.model_id()?;
        self.graph.nodes.iter().find_map(|n| r.eval(n.id).filter(|e| e.model == model))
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
        if self.graph.nodes.is_empty() {
            return vec!["Le plan de travail est vide".into()];
        }
        let mut out = Vec::new();
        for n in &self.graph.nodes {
            let inputs = n.kind.inputs();
            let free: Vec<&str> = inputs.iter().map(|p| p.name).filter(|p| self.graph.input_link(n.id, p).is_none()).collect();
            let title = n.kind.title();
            let feeds_others = self.graph.edges.iter().any(|e| e.from == n.id);
            if !free.is_empty() && free.len() == inputs.len() && feeds_others {
                out.push(format!("« {title} » n'a aucune entrée reliée"));
            } else if !free.is_empty() && free.len() == inputs.len() {
                out.push(format!("« {title} » n'est relié à aucun bloc"));
            } else if !free.is_empty() {
                out.push(format!("« {title} » attend {}", free.join(", ")));
            }
            if n.kind == BlockType::LoadCsv && n.params.path.is_empty() {
                out.push(format!("« {title} » : aucun fichier sélectionné"));
            }
            if n.kind == BlockType::SelectTarget && n.params.target.is_empty() {
                out.push(format!("« {title} » : aucune colonne à prédire"));
            }
        }
        out
    }

    /// État de vérification pour la barre du bas : encre si tout va bien, cuivre sinon.
    pub fn validation(&self) -> (String, Color) {
        if self.graph.nodes.is_empty() {
            return ("Plan de travail vide".into(), style::MUTED);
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
            k: p.k.to_string(),
            fill: p.fill,
            test_size: p.test_size,
            shuffle: p.shuffle,
            target: (!p.target.is_empty()).then(|| p.target.clone()),
            error: None,
        };
    }

    fn load_file(&mut self, id: usize, path: String) {
        // chemin absolu : les récents restent valides quel que soit le dossier de lancement
        let path = std::path::absolute(&path).map_or(path, |p| p.to_string_lossy().to_string());
        match DataInfo::load(&path) {
            Ok(info) => {
                let headers = info.dataset.headers().to_vec();
                self.datasets.insert(path.clone(), info);
                files::remember(&mut self.recent, &path);
                self.refresh_nearby();
                if let Some(node) = self.graph.node_mut(id) {
                    node.params.path = path;
                    node.params.excluded.clear();
                }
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
                        if !headers.contains(&n.params.target) {
                            n.params.target = headers.last().cloned().unwrap_or_default();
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
        self.journal.clear();
        self.journal_index.clear();
        self.run_panel = true;
        self.prediction = None;

        let run = self.history.last().map_or(0, |r| r.run) + 1;
        self.pending_records = self.graph.nodes.iter().filter(|n| n.kind.is_model()).map(|n| RunRecord {
            run,
            node: n.id,
            model: n.kind.title(),
            stop: None,
            lr: n.kind.is_iterative().then_some(n.params.lr),
            normalized: self.graph.normalizer_of(n.id, ml::pipelines::block::X).is_some(),
            epochs: 0,
            metrics: None,
        }).collect();

        let controls = Arc::new(Controls::default());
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
                self.node_runs.insert(id, NodeRun::Done);
                if let Some(line) = self.journal_index.get(&id).and_then(|&i| self.journal.get_mut(i)) {
                    line.status = "terminé".into();
                    line.color = style::MUTED;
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
                            label: format!("passe {}", fmt::int(e)),
                            status: format!("erreur {}", fmt::num(loss, 1)),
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

    fn finish_failed(&mut self) {
        self.controls = None;
        self.paused = false;
        self.pending_records.clear();
        self.dirty = true;
    }

    fn reset_prediction_inputs(&mut self) {
        let Some(m) = self.model_out() else { return };
        let inputs = m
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
        self.predict_inputs = inputs;
        self.prediction = None;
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
            Message::CanvasResized(size) => self.canvas_size = size,
            Message::NodeMoved(id, pos) => {
                if let Some(n) = self.graph.node_mut(id) {
                    n.pos = pos;
                    self.unsaved = true;
                }
            }
            Message::Pan(delta) => self.offset = self.offset + delta,
            Message::ZoomAt(factor, screen) => {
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
                    let pad = 60.0;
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
            Message::DraftK(s) => self.draft.k = s,
            Message::DraftFill(f) => self.draft.fill = f,
            Message::DraftTestSize(v) => self.draft.test_size = v,
            Message::DraftShuffle(b) => self.draft.shuffle = b,
            Message::DraftTarget(t) => self.draft.target = Some(t),
            Message::ResetDraft => {
                if let Some(id) = self.selected {
                    self.open_draft(id);
                }
            }
            Message::ApplyDraft => {
                let Some(id) = self.selected else { return Task::none() };
                let d = self.draft.clone();
                let Some(node) = self.graph.node_mut(id) else { return Task::none() };
                let before = node.params.clone();
                match node.kind {
                    BlockType::MultipleRegression | BlockType::RidgeRegression | BlockType::LogisticRegression => {
                        let ridge = node.kind == BlockType::RidgeRegression;
                        let lr = fmt::parse(&d.lr).filter(|v| *v > 0.0);
                        let epochs = d.epochs.trim().replace(['\u{a0}', ' '], "").parse::<usize>().ok().filter(|e| *e > 0);
                        let tol = fmt::parse(&d.tol).filter(|v| *v >= 0.0);
                        // la pénalité ne concerne que la ridge : ailleurs on garde la valeur actuelle
                        let alpha = if ridge { fmt::parse(&d.alpha).filter(|v| *v >= 0.0) } else { Some(node.params.alpha) };
                        match (lr, epochs, tol, alpha) {
                            (Some(lr), Some(e), Some(t), Some(a)) => {
                                node.params.lr = lr;
                                node.params.epochs = e;
                                node.params.early_stop = d.early_stop;
                                node.params.tol = t;
                                node.params.alpha = a;
                            }
                            _ => {
                                self.draft.error = Some(if ridge {
                                    "Valeurs attendues : vitesse d'apprentissage supérieure à 0, nombre de passes entier, seuil d'arrêt positif (ex. 1e-6), pénalité positive ou nulle (ex. 1).".into()
                                } else {
                                    "Valeurs attendues : vitesse d'apprentissage supérieure à 0, nombre de passes entier, seuil d'arrêt positif (ex. 1e-6).".into()
                                });
                                return Task::none();
                            }
                        }
                    }
                    BlockType::KNearestNeighbors => match d.k.trim().parse::<usize>().ok().filter(|k| *k > 0) {
                        Some(k) => node.params.k = k,
                        None => {
                            self.draft.error = Some("Valeur attendue : un nombre entier de voisins supérieur à 0 (ex. 5).".into());
                            return Task::none();
                        }
                    },
                    BlockType::Impute => node.params.fill = d.fill,
                    BlockType::TrainTestSplit => {
                        node.params.test_size = d.test_size;
                        node.params.shuffle = d.shuffle;
                    }
                    BlockType::SelectTarget => {
                        if let Some(t) = d.target {
                            node.params.target = t;
                        }
                    }
                    _ => {}
                }
                self.draft.error = None;
                if node.params != before {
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
                return file_dialog(move |dialog| {
                    let dialog = dialog.add_filter("CSV", &["csv", "txt"]).set_title("Choisir un fichier CSV");
                    match dir {
                        Some(d) => dialog.set_directory(d),
                        None => dialog,
                    }
                    .pick_file()
                })
                .map(move |f| Message::FileChosen(id, f.map(|h| h.path().to_path_buf())));
            }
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
                    self.selected = Some(id);
                    self.open_draft(id);
                }
            }
            Message::FileChosen(id, Some(path)) => self.load_file(id, path.to_string_lossy().to_string()),
            Message::FileChosen(_, None) => {}

            // ---------- page Données ----------
            Message::SetTarget(t) => {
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
                let counts = !is_text || encoded_texts.contains(&col);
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
                    c.paused.store(self.paused, Ordering::Relaxed);
                }
            }
            Message::StopTraining => {
                if let Some(c) = &self.controls {
                    c.stop.store(true, Ordering::Relaxed);
                    self.paused = false;
                }
            }
            Message::CancelAll => {
                if let Some(c) = &self.controls {
                    c.cancel.store(true, Ordering::Relaxed);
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

            // ---------- résultats ----------
            Message::PredictInput(i, s) => {
                if let Some(v) = self.predict_inputs.get_mut(i) {
                    *v = s;
                }
            }
            Message::Predict => {
                let values: Option<Vec<f32>> = self.predict_inputs.iter().map(|s| fmt::parse(s)).collect();
                match (values, self.model_out()) {
                    (Some(v), Some(m)) => self.prediction = Some(m.predict(&v)),
                    (None, _) => self.notice = Some("Chaque champ doit contenir une valeur numérique.".into()),
                    _ => {}
                }
            }
            Message::ExportModel => {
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

    fn model_json(&self) -> Option<String> {
        let m = self.model_out()?;
        let value = serde_json::json!({
            "model": m.kind.key(),
            "target": self.target_name(),
            "features": m.features,
            "weights": m.weights,
            "bias": m.bias,
            "k": m.neighbors.as_ref().map(|n| n.k),
            "scaler": m.scaling.as_ref().map(|(mean, std)| serde_json::json!({ "mean": mean, "std": std })),
            "training": {
                "epochs": m.epochs,
                "max_epochs": m.max_epochs,
                "stop": m.stop.label(),
                "score_train": { "name": m.score_name(), "value": m.train_score },
                "n_train": m.n_train,
            },
            "evaluation": self.eval_out().map(|e| {
                let mut v = match e.metrics {
                    runner::Metrics::Regression { r2, mae } => serde_json::json!({ "r2": r2, "mae": mae }),
                    runner::Metrics::Classification { accuracy, precision, recall, f1 } => serde_json::json!({
                        "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
                    }),
                };
                v["n_test"] = e.y_true.len().into();
                v
            }),
        });
        serde_json::to_string_pretty(&value).ok()
    }

    fn report_markdown(&self) -> Option<String> {
        let m = self.model_out()?;
        let mut s = format!("# Rapport Forge Lab · {}\n\n", self.project_name());
        if let Some(d) = self.data() {
            s += &format!("- Fichier : `{}` ({} lignes)\n", d.name, d.dataset.n_row());
        }
        if let Some(t) = self.target_name() {
            s += &format!("- Cible : {t}\n");
        }
        s += &format!("- Variables : {}\n", m.features.join(", "));
        s += &format!("- Passes : {} (maximum {}, {})\n", m.epochs, m.max_epochs, m.stop.label());
        s += &format!("- Temps d'entraînement : {}\n", fmt::duration_ms(m.duration));
        s += &format!("- Modèle : {}\n", m.kind.title());
        s += &format!("- {} (apprentissage) : {}\n", m.score_name(), fmt::num(m.train_score, 4));
        if let Some(e) = self.eval_out() {
            for (name, value) in e.metrics.all() {
                s += &format!("- {name} (vérification) : {value}\n");
            }
        }
        if let Some(n) = &m.neighbors {
            s += &format!(
                "\n## Plus proches voisins\n\nChaque prédiction est le vote majoritaire des {} lignes d'apprentissage les plus proches (distance euclidienne), parmi {} lignes mémorisées.\n",
                n.k,
                n.y.len()
            );
        } else {
            s += if m.is_classifier() {
                "\n## Poids appris (logit)\n\n| Variable | Poids |\n|---|---|\n"
            } else {
                "\n## Poids appris\n\n| Variable | Poids |\n|---|---|\n"
            };
            for (f, w) in m.features.iter().zip(&m.weights) {
                s += &format!("| {f} | {} |\n", fmt::num(*w, 3));
            }
            s += &format!("| (biais) | {} |\n", fmt::num(m.bias, 3));
        }
        if !self.history.is_empty() {
            s += "\n## Historique des exécutions\n\n| Essai | Vitesse d'apprentissage | Normalisation | Passes | Score (vérification) | Autre mesure |\n|---|---|---|---|---|---|\n";
            for (i, r) in self.history.iter().enumerate() {
                s += &format!(
                    "| {} | {} | {} | {} | {} | {} |\n",
                    i + 1,
                    r.lr.map_or("—".into(), fmt::short),
                    if r.normalized { "Oui" } else { "Non" },
                    r.epochs,
                    r.metrics.map_or("—".into(), |m| format!("{} {}", m.score_name(), fmt::num(m.score(), 3))),
                    r.metrics.map_or("—".into(), |m| {
                        let (n, v) = m.second();
                        format!("{n} {v}")
                    }),
                );
            }
        }
        Some(s)
    }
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

pub type El<'a> = Element<'a, Message>;

#[cfg(test)]
mod tests {
    use super::*;
    use ml::pipelines::block::DATASET;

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
}
