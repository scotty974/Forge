//! Exécution d'un graphe visuel avec le moteur `ml`, dans un thread à part.
//!
//! 1. `compile` traduit chaque bloc visuel en bloc moteur et chaque fil en lien
//!    (correspondance 1:1, les ports sont ceux du moteur).
//! 2. `run` exécute le pipeline avec `execute_with_events` et renvoie la
//!    progression à l'interface par un canal.
//! 3. Les résultats sont extraits en données simples (`Send`) : les modèles
//!    eux-mêmes (`Box<dyn Model>`) ne quittent pas le thread.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use iced::futures::channel::mpsc::UnboundedSender;
use ml::model::evaluate::EvaluationReport;
use ml::{
    classification::regression_logistic::LogisticRegression,
    input_treat::{dataset::Dataset, loader::load_csv},
    metrics::{
        classification::confusion_matrix::{BINARY_LABEL_EXPECTED, check_binary_labels},
        error::r2::r2,
    },
    model::{callback::Control, model::Model},
    pipelines::{
        block::{DATASET, MODEL, REPORT, X, Y, Y_TEST, Y_TRAIN},
        executor::{ExecEvent, execute_with_events},
        graph::{NodeId as LibId, Pipeline},
        value::Value,
    },
    preprocessing::one_hot::OneHotEncoder,
};

use crate::graph::{BlockType, Graph};

/// Pause, arrêt de l'entraînement et annulation, partagés avec l'interface.
#[derive(Debug, Default)]
pub struct Controls {
    pub paused: AtomicBool,
    /// Arrête l'entraînement en cours ; la suite du pipeline s'exécute.
    pub stop: AtomicBool,
    /// Annule tout le pipeline.
    pub cancel: AtomicBool,
}

#[derive(Debug, Clone)]
pub enum RunEvent {
    Started(usize),
    Losses { node: usize, chunk: Vec<f32> },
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
    pub fn model(&self, id: usize) -> Option<&ModelOut> {
        match self.nodes.get(&id) {
            Some(NodeOutput::Model(m)) => Some(m),
            _ => None,
        }
    }

    pub fn eval(&self, id: usize) -> Option<&EvalOut> {
        match self.nodes.get(&id) {
            Some(NodeOutput::Eval(e)) => Some(e),
            _ => None,
        }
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
    Eval(EvalOut),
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
            StopReason::Tolerance => "arrêt automatique",
            StopReason::MaxEpochs => "nombre maximal de passes atteint",
            StopReason::Manual => "arrêt manuel",
            StopReason::Direct => "calcul direct",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelOut {
    pub kind: BlockType,
    pub epochs: usize,
    pub max_epochs: usize,
    pub stop: StopReason,
    pub duration: Duration,
    pub losses: Vec<f32>,
    pub features: Vec<String>,
    /// Poids dans l'espace d'entrée du modèle (normalisé si une normalisation précède).
    /// Pour un classifieur : poids du logit (avant la sigmoïde).
    pub weights: Vec<f32>,
    pub bias: f32,
    /// Moyenne et écart-type de chaque variable, si les données ont été normalisées.
    pub scaling: Option<(Vec<f32>, Vec<f32>)>,
    /// Score sur le train : R² pour une régression, accuracy pour une classification.
    pub train_score: f32,
    pub n_train: usize,
    /// Plus proches voisins : les lignes mémorisées (pas de poids).
    pub neighbors: Option<Neighbors>,
}

/// Ce que mémorise un modèle des plus proches voisins.
#[derive(Debug, Clone)]
pub struct Neighbors {
    pub k: usize,
    /// Lignes d'apprentissage, dans l'espace d'entrée du modèle (normalisé si besoin).
    pub x: Vec<Vec<f32>>,
    pub y: Vec<f32>,
}

impl Neighbors {
    /// Part de « oui » parmi les k lignes les plus proches.
    pub fn vote(&self, row: &[f32]) -> f32 {
        let mut d: Vec<(f32, f32)> = self
            .x
            .iter()
            .zip(&self.y)
            .map(|(xi, &yi)| (xi.iter().zip(row).map(|(a, b)| (a - b).powi(2)).sum::<f32>(), yi))
            .collect();
        d.sort_by(|a, b| a.0.total_cmp(&b.0));
        let k = self.k.min(d.len()).max(1);
        d.iter().take(k).filter(|(_, y)| *y >= 0.5).count() as f32 / k as f32
    }
}

impl ModelOut {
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

    /// Prédiction à partir de valeurs brutes (non normalisées).
    /// Pour un classifieur : probabilité de la classe 1.
    pub fn predict(&self, raw: &[f32]) -> f32 {
        let scaled: Vec<f32> = raw
            .iter()
            .enumerate()
            .map(|(i, &v)| match &self.scaling {
                Some((mean, std)) => (v - mean[i]) / std[i],
                None => v,
            })
            .collect();
        if let Some(n) = &self.neighbors {
            return n.vote(&scaled);
        }
        let mut y = self.bias;
        for (&w, &x) in self.weights.iter().zip(&scaled) {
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
    Regression { r2: f32, mae: f32 },
    Classification { accuracy: f32, precision: f32, recall: f32, f1: f32 },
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
            Metrics::Regression { r2, mae } => vec![("R²", num(r2, 3)), ("MAE", num(mae, 2))],
            Metrics::Classification { accuracy, precision, recall, f1 } => vec![
                ("Accuracy", num(accuracy, 3)),
                ("Précision", num(precision, 3)),
                ("Rappel", num(recall, 3)),
                ("F1", num(f1, 3)),
            ],
        }
    }

    /// La métrique secondaire : MAE ou F1.
    pub fn second(&self) -> (&'static str, String) {
        match *self {
            Metrics::Regression { mae, .. } => ("MAE", crate::fmt::num(mae, 2)),
            Metrics::Classification { f1, .. } => ("F1", crate::fmt::num(f1, 3)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EvalOut {
    pub model: usize,
    pub metrics: Metrics,
    pub y_true: Vec<f32>,
    pub y_pred: Vec<f32>,
    /// Plus proches voisins : taux de bonnes réponses selon le nombre de voisins.
    pub k_curve: Option<KCurve>,
}

/// Taux de bonnes réponses pour k = 1, 2, … voisins (indice `i` ↔ `k = i + 1`).
#[derive(Debug, Clone)]
pub struct KCurve {
    /// Le nombre de voisins retenu par le modèle.
    pub k: usize,
    pub train: Vec<f32>,
    pub test: Vec<f32>,
    /// Lignes de vérification, dans l'espace d'entrée du modèle (pour le plan des classes).
    pub x_test: Vec<Vec<f32>>,
}

/// Au plus ce nombre de lignes interrogées par courbe : le calcul reste rapide.
const K_CURVE_ROWS: usize = 400;

/// Taux de bonnes réponses du vote des `k` plus proches (k = 1..=`k_max`) pour les
/// lignes `(xq, yq)`, comparées aux lignes mémorisées `(xr, yr)`. Même règle que le
/// moteur : « oui » seulement s'il a la majorité stricte.
fn accuracy_by_k(xr: &[Vec<f32>], yr: &[f32], xq: &[Vec<f32>], yq: &[f32], k_max: usize) -> Vec<f32> {
    let mut hits = vec![0usize; k_max];
    let step = (xq.len() / K_CURVE_ROWS).max(1);
    let mut n = 0;
    for (row, &truth) in xq.iter().zip(yq).step_by(step) {
        let mut d: Vec<(f32, bool)> = xr
            .iter()
            .zip(yr)
            .map(|(xi, &yi)| (xi.iter().zip(row).map(|(a, b)| (a - b).powi(2)).sum::<f32>(), yi == 1.0))
            .collect();
        d.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut ones = 0;
        for (i, (_, yes)) in d.iter().take(k_max).enumerate() {
            ones += *yes as usize;
            let pred = ones * 2 > i + 1;
            hits[i] += (pred == (truth >= 0.5)) as usize;
        }
        n += 1;
    }
    hits.iter().map(|h| *h as f32 / n.max(1) as f32).collect()
}

impl EvalOut {
    /// Matrice de confusion binaire : [[VN, FP], [FN, VP]] (ligne = réel, colonne = prédit).
    pub fn confusion(&self) -> [[usize; 2]; 2] {
        let mut m = [[0; 2]; 2];
        for (t, p) in self.y_true.iter().zip(&self.y_pred) {
            m[(*t >= 0.5) as usize][(*p >= 0.5) as usize] += 1;
        }
        m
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
    let mut temp_files = TempFiles::default();

    for node in &graph.nodes {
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
                let targets: Vec<String> = graph
                    .nodes
                    .iter()
                    .filter(|n| n.kind == BlockType::SelectTarget)
                    .filter(|n| graph.upstream(n.id, |k| k == BlockType::LoadCsv) == Some(node.id))
                    .map(|n| n.params.target.clone())
                    .collect();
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
        let id = p.add_blocks(params.engine(node.kind));
        gui_to_lib.insert(node.id, id);
        lib_to_gui.insert(id, node.id);
    }

    for e in &graph.edges {
        p.connect(
            gui_to_lib[&e.from],
            e.from_port,
            gui_to_lib[&e.to],
            e.to_port,
        )
        .map_err(|err| err.to_string())?;
    }

    // la cible doit exister dans le fichier
    for node in graph
        .nodes
        .iter()
        .filter(|n| n.kind == BlockType::SelectTarget)
    {
        if let Some(load) = graph.upstream(node.id, |k| k == BlockType::LoadCsv) {
            if texts[&load].contains(&node.params.target) {
                return Err(format!(
                    "La colonne « {} » contient du texte : elle ne peut pas servir de cible.",
                    node.params.target
                ));
            }
            if !headers[&load].contains(&node.params.target) {
                return Err(format!(
                    "Colonne cible « {} » introuvable.",
                    node.params.target
                ));
            }
        }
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
    let last = match run_inner(&graph, &controls, &tx) {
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
    let c = compile(graph)?;
    let send = |ev: RunEvent| {
        let _ = tx.unbounded_send(ev);
    };

    let mut started: HashMap<LibId, Instant> = HashMap::new();
    let mut durations: HashMap<LibId, Duration> = HashMap::new();
    let mut losses: HashMap<LibId, Vec<f32>> = HashMap::new();
    let mut manual_stop: Vec<LibId> = Vec::new();
    let mut pending: Vec<f32> = Vec::new();
    let mut last_flush = Instant::now();

    let shop = execute_with_events(&c.pipeline, &mut |event| match event {
        ExecEvent::BlockStarted { node } => {
            if controls.cancel.load(Ordering::Relaxed) {
                return Control::Stop;
            }
            started.insert(node, Instant::now());
            if let Some(&g) = c.lib_to_gui.get(&node) {
                send(RunEvent::Started(g));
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
            // pause : on attend sans rendre la main au moteur
            let mut paused_at: Option<Instant> = None;
            while controls.paused.load(Ordering::Relaxed)
                && !controls.stop.load(Ordering::Relaxed)
                && !controls.cancel.load(Ordering::Relaxed)
            {
                paused_at.get_or_insert_with(Instant::now);
                std::thread::sleep(Duration::from_millis(25));
            }
            // le temps passé en pause ne compte pas dans la durée d'entraînement
            if let (Some(t), Some(start)) = (paused_at, started.get_mut(&node)) {
                *start += t.elapsed();
            }
            if controls.stop.load(Ordering::Relaxed) || controls.cancel.load(Ordering::Relaxed) {
                manual_stop.push(node);
                Control::Stop
            } else {
                Control::Continue
            }
        }
        ExecEvent::BlockFinished { node } => {
            if let Some(t) = started.get(&node) {
                durations.insert(node, t.elapsed());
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
    .map_err(err)?;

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
            BlockType::OneHotEncode => {
                let before = ctx.input(node.id, DATASET)?.as_dataset().map_err(err)?;
                let after = ctx.value(lib, DATASET)?.as_dataset().map_err(err)?;
                // colonnes constantes : on refait le fit (même réglage que le bloc) et
                // on demande à l'encodeur lui-même, seule source de la règle
                let skipped = if before.text_columns().is_empty() {
                    0
                } else {
                    let mut encoder = OneHotEncoder::new();
                    encoder.fit(before.text_columns()).map_err(err)?;
                    encoder.skipped_columns().len()
                };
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
            | BlockType::KNearestNeighbors => {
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
                NodeOutput::Model(ctx.model(node.id, stop, l, durations.get(&lib))?)
            }
            BlockType::Evaluate => {
                let report = ctx.value(lib, REPORT)?.as_report().map_err(err)?;
                let metrics = match *report {
                    EvaluationReport::Regression { r2, mae, .. } => Metrics::Regression { r2, mae },
                    EvaluationReport::Classification { accuracy, precision, recall, f1, .. } => {
                        Metrics::Classification { accuracy, precision, recall, f1 }
                    }
                };
                let model = graph.input_link(node.id, MODEL).ok_or("Aucun modèle relié")?;
                let y_test = ctx.input(node.id, Y)?.as_target().map_err(err)?;
                let k_curve = match graph.node(model.from) {
                    Some(m) if m.kind == BlockType::KNearestNeighbors => {
                        let x_train = ctx.input(m.id, X)?.as_features().map_err(err)?;
                        let y_train = ctx.input(m.id, Y)?.as_target().map_err(err)?;
                        let x_test = ctx.input(node.id, X)?.as_features().map_err(err)?;
                        let k_max = m.params.k.max(25).min(y_train.len());
                        Some(KCurve {
                            k: m.params.k,
                            train: accuracy_by_k(x_train, y_train, x_train, y_train, k_max),
                            test: accuracy_by_k(x_train, y_train, x_test, y_test, k_max),
                            x_test: x_test.to_vec(),
                        })
                    }
                    _ => None,
                };
                NodeOutput::Eval(EvalOut {
                    model: model.from,
                    metrics,
                    y_true: y_test.to_vec(),
                    y_pred: report.predictions().to_vec(),
                    k_curve,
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
        ForgeError::TooManyCategories { column, count, max, .. } => format!(
            "La colonne « {column} » a {count} valeurs différentes : trop pour l'encoder (max {max}). Excluez-la dans l'onglet Données."
        ),
        ForgeError::InvalidParameter { name: "class label", expected, .. } if expected == BINARY_LABEL_EXPECTED => {
            "La cible doit contenir uniquement 0 et 1 : la classification multi-classe n'est pas encore prise en charge."
                .to_string()
        }
        ForgeError::ConstantTarget { .. } => "La cible est constante dans les données notées (jeu de test ou pli de validation croisée) : le R² est indéfini. Agrandissez le jeu de test, réduisez le nombre de plis ou choisissez MAE.".to_string(),
        e => e.to_string(),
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

    fn model(
        &self,
        gui: usize,
        stop: StopReason,
        losses: Vec<f32>,
        duration: Option<&Duration>,
    ) -> Result<ModelOut, String> {
        let node = self.graph.node(gui).ok_or("Bloc introuvable")?;
        let lib = self.c.gui_to_lib[&gui];
        let model = self.value(lib, MODEL)?.as_model().map_err(err)?;
        let x_train = self.input(gui, X)?.as_features().map_err(err)?;
        let y_train = self.input(gui, Y)?.as_target().map_err(err)?;
        let n_features = x_train.first().map_or(0, Vec::len);
        // classifieurs binaires : une cible multi-classe fausserait le score
        // d'entraînement (seuil 0.5) même sans bloc « Évaluer »
        if node.kind.is_classifier() {
            check_binary_labels("Studio::model", y_train).map_err(err)?;
        }

        let (weights, bias) = if node.kind == BlockType::KNearestNeighbors {
            // pas de poids : le modèle compare aux lignes mémorisées
            (Vec::new(), 0.0)
        } else if node.kind.is_classifier() {
            // la sortie est seuillée (0 ou 1) : les sondes ne donnent pas les poids.
            // L'entraînement est déterministe (poids nuls au départ, gradient sur tout le
            // lot) : le rejouer sur le même nombre d'epochs redonne exactement le modèle,
            // y compris après un arrêt anticipé ou manuel.
            if losses.is_empty() {
                (vec![0.0; n_features], 0.0)
            } else {
                let mut replay = LogisticRegression::new(node.params.lr, losses.len());
                replay.fit(x_train, y_train).map_err(err)?;
                (replay.weights().to_vec(), replay.bias())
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

        let pred = model.predict(x_train).map_err(err)?;
        let features = self
            .graph
            .upstream(gui, |k| k == BlockType::SelectTarget)
            .map(|s| self.features(s))
            .filter(|f| f.len() == n_features)
            .unwrap_or_else(|| (1..=n_features).map(|i| format!("x{i}")).collect());

        Ok(ModelOut {
            kind: node.kind,
            epochs: if node.kind.is_iterative() {
                losses.len()
            } else {
                1
            },
            max_epochs: node.params.epochs,
            stop,
            duration: duration.copied().unwrap_or_default(),
            losses,
            features,
            weights,
            bias,
            scaling,
            train_score: if node.kind.is_classifier() {
                let hits = pred.iter().zip(y_train).filter(|(p, y)| (**p >= 0.5) == (**y >= 0.5)).count();
                hits as f32 / y_train.len().max(1) as f32
            } else {
                r2(y_train, &pred).map_err(err)?
            },
            n_train: y_train.len(),
            neighbors: (node.kind == BlockType::KNearestNeighbors).then(|| Neighbors {
                k: node.params.k,
                x: x_train.to_vec(),
                y: y_train.to_vec(),
            }),
        })
    }
}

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
        let total: usize = e.confusion().iter().flatten().sum();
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
        assert_eq!(m.neighbors.as_ref().unwrap().k, 3);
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
        assert_eq!(e, "La colonne « ville » contient du texte : elle ne peut pas servir de cible.");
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
            "La colonne « id » a 60 valeurs différentes : trop pour l'encoder (max 50). Excluez-la dans l'onglet Données."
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
            "La colonne « id » a 60 valeurs différentes : trop pour l'encoder (max 50). Excluez-la dans l'onglet Données."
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

    // ---------- classification binaire uniquement ----------

    const MULTICLASS_FR: &str =
        "La cible doit contenir uniquement 0 et 1 : la classification multi-classe n'est pas encore prise en charge.";

    #[test]
    fn err_explains_non_binary_labels_in_french() {
        use ml::error::error::ForgeError;
        for context in ["confusion_matrix", "cross_validate", "GridSearch::fit", "Studio::model"] {
            let e = err(ForgeError::InvalidParameter { context, name: "class label", value: 2.0, expected: BINARY_LABEL_EXPECTED });
            assert_eq!(e, MULTICLASS_FR);
        }
        // l'erreur produite par la bibliothèque est bien reconnue
        let lib = ml::metrics::classification::confusion_matrix::confusion_matrix(&[0.0, 1.0], &[2.0, 1.0]).unwrap_err();
        assert_eq!(err(lib), MULTICLASS_FR);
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
        assert_ne!(err(make()), MULTICLASS_FR);
        // une autre erreur InvalidParameter n'est pas touchée non plus
        let other = ForgeError::InvalidParameter { context: "x", name: "lr", value: -1.0, expected: BINARY_LABEL_EXPECTED };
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
    fn three_class_target_fails_with_a_french_message() {
        for kind in [BlockType::KNearestNeighbors, BlockType::LogisticRegression] {
            for with_eval in [true, false] {
                let name = format!("forge_studio_three_class_{}_{with_eval}.csv", kind.key());
                let g = three_class_graph(&name, kind, with_eval);
                assert!(g.unconnected_inputs().is_empty());
                let e = run_sync(g).err().unwrap_or_else(|| panic!("{kind:?} eval={with_eval} : erreur attendue"));
                assert_eq!(e, MULTICLASS_FR, "{kind:?} eval={with_eval}");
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
}
