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
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use iced::futures::channel::mpsc::UnboundedSender;
use ml::model::evaluate::EvaluationReport;
use ml::{
    classification::regression_logistic::LogisticRegression,
    input_treat::loader::load_csv,
    metrics::{classification::roc::RocCurve, error::r2::r2},
    model::{callback::Control, model::Model},
    pipelines::{
        block::{MODEL, REPORT, X, Y, Y_TEST, Y_TRAIN},
        executor::{ExecEvent, execute_with_events},
        graph::{NodeId as LibId, Pipeline},
        value::Value,
    },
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
    Regression { r2: f32, mae: f32, rmse: f32 },
    /// `auc` : absente si les lignes de vérification sont toutes de la même classe.
    Classification { accuracy: f32, precision: f32, recall: f32, f1: f32, auc: Option<f32> },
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
            Metrics::Classification { accuracy, precision, recall, f1, auc } => {
                let mut all = vec![
                    ("Accuracy", num(accuracy, 3)),
                    ("Précision", num(precision, 3)),
                    ("Rappel", num(recall, 3)),
                    ("F1", num(f1, 3)),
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
    /// Classifieurs : la courbe ROC sur les lignes de vérification.
    pub roc: Option<RocCurve>,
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
    /// Colonnes de chaque bloc « Charger CSV » (après exclusion).
    headers: HashMap<usize, Vec<String>>,
    rows: HashMap<usize, usize>,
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
    let mut rows = HashMap::new();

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
                // les cibles en aval ne sont jamais retirées
                let targets: Vec<String> = graph
                    .edges
                    .iter()
                    .filter(|e| e.from == node.id)
                    .filter_map(|e| graph.node(e.to))
                    .filter(|n| n.kind == BlockType::SelectTarget)
                    .map(|n| n.params.target.clone())
                    .collect();
                let excluded: Vec<&String> = params
                    .excluded
                    .iter()
                    .filter(|c| all.contains(c) && !targets.contains(c))
                    .collect();
                if !excluded.is_empty() {
                    params.path = write_filtered_csv(node.id, &all, dataset.rows(), &excluded)?;
                }
                let kept: Vec<String> = all
                    .iter()
                    .filter(|h| !excluded.contains(h))
                    .cloned()
                    .collect();
                headers.insert(node.id, kept);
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
        rows,
    })
}

fn write_filtered_csv(
    id: usize,
    headers: &[String],
    rows: &[Vec<f32>],
    excluded: &[&String],
) -> Result<String, String> {
    let keep: Vec<usize> = (0..headers.len())
        .filter(|&i| !excluded.contains(&&headers[i]))
        .collect();
    let mut out = keep
        .iter()
        .map(|&i| headers[i].as_str())
        .collect::<Vec<_>>()
        .join(",");
    out.push('\n');
    for row in rows {
        let line: Vec<String> = keep.iter().map(|&i| row[i].to_string()).collect();
        out.push_str(&line.join(","));
        out.push('\n');
    }
    let path = std::env::temp_dir().join(format!("forge_studio_{}_{id}.csv", std::process::id()));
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
    .map_err(|e| e.to_string())?;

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
                cols: c.headers[&node.id].len(),
            },
            BlockType::SelectTarget => NodeOutput::Target {
                features: ctx.features(node.id).len(),
            },
            BlockType::TrainTestSplit => NodeOutput::Split {
                train: ctx.value(lib, Y_TRAIN)?.as_target().map_err(err)?.len(),
                test: ctx.value(lib, Y_TEST)?.as_target().map_err(err)?.len(),
            },
            BlockType::Normalisation => NodeOutput::Norm,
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
                let (metrics, roc) = match report {
                    &EvaluationReport::Regression { r2, mae, rmse, .. } => (Metrics::Regression { r2, mae, rmse }, None),
                    &EvaluationReport::Classification { accuracy, precision, recall, f1, ref roc, .. } => {
                        let auc = roc.as_ref().map(RocCurve::auc);
                        (Metrics::Classification { accuracy, precision, recall, f1, auc }, roc.clone())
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
                    roc,
                })
            }
        };
        result.nodes.insert(node.id, out);
    }
    Ok(result)
}

fn err(e: ml::error::error::ForgeError) -> String {
    e.to_string()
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

    /// Noms des variables d'un bloc « Choisir la cible ».
    fn features(&self, select: usize) -> Vec<String> {
        let target = self
            .graph
            .node(select)
            .map(|n| n.params.target.clone())
            .unwrap_or_default();
        self.graph
            .upstream(select, |k| k == BlockType::LoadCsv)
            .and_then(|l| self.c.headers.get(&l))
            .map(|h| h.iter().filter(|c| **c != target).cloned().collect())
            .unwrap_or_default()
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
        // la courbe ROC passe par le point donné par les réponses du modèle (seuil de 50 %)
        let [[tn, fp], [fn_, tp]] = e.confusion();
        let (fpr, tpr) = (fp as f32 / (fp + tn) as f32, tp as f32 / (tp + fn_) as f32);
        let roc = e.roc.as_ref().expect("courbe ROC attendue");
        assert!(roc.points.iter().any(|p| (p.fpr, p.tpr) == (fpr, tpr)), "({fpr}, {tpr})");
        assert!(e.metrics.all().iter().any(|(name, _)| *name == "AUC"));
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
}
