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
    input_treat::loader::load_csv,
    metrics::error::r2::r2,
    model::callback::Control,
    pipelines::{
        block::{MODEL, REPORT, X, X_TRAIN, Y, Y_TEST, Y_TRAIN},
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
            StopReason::Tolerance => "tolérance atteinte",
            StopReason::MaxEpochs => "epochs maximum",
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
    pub weights: Vec<f32>,
    pub bias: f32,
    /// Moyenne et écart-type de chaque variable, si les données ont été normalisées.
    pub scaling: Option<(Vec<f32>, Vec<f32>)>,
    pub r2_train: f32,
    pub n_train: usize,
}

impl ModelOut {
    pub fn early_stopped(&self) -> bool {
        self.stop == StopReason::Tolerance
    }

    /// Prédiction à partir de valeurs brutes (non normalisées).
    pub fn predict(&self, raw: &[f32]) -> f32 {
        let mut y = self.bias;
        for (i, (&w, &v)) in self.weights.iter().zip(raw).enumerate() {
            let x = match &self.scaling {
                Some((mean, std)) => (v - mean[i]) / std[i],
                None => v,
            };
            y += w * x;
        }
        y
    }
}

#[derive(Debug, Clone)]
pub struct EvalOut {
    pub model: usize,
    pub r2: f32,
    pub mae: f32,
    pub y_true: Vec<f32>,
    pub y_pred: Vec<f32>,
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
        return Err("L'atelier est vide : ajoutez un bloc « Charger CSV ».".into());
    }
    if let Some((id, port)) = graph.unconnected_inputs().first() {
        let title = graph.kind(*id).map_or("?", BlockType::title);
        return Err(format!("Entrée « {port} » de « {title} » non branchée."));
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
            BlockType::SimpleRegression | BlockType::MultipleRegression => {
                let stop = if node.kind == BlockType::SimpleRegression {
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
                let EvaluationReport::Regression {
                    r2,
                    mae,
                    predictions,
                } = report
                else {
                    return Err(
                        "L'affichage des modèles de classification n'est pas encore disponible."
                            .into(),
                    );
                };
                let model = graph.input_link(node.id, MODEL).ok_or("model absent")?;
                NodeOutput::Eval(EvalOut {
                    model: model.from,
                    r2: *r2,
                    mae: *mae,
                    y_true: ctx.input(node.id, Y)?.as_target().map_err(err)?.to_vec(),
                    y_pred: predictions.clone(),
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
            .ok_or_else(|| format!("Entrée « {port} » non branchée"))?;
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
        let node = self.graph.node(gui).ok_or("bloc absent")?;
        let lib = self.c.gui_to_lib[&gui];
        let model = self.value(lib, MODEL)?.as_model().map_err(err)?;
        let x_train = self.input(gui, X)?.as_features().map_err(err)?;
        let y_train = self.input(gui, Y)?.as_target().map_err(err)?;
        let n_features = x_train.first().map_or(0, Vec::len);

        // modèle linéaire : on retrouve biais et poids en le sondant
        let mut probes = vec![vec![0.0; n_features]];
        for i in 0..n_features {
            let mut e = vec![0.0; n_features];
            e[i] = 1.0;
            probes.push(e);
        }
        let out = model.predict(&probes).map_err(err)?;
        let bias = out[0];
        let weights: Vec<f32> = out[1..].iter().map(|v| v - bias).collect();

        // x vient-il d'une normalisation ? alors on garde moyenne et écart-type
        let x_link = self.graph.input_link(gui, X).ok_or("x absent")?;
        let scaling = if self.graph.kind(x_link.from) == Some(BlockType::Normalisation) {
            let raw = self
                .input(x_link.from, X_TRAIN)?
                .as_features()
                .map_err(err)?;
            Some(mean_std(raw))
        } else {
            None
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
            epochs: if node.kind == BlockType::MultipleRegression {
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
            r2_train: r2(y_train, &pred).map_err(err)?,
            n_train: y_train.len(),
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
        assert!(r.eval(eval).unwrap().r2 > 0.99);
        assert_eq!(m.features, vec!["a".to_string(), "b".to_string()]);
        // la prédiction depuis les valeurs brutes retrouve y = 3a - 2b + 5
        let y = m.predict(&[10.0, 3.0]);
        assert!((y - 29.0).abs() < 0.5, "prédit {y}");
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
        assert!(e.contains("non branchée"), "{e}");
    }

    #[test]
    fn missing_file_is_reported() {
        let g = Graph::demo("introuvable.csv".into(), "y".into());
        assert!(run_sync(g).is_err());
    }
}
