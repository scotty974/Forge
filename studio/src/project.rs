//! Fichiers projet `.forge` : la construction du pipeline (blocs, réglages,
//! positions, fils), en JSON. Les résultats d'exécution ne sont pas enregistrés.
//!
//! ```json
//! {
//!   "format": "forge-studio/pipeline",
//!   "version": 1,
//!   "blocks": [{ "id": 1, "type": "load_csv", "position": { "x": 60, "y": 80 }, "params": { … } }],
//!   "links":  [{ "from": 1, "from_port": "dataset", "to": 2, "to_port": "dataset" }]
//! }
//! ```
//!
//! Les identifiants du fichier ne servent qu'à relier les fils : au chargement,
//! les blocs reçoivent de nouveaux identifiants. Les chemins CSV situés sous le
//! dossier du projet sont écrits relativement à lui, pour pouvoir déplacer le
//! dossier entier.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use iced::Point;
use ml::pipelines::graph::Pipeline;
use serde::{Deserialize, Serialize};

use crate::graph::{BlockType, Graph, Params};

pub const EXTENSION: &str = "forge";
pub const FORMAT: &str = "forge-studio/pipeline";
pub const VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
pub struct ProjectFile {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub blocks: Vec<BlockFile>,
    #[serde(default)]
    pub links: Vec<LinkFile>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BlockFile {
    pub id: usize,
    #[serde(rename = "type")]
    pub kind: String,
    pub position: Position,
    #[serde(default)]
    pub params: Params,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Position {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LinkFile {
    pub from: usize,
    pub from_port: String,
    pub to: usize,
    pub to_port: String,
}

/// Un projet relu : le graphe reconstruit et ce qui n'a pas pu l'être.
#[derive(Debug)]
pub struct Loaded {
    pub graph: Graph,
    pub warnings: Vec<String>,
}

pub fn is_project(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(EXTENSION))
}

/// Ajoute l'extension `.forge` si elle manque.
pub fn with_extension(path: PathBuf) -> PathBuf {
    if is_project(&path) { path } else { path.with_extension(EXTENSION) }
}

// ---------- écriture ----------

pub fn to_file(graph: &Graph, base: Option<&Path>) -> ProjectFile {
    let blocks = graph
        .nodes
        .iter()
        .map(|n| {
            let mut params = n.params.clone();
            params.path = relative_to(&params.path, base);
            BlockFile { id: n.id, kind: n.kind.key().into(), position: Position { x: n.pos.x, y: n.pos.y }, params }
        })
        .collect();
    let links = graph
        .edges
        .iter()
        .map(|e| LinkFile { from: e.from, from_port: e.from_port.into(), to: e.to, to_port: e.to_port.into() })
        .collect();
    ProjectFile { format: FORMAT.into(), version: VERSION, blocks, links }
}

pub fn to_json(graph: &Graph, base: Option<&Path>) -> String {
    serde_json::to_string_pretty(&to_file(graph, base)).expect("un projet se sérialise toujours")
}

pub fn save(graph: &Graph, path: &Path) -> Result<(), String> {
    let json = to_json(graph, path.parent());
    std::fs::write(path, json).map_err(|e| format!("Enregistrement impossible : {e}"))
}

fn relative_to(path: &str, base: Option<&Path>) -> String {
    match base.and_then(|b| Path::new(path).strip_prefix(b).ok()) {
        Some(rel) if !path.is_empty() => rel.to_string_lossy().replace('\\', "/"),
        _ => path.to_string(),
    }
}

// ---------- lecture ----------

pub fn open(path: &Path) -> Result<Loaded, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Lecture impossible : {e}"))?;
    from_json(&text, path.parent())
}

/// Relit un projet. Seul un fichier illisible est une erreur : un bloc inconnu
/// ou un fil invalide est écarté et signalé dans `warnings`.
pub fn from_json(text: &str, base: Option<&Path>) -> Result<Loaded, String> {
    let file: ProjectFile =
        serde_json::from_str(text).map_err(|e| format!("Ce fichier n'est pas un projet Forge Lab valide ({e})."))?;
    if file.format != FORMAT {
        return Err(format!("Format « {} » inconnu : ce n'est pas un projet Forge Lab.", file.format));
    }
    if file.version > VERSION {
        return Err(format!(
            "Ce projet a été enregistré par une version plus récente de Forge Lab (format {}, cette version lit jusqu'au format {VERSION}). Mettez à jour Forge Lab pour l'ouvrir.",
            file.version
        ));
    }

    let mut graph = Graph::default();
    let mut warnings = Vec::new();
    let mut ids: HashMap<usize, usize> = HashMap::new();

    for b in file.blocks {
        let Some(kind) = BlockType::from_key(&b.kind) else {
            warnings.push(format!("Bloc #{} de type « {} » inconnu : ignoré.", b.id, b.kind));
            continue;
        };
        if ids.contains_key(&b.id) {
            warnings.push(format!("Identifiant de bloc #{} en double : second bloc ignoré.", b.id));
            continue;
        }
        let mut params = b.params;
        params.path = resolve(&params.path, base);
        let pos = Point::new(finite(b.position.x), finite(b.position.y));
        ids.insert(b.id, graph.add_with(kind, pos, params));
    }

    for l in file.links {
        let label = format!("#{}.{} → #{}.{}", l.from, l.from_port, l.to, l.to_port);
        let (Some(&from), Some(&to)) = (ids.get(&l.from), ids.get(&l.to)) else {
            warnings.push(format!("Lien {label} : bloc introuvable, lien ignoré."));
            continue;
        };
        if graph.input_link(to, &l.to_port).is_some() {
            warnings.push(format!("Lien {label} : entrée déjà reliée, lien ignoré."));
            continue;
        }
        if let Err(e) = graph.connect(from, &l.from_port, to, &l.to_port) {
            warnings.push(format!("Lien {label} ignoré : {e}."));
        }
    }

    // le moteur revalide la construction, comme avant une exécution
    if !graph.nodes.is_empty() {
        if let Err(e) = ml::pipelines::validate::validate(&engine_pipeline(&graph)) {
            warnings.push(format!("Projet incomplet : {e}."));
        }
    }

    Ok(Loaded { graph, warnings })
}

/// Le pipeline moteur équivalent, sans lire les fichiers : pour `validate`.
fn engine_pipeline(graph: &Graph) -> Pipeline {
    let mut p = Pipeline::new();
    let ids: HashMap<usize, usize> = graph.nodes.iter().map(|n| (n.id, p.add_blocks(n.params.engine(n.kind)))).collect();
    for e in &graph.edges {
        // déjà vérifié par Graph::connect ; une erreur ici serait relevée par validate
        let _ = p.connect(ids[&e.from], e.from_port, ids[&e.to], e.to_port);
    }
    p
}

fn resolve(path: &str, base: Option<&Path>) -> String {
    let p = Path::new(path);
    match base {
        Some(b) if !path.is_empty() && p.is_relative() => b.join(p).to_string_lossy().to_string(),
        _ => path.to_string(),
    }
}

fn finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo() -> Graph {
        let mut g = Graph::demo("C:/projets/maison/data/immobilier.csv".into(), "prix".into());
        let reg = g.first(|k| k == BlockType::MultipleRegression).unwrap();
        g.node_mut(reg).unwrap().params.lr = 0.02;
        g
    }

    #[test]
    fn round_trip_keeps_blocks_params_positions_and_links() {
        let g = demo();
        let loaded = from_json(&to_json(&g, None), None).unwrap();
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
        let h = loaded.graph;
        assert_eq!(h.nodes.len(), g.nodes.len());
        assert_eq!(h.edges.len(), g.edges.len());
        for (a, b) in g.nodes.iter().zip(&h.nodes) {
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.pos, b.pos);
            assert_eq!(a.params, b.params);
        }
        assert!(h.unconnected_inputs().is_empty());
    }

    #[test]
    fn csv_paths_are_relative_to_the_project_folder() {
        let g = demo();
        let base = Path::new("C:/projets/maison");
        let file = to_file(&g, Some(base));
        let load = file.blocks.iter().find(|b| b.kind == "load_csv").unwrap();
        assert_eq!(load.params.path, "data/immobilier.csv");

        let back = from_json(&to_json(&g, Some(base)), Some(base)).unwrap().graph;
        let path = &back.first(|k| k == BlockType::LoadCsv).and_then(|i| back.node(i)).unwrap().params.path;
        assert_eq!(Path::new(path), Path::new("C:/projets/maison/data/immobilier.csv"));
    }

    #[test]
    fn invalid_links_and_unknown_blocks_are_reported_not_fatal() {
        let json = r#"{
            "format": "forge-studio/pipeline", "version": 1,
            "blocks": [
                { "id": 1, "type": "load_csv", "position": { "x": 0, "y": 0 } },
                { "id": 2, "type": "select_target", "position": { "x": 300, "y": 0 }, "params": { "target": "prix" } },
                { "id": 3, "type": "train_test_split", "position": { "x": 600, "y": 0 } },
                { "id": 9, "type": "random_forest", "position": { "x": 0, "y": 0 } }
            ],
            "links": [
                { "from": 1, "from_port": "dataset", "to": 2, "to_port": "dataset" },
                { "from": 2, "from_port": "x", "to": 3, "to_port": "y" },
                { "from": 2, "from_port": "x", "to": 9, "to_port": "x" },
                { "from": 2, "from_port": "nope", "to": 3, "to_port": "x" }
            ]
        }"#;
        let loaded = from_json(json, None).unwrap();
        assert_eq!(loaded.graph.nodes.len(), 3);
        assert_eq!(loaded.graph.edges.len(), 1);
        // bloc inconnu, type incompatible, bloc introuvable, port inconnu, puis validate
        assert_eq!(loaded.warnings.len(), 5, "{:?}", loaded.warnings);
        assert!(loaded.warnings.last().unwrap().starts_with("Projet incomplet"));
        let target = loaded.graph.first(|k| k == BlockType::SelectTarget).unwrap();
        assert_eq!(loaded.graph.node(target).unwrap().params.target, "prix");
        // réglage absent : valeur par défaut
        let split = loaded.graph.first(|k| k == BlockType::TrainTestSplit).unwrap();
        assert_eq!(loaded.graph.node(split).unwrap().params.test_size, 0.2);
    }

    #[test]
    fn rejects_other_formats_and_newer_versions() {
        assert!(from_json("pas du json", None).is_err());
        assert!(from_json(r#"{ "format": "autre", "version": 1 }"#, None).is_err());
        assert!(from_json(r#"{ "format": "forge-studio/pipeline", "version": 99 }"#, None).is_err());
        assert!(from_json(r#"{ "format": "forge-studio/pipeline", "version": 1 }"#, None).unwrap().graph.nodes.is_empty());
    }

    #[test]
    fn extension_is_added_when_missing() {
        assert_eq!(with_extension(PathBuf::from("a/projet")), PathBuf::from("a/projet.forge"));
        assert_eq!(with_extension(PathBuf::from("a/p.FORGE")), PathBuf::from("a/p.FORGE"));
    }

    // ---------- « Optimiser les paramètres » ----------

    /// La démo avec « Optimiser les paramètres » à la place du modèle, réglages non standards.
    fn search_graph() -> (Graph, usize) {
        use crate::graph::{Preset, ScoreChoice, SearchModel};
        let mut g = demo();
        let id = g.first(BlockType::is_model).unwrap();
        let n = g.node_mut(id).unwrap();
        n.kind = BlockType::GridSearch;
        n.params = Params::for_kind(BlockType::GridSearch).with_preset(SearchModel::Logistic, Preset::Wide);
        n.params.grid_lr = vec![1.5e-6, 0.12345678, 0.1];
        n.params.grid_epochs = vec![7, 12_345];
        n.params.grid_alpha = vec![0.3];
        n.params.grid_k = vec![2, 4];
        n.params.n_splits = 7;
        n.params.scoring = ScoreChoice::Recall;
        (g, id)
    }

    #[test]
    fn round_trip_keeps_a_grid_search_node() {
        let (g, id) = search_graph();
        let loaded = from_json(&to_json(&g, None), None).unwrap();
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
        let h = loaded.graph;
        let back = h.first(|k| k == BlockType::GridSearch).and_then(|i| h.node(i)).unwrap();
        assert_eq!(back.params, g.node(id).unwrap().params);
        assert_eq!(back.model_kind(), BlockType::LogisticRegression);
        assert!(h.unconnected_inputs().is_empty());
        // les mêmes fils, aux identifiants près
        let wires = |g: &Graph| -> Vec<_> {
            g.edges.iter().map(|e| (g.kind(e.from).unwrap(), e.from_port, g.kind(e.to).unwrap(), e.to_port)).collect()
        };
        assert_eq!(wires(&h), wires(&g));
    }

    #[test]
    fn round_trip_keeps_a_cross_validation_and_its_split() {
        use crate::graph::SplitChoice;
        let mut g = demo();
        let cv = g.add(BlockType::CrossValidate, Point::new(10.0, 20.0));
        g.node_mut(cv).unwrap().params.split = SplitChoice::KFold;
        let split = g.first(|k| k == BlockType::TrainTestSplit).unwrap();
        g.connect(split, "x_train", cv, "x").unwrap();
        g.connect(split, "y_train", cv, "y").unwrap();
        let json = to_json(&g, None);
        assert!(json.contains("\"cross_validate\"") && json.contains("\"split\": \"k_fold\""), "{json}");
        let loaded = from_json(&json, None).unwrap();
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
        let h = loaded.graph;
        assert_eq!(h.edges.len(), g.edges.len());
        let back = h.first(|k| k == BlockType::CrossValidate).and_then(|i| h.node(i)).unwrap();
        assert_eq!(back.params, g.node(cv).unwrap().params);
    }

    #[test]
    fn project_saved_before_the_split_choice_opens_with_an_automatic_split() {
        let (g, id) = search_graph();
        let mut json: serde_json::Value = serde_json::from_str(&to_json(&g, None)).unwrap();
        for b in json["blocks"].as_array_mut().unwrap() {
            assert!(b["params"].as_object_mut().unwrap().remove("split").is_some());
        }
        let loaded = from_json(&json.to_string(), None).unwrap();
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
        let h = loaded.graph;
        let back = h.first(|k| k == BlockType::GridSearch).and_then(|i| h.node(i)).unwrap();
        assert_eq!(back.params.split, crate::graph::SplitChoice::Auto);
        assert_eq!(back.params, g.node(id).unwrap().params);
    }

    #[test]
    fn project_saved_before_the_grid_search_opens_with_defaults() {
        // un projet de l'ancienne version : les nouveaux champs n'existent dans aucun bloc
        let g = demo();
        let mut json: serde_json::Value = serde_json::from_str(&to_json(&g, None)).unwrap();
        for b in json["blocks"].as_array_mut().unwrap() {
            let p = b["params"].as_object_mut().unwrap();
            for key in ["search_model", "grid_lr", "grid_epochs", "grid_alpha", "grid_k", "n_splits", "scoring"] {
                assert!(p.remove(key).is_some(), "champ {key} attendu");
            }
        }
        let loaded = from_json(&json.to_string(), None).unwrap();
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
        assert_eq!(loaded.graph.edges.len(), g.edges.len());
        assert_eq!(loaded.graph.nodes.len(), g.nodes.len());
        for (a, b) in g.nodes.iter().zip(&loaded.graph.nodes) {
            assert_eq!(a.kind, b.kind);
            // réglages d'origine gardés, nouveaux champs à leur valeur par défaut
            assert_eq!(a.params, b.params);
        }
    }

    #[test]
    fn penalties_and_kmeans_settings_are_saved_and_old_projects_have_none() {
        use crate::graph::PenaltyChoice;
        let mut g = demo();
        let model = g.first(BlockType::is_model).unwrap();
        let p = &mut g.node_mut(model).unwrap().params;
        (p.penalty, p.alpha, p.l1_ratio) = (PenaltyChoice::ElasticNet, 0.03, 0.25);
        let select = g.add(BlockType::SelectFeatures, iced::Point::new(10.0, 20.0));
        g.node_mut(select).unwrap().params.target = "espece".into();
        let kmeans = g.add(BlockType::KMeans, iced::Point::ORIGIN);
        let k = &mut g.node_mut(kmeans).unwrap().params;
        (k.k, k.n_init, k.max_iter, k.seed) = (5, 3, 50, 7);
        let (search, id) = search_graph();
        let mut s = search.node(id).unwrap().clone();
        (s.params.grid_logistic_alpha, s.params.grid_l1) = (vec![0.0, 0.1], vec![0.0, 1.0]);
        let gs = g.add(BlockType::GridSearch, iced::Point::ORIGIN);
        g.node_mut(gs).unwrap().params = s.params;
        let text = to_json(&g, None);
        // les blocs ajoutés ne sont pas reliés : seul « validate » s'en plaint
        let unwired = from_json(&text, None).unwrap().warnings;
        assert!(unwired.len() == 1 && unwired[0].starts_with("Projet incomplet"), "{unwired:?}");
        assert!(text.contains("\"k_means\"") && text.contains("\"select_features\"") && text.contains("\"elastic_net\""), "{text}");
        let loaded = from_json(&text, None).unwrap();
        for id in [model, select, kmeans, gs] {
            let (a, b) = (g.node(id).unwrap(), loaded.graph.nodes.iter().find(|n| n.kind == g.node(id).unwrap().kind && n.pos == g.node(id).unwrap().pos).unwrap());
            assert_eq!(a.params, b.params, "{:?}", a.kind);
        }

        // un projet d'avant : ni pénalité, ni part L1, ni forces pour la logistique
        let mut json: serde_json::Value = serde_json::from_str(&to_json(&demo(), None)).unwrap();
        for b in json["blocks"].as_array_mut().unwrap() {
            let p = b["params"].as_object_mut().unwrap();
            for key in ["penalty", "l1_ratio", "n_init", "max_iter", "seed", "grid_l1", "grid_logistic_alpha"] {
                assert!(p.remove(key).is_some(), "champ {key} attendu");
            }
        }
        let loaded = from_json(&json.to_string(), None).unwrap();
        for n in &loaded.graph.nodes {
            assert_eq!(n.params.penalty, PenaltyChoice::None);
            assert!(n.params.grid_logistic_alpha.is_empty() && n.params.grid_l1.is_empty());
        }
    }
}
