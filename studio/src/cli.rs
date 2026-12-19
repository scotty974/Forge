//! La commande `forge` : le pipeline dessiné dans Forge Lab, lancé par un planificateur
//! ou une CI. Le bilan va sur la sortie standard, la progression et les erreurs sur la
//! sortie d'erreur ; le code de retour dit si l'entraînement a réussi. `forge serve` met
//! ensuite le modèle à disposition des autres applications.

use std::ffi::OsString;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};

use crate::graph::{BlockType, Graph};
use crate::runner::{self, Controls, RunEvent, RunResult};
use ml::parallel::{MAX_THREADS_PER_CORE, Parallelism};
use crate::{fmt, project};

const USAGE: &str = "\
Usage : forge run <pipeline.forge> [--out <modele.json>] [--threads <N>]
        forge serve <modele.json> [--port <8080>] [--host <127.0.0.1>]

run : entraîne le pipeline et enregistre le modèle, sans ouvrir Forge Lab.

  --out <modele.json>  fichier du modèle (par défaut : <pipeline>.modele.json, à côté du
                       pipeline). Un fichier existant est remplacé.
  --threads <N>        au plus N threads pour les entraînements indépendants (plis,
                       candidats, essais de KMeans). Par défaut (ou 0) : tous les cœurs ;
                       au plus 4 par cœur.
                       Le modèle et les scores ne dépendent pas de ce nombre.

Avec plusieurs modèles, chacun a son fichier : le nom du bloc est ajouté au nom choisi.
Un regroupement (K-moyennes) est enregistré de la même façon, avec son bilan : inertie,
silhouette et taille de chaque groupe.

serve : répond par HTTP aux demandes de prédiction, jusqu'à Ctrl+C. Pour un regroupement,
POST /cluster donne le groupe de chaque ligne envoyée.

  --port <8080>        port à écouter.
  --host <127.0.0.1>   adresse à écouter. Par défaut, cet ordinateur seulement ;
                       0.0.0.0 ouvre aussi l'accès aux autres machines du réseau.

Code de retour : 0 réussite, 1 échec, 2 commande incorrecte.";

const FAILED: u8 = 1;
const BAD_USAGE: u8 = 2;

#[derive(Debug, PartialEq)]
enum Command {
    Help,
    Run { pipeline: PathBuf, out: PathBuf, threads: Parallelism },
    Serve { model: PathBuf, address: SocketAddr },
}

pub fn main(args: &[OsString]) -> u8 {
    let done = match parse(args) {
        Ok(Command::Help) => Ok(USAGE.to_string()),
        Ok(Command::Run { pipeline, out, threads }) => run(&pipeline, &out, threads, &|line| eprintln!("{line}")),
        Ok(Command::Serve { model, address }) => serve(&model, address),
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            return BAD_USAGE;
        }
    };
    match done {
        Ok(text) => {
            println!("{text}");
            0
        }
        Err(e) => {
            eprintln!("Échec : {e}");
            FAILED
        }
    }
}

fn parse(args: &[OsString]) -> Result<Command, String> {
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h" || a == "help") {
        return Ok(Command::Help);
    }
    let rest = &args[1..];
    if args[0] == "run" {
        let (pipeline, [out, threads]) = read(rest, ["--out", "--threads"])?;
        let pipeline = pipeline.ok_or("Indiquez le pipeline à entraîner.")?;
        let out = out.map_or_else(|| pipeline.with_extension("modele.json"), PathBuf::from);
        // évite d'écraser le pipeline ou les données par une inversion d'arguments
        if !out.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
            return Err(format!("« {} » : le fichier du modèle doit finir par .json.", out.display()));
        }
        let threads = match threads {
            // 0 : tous les cœurs, comme sans l'option
            Some(n) => {
                let n: usize = n.to_str().and_then(|n| n.parse().ok()).ok_or("« --threads » attend un nombre entier (0 : tous les cœurs).")?;
                let max = Parallelism::max_threads();
                if n > max {
                    return Err(format!("« --threads » : au plus {max} sur cet ordinateur ({MAX_THREADS_PER_CORE} par cœur)."));
                }
                Parallelism::new(n)
            }
            None => Parallelism::default(),
        };
        Ok(Command::Run { pipeline, out, threads })
    } else if args[0] == "serve" {
        let (model, [port, host]) = read(rest, ["--port", "--host"])?;
        let model = model.ok_or("Indiquez le fichier du modèle à servir.")?;
        let port = match port {
            Some(p) => p.to_str().and_then(|p| p.parse().ok()).ok_or("« --port » attend un nombre entre 0 et 65535.")?,
            None => 8080,
        };
        let host = match host {
            Some(h) => h.to_str().and_then(|h| h.parse().ok()).ok_or("« --host » attend une adresse IP (ex. 127.0.0.1 ou 0.0.0.0).")?,
            None => IpAddr::V4(Ipv4Addr::LOCALHOST),
        };
        Ok(Command::Serve { model, address: SocketAddr::new(host, port) })
    } else {
        Err(format!("Commande « {} » inconnue.", args[0].to_string_lossy()))
    }
}

/// Sépare le fichier et la valeur de chaque option de `names`.
fn read<const N: usize>(args: &[OsString], names: [&str; N]) -> Result<(Option<PathBuf>, [Option<OsString>; N]), String> {
    let mut file = None;
    let mut values = [const { None }; N];
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        if let Some(i) = names.iter().position(|n| a == n) {
            let value = rest.next().ok_or_else(|| format!("« {} » attend une valeur.", names[i]))?;
            if values[i].replace(value.clone()).is_some() {
                return Err(format!("« {} » est donné deux fois.", names[i]));
            }
        } else if a.to_string_lossy().starts_with('-') {
            return Err(format!("Option « {} » inconnue.", a.to_string_lossy()));
        } else if file.replace(PathBuf::from(a)).is_some() {
            return Err("Un seul fichier à la fois.".into());
        }
    }
    Ok((file, values))
}

/// Répond aux demandes de prédiction jusqu'à l'arrêt du serveur.
fn serve(model: &Path, address: SocketAddr) -> Result<String, String> {
    let served = forge_server::Served::load(model).map_err(|e| format!("{} : {e}", model.display()))?;
    let name = served.name();
    let route = if served.is_clusterer() { "cluster" } else { "predict" };
    forge_server::serve(served, address, |open| {
        println!("{name} : http://{open}/{route} (Ctrl+C pour arrêter)");
        if !open.ip().is_loopback() {
            eprintln!("Attention : accessible depuis le réseau, sans mot de passe ni chiffrement.");
        }
    })
    .map_err(|e| format!("écoute sur {address} impossible : {e}"))?;
    Ok("Serveur arrêté.".into())
}

/// Entraîne `pipeline` et enregistre ses modèles ; renvoie le bilan à afficher.
/// Rien n'est écrit si un seul des modèles est inutilisable.
fn run(pipeline: &Path, out: &Path, threads: Parallelism, log: &dyn Fn(String)) -> Result<String, String> {
    let loaded = project::open(pipeline).map_err(|e| format!("{} : {e}", pipeline.display()))?;
    // Forge Lab ouvre un projet abîmé en le signalant ; ici personne ne regarde, et
    // entraîner ce qu'il en reste donnerait un autre modèle que celui attendu
    let problems = if loaded.warnings.is_empty() { loaded.graph.issues() } else { loaded.warnings };
    if !problems.is_empty() {
        return Err(format!("ce pipeline ne peut pas être entraîné tel quel.\n  - {}", problems.join("\n  - ")));
    }
    let folder = out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if !folder.is_dir() {
        return Err(format!("le dossier « {} » n'existe pas.", folder.display()));
    }

    let graph = loaded.graph;
    let title = |id: usize| graph.kind(id).map_or("", BlockType::title);
    let controls = Controls::with_parallelism(threads);
    let result = runner::run_with(&graph, &controls, &|event| match event {
        RunEvent::Started(id) => log(format!("{}…", title(id))),
        RunEvent::Progress { node, done, total } if done < total => log(format!("  {} {} / {total}", title(node), done + 1)),
        RunEvent::Curve { node, done, total } => log(format!("  {} : courbe des k {} / {total}", title(node), done + 1)),
        _ => {}
    })?;

    let models = model_files(&graph, &result, out)?;
    let mut summary = Vec::new();
    for (path, json, text) in models {
        write_whole(&path, &json).map_err(|e| format!("enregistrement de « {} » impossible : {e}", path.display()))?;
        summary.push(format!("{text}\n  modèle : {}", path.display()));
    }
    for v in graph.nodes.iter().filter_map(|n| result.validation(n.id)) {
        summary.push(format!("Validation croisée, {}\n  {} : {}", v.model.title(), v.score_name(), v.score()));
    }
    Ok(summary.join("\n"))
}

/// Le fichier, le contenu et le bilan de chaque modèle.
fn model_files(graph: &Graph, result: &RunResult, out: &Path) -> Result<Vec<(PathBuf, String, String)>, String> {
    let ids: Vec<usize> = graph.nodes.iter().map(|n| n.id).filter(|id| result.model(*id).is_some() || result.clusters(*id).is_some()).collect();
    let mut files: Vec<(PathBuf, String, String)> = Vec::new();
    // le même bloc peut apparaître plusieurs fois
    let place = |files: &[(PathBuf, String, String)], key: &str| {
        (1..)
            .map(|n| if ids.len() == 1 { out.to_path_buf() } else { named(out, key, n) })
            .find(|p| files.iter().all(|(used, ..)| used != p))
            .unwrap_or_else(|| out.to_path_buf())
    };
    for &id in &ids {
        if let (Some(c), Some(kind)) = (result.clusters(id), graph.kind(id)) {
            let name = kind.title();
            if !c.inertia.is_finite() {
                return Err(format!("« {name} » : l'inertie n'est pas un nombre, le regroupement n'est pas utilisable."));
            }
            let json = result.clusters_json(id).map_err(|e| format!("« {name} » ne peut pas être enregistré : {e}"))?;
            files.push((place(&files, kind.key()), json, cluster_summary(name, c)));
            continue;
        }
        let (Some(m), Some(kind)) = (result.model(id), graph.kind(id)) else { continue };
        let name = kind.title();
        let eval = result.eval_of(graph, id);
        if !m.train_score.is_finite() || eval.is_some_and(|e| !e.metrics.score().is_finite()) {
            return Err(format!("« {name} » : le score n'est pas un nombre, le modèle n'est pas utilisable."));
        }
        let json = result.model_json(graph, id).map_err(|e| format!("« {name} » ne peut pas être enregistré : {e}"))?;

        let mut text = match result.search(id) {
            Some(s) => format!("{} · {}", m.kind.title(), s.best_params()),
            None => m.kind.title().to_string(),
        };
        if let Some(e) = eval {
            let all: Vec<String> = e.metrics.all().into_iter().map(|(n, v)| format!("{n} {v}")).collect();
            text += &format!("\n  test ({} lignes) : {}", fmt::int(e.y_true.len()), all.join(" · "));
        }
        text += &format!("\n  train ({} lignes) : {} {}", fmt::int(m.n_train), m.score_name(), fmt::num(m.train_score, 3));

        files.push((place(&files, kind.key()), json, text));
    }
    Ok(files)
}

/// Le bilan d'un regroupement : groupes, inertie, silhouette, tailles et la courbe des k.
fn cluster_summary(name: &str, c: &runner::ClusterOut) -> String {
    let sizes: Vec<String> = c.sizes.iter().map(|n| fmt::int(*n)).collect();
    let mut text = format!(
        "{name} · {} groupes\n  {} lignes : inertie {} · silhouette {}\n  tailles : {}",
        c.k(),
        fmt::int(c.x.len()),
        fmt::num(c.inertia, 3),
        c.silhouette.map_or("—".into(), |s| fmt::num(s, 3)),
        sizes.join(" · ")
    );
    match &c.curve {
        Ok(points) => {
            let line: Vec<String> = points
                .iter()
                .map(|p| format!("k={} {}{}", p.k, fmt::num(p.inertia, 1), p.silhouette.map_or(String::new(), |s| format!(" ({})", fmt::num(s, 2)))))
                .collect();
            text += &format!("\n  courbe des k, inertie (silhouette) : {}", line.join(" · "));
        }
        Err(why) => text += &format!("\n  courbe des k : {why}"),
    }
    if let Some(Ok(t)) = &c.labels {
        let all: usize = t.counts.iter().flatten().sum();
        let majority: usize = t.counts.iter().map(|r| r.iter().copied().max().unwrap_or(0)).sum();
        text += &format!("\n  « {} » : l'étiquette la plus fréquente de chaque groupe couvre {} des lignes", t.column, format!("{} %", fmt::num(majority as f32 * 100.0 / all.max(1) as f32, 0)));
    }
    text
}

/// `modele.json` → `modele-ridge_regression.json`, puis `modele-ridge_regression-2.json`.
fn named(out: &Path, key: &str, n: usize) -> PathBuf {
    let stem = out.file_stem().unwrap_or_default().to_string_lossy();
    let suffix = if n == 1 { String::new() } else { format!("-{n}") };
    out.with_file_name(format!("{stem}-{key}{suffix}.json"))
}

/// Écrit à côté puis renomme : un service qui lit le modèle n'en voit jamais la moitié.
fn write_whole(path: &Path, content: &str) -> std::io::Result<()> {
    let mut draft = path.as_os_str().to_owned();
    draft.push(format!(".{}.tmp", std::process::id()));
    let draft = PathBuf::from(draft);
    let written = std::fs::write(&draft, content).and_then(|()| std::fs::rename(&draft, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&draft);
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::SearchModel;
    use iced::Point;
    use ml::model::persist::ModelFile;

    fn args(list: &[&str]) -> Vec<OsString> {
        list.iter().map(OsString::from).collect()
    }

    /// Un dossier neuf avec des données y = 3a − 2b + 5 et un pipeline enregistré.
    fn project(name: &str, edit: impl Fn(&mut Graph)) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("forge_cli_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rows: String = (0..40).map(|i| format!("{i},{},{}\n", i % 7, 3 * i - 2 * (i % 7) + 5)).collect();
        let csv = dir.join("donnees.csv");
        std::fs::write(&csv, format!("a,b,y\n{rows}")).unwrap();
        let mut g = Graph::demo(csv.to_string_lossy().to_string(), "y".into());
        let model = g.first(BlockType::is_model).unwrap();
        let p = &mut g.node_mut(model).unwrap().params;
        (p.lr, p.epochs) = (0.05, 2_000);
        edit(&mut g);
        let file = dir.join("prix.forge");
        project::save(&g, &file).unwrap();
        (dir, file)
    }

    fn files(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> =
            std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().file_name().to_string_lossy().to_string()).collect();
        names.sort();
        names
    }

    #[test]
    fn arguments_are_read_or_refused() {
        let run = |p: &str, o: &str| Command::Run { pipeline: p.into(), out: o.into(), threads: Parallelism::default() };
        assert_eq!(parse(&args(&["run", "a/prix.forge"])), Ok(run("a/prix.forge", "a/prix.modele.json")));
        assert_eq!(parse(&args(&["run", "--out", "m.json", "prix.forge"])), Ok(run("prix.forge", "m.json")));
        let threads = |n: &str| match parse(&args(&["run", "prix.forge", "--threads", n])) {
            Ok(Command::Run { threads, .. }) => Ok(threads),
            other => Err(format!("{other:?}")),
        };
        assert_eq!(threads("3"), Ok(Parallelism::new(3)));
        assert_eq!(threads("0"), Ok(Parallelism::default()));
        assert!(threads("-1").is_err() && threads("deux").is_err());
        let max = Parallelism::max_threads();
        assert_eq!(threads(&max.to_string()), Ok(Parallelism::new(max)));
        assert!(threads(&(max + 1).to_string()).unwrap_err().contains("au plus"));
        assert!(threads("40000").is_err());
        let serve = |a: &str| Command::Serve { model: "m.json".into(), address: a.parse().unwrap() };
        // sans option, seul cet ordinateur a accès au modèle
        assert_eq!(parse(&args(&["serve", "m.json"])), Ok(serve("127.0.0.1:8080")));
        assert_eq!(parse(&args(&["serve", "m.json", "--host", "0.0.0.0", "--port", "90"])), Ok(serve("0.0.0.0:90")));
        assert_eq!(parse(&[]), Ok(Command::Help));
        assert_eq!(parse(&args(&["run", "--help"])), Ok(Command::Help));
        for bad in [
            &["train", "prix.forge"][..],
            &["run"],
            &["run", "a.forge", "b.forge"],
            &["run", "a.forge", "--out"],
            &["run", "a.forge", "--ouf", "m.json"],
            // le pipeline ou les données ne doivent pas être écrasés
            &["run", "a.forge", "--out", "a.forge"],
            &["run", "a.forge", "--out", "donnees.csv"],
            &["run", "a.forge", "--port", "80"],
            &["serve"],
            &["serve", "m.json", "--port", "http"],
            &["serve", "m.json", "--port", "70000"],
            &["serve", "m.json", "--host", "monsite.fr"],
        ] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_pipeline_is_trained_and_its_model_loads_back() {
        let (dir, file) = project("simple", |_| {});
        let out = dir.join("m.json");
        std::fs::write(&out, "ancien").unwrap();
        let summary = run(&file, &out, Parallelism::default(), &|_| {}).unwrap();
        assert!(summary.contains("Régression multiple") && summary.contains("R² "), "{summary}");
        // remplacé d'un bloc, sans fichier temporaire oublié
        assert_eq!(files(&dir), ["donnees.csv", "m.json", "prix.forge"]);
        assert!(ModelFile::load(&out).is_ok());
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert!(json["evaluation"]["r2"].as_f64().unwrap() > 0.99);

        // relancé sur les mêmes données : le même modèle
        let first = std::fs::read_to_string(&out).unwrap();
        run(&file, &out, Parallelism::default(), &|_| {}).unwrap();
        assert_eq!(std::fs::read_to_string(&out).unwrap(), first);
    }

    /// Un pipeline k-moyennes : le bilan des groupes, un fichier version 3 que `forge serve`
    /// relit, et `/cluster` qui donne les mêmes groupes que Forge Lab.
    #[test]
    fn a_kmeans_pipeline_prints_its_groups_and_is_served_on_cluster() {
        use ml::pipelines::block::{CLUSTERER, DATASET, X};
        let dir = std::env::temp_dir().join(format!("forge_cli_{}_kmeans", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let point = |i: usize| {
            let (cx, cy, name) = [(1.0_f32, 1.0_f32, "lys"), (6.0, 2.0, "rose"), (3.0, 8.0, "tulipe")][i % 3];
            let j = (i as f32 * 0.37).sin() * 0.4;
            (cx + j, cy - j, name)
        };
        let rows: String = (0..45).map(|i| point(i)).map(|(a, b, n)| format!("{a},{b},{n}\n")).collect();
        let csv = dir.join("fleurs.csv");
        std::fs::write(&csv, format!("longueur,largeur,espece\n{rows}")).unwrap();
        let mut g = Graph::default();
        let load = g.add(BlockType::LoadCsv, Point::ORIGIN);
        let select = g.add(BlockType::SelectFeatures, Point::ORIGIN);
        let norm = g.add(BlockType::Normalisation, Point::ORIGIN);
        let kmeans = g.add(BlockType::KMeans, Point::ORIGIN);
        let report = g.add(BlockType::ClusterReport, Point::ORIGIN);
        g.node_mut(load).unwrap().params.path = csv.to_string_lossy().to_string();
        g.node_mut(select).unwrap().params.target = "espece".into();
        for (a, ap, b, bp) in [(load, DATASET, select, DATASET), (select, X, norm, X), (norm, X, kmeans, X), (kmeans, CLUSTERER, report, CLUSTERER), (norm, X, report, X)] {
            g.connect(a, ap, b, bp).unwrap();
        }
        let file = dir.join("fleurs.forge");
        project::save(&g, &file).unwrap();
        let out = dir.join("groupes.json");
        let lines = std::sync::Mutex::new(Vec::new());
        let summary = run(&file, &out, Parallelism::new(2), &|l| lines.lock().unwrap().push(l)).unwrap();
        assert!(summary.starts_with("K-moyennes · 3 groupes\n  45 lignes : inertie "), "{summary}");
        assert!(summary.contains("tailles : 15 · 15 · 15") && summary.contains("courbe des k, inertie (silhouette) : k=2 "), "{summary}");
        assert!(summary.contains("« espece » : l'étiquette la plus fréquente de chaque groupe couvre 100 % des lignes"), "{summary}");
        let lines = lines.into_inner().unwrap();
        assert!(lines.iter().any(|l| l.contains("K-moyennes 1 / 10")) && lines.iter().any(|l| l.contains("courbe des k 1 / ")), "{lines:?}");
        assert_eq!(files(&dir), ["fleurs.csv", "fleurs.forge", "groupes.json"]);

        // servi : la route /cluster, les mêmes groupes que l'entraînement
        let served = forge_server::Served::load(&out).unwrap();
        assert!(served.is_clusterer());
        let body = serde_json::to_string(&(0..45).map(|i| point(i)).map(|(a, b, _)| serde_json::json!({ "longueur": a, "largeur": b })).collect::<Vec<_>>()).unwrap();
        let (status, answer) = served.answer_rows(body.as_bytes());
        assert_eq!(status.as_u16(), 200, "{answer}");
        let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
        let controls = Controls::default();
        let trained = runner::run_with(&g, &controls, &|_| {}).unwrap();
        let expected = trained.clusters(kmeans).unwrap().clusters.clone();
        assert_eq!(answer["clusters"], serde_json::json!(expected));
    }

    /// Le modèle enregistré puis servi répond comme Forge Lab, ligne par ligne.
    #[test]
    fn the_api_predicts_exactly_what_forge_lab_predicts() {
        for kind in [BlockType::MultipleRegression, BlockType::LogisticRegression, BlockType::KNearestNeighbors, BlockType::RegressionTree] {
            let (dir, _) = project(kind.key(), |_| {});
            let csv = dir.join("villes.csv");
            let villes = ["Paris", "Lyon", "Nantes"];
            let line = |i: usize| {
                let y = if kind.is_classifier() { usize::from(i % 20 + 4 * (i % 3) > 12) } else { 3 * (i % 20) + 10 * (i % 3) };
                format!("{},{},{},{y}\n", i % 20, if i % 9 == 4 { String::new() } else { (i % 7).to_string() }, villes[i % 3])
            };
            std::fs::write(&csv, format!("a,b,ville,y\n{}", (0..60).map(line).collect::<String>())).unwrap();

            let mut g = Graph::demo(csv.to_string_lossy().to_string(), "y".into());
            let id = |g: &Graph, k: BlockType| g.first(|b| b == k).unwrap();
            let (load, select, norm) = (id(&g, BlockType::LoadCsv), id(&g, BlockType::SelectTarget), id(&g, BlockType::Normalisation));
            let encode = g.add(BlockType::OneHotEncode, Point::ORIGIN);
            let fill = g.add(BlockType::Impute, Point::ORIGIN);
            g.disconnect_input(select, "dataset");
            g.disconnect_input(norm, "x");
            g.connect(load, "dataset", encode, "dataset").unwrap();
            g.connect(encode, "dataset", select, "dataset").unwrap();
            g.connect(select, "x", fill, "x").unwrap();
            g.connect(fill, "x", norm, "x").unwrap();
            let model = g.first(BlockType::is_model).unwrap();
            let n = g.node_mut(model).unwrap();
            n.kind = kind;
            (n.params.lr, n.params.epochs) = (0.05, 500);

            let result = runner::run_with(&g, &Controls::default(), &|_| {}).unwrap();
            let m = result.model(model).unwrap();
            let file = ModelFile::from_json(&result.model_json(&g, model).unwrap()).unwrap();
            let served = forge_server::Served::new(file).unwrap();
            for (a, b, ville) in [(3.0, 5.0, "Paris"), (17.5, 0.25, "Lyon"), (9.0, 2.0, "Nantes")] {
                let raw: Vec<f32> = m
                    .features
                    .iter()
                    .map(|f| match f.as_str() {
                        "a" => a,
                        "b" => b,
                        f => f32::from(u8::from(f == format!("ville_{ville}"))),
                    })
                    .collect();
                let (status, body) = served.answer(serde_json::json!({ "a": a, "b": b, "ville": ville }).to_string().as_bytes());
                assert_eq!(status.as_u16(), 200, "{body}");
                let answer: serde_json::Value = serde_json::from_str(&body).unwrap();
                // Forge Lab affiche la probabilité d'un classifieur
                let api = answer[if kind.is_classifier() { "probability" } else { "prediction" }].as_f64().unwrap() as f32;
                let lab = m.predict(&raw);
                assert!((api - lab).abs() <= 1e-4 * lab.abs().max(1.0), "{kind:?} {ville} : API {api}, Forge Lab {lab}");
            }
        }
    }

    /// De `forge run` à l'API : des textes et des numéros quelconques reviennent tels quels,
    /// avec les probabilités que montre Forge Lab.
    #[test]
    fn other_classes_survive_run_then_serve() {
        for (name, labels) in [("texte", ["tulipe", "lys", "rose"]), ("nombres", ["3", "7", "10"])] {
            for kind in [BlockType::LogisticRegression, BlockType::KNearestNeighbors, BlockType::ClassificationTree] {
                let (dir, file) = project(&format!("{name}_{}", kind.key()), |g| {
                    let model = g.first(BlockType::is_model).unwrap();
                    let n = g.node_mut(model).unwrap();
                    (n.kind, n.params.lr, n.params.epochs) = (kind, 0.5, 500);
                });
                let rows: String = (0..90).map(|i| format!("{},{},{}\n", (i % 3) * 10 + i % 7, i % 5, labels[i % 3])).collect();
                std::fs::write(dir.join("donnees.csv"), format!("a,b,y\n{rows}")).unwrap();
                let out = dir.join("m.json");
                let summary = run(&file, &out, Parallelism::default(), &|_| {}).unwrap();
                assert!(summary.contains("F1 moyen"), "{summary}");

                let graph = project::open(&file).unwrap().graph;
                let result = runner::run_with(&graph, &Controls::default(), &|_| {}).unwrap();
                let m = result.model(graph.first(BlockType::is_model).unwrap()).unwrap();
                let served = forge_server::Served::load(&out).unwrap();
                for (a, expected) in [(2.0, labels[0]), (13.0, labels[1]), (24.0, labels[2])] {
                    let (status, body) = served.answer(serde_json::json!({ "a": a, "b": 2.0 }).to_string().as_bytes());
                    assert_eq!(status.as_u16(), 200, "{body}");
                    let answer: serde_json::Value = serde_json::from_str(&body).unwrap();
                    let text = |v: &serde_json::Value| v.as_str().map_or_else(|| v.as_f64().unwrap_or(f64::NAN).to_string(), String::from);
                    assert_eq!(text(&answer["prediction"]), expected, "{kind:?} {body}");
                    let lab = m.chances(&[a, 2.0]);
                    assert_eq!(m.classes.label(lab[0].0), expected);
                    for (class, p) in lab {
                        let api = answer["probabilities"][m.classes.label(class)].as_f64().unwrap() as f32;
                        assert!((api - p).abs() < 1e-4, "{kind:?} {body} : {p}");
                    }
                }
            }
        }
    }

    /// Des noms de classes peu commodes, de `forge run` à un vrai serveur HTTP.
    #[test]
    fn awkward_class_names_come_back_over_http_as_forge_lab_shows_them() {
        use std::io::{Read, Write};
        let long = format!("Saint-Étienne {}", "très long ".repeat(12));
        let labels = ["Lyon, 3e", "« rose » | \"blanche\"", long.trim()];
        for kind in [BlockType::LogisticRegression, BlockType::KNearestNeighbors, BlockType::ClassificationTree] {
            let (dir, file) = project(&format!("noms_{}", kind.key()), |g| {
                let model = g.first(BlockType::is_model).unwrap();
                let n = g.node_mut(model).unwrap();
                (n.kind, n.params.lr, n.params.epochs) = (kind, 0.5, 500);
            });
            let field = |l: &str| format!("\"{}\"", l.replace('"', "\"\""));
            let rows: String = (0..90).map(|i| format!("{},{},{}\n", (i % 3) * 10 + i % 7, i % 5, field(labels[i % 3]))).collect();
            std::fs::write(dir.join("donnees.csv"), format!("a,b,y\n{rows}")).unwrap();
            let out = dir.join("m.json");
            run(&file, &out, Parallelism::default(), &|_| {}).unwrap();
            assert_eq!(ModelFile::load(&out).unwrap().class_names.len(), 3);

            let graph = project::open(&file).unwrap().graph;
            let result = runner::run_with(&graph, &Controls::default(), &|_| {}).unwrap();
            let m = result.model(graph.first(BlockType::is_model).unwrap()).unwrap();
            let (tx, rx) = std::sync::mpsc::channel();
            let served = forge_server::Served::load(&out).unwrap();
            std::thread::spawn(move || forge_server::serve(served, ([127, 0, 0, 1], 0).into(), move |a| tx.send(a).unwrap()));
            let address = rx.recv().unwrap();
            for a in [2.0, 13.0, 24.0, 8.5] {
                let body = serde_json::json!({ "a": a, "b": 2.0 }).to_string();
                let mut c = std::net::TcpStream::connect(address).unwrap();
                write!(c, "POST /predict HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
                let mut text = String::new();
                c.read_to_string(&mut text).unwrap();
                let (head, body) = text.split_once("\r\n\r\n").unwrap();
                assert!(head.starts_with("HTTP/1.1 200"), "{text}");
                let answer: serde_json::Value = serde_json::from_str(body).unwrap();
                let lab = m.chances(&[a, 2.0]);
                assert_eq!(answer["prediction"].as_str(), Some(m.classes.label(lab[0].0).as_str()), "{kind:?} {body}");
                for (class, p) in lab {
                    let api = answer["probabilities"][m.classes.label(class)].as_f64().unwrap() as f32;
                    assert!((api - p).abs() < 1e-4, "{kind:?} {body}");
                }
            }
            // la page de description donne les noms exacts
            let mut c = std::net::TcpStream::connect(address).unwrap();
            write!(c, "GET /model HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").unwrap();
            let mut text = String::new();
            c.read_to_string(&mut text).unwrap();
            let model: serde_json::Value = serde_json::from_str(text.split_once("\r\n\r\n").unwrap().1).unwrap();
            let mut sorted = labels.map(String::from).to_vec();
            sorted.sort();
            assert_eq!(model["classes"], serde_json::json!(sorted));
        }
    }

    /// Deux noms : le même F1 moyen dans Forge Lab, `forge run`, le fichier du modèle et le
    /// moteur ; la validation croisée note aussi la moyenne, sans « Part de ».
    #[test]
    fn two_names_get_the_same_average_in_forge_run_the_file_and_the_engine() {
        let (dir, file) = project("deux_noms", |g| {
            let model = g.first(BlockType::is_model).unwrap();
            let n = g.node_mut(model).unwrap();
            (n.kind, n.params.k) = (BlockType::KNearestNeighbors, 3);
            let select = g.first(|k| k == BlockType::SelectTarget).unwrap();
            let cv = g.add(BlockType::CrossValidate, Point::ORIGIN);
            let p = &mut g.node_mut(cv).unwrap().params;
            (p.search_model, p.k, p.n_splits, p.scoring) = (SearchModel::Knn, 3, 4, crate::graph::ScoreChoice::F1);
            g.connect(select, "x", cv, "x").unwrap();
            g.connect(select, "y", cv, "y").unwrap();
        });
        // classe rare et bruit : le F1 de chaque nom diffère de la moyenne
        let rows: String = (0..80).map(|i| format!("{},{},{}\n", i % 20, i % 3, if (i % 20 < 5) ^ (i % 11 == 3) { "Zurich" } else { "Annecy" })).collect();
        std::fs::write(dir.join("donnees.csv"), format!("a,b,y\n{rows}")).unwrap();
        let out = dir.join("m.json");
        let summary = run(&file, &out, Parallelism::default(), &|_| {}).unwrap();

        let graph = project::open(&file).unwrap().graph;
        let result = runner::run_with(&graph, &Controls::default(), &|_| {}).unwrap();
        let id = graph.first(BlockType::is_model).unwrap();
        let (m, e) = (result.model(id).unwrap(), result.eval_of(&graph, id).unwrap());
        let runner::Metrics::Classification { f1, averaged, .. } = e.metrics else { panic!() };
        let per_class: Vec<f32> = e.scores().iter().map(|s| s.f1).collect();
        assert!(averaged && (f1 - (per_class[0] + per_class[1]) / 2.0).abs() < 1e-6 && per_class[0] != per_class[1], "{per_class:?}");
        assert!(summary.contains(&format!("F1 moyen {}", fmt::num(f1, 3))), "{summary}");
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert!((json["evaluation"]["f1"].as_f64().unwrap() as f32 - f1).abs() < 1e-6, "{}", json["evaluation"]);
        let engine = m.file.as_ref().unwrap().build().unwrap();
        let raw: Vec<Vec<f32>> = e.x_test.iter().map(|x| m.unscaled(x)).collect();
        let ml::model::evaluate::EvaluationReport::Classification { f1: lib, .. } =
            ml::model::evaluate::evaluate_with_names(&engine, &raw, &e.y_true, m.classes.names()).unwrap()
        else {
            panic!()
        };
        assert!((lib - f1).abs() < 1e-6);
        let v = graph.nodes.iter().find_map(|n| result.validation(n.id)).unwrap();
        assert_eq!((v.score_name().as_str(), v.share_name()), ("F1 moyen", None));
        assert!(summary.contains("F1 moyen :") && !summary.contains("Zurich"), "{summary}");
    }

    #[test]
    fn several_models_get_one_file_each() {
        let (dir, file) = project("plusieurs", |g| {
            let split = g.first(|k| k == BlockType::TrainTestSplit).unwrap();
            for _ in 0..2 {
                let tree = g.add(BlockType::RegressionTree, Point::ORIGIN);
                g.connect(split, "x_train", tree, "x").unwrap();
                g.connect(split, "y_train", tree, "y").unwrap();
            }
        });
        run(&file, &dir.join("m.json"), Parallelism::default(), &|_| {}).unwrap();
        let key = BlockType::RegressionTree.key();
        let mut expected = vec![
            "donnees.csv".to_string(),
            "prix.forge".into(),
            format!("m-{}.json", BlockType::MultipleRegression.key()),
            format!("m-{key}.json"),
            format!("m-{key}-2.json"),
        ];
        expected.sort();
        assert_eq!(files(&dir), expected);
    }

    #[test]
    fn a_cross_validation_alone_is_reported_without_a_model_file() {
        let (dir, file) = project("validation", |g| {
            let select = g.first(|k| k == BlockType::SelectTarget).unwrap();
            for k in [BlockType::Evaluate, BlockType::MultipleRegression] {
                g.remove(g.first(|b| b == k).unwrap());
            }
            let cv = g.add(BlockType::CrossValidate, Point::ORIGIN);
            let p = &mut g.node_mut(cv).unwrap().params;
            (p.search_model, p.n_splits) = (SearchModel::RegressionTree, 3);
            g.connect(select, "x", cv, "x").unwrap();
            g.connect(select, "y", cv, "y").unwrap();
        });
        let summary = run(&file, &dir.join("m.json"), Parallelism::default(), &|_| {}).unwrap();
        assert!(summary.contains("Validation croisée"), "{summary}");
        assert_eq!(files(&dir), ["donnees.csv", "prix.forge"]);
    }

    #[test]
    fn a_damaged_or_incomplete_pipeline_is_refused_and_the_old_model_kept() {
        let (dir, file) = project("abime", |_| {});
        let out = dir.join("m.json");
        std::fs::write(&out, "ancien").unwrap();
        let text = std::fs::read_to_string(&file).unwrap();

        // bloc inconnu : Forge Lab l'ignorerait
        std::fs::write(&file, text.replace("\"standard_scale\"", "\"bloc_inconnu\"")).unwrap();
        assert!(run(&file, &out, Parallelism::default(), &|_| {}).unwrap_err().contains("bloc_inconnu"));
        // colonne à prédire absente
        std::fs::write(&file, text.replace("\"target\": \"y\"", "\"target\": \"\"")).unwrap();
        assert!(run(&file, &out, Parallelism::default(), &|_| {}).unwrap_err().contains("aucune colonne à prédire"));
        // données absentes
        std::fs::write(&file, &text).unwrap();
        std::fs::remove_file(dir.join("donnees.csv")).unwrap();
        assert!(run(&file, &out, Parallelism::default(), &|_| {}).is_err());
        assert!(run(&dir.join("absent.forge"), &out, Parallelism::default(), &|_| {}).is_err());
        assert!(run(&file, &dir.join("absent/m.json"), Parallelism::default(), &|_| {}).unwrap_err().contains("n'existe pas"));
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "ancien");
    }
}
