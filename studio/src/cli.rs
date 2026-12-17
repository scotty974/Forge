//! La commande `forge` : le pipeline dessiné dans Forge Lab, lancé par un planificateur
//! ou une CI. Le bilan va sur la sortie standard, la progression et les erreurs sur la
//! sortie d'erreur ; le code de retour dit si l'entraînement a réussi. `forge serve` met
//! ensuite le modèle à disposition des autres applications.

use std::ffi::OsString;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};

use crate::graph::{BlockType, Graph};
use crate::runner::{self, Controls, RunEvent, RunResult};
use crate::{fmt, project};

const USAGE: &str = "\
Usage : forge run <pipeline.forge> [--out <modele.json>]
        forge serve <modele.json> [--port <8080>] [--host <127.0.0.1>]

run : entraîne le pipeline et enregistre le modèle, sans ouvrir Forge Lab.

  --out <modele.json>  fichier du modèle (par défaut : <pipeline>.modele.json, à côté du
                       pipeline). Un fichier existant est remplacé.

Avec plusieurs modèles, chacun a son fichier : le nom du bloc est ajouté au nom choisi.

serve : répond par HTTP aux demandes de prédiction, jusqu'à Ctrl+C.

  --port <8080>        port à écouter.
  --host <127.0.0.1>   adresse à écouter. Par défaut, cet ordinateur seulement ;
                       0.0.0.0 ouvre aussi l'accès aux autres machines du réseau.

Code de retour : 0 réussite, 1 échec, 2 commande incorrecte.";

const FAILED: u8 = 1;
const BAD_USAGE: u8 = 2;

#[derive(Debug, PartialEq)]
enum Command {
    Help,
    Run { pipeline: PathBuf, out: PathBuf },
    Serve { model: PathBuf, address: SocketAddr },
}

pub fn main(args: &[OsString]) -> u8 {
    let done = match parse(args) {
        Ok(Command::Help) => Ok(USAGE.to_string()),
        Ok(Command::Run { pipeline, out }) => run(&pipeline, &out, &|line| eprintln!("{line}")),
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
        let (pipeline, [out]) = read(rest, ["--out"])?;
        let pipeline = pipeline.ok_or("Indiquez le pipeline à entraîner.")?;
        let out = out.map_or_else(|| pipeline.with_extension("modele.json"), PathBuf::from);
        // évite d'écraser le pipeline ou les données par une inversion d'arguments
        if !out.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
            return Err(format!("« {} » : le fichier du modèle doit finir par .json.", out.display()));
        }
        Ok(Command::Run { pipeline, out })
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
    forge_server::serve(served, address, |open| {
        println!("{name} : http://{open}/predict (Ctrl+C pour arrêter)");
        if !open.ip().is_loopback() {
            eprintln!("Attention : accessible depuis le réseau, sans mot de passe ni chiffrement.");
        }
    })
    .map_err(|e| format!("écoute sur {address} impossible : {e}"))?;
    Ok("Serveur arrêté.".into())
}

/// Entraîne `pipeline` et enregistre ses modèles ; renvoie le bilan à afficher.
/// Rien n'est écrit si un seul des modèles est inutilisable.
fn run(pipeline: &Path, out: &Path, log: &dyn Fn(String)) -> Result<String, String> {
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
    let result = runner::run_with(&graph, &Controls::default(), &|event| match event {
        RunEvent::Started(id) => log(format!("{}…", title(id))),
        RunEvent::Progress { node, done, total } if done < total => log(format!("  {} {} / {total}", title(node), done + 1)),
        _ => {}
    })?;

    let models = model_files(&graph, &result, out)?;
    let mut summary = Vec::new();
    for (path, json, text) in models {
        write_whole(&path, &json).map_err(|e| format!("enregistrement de « {} » impossible : {e}", path.display()))?;
        summary.push(format!("{text}\n  modèle : {}", path.display()));
    }
    for v in graph.nodes.iter().filter_map(|n| result.validation(n.id)) {
        let scoring = runner::scoring_label(v.report.scoring);
        summary.push(format!("Validation croisée, {}\n  {scoring} : {}", v.model.title(), v.score()));
    }
    Ok(summary.join("\n"))
}

/// Le fichier, le contenu et le bilan de chaque modèle.
fn model_files(graph: &Graph, result: &RunResult, out: &Path) -> Result<Vec<(PathBuf, String, String)>, String> {
    let ids: Vec<usize> = graph.nodes.iter().map(|n| n.id).filter(|id| result.model(*id).is_some()).collect();
    let mut files: Vec<(PathBuf, String, String)> = Vec::new();
    for &id in &ids {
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

        // le même bloc peut apparaître plusieurs fois
        let path = (1..)
            .map(|n| if ids.len() == 1 { out.to_path_buf() } else { named(out, kind.key(), n) })
            .find(|p| files.iter().all(|(used, ..)| used != p))
            .unwrap_or_else(|| out.to_path_buf());
        files.push((path, json, text));
    }
    Ok(files)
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
        let run = |p: &str, o: &str| Command::Run { pipeline: p.into(), out: o.into() };
        assert_eq!(parse(&args(&["run", "a/prix.forge"])), Ok(run("a/prix.forge", "a/prix.modele.json")));
        assert_eq!(parse(&args(&["run", "--out", "m.json", "prix.forge"])), Ok(run("prix.forge", "m.json")));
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
        let summary = run(&file, &out, &|_| {}).unwrap();
        assert!(summary.contains("Régression multiple") && summary.contains("R² "), "{summary}");
        // remplacé d'un bloc, sans fichier temporaire oublié
        assert_eq!(files(&dir), ["donnees.csv", "m.json", "prix.forge"]);
        assert!(ModelFile::load(&out).is_ok());
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert!(json["evaluation"]["r2"].as_f64().unwrap() > 0.99);

        // relancé sur les mêmes données : le même modèle
        let first = std::fs::read_to_string(&out).unwrap();
        run(&file, &out, &|_| {}).unwrap();
        assert_eq!(std::fs::read_to_string(&out).unwrap(), first);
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
        run(&file, &dir.join("m.json"), &|_| {}).unwrap();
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
        let summary = run(&file, &dir.join("m.json"), &|_| {}).unwrap();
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
        assert!(run(&file, &out, &|_| {}).unwrap_err().contains("bloc_inconnu"));
        // colonne à prédire absente
        std::fs::write(&file, text.replace("\"target\": \"y\"", "\"target\": \"\"")).unwrap();
        assert!(run(&file, &out, &|_| {}).unwrap_err().contains("aucune colonne à prédire"));
        // données absentes
        std::fs::write(&file, &text).unwrap();
        std::fs::remove_file(dir.join("donnees.csv")).unwrap();
        assert!(run(&file, &out, &|_| {}).is_err());
        assert!(run(&dir.join("absent.forge"), &out, &|_| {}).is_err());
        assert!(run(&file, &dir.join("absent/m.json"), &|_| {}).unwrap_err().contains("n'existe pas"));
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "ancien");
    }
}
