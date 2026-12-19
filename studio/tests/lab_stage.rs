//! Forge Lab, penalties and k-means: edge data, label tables, served answers.

use forge_studio::graph::{BlockType, Graph, Params, Preset, SearchModel};
use forge_studio::runner::{self, Controls};
use iced::Point;
use ml::model_selection::search_space::{ALPHA, L1_RATIO};
use ml::pipelines::block::{CLUSTERER, DATASET, X};

fn write_csv(name: &str, text: &str) -> String {
    let p = std::env::temp_dir().join(format!("forge_lab_stage_{}_{name}", std::process::id()));
    std::fs::write(&p, text).unwrap();
    p.to_string_lossy().to_string()
}

/// Charger → Choisir les colonnes (étiquette `label`) → [Normaliser] → K-moyennes.
fn kmeans_graph(path: String, label: &str, k: usize, norm: bool) -> (Graph, usize) {
    let mut g = Graph::default();
    let load = g.add(BlockType::LoadCsv, Point::ORIGIN);
    let select = g.add(BlockType::SelectFeatures, Point::ORIGIN);
    let kmeans = g.add(BlockType::KMeans, Point::ORIGIN);
    let report = g.add(BlockType::ClusterReport, Point::ORIGIN);
    g.node_mut(load).unwrap().params.path = path;
    g.node_mut(select).unwrap().params.target = label.into();
    g.node_mut(kmeans).unwrap().params.k = k;
    g.connect(load, DATASET, select, DATASET).unwrap();
    let last = if norm {
        let n = g.add(BlockType::Normalisation, Point::ORIGIN);
        g.connect(select, X, n, X).unwrap();
        n
    } else {
        select
    };
    g.connect(last, X, kmeans, X).unwrap();
    g.connect(kmeans, CLUSTERER, report, CLUSTERER).unwrap();
    g.connect(last, X, report, X).unwrap();
    (g, kmeans)
}

fn run(g: &Graph) -> Result<runner::RunResult, String> {
    runner::run_with(g, &Controls::default(), &|_| {})
}

#[test]
fn numeric_labels_sort_as_numbers_with_blanks_last_and_text_blanks_are_named() {
    let path = write_csv("numlab.csv", "a,b,classe\n1,2,10\n2,1,2\n8,9,2.5\n9,8,10\n1,1,\n9,9,-1\n");
    let (g, kmeans) = kmeans_graph(path, "classe", 2, true);
    let r = run(&g).unwrap();
    let c = r.clusters(kmeans).unwrap();
    assert_eq!(c.features, ["a", "b"]);
    let t = c.labels.as_ref().unwrap().as_ref().unwrap();
    assert_eq!(t.names, ["-1", "2", "2,5", "10", "(vide)"]);
    assert_eq!(t.counts.iter().flatten().sum::<usize>(), 6);

    let path = write_csv("blank.csv", "a,b,espece\n1,2,x\n2,1,\n8,9,y\n9,8,y\n1,1,x\n9,9,\n");
    let (g, kmeans) = kmeans_graph(path, "espece", 2, true);
    let r = run(&g).unwrap();
    let t = r.clusters(kmeans).unwrap().labels.clone().unwrap().unwrap();
    assert_eq!(t.names, ["(vide)", "x", "y"]);
}

#[test]
fn more_than_30_labels_keep_the_groups_and_explain_the_missing_table() {
    let mut s = String::from("a,b,id,espece\n");
    for i in 0..80 {
        s.push_str(&format!("{},{},{},sp{}\n", i % 9, (i * 7) % 5, i, i % 40));
    }
    let path = write_csv("many.csv", &s);
    for (label, count) in [("espece", 40), ("id", 80)] {
        let (g, kmeans) = kmeans_graph(path.clone(), label, 3, true);
        let r = run(&g).unwrap();
        let c = r.clusters(kmeans).unwrap();
        assert!(!c.features.iter().any(|f| f == label), "{:?}", c.features);
        let why = c.labels.as_ref().unwrap().as_ref().unwrap_err();
        assert_eq!(why, &format!("« {label} » a {count} valeurs différentes : le tableau en compare au plus 30."));
        assert_eq!(c.sizes.iter().sum::<usize>(), 80);
    }
}

#[test]
fn k_equal_to_the_distinct_rows_one_column_and_a_large_k_give_a_curve() {
    // 2 lignes différentes, répétées : k = 2 marche, et la courbe s'arrête à 2
    let dup = write_csv("dup.csv", "a,b\n1,2\n1,2\n1,2\n3,4\n3,4\n3,4\n");
    let (g, kmeans) = kmeans_graph(dup, "", 2, false);
    let r = run(&g).unwrap();
    let c = r.clusters(kmeans).unwrap();
    assert_eq!(c.sizes, [3, 3]);
    assert_eq!(c.curve.as_ref().unwrap().iter().map(|p| p.k).collect::<Vec<_>>(), [2]);

    // une seule colonne : pas de nuage, mais des groupes et une courbe
    let one = write_csv("one.csv", "a\n1\n2\n3\n10\n11\n12\n20\n21\n");
    let (g, kmeans) = kmeans_graph(one, "", 3, true);
    let r = run(&g).unwrap();
    let c = r.clusters(kmeans).unwrap();
    assert_eq!(c.features, ["a"]);
    assert_eq!(c.curve.as_ref().unwrap().iter().map(|p| p.k).collect::<Vec<_>>(), (2..=8).collect::<Vec<_>>());

    // k au-delà de 20 : la courbe s'arrête à 20
    let mut s = String::from("a,b\n");
    for i in 0..300 {
        s.push_str(&format!("{},{}\n", i % 17, (i * 13) % 23));
    }
    let wide = write_csv("wide.csv", &s);
    for (k, last) in [(12, 12), (25, 20)] {
        let (g, kmeans) = kmeans_graph(wide.clone(), "", k, true);
        let r = run(&g).unwrap();
        let c = r.clusters(kmeans).unwrap();
        assert_eq!(c.k(), k);
        assert_eq!(c.curve.as_ref().unwrap().last().unwrap().k, last);
    }
}

#[test]
fn a_text_label_after_the_encoder_stays_out_of_the_features() {
    let mut s = String::from("a,b,ville,prix\n");
    for i in 0..60 {
        s.push_str(&format!("{},{},{},{}\n", i % 3 * 4, (i % 3) * 2 + i % 2, ["Paris", "Lyon"][i % 2], i % 3));
    }
    let path = write_csv("encoded.csv", &s);
    let (mut g, kmeans) = kmeans_graph(path, "ville", 3, true);
    let load = g.first(|k| k == BlockType::LoadCsv).unwrap();
    let select = g.first(|k| k == BlockType::SelectFeatures).unwrap();
    let enc = g.add(BlockType::OneHotEncode, Point::ORIGIN);
    g.connect(load, DATASET, enc, DATASET).unwrap();
    g.connect(enc, DATASET, select, DATASET).unwrap();
    let r = run(&g).unwrap();
    let c = r.clusters(kmeans).unwrap();
    assert_eq!(c.features, ["a", "b", "prix"]);
    assert_eq!(c.labels.as_ref().unwrap().as_ref().unwrap().names, ["Lyon", "Paris"]);
    // sans étiquette, la ville est encodée et entre dans le calcul
    g.node_mut(select).unwrap().params.target = String::new();
    let r = run(&g).unwrap();
    assert_eq!(r.clusters(kmeans).unwrap().features, ["a", "b", "prix", "ville_Lyon", "ville_Paris"]);
}

#[test]
fn the_exported_kmeans_file_answers_the_same_on_cluster_and_predict() {
    let mut s = String::from("longueur,largeur,espece\n");
    for i in 0..60 {
        let (cx, cy, name) = [(1.0, 1.0, "lys"), (6.0, 2.0, "rose"), (3.0, 8.0, "tulipe")][i % 3];
        let j = (i as f32 * 0.37).sin() * 0.4;
        s.push_str(&format!("{},{},{name}\n", cx + j, cy - j));
    }
    let path = write_csv("served.csv", &s);
    let (g, kmeans) = kmeans_graph(path, "espece", 3, true);
    let r = run(&g).unwrap();
    let json = r.clusters_json(kmeans).unwrap();
    let served = forge_server::Served::new(ml::model::persist::ModelFile::from_json(&json).unwrap()).unwrap();
    let rows: Vec<serde_json::Value> = (0..60)
        .map(|i| {
            let (cx, cy) = [(1.0_f32, 1.0_f32), (6.0, 2.0), (3.0, 8.0)][i % 3];
            let j = (i as f32 * 0.37).sin() * 0.4;
            serde_json::json!({ "longueur": cx + j, "largeur": cy - j })
        })
        .collect();
    let (status, answer) = served.answer_rows(serde_json::to_string(&serde_json::json!({ "rows": rows })).unwrap().as_bytes());
    assert_eq!(status.as_u16(), 200, "{answer}");
    let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
    assert_eq!(answer["clusters"], serde_json::json!(r.clusters(kmeans).unwrap().clusters));
    for (i, row) in rows.iter().enumerate() {
        let (_, one) = served.answer(row.to_string().as_bytes());
        let one: serde_json::Value = serde_json::from_str(&one).unwrap();
        assert_eq!(one["prediction"], answer["clusters"][i], "row {i}");
        assert_eq!(one["distances"], answer["distances"][i], "row {i}");
    }
}

#[test]
fn a_grid_search_over_l1_parts_shows_the_penalty_of_its_best_combination() {
    let mut s = String::from("a,b,y\n");
    for i in 0..90 {
        let a = (i % 40) as f32;
        let b = (i % 7) as f32;
        s.push_str(&format!("{a},{b},{}\n", u8::from(a + b > 20.0)));
    }
    let path = write_csv("search_bin.csv", &s);
    let mut g = Graph::demo(path, "y".into());
    let gs = g.first(BlockType::is_model).unwrap();
    let n = g.node_mut(gs).unwrap();
    n.kind = BlockType::GridSearch;
    n.params = Params::for_kind(BlockType::GridSearch).with_preset(SearchModel::Logistic, Preset::Quick);
    n.params.n_splits = 3;
    (n.params.grid_logistic_alpha, n.params.grid_l1) = (vec![0.0, 0.01, 0.1], vec![0.0, 0.5, 1.0]);
    assert_eq!(n.params.combinations(), 2 * 3 * 3);
    let r = run(&g).unwrap();
    let sr = r.search(gs).unwrap();
    assert_eq!(sr.report.n_candidates, 18);
    let best = &sr.report.best_params;
    let (alpha, ratio) = (best.get_f32(ALPHA).unwrap(), best.get_f32(L1_RATIO).ok());
    let expected = forge_studio::graph::PenaltyChoice::from_search(alpha, ratio).engine(alpha, ratio.unwrap_or(0.0));
    assert_eq!(sr.model.penalty, expected);
    // les poids affichés (rejoués) sont ceux du fichier enregistré
    let v: serde_json::Value = serde_json::from_str(&r.model_json(&g, gs).unwrap()).unwrap();
    let saved: Vec<f32> = v["model"]["weights"].as_array().unwrap().iter().map(|w| w.as_f64().unwrap() as f32).collect();
    assert_eq!(sr.model.weights, saved);
}
