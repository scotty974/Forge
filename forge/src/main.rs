use std::collections::HashMap;

use ml::{
    error::error::ForgeError,
    input_treat::stats::describe,
    pipelines::{
        block::{BlockKind, DATASET, MODEL, REPORT, X, X_TEST, X_TRAIN, Y, Y_TEST, Y_TRAIN},
        executor::execute,
        graph::{NodeId, Pipeline},
        value::Value,
    },
    plot::plotter::plot_predictions,
};

fn main() -> Result<(), ForgeError> {
    // 1. Les blocs
    let mut p = Pipeline::new();
    let load = p.add_blocks(BlockKind::LoadCsv { path: "../data/immobilier.csv".to_string() });
    let split = p.add_blocks(BlockKind::SplitTarget { target: "prix_k_euros".to_string() });
    let tts = p.add_blocks(BlockKind::TrainTestSplit { test_size: 0.2, seed: Some(42) });
    let scaler = p.add_blocks(BlockKind::StandardScale);
    let reg = p.add_blocks(BlockKind::MultipleLinearRegression {
        lr: 0.005,
        epochs: 100_000,
        tol: Some(1e-6),
    });
    let eval = p.add_blocks(BlockKind::Evaluate);

    // 2. Les fils
    p.connect(load, DATASET, split, DATASET)?;
    p.connect(split, X, tts, X)?;
    p.connect(split, Y, tts, Y)?;
    p.connect(tts, X_TRAIN, scaler, X_TRAIN)?;
    p.connect(tts, X_TEST, scaler, X_TEST)?;
    p.connect(scaler, X_TRAIN, reg, X)?;
    p.connect(tts, Y_TRAIN, reg, Y)?;
    p.connect(reg, MODEL, eval, MODEL)?;
    p.connect(scaler, X_TEST, eval, X)?;
    p.connect(tts, Y_TEST, eval, Y)?;

    // 3. Exécution (validation comprise)
    let shop = execute(&p)?;

    // 4. Les données chargées, lues dans le magasin
    let dataset = get(&shop, load, DATASET)?.as_dataset()?;
    println!("{} lignes, {} colonnes", dataset.n_row(), dataset.n_cols());
    println!("\n{:<15} {:>10} {:>10} {:>10} {:>10}", "colonne", "min", "max", "moyenne", "écart-type");
    for s in describe(dataset)? {
        println!("{:<15} {:>10.2} {:>10.2} {:>10.2} {:>10.2}", s.name, s.min, s.max, s.mean, s.std);
    }

    // 5. Résultats
    let report = get(&shop, eval, REPORT)?.as_report()?;
    println!("\n=== {} ===", p.node(reg)?.kind.name());
    println!("R2  (test) : {:.4}", report.r2);
    println!("MAE (test) : {:.4}", report.mae);

    // 6. Graphique des prédictions
    let y_test = get(&shop, tts, Y_TEST)?.as_target()?;
    plot_predictions(y_test, &report.predictions)?;
    println!("\nCourbe de prédiction : result/predictions_graph.png");

    Ok(())
}

// Lit un colis dans le magasin, ou renvoie une erreur s'il n'y est pas
fn get<'a>(
    shop: &'a HashMap<(NodeId, String), Value>,
    node: NodeId,
    port: &str,
) -> Result<&'a Value, ForgeError> {
    shop.get(&(node, port.to_string()))
        .ok_or(ForgeError::MissingInput {
            context: "main",
            port: port.to_string(),
        })
}