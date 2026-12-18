use std::collections::HashMap;

use ml::{
    error::error::ForgeError, input_treat::stats::describe, model::{callback::Control, evaluate::EvaluationReport, penalty::Penalty}, pipelines::{
        block::{BlockKind, DATASET, MODEL, REPORT, X, X_TEST, X_TRAIN, Y, Y_TEST, Y_TRAIN}, executor::{ExecEvent, execute_with_events}, graph::{NodeId, Pipeline}, value::Value,
    }, plot::plotter::{plot_loss, plot_predictions},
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
        penalty: Penalty::None
    });
    let eval = p.add_blocks(BlockKind::Evaluate);

    // 2. Les fils
    p.connect(load, DATASET, split, DATASET)?;
    p.connect(split, X, scaler, X)?;
    p.connect(scaler, X, tts, X)?;
    p.connect(split, Y, tts, Y)?;
    p.connect(tts, X_TRAIN, reg, X)?;
    p.connect(tts, Y_TRAIN, reg, Y)?;
    p.connect(reg, MODEL, eval, MODEL)?;
    p.connect(tts, X_TEST, eval, X)?;
    p.connect(tts, Y_TEST, eval, Y)?;

    // 3. Exécution, en suivant la progression
    let mut losses: Vec<f32> = Vec::new();
    let shop = execute_with_events(&p, &mut |event| {
        match event {
            ExecEvent::BlockStarted { node } => {
                if let Ok(n) = p.node(node) {
                    println!("> {}", n.kind.name());
                }
            }
            ExecEvent::Epoch { info, .. } => {
                if info.epoch % 1000 == 0 {
                    println!("  epoch {:>6} | loss {:.4}", info.epoch, info.loss);
                }
                losses.push(info.loss);
            }
            ExecEvent::Progress { .. } | ExecEvent::BlockFinished { .. } => {}
        }
        Control::Continue
    })?;

    // 4. Les données chargées
    let dataset = get(&shop, load, DATASET)?.as_dataset()?;
    println!("\n{} lignes, {} colonnes", dataset.n_row(), dataset.n_cols());
    println!("\n{:<15} {:>10} {:>10} {:>10} {:>10}", "colonne", "min", "max", "moyenne", "écart-type");
    for s in describe(dataset)? {
        println!("{:<15} {:>10.2} {:>10.2} {:>10.2} {:>10.2}", s.name, s.min, s.max, s.mean, s.std);
    }

    // 5. Résultats
    let report = get(&shop, eval, REPORT)?.as_report()?;
    match report {
    EvaluationReport::Regression { r2, mae, rmse, .. } => {
        println!("R2  (test)         : {r2:.4}");
        println!("MAE (test)         : {mae:.4}");
        println!("RMSE (test)        : {rmse:.4}");
    }
    EvaluationReport::Classification { accuracy, precision, recall, f1, roc, .. } => {
        println!("Accuracy (test)    : {accuracy:.4}");
        println!("Precision          : {precision:.4}");
        println!("Recall             : {recall:.4}");
        println!("F1                 : {f1:.4}");
        if let Some(roc) = roc {
            println!("AUC                : {:.4}", roc.auc());
        }
    }
}

    // 6. Graphiques
    if !losses.is_empty() {
        plot_loss(&losses)?;
        println!("\nCourbe de loss : result/loss_graph.png");
    }
    let y_test = get(&shop, tts, Y_TEST)?.as_target()?;
    plot_predictions(y_test, &report.predictions())?;
    println!("Courbe de prédiction : result/predictions_graph.png");
    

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