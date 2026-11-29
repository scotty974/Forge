use std::fs::File;

use ml::{
    error::error::ForgeError,
    linear::multiple_linear::MultipleLinearRegression,
    model::{evaluate::train_evaluate, model::Model},
    plot::plotter::{plot_loss, plot_predictions},
    preprocessing::scaler::StandardScaler,
    utils::split::train_test_split,
};

fn main() -> Result<(), ForgeError> {
    // 1. Chargement des données
    let (x, y) = read_csv("../data/immobilier.csv")?;
    println!("{} lignes, {} variables", x.len(), x[0].len());

    // 2. Découpage train / test (80 / 20)
    let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.2, Some(42))?;

    // 3. Mise à l'échelle (apprise sur le train uniquement)
    let mut scaler = StandardScaler::new();
    scaler.fit(&x_train)?;
    let x_train_scaled = scaler.transform(&x_train)?;
    let x_test_scaled = scaler.transform(&x_test)?;

    // 4. Entraînement et évaluation
    let mut model = MultipleLinearRegression::new(0.005, 100_000).with_tolerance(1e-6);
    let result = train_evaluate(&mut model, &x_train_scaled, &y_train, &x_test_scaled, &y_test)?;


        // 5. Résultats
    let loss = model.loss_history();

    println!("\n=== {} ===", model.name());
    println!("Epochs effectuées  : {}", loss.len());
    if let Some(last) = loss.last() {
        println!("MSE finale (train) : {last:.4}");
    }
    println!("R2  (test)         : {:.4}", result.r2);
    println!("MAE (test)         : {:.4}", result.mae);

    // 6. Graphiques
    plot_loss(loss)?;
    plot_predictions(&y_test, &result.predictions)?;
    println!("\nGraphiques : result/loss_graph.png, result/predictions_graph.png");

    // 7. Graphiques
    plot_loss(model.loss_history())?;
    println!("\nCourbe de loss : result/loss_graph.png");
    plot_predictions(&y_test, &result.predictions)?;
    println!("Courbe de prédiction : result/predictions_graph.png");

    Ok(())
}

// Lit un CSV : toutes les colonnes sauf la dernière = x, la dernière = y
fn read_csv(path: &str) -> Result<(Vec<Vec<f32>>, Vec<f32>), ForgeError> {
    let file = File::open(path)?;
    let mut rdr = csv::ReaderBuilder::new().from_reader(file);
    let headers = rdr.headers()?.clone();

    let mut x: Vec<Vec<f32>> = Vec::new();
    let mut y: Vec<f32> = Vec::new();

    // La ligne 1 contient les en-têtes, les données commencent à la ligne 2
    for (i, result) in rdr.records().enumerate() {
        let record = result?;
        let line = i + 2;
        let n_cols = record.len();

        // Il faut au moins une variable et une cible
        if n_cols < 2 {
            return Err(ForgeError::LengthMismatch {
                context: "read_csv",
                left: n_cols,
                right: headers.len(),
            });
        }

        let mut row: Vec<f32> = Vec::with_capacity(n_cols - 1);
        for (column, field) in record.iter().enumerate() {
            // Conversion texte -> nombre, avec la position en cas d'erreur
            let value: f32 = field.trim().parse().map_err(|_| ForgeError::Parse {
                line,
                column,
                value: field.to_string(),
            })?;

            // Dernière colonne = cible, les autres = variables
            if column == n_cols - 1 {
                y.push(value);
            } else {
                row.push(value);
            }
        }
        x.push(row);
    }

    if x.is_empty() {
        return Err(ForgeError::EmptyData { context: "read_csv" });
    }

    Ok((x, y))
}