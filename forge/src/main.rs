use ml::{
    error::error::ForgeError, input_treat::{loader::load_csv, stats::describe}, linear::multiple_linear::MultipleLinearRegression, model::{callback::Control, evaluate::evaluate, model::Model}, plot::plotter::{plot_loss, plot_predictions}, preprocessing::scaler::StandardScaler, utils::split::train_test_split,
};

fn main() -> Result<(), ForgeError> {
    // 1. Chargement des données
    let dataset = load_csv("../data/immobilier.csv")?;
    println!("{} lignes, {} variables", dataset.n_row(), dataset.n_cols());
    println!("{:?}", describe(&dataset));

    let (x,y)= dataset.split_target("prix_k_euros")?;

    // 2. Découpage train / test (80 / 20)
    let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.2, Some(42))?;

    // 3. Mise à l'échelle (apprise sur le train uniquement)
    let mut scaler = StandardScaler::new();
    scaler.fit(&x_train)?;
    let x_train_scaled = scaler.transform(&x_train)?;
    let x_test_scaled = scaler.transform(&x_test)?;

    // 4. Entraînement et évaluation
    let mut model = MultipleLinearRegression::new(0.005, 100_000).with_tolerance(1e-6);
    model.fit_with_callback(&x_train_scaled, &y_train, &mut |info|{
        if info.epoch % 1000 == 0 {
            println!("epoch {:>6} | loss {:.4}", info.epoch, info.loss);
        }
        Control::Continue
    })?;
    let result = evaluate(&model, &x_test_scaled, &y_test)?;


        // 5. Résultats
    let loss = model.loss_history();

    println!("\n=== {} ===", model.name());
    println!("Epochs effectuées  : {}", loss.len());
    if let Some(last) = loss.last() {
        println!("MSE finale (train) : {last:.4}");
    }
    println!("R2  (test)         : {:.4}", result.r2);
    println!("MAE (test)         : {:.4}", result.mae);


    // 76 Graphiques
    plot_loss(model.loss_history())?;
    println!("\nCourbe de loss : result/loss_graph.png");
    plot_predictions(&y_test, &result.predictions)?;
    println!("Courbe de prédiction : result/predictions_graph.png");

    Ok(())
}
