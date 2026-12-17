use crate::{
    error::error::ForgeError, metrics::{
        classification::{
            accuracy::accuracy, confusion_matrix::{confusion_matrix}, f1::f1_score, precision::precision, recall::recall, roc::{RocCurve, roc_curve},
        }, error::{mae::mae, mse::mean_squared_error, r2::r2, rmse::rmse},
    }, model::model::{Model, Task},
};

pub enum EvaluationReport {
    Regression {
        r2: f32,
        mae: f32,
        /// Comme la MAE, dans l'unité de la cible, mais les grosses erreurs pèsent plus.
        rmse: f32,
        predictions: Vec<f32>,
    },
    Classification {
        accuracy: f32,
        precision: f32,
        recall: f32,
        f1: f32,
        /// Courbe ROC (son aire : `RocCurve::auc`). `None` si le modèle ne donne pas de
        /// probabilités, ou si les lignes évaluées sont toutes de la même classe.
        roc: Option<RocCurve>,
        predictions: Vec<f32>,
    },
}

impl EvaluationReport {
    /// Les prédictions, quel que soit le type de rapport.
    pub fn predictions(&self) -> &[f32] {
        match self {
            EvaluationReport::Regression { predictions, .. } => predictions,
            EvaluationReport::Classification { predictions, .. } => predictions,
        }
    }
}

pub fn train_evaluate(
    model: &mut dyn Model,
    x_train: &[Vec<f32>],
    y_train: &[f32],
    x_test: &[Vec<f32>],
    y_test: &[f32],
) -> Result<EvaluationReport, ForgeError> {
    model.fit(x_train, y_train)?;
    evaluate(model, x_test, y_test)
}

pub fn evaluate(
    model: &dyn Model,
    x_test: &[Vec<f32>],
    y_test: &[f32],
) -> Result<EvaluationReport, ForgeError> {
    let y_pred = model.predict(x_test)?;
    Ok(match model.task() {
        Task::Regression => {
            let r2_value = r2(y_test, &y_pred)?;
            let mae_value = mae(y_test, &y_pred)?;

            EvaluationReport::Regression {
                r2: r2_value,
                mae: mae_value,
                rmse: rmse(mean_squared_error(y_test, &y_pred)?),
                predictions: y_pred,
            }
        }
        Task::Classification => {
            // binaire uniquement : une étiquette autre que 0 / 1 renvoie une erreur
            let cm = confusion_matrix(&y_pred, y_test)?;
            let precision = precision(cm);
            let recall = recall(cm);
            let roc = match model.predict_proba(x_test)?.map(|scores| roc_curve(y_test, &scores)) {
                // une seule classe : la courbe n'est pas définie, les autres mesures si
                None | Some(Err(ForgeError::ConstantTarget { .. })) => None,
                Some(curve) => Some(curve?),
            };

            EvaluationReport::Classification {
                accuracy: accuracy(cm),
                precision: precision,
                recall: recall,
                f1: f1_score(precision, recall),
                roc,
                predictions: y_pred,
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::multiple_linear::MultipleLinearRegression;
    use crate::linear::simple_linear::LinearRegression;

    // y = 2x + 1, au format en lignes
    fn line(xs: &[f32]) -> (Vec<Vec<f32>>, Vec<f32>) {
        let x = xs.iter().map(|&v| vec![v]).collect();
        let y = xs.iter().map(|&v| 2.0 * v + 1.0).collect();
        (x, y)
    }

    fn data() -> (Vec<Vec<f32>>, Vec<f32>, Vec<Vec<f32>>, Vec<f32>) {
        let (x_train, y_train) = line(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let (x_test, y_test) = line(&[8.0, 9.0, 10.0]);
        (x_train, y_train, x_test, y_test)
    }

    /// Extrait (r2, mae) d'un rapport de régression ; fait échouer le test sinon.
    fn regression_metrics(report: &EvaluationReport) -> (f32, f32) {
        let EvaluationReport::Regression { r2, mae, .. } = report else {
            panic!("rapport de régression attendu");
        };
        (*r2, *mae)
    }

    // ---------- régression ----------

    #[test]
    fn simple_regression_perfect_line() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = LinearRegression::new();

        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();
        let (r2, mae) = regression_metrics(&report);

        assert!(r2 > 0.999, "R2 = {r2}");
        assert!(mae < 1e-3, "MAE = {mae}");
    }

    #[test]
    fn multiple_regression_perfect_line() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = MultipleLinearRegression::new(0.01, 10_000);

        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();
        let (r2, mae) = regression_metrics(&report);

        assert!(r2 > 0.999, "R2 = {r2}");
        assert!(mae < 1e-2, "MAE = {mae}");
    }

    #[test]
    fn regression_model_gives_regression_report() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = LinearRegression::new();

        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();

        assert!(matches!(report, EvaluationReport::Regression { .. }));
    }

    #[test]
    fn same_function_works_for_every_model() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut models: Vec<Box<dyn Model>> = vec![
            Box::new(LinearRegression::new()),
            Box::new(MultipleLinearRegression::new(0.01, 10_000)),
        ];

        for model in models.iter_mut() {
            let report =
                train_evaluate(model.as_mut(), &x_train, &y_train, &x_test, &y_test).unwrap();
            let (r2, _) = regression_metrics(&report);
            assert!(r2 > 0.999, "{} : R2 = {r2}", model.name());
        }
    }

    // ---------- prédictions ----------

    #[test]
    fn report_contains_one_prediction_per_test_row() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = LinearRegression::new();

        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();

        assert_eq!(report.predictions().len(), x_test.len());
    }

    #[test]
    fn report_predictions_match_the_line() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = LinearRegression::new();

        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();

        // y_test = [17, 19, 21]
        for (pred, expected) in report.predictions().iter().zip(y_test.iter()) {
            assert!(
                (pred - expected).abs() < 1e-3,
                "{pred} au lieu de {expected}"
            );
        }
    }

    #[test]
    fn predictions_accessor_works_for_classification_report() {
        let report = EvaluationReport::Classification {
            accuracy: 0.7,
            precision: 0.6,
            recall: 0.75,
            f1: 0.67,
            roc: None,
            predictions: vec![1.0, 0.0, 1.0],
        };

        assert_eq!(report.predictions(), &[1.0, 0.0, 1.0]);
    }

    // ---------- erreurs propagées ----------

    #[test]
    fn fit_error_is_propagated() {
        let x_train = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let y_train = vec![1.0, 2.0];
        let (_, _, x_test, y_test) = data();
        let mut model = LinearRegression::new();

        let result = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test);

        assert!(matches!(result, Err(ForgeError::InvalidParameter { .. })));
    }

    #[test]
    fn predict_error_is_propagated() {
        let (x_train, y_train, _, y_test) = data();
        let x_test = vec![vec![8.0, 1.0], vec![9.0, 1.0], vec![10.0, 1.0]];
        let mut model = LinearRegression::new();

        let result = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test);

        assert!(matches!(result, Err(ForgeError::InvalidParameter { .. })));
    }

    #[test]
    fn metric_error_is_propagated() {
        let (x_train, y_train, x_test, _) = data();
        let y_test = vec![17.0, 19.0]; // 2 valeurs pour 3 prédictions
        let mut model = LinearRegression::new();

        let result = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test);

        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    #[test]
    fn empty_train_data_returns_error() {
        let x_train: Vec<Vec<f32>> = vec![];
        let y_train: Vec<f32> = vec![];
        let (_, _, x_test, y_test) = data();
        let mut model = LinearRegression::new();

        let result = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    // ---------- RMSE et ROC ----------

    #[test]
    fn rmse_matches_hand_computation() {
        // modèle y = 2x + 1 ; cibles décalées de 0, 0 et 3 : erreurs au carré 0, 0, 9
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = LinearRegression::new();
        let y_test = vec![y_test[0], y_test[1], y_test[2] + 3.0];
        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();
        let EvaluationReport::Regression { rmse, mae, .. } = report else { panic!("rapport de régression attendu") };
        assert!((rmse - 3.0_f32.sqrt()).abs() < 1e-3, "rmse = {rmse}");
        assert!((mae - 1.0).abs() < 1e-3, "mae = {mae}");
    }

    /// La courbe du rapport d'un k-NN (k = 1) entraîné sur x = y.
    fn knn_roc(x_test: &[Vec<f32>], y_test: &[f32]) -> Option<RocCurve> {
        let mut model = crate::classification::knn::KNearestNeighbors::new(1);
        let report = train_evaluate(&mut model, &[vec![0.0], vec![1.0]], &[0.0, 1.0], x_test, y_test).unwrap();
        let EvaluationReport::Classification { roc, .. } = report else { panic!("rapport de classification attendu") };
        roc
    }

    #[test]
    fn classifier_with_probabilities_gives_a_roc_curve() {
        let x = [vec![0.1], vec![0.9], vec![0.2], vec![0.8]];
        assert_eq!(knn_roc(&x, &[0.0, 1.0, 0.0, 1.0]).unwrap().auc(), 1.0);
        assert_eq!(knn_roc(&x, &[0.0, 1.0, 1.0, 0.0]).unwrap().auc(), 0.5);
    }

    #[test]
    fn no_roc_with_a_single_class_or_without_probabilities() {
        assert_eq!(knn_roc(&[vec![0.1], vec![0.9]], &[1.0, 1.0]), None);
        let (model, x_test, y_test) = classification_data();
        let report = evaluate(&model, &x_test, &y_test).unwrap();
        assert!(matches!(report, EvaluationReport::Classification { roc: None, .. }));
    }

    struct FakeClassifier {
        predictions: Vec<f32>,
    }

    impl Model for FakeClassifier {
        fn fit(&mut self, _x: &[Vec<f32>], _y: &[f32]) -> Result<(), ForgeError> {
            Ok(())
        }

        fn predict(&self, _x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
            Ok(self.predictions.clone())
        }

        fn name(&self) -> &'static str {
            "fake classifier"
        }

        fn task(&self) -> Task {
            Task::Classification
        }
    }

    /// y_true = [1, 0, 1, 1, 0], y_pred = [1, 1, 0, 1, 0] : 2 VP, 1 FP, 1 VN, 1 FN.
    fn classification_data() -> (FakeClassifier, Vec<Vec<f32>>, Vec<f32>) {
        let model = FakeClassifier {
            predictions: vec![1.0, 1.0, 0.0, 1.0, 0.0],
        };
        let x_test = vec![vec![0.0]; 5];
        let y_test = vec![1.0, 0.0, 1.0, 1.0, 0.0];
        (model, x_test, y_test)
    }

    /// Extrait (accuracy, precision, recall, f1) ; fait échouer le test sinon.
    fn classification_metrics(report: &EvaluationReport) -> (f32, f32, f32, f32) {
        let EvaluationReport::Classification { accuracy, precision, recall, f1, .. } = report
        else {
            panic!("rapport de classification attendu");
        };
        (*accuracy, *precision, *recall, *f1)
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn classification_model_gives_classification_report() {
        let (model, x_test, y_test) = classification_data();
        let report = evaluate(&model, &x_test, &y_test).unwrap();
        assert!(matches!(report, EvaluationReport::Classification { .. }));
    }

    #[test]
    fn classification_metrics_match_hand_computation() {
        let (model, x_test, y_test) = classification_data();
        let report = evaluate(&model, &x_test, &y_test).unwrap();
        let (accuracy, precision, recall, f1) = classification_metrics(&report);

        assert!(close(accuracy, 3.0 / 5.0), "accuracy = {accuracy}");
        assert!(close(precision, 2.0 / 3.0), "precision = {precision}");
        assert!(close(recall, 2.0 / 3.0), "recall = {recall}");
        assert!(close(f1, 2.0 / 3.0), "f1 = {f1}");
    }

    #[test]
    fn perfect_classifier_scores_one_everywhere() {
        let model = FakeClassifier { predictions: vec![1.0, 0.0, 1.0, 0.0] };
        let x_test = vec![vec![0.0]; 4];
        let y_test = vec![1.0, 0.0, 1.0, 0.0];

        let report = evaluate(&model, &x_test, &y_test).unwrap();
        let (accuracy, precision, recall, f1) = classification_metrics(&report);

        assert!(close(accuracy, 1.0));
        assert!(close(precision, 1.0));
        assert!(close(recall, 1.0));
        assert!(close(f1, 1.0));
    }

    #[test]
    fn classification_report_keeps_predictions() {
        let (model, x_test, y_test) = classification_data();
        let report = evaluate(&model, &x_test, &y_test).unwrap();
        assert_eq!(report.predictions(), &[1.0, 1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn classification_length_mismatch_is_propagated() {
        let (model, x_test, _) = classification_data();
        let y_test = vec![1.0, 0.0]; // 2 valeurs pour 5 prédictions
        let result = evaluate(&model, &x_test, &y_test);
        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    // ---------- classification binaire uniquement ----------

    #[test]
    fn classification_with_a_third_class_in_y_test_returns_error() {
        let model = FakeClassifier { predictions: vec![0.0, 1.0, 1.0] };
        let x_test = vec![vec![0.0]; 3];
        let result = evaluate(&model, &x_test, &[0.0, 1.0, 2.0]);
        assert!(matches!(result, Err(ForgeError::InvalidParameter { name: "class label", .. })));
    }

    #[test]
    fn classification_with_a_third_class_in_predictions_returns_error() {
        let model = FakeClassifier { predictions: vec![0.0, 2.0, 1.0] };
        let x_test = vec![vec![0.0]; 3];
        let result = evaluate(&model, &x_test, &[0.0, 1.0, 1.0]);
        assert!(matches!(result, Err(ForgeError::InvalidParameter { name: "class label", .. })));
    }

    // Faux régresseur : renvoie des prédictions fixées.
    struct FakeRegressor {
        predictions: Vec<f32>,
    }

    impl Model for FakeRegressor {
        fn fit(&mut self, _x: &[Vec<f32>], _y: &[f32]) -> Result<(), ForgeError> {
            Ok(())
        }

        fn predict(&self, _x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
            Ok(self.predictions.clone())
        }

        fn name(&self) -> &'static str {
            "fake regressor"
        }

        fn task(&self) -> Task {
            Task::Regression
        }
    }

    #[test]
    fn regression_target_outside_zero_one_still_works() {
        // la matrice de confusion n'est calculée que pour la classification
        let model = FakeRegressor { predictions: vec![10.0, 20.0, 35.0] };
        let x_test = vec![vec![0.0]; 3];
        let report = evaluate(&model, &x_test, &[10.0, 20.0, 35.0]).unwrap();
        let (r2, mae) = regression_metrics(&report);
        assert!(close(r2, 1.0), "R2 = {r2}");
        assert!(close(mae, 0.0), "MAE = {mae}");

        // valeurs négatives et non entières
        let model = FakeRegressor { predictions: vec![-3.5, 2.25, 7.0] };
        let report = evaluate(&model, &x_test, &[-3.0, 2.0, 8.0]).unwrap();
        let (_, mae) = regression_metrics(&report);
        assert!(close(mae, (0.5 + 0.25 + 1.0) / 3.0), "MAE = {mae}");
    }
}
