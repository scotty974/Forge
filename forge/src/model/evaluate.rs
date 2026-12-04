use crate::{
    error::error::ForgeError,
    metrics::error::{mae::mae, r2::r2},
    model::model::Model,
};

pub enum EvaluationReport {
    Regression {
        r2: f32,
        mae: f32,
        predictions: Vec<f32>,
    },
    Classification {
        accuracy: f32,
        precision: f32,
        recall: f32,
        f1: f32,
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
    Ok(EvaluationReport::Regression {
        r2: r2(y_test, &y_pred)?,
        mae: mae(y_test, &y_pred)?,
        predictions: y_pred,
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
}