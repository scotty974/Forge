use crate::{
    error::error::ForgeError,
    metrics::error::{mae::mae, r2::r2},
    model::model::Model,
};

pub struct EvaluationReport {
    pub r2: f32,
    pub mae: f32,
    pub predictions: Vec<f32>,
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

    Ok(EvaluationReport {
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

    #[test]
    fn simple_regression_perfect_line() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = LinearRegression::new();

        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();

        assert!(report.r2 > 0.999, "R2 = {}", report.r2);
        assert!(report.mae < 1e-3, "MAE = {}", report.mae);
    }

    #[test]
    fn multiple_regression_perfect_line() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = MultipleLinearRegression::new(0.01, 10_000);

        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();

        assert!(report.r2 > 0.999, "R2 = {}", report.r2);
        assert!(report.mae < 1e-2, "MAE = {}", report.mae);
    }

    #[test]
    fn report_contains_one_prediction_per_test_row() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = LinearRegression::new();

        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();

        assert_eq!(report.predictions.len(), x_test.len());
    }

    #[test]
    fn report_predictions_match_the_line() {
        let (x_train, y_train, x_test, y_test) = data();
        let mut model = LinearRegression::new();

        let report = train_evaluate(&mut model, &x_train, &y_train, &x_test, &y_test).unwrap();

        // y_test = [17, 19, 21]
        for (pred, expected) in report.predictions.iter().zip(y_test.iter()) {
            assert!(
                (pred - expected).abs() < 1e-3,
                "{pred} au lieu de {expected}"
            );
        }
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
            assert!(report.r2 > 0.999, "{} : R2 = {}", model.name(), report.r2);
        }
    }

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
