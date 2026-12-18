use crate::{
    error::error::{ForgeError, LabelProblem}, metrics::{
        classification::{
            accuracy::accuracy, class_matrix::{ClassMatrix, MacroScore, class_matrix}, confusion_matrix::{check_binary_labels, confusion_matrix}, f1::f1_score, labels::{class_labels, is_binary}, precision::precision, recall::recall, roc::{RocCurve, roc_curve},
        }, error::{mae::mae, mse::mean_squared_error, r2::r2, rmse::rmse},
        clustering::{SILHOUETTE_MAX_ROWS, silhouette_sample},
    }, model::model::{Model, Task}, preprocessing::label::class_name,
    cluster::Clusterer,
};

pub enum EvaluationReport {
    Regression {
        r2: f32,
        mae: f32,
        /// Comme la MAE, dans l'unité de la cible, mais les grosses erreurs pèsent plus.
        rmse: f32,
        predictions: Vec<f32>,
    },
    /// Oui / non (classes 0 et 1) : précision, rappel et F1 de la classe 1. Autres
    /// classes : leur moyenne simple sur les classes (macro) ; `matrix` donne le détail.
    Classification {
        accuracy: f32,
        precision: f32,
        recall: f32,
        f1: f32,
        /// Courbe ROC (son aire : `RocCurve::auc`). `None` si le modèle ne donne pas de
        /// probabilités, si les lignes évaluées sont toutes de la même classe, ou
        /// s'il y a d'autres classes que 0 et 1.
        roc: Option<RocCurve>,
        /// Matrice de confusion, et mesures par classe (`ClassMatrix::per_class`).
        matrix: ClassMatrix,
        /// Cible texte : le nom de la classe `i` est `class_names[i]`. Sinon, vide.
        class_names: Vec<String>,
        predictions: Vec<f32>,
    },
}

/// Bilan d'un regroupement (voir `evaluate_clusters`) : rien à comparer, pas de cible.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusteringReport {
    /// Somme des carrés des distances de chaque ligne évaluée à son centre.
    pub inertia: f32,
    /// Silhouette moyenne (−1 à 1, voir `metrics::clustering::silhouette`), sur au plus
    /// `SILHOUETTE_MAX_ROWS` lignes tirées avec la graine 0. `None` s'il n'y a pas entre
    /// 2 et n − 1 groupes parmi les lignes évaluées.
    pub silhouette: Option<f32>,
    /// Nombre de lignes évaluées dans chaque groupe (un par centre, même vide).
    pub sizes: Vec<usize>,
    /// Numéro du groupe de chaque ligne.
    pub clusters: Vec<usize>,
}

impl EvaluationReport {
    /// Les prédictions, quel que soit le type de rapport.
    pub fn predictions(&self) -> &[f32] {
        match self {
            EvaluationReport::Regression { predictions, .. } => predictions,
            EvaluationReport::Classification { predictions, .. } => predictions,
        }
    }

    /// Le nom d'une classe, pour une cible texte.
    pub fn class_name(&self, class: f32) -> Option<&str> {
        match self {
            EvaluationReport::Regression { .. } => None,
            EvaluationReport::Classification { class_names, .. } => class_name(class_names, class),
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
    evaluate_with_names(model, x_test, y_test, &[])
}

/// Comme `evaluate`, pour une cible texte : `class_names[i]` est le nom de la classe `i`
/// (voir `LabelEncoder`). Les noms sont repris dans le rapport.
///
/// `y_test` doit avoir les numéros du modèle : s'il vient d'un autre fichier, voir
/// `Dataset::split_labels_with`. Une classe sans nom (du modèle, de `y_test` ou prédite) est
/// une erreur ; un nom sans aucune ligne est permis. Sans effet sur une régression.
pub fn evaluate_with_names(
    model: &dyn Model,
    x_test: &[Vec<f32>],
    y_test: &[f32],
    class_names: &[String],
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
            // oui / non ou plusieurs classes : c'est le modèle ou la cible entière qui le
            // dit. Les lignes évaluées peuvent, par hasard, ne montrer que des 0 et des 1.
            let mut known = model.classes().to_vec();
            if !class_names.is_empty() {
                check_named(class_names, [&known, y_test, &y_pred])?;
            }
            known.extend((0..class_names.len()).map(|i| i as f32));
            let observed_binary = [y_test, &y_pred].iter().all(|y| check_binary_labels("evaluate", y).is_ok());
            if !is_binary(&known) || !observed_binary {
                let matrix = class_matrix(&y_pred, y_test, &known)?;
                let MacroScore { precision, recall, f1 } = matrix.macro_score();
                return Ok(EvaluationReport::Classification {
                    accuracy: matrix.accuracy(),
                    precision,
                    recall,
                    f1,
                    roc: None,
                    matrix,
                    class_names: class_names.to_vec(),
                    predictions: y_pred,
                });
            }
            let cm = confusion_matrix(&y_pred, y_test)?;
            let (mut precision, mut recall) = (precision(cm), recall(cm));
            let mut f1 = f1_score(precision, recall);
            if !class_names.is_empty() {
                // deux noms : aucun n'est le « oui », la moyenne des deux classes
                MacroScore { precision, recall, f1 } = ClassMatrix::from(cm).macro_score();
            }
            let roc = match model.predict_proba(x_test)?.map(|scores| roc_curve(y_test, &scores)) {
                // une seule classe : la courbe n'est pas définie, les autres mesures si
                None | Some(Err(ForgeError::ConstantTarget { .. })) => None,
                Some(curve) => Some(curve?),
            };

            EvaluationReport::Classification {
                accuracy: accuracy(cm),
                precision,
                recall,
                f1,
                roc,
                matrix: cm.into(),
                class_names: class_names.to_vec(),
                predictions: y_pred,
            }
        }
    })
}

/// Inertie, silhouette et taille des groupes d'un regroupement sur les lignes `x`. Les
/// groupes et les distances viennent d'un seul passage (`Clusterer::assign`). La silhouette
/// est calculée sur ces mêmes lignes `x`, telles qu'elles sont données.
pub fn evaluate_clusters(model: &dyn Clusterer, x: &[Vec<f32>]) -> Result<ClusteringReport, ForgeError> {
    if x.is_empty() {
        return Err(ForgeError::EmptyData { context: "evaluate_clusters" });
    }
    let (clusters, distances) = model.assign(x)?;
    let mut sizes = vec![0; model.centers().len()];
    let mut inertia = 0.0f64;
    for (row, &group) in distances.iter().zip(&clusters) {
        sizes[group] += 1;
        inertia += f64::from(row[group]) * f64::from(row[group]);
    }
    let silhouette = match silhouette_sample(x, &clusters, SILHOUETTE_MAX_ROWS, 0) {
        Ok(s) => Some(s),
        // un seul groupe, ou une ligne par groupe : pas de silhouette, le reste si
        Err(ForgeError::InvalidConfig { .. }) => None,
        Err(e) => return Err(e),
    };
    Ok(ClusteringReport { inertia: inertia as f32, silhouette, sizes, clusters })
}

fn check_named(names: &[String], classes: [&[f32]; 3]) -> Result<(), ForgeError> {
    const CONTEXT: &str = "evaluate_with_names";
    for class in class_labels(CONTEXT, &classes.concat())? {
        if class_name(names, class).is_none() {
            return Err(ForgeError::ClassLabel { context: CONTEXT, problem: LabelProblem::Unnamed { class, names: names.len() } });
        }
    }
    Ok(())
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
            matrix: class_matrix(&[1.0, 0.0], &[1.0, 0.0], &[]).unwrap(),
            class_names: vec![],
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

    // ---------- plus de deux classes ----------

    #[test]
    fn a_third_class_in_the_rows_gives_macro_scores() {
        let x_test = vec![vec![0.0]; 3];
        for (pred, truth) in [([0.0, 1.0, 1.0], [0.0, 1.0, 2.0]), ([0.0, 2.0, 1.0], [0.0, 1.0, 1.0])] {
            let report = evaluate(&FakeClassifier { predictions: pred.to_vec() }, &x_test, &truth).unwrap();
            assert!(close(classification_metrics(&report).0, 2.0 / 3.0));
            let EvaluationReport::Classification { matrix, roc, .. } = report else { unreachable!() };
            assert_eq!(matrix.classes, [0.0, 1.0, 2.0]);
            assert!(roc.is_none());
        }
        let r = evaluate(&FakeClassifier { predictions: vec![0.0, 1.0, 2.0] }, &x_test, &[0.0, 1.0, 1.5]);
        assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "class label", .. })));
    }

    #[test]
    fn a_class_without_a_name_is_an_error() {
        let names = ["lys", "rose", "tulipe"].map(String::from);
        let x = [vec![0.0], vec![1.0], vec![2.0]];
        let run = |y: [f32; 3], y_test: [f32; 3]| {
            let mut m = crate::classification::knn::KNearestNeighbors::new(1);
            m.fit(&x, &y).unwrap();
            evaluate_with_names(&m, &x, &y_test, &names)
        };
        let unnamed = |r: Result<EvaluationReport, ForgeError>, class: &str| match r {
            Err(e @ ForgeError::ClassLabel { context: "evaluate_with_names", .. }) => assert!(e.to_string().contains(class), "{e}"),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("erreur attendue"),
        };
        unnamed(run([3.0, 5.0, 8.0], [3.0, 5.0, 8.0]), "class 3");
        unnamed(run([0.0, 1.0, 2.0], [0.0, 1.0, 7.0]), "class 7");
        unnamed(run([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]), "class -1");
        // « tulipe » a un nom mais aucune ligne : permis
        assert!(run([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]).is_ok());
    }

    #[test]
    fn test_rows_without_the_third_class_still_get_macro_scores() {
        // 1-NN : la ligne 0.9 est vraie 0, prédite 1
        let x = [vec![0.0], vec![1.0], vec![2.0]];
        let (x_test, y_test) = ([vec![0.1], vec![0.9], vec![1.1]], [0.0, 0.0, 1.0]);
        let scores = |labels: [f32; 3], names: &[String]| {
            let mut m = crate::classification::knn::KNearestNeighbors::new(1);
            m.fit(&x, &labels).unwrap();
            evaluate_with_names(&m, &x_test, &y_test, names).unwrap()
        };
        let three = scores([0.0, 1.0, 2.0], &[]);
        let (_, precision, recall, f1) = classification_metrics(&three);
        assert!(close(precision, 0.75) && close(recall, 0.75) && close(f1, 2.0 / 3.0));
        // les mêmes réponses d'un modèle oui / non : classe 1 seulement
        let two = scores([0.0, 1.0, 1.0], &[]);
        let (_, precision, recall, _) = classification_metrics(&two);
        assert!(close(precision, 0.5) && close(recall, 1.0));
        // trois noms : la cible entière a trois classes, même si le modèle n'en a vu que deux
        let names = ["a", "b", "c"].map(String::from);
        let named = scores([0.0, 1.0, 1.0], &names);
        assert!(close(classification_metrics(&named).1, 0.75));
        assert_eq!((named.class_name(2.0), named.class_name(3.0)), (Some("c"), None));
        // deux noms : la moyenne des deux classes, mais toujours une courbe ROC
        let two_named = scores([0.0, 1.0, 1.0], &["Lyon", "Paris"].map(String::from));
        let (_, precision, recall, f1) = classification_metrics(&two_named);
        assert!(close(precision, 0.75) && close(recall, 0.75) && close(f1, 2.0 / 3.0));
        assert!(matches!(two_named, EvaluationReport::Classification { roc: Some(_), .. }));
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
