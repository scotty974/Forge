use crate::{
    error::error::ForgeError,
    input_treat::dataset::Dataset,
    model::{evaluate::EvaluationReport, model::Model},
    model_selection::{cross_validation::CrossValidationReport, grid_search::GridSearchReport},
};

pub enum Value {
    Dataset(Dataset),
    Features(Vec<Vec<f32>>),
    Target(Vec<f32>),
    Model(Box<dyn Model>),
    Report(EvaluationReport),
    // bilan d'une recherche sur grille (candidats, meilleurs paramètres)
    Search(GridSearchReport),
    // détail d'une validation croisée, pli par pli
    Validation(CrossValidationReport),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    Dataset,
    Features,
    Target,
    Model,
    Report,
    Search,
    Validation,
}

impl ValueType {
    pub fn name(&self) -> &'static str {
        match self {
            ValueType::Dataset => "Dataset",
            ValueType::Features => "Features",
            ValueType::Target => "Target",
            ValueType::Model => "Model",
            ValueType::Report => "Report",
            ValueType::Search => "Search",
            ValueType::Validation => "Validation",
        }
    }
}

impl Value {
    pub fn value_type(&self) -> ValueType {
        match self {
            Value::Dataset(_) => ValueType::Dataset,
            Value::Features(_) => ValueType::Features,
            Value::Target(_) => ValueType::Target,
            Value::Model(_) => ValueType::Model,
            Value::Report(_) => ValueType::Report,
            Value::Search(_) => ValueType::Search,
            Value::Validation(_) => ValueType::Validation,
        }
    }

    pub fn as_dataset(&self) -> Result<&Dataset, ForgeError> {
        match self {
            Value::Dataset(ds) => Ok(ds),
            other => Err(ForgeError::TypeMissMatch {
                context: "Value::as_dataset",
                expected: "Dataset".to_string(),
                found: other.value_type().name(),
            }),
        }
    }
    pub fn as_features(&self) -> Result<&[Vec<f32>], ForgeError> {
        match self {
            Value::Features(x) => Ok(x),
            other => Err(ForgeError::TypeMissMatch {
                context: "Value::as_features",
                expected: "Features".to_string(),
                found: other.value_type().name(),
            }),
        }
    }
    pub fn as_target(&self) -> Result<&[f32], ForgeError> {
        match self {
            Value::Target(y) => Ok(y),
            other => Err(ForgeError::TypeMissMatch {
                context: "Value::as_target",
                expected: "Target".to_string(),
                found: other.value_type().name(),
            }),
        }
    }
    pub fn as_model(&self) -> Result<&dyn Model, ForgeError> {
        match self {
            Value::Model(m) => Ok(m.as_ref()),
            other => Err(ForgeError::TypeMissMatch {
                context: "Value::as_model",
                expected: "Model".to_string(),
                found: other.value_type().name(),
            }),
        }
    }
    pub fn as_report(&self) -> Result<&EvaluationReport, ForgeError> {
        match self {
            Value::Report(r) => Ok(r),
            other => Err(ForgeError::TypeMissMatch {
                context: "Value::as_report",
                expected: "Report".to_string(),
                found: other.value_type().name(),
            }),
        }
    }
    pub fn as_search(&self) -> Result<&GridSearchReport, ForgeError> {
        match self {
            Value::Search(r) => Ok(r),
            other => Err(ForgeError::TypeMissMatch {
                context: "Value::as_search",
                expected: "Search".to_string(),
                found: other.value_type().name(),
            }),
        }
    }
    pub fn as_validation(&self) -> Result<&CrossValidationReport, ForgeError> {
        match self {
            Value::Validation(r) => Ok(r),
            other => Err(ForgeError::TypeMissMatch {
                context: "Value::as_validation",
                expected: "Validation".to_string(),
                found: other.value_type().name(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::simple_linear::LinearRegression;

    // un colis de chaque sorte
    fn dataset_value() -> Value {
        let ds = Dataset::new(vec!["a".to_string()], vec![vec![1.0], vec![2.0]]).unwrap();
        Value::Dataset(ds)
    }

    fn features_value() -> Value {
        Value::Features(vec![vec![1.0, 2.0], vec![3.0, 4.0]])
    }

    fn target_value() -> Value {
        Value::Target(vec![10.0, 20.0])
    }

    fn model_value() -> Value {
        Value::Model(Box::new(LinearRegression::new()))
    }

    fn report_value() -> Value {
        Value::Report(EvaluationReport::Regression{
            r2: 0.9,
            mae: 1.5,
            rmse: 2.0,
            predictions: vec![1.0, 2.0],
        })
    }

    // ---------- name ----------

    #[test]
    fn name_returns_readable_text() {
        assert_eq!(ValueType::Dataset.name(), "Dataset");
        assert_eq!(ValueType::Features.name(), "Features");
        assert_eq!(ValueType::Target.name(), "Target");
        assert_eq!(ValueType::Model.name(), "Model");
        assert_eq!(ValueType::Report.name(), "Report");
    }

    // ---------- value_type ----------

    #[test]
    fn value_type_matches_each_variant() {
        assert_eq!(dataset_value().value_type(), ValueType::Dataset);
        assert_eq!(features_value().value_type(), ValueType::Features);
        assert_eq!(target_value().value_type(), ValueType::Target);
        assert_eq!(model_value().value_type(), ValueType::Model);
        assert_eq!(report_value().value_type(), ValueType::Report);
    }

    // ---------- as_... : le bon colis ----------

    #[test]
    fn as_dataset_returns_content() {
        let v = dataset_value();

        let ds = v.as_dataset().unwrap();

        assert_eq!(ds.n_row(), 2);
    }

    #[test]
    fn as_features_returns_content() {
        let v = features_value();

        let x = v.as_features().unwrap();

        assert_eq!(x, &[vec![1.0, 2.0], vec![3.0, 4.0]]);
    }

    #[test]
    fn as_target_returns_content() {
        let v = target_value();

        let y = v.as_target().unwrap();

        assert_eq!(y, &[10.0, 20.0]);
    }

    #[test]
    fn as_model_returns_content() {
        let v = model_value();

        assert!(v.as_model().is_ok());
    }

    #[test]
    fn as_report_returns_content() {
        let v = report_value();

        let r = v.as_report().unwrap();
        let EvaluationReport::Regression {
            r2,
            predictions,
            ..
        } = r
        else {
            panic!("rapport de régression attendu");
        };

        assert_eq!(*r2, 0.9);
        assert_eq!(predictions.len(), 2);
    }

    #[test]
    fn as_does_not_consume_the_value() {
        let v = target_value();

        // on peut ouvrir le même colis deux fois
        let first = v.as_target().unwrap().len();
        let second = v.as_target().unwrap().len();

        assert_eq!(first, second);
    }

    // ---------- as_... : le mauvais colis ----------

    #[test]
    fn as_dataset_wrong_type_returns_error() {
        let v = features_value();

        match v.as_dataset() {
            Err(ForgeError::TypeMissMatch {
                expected, found, ..
            }) => {
                assert_eq!(expected, "Dataset");
                assert_eq!(found, "Features");
            }
            _ => panic!("TypeMissMatch attendu"),
        }
    }

    #[test]
    fn as_report_wrong_type_returns_error() {
        let v = target_value();

        match v.as_report() {
            Err(ForgeError::TypeMissMatch {
                expected, found, ..
            }) => {
                assert_eq!(expected, "Report");
                assert_eq!(found, "Target");
            }
            _ => panic!("TypeMissMatch attendu"),
        }
    }

    #[test]
    fn every_as_rejects_the_wrong_type() {
        let ds = dataset_value();
        let x = features_value();

        assert!(x.as_dataset().is_err());
        assert!(ds.as_features().is_err());
        assert!(ds.as_target().is_err());
        assert!(ds.as_model().is_err());
        assert!(ds.as_report().is_err());
    }

    // ---------- Search ----------

    fn search_value() -> Value {
        use crate::model_selection::{grid_search::{GridSearchReport, Params}, kfold::SplitKind, scoring::Scoring};
        Value::Search(GridSearchReport {
            scoring: Scoring::Mae,
            split: SplitKind::KFold,
            n_splits: 4,
            candidates: vec![],
            n_candidates: 0,
            stopped_early: false,
            best_index: 0,
            best_params: Params::new(),
            best_score: 0.5,
        })
    }

    #[test]
    fn search_name_and_value_type() {
        assert_eq!(ValueType::Search.name(), "Search");
        assert_eq!(search_value().value_type(), ValueType::Search);
    }

    #[test]
    fn as_search_returns_content() {
        let v = search_value();

        let r = v.as_search().unwrap();

        assert_eq!(r.n_splits, 4);
        assert_eq!(r.best_score, 0.5);
    }

    #[test]
    fn as_search_wrong_type_returns_error() {
        let v = report_value();

        match v.as_search() {
            Err(ForgeError::TypeMissMatch {
                expected, found, ..
            }) => {
                assert_eq!(expected, "Search");
                assert_eq!(found, "Report");
            }
            _ => panic!("TypeMissMatch attendu"),
        }
    }

    #[test]
    fn other_as_reject_a_search() {
        let s = search_value();

        assert!(s.as_dataset().is_err());
        assert!(s.as_features().is_err());
        assert!(s.as_target().is_err());
        assert!(s.as_model().is_err());
        assert!(s.as_report().is_err());
    }
}
