
use core::fmt;

#[derive(Debug)]
pub enum ForgeError {
    EmptyData { context: &'static str },
    LengthMismatch { context: &'static str, left: usize, right: usize },
    ZeroVariance { column: usize },
    NotFitted,
    Diverged { epoch: usize },
    ZeroEcart { context : &'static str},
    InvalidParameter { context: &'static str, name: &'static str, value: f32, expected: &'static str },
    Io(std::io::Error),
    Json(serde_json::Error),
    ConstantTarget {context :&'static str},
    Csv(csv::Error),
    Plot(String),
    UnknowColumn {context:&'static str, name:String},
    DuplicateColumn {context:&'static str, name:String},
    TooManyCategories {context:&'static str, column:String, count:usize, max:usize},
    // plus de classes que la limite : la cible est sans doute un nombre à prédire
    TooManyClasses {context:&'static str, count:usize, max:usize},
    // cible texte : ligne de données (à partir de 1) sans étiquette
    MissingLabel {context:&'static str, column:String, row:usize},
    TypeMissMatch {context:&'static str, expected:String, found: &'static str},
    MissingInput {context:&'static str, port:String},
    UnknowNode { context: &'static str, id: usize },
    UnknowPort { context: &'static str, node : usize, port: String },
    InputAlreadyConnected { context: &'static str, node : usize, port: String },
    Cycle { context: &'static str },
    Cancelled { context: &'static str },
    // configuration invalide qui ne tient pas dans un seul nombre (grille vide, métrique incompatible...)
    InvalidConfig { context: &'static str, reason: String },
    // étiquette de classe que le modèle ne sait pas relier aux siennes : laquelle, et pourquoi
    ClassLabel { context: &'static str, problem: LabelProblem },
}

/// Pourquoi une étiquette de classe ne correspond à aucune classe du modèle. Les étiquettes
/// sont données telles quelles, pour être citées sans relire le message anglais.
#[derive(Debug, Clone, PartialEq)]
pub enum LabelProblem {
    /// Un nom que le modèle n'a jamais appris ; `known` : les noms du modèle.
    Unknown { label: String, known: Vec<String> },
    /// Le modèle a appris des numéros, la cible a des noms : `label` en est un.
    Named { label: String },
    /// Le modèle a appris des noms (`known`), la cible a des numéros : `label` en est un.
    Numbered { label: String, known: Vec<String> },
    /// Un numéro de classe qui n'a pas de nom parmi les `names` donnés.
    Unnamed { class: f32, names: usize },
}

impl fmt::Display for LabelProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // les premiers noms : il peut y en avoir cent
        let listed = |names: &[String]| {
            let shown = names.iter().take(10).map(String::as_str).collect::<Vec<_>>().join(", ");
            if names.len() > 10 { format!("{shown}, ...") } else { shown }
        };
        match self {
            LabelProblem::Unknown { label, known } => write!(f, "unknown label « {label} » : the known classes are {}", listed(known)),
            LabelProblem::Named { label } => write!(f, "the model was trained on numeric classes but this target has names (label « {label} »)"),
            LabelProblem::Numbered { label, known } => {
                write!(f, "the model was trained on named classes ({}) but this target has numbers (label {label})", listed(known))
            }
            LabelProblem::Unnamed { class, names } => write!(f, "class {class} has no name ({names} names given)"),
        }
    }
}

pub type Result<T> = std::result::Result<T, ForgeError>;


impl fmt::Display for ForgeError{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForgeError::EmptyData { context} => write!(f, "{context} : data is empty"),
            ForgeError::NotFitted => write!(f, "Model not trained for now"),
            ForgeError::LengthMismatch { context, left, right } => write!(f, "{context} : different length ({left}|{right})"),
            ForgeError::ZeroVariance { column } => write!(f, "{column} has the same value"),
            ForgeError::Diverged { epoch }=> write!(f, "the training has diverged at {epoch} epoch : reduce the learning rate"),
            ForgeError::Io(e) => write!(f, "file error : {e}"),
            ForgeError::Json(e) => write!(f, "JSON error : {e}"),
            ForgeError::ZeroEcart { context } => write!(f, "{context}"),
            ForgeError::ConstantTarget { context } => write!(f, "{context} : the target is constant in the scored data (test set or cross-validation test fold), R² is undefined (use more test rows, fewer folds or another metric such as MAE)"),
            ForgeError::Csv(e) => write!(f, "CSV error : {e}"),
            ForgeError::Plot(e) => write!(f, "plot error : {e}"),
            ForgeError::InvalidParameter { context, name, value, expected } => write!(f, "{context} : invalid {name} ({value}), expected {expected}"),
            ForgeError::UnknowColumn { context, name } => write!(f, "{context} : {name}"),
            ForgeError::DuplicateColumn { context, name } => write!(f, "{context} : {name}"),
            ForgeError::TooManyCategories { context, column, count, max } => write!(f, "{context} : column {column} has {count} distinct values (max {max})"),
            ForgeError::TooManyClasses { context, count, max } => write!(f, "{context} : the target has {count} distinct values (max {max} classes) : it looks like a number to predict, use a regression model"),
            ForgeError::MissingLabel { context, column, row } => write!(f, "{context} : the target column {column} has no label on data row {row}"),
            ForgeError::TypeMissMatch { context, expected, found } => writeln!(f, "{context} : expected :{expected}, found: {found}"),
            ForgeError::MissingInput { context, port } => write!(f, "{context}"),
            ForgeError::UnknowNode { context, id } => write!(f, "{context} : {id}"),
            ForgeError::UnknowPort { context, node, port } => write!(f, "{context} : {node}-{port}"),
            ForgeError::InputAlreadyConnected { context, node, port } => write!(f, "{context} : {node}-{port}"),
            ForgeError::Cycle { context } => write!(f, "{context}"),
            ForgeError::Cancelled { context } => write!(f, "{context}"),
            ForgeError::InvalidConfig { context, reason } => write!(f, "{context} : {reason}"),
            ForgeError::ClassLabel { context, problem } => write!(f, "{context} : {problem}"),
        }
    }
}

impl std::error::Error for ForgeError {}

impl From<std::io::Error> for ForgeError {
    fn from(e: std::io::Error) -> Self {
        ForgeError::Io(e)
    }
}

impl From<serde_json::Error> for ForgeError {
    fn from(e: serde_json::Error) -> Self {
        ForgeError::Json(e)
    }
}

impl From<csv::Error> for ForgeError {
    fn from(e: csv::Error) -> Self {
        ForgeError::Csv(e)
    }
}

impl<E: std::error::Error + Send + Sync> From<plotters::drawing::DrawingAreaErrorKind<E>> for ForgeError {
    fn from(e: plotters::drawing::DrawingAreaErrorKind<E>) -> Self {
        ForgeError::Plot(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------- Display ----------

    #[test]
    fn constant_target_display_explains_the_problem() {
        let text = ForgeError::ConstantTarget { context: "r2" }.to_string();
        assert!(text.contains("r2 : the target is constant"), "{text}");
        assert!(text.contains("R² is undefined"), "{text}");
    }

    #[test]
    fn invalid_config_display() {
        let e = ForgeError::InvalidConfig { context: "GridSearch::fit", reason: "boom".to_string() };
        assert_eq!(e.to_string(), "GridSearch::fit : boom");
    }
}
