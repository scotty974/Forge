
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
    TypeMissMatch {context:&'static str, expected:String, found: &'static str},
    MissingInput {context:&'static str, port:String},
    UnknowNode { context: &'static str, id: usize },
    UnknowPort { context: &'static str, node : usize, port: String },
    InputAlreadyConnected { context: &'static str, node : usize, port: String },
    Cycle { context: &'static str },
    Cancelled { context: &'static str },
    // configuration invalide qui ne tient pas dans un seul nombre (grille vide, métrique incompatible...)
    InvalidConfig { context: &'static str, reason: String }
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
            ForgeError::TypeMissMatch { context, expected, found } => writeln!(f, "{context} : expected :{expected}, found: {found}"),
            ForgeError::MissingInput { context, port } => write!(f, "{context}"),
            ForgeError::UnknowNode { context, id } => write!(f, "{context} : {id}"),
            ForgeError::UnknowPort { context, node, port } => write!(f, "{context} : {node}-{port}"),
            ForgeError::InputAlreadyConnected { context, node, port } => write!(f, "{context} : {node}-{port}"),
            ForgeError::Cycle { context } => write!(f, "{context}"),
            ForgeError::Cancelled { context } => write!(f, "{context}"),
            ForgeError::InvalidConfig { context, reason } => write!(f, "{context} : {reason}")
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
