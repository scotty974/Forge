//! Enregistrer un modèle entraîné dans un fichier JSON, et le relire pour prédire.
//!
//! Le fichier contient tout ce qu'il faut pour partir d'une ligne brute : les noms et
//! l'ordre des colonnes, les catégories des colonnes texte, les étapes de préparation
//! déjà apprises, puis le modèle. Sans elles, une prédiction serait fausse sans erreur.
//!
//! ```json
//! {
//!   "format": "forge/model",
//!   "version": 1,
//!   "target": "prix",
//!   "features": ["surface", "ville_Lyon", "ville_Paris"],
//!   "text_columns": [{ "name": "ville", "categories": ["Lyon", "Paris"] }],
//!   "prep": [{ "step": "scale", "mean": [80.0, 0.5, 0.5], "std": [20.0, 0.5, 0.5] }],
//!   "model": { "type": "multiple_linear_regression", "weights": [12.0, 1.0, 3.0], "bias": 210.0 }
//! }
//! ```
//!
//! Les champs inconnus sont ignorés à la lecture : un programme peut y ajouter les siens.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use serde::{Deserialize, Serialize};

use crate::{
    classification::{knn::KNearestNeighbors, regression_logistic::LogisticRegression},
    error::error::ForgeError,
    linear::{multiple_linear::MultipleLinearRegression, simple_linear::LinearRegression},
    metrics::classification::confusion_matrix::check_binary_labels,
    model::model::{Model, Task},
    preprocessing::{imputer::Imputer, one_hot::OneHotEncoder, scaler::StandardScaler},
    tree::decision_tree::{DecisionTree, Node},
};

pub const FORMAT: &str = "forge/model";
pub const VERSION: u32 = 1;

const CONTEXT: &str = "ModelFile";

fn invalid(reason: impl Into<String>) -> ForgeError {
    ForgeError::InvalidConfig { context: CONTEXT, reason: reason.into() }
}

/// Ce qu'un modèle a appris. Ni les réglages d'entraînement ni l'historique de la
/// loss : ils ne servent pas à prédire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SavedModel {
    SimpleLinearRegression { slope: f32, intercept: f32 },
    /// Avec ou sans pénalité (Ridge) : une fois apprise, la formule est la même.
    MultipleLinearRegression { weights: Vec<f32>, bias: f32 },
    LogisticRegression { weights: Vec<f32>, bias: f32 },
    KNearestNeighbors { k: usize, x: Vec<Vec<f32>>, y: Vec<f32> },
    /// `nodes` : la racine en premier, les enfants toujours après leur parent.
    DecisionTree { task: Task, n_features: usize, nodes: Vec<Node> },
}

impl SavedModel {
    /// Nombre de colonnes attendues.
    pub fn n_features(&self) -> usize {
        match self {
            SavedModel::SimpleLinearRegression { .. } => 1,
            SavedModel::MultipleLinearRegression { weights, .. } | SavedModel::LogisticRegression { weights, .. } => weights.len(),
            SavedModel::KNearestNeighbors { x, .. } => x.first().map_or(0, Vec::len),
            SavedModel::DecisionTree { n_features, .. } => *n_features,
        }
    }

    /// Un fichier modifié à la main ne doit ni paniquer, ni boucler, ni prédire NaN.
    fn check(&self) -> Result<(), ForgeError> {
        let finite = |what: &str, values: &[f32]| match values.iter().all(|v| v.is_finite()) {
            true => Ok(()),
            false => Err(invalid(format!("the model has a non-finite {what}"))),
        };
        match self {
            SavedModel::SimpleLinearRegression { slope, intercept } => finite("coefficient", &[*slope, *intercept]),
            SavedModel::MultipleLinearRegression { weights, bias } | SavedModel::LogisticRegression { weights, bias } => {
                finite("weight", weights)?;
                finite("bias", &[*bias])
            }
            SavedModel::KNearestNeighbors { k, x, y } => {
                let width = self.n_features();
                if x.len() != y.len() || x.iter().any(|row| row.len() != width) {
                    return Err(invalid("the stored rows don't have the same size"));
                }
                if *k == 0 || *k > x.len() {
                    return Err(invalid(format!("k = {k} with {} stored rows", x.len())));
                }
                check_binary_labels(CONTEXT, y)?;
                x.iter().try_for_each(|row| finite("stored value", row))
            }
            SavedModel::DecisionTree { task, n_features, nodes } => {
                if nodes.is_empty() {
                    return Err(invalid("the tree is empty"));
                }
                for (i, node) in nodes.iter().enumerate() {
                    finite("tree value", &[node.value])?;
                    if *task == Task::Classification && !(0.0..=1.0).contains(&node.value) {
                        return Err(invalid(format!("tree node {i}: {} is not a share between 0 and 1", node.value)));
                    }
                    let Some(s) = &node.split else { continue };
                    finite("tree threshold", &[s.threshold])?;
                    // un enfant placé avant son parent pourrait créer une boucle
                    if s.feature >= *n_features || [s.left, s.right].iter().any(|&c| c <= i || c >= nodes.len()) {
                        return Err(invalid(format!("tree node {i} points outside the tree or its columns")));
                    }
                }
                Ok(())
            }
        }
    }

    fn build(&self) -> Box<dyn Model + Send + Sync> {
        match self.clone() {
            SavedModel::SimpleLinearRegression { slope, intercept } => Box::new(LinearRegression::from_parts(slope, intercept)),
            SavedModel::MultipleLinearRegression { weights, bias } => Box::new(MultipleLinearRegression::from_parts(weights, bias)),
            SavedModel::LogisticRegression { weights, bias } => Box::new(LogisticRegression::from_parts(weights, bias)),
            SavedModel::KNearestNeighbors { k, x, y } => Box::new(KNearestNeighbors::from_parts(k, x, y)),
            SavedModel::DecisionTree { task, n_features, nodes } => Box::new(DecisionTree::from_parts(task, n_features, nodes)),
        }
    }
}

/// Une étape de préparation déjà apprise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "step", rename_all = "snake_case")]
pub enum SavedStep {
    /// Valeur qui remplace une case vide, par colonne.
    Impute { values: Vec<f32> },
    Scale { mean: Vec<f32>, std: Vec<f32> },
}

impl From<&Imputer> for SavedStep {
    fn from(i: &Imputer) -> Self {
        SavedStep::Impute { values: i.fill_values().to_vec() }
    }
}

impl From<&StandardScaler> for SavedStep {
    fn from(s: &StandardScaler) -> Self {
        SavedStep::Scale { mean: s.mean_(), std: s.std_().to_vec() }
    }
}

impl SavedStep {
    fn check(&self, n_features: usize) -> Result<(), ForgeError> {
        let (name, columns): (_, Vec<&Vec<f32>>) = match self {
            SavedStep::Impute { values } => ("impute", vec![values]),
            SavedStep::Scale { mean, std } => ("scale", vec![mean, std]),
        };
        if columns.iter().any(|c| c.len() != n_features || c.iter().any(|v| !v.is_finite())) {
            return Err(invalid(format!("step « {name} » needs one finite value for each of the {n_features} columns")));
        }
        match self {
            SavedStep::Scale { std, .. } if std.iter().any(|s| *s <= 0.0) => Err(invalid("step « scale » has a std <= 0")),
            _ => Ok(()),
        }
    }

    fn transform(&self, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        match self {
            SavedStep::Impute { values } => Imputer::from_parts(values.clone()).transform(x),
            SavedStep::Scale { mean, std } => StandardScaler::from_parts(mean.clone(), std.clone()).transform(x),
        }
    }
}

/// Une colonne texte, et les catégories devenues des colonnes 0 / 1 « colonne_catégorie ».
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedTextColumn {
    pub name: String,
    pub categories: Vec<String>,
}

/// Un modèle entraîné et tout ce qu'il faut pour l'utiliser sur une ligne brute.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelFile {
    format: String,
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Colonnes attendues par le modèle, dans l'ordre.
    pub features: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub text_columns: Vec<SavedTextColumn>,
    /// Étapes à appliquer aux colonnes, dans l'ordre.
    #[serde(default)]
    pub prep: Vec<SavedStep>,
    pub model: SavedModel,
}

impl ModelFile {
    /// `features` : le nom de chaque colonne reçue par le modèle, dans l'ordre.
    pub fn new(model: &dyn Model, features: Vec<String>) -> Result<Self, ForgeError> {
        let model = model.to_saved()?;
        let file =
            ModelFile { format: FORMAT.into(), version: VERSION, target: None, features, text_columns: Vec::new(), prep: Vec::new(), model };
        file.check()?;
        Ok(file)
    }

    pub fn with_target(mut self, target: impl Into<String>) -> Self {
        self.target = Some(target.into());
        self
    }

    /// Ajoute une étape apprise (`&Imputer` ou `&StandardScaler`), après les précédentes.
    pub fn with_step(mut self, step: impl Into<SavedStep>) -> Self {
        self.prep.push(step.into());
        self
    }

    /// Retient les colonnes texte de l'encodeur qui donnent au moins une colonne au modèle.
    pub fn with_encoder(mut self, encoder: &OneHotEncoder) -> Self {
        for (name, categories) in encoder.categories() {
            if categories.iter().any(|c| self.features.contains(&format!("{name}_{c}"))) {
                self.text_columns.push(SavedTextColumn { name: name.into(), categories: categories.to_vec() });
            }
        }
        self
    }

    fn check(&self) -> Result<(), ForgeError> {
        self.model.check()?;
        let n = self.model.n_features();
        if self.features.len() != n {
            return Err(invalid(format!("{} column names for a model with {n} columns", self.features.len())));
        }
        let mut seen = HashSet::new();
        if let Some(name) = self.features.iter().find(|f| !seen.insert(f.as_str())) {
            return Err(ForgeError::DuplicateColumn { context: CONTEXT, name: name.clone() });
        }
        self.prep.iter().try_for_each(|s| s.check(n))
    }

    pub fn to_json(&self) -> Result<String, ForgeError> {
        self.check()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// `Json` si le texte n'est pas du JSON ou n'a pas la bonne forme, `InvalidConfig` si
    /// c'est un autre type de fichier, une version plus récente ou un contenu incohérent.
    pub fn from_json(text: &str) -> Result<Self, ForgeError> {
        let value: serde_json::Value = serde_json::from_str(text)?;
        if value["format"] != FORMAT {
            return Err(invalid(format!("not a model file (expected \"format\": \"{FORMAT}\")")));
        }
        match value["version"].as_u64() {
            Some(v) if v > u64::from(VERSION) => {
                return Err(invalid(format!("version {v} is more recent than this program (version {VERSION})")));
            }
            _ => {}
        }
        let file: ModelFile = serde_json::from_value(value)?;
        file.check()?;
        Ok(file)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ForgeError> {
        Ok(std::fs::write(path, self.to_json()?)?)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, ForgeError> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    /// Le modèle, qui reçoit des lignes brutes (dans l'ordre de `features`) et applique
    /// lui-même la préparation. Il prédit seulement : `fit` renvoie une erreur.
    pub fn build(&self) -> Result<LoadedModel, ForgeError> {
        self.check()?;
        Ok(LoadedModel { prep: self.prep.clone(), model: self.model.build() })
    }

    /// Une ligne pour `build`, à partir des valeurs du fichier d'origine : nom de colonne →
    /// texte, comme dans un CSV. Une catégorie inconnue ou vide donne des 0, comme à
    /// l'entraînement ; une case numérique vide n'est acceptée que si une étape la remplit.
    pub fn row(&self, record: &HashMap<String, String>) -> Result<Vec<f32>, ForgeError> {
        let get = |name: &str| {
            record
                .get(name)
                .map(|v| v.trim())
                .ok_or_else(|| ForgeError::UnknowColumn { context: "ModelFile::row : missing column", name: name.into() })
        };
        let mut encoded = HashMap::new();
        for column in &self.text_columns {
            let value = get(&column.name)?;
            for c in &column.categories {
                encoded.insert(format!("{}_{c}", column.name), f32::from(u8::from(c == value)));
            }
        }
        let fills = self.prep.iter().any(|s| matches!(s, SavedStep::Impute { .. }));
        self.features
            .iter()
            .map(|name| {
                if let Some(v) = encoded.get(name) {
                    return Ok(*v);
                }
                let text = get(name)?;
                if text.is_empty() && fills {
                    return Ok(f32::NAN);
                }
                text.parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| invalid(format!("column « {name} » : « {text} » is not a number")))
            })
            .collect()
    }
}

/// Un modèle relu : préparation déjà apprise, puis modèle. Il ne change plus, et peut
/// donc répondre depuis plusieurs threads à la fois.
pub struct LoadedModel {
    prep: Vec<SavedStep>,
    model: Box<dyn Model + Send + Sync>,
}

impl LoadedModel {
    fn transform(&self, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        self.prep.iter().try_fold(x.to_vec(), |x, step| step.transform(&x))
    }
}

impl Model for LoadedModel {
    fn fit(&mut self, _x: &[Vec<f32>], _y: &[f32]) -> Result<(), ForgeError> {
        Err(ForgeError::InvalidConfig {
            context: "LoadedModel::fit",
            reason: "a loaded model only predicts : its training settings are not in the file".into(),
        })
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        self.model.predict(&self.transform(x)?)
    }

    fn predict_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<f32>>, ForgeError> {
        self.model.predict_proba(&self.transform(x)?)
    }

    fn name(&self) -> &'static str {
        self.model.name()
    }

    fn task(&self) -> Task {
        self.model.task()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        input_treat::loader::parse_csv,
        preprocessing::{imputer::ImputerStrategy, prepared::Prepared},
    };
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("c{i}")).collect()
    }

    /// Lignes avec des cases vides, valeurs sans écriture décimale courte.
    fn data(n_cols: usize) -> (Vec<Vec<f32>>, Vec<f32>, Vec<f32>) {
        let mut rng = StdRng::seed_from_u64(3);
        let x: Vec<Vec<f32>> = (0..60)
            .map(|i| (0..n_cols).map(|j| if (i + j) % 11 == 5 { f32::NAN } else { rng.random_range(-3.0f32..9.0) / 7.0 }).collect())
            .collect();
        let score = |r: &Vec<f32>| r.iter().map(|v| if v.is_nan() { 0.3 } else { *v }).sum::<f32>();
        let y = x.iter().map(|r| 2.0 * score(r) + 1.0).collect();
        let class = x.iter().map(|r| f32::from(u8::from(score(r) > 0.4 * n_cols as f32))).collect();
        (x, y, class)
    }

    #[test]
    fn every_model_predicts_exactly_the_same_after_a_round_trip() {
        let models: Vec<(&str, Box<dyn Model>, usize)> = vec![
            ("simple_linear_regression", Box::new(LinearRegression::new()), 1),
            ("multiple_linear_regression", Box::new(MultipleLinearRegression::new(0.05, 200).with_alpha(0.1)), 3),
            ("logistic_regression", Box::new(LogisticRegression::new(0.2, 200)), 3),
            ("k_nearest_neighbors", Box::new(KNearestNeighbors::new(4)), 3),
            ("decision_tree", Box::new(DecisionTree::new(Task::Regression)), 3),
            ("decision_tree", Box::new(DecisionTree::new(Task::Classification).with_max_depth(4)), 3),
        ];
        for (i, (key, mut model, n_cols)) in models.into_iter().enumerate() {
            let (raw, value, class) = data(n_cols);
            let mut imputer = Imputer::new(ImputerStrategy::Median);
            imputer.fit(&raw).unwrap();
            let filled = imputer.transform(&raw).unwrap();
            let mut scaler = StandardScaler::new();
            scaler.fit(&filled).unwrap();
            let x = scaler.transform(&filled).unwrap();
            model.fit(&x, if model.task() == Task::Classification { &class } else { &value }).unwrap();

            let file = ModelFile::new(&*model, names(n_cols)).unwrap().with_target("y").with_step(&imputer).with_step(&scaler);
            let path = std::env::temp_dir().join(format!("forge_persist_{i}.json"));
            file.save(&path).unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(text.contains(&format!("\"type\": \"{key}\"")) && text.contains("\"version\": 1"), "{text}");

            let back = ModelFile::load(&path).unwrap();
            assert_eq!(back, file, "{key}");
            let loaded = back.build().unwrap();
            assert_eq!((loaded.name(), loaded.task()), (model.name(), model.task()));
            // lignes brutes d'un côté, préparées de l'autre : exactement les mêmes réponses
            assert_eq!(loaded.predict(&raw).unwrap(), model.predict(&x).unwrap(), "{key}");
            assert_eq!(loaded.predict_proba(&raw).unwrap(), model.predict_proba(&x).unwrap(), "{key}");
            assert!(matches!(loaded.predict(&[vec![1.0; n_cols + 1]]), Err(ForgeError::LengthMismatch { .. })));
        }
    }

    #[test]
    fn any_f32_survives_the_json() {
        let mut rng = StdRng::seed_from_u64(8);
        let weights: Vec<f32> = (0..50_000).map(|_| f32::from_bits(rng.random())).filter(|v| v.is_finite()).collect();
        let n = weights.len();
        let m = MultipleLinearRegression::from_parts(weights, f32::MIN_POSITIVE);
        let file = ModelFile::new(&m, names(n)).unwrap();
        let back = ModelFile::from_json(&file.to_json().unwrap()).unwrap();
        let bits = |f: &ModelFile| match &f.model {
            SavedModel::MultipleLinearRegression { weights, .. } => weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
            m => panic!("{m:?}"),
        };
        assert_eq!(bits(&back), bits(&file));
    }

    #[test]
    fn a_row_is_built_from_the_columns_of_the_original_file() {
        let csv = "ville,surface,pays,etage,prix\nParis,50,FR,1,500\nLyon,70,FR,,350\n,90,FR,3,300\nParis,30,FR,2,320\nLyon,40,FR,5,220\n";
        let raw = parse_csv(csv).unwrap();
        let mut encoder = OneHotEncoder::new();
        encoder.fit(raw.text_columns()).unwrap();
        let encoded = encoder.transform_dataset(&raw).unwrap();
        let (x, y) = encoded.split_target("prix").unwrap();
        let features: Vec<String> = encoded.headers().iter().filter(|h| *h != "prix").cloned().collect();
        let mut imputer = Imputer::new(ImputerStrategy::Mean);
        imputer.fit(&x).unwrap();
        let filled = imputer.transform(&x).unwrap();
        let mut tree = DecisionTree::new(Task::Regression);
        tree.fit(&filled, &y).unwrap();

        let file = ModelFile::new(&tree, features).unwrap().with_encoder(&encoder).with_step(&imputer);
        let file = ModelFile::from_json(&file.to_json().unwrap()).unwrap();
        // « pays » est constante : elle n'est pas demandée
        assert_eq!(file.text_columns.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["ville"]);

        let model = file.build().unwrap();
        let record = |ville: &str, surface: &str, etage: &str| {
            HashMap::from([("ville", ville), ("surface", surface), ("etage", etage)].map(|(k, v)| (k.to_string(), v.to_string())))
        };
        for (line, price) in csv.lines().skip(1).zip(&y) {
            let c: Vec<&str> = line.split(',').collect();
            let row = file.row(&record(c[0], c[1], c[3])).unwrap();
            assert_eq!(model.predict(&[row]).unwrap(), [*price], "{line}");
        }
        // catégorie inconnue : comme une case vide
        let same = |r: Vec<f32>| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(same(file.row(&record("Nice", "50", "1")).unwrap()), same(file.row(&record("", "50", "1")).unwrap()));

        let e = file.row(&record("Paris", "grand", "1")).unwrap_err().to_string();
        assert!(e.contains("surface") && e.contains("grand"), "{e}");
        assert!(file.row(&record("Paris", "inf", "1")).is_err());
        for missing in ["ville", "surface"] {
            let mut r = record("Paris", "50", "1");
            r.remove(missing);
            assert!(matches!(file.row(&r), Err(ForgeError::UnknowColumn { name, .. }) if name == missing));
        }
        // sans étape pour la remplir, une case vide est refusée
        let no_fill = ModelFile { prep: vec![], ..file.clone() };
        assert!(no_fill.row(&record("Paris", "50", "")).is_err());
    }

    fn linear_file() -> serde_json::Value {
        let file = ModelFile::new(&MultipleLinearRegression::from_parts(vec![1.5, 2.0], 0.5), names(2)).unwrap();
        serde_json::to_value(file.with_step(SavedStep::Scale { mean: vec![0.0; 2], std: vec![1.0; 2] })).unwrap()
    }

    #[test]
    fn unreadable_files_are_typed_errors() {
        let missing = std::env::temp_dir().join("forge_persist_absent.json");
        assert!(matches!(ModelFile::load(missing), Err(ForgeError::Io(_))));
        let text = linear_file().to_string();
        assert!(ModelFile::from_json(&text).is_ok());
        assert!(matches!(ModelFile::from_json(&text[..text.len() / 2]), Err(ForgeError::Json(_))));

        let with = |path: &str, v: serde_json::Value| {
            let mut file = linear_file();
            *file.pointer_mut(path).unwrap() = v;
            ModelFile::from_json(&file.to_string())
        };
        for (path, v) in [
            ("/model/type", "transformer".into()),
            ("/model/weights", "abc".into()),
            ("/model/bias", serde_json::Value::Null),
            ("/version", "un".into()),
        ] {
            assert!(matches!(with(path, v), Err(ForgeError::Json(_))), "{path}");
        }
        // un ancien export de Forge Lab, ou un projet
        for text in [r#"{"model":"ridge_regression","weights":[1.0]}"#, r#"{"format":"forge-studio/pipeline","version":1}"#, "[]", "3"] {
            assert!(ModelFile::from_json(text).unwrap_err().to_string().contains("not a model file"), "{text}");
        }
        assert!(with("/version", 2.into()).unwrap_err().to_string().contains("version 2"));
        // un champ ajouté par un autre programme ne gêne pas
        let mut extra = linear_file();
        extra["training"] = serde_json::json!({ "epochs": 3 });
        assert!(ModelFile::from_json(&extra.to_string()).is_ok());
    }

    #[test]
    fn inconsistent_files_are_refused_instead_of_predicting_nonsense() {
        let refuse = |path: &str, v: serde_json::Value| {
            let mut file = linear_file();
            *file.pointer_mut(path).unwrap() = v.clone();
            let r = ModelFile::from_json(&file.to_string());
            assert!(matches!(r, Err(ForgeError::InvalidConfig { .. } | ForgeError::DuplicateColumn { .. } | ForgeError::InvalidParameter { .. })), "{path} = {v} : {r:?}");
        };
        refuse("/features", serde_json::json!(["a"]));
        refuse("/features", serde_json::json!(["a", "a"]));
        refuse("/prep/0/mean", serde_json::json!([1.0]));
        refuse("/prep/0/std", serde_json::json!([1.0, 0.0]));
        refuse("/model/weights", serde_json::json!([1e300, 1.0]));
        let knn = |k: usize, x: &[[f32; 2]], y: &[f32]| serde_json::json!({ "type": "k_nearest_neighbors", "k": k, "x": x, "y": y });
        refuse("/model", knn(0, &[[1.0, 2.0]], &[1.0]));
        refuse("/model", knn(2, &[[1.0, 2.0]], &[1.0]));
        refuse("/model", knn(1, &[[1.0, 2.0]], &[]));
        refuse("/model", knn(1, &[[1.0, 2.0]], &[3.0]));
        let tree = |value: f32, feature: usize, left: usize, right: usize| {
            let leaf = serde_json::json!({ "value": 1.0, "n_samples": 1 });
            let split = serde_json::json!({ "feature": feature, "threshold": 0.5, "left": left, "right": right });
            serde_json::json!({ "type": "decision_tree", "task": "classification", "n_features": 2,
                "nodes": [{ "value": value, "n_samples": 2, "split": split }, leaf, leaf] })
        };
        let mut good = linear_file();
        good["model"] = tree(0.5, 1, 1, 2);
        assert!(ModelFile::from_json(&good.to_string()).is_ok());
        refuse("/model", tree(0.5, 2, 1, 2));
        refuse("/model", tree(0.5, 1, 0, 2)); // boucle
        refuse("/model", tree(0.5, 1, 1, 3));
        refuse("/model", tree(1.5, 1, 1, 2));
        refuse("/model/weights", serde_json::json!([]));
    }

    #[test]
    fn what_cannot_be_saved_says_so() {
        assert!(matches!(ModelFile::new(&MultipleLinearRegression::new(0.1, 5), vec![]), Err(ForgeError::NotFitted)));
        assert!(matches!(ModelFile::new(&LogisticRegression::new(0.1, 5), vec![]), Err(ForgeError::NotFitted)));
        assert!(matches!(ModelFile::new(&KNearestNeighbors::new(1), vec![]), Err(ForgeError::NotFitted)));
        assert!(matches!(ModelFile::new(&DecisionTree::new(Task::Regression), vec![]), Err(ForgeError::NotFitted)));
        // le JSON n'a pas de NaN : il deviendrait `null`, illisible ensuite
        assert!(ModelFile::new(&MultipleLinearRegression::from_parts(vec![f32::NAN], 0.0), names(1)).is_err());
        let wrapped = Prepared::new(&[], Box::new(LinearRegression::new()));
        assert!(matches!(ModelFile::new(&wrapped, names(1)), Err(ForgeError::InvalidConfig { .. })));

        // relu, un modèle ne se réentraîne pas en silence
        let file = ModelFile::new(&LinearRegression::from_parts(2.0, 1.0), names(1)).unwrap();
        let mut m = file.build().unwrap();
        assert!(m.fit(&[vec![1.0]], &[1.0]).is_err());
        assert_eq!(m.predict(&[vec![3.0]]).unwrap(), [7.0]);
    }
}
