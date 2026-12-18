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
//! Un modèle à plus de deux classes, ou une cible texte (`class_names`), donne un fichier de
//! version 2, et un regroupement k-means un fichier de version 3 : un programme plus ancien
//! les refuse. Les autres restent en version 1.
//!
//! Les champs inconnus sont ignorés à la lecture : un programme peut y ajouter les siens.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use serde::{Deserialize, Serialize};

use crate::{
    classification::{knn::KNearestNeighbors, regression_logistic::LogisticRegression},
    cluster::{Clusterer, kmeans::KMeans},
    error::error::ForgeError,
    linear::{multiple_linear::MultipleLinearRegression, simple_linear::LinearRegression},
    metrics::classification::{
        confusion_matrix::check_binary_labels,
        labels::{argmax, distinct_classes, is_binary, model_classes, rounded_labels},
    },
    model::model::{Model, Task},
    preprocessing::{imputer::Imputer, label::{check_names, class_name}, one_hot::OneHotEncoder, scaler::StandardScaler},
    tree::decision_tree::{DecisionTree, Node},
};

pub const FORMAT: &str = "forge/model";
/// Version la plus récente que ce programme sait lire (voir `ModelFile::needed_version`).
pub const VERSION: u32 = 3;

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
    /// Régression logistique à d'autres classes que 0 et 1 : un jeu de poids et un biais par classe.
    SoftmaxRegression { classes: Vec<f32>, weights: Vec<Vec<f32>>, biases: Vec<f32> },
    KNearestNeighbors { k: usize, x: Vec<Vec<f32>>, y: Vec<f32> },
    /// `nodes` : la racine en premier, les enfants toujours après leur parent.
    /// `classes` : vide pour une régression ou un oui / non.
    DecisionTree {
        task: Task,
        n_features: usize,
        nodes: Vec<Node>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        classes: Vec<f32>,
    },
}

impl SavedModel {
    /// Nombre de colonnes attendues.
    pub fn n_features(&self) -> usize {
        match self {
            SavedModel::SimpleLinearRegression { .. } => 1,
            SavedModel::MultipleLinearRegression { weights, .. } | SavedModel::LogisticRegression { weights, .. } => weights.len(),
            SavedModel::SoftmaxRegression { weights, .. } => weights.first().map_or(0, Vec::len),
            SavedModel::KNearestNeighbors { x, .. } => x.first().map_or(0, Vec::len),
            SavedModel::DecisionTree { n_features, .. } => *n_features,
        }
    }

    /// D'autres classes que 0 et 1 ?
    fn is_multiclass(&self) -> bool {
        match self {
            SavedModel::SoftmaxRegression { .. } => true,
            SavedModel::KNearestNeighbors { y, .. } => check_binary_labels(CONTEXT, y).is_err(),
            SavedModel::DecisionTree { classes, .. } => !classes.is_empty(),
            _ => false,
        }
    }

    /// Les classes du modèle une fois reconstruit ; `None` pour une régression.
    fn classes(&self) -> Option<Vec<f32>> {
        match self {
            SavedModel::SimpleLinearRegression { .. } | SavedModel::MultipleLinearRegression { .. } => None,
            SavedModel::DecisionTree { task: Task::Regression, .. } => None,
            SavedModel::LogisticRegression { .. } => Some(vec![0.0, 1.0]),
            SavedModel::SoftmaxRegression { classes, .. } => Some(classes.clone()),
            SavedModel::KNearestNeighbors { y, .. } => Some(model_classes(&rounded_labels(y))),
            SavedModel::DecisionTree { classes, .. } if classes.is_empty() => Some(vec![0.0, 1.0]),
            SavedModel::DecisionTree { classes, .. } => Some(classes.clone()),
        }
    }

    /// Un fichier modifié à la main ne doit ni paniquer, ni boucler, ni prédire NaN.
    fn check(&self) -> Result<(), ForgeError> {
        let finite = |what: &str, values: &[f32]| match values.iter().all(|v| v.is_finite()) {
            true => Ok(()),
            false => Err(invalid(format!("the model has a non-finite {what}"))),
        };
        // la liste d'un modèle à d'autres classes que 0 et 1
        let check_classes = |classes: &[f32]| {
            if distinct_classes(CONTEXT, classes)? != classes || is_binary(classes) {
                return Err(invalid("the classes must be distinct, sorted, and not only 0 and 1"));
            }
            Ok(())
        };
        match self {
            SavedModel::SimpleLinearRegression { slope, intercept } => finite("coefficient", &[*slope, *intercept]),
            SavedModel::MultipleLinearRegression { weights, bias } | SavedModel::LogisticRegression { weights, bias } => {
                finite("weight", weights)?;
                finite("bias", &[*bias])
            }
            SavedModel::SoftmaxRegression { classes, weights, biases } => {
                check_classes(classes)?;
                let width = self.n_features();
                if weights.len() != classes.len() || biases.len() != classes.len() || weights.iter().any(|w| w.len() != width) {
                    return Err(invalid(format!("the weights don't match the {} classes", classes.len())));
                }
                weights.iter().try_for_each(|w| finite("weight", w))?;
                finite("bias", biases)
            }
            SavedModel::KNearestNeighbors { k, x, y } => {
                let width = self.n_features();
                if x.len() != y.len() || x.iter().any(|row| row.len() != width) {
                    return Err(invalid("the stored rows don't have the same size"));
                }
                if *k == 0 || *k > x.len() {
                    return Err(invalid(format!("k = {k} with {} stored rows", x.len())));
                }
                if self.is_multiclass() {
                    distinct_classes(CONTEXT, y)?;
                }
                x.iter().try_for_each(|row| finite("stored value", row))
            }
            SavedModel::DecisionTree { task, n_features, nodes, classes } => {
                if !classes.is_empty() {
                    check_classes(classes)?;
                    if *task == Task::Regression {
                        return Err(invalid("a regression tree has no classes"));
                    }
                }
                if nodes.is_empty() {
                    return Err(invalid("the tree is empty"));
                }
                for (i, node) in nodes.iter().enumerate() {
                    finite("tree value", &[node.value])?;
                    if node.shares.len() != classes.len() {
                        return Err(invalid(format!("tree node {i} needs one share for each of the {} classes", classes.len())));
                    }
                    if !classes.is_empty() {
                        let sum: f32 = node.shares.iter().sum();
                        if node.shares.iter().any(|s| !(0.0..=1.0).contains(s)) || (sum - 1.0).abs() > 1e-3 {
                            return Err(invalid(format!("tree node {i} : the class shares don't add up to 1")));
                        }
                        if node.value != classes[argmax(&node.shares)] {
                            return Err(invalid(format!("tree node {i} : {} is not its most frequent class", node.value)));
                        }
                    } else if *task == Task::Classification && !(0.0..=1.0).contains(&node.value) {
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
            SavedModel::SoftmaxRegression { classes, weights, biases } => {
                Box::new(LogisticRegression::from_class_parts(classes, weights, biases))
            }
            SavedModel::KNearestNeighbors { k, x, y } => Box::new(KNearestNeighbors::from_parts(k, x, y)),
            SavedModel::DecisionTree { task, n_features, nodes, classes } => {
                Box::new(DecisionTree::from_parts(task, n_features, nodes, classes))
            }
        }
    }
}

/// Ce qu'un modèle de regroupement a appris (voir `Clusterer`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SavedClusterer {
    /// K-means : un centre par groupe ; une ligne va au plus proche.
    KMeans { centers: Vec<Vec<f32>> },
}

impl SavedClusterer {
    // les valeurs de `type` de ces modèles dans le fichier
    const TYPES: [&str; 1] = ["k_means"];

    /// Nombre de colonnes attendues.
    pub fn n_features(&self) -> usize {
        match self {
            SavedClusterer::KMeans { centers } => centers.first().map_or(0, Vec::len),
        }
    }

    fn check(&self) -> Result<(), ForgeError> {
        match self {
            SavedClusterer::KMeans { centers } => {
                let width = self.n_features();
                if centers.is_empty() || width == 0 || centers.iter().any(|c| c.len() != width) {
                    return Err(invalid("k-means needs at least one centre, all with the same number of columns"));
                }
                if centers.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(invalid("the model has a non-finite centre value"));
                }
                Ok(())
            }
        }
    }

    fn build(&self) -> Box<dyn Clusterer + Send + Sync> {
        match self.clone() {
            SavedClusterer::KMeans { centers } => Box::new(KMeans::from_centers(centers)),
        }
    }
}

/// Ce que tient un fichier : un modèle qui prédit une cible, ou un regroupement. Dans le
/// JSON, rien ne les sépare : c'est le `type` du modèle qui le dit.
#[derive(Debug, Clone, PartialEq)]
pub enum SavedEstimator {
    Model(SavedModel),
    Clusterer(SavedClusterer),
}

impl SavedEstimator {
    pub fn n_features(&self) -> usize {
        match self {
            SavedEstimator::Model(m) => m.n_features(),
            SavedEstimator::Clusterer(c) => c.n_features(),
        }
    }

    fn check(&self) -> Result<(), ForgeError> {
        match self {
            SavedEstimator::Model(m) => m.check(),
            SavedEstimator::Clusterer(c) => c.check(),
        }
    }
}

impl Serialize for SavedEstimator {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            SavedEstimator::Model(m) => m.serialize(s),
            SavedEstimator::Clusterer(c) => c.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for SavedEstimator {
    // d'après `type`, pour garder les messages d'erreur précis de chaque enum
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(d)?;
        let clusterer = value.get("type").and_then(|t| t.as_str()).is_some_and(|t| SavedClusterer::TYPES.contains(&t));
        let parsed = if clusterer {
            SavedClusterer::deserialize(value).map(SavedEstimator::Clusterer)
        } else {
            SavedModel::deserialize(value).map(SavedEstimator::Model)
        };
        parsed.map_err(serde::de::Error::custom)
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
    /// Cible texte : la classe `i` s'appelle `class_names[i]`. Vide pour une cible numérique.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub class_names: Vec<String>,
    /// Colonnes attendues par le modèle, dans l'ordre.
    pub features: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub text_columns: Vec<SavedTextColumn>,
    /// Étapes à appliquer aux colonnes, dans l'ordre.
    #[serde(default)]
    pub prep: Vec<SavedStep>,
    pub model: SavedEstimator,
}

impl ModelFile {
    /// `features` : le nom de chaque colonne reçue par le modèle, dans l'ordre.
    pub fn new(model: &dyn Model, features: Vec<String>) -> Result<Self, ForgeError> {
        Self::from_saved(SavedEstimator::Model(model.to_saved()?), features)
    }

    /// Comme `new`, pour un modèle de regroupement (k-means : fichier de version 3).
    pub fn new_clusterer(model: &dyn Clusterer, features: Vec<String>) -> Result<Self, ForgeError> {
        Self::from_saved(SavedEstimator::Clusterer(model.to_saved()?), features)
    }

    fn from_saved(model: SavedEstimator, features: Vec<String>) -> Result<Self, ForgeError> {
        let mut file = ModelFile {
            format: FORMAT.into(),
            version: 1,
            target: None,
            class_names: Vec::new(),
            features,
            text_columns: Vec::new(),
            prep: Vec::new(),
            model,
        };
        file.version = file.needed_version();
        file.check()?;
        Ok(file)
    }

    /// La plus petite version qui sait décrire ce modèle : un programme plus ancien doit
    /// continuer à lire ce qu'il comprend, et refuser le reste.
    fn needed_version(&self) -> u32 {
        match &self.model {
            SavedEstimator::Clusterer(_) => 3,
            SavedEstimator::Model(m) if m.is_multiclass() || !self.class_names.is_empty() => 2,
            SavedEstimator::Model(_) => 1,
        }
    }

    pub fn with_target(mut self, target: impl Into<String>) -> Self {
        self.target = Some(target.into());
        self
    }

    /// Cible texte : les noms des classes (`LabelEncoder::names`). Sans effet si vide.
    pub fn with_class_names(mut self, names: &[String]) -> Self {
        self.class_names = names.to_vec();
        self.version = self.needed_version();
        self
    }

    /// Le nom d'une classe prédite, pour une cible texte.
    pub fn class_name(&self, class: f32) -> Option<&str> {
        class_name(&self.class_names, class)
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
        // 0 : jamais écrit par Forge, mais toujours lu comme un fichier de version 1
        if self.version.max(1) < self.needed_version() {
            return Err(invalid(format!(
                "version {} can't hold this model (more than two classes and class names need version 2, k-means version 3)",
                self.version
            )));
        }
        self.check_class_names()?;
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

    fn check_class_names(&self) -> Result<(), ForgeError> {
        let names = &self.class_names;
        if names.is_empty() {
            return Ok(());
        }
        let classes = match &self.model {
            SavedEstimator::Clusterer(_) => return Err(invalid("class names on a k-means model : a clustering model has no classes")),
            SavedEstimator::Model(m) => m.classes().ok_or_else(|| invalid("class names on a regression model"))?,
        };
        check_names(CONTEXT, names)?;
        match classes.iter().find(|c| class_name(names, **c).is_none()) {
            Some(c) => Err(invalid(format!("class {c} has no name"))),
            None => Ok(()),
        }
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
    ///
    /// Un fichier de regroupement est refusé (`InvalidConfig`) : voir `build_clusterer`, ou
    /// `build_estimator` pour accepter les deux.
    pub fn build(&self) -> Result<LoadedModel, ForgeError> {
        match self.build_estimator()? {
            LoadedEstimator::Model(m) => Ok(m),
            LoadedEstimator::Clusterer(c) => Err(invalid(format!(
                "this file holds a clustering model ({}), which predicts no target : load it with build_clusterer",
                c.name()
            ))),
        }
    }

    /// Le modèle de regroupement d'un fichier, qui applique lui-même la préparation. Un
    /// modèle qui prédit une cible est refusé (`InvalidConfig`) : voir `build`.
    pub fn build_clusterer(&self) -> Result<LoadedClusterer, ForgeError> {
        match self.build_estimator()? {
            LoadedEstimator::Clusterer(c) => Ok(c),
            LoadedEstimator::Model(m) => Err(invalid(format!(
                "this file holds {}, which predicts a target : load it with build",
                m.name()
            ))),
        }
    }

    /// Le modèle du fichier, quel qu'il soit.
    pub fn build_estimator(&self) -> Result<LoadedEstimator, ForgeError> {
        self.check()?;
        let prep = self.prep.clone();
        Ok(match &self.model {
            SavedEstimator::Model(m) => LoadedEstimator::Model(LoadedModel { prep, model: m.build() }),
            SavedEstimator::Clusterer(c) => LoadedEstimator::Clusterer(LoadedClusterer { prep, model: c.build() }),
        })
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

/// Le modèle d'un fichier : il prédit une cible, ou range les lignes en groupes.
pub enum LoadedEstimator {
    Model(LoadedModel),
    Clusterer(LoadedClusterer),
}

/// Un modèle de regroupement relu : préparation déjà apprise, puis modèle. Il ne change
/// plus, et peut répondre depuis plusieurs threads à la fois. `centers` sont ceux du
/// modèle, donc après la préparation (normalisés, par exemple).
pub struct LoadedClusterer {
    prep: Vec<SavedStep>,
    model: Box<dyn Clusterer + Send + Sync>,
}

impl Clusterer for LoadedClusterer {
    fn fit(&mut self, _x: &[Vec<f32>]) -> Result<(), ForgeError> {
        Err(ForgeError::InvalidConfig {
            context: "LoadedClusterer::fit",
            reason: "a loaded model only predicts : its training settings are not in the file".into(),
        })
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<usize>, ForgeError> {
        self.model.predict(&transform(&self.prep, x)?)
    }

    fn transform(&self, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        self.model.transform(&transform(&self.prep, x)?)
    }

    // une seule préparation pour les groupes et les distances
    fn assign(&self, x: &[Vec<f32>]) -> Result<(Vec<usize>, Vec<Vec<f32>>), ForgeError> {
        self.model.assign(&transform(&self.prep, x)?)
    }

    fn centers(&self) -> &[Vec<f32>] {
        self.model.centers()
    }

    fn name(&self) -> &'static str {
        self.model.name()
    }

    fn to_saved(&self) -> Result<SavedClusterer, ForgeError> {
        self.model.to_saved()
    }
}

// Les étapes de préparation, dans l'ordre
fn transform(prep: &[SavedStep], x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
    prep.iter().try_fold(x.to_vec(), |x, step| step.transform(&x))
}

/// Un modèle relu : préparation déjà apprise, puis modèle. Il ne change plus, et peut
/// donc répondre depuis plusieurs threads à la fois.
pub struct LoadedModel {
    prep: Vec<SavedStep>,
    model: Box<dyn Model + Send + Sync>,
}

impl LoadedModel {
    fn transform(&self, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        transform(&self.prep, x)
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

    fn classes(&self) -> &[f32] {
        self.model.classes()
    }

    fn predict_class_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<Vec<f32>>>, ForgeError> {
        self.model.predict_class_proba(&self.transform(x)?)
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
    use crate::cluster::{Clusterer, kmeans::KMeans};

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
        round_trip(models, 1, data);
    }

    #[test]
    fn several_classes_survive_a_round_trip_in_a_version_2_file() {
        let models: Vec<(&str, Box<dyn Model>, usize)> = vec![
            ("softmax_regression", Box::new(LogisticRegression::new(0.2, 200)), 3),
            ("k_nearest_neighbors", Box::new(KNearestNeighbors::new(4)), 3),
            ("decision_tree", Box::new(DecisionTree::new(Task::Classification).with_max_depth(4)), 3),
        ];
        round_trip(models, 2, |n_cols| {
            let (x, value, _) = data(n_cols);
            let class = value.iter().map(|v| if *v < 1.5 { 1.0 } else if *v < 3.5 { 3.0 } else { 7.0 }).collect();
            (x, value, class)
        });
    }

    type Data = (Vec<Vec<f32>>, Vec<f32>, Vec<f32>);

    fn round_trip(models: Vec<(&str, Box<dyn Model>, usize)>, version: u32, data: fn(usize) -> Data) {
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
            let path = std::env::temp_dir().join(format!("forge_persist_v{version}_{i}.json"));
            file.save(&path).unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(text.contains(&format!("\"type\": \"{key}\"")) && text.contains(&format!("\"version\": {version}")), "{text}");
            // un fichier de version 1 ne contient rien de nouveau
            assert!(version == 2 || ["classes", "shares", "class_names"].iter().all(|k| !text.contains(k)), "{text}");

            let back = ModelFile::load(&path).unwrap();
            assert_eq!(back, file, "{key}");
            let loaded = back.build().unwrap();
            assert_eq!((loaded.name(), loaded.task()), (model.name(), model.task()));
            // lignes brutes d'un côté, préparées de l'autre : exactement les mêmes réponses
            assert_eq!(loaded.predict(&raw).unwrap(), model.predict(&x).unwrap(), "{key}");
            assert_eq!(loaded.predict_proba(&raw).unwrap(), model.predict_proba(&x).unwrap(), "{key}");
            assert_eq!(loaded.predict_class_proba(&raw).unwrap(), model.predict_class_proba(&x).unwrap(), "{key}");
            assert_eq!(loaded.classes(), model.classes(), "{key}");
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
            SavedEstimator::Model(SavedModel::MultipleLinearRegression { weights, .. }) => weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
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
        assert!(with("/version", 4.into()).unwrap_err().to_string().contains("version 4"));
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
    fn class_names_are_saved_and_checked() {
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let binary = || ModelFile::new(&LogisticRegression::from_parts(vec![1.0], 0.0), vec!["x".into()]).unwrap();
        // même un oui / non : un programme plus ancien répondrait 0 ou 1 sans dire les noms
        let file = binary().with_class_names(&names(&["non", "oui"]));
        let text = file.to_json().unwrap();
        assert!(text.contains("\"version\": 2"), "{text}");
        let back = ModelFile::from_json(&text).unwrap();
        assert_eq!(back, file);
        assert_eq!((back.class_name(1.0), back.class_name(2.0)), (Some("oui"), None));
        assert!(binary().with_class_names(&[]).to_json().unwrap().contains("\"version\": 1"));

        for bad in [&["non"][..], &["non", "non"], &["non", " "]] {
            assert!(matches!(binary().with_class_names(&names(bad)).to_json(), Err(ForgeError::InvalidConfig { .. })), "{bad:?}");
        }
        let regression = ModelFile::new(&LinearRegression::from_parts(1.0, 0.0), vec!["x".into()]).unwrap();
        assert!(regression.with_class_names(&names(&["a", "b"])).to_json().is_err());
    }

    #[test]
    fn inconsistent_multiclass_files_are_refused() {
        let file = |version: u32, model: serde_json::Value| {
            ModelFile::from_json(&serde_json::json!({ "format": FORMAT, "version": version, "features": ["a"], "model": model }).to_string())
        };
        let softmax = |classes: &[f32], weights: &[&[f32]], biases: &[f32]| {
            serde_json::json!({ "type": "softmax_regression", "classes": classes, "weights": weights, "biases": biases })
        };
        let w: [&[f32]; 3] = [&[1.0], &[2.0], &[3.0]];
        let good = softmax(&[0.0, 1.0, 2.0], &w, &[0.0; 3]);
        assert!(file(2, good.clone()).is_ok());
        assert!(file(1, good).unwrap_err().to_string().contains("version 1"));
        for bad in [
            softmax(&[0.0, 2.0, 1.0], &w, &[0.0; 3]),
            softmax(&[0.0, 2.0, 2.0], &w, &[0.0; 3]),
            softmax(&[0.0, 1.5, 2.0], &w, &[0.0; 3]),
            softmax(&[0.0, 1.0], &w[..2], &[0.0; 2]),
            softmax(&[], &[], &[]),
            softmax(&[0.0, 1.0, 2.0], &w[..2], &[0.0; 3]),
            softmax(&[0.0, 1.0, 2.0], &w, &[0.0; 2]),
            softmax(&[0.0, 1.0, 2.0], &[&[1.0], &[1.0, 2.0], &[1.0]], &[0.0; 3]),
            serde_json::json!({ "type": "k_nearest_neighbors", "k": 1, "x": [[1.0]], "y": [2.5] }),
        ] {
            assert!(file(2, bad.clone()).is_err(), "{bad}");
        }
        let tree = |task: &str, value: f32, shares: &[f32], classes: &[f32]| {
            serde_json::json!({ "type": "decision_tree", "task": task, "n_features": 1, "classes": classes,
                "nodes": [{ "value": value, "n_samples": 4, "shares": shares }] })
        };
        assert!(file(2, tree("classification", 3.0, &[0.25, 0.5, 0.25], &[1.0, 3.0, 4.0])).is_ok());
        for bad in [
            tree("classification", 1.0, &[0.25, 0.5, 0.25], &[1.0, 3.0, 4.0]),
            tree("classification", 3.0, &[0.25, 0.75], &[1.0, 3.0, 4.0]),
            tree("classification", 3.0, &[0.5, 0.75, 0.5], &[1.0, 3.0, 4.0]),
            tree("classification", 3.0, &[-0.5, 1.5, 0.0], &[1.0, 3.0, 4.0]),
            tree("classification", 0.5, &[0.5, 0.5], &[]),
            tree("regression", 3.0, &[0.25, 0.5, 0.25], &[1.0, 3.0, 4.0]),
        ] {
            assert!(file(2, bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_version_1_file_loads_and_is_written_back_unchanged() {
        // écrit tel quel par un programme d'avant les classes multiples
        let head = "{\n  \"format\": \"forge/model\",\n  \"version\": 1,\n  \"features\": [\n    \"a\"\n  ],\n  \"prep\": [],\n  \"model\": ";
        let knn = "{\n    \"type\": \"k_nearest_neighbors\",\n    \"k\": 1,\n    \"x\": [\n      [\n        0.0\n      ],\n      [\n        4.0\n      ]\n    ],\n    \"y\": [\n      0.0,\n      1.0\n    ]\n  }\n}";
        let tree = "{\n    \"type\": \"decision_tree\",\n    \"task\": \"classification\",\n    \"n_features\": 1,\n    \"nodes\": [\n      {\n        \"value\": 0.75,\n        \"n_samples\": 4\n      }\n    ]\n  }\n}";
        for (model, ones) in [(knn, [0.0, 1.0]), (tree, [0.75, 0.75])] {
            let text = format!("{head}{model}");
            let file = ModelFile::from_json(&text).unwrap();
            assert_eq!(file.to_json().unwrap(), text);
            let m = file.build().unwrap();
            let x = [vec![1.0], vec![3.0]];
            assert_eq!(m.predict_proba(&x).unwrap().unwrap(), ones);
            assert_eq!(m.predict_class_proba(&x).unwrap().unwrap(), ones.map(|p| [1.0 - p, p]));
            assert_eq!(m.classes(), [0.0, 1.0]);
        }
    }

    #[test]
    fn a_version_0_file_is_read_like_version_1() {
        let knn = r#"{"type":"k_nearest_neighbors","k":1,"x":[[0.0],[4.0]],"y":[-0.0004,1.0]}"#;
        let file = |version: u32, model: &str| {
            ModelFile::from_json(&format!(r#"{{"format":"forge/model","version":{version},"features":["a"],"model":{model}}}"#))
        };
        let m = file(0, knn).unwrap().build().unwrap();
        let p = m.predict(&[vec![1.0], vec![3.0]]).unwrap();
        assert_eq!(p, [0.0, 1.0]);
        // la classe du fichier, -0.0004, devient 0 et non -0
        assert!(p[0].is_sign_positive());
        // trois classes demandent toujours la version 2
        assert!(file(0, &knn.replace("1.0]}", "2.0]}")).is_err());
    }

    #[test]
    fn saved_classes_are_those_of_the_rebuilt_model() {
        let x: Vec<Vec<f32>> = (0..12).map(|i| vec![i as f32]).collect();
        for labels in [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [10.0, -3.0, 7.0]] {
            let y: Vec<f32> = (0..12).map(|i| labels[i / 4]).collect();
            let models: [Box<dyn Model>; 5] = [
                Box::new(LogisticRegression::new(0.1, 5)),
                Box::new(KNearestNeighbors::new(3)),
                Box::new(DecisionTree::new(Task::Classification)),
                Box::new(DecisionTree::new(Task::Regression)),
                Box::new(MultipleLinearRegression::new(0.001, 5)),
            ];
            for mut m in models {
                m.fit(&x, &y).unwrap();
                let saved = m.to_saved().unwrap();
                let built = saved.build();
                let expected = (built.task() == Task::Classification).then(|| built.classes().to_vec());
                assert_eq!(saved.classes(), expected, "{} {labels:?}", m.name());
            }
        }
        // étiquettes d'un fichier modifié à la main : arrondies comme à la lecture
        let saved = SavedModel::KNearestNeighbors { k: 1, x: vec![vec![0.0]; 2], y: vec![-0.0004, 0.4] };
        assert_eq!(saved.classes().unwrap(), saved.build().classes());
    }

    #[test]
    fn class_names_must_cover_every_class_of_the_model() {
        let file = |classes: [f32; 3], names: &[&str]| {
            let m = LogisticRegression::from_class_parts(classes.to_vec(), vec![vec![1.0]; 3], vec![0.0; 3]);
            let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
            ModelFile::new(&m, vec!["x".into()]).unwrap().with_class_names(&names).to_json()
        };
        // « c » jamais vu à l'entraînement : il garde son numéro
        assert!(file([0.0, 1.0, 3.0], &["a", "b", "c", "d"]).is_ok());
        for (classes, names) in [([0.0, 1.0, 2.0], &["a", "b"][..]), ([0.0, 1.0, 7.0], &["a", "b", "c"]), ([-1.0, 0.0, 1.0], &["a", "b", "c"])] {
            assert!(matches!(file(classes, names), Err(ForgeError::InvalidConfig { .. })), "{classes:?} {names:?}");
        }
    }

    #[test]
    fn scattered_and_negative_labels_survive_a_round_trip() {
        let x: Vec<Vec<f32>> = (0..30).map(|i| vec![i as f32 / 10.0]).collect();
        let y: Vec<f32> = (0..30).map(|i| [10.0, -3.0, 7.0][i / 10]).collect();
        let models: [Box<dyn Model>; 3] =
            [Box::new(LogisticRegression::new(0.5, 3_000)), Box::new(KNearestNeighbors::new(3)), Box::new(DecisionTree::new(Task::Classification))];
        for mut m in models {
            m.fit(&x, &y).unwrap();
            let back = ModelFile::from_json(&ModelFile::new(&*m, names(1)).unwrap().to_json().unwrap()).unwrap().build().unwrap();
            assert_eq!(back.classes(), [-3.0, 7.0, 10.0], "{}", m.name());
            let ends = [vec![0.2], vec![1.45], vec![2.8]];
            assert_eq!(back.predict(&ends).unwrap(), [10.0, -3.0, 7.0], "{}", m.name());
            // la colonne la plus probable est celle de la classe prédite
            let p = back.predict_class_proba(&ends).unwrap().unwrap();
            assert_eq!(p.iter().map(|p| argmax(p)).collect::<Vec<_>>(), [2, 0, 1], "{p:?}");
            assert!(back.predict_proba(&ends).unwrap().is_none());
        }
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


    #[test]
    fn kmeans_behind_a_scaler_round_trips_with_its_distances() {
        use crate::preprocessing::scaler::StandardScaler;
        // colonnes d'échelles très différentes : sans la normalisation, b déciderait seul
        let raw: Vec<Vec<f32>> = (0..30).map(|i| vec![(i % 3) as f32 + (i % 5) as f32 * 0.05, ((i * 7) % 11) as f32 * 1000.0]).collect();
        let mut scaler = StandardScaler::new();
        scaler.fit(&raw).unwrap();
        let x = scaler.transform(&raw).unwrap();
        let mut model = KMeans::new(3).with_seed(4);
        model.fit(&x).unwrap();
        let json = ModelFile::new_clusterer(&model, vec!["a".into(), "b".into()]).unwrap().with_step(&scaler).to_json().unwrap();
        let loaded = ModelFile::from_json(&json).unwrap().build_clusterer().unwrap();
        let rows: Vec<Vec<f32>> = vec![vec![0.5, 2500.0], vec![2.2, 9000.0], vec![1.0, 0.0]];
        let scaled = scaler.transform(&rows).unwrap();
        assert_eq!(loaded.predict(&rows).unwrap(), model.predict(&scaled).unwrap());
        let d = loaded.transform(&rows).unwrap();
        assert_eq!(d, model.transform(&scaled).unwrap());
        assert_eq!(loaded.assign(&rows).unwrap(), (loaded.predict(&rows).unwrap(), d.clone()));
        assert_eq!(loaded.centers(), model.centers());
        // le groupe donné est celui du centre le plus proche
        for (p, row) in loaded.predict(&rows).unwrap().iter().zip(&d) {
            let best = row.iter().enumerate().fold((0, f32::INFINITY), |b, (j, v)| if *v < b.1 { (j, *v) } else { b }).0;
            assert_eq!(*p, best);
        }
    }

    #[test]
    fn each_kind_of_file_is_loaded_by_its_own_builder() {
        let x: Vec<Vec<f32>> = (0..6).map(|i| vec![i as f32]).collect();
        let mut kmeans = KMeans::new(2);
        kmeans.fit(&x).unwrap();
        let clusters = ModelFile::new_clusterer(&kmeans, vec!["a".into()]).unwrap();
        let linear = ModelFile::new(&LinearRegression::from_parts(2.0, 1.0), vec!["a".into()]).unwrap();
        assert!(matches!(clusters.build(), Err(ForgeError::InvalidConfig { .. })));
        assert!(matches!(linear.build_clusterer(), Err(ForgeError::InvalidConfig { .. })));
        assert!(matches!(clusters.build_estimator().unwrap(), LoadedEstimator::Clusterer(_)));
        assert!(matches!(linear.build_estimator().unwrap(), LoadedEstimator::Model(_)));
        // relu, il ne se réentraîne pas en silence
        assert!(clusters.build_clusterer().unwrap().fit(&x).is_err());
        // le JSON garde la forme d'avant : `type` k_means et les centres
        let json: serde_json::Value = serde_json::from_str(&clusters.to_json().unwrap()).unwrap();
        assert_eq!(json["model"], serde_json::json!({ "type": "k_means", "centers": kmeans.centers() }));
        // un modèle mal formé garde un message précis
        let mut broken = json.clone();
        broken["model"] = serde_json::json!({ "type": "k_means", "centres": [[1.0]] });
        let err = ModelFile::from_json(&broken.to_string()).unwrap_err().to_string();
        assert!(err.contains("centers"), "{err}");
    }

    #[test]
    fn kmeans_files_are_version_3_and_checked() {
        let x: Vec<Vec<f32>> = (0..12).map(|i| vec![(i / 6) as f32 * 10.0 + (i % 6) as f32 * 0.1, (i % 4) as f32]).collect();
        let mut model = KMeans::new(2).with_seed(3);
        model.fit(&x).unwrap();
        let file = ModelFile::new_clusterer(&model, vec!["a".into(), "b".into()]).unwrap();
        let json = file.to_json().unwrap();
        assert!(json.contains("\"version\": 3") || json.contains("\"version\":3"), "{json}");
        let loaded = ModelFile::from_json(&json).unwrap().build_clusterer().unwrap();
        assert_eq!(loaded.predict(&x).unwrap(), model.predict(&x).unwrap());
        assert_eq!(loaded.transform(&x).unwrap(), model.transform(&x).unwrap());

        let with_centers = |centers: serde_json::Value| {
            let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
            v["model"]["centers"] = centers;
            ModelFile::from_json(&v.to_string())
        };
        for bad in [serde_json::json!([]), serde_json::json!([[1.0, 2.0], [1.0]]), serde_json::json!([[]])] {
            assert!(with_centers(bad.clone()).is_err(), "{bad}");
        }
        // pas de NaN en JSON : un nombre trop grand pour un f32 devient l'infini
        assert!(with_centers(serde_json::json!([[1.0, 1e300], [0.0, 0.0]])).is_err());
    }

    #[test]
    fn class_names_on_a_kmeans_file_say_it_has_no_classes() {
        let x: Vec<Vec<f32>> = (0..6).map(|i| vec![i as f32]).collect();
        let mut model = KMeans::new(2);
        model.fit(&x).unwrap();
        let file = ModelFile::new_clusterer(&model, vec!["a".into()]).unwrap().with_class_names(&["x".into(), "y".into()]);
        let err = file.to_json().unwrap_err().to_string();
        assert!(err.contains("a clustering model has no classes"), "{err}");
    }
}
