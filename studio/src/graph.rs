//! Le graphe visuel de l'atelier : un bloc par bloc du moteur, reliés port à port.
//!
//! Les ports (noms et types) viennent directement de `ml::pipelines::block::BlockKind` :
//! l'atelier montre exactement ce que le moteur exécute.

use iced::{Point, Rectangle, Size};
use ml::model::{model::Task, penalty::Penalty};
use ml::model_selection::{kfold::SplitKind, scoring::Scoring, search_space::SearchSpace};
use ml::pipelines::{block::BlockKind, value::ValueType};
use ml::preprocessing::imputer::ImputerStrategy;
use serde::{Deserialize, Serialize};


pub const NODE_W: f32 = 190.0;
pub const HEADER_H: f32 = 40.0;
pub const ROW_H: f32 = 24.0;
const PORTS_PAD: f32 = 8.0;
const FOOTER_ROW: f32 = 18.0;
const FOOTER_PAD: f32 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Category {
    Data,
    Prep,
    Model,
    Eval,
}

impl Category {
    pub const ALL: [Category; 4] = [Category::Data, Category::Prep, Category::Model, Category::Eval];

    pub fn label(self) -> &'static str {
        match self {
            Category::Data => "Données",
            Category::Prep => "Préparation",
            Category::Model => "Modèle",
            Category::Eval => "Résultat",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockType {
    LoadCsv,
    SelectTarget,
    OneHotEncode,
    Impute,
    TrainTestSplit,
    Normalisation,
    SimpleRegression,
    MultipleRegression,
    RidgeRegression,
    LogisticRegression,
    KNearestNeighbors,
    RegressionTree,
    ClassificationTree,
    GridSearch,
    CrossValidate,
    Evaluate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Port {
    pub name: &'static str,
    pub ty: ValueType,
}

impl BlockType {
    pub const ALL: [BlockType; 16] = [
        BlockType::LoadCsv,
        BlockType::SelectTarget,
        BlockType::OneHotEncode,
        BlockType::Impute,
        BlockType::TrainTestSplit,
        BlockType::Normalisation,
        BlockType::SimpleRegression,
        BlockType::MultipleRegression,
        BlockType::RidgeRegression,
        BlockType::LogisticRegression,
        BlockType::KNearestNeighbors,
        BlockType::RegressionTree,
        BlockType::ClassificationTree,
        BlockType::GridSearch,
        BlockType::CrossValidate,
        BlockType::Evaluate,
    ];

    /// Identifiant stable, écrit dans les fichiers projet (ne pas traduire ni renommer).
    pub fn key(self) -> &'static str {
        match self {
            BlockType::LoadCsv => "load_csv",
            BlockType::SelectTarget => "select_target",
            BlockType::OneHotEncode => "one_hot_encode",
            BlockType::Impute => "impute",
            BlockType::TrainTestSplit => "train_test_split",
            BlockType::Normalisation => "standard_scale",
            BlockType::SimpleRegression => "simple_linear_regression",
            BlockType::MultipleRegression => "multiple_linear_regression",
            BlockType::RidgeRegression => "ridge_regression",
            BlockType::LogisticRegression => "logistic_regression",
            BlockType::KNearestNeighbors => "k_nearest_neighbors",
            BlockType::RegressionTree => "regression_tree",
            BlockType::ClassificationTree => "classification_tree",
            BlockType::GridSearch => "grid_search",
            BlockType::CrossValidate => "cross_validate",
            BlockType::Evaluate => "evaluate",
        }
    }

    pub fn from_key(key: &str) -> Option<BlockType> {
        BlockType::ALL.into_iter().find(|k| k.key() == key)
    }

    pub fn title(self) -> &'static str {
        match self {
            BlockType::LoadCsv => "Charger CSV",
            BlockType::SelectTarget => "Choisir la cible",
            BlockType::OneHotEncode => "Encoder le texte",
            BlockType::Impute => "Compléter les manques",
            BlockType::TrainTestSplit => "Séparer",
            BlockType::Normalisation => "Normaliser",
            BlockType::SimpleRegression => "Régression simple",
            BlockType::MultipleRegression => "Régression multiple",
            BlockType::RidgeRegression => "Régression ridge",
            BlockType::LogisticRegression => "Régression logistique",
            BlockType::KNearestNeighbors => "Plus proches voisins",
            BlockType::RegressionTree => "Arbre numérique",
            BlockType::ClassificationTree => "Arbre de catégories",
            BlockType::GridSearch => "Optimiser les paramètres",
            BlockType::CrossValidate => "Validation croisée",
            BlockType::Evaluate => "Évaluer",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            BlockType::LoadCsv => "Charge votre fichier CSV (séparateur virgule, point-virgule ou tabulation). Le fichier reste sur cet ordinateur.",
            BlockType::SelectTarget => "Désigne la colonne à prédire. Les autres colonnes servent de base à la prédiction.",
            BlockType::OneHotEncode => "Transforme chaque colonne de texte (ville, couleur…) en colonnes à 0 ou 1, une par valeur. À placer juste après « Charger CSV », avant « Choisir la cible ».",
            BlockType::Impute => "Remplit les cases vides du fichier par la moyenne ou la médiane de leur colonne. À placer avant « Normaliser ».",
            BlockType::TrainTestSplit => "Réserve une partie des lignes pour tester le modèle sur des données qu'il n'a jamais vues.",
            BlockType::Normalisation => "Ramène toutes les colonnes à la même échelle pour un apprentissage plus rapide et plus stable.",
            BlockType::SimpleRegression => "Prédit une valeur numérique à partir d'une seule variable, par calcul direct.",
            BlockType::MultipleRegression => "Prédit une valeur numérique à partir de plusieurs variables. À placer après « Normaliser ».",
            BlockType::RidgeRegression => "Comme la régression multiple, mais retient les poids trop grands pour éviter de coller aux données d'apprentissage. À placer après « Normaliser ».",
            BlockType::LogisticRegression => "Prédit une catégorie : oui ou non (colonne à 0 ou 1), un texte (« Paris », « Lyon »…) ou un petit nombre entier. À placer après « Normaliser ».",
            BlockType::KNearestNeighbors => "Prédit une catégorie (oui ou non, un texte, un petit nombre entier) d'après les lignes d'apprentissage les plus ressemblantes. À placer après « Normaliser ».",
            BlockType::RegressionTree => "Prédit une valeur numérique par une suite de questions simples (« surface ≤ 80 ? »). Se lit comme un schéma, et n'a pas besoin de « Normaliser ».",
            BlockType::ClassificationTree => "Prédit une catégorie (oui ou non, un texte, un petit nombre entier) par une suite de questions simples (« panier ≤ 40 ? »). Se lit comme un schéma, et n'a pas besoin de « Normaliser ».",
            BlockType::GridSearch => "Essaie plusieurs réglages d'un modèle et garde le meilleur, choisi par validation croisée sur les lignes d'apprentissage. À placer après « Séparer », sur x_train / y_train : les lignes de vérification restent pour « Évaluer ».",
            BlockType::CrossValidate => "Estime le score d'un modèle sans dépendre d'un seul découpage : les lignes sont partagées en plis, et chaque pli est noté par un modèle entraîné sur les autres. Donne un score moyen et son écart, pas un modèle à évaluer.",
            BlockType::Evaluate => "Mesure la fiabilité du modèle sur les lignes réservées : part expliquée et écart moyen pour une valeur numérique, taux de bonnes réponses pour une catégorie.",
        }
    }

    pub fn category(self) -> Category {
        match self {
            BlockType::LoadCsv | BlockType::SelectTarget => Category::Data,
            BlockType::OneHotEncode | BlockType::Impute | BlockType::TrainTestSplit | BlockType::Normalisation => Category::Prep,
            BlockType::SimpleRegression
            | BlockType::MultipleRegression
            | BlockType::RidgeRegression
            | BlockType::LogisticRegression
            | BlockType::KNearestNeighbors
            | BlockType::RegressionTree
            | BlockType::ClassificationTree
            | BlockType::GridSearch => Category::Model,
            BlockType::CrossValidate | BlockType::Evaluate => Category::Eval,
        }
    }

    pub fn is_model(self) -> bool {
        self.category() == Category::Model
    }

    /// Le bloc entraîne au moins un modèle : « Arrêter » peut le viser.
    pub fn trains(self) -> bool {
        self.is_model() || self == BlockType::CrossValidate
    }

    /// Modèle entraîné par descente de gradient (learning rate, epochs, tolérance).
    pub fn is_iterative(self) -> bool {
        matches!(self, BlockType::MultipleRegression | BlockType::RidgeRegression | BlockType::LogisticRegression)
    }

    /// Modèle de classification : prédit une classe (oui / non, un nom, un numéro).
    /// (« Optimiser les paramètres » et « Validation croisée » dépendent du modèle
    /// choisi : voir `Node::model_kind`.)
    pub fn is_classifier(self) -> bool {
        matches!(self, BlockType::LogisticRegression | BlockType::KNearestNeighbors | BlockType::ClassificationTree)
    }

    /// La tâche du moteur, pour un bloc modèle.
    pub fn task(self) -> Task {
        if self.is_classifier() { Task::Classification } else { Task::Regression }
    }

    /// Arbre de décision : un bloc par tâche, un seul bloc moteur.
    pub fn is_tree(self) -> bool {
        matches!(self, BlockType::RegressionTree | BlockType::ClassificationTree)
    }

    /// Le bloc moteur correspondant, avec des réglages quelconques (pour lire ses ports).
    fn engine_shape(self) -> BlockKind {
        Params::default().engine(self)
    }

    pub fn inputs(self) -> Vec<Port> {
        self.engine_shape().inputs().into_iter().map(|p| Port { name: p.name, ty: p.value_type }).collect()
    }

    pub fn outputs(self) -> Vec<Port> {
        self.engine_shape().outputs().into_iter().map(|p| Port { name: p.name, ty: p.value_type }).collect()
    }
}

/// Valeur de remplacement d'une case vide (bloc « Compléter les manques »).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fill {
    #[default]
    Mean,
    Median,
}

impl Fill {
    pub const ALL: [Fill; 2] = [Fill::Mean, Fill::Median];

    pub fn label(self) -> &'static str {
        match self {
            Fill::Mean => "moyenne",
            Fill::Median => "médiane",
        }
    }

    pub fn engine(self) -> ImputerStrategy {
        match self {
            Fill::Mean => ImputerStrategy::Mean,
            Fill::Median => ImputerStrategy::Median,
        }
    }
}

impl std::fmt::Display for Fill {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let label = self.label();
        let mut chars = label.chars();
        // « Moyenne », « Médiane » dans les listes
        match chars.next() {
            Some(c) => write!(f, "{}{}", c.to_uppercase(), chars.as_str()),
            None => Ok(()),
        }
    }
}

/// Le modèle dont « Optimiser les paramètres » cherche les meilleurs réglages, ou
/// que « Validation croisée » note.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchModel {
    /// Régression multiple avec pénalité (alpha = 0 : régression multiple classique).
    #[default]
    Ridge,
    Logistic,
    Knn,
    RegressionTree,
    ClassificationTree,
}

impl SearchModel {
    pub const ALL: [SearchModel; 5] =
        [SearchModel::Ridge, SearchModel::Logistic, SearchModel::Knn, SearchModel::RegressionTree, SearchModel::ClassificationTree];

    /// Le bloc modèle équivalent (titre, type de prédiction, vues du résultat).
    pub fn kind(self) -> BlockType {
        match self {
            SearchModel::Ridge => BlockType::RidgeRegression,
            SearchModel::Logistic => BlockType::LogisticRegression,
            SearchModel::Knn => BlockType::KNearestNeighbors,
            SearchModel::RegressionTree => BlockType::RegressionTree,
            SearchModel::ClassificationTree => BlockType::ClassificationTree,
        }
    }

    /// Nom court pour le pied de bloc.
    pub fn short(self) -> &'static str {
        match self {
            SearchModel::Ridge => "ridge",
            SearchModel::Logistic => "logistique",
            SearchModel::Knn => "voisins",
            SearchModel::RegressionTree | SearchModel::ClassificationTree => "arbre",
        }
    }

    pub fn is_tree(self) -> bool {
        self.kind().is_tree()
    }

    pub fn is_classifier(self) -> bool {
        self.kind().is_classifier()
    }
}

impl std::fmt::Display for SearchModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.kind().title())
    }
}

/// La mesure qui départage les réglages essayés. `Auto` : R² pour une valeur
/// numérique, part de bonnes réponses pour une catégorie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreChoice {
    #[default]
    Auto,
    Mae,
    Rmse,
    Mse,
    Precision,
    Recall,
    F1,
}

impl ScoreChoice {
    /// Les mesures possibles pour ce type de prédiction, `Auto` en premier.
    pub fn for_task(classifier: bool) -> Vec<ScoreChoice> {
        if classifier {
            vec![ScoreChoice::Auto, ScoreChoice::Precision, ScoreChoice::Recall, ScoreChoice::F1]
        } else {
            vec![ScoreChoice::Auto, ScoreChoice::Mae, ScoreChoice::Rmse, ScoreChoice::Mse]
        }
    }

    pub fn fits(self, classifier: bool) -> bool {
        ScoreChoice::for_task(classifier).contains(&self)
    }

    /// La métrique du moteur (`None` : celle par défaut de la tâche).
    pub fn engine(self) -> Option<Scoring> {
        match self {
            ScoreChoice::Auto => None,
            ScoreChoice::Mae => Some(Scoring::Mae),
            ScoreChoice::Rmse => Some(Scoring::Rmse),
            ScoreChoice::Mse => Some(Scoring::Mse),
            ScoreChoice::Precision => Some(Scoring::Precision),
            ScoreChoice::Recall => Some(Scoring::Recall),
            ScoreChoice::F1 => Some(Scoring::F1),
        }
    }

    pub fn label(self, classifier: bool) -> &'static str {
        match self {
            ScoreChoice::Auto if classifier => "Automatique (bonnes réponses)",
            ScoreChoice::Auto => "Automatique (part expliquée R²)",
            ScoreChoice::Mae => "Écart moyen (MAE)",
            ScoreChoice::Rmse => "Écart quadratique (RMSE)",
            ScoreChoice::Mse => "Erreur quadratique (MSE)",
            ScoreChoice::Precision => "Précision",
            ScoreChoice::Recall => "Rappel",
            ScoreChoice::F1 => "F1",
        }
    }

    /// Nom court pour le pied de bloc.
    pub fn short(self) -> &'static str {
        match self {
            ScoreChoice::Auto => "auto",
            ScoreChoice::Mae => "MAE",
            ScoreChoice::Rmse => "RMSE",
            ScoreChoice::Mse => "MSE",
            ScoreChoice::Precision => "précision",
            ScoreChoice::Recall => "rappel",
            ScoreChoice::F1 => "F1",
        }
    }
}

/// Une mesure avec son libellé selon le type de prédiction (liste déroulante).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScoreOption {
    pub choice: ScoreChoice,
    pub classifier: bool,
}

impl std::fmt::Display for ScoreOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.choice.label(self.classifier))
    }
}

/// Comment les lignes sont réparties entre les plis de validation croisée.
/// `Auto` : stratifié pour une catégorie, k-fold pour une valeur numérique.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitChoice {
    #[default]
    Auto,
    KFold,
    Stratified,
}

impl SplitChoice {
    /// Les découpages possibles pour ce type de prédiction, `Auto` en premier.
    /// Une valeur numérique n'a pas de classes : pas de découpage stratifié.
    pub fn for_task(classifier: bool) -> Vec<SplitChoice> {
        if classifier {
            vec![SplitChoice::Auto, SplitChoice::KFold, SplitChoice::Stratified]
        } else {
            vec![SplitChoice::Auto, SplitChoice::KFold]
        }
    }

    pub fn fits(self, classifier: bool) -> bool {
        SplitChoice::for_task(classifier).contains(&self)
    }

    pub fn engine(self) -> SplitKind {
        match self {
            SplitChoice::Auto => SplitKind::Auto,
            SplitChoice::KFold => SplitKind::KFold,
            SplitChoice::Stratified => SplitKind::Stratified,
        }
    }

    pub fn label(self, classifier: bool) -> &'static str {
        match self {
            SplitChoice::Auto if classifier => "Automatique (stratifié)",
            SplitChoice::Auto => "Automatique (K-fold)",
            SplitChoice::KFold => "K-fold",
            SplitChoice::Stratified => "Stratifié",
        }
    }

    /// Nom court pour le pied de bloc.
    pub fn short(self) -> &'static str {
        match self {
            SplitChoice::Auto => "auto",
            SplitChoice::KFold => "k-fold",
            SplitChoice::Stratified => "stratifié",
        }
    }

    /// Ce que fait le découpage, en une phrase.
    pub fn sentence(self, classifier: bool) -> &'static str {
        match self {
            SplitChoice::Auto if classifier => {
                "Choisit « Stratifié » pour ce modèle : chaque pli garde à peu près la même proportion de chaque réponse que l'ensemble."
            }
            SplitChoice::Auto => "Choisit « K-fold » pour ce modèle : les lignes sont mélangées, puis partagées en plis de même taille.",
            SplitChoice::KFold if classifier => {
                "Les lignes sont mélangées, puis partagées en plis de même taille sans regarder la réponse : une réponse peut être plus fréquente dans un pli que dans un autre."
            }
            SplitChoice::KFold => "Les lignes sont mélangées, puis partagées en plis de même taille.",
            SplitChoice::Stratified => {
                "Chaque pli garde à peu près la même proportion de chaque réponse que l'ensemble : à préférer quand une réponse est rare."
            }
        }
    }
}

/// Un découpage avec son libellé selon le type de prédiction (liste déroulante).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitOption {
    pub choice: SplitChoice,
    pub classifier: bool,
}

impl std::fmt::Display for SplitOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.choice.label(self.classifier))
    }
}

/// Jeu de valeurs tout prêt pour « Optimiser les paramètres ».
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Quick,
    Standard,
    Wide,
}

impl Preset {
    pub const ALL: [Preset; 3] = [Preset::Quick, Preset::Standard, Preset::Wide];

    pub fn label(self) -> &'static str {
        match self {
            Preset::Quick => "Rapide",
            Preset::Standard => "Standard",
            Preset::Wide => "Étendu",
        }
    }

    /// Valeurs à essayer : (vitesses, passes, pénalités, voisins). Seules celles
    /// du modèle servent ; les autres sont des valeurs neutres.
    pub fn values(self, model: SearchModel) -> (Vec<f32>, Vec<usize>, Vec<f32>, Vec<usize>) {
        let k_std = vec![1, 3, 5, 7, 9, 11];
        match (model, self) {
            (SearchModel::Ridge, Preset::Quick) => (vec![0.01, 0.05], vec![500], vec![0.0, 1.0], k_std),
            (SearchModel::Ridge, Preset::Standard) => (vec![0.005, 0.01, 0.05], vec![1_000], vec![0.0, 0.1, 1.0], k_std),
            (SearchModel::Ridge, Preset::Wide) => {
                (vec![0.001, 0.005, 0.01, 0.05], vec![1_000, 3_000], vec![0.0, 0.01, 0.1, 1.0, 10.0], k_std)
            }
            (SearchModel::Logistic, Preset::Quick) => (vec![0.1, 0.5], vec![500], vec![0.0], k_std),
            (SearchModel::Logistic, Preset::Standard) => (vec![0.05, 0.1, 0.5], vec![500, 1_000], vec![0.0], k_std),
            (SearchModel::Logistic, Preset::Wide) => (vec![0.01, 0.05, 0.1, 0.5, 1.0], vec![500, 1_000, 3_000], vec![0.0], k_std),
            (SearchModel::Knn, Preset::Quick) => (vec![0.01], vec![1_000], vec![0.0], vec![1, 5, 9]),
            (SearchModel::Knn, Preset::Standard) => (vec![0.01], vec![1_000], vec![0.0], k_std),
            (SearchModel::Knn, Preset::Wide) => (vec![0.01], vec![1_000], vec![0.0], (1..=25).step_by(2).collect()),
            (SearchModel::RegressionTree | SearchModel::ClassificationTree, _) => (vec![0.01], vec![1_000], vec![0.0], k_std),
        }
    }

    /// Valeurs à essayer pour un arbre : (profondeurs, lignes minimum pour découper).
    /// À score égal la première combinaison gagne : l'arbre le plus court.
    pub fn tree_values(self) -> (Vec<usize>, Vec<usize>) {
        match self {
            Preset::Quick => (vec![2, 4, 8], vec![2]),
            Preset::Standard => (vec![2, 3, 4, 6, 8, 12], vec![2, 10]),
            Preset::Wide => (vec![1, 2, 3, 4, 5, 6, 8, 10, 12, 15], vec![2, 5, 10, 20]),
        }
    }
}

/// Nombre de combinaisons essayées pour ce modèle avec ces listes.
pub fn combinations(model: SearchModel, lr: usize, epochs: usize, alpha: usize, k: usize, (depth, split): (usize, usize)) -> usize {
    match model {
        SearchModel::Ridge => lr * epochs * alpha,
        SearchModel::Logistic => lr * epochs,
        SearchModel::Knn => k,
        SearchModel::RegressionTree | SearchModel::ClassificationTree => depth * split,
    }
}

/// Graine du découpage en plis : fixe, pour des résultats comparables d'un essai à l'autre.
pub const SEARCH_SEED: u64 = 42;

/// Réglages d'un bloc. Chaque type n'utilise que les champs qui le concernent.
///
/// Sérialisés tels quels dans les fichiers projet : un champ absent prend sa valeur par défaut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Params {
    // Charger CSV
    pub path: String,
    pub excluded: Vec<String>,
    // Choisir la cible
    pub target: String,
    // Compléter les manques
    pub fill: Fill,
    // Train / test split
    pub test_size: f32,
    pub shuffle: bool,
    // Régression multiple et logistique
    pub lr: f32,
    pub epochs: usize,
    pub early_stop: bool,
    pub tol: f32,
    // Régression ridge : force de la pénalité sur les poids
    pub alpha: f32,
    // Plus proches voisins
    pub k: usize,
    // Arbres de décision : `deep` ignore la profondeur maximale
    pub max_depth: usize,
    pub deep: bool,
    pub min_split: usize,
    // Optimiser les paramètres : modèle, valeurs à essayer, plis, découpage, mesure.
    // Validation croisée : les mêmes, sauf les valeurs à essayer (lr, epochs, alpha, k,
    // max_depth, deep, min_split).
    pub search_model: SearchModel,
    pub grid_lr: Vec<f32>,
    pub grid_epochs: Vec<usize>,
    pub grid_alpha: Vec<f32>,
    pub grid_k: Vec<usize>,
    pub grid_depth: Vec<usize>,
    pub grid_split: Vec<usize>,
    pub n_splits: usize,
    pub split: SplitChoice,
    pub scoring: ScoreChoice,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            path: String::new(),
            excluded: Vec::new(),
            target: String::new(),
            fill: Fill::Mean,
            test_size: 0.2,
            shuffle: true,
            lr: 0.01,
            epochs: 1_000,
            early_stop: false,
            tol: 1e-6,
            alpha: 1.0,
            k: 5,
            max_depth: 4,
            deep: false,
            min_split: 2,
            search_model: SearchModel::Ridge,
            grid_lr: Vec::new(),
            grid_epochs: Vec::new(),
            grid_alpha: Vec::new(),
            grid_k: Vec::new(),
            grid_depth: Vec::new(),
            grid_split: Vec::new(),
            n_splits: 5,
            split: SplitChoice::Auto,
            scoring: ScoreChoice::Auto,
        }
        .with_preset(SearchModel::Ridge, Preset::Standard)
    }
}

impl Params {
    /// Réglages de départ d'un nouveau bloc.
    pub fn for_kind(kind: BlockType) -> Params {
        match kind {
            // la log loss a des gradients plus petits que la MSE : un pas plus grand converge mieux
            BlockType::LogisticRegression => Params { lr: 0.1, ..Params::default() },
            _ => Params::default(),
        }
    }

    /// Remplace le modèle cherché et ses valeurs à essayer par un jeu tout prêt.
    pub fn with_preset(mut self, model: SearchModel, preset: Preset) -> Params {
        let (lr, epochs, alpha, k) = preset.values(model);
        self.search_model = model;
        self.grid_lr = lr;
        self.grid_epochs = epochs;
        self.grid_alpha = alpha;
        self.grid_k = k;
        (self.grid_depth, self.grid_split) = preset.tree_values();
        self
    }

    /// Nombre de combinaisons essayées par « Optimiser les paramètres ».
    pub fn combinations(&self) -> usize {
        let tree = (self.grid_depth.len(), self.grid_split.len());
        combinations(self.search_model, self.grid_lr.len(), self.grid_epochs.len(), self.grid_alpha.len(), self.grid_k.len(), tree)
    }

    /// L'espace de recherche du moteur.
    pub fn search_space(&self) -> SearchSpace {
        match self.search_model {
            SearchModel::Ridge => SearchSpace::MultipleLinearRegression {
                lr: self.grid_lr.clone(),
                epochs: self.grid_epochs.clone(),
                alpha: self.grid_alpha.clone(),
                l1_ratio: None,
                tol: None,
            },
            SearchModel::Logistic => SearchSpace::LogisticRegression {
                lr: self.grid_lr.clone(),
                epochs: self.grid_epochs.clone(),
                alpha: None,
                l1_ratio: None,
                tol: None,
            },
            SearchModel::Knn => SearchSpace::KNearestNeighbors { k: self.grid_k.clone() },
            m @ (SearchModel::RegressionTree | SearchModel::ClassificationTree) => SearchSpace::DecisionTree {
                task: m.kind().task(),
                max_depth: Some(self.grid_depth.clone()),
                min_samples_split: self.grid_split.clone(),
            },
        }
    }

    /// Le modèle de « Validation croisée » : une seule valeur par réglage, les mêmes
    /// que celles du bloc modèle correspondant.
    pub fn fixed_space(&self) -> SearchSpace {
        match self.search_model {
            SearchModel::Ridge => SearchSpace::MultipleLinearRegression {
                lr: vec![self.lr],
                epochs: vec![self.epochs],
                alpha: vec![self.alpha],
                l1_ratio: None,
                tol: self.tol(),
            },
            SearchModel::Logistic => {
                SearchSpace::LogisticRegression { lr: vec![self.lr], epochs: vec![self.epochs], alpha: None, l1_ratio: None, tol: self.tol() }
            }
            SearchModel::Knn => SearchSpace::KNearestNeighbors { k: vec![self.k] },
            m @ (SearchModel::RegressionTree | SearchModel::ClassificationTree) => SearchSpace::DecisionTree {
                task: m.kind().task(),
                max_depth: self.depth_limit().map(|d| vec![d]),
                min_samples_split: vec![self.min_split],
            },
        }
    }

    /// Profondeur maximale d'un arbre, `None` si elle est sans limite.
    pub fn depth_limit(&self) -> Option<usize> {
        (!self.deep).then_some(self.max_depth)
    }

    pub fn tol(&self) -> Option<f32> {
        self.early_stop.then_some(self.tol)
    }

    /// Le bloc moteur, avec ces réglages. `path` peut être remplacé (CSV filtré).
    pub fn engine(&self, kind: BlockType) -> BlockKind {
        match kind {
            BlockType::LoadCsv => BlockKind::LoadCsv { path: self.path.clone() },
            BlockType::SelectTarget => BlockKind::SplitTarget { target: self.target.clone() },
            // la cible est ajoutée par `runner::compile`, qui connaît les colonnes du fichier
            BlockType::OneHotEncode => BlockKind::OneHotEncode { target: None },
            BlockType::Impute => BlockKind::Impute { strategy: self.fill.engine() },
            BlockType::TrainTestSplit => BlockKind::TrainTestSplit {
                test_size: self.test_size,
                seed: self.shuffle.then_some(42),
            },
            BlockType::Normalisation => BlockKind::StandardScale,
            BlockType::SimpleRegression => BlockKind::SimpleLinearRegression,
            BlockType::MultipleRegression => BlockKind::MultipleLinearRegression {
                lr: self.lr,
                epochs: self.epochs,
                tol: self.tol(),
                penalty: Penalty::None,
            },
            BlockType::RidgeRegression => BlockKind::MultipleLinearRegression {
                lr: self.lr,
                epochs: self.epochs,
                tol: self.tol(),
                penalty: Penalty::L2 { alpha: self.alpha },
            },
            BlockType::LogisticRegression => BlockKind::LogisticRegression {
                lr: self.lr,
                epochs: self.epochs,
                tol: self.tol(),
                penalty: Penalty::None,
            },
            BlockType::KNearestNeighbors => BlockKind::KNearestNeighbors { k: self.k },
            BlockType::RegressionTree | BlockType::ClassificationTree => BlockKind::DecisionTree {
                task: kind.task(),
                max_depth: self.depth_limit(),
                min_samples_split: self.min_split,
            },
            BlockType::GridSearch => BlockKind::GridSearch {
                space: self.search_space(),
                split: self.split.engine(),
                n_splits: self.n_splits,
                scoring: self.scoring.engine(),
                seed: SEARCH_SEED,
                fold_prep: Vec::new(),
            },
            BlockType::CrossValidate => BlockKind::CrossValidate {
                space: self.fixed_space(),
                split: self.split.engine(),
                n_splits: self.n_splits,
                scoring: self.scoring.engine(),
                seed: SEARCH_SEED,
                fold_prep: Vec::new(),
            },
            BlockType::Evaluate => BlockKind::Evaluate,
        }
    }
}

/// D'où viennent les lignes d'un bloc à plis avant leur préparation (`Graph::fold_prep`).
/// Tout est dans l'ordre d'exécution.
#[derive(Debug, PartialEq)]
pub struct FoldPrep {
    /// Blocs « Normaliser » et « Compléter les manques » traversés.
    pub steps: Vec<usize>,
    /// Blocs « Séparer » à rejouer sur les lignes non préparées, et leur sortie suivie.
    pub splits: Vec<(usize, &'static str)>,
    /// Bloc et sortie qui donnent les lignes non préparées.
    pub source: (usize, &'static str),
}

#[derive(Debug, Clone)]
pub struct Node {
    pub id: usize,
    pub kind: BlockType,
    pub pos: Point,
    pub params: Params,
}

/// Nombre de lignes du pied de bloc (réglages affichés).
pub fn footer_rows(kind: BlockType) -> usize {
    match kind {
        BlockType::LoadCsv | BlockType::TrainTestSplit | BlockType::KNearestNeighbors | BlockType::RegressionTree | BlockType::ClassificationTree => 2,
        BlockType::MultipleRegression | BlockType::LogisticRegression | BlockType::GridSearch | BlockType::CrossValidate => 3,
        BlockType::RidgeRegression => 4,
        _ => 1,
    }
}

impl Node {
    /// Le type de modèle entraîné : celui choisi pour « Optimiser les paramètres » et
    /// « Validation croisée », sinon le bloc lui-même.
    pub fn model_kind(&self) -> BlockType {
        match self.kind {
            BlockType::GridSearch | BlockType::CrossValidate => self.params.search_model.kind(),
            kind => kind,
        }
    }

    /// Le bloc montre une ligne de progression pendant l'exécution.
    pub fn shows_progress(&self) -> bool {
        self.kind.is_iterative() || matches!(self.kind, BlockType::GridSearch | BlockType::CrossValidate)
    }

    pub fn port_rows(&self) -> usize {
        self.kind.inputs().len().max(self.kind.outputs().len()).max(1)
    }

    pub fn ports_bottom(&self) -> f32 {
        self.pos.y + HEADER_H + PORTS_PAD * 2.0 + self.port_rows() as f32 * ROW_H
    }

    pub fn size(&self) -> Size {
        let footer = FOOTER_PAD * 2.0 + footer_rows(self.kind) as f32 * FOOTER_ROW;
        // place pour la ligne « epoch … » pendant l'entraînement
        let extra = if self.shows_progress() { FOOTER_ROW + 4.0 } else { 0.0 };
        Size::new(NODE_W, self.ports_bottom() - self.pos.y + footer + extra)
    }

    pub fn rect(&self) -> Rectangle {
        Rectangle::new(self.pos, self.size())
    }

    fn row_y(&self, i: usize) -> f32 {
        self.pos.y + HEADER_H + PORTS_PAD + i as f32 * ROW_H + ROW_H / 2.0
    }

    pub fn input_anchor(&self, port: &str) -> Option<Point> {
        let i = self.kind.inputs().iter().position(|p| p.name == port)?;
        Some(Point::new(self.pos.x, self.row_y(i)))
    }

    pub fn output_anchor(&self, port: &str) -> Option<Point> {
        let i = self.kind.outputs().iter().position(|p| p.name == port)?;
        Some(Point::new(self.pos.x + NODE_W, self.row_y(i)))
    }

    pub fn inputs_with_anchor(&self) -> Vec<(Port, Point)> {
        self.kind.inputs().into_iter().enumerate().map(|(i, p)| (p, Point::new(self.pos.x, self.row_y(i)))).collect()
    }

    pub fn outputs_with_anchor(&self) -> Vec<(Port, Point)> {
        self.kind
            .outputs()
            .into_iter()
            .enumerate()
            .map(|(i, p)| (p, Point::new(self.pos.x + NODE_W, self.row_y(i))))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edge {
    pub from: usize,
    pub from_port: &'static str,
    pub to: usize,
    pub to_port: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    next_id: usize,
}

impl Graph {
    pub fn add(&mut self, kind: BlockType, pos: Point) -> usize {
        self.add_with(kind, pos, Params::for_kind(kind))
    }

    pub fn add_with(&mut self, kind: BlockType, pos: Point, params: Params) -> usize {
        self.next_id += 1;
        let id = self.next_id;
        self.nodes.push(Node { id, kind, pos, params });
        id
    }

    pub fn node(&self, id: usize) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn node_mut(&mut self, id: usize) -> Option<&mut Node> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    pub fn kind(&self, id: usize) -> Option<BlockType> {
        self.node(id).map(|n| n.kind)
    }

    /// Le bloc « Choisir la cible » dont viennent les réponses lues par ce bloc. Seuls les
    /// fils « y » comptent : ses variables peuvent venir d'une autre cible.
    pub fn target_of(&self, id: usize) -> Option<&Node> {
        let y = ml::pipelines::block::Y;
        let mut link = self.input_link(id, y)?;
        while self.kind(link.from) != Some(BlockType::SelectTarget) {
            link = self.input_link(link.from, y)?;
        }
        self.node(link.from)
    }

    /// Les cibles choisies après ce bloc « Encoder le texte », sans doublon.
    pub fn targets_after(&self, encoder: usize) -> Vec<String> {
        let dataset = ml::pipelines::block::DATASET;
        let mut out: Vec<String> = Vec::new();
        for select in self.nodes.iter().filter(|n| n.kind == BlockType::SelectTarget) {
            let mut link = self.input_link(select.id, dataset);
            while let Some(l) = link {
                if l.from == encoder && !out.contains(&select.params.target) {
                    out.push(select.params.target.clone());
                }
                link = self.input_link(l.from, dataset);
            }
        }
        out
    }

    /// Le type de modèle entraîné par un bloc (voir `Node::model_kind`).
    pub fn model_kind(&self, id: usize) -> Option<BlockType> {
        self.node(id).map(Node::model_kind)
    }

    /// Le modèle est noté par un « Évaluer » qui lit des lignes mises de côté par
    /// « Séparer » (x_test), directement ou après une préparation des colonnes.
    pub fn evaluated_on_held_out(&self, model: usize) -> bool {
        use ml::pipelines::block::{MODEL, X, X_TEST};
        let Some(eval) = self.edges.iter().find(|e| e.from == model && e.from_port == MODEL) else { return false };
        let mut link = self.input_link(eval.to, X);
        while let Some(e) = link {
            if e.from_port == X_TEST {
                return true;
            }
            if !matches!(self.kind(e.from), Some(BlockType::Normalisation | BlockType::Impute)) {
                return false;
            }
            link = self.input_link(e.from, X);
        }
        false
    }

    pub fn remove(&mut self, id: usize) {
        self.nodes.retain(|n| n.id != id);
        self.edges.retain(|e| e.from != id && e.to != id);
    }

    /// Met le bloc au premier plan (dessiné en dernier, cliqué en premier).
    pub fn raise(&mut self, id: usize) {
        if let Some(i) = self.nodes.iter().position(|n| n.id == id) {
            let node = self.nodes.remove(i);
            self.nodes.push(node);
        }
    }

    /// Le fil qui arrive sur une entrée.
    pub fn input_link(&self, to: usize, port: &str) -> Option<&Edge> {
        self.edges.iter().find(|e| e.to == to && e.to_port == port)
    }

    pub fn output_links(&self, from: usize, port: &str) -> Vec<&Edge> {
        self.edges.iter().filter(|e| e.from == from && e.from_port == port).collect()
    }

    pub fn first(&self, pred: impl Fn(BlockType) -> bool) -> Option<usize> {
        self.nodes.iter().find(|n| pred(n.kind)).map(|n| n.id)
    }

    /// Remonte tous les fils entrants jusqu'au premier bloc qui vérifie `pred`.
    pub fn upstream(&self, id: usize, pred: impl Fn(BlockType) -> bool) -> Option<usize> {
        let mut stack: Vec<usize> = self.edges.iter().filter(|e| e.to == id).map(|e| e.from).collect();
        let mut seen = Vec::new();
        while let Some(n) = stack.pop() {
            if seen.contains(&n) {
                continue;
            }
            seen.push(n);
            if self.kind(n).is_some_and(&pred) {
                return Some(n);
            }
            stack.extend(self.edges.iter().filter(|e| e.to == n).map(|e| e.from));
        }
        None
    }

    /// Les blocs « Normaliser » et « Compléter les manques » entre la cible et l'entrée
    /// `x` de ce bloc, pour les recalculer dans chaque pli. `None` s'il n'y en a pas.
    pub fn fold_prep(&self, id: usize) -> Option<FoldPrep> {
        let x = ml::pipelines::block::X;
        let mut link = self.input_link(id, x)?;
        let (mut steps, mut splits) = (Vec::new(), Vec::new());
        let mut found = None;
        // pas de cycle possible (`connect` les refuse)
        loop {
            match self.kind(link.from) {
                Some(BlockType::Normalisation | BlockType::Impute) => {
                    steps.push(link.from);
                    link = self.input_link(link.from, x)?;
                    // seules les séparations en aval d'une préparation sont à refaire
                    found = Some((link, splits.len()));
                }
                Some(BlockType::TrainTestSplit) => {
                    splits.push((link.from, link.from_port));
                    link = self.input_link(link.from, x)?;
                }
                _ => break,
            }
        }
        let (source, n) = found?;
        splits.truncate(n);
        steps.reverse();
        splits.reverse();
        Some(FoldPrep { steps, splits, source: (source.from, source.from_port) })
    }

    /// Le bloc « Normaliser » qui alimente l'entrée `port` de `id`, directement ou en amont (via « Séparer »).
    pub fn normalizer_of(&self, id: usize, port: &str) -> Option<usize> {
        let from = self.input_link(id, port)?.from;
        if self.kind(from) == Some(BlockType::Normalisation) {
            Some(from)
        } else {
            self.upstream(from, |k| k == BlockType::Normalisation)
        }
    }

    fn reaches(&self, from: usize, to: usize) -> bool {
        let mut stack = vec![from];
        let mut seen = Vec::new();
        while let Some(n) = stack.pop() {
            if n == to {
                return true;
            }
            if !seen.contains(&n) {
                seen.push(n);
                stack.extend(self.edges.iter().filter(|e| e.from == n).map(|e| e.to));
            }
        }
        false
    }

    /// Les vérifications d'un lien, dans l'ordre affiché par l'inspecteur.
    pub fn check_link(&self, from: usize, from_port: &str, to: usize, to_port: &str) -> Vec<(&'static str, bool)> {
        let a = self.node(from);
        let b = self.node(to);
        let out = a.and_then(|n| n.kind.outputs().into_iter().find(|p| p.name == from_port));
        let inp = b.and_then(|n| n.kind.inputs().into_iter().find(|p| p.name == to_port));
        let types = matches!((out, inp), (Some(o), Some(i)) if o.ty == i.ty);
        vec![
            ("Les deux blocs existent", a.is_some() && b.is_some() && from != to),
            ("Le port de sortie existe", out.is_some()),
            ("Les types correspondent", types),
            ("L'entrée est libre", self.input_link(to, to_port).is_none()),
            ("Aucune boucle", from != to && !self.reaches(to, from)),
        ]
    }

    /// Relie une sortie à une entrée. Une entrée déjà branchée est remplacée.
    pub fn connect(&mut self, from: usize, from_port: &str, to: usize, to_port: &str) -> Result<(), String> {
        let (Some(a), Some(b)) = (self.node(from), self.node(to)) else {
            return Err("Bloc inconnu".into());
        };
        if from == to {
            return Err("Un bloc ne peut pas être relié à lui-même".into());
        }
        let Some(out) = a.kind.outputs().into_iter().find(|p| p.name == from_port) else {
            return Err(format!("« {} » n'a pas de sortie {from_port}", a.kind.title()));
        };
        let Some(inp) = b.kind.inputs().into_iter().find(|p| p.name == to_port) else {
            return Err(format!("« {} » n'a pas d'entrée {to_port}", b.kind.title()));
        };
        if out.ty != inp.ty {
            return Err(format!("{} → {} : types différents", out.ty.name(), inp.ty.name()));
        }
        if self.reaches(to, from) {
            return Err("Ce lien créerait une boucle".into());
        }
        self.edges.retain(|e| !(e.to == to && e.to_port == inp.name));
        self.edges.push(Edge { from, from_port: out.name, to, to_port: inp.name });
        Ok(())
    }

    pub fn disconnect_input(&mut self, to: usize, port: &str) -> Option<Edge> {
        let i = self.edges.iter().position(|e| e.to == to && e.to_port == port)?;
        Some(self.edges.remove(i))
    }

    /// Ce qui empêche d'entraîner, en phrases simples (vide : tout est prêt).
    pub fn issues(&self) -> Vec<String> {
        if self.nodes.is_empty() {
            return vec!["Le plan de travail est vide".into()];
        }
        let mut out = Vec::new();
        for n in &self.nodes {
            let inputs = n.kind.inputs();
            let free: Vec<&str> = inputs.iter().map(|p| p.name).filter(|p| self.input_link(n.id, p).is_none()).collect();
            let title = n.kind.title();
            let feeds_others = self.edges.iter().any(|e| e.from == n.id);
            if !free.is_empty() && free.len() == inputs.len() && feeds_others {
                out.push(format!("« {title} » n'a aucune entrée reliée"));
            } else if !free.is_empty() && free.len() == inputs.len() {
                out.push(format!("« {title} » n'est relié à aucun bloc"));
            } else if !free.is_empty() {
                out.push(format!("« {title} » attend {}", free.join(", ")));
            }
            if n.kind == BlockType::LoadCsv && n.params.path.is_empty() {
                out.push(format!("« {title} » : aucun fichier sélectionné"));
            }
            if n.kind == BlockType::SelectTarget && n.params.target.is_empty() {
                out.push(format!("« {title} » : aucune colonne à prédire"));
            }
        }
        if !self.nodes.iter().any(|n| n.kind.trains()) {
            out.push("Aucun modèle à entraîner".into());
        }
        out
    }

    /// Les entrées sans fil : ce qui empêche le lancement.
    pub fn unconnected_inputs(&self) -> Vec<(usize, &'static str)> {
        self.nodes
            .iter()
            .flat_map(|n| n.kind.inputs().into_iter().map(move |p| (n.id, p.name)))
            .filter(|(id, port)| self.input_link(*id, port).is_none())
            .collect()
    }

    pub fn bounds(&self) -> Option<Rectangle> {
        let mut it = self.nodes.iter().map(Node::rect);
        let first = it.next()?;
        Some(it.fold(first, |a, b| a.union(&b)))
    }

    /// Le pipeline immobilier des maquettes (captures scriptées et tests).
    #[cfg(any(test, debug_assertions))]
    pub fn demo(path: String, target: String) -> Self {
        use ml::pipelines::block::{DATASET, MODEL, X, X_TEST, X_TRAIN, Y, Y_TEST, Y_TRAIN};
        let mut g = Graph::default();
        let load = g.add(BlockType::LoadCsv, Point::new(60.0, 80.0));
        let select = g.add(BlockType::SelectTarget, Point::new(340.0, 80.0));
        let split = g.add(BlockType::TrainTestSplit, Point::new(620.0, 80.0));
        let norm = g.add(BlockType::Normalisation, Point::new(60.0, 370.0));
        let reg = g.add(BlockType::MultipleRegression, Point::new(340.0, 370.0));
        let eval = g.add(BlockType::Evaluate, Point::new(620.0, 370.0));
        g.node_mut(load).unwrap().params.path = path;
        g.node_mut(select).unwrap().params.target = target;
        if let Some(n) = g.node_mut(reg) {
            n.params.lr = 0.005;
            n.params.epochs = 100_000;
            n.params.early_stop = true;
        }
        for (a, ap, b, bp) in [
            (load, DATASET, select, DATASET),
            (select, X, norm, X),
            (norm, X, split, X),
            (select, Y, split, Y),
            (split, X_TRAIN, reg, X),
            (split, Y_TRAIN, reg, Y),
            (reg, MODEL, eval, MODEL),
            (split, X_TEST, eval, X),
            (split, Y_TEST, eval, Y),
        ] {
            g.connect(a, ap, b, bp).unwrap();
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml::pipelines::block::{DATASET, MODEL, X, Y};

    #[test]
    fn demo_graph_matches_the_engine_pipeline() {
        let g = Graph::demo("x.csv".into(), "y".into());
        assert_eq!(g.nodes.len(), 6);
        assert_eq!(g.edges.len(), 9);
        assert!(g.unconnected_inputs().is_empty());
    }

    #[test]
    fn ports_come_from_the_engine() {
        let names: Vec<_> = BlockType::Evaluate.inputs().iter().map(|p| p.name).collect();
        assert_eq!(names, vec![MODEL, X, Y]);
        assert_eq!(BlockType::LoadCsv.outputs()[0].ty, ValueType::Dataset);
    }

    #[test]
    fn connect_refuses_type_mismatch_and_loops() {
        let mut g = Graph::default();
        let s = g.add(BlockType::SelectTarget, Point::ORIGIN);
        let t = g.add(BlockType::TrainTestSplit, Point::ORIGIN);
        assert!(g.connect(s, X, t, Y).is_err());
        assert!(g.connect(s, X, t, X).is_ok());

        let a = g.add(BlockType::Normalisation, Point::ORIGIN);
        let b = g.add(BlockType::Normalisation, Point::ORIGIN);
        g.connect(a, X, b, X).unwrap();
        assert!(g.connect(b, X, a, X).is_err());
    }

    #[test]
    fn cross_validate_sits_next_to_evaluate_and_gives_no_model() {
        let k = BlockType::CrossValidate;
        assert_eq!(BlockType::from_key("cross_validate"), Some(k));
        assert_eq!(k.category(), BlockType::Evaluate.category());
        assert!(!k.is_model() && k.trains());
        assert_eq!(k.inputs().iter().map(|p| p.name).collect::<Vec<_>>(), vec![X, Y]);
        assert!(k.outputs().iter().all(|p| p.ty == ValueType::Validation));
        // aucun autre bloc n'a de port pour sa sortie
        assert!(BlockType::ALL.iter().all(|b| b.inputs().iter().all(|p| p.ty != ValueType::Validation)));
    }

    #[test]
    fn stratified_is_only_offered_to_classifiers() {
        assert!(SplitChoice::Stratified.fits(true) && !SplitChoice::Stratified.fits(false));
        for c in [true, false] {
            assert_eq!(SplitChoice::for_task(c)[0], SplitChoice::Auto);
            assert!(SplitChoice::KFold.fits(c));
        }
        assert_eq!(SplitChoice::Auto.label(true), "Automatique (stratifié)");
        assert_eq!(SplitChoice::Auto.label(false), "Automatique (K-fold)");
    }

    #[test]
    fn one_hot_block_round_trips_through_its_key() {
        assert_eq!(BlockType::from_key("one_hot_encode"), Some(BlockType::OneHotEncode));
        assert_eq!(BlockType::OneHotEncode.category(), Category::Prep);
    }

    #[test]
    fn one_hot_sits_between_load_and_select_target() {
        let mut g = Graph::default();
        let load = g.add(BlockType::LoadCsv, Point::ORIGIN);
        let enc = g.add(BlockType::OneHotEncode, Point::ORIGIN);
        let s = g.add(BlockType::SelectTarget, Point::ORIGIN);
        let norm = g.add(BlockType::Normalisation, Point::ORIGIN);
        g.connect(load, DATASET, enc, DATASET).unwrap();
        g.connect(enc, DATASET, s, DATASET).unwrap();
        // un dataset, pas des variables : pas après « Choisir la cible »
        assert!(g.connect(s, X, enc, DATASET).is_err());
        assert!(g.connect(enc, DATASET, norm, X).is_err());
        assert_eq!(g.upstream(s, |k| k == BlockType::LoadCsv), Some(load));
    }

    #[test]
    fn connect_replaces_the_existing_input() {
        let mut g = Graph::default();
        let a = g.add(BlockType::LoadCsv, Point::ORIGIN);
        let b = g.add(BlockType::LoadCsv, Point::ORIGIN);
        let s = g.add(BlockType::SelectTarget, Point::ORIGIN);
        g.connect(a, DATASET, s, DATASET).unwrap();
        g.connect(b, DATASET, s, DATASET).unwrap();
        assert_eq!(g.edges.len(), 1);
        assert_eq!(g.input_link(s, DATASET).unwrap().from, b);
    }

    #[test]
    fn held_out_rows_are_recognised_through_a_column_preparation() {
        use ml::pipelines::block::{X_TEST, X_TRAIN};
        let mut g = Graph::demo("x.csv".into(), "y".into());
        let model = g.first(BlockType::is_model).unwrap();
        let split = g.first(|k| k == BlockType::TrainTestSplit).unwrap();
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
        assert!(g.evaluated_on_held_out(model));
        let norm = g.add(BlockType::Normalisation, Point::ORIGIN);
        g.connect(split, X_TEST, norm, X).unwrap();
        g.connect(norm, X, eval, X).unwrap();
        assert!(g.evaluated_on_held_out(model));
        // noté sur les lignes d'apprentissage : pas mises de côté
        g.connect(split, X_TRAIN, eval, X).unwrap();
        assert!(!g.evaluated_on_held_out(model));
    }
}
