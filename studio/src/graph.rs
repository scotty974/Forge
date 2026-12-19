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
    /// Les colonnes d'un regroupement, sans cible (une étiquette connue peut être écartée).
    SelectFeatures,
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
    /// Regroupement sans cible (k-means) : pas un modèle qui prédit une réponse.
    KMeans,
    GridSearch,
    CrossValidate,
    Evaluate,
    /// L'équivalent d'« Évaluer » pour un regroupement.
    ClusterReport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Port {
    pub name: &'static str,
    pub ty: ValueType,
}

impl BlockType {
    pub const ALL: [BlockType; 19] = [
        BlockType::LoadCsv,
        BlockType::SelectTarget,
        BlockType::SelectFeatures,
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
        BlockType::KMeans,
        BlockType::GridSearch,
        BlockType::CrossValidate,
        BlockType::Evaluate,
        BlockType::ClusterReport,
    ];

    /// Identifiant stable, écrit dans les fichiers projet (ne pas traduire ni renommer).
    pub fn key(self) -> &'static str {
        match self {
            BlockType::LoadCsv => "load_csv",
            BlockType::SelectTarget => "select_target",
            BlockType::SelectFeatures => "select_features",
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
            BlockType::KMeans => "k_means",
            BlockType::GridSearch => "grid_search",
            BlockType::CrossValidate => "cross_validate",
            BlockType::Evaluate => "evaluate",
            BlockType::ClusterReport => "cluster_report",
        }
    }

    pub fn from_key(key: &str) -> Option<BlockType> {
        BlockType::ALL.into_iter().find(|k| k.key() == key)
    }

    pub fn title(self) -> &'static str {
        match self {
            BlockType::LoadCsv => "Charger CSV",
            BlockType::SelectTarget => "Choisir la cible",
            BlockType::SelectFeatures => "Choisir les colonnes",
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
            BlockType::KMeans => "K-moyennes",
            BlockType::GridSearch => "Optimiser les paramètres",
            BlockType::CrossValidate => "Validation croisée",
            BlockType::Evaluate => "Évaluer",
            BlockType::ClusterReport => "Bilan des groupes",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            BlockType::LoadCsv => "Charge votre fichier CSV (séparateur virgule, point-virgule ou tabulation). Le fichier reste sur cet ordinateur.",
            BlockType::SelectTarget => "Désigne la colonne à prédire. Les autres colonnes servent de base à la prédiction.",
            BlockType::SelectFeatures => "Garde toutes les colonnes numériques pour un regroupement, sans rien à prédire. Une étiquette connue (une espèce, un type…) peut être écartée : elle n'entre pas dans le calcul, et sert seulement à comparer les groupes trouvés.",
            BlockType::OneHotEncode => "Transforme chaque colonne de texte (ville, couleur…) en colonnes à 0 ou 1, une par valeur. À placer juste après « Charger CSV », avant « Choisir la cible ».",
            BlockType::Impute => "Remplit les cases vides du fichier par la moyenne ou la médiane de leur colonne. À placer avant « Normaliser ».",
            BlockType::TrainTestSplit => "Réserve une partie des lignes pour tester le modèle sur des données qu'il n'a jamais vues.",
            BlockType::Normalisation => "Ramène toutes les colonnes à la même échelle pour un apprentissage plus rapide et plus stable.",
            BlockType::SimpleRegression => "Prédit une valeur numérique à partir d'une seule variable, par calcul direct.",
            BlockType::MultipleRegression => "Prédit une valeur numérique à partir de plusieurs variables. Une pénalité (L1, L2 ou Elastic Net) peut retenir les poids. À placer après « Normaliser ».",
            BlockType::RidgeRegression => "Comme la régression multiple, mais retient les poids trop grands pour éviter de coller aux données d'apprentissage. À placer après « Normaliser ».",
            BlockType::LogisticRegression => "Prédit une catégorie : oui ou non (colonne à 0 ou 1), un texte (« Paris », « Lyon »…) ou un petit nombre entier. Une pénalité (L1, L2 ou Elastic Net) peut retenir les poids. À placer après « Normaliser ».",
            BlockType::KNearestNeighbors => "Prédit une catégorie (oui ou non, un texte, un petit nombre entier) d'après les lignes d'apprentissage les plus ressemblantes. À placer après « Normaliser ».",
            BlockType::RegressionTree => "Prédit une valeur numérique par une suite de questions simples (« surface ≤ 80 ? »). Se lit comme un schéma, et n'a pas besoin de « Normaliser ».",
            BlockType::ClassificationTree => "Prédit une catégorie (oui ou non, un texte, un petit nombre entier) par une suite de questions simples (« panier ≤ 40 ? »). Se lit comme un schéma, et n'a pas besoin de « Normaliser ».",
            BlockType::GridSearch => "Essaie plusieurs réglages d'un modèle et garde le meilleur, choisi par validation croisée sur les lignes d'apprentissage. À placer après « Séparer », sur x_train / y_train : les lignes de vérification restent pour « Évaluer ».",
            BlockType::CrossValidate => "Estime le score d'un modèle sans dépendre d'un seul découpage : les lignes sont partagées en plis, et chaque pli est noté par un modèle entraîné sur les autres. Donne un score moyen et son écart, pas un modèle à évaluer.",
            BlockType::Evaluate => "Mesure la fiabilité du modèle sur les lignes réservées : part expliquée et écart moyen pour une valeur numérique, taux de bonnes réponses pour une catégorie.",
            BlockType::KMeans => "Range les lignes en k groupes de lignes qui se ressemblent, sans colonne à prédire. Après « Choisir les colonnes » et « Normaliser » : les distances comparent toutes les colonnes.",
            BlockType::ClusterReport => "Dit si les groupes de « K-moyennes » sont nets : inertie (écart des lignes à leur centre), silhouette (de −1 à 1, plus haut = mieux séparés) et taille de chaque groupe.",
        }
    }

    pub fn category(self) -> Category {
        match self {
            BlockType::LoadCsv | BlockType::SelectTarget | BlockType::SelectFeatures => Category::Data,
            BlockType::OneHotEncode | BlockType::Impute | BlockType::TrainTestSplit | BlockType::Normalisation => Category::Prep,
            BlockType::SimpleRegression
            | BlockType::MultipleRegression
            | BlockType::RidgeRegression
            | BlockType::LogisticRegression
            | BlockType::KNearestNeighbors
            | BlockType::RegressionTree
            | BlockType::ClassificationTree
            | BlockType::KMeans
            | BlockType::GridSearch => Category::Model,
            BlockType::CrossValidate | BlockType::Evaluate | BlockType::ClusterReport => Category::Eval,
        }
    }

    /// Un modèle qui prédit une réponse (valeur ou catégorie). « K-moyennes », qui regroupe
    /// sans réponse, n'en est pas un : voir `is_clustering`.
    pub fn is_model(self) -> bool {
        self.category() == Category::Model && !self.is_clustering()
    }

    /// Regroupement sans cible (k-means).
    pub fn is_clustering(self) -> bool {
        self == BlockType::KMeans
    }

    /// Le bloc entraîne au moins un modèle : « Arrêter » peut le viser.
    pub fn trains(self) -> bool {
        self.is_model() || self.is_clustering() || self == BlockType::CrossValidate
    }

    /// Modèle à pénalité réglable (aucune, L1, L2, Elastic Net). La régression ridge garde
    /// sa pénalité L2.
    pub fn has_penalty(self) -> bool {
        matches!(self, BlockType::MultipleRegression | BlockType::LogisticRegression)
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

/// La pénalité d'une régression multiple ou logistique : ce qui retient les poids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PenaltyChoice {
    #[default]
    None,
    L1,
    L2,
    ElasticNet,
}

impl PenaltyChoice {
    pub const ALL: [PenaltyChoice; 4] = [PenaltyChoice::None, PenaltyChoice::L1, PenaltyChoice::L2, PenaltyChoice::ElasticNet];

    pub fn label(self) -> &'static str {
        match self {
            PenaltyChoice::None => "Aucune",
            PenaltyChoice::L1 => "L1 (lasso)",
            PenaltyChoice::L2 => "L2 (ridge)",
            PenaltyChoice::ElasticNet => "Elastic Net",
        }
    }

    /// Ce que fait la pénalité, en une phrase.
    pub fn sentence(self) -> &'static str {
        match self {
            PenaltyChoice::None => "Les poids sont libres : le modèle colle au plus près des lignes d'apprentissage.",
            PenaltyChoice::L1 => "Pousse les poids des colonnes peu utiles jusqu'à zéro : le modèle n'en garde que quelques-unes.",
            PenaltyChoice::L2 => "Retient tous les poids sans les annuler : utile quand des colonnes se ressemblent.",
            PenaltyChoice::ElasticNet => "Mélange L1 et L2 : la part L1 dit combien de L1 (0 = tout L2, 1 = tout L1).",
        }
    }

    /// La pénalité du moteur, avec cette force et cette part L1.
    pub fn engine(self, alpha: f32, l1_ratio: f32) -> Penalty {
        match self {
            PenaltyChoice::None => Penalty::None,
            PenaltyChoice::L1 => Penalty::L1 { alpha },
            PenaltyChoice::L2 => Penalty::L2 { alpha },
            PenaltyChoice::ElasticNet => Penalty::ElasticNet { alpha, l1_ratio },
        }
    }

    /// Le choix qui correspond à une force et une part L1 trouvées par la recherche :
    /// alpha 0, aucune ; part 0, L2 ; part 1, L1 ; entre les deux, Elastic Net.
    pub fn from_search(alpha: f32, l1_ratio: Option<f32>) -> PenaltyChoice {
        match l1_ratio {
            _ if alpha == 0.0 => PenaltyChoice::None,
            None => PenaltyChoice::L2,
            Some(r) if r <= 0.0 => PenaltyChoice::L2,
            Some(r) if r >= 1.0 => PenaltyChoice::L1,
            Some(_) => PenaltyChoice::ElasticNet,
        }
    }
}

impl std::fmt::Display for PenaltyChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Une pénalité du moteur en clair : « aucune », « L1 · alpha 0,1 »,
/// « Elastic Net · alpha 0,1 · part L1 0,5 ». Alpha 0 ne retient rien : « aucune ».
pub fn penalty_text(penalty: Penalty) -> String {
    let a = |alpha: f32| crate::fmt::exact(alpha);
    match penalty {
        Penalty::None => "aucune".into(),
        Penalty::L1 { alpha } | Penalty::L2 { alpha } | Penalty::ElasticNet { alpha, .. } if alpha == 0.0 => "aucune".into(),
        Penalty::L1 { alpha } => format!("L1 · alpha {}", a(alpha)),
        Penalty::L2 { alpha } => format!("L2 · alpha {}", a(alpha)),
        Penalty::ElasticNet { alpha, l1_ratio } => format!("Elastic Net · alpha {} · part L1 {}", a(alpha), a(l1_ratio)),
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

/// Nombre de combinaisons essayées pour ce modèle avec ces listes. `l1` : parts L1 à
/// essayer (aucune : une seule, la pénalité de départ). Pour la logistique, `alpha` ne
/// compte que s'il contient une pénalité (une valeur > 0) : sinon, pas de pénalité du tout.
pub fn combinations(model: SearchModel, lr: usize, epochs: usize, (alpha, l1): (usize, usize), k: usize, (depth, split): (usize, usize)) -> usize {
    match model {
        SearchModel::Ridge => lr * epochs * alpha * l1.max(1),
        SearchModel::Logistic if alpha == 0 => lr * epochs,
        SearchModel::Logistic => lr * epochs * alpha * l1.max(1),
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
    // Régression ridge : force de la pénalité sur les poids. Régressions multiple et
    // logistique : la pénalité choisie, sa force (`alpha`) et sa part L1 (Elastic Net).
    pub alpha: f32,
    pub penalty: PenaltyChoice,
    pub l1_ratio: f32,
    // Plus proches voisins ; K-moyennes : nombre de groupes
    pub k: usize,
    // K-moyennes : essais (départs différents), itérations au plus, graine
    pub n_init: usize,
    pub max_iter: usize,
    pub seed: u64,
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
    // parts L1 à essayer (0 = L2, 1 = L1) ; vide : pas de recherche sur la part L1
    pub grid_l1: Vec<f32>,
    // régression logistique : forces de pénalité à essayer. À part de `grid_alpha` (ridge),
    // pour qu'un ancien projet, qui n'a pas ce champ, cherche comme avant : sans pénalité.
    pub grid_logistic_alpha: Vec<f32>,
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
            penalty: PenaltyChoice::None,
            l1_ratio: 0.5,
            k: 5,
            n_init: 10,
            max_iter: 300,
            seed: 42,
            max_depth: 4,
            deep: false,
            min_split: 2,
            search_model: SearchModel::Ridge,
            grid_lr: Vec::new(),
            grid_epochs: Vec::new(),
            grid_alpha: Vec::new(),
            grid_l1: Vec::new(),
            grid_logistic_alpha: Vec::new(),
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
            BlockType::KMeans => Params { k: 3, ..Params::default() },
            _ => Params::default(),
        }
    }

    /// Remplace le modèle cherché et ses valeurs à essayer par un jeu tout prêt.
    pub fn with_preset(mut self, model: SearchModel, preset: Preset) -> Params {
        let (lr, epochs, alpha, k) = preset.values(model);
        self.search_model = model;
        self.grid_lr = lr;
        self.grid_epochs = epochs;
        if model == SearchModel::Logistic {
            self.grid_logistic_alpha = alpha.clone();
        }
        self.grid_alpha = alpha;
        self.grid_k = k;
        (self.grid_depth, self.grid_split) = preset.tree_values();
        self
    }

    /// Nombre de combinaisons essayées par « Optimiser les paramètres ».
    pub fn combinations(&self) -> usize {
        let tree = (self.grid_depth.len(), self.grid_split.len());
        let alpha = match self.search_model {
            SearchModel::Logistic if !self.logistic_grid_penalized() => 0,
            SearchModel::Logistic => self.grid_logistic_alpha.len(),
            _ => self.grid_alpha.len(),
        };
        combinations(self.search_model, self.grid_lr.len(), self.grid_epochs.len(), (alpha, self.grid_l1.len()), self.grid_k.len(), tree)
    }

    /// La recherche sur une régression logistique essaie des pénalités : au moins une
    /// force > 0 parmi celles à essayer. Sinon, comme avant, aucune pénalité.
    pub fn logistic_grid_penalized(&self) -> bool {
        self.grid_logistic_alpha.iter().any(|a| *a > 0.0)
    }

    /// Les forces de pénalité à essayer pour le modèle cherché.
    pub fn grid_alphas(&self) -> &[f32] {
        if self.search_model == SearchModel::Logistic { &self.grid_logistic_alpha } else { &self.grid_alpha }
    }

    /// La pénalité du modèle d'un bloc `kind`, telle que le moteur l'applique. La
    /// régression ridge garde sa pénalité L2, sauf si une recherche a trouvé une part L1
    /// (`penalty` est alors celle de la meilleure combinaison).
    pub fn model_penalty(&self, kind: BlockType) -> Penalty {
        match kind {
            BlockType::RidgeRegression if self.penalty == PenaltyChoice::None => Penalty::L2 { alpha: self.alpha },
            BlockType::RidgeRegression | BlockType::MultipleRegression | BlockType::LogisticRegression => {
                self.penalty.engine(self.alpha, self.l1_ratio)
            }
            _ => Penalty::None,
        }
    }

    /// L'espace de recherche du moteur.
    pub fn search_space(&self) -> SearchSpace {
        match self.search_model {
            SearchModel::Ridge => SearchSpace::MultipleLinearRegression {
                lr: self.grid_lr.clone(),
                epochs: self.grid_epochs.clone(),
                alpha: self.grid_alpha.clone(),
                l1_ratio: (!self.grid_l1.is_empty()).then(|| self.grid_l1.clone()),
                tol: None,
            },
            SearchModel::Logistic => {
                let penalized = self.logistic_grid_penalized();
                SearchSpace::LogisticRegression {
                    lr: self.grid_lr.clone(),
                    epochs: self.grid_epochs.clone(),
                    alpha: penalized.then(|| self.grid_logistic_alpha.clone()),
                    l1_ratio: (penalized && !self.grid_l1.is_empty()).then(|| self.grid_l1.clone()),
                    tol: None,
                }
            }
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
            // la pénalité choisie : alpha et part L1 (0 pour L2, 1 pour L1) ; aucune : sans alpha
            SearchModel::Logistic => {
                let (alpha, l1_ratio) = match self.penalty {
                    PenaltyChoice::None => (None, None),
                    PenaltyChoice::L1 => (Some(vec![self.alpha]), Some(vec![1.0])),
                    PenaltyChoice::L2 => (Some(vec![self.alpha]), None),
                    PenaltyChoice::ElasticNet => (Some(vec![self.alpha]), Some(vec![self.l1_ratio])),
                };
                SearchSpace::LogisticRegression { lr: vec![self.lr], epochs: vec![self.epochs], alpha, l1_ratio, tol: self.tol() }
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
            // l'étiquette connue, facultative, est dans `target`
            BlockType::SelectFeatures => BlockKind::SelectFeatures { label: (!self.target.is_empty()).then(|| self.target.clone()) },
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
                penalty: self.model_penalty(kind),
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
                penalty: self.model_penalty(kind),
            },
            BlockType::KMeans => BlockKind::KMeans { k: self.k, max_iter: self.max_iter, n_init: self.n_init, seed: self.seed },
            BlockType::ClusterReport => BlockKind::ClusterReport,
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
        BlockType::GridSearch | BlockType::CrossValidate | BlockType::KMeans => 3,
        BlockType::MultipleRegression | BlockType::LogisticRegression | BlockType::RidgeRegression => 4,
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
        self.kind.is_iterative() || matches!(self.kind, BlockType::GridSearch | BlockType::CrossValidate | BlockType::KMeans)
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

    /// Les cibles choisies après ce bloc « Encoder le texte », sans doublon. Les étiquettes
    /// écartées par « Choisir les colonnes » comptent aussi : elles restent du texte.
    pub fn targets_after(&self, encoder: usize) -> Vec<String> {
        let dataset = ml::pipelines::block::DATASET;
        let mut out: Vec<String> = Vec::new();
        let picks = |n: &&Node| n.kind == BlockType::SelectTarget || (n.kind == BlockType::SelectFeatures && !n.params.target.is_empty());
        for select in self.nodes.iter().filter(picks) {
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

    /// L'étiquette connue à comparer aux groupes d'un bloc « K-moyennes » : la colonne et le
    /// bloc qui l'a écartée (« Choisir les colonnes », ou la cible de « Choisir la cible »),
    /// en remontant son entrée `x` à travers « Normaliser » et « Compléter les manques ».
    /// `Ok(None)` : pas d'étiquette. `Err` : les lignes ne sont plus celles du fichier
    /// (« Séparer » en amont), le tableau ne peut pas les apparier.
    pub fn cluster_label(&self, kmeans: usize) -> Result<Option<(String, usize)>, String> {
        let x = ml::pipelines::block::X;
        let mut link = self.input_link(kmeans, x);
        while let Some(l) = link {
            match self.kind(l.from) {
                Some(BlockType::Normalisation | BlockType::Impute) => link = self.input_link(l.from, x),
                Some(BlockType::TrainTestSplit) => {
                    return Err(format!(
                        "« {} » ne garde qu'une partie des lignes : le tableau des étiquettes compare les groupes de toutes les lignes du fichier.",
                        BlockType::TrainTestSplit.title()
                    ));
                }
                Some(BlockType::SelectFeatures | BlockType::SelectTarget) => {
                    let node = self.node(l.from).ok_or("Bloc introuvable")?;
                    return Ok((!node.params.target.is_empty()).then(|| (node.params.target.clone(), node.id)));
                }
                _ => return Ok(None),
            }
        }
        Ok(None)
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
            // un regroupement n'a pas de réponse à noter : le dire en clair
            return Err(match (out.ty, inp.ty) {
                (ValueType::Clusterer, _) => format!(
                    "« {} » regroupe sans colonne à prédire : reliez-le à « {} », pas à « {} ».",
                    a.kind.title(),
                    BlockType::ClusterReport.title(),
                    b.kind.title()
                ),
                (ValueType::Model, ValueType::Clusterer) => format!(
                    "« {} » décrit les groupes de « {} » : « {} » prédit une réponse, notez-le avec « {} ».",
                    b.kind.title(),
                    BlockType::KMeans.title(),
                    a.kind.title(),
                    BlockType::Evaluate.title()
                ),
                _ => format!("{} → {} : types différents", out.ty.name(), inp.ty.name()),
            });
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
            if n.kind == BlockType::KMeans && n.params.k < 2 {
                out.push(format!("« {title} » : il faut au moins 2 groupes"));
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

    #[test]
    fn new_blocks_have_stable_keys_and_kmeans_is_not_a_model_that_predicts() {
        for (kind, key) in [(BlockType::SelectFeatures, "select_features"), (BlockType::KMeans, "k_means"), (BlockType::ClusterReport, "cluster_report")] {
            assert_eq!(kind.key(), key);
            assert_eq!(BlockType::from_key(key), Some(kind));
        }
        let k = BlockType::KMeans;
        assert!(k.is_clustering() && !k.is_model() && k.trains() && !k.is_classifier());
        assert_eq!(k.category(), Category::Model);
        assert_eq!(BlockType::ClusterReport.category(), Category::Eval);
        // les ports viennent du moteur
        assert_eq!(k.inputs().iter().map(|p| p.name).collect::<Vec<_>>(), [X]);
        assert_eq!(k.outputs()[0].ty, ValueType::Clusterer);
        assert_eq!(BlockType::SelectFeatures.outputs().iter().map(|p| p.name).collect::<Vec<_>>(), [X]);
        // la recherche et la validation croisée ne proposent pas k-means
        assert!(SearchModel::ALL.iter().all(|m| !m.kind().is_clustering()));
        assert_eq!(Params::for_kind(k).k, 3);
    }

    #[test]
    fn linking_kmeans_to_evaluate_or_a_model_to_the_cluster_report_is_explained() {
        use ml::pipelines::block::CLUSTERER;
        let mut g = Graph::default();
        let kmeans = g.add(BlockType::KMeans, Point::ORIGIN);
        let eval = g.add(BlockType::Evaluate, Point::ORIGIN);
        let report = g.add(BlockType::ClusterReport, Point::ORIGIN);
        let reg = g.add(BlockType::MultipleRegression, Point::ORIGIN);
        let e = g.connect(kmeans, CLUSTERER, eval, MODEL).unwrap_err();
        assert_eq!(e, "« K-moyennes » regroupe sans colonne à prédire : reliez-le à « Bilan des groupes », pas à « Évaluer ».");
        let e = g.connect(reg, MODEL, report, CLUSTERER).unwrap_err();
        assert!(e.starts_with("« Bilan des groupes » décrit les groupes de « K-moyennes »"), "{e}");
        assert!(g.connect(kmeans, CLUSTERER, report, CLUSTERER).is_ok());
    }

    #[test]
    fn penalties_reach_the_engine_blocks_and_the_ridge_keeps_its_l2() {
        let p = |penalty, alpha, l1_ratio| Params { penalty, alpha, l1_ratio, ..Params::default() };
        let engine_penalty = |kind: BlockType, params: &Params| match params.engine(kind) {
            BlockKind::MultipleLinearRegression { penalty, .. } | BlockKind::LogisticRegression { penalty, .. } => penalty,
            _ => panic!("pas un modèle pénalisable"),
        };
        for kind in [BlockType::MultipleRegression, BlockType::LogisticRegression] {
            assert!(kind.has_penalty());
            assert_eq!(engine_penalty(kind, &Params::default()), Penalty::None);
            assert_eq!(engine_penalty(kind, &p(PenaltyChoice::L1, 0.1, 0.5)), Penalty::L1 { alpha: 0.1 });
            assert_eq!(engine_penalty(kind, &p(PenaltyChoice::L2, 0.2, 0.5)), Penalty::L2 { alpha: 0.2 });
            assert_eq!(engine_penalty(kind, &p(PenaltyChoice::ElasticNet, 0.3, 0.25)), Penalty::ElasticNet { alpha: 0.3, l1_ratio: 0.25 });
        }
        assert!(!BlockType::RidgeRegression.has_penalty());
        assert_eq!(engine_penalty(BlockType::RidgeRegression, &Params { alpha: 2.0, ..Params::default() }), Penalty::L2 { alpha: 2.0 });
        assert_eq!(penalty_text(Penalty::ElasticNet { alpha: 0.1, l1_ratio: 0.5 }), "Elastic Net · alpha 0,1 · part L1 0,5");
        assert_eq!(penalty_text(Penalty::L1 { alpha: 0.0 }), "aucune");
        for (alpha, ratio, choice) in [(0.0, Some(1.0), PenaltyChoice::None), (0.1, None, PenaltyChoice::L2), (0.1, Some(0.0), PenaltyChoice::L2), (0.1, Some(1.0), PenaltyChoice::L1), (0.1, Some(0.4), PenaltyChoice::ElasticNet)] {
            assert_eq!(PenaltyChoice::from_search(alpha, ratio), choice, "{alpha} {ratio:?}");
        }
    }

    #[test]
    fn grid_and_validation_spaces_carry_the_penalty() {
        // ridge : la part L1 n'est cherchée que si elle est donnée
        let mut p = Params::default().with_preset(SearchModel::Ridge, Preset::Quick);
        assert!(matches!(p.search_space(), SearchSpace::MultipleLinearRegression { l1_ratio: None, .. }));
        let before = p.combinations();
        p.grid_l1 = vec![0.0, 0.5, 1.0];
        assert!(matches!(p.search_space(), SearchSpace::MultipleLinearRegression { l1_ratio: Some(ref r), .. } if r.len() == 3));
        assert_eq!(p.combinations(), before * 3);
        // logistique : sans force > 0, aucune pénalité (comme avant) ; sinon alpha et part L1
        let mut p = Params::default().with_preset(SearchModel::Logistic, Preset::Quick);
        assert_eq!(p.grid_logistic_alpha, [0.0]);
        assert!(matches!(p.search_space(), SearchSpace::LogisticRegression { alpha: None, l1_ratio: None, .. }));
        p.grid_logistic_alpha = vec![0.0, 0.1];
        p.grid_l1 = vec![0.0, 1.0];
        assert!(matches!(p.search_space(), SearchSpace::LogisticRegression { alpha: Some(ref a), l1_ratio: Some(ref r), .. } if a.len() == 2 && r.len() == 2));
        assert_eq!(p.combinations(), p.grid_lr.len() * p.grid_epochs.len() * 4);
        // validation croisée d'une logistique : la pénalité choisie
        let fixed = |penalty| Params { search_model: SearchModel::Logistic, penalty, alpha: 0.2, l1_ratio: 0.3, ..Params::default() }.fixed_space();
        assert!(matches!(fixed(PenaltyChoice::None), SearchSpace::LogisticRegression { alpha: None, .. }));
        assert!(matches!(fixed(PenaltyChoice::L1), SearchSpace::LogisticRegression { alpha: Some(ref a), l1_ratio: Some(ref r), .. } if a == &[0.2] && r == &[1.0]));
        assert!(matches!(fixed(PenaltyChoice::ElasticNet), SearchSpace::LogisticRegression { l1_ratio: Some(ref r), .. } if r == &[0.3]));
    }

    #[test]
    fn the_label_of_a_kmeans_block_is_found_upstream_through_the_preparation() {
        use ml::pipelines::block::{X_TRAIN, Y};
        let mut g = Graph::default();
        let load = g.add(BlockType::LoadCsv, Point::ORIGIN);
        let select = g.add(BlockType::SelectFeatures, Point::ORIGIN);
        let impute = g.add(BlockType::Impute, Point::ORIGIN);
        let norm = g.add(BlockType::Normalisation, Point::ORIGIN);
        let kmeans = g.add(BlockType::KMeans, Point::ORIGIN);
        g.connect(load, DATASET, select, DATASET).unwrap();
        g.connect(select, X, impute, X).unwrap();
        g.connect(impute, X, norm, X).unwrap();
        g.connect(norm, X, kmeans, X).unwrap();
        assert_eq!(g.cluster_label(kmeans), Ok(None));
        g.node_mut(select).unwrap().params.target = "espece".into();
        assert_eq!(g.cluster_label(kmeans), Ok(Some(("espece".into(), select))));
        // « Choisir la cible » : sa cible sert d'étiquette
        let target = g.add(BlockType::SelectTarget, Point::ORIGIN);
        g.node_mut(target).unwrap().params.target = "prix".into();
        g.connect(load, DATASET, target, DATASET).unwrap();
        g.connect(target, X, norm, X).unwrap();
        assert_eq!(g.cluster_label(kmeans), Ok(Some(("prix".into(), target))));
        // après « Séparer » : pas de tableau
        let split = g.add(BlockType::TrainTestSplit, Point::ORIGIN);
        g.connect(target, X, split, X).unwrap();
        g.connect(target, Y, split, Y).unwrap();
        g.connect(split, X_TRAIN, kmeans, X).unwrap();
        assert!(g.cluster_label(kmeans).is_err());
        // une étiquette texte reste du texte pour « Encoder le texte »
        let encode = g.add(BlockType::OneHotEncode, Point::ORIGIN);
        g.connect(encode, DATASET, select, DATASET).unwrap();
        assert_eq!(g.targets_after(encode), ["espece"]);
    }
}
