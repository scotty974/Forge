use crate::{
    parallel::Parallelism,
    classification::{knn::KNearestNeighbors, regression_logistic::LogisticRegression}, cluster::kmeans::KMeans, error::error::{ForgeError, LabelProblem}, input_treat::{dataset::TextColumn, loader::load_csv}, linear::{multiple_linear::MultipleLinearRegression, simple_linear::LinearRegression}, metrics::classification::labels::class_label, model::{
        callback::{Control, EpochInfo},
        evaluate::{evaluate_clusters, evaluate_with_names},
        model::{Model, Task},
        penalty::Penalty,
    }, model_selection::{cross_validation::cross_validate_with_names, grid_search::{GridSearch, SearchEvent}, kfold::SplitKind, scoring::Scoring, search_space::SearchSpace}, pipelines::value::{Value, ValueType}, preprocessing::{imputer::{Imputer, ImputerStrategy}, label::{class_numbers, mixed_labels}, one_hot::OneHotEncoder, prepared::{PrepStep, Prepared}, scaler::StandardScaler}, tree::decision_tree::DecisionTree, utils::split::train_test_split,
};
use std::{borrow::Cow, collections::HashMap};

pub const DATASET: &str = "dataset";
pub const X: &str = "x";
/// Les lignes de `x` avant leur prétraitement (GridSearch avec `fold_prep`).
pub const X_RAW: &str = "x_raw";
pub const Y: &str = "y";
pub const X_TRAIN: &str = "x_train";
pub const X_TEST: &str = "x_test";
pub const Y_TRAIN: &str = "y_train";
pub const Y_TEST: &str = "y_test";
pub const MODEL: &str = "model";
pub const REPORT: &str = "report";
pub const SEARCH: &str = "search";
pub const VALIDATION: &str = "validation";
// modèle de regroupement (KMeans → ClusterReport)
pub const CLUSTERER: &str = "clusterer";

pub enum BlockKind {
    LoadCsv {
        path: String,
    },
    SplitTarget {
        target: String,
    },
    // Dataset -> x, sans cible : toutes les colonnes numériques, sauf `label` (une étiquette
    // connue, texte ou nombre, qui ne doit pas entrer dans un regroupement). Pour KMeans,
    // qui n'a rien à prédire. Le fichier doit contenir `label`.
    SelectFeatures {
        label: Option<String>,
    },
    TrainTestSplit {
        test_size: f32,
        seed: Option<u64>,
    },
    Impute {strategy: ImputerStrategy},
    // Dataset -> Dataset : les colonnes texte deviennent des colonnes 0/1.
    // À placer entre LoadCsv et SplitTarget. `target` : la colonne à prédire si elle est
    // texte ; elle n'est pas encodée, sinon la réponse ferait partie des variables.
    OneHotEncode { target: Option<String> },
    StandardScale,
    SimpleLinearRegression,
    KNearestNeighbors {
        k: usize,
    },
    // pénalité sur les poids (voir `Penalty`), pour le oui / non comme pour chaque classe
    LogisticRegression {
        lr: f32,
        epochs: usize,
        tol: Option<f32>,
        penalty: Penalty,
    },
    // Régression ou classification selon `task`. max_depth None : illimitée
    DecisionTree {
        task: Task,
        max_depth: Option<usize>,
        min_samples_split: usize,
    },
    // `Penalty::L2 { alpha }` : Ridge, comme l'ancien réglage `alpha`
    MultipleLinearRegression {
        lr: f32,
        epochs: usize,
        tol: Option<f32>,
        penalty: Penalty,
    },
    // Regroupement k-means : x seulement, pas de cible. Sort un `Clusterer` (port `clusterer`),
    // qu'Evaluate ne peut pas recevoir : le graphe refuse le lien.
    KMeans {
        k: usize,
        max_iter: usize,
        n_init: usize,
        seed: u64,
    },
    // Rapport d'un regroupement (inertie, silhouette, taille des groupes) sur les lignes `x`,
    // sans cible : l'équivalent d'Evaluate pour KMeans. Sort un `ClusterReport`.
    ClusterReport,
    // Recherche sur grille + validation croisée (plis mélangés ; `split` :
    // k-fold, stratifié, ou automatique selon la tâche). À brancher sur x_train / y_train : le test
    // reste pour l'évaluation finale. Sort le meilleur modèle ré-entraîné
    // sur tout le train (même sortie `model` que les autres blocs modèle)
    // et le bilan de la recherche (`search`).
    GridSearch {
        space: SearchSpace,
        split: SplitKind,
        n_splits: usize,
        // None : R² pour la régression, accuracy pour la classification
        scoring: Option<Scoring>,
        seed: u64,
        // Prétraitement recalculé dans chaque pli, sur ses lignes d'entraînement.
        // S'il y en a, les plis lisent l'entrée `x_raw` (lignes non préparées) ;
        // le ré-entraînement final garde `x`, préparé comme les lignes de test.
        fold_prep: Vec<PrepStep>,
    },
    // Validation croisée d'UN modèle aux réglages fixes : `space` ne contient
    // qu'une valeur par réglage. Estime un score (sortie `validation`), sans
    // produire de modèle à évaluer.
    CrossValidate {
        space: SearchSpace,
        split: SplitKind,
        n_splits: usize,
        scoring: Option<Scoring>,
        seed: u64,
        // Comme pour GridSearch, mais sans ré-entraînement : `x` est l'entrée
        // non préparée.
        fold_prep: Vec<PrepStep>,
    },
    Evaluate,
}

/// Ce qu'un bloc raconte pendant qu'il tourne (`BlockKind::run_with_events`).
pub enum BlockEvent {
    /// Une epoch d'entraînement (blocs modèle, ré-entraînement final de GridSearch).
    /// `Control::Stop` arrête cet entraînement ; le bloc rend le modèle tel quel.
    Epoch(EpochInfo),
    /// Progression d'un bloc qui enchaîne plusieurs entraînements (GridSearch,
    /// CrossValidate) : `done` sur `total` sont faits, le suivant va commencer.
    /// - GridSearch : quand `done == total`, il ne reste que le ré-entraînement
    ///   final (réponse ignorée). `Control::Stop` arrête la recherche et garde le
    ///   meilleur candidat déjà évalué (voir `SearchEvent::Training`).
    /// - CrossValidate : un événement avant chaque pli, aucun après le dernier.
    ///   `Control::Stop` garde les plis terminés (voir `cross_validate_detailed`).
    /// - KMeans : un événement avant chaque essai (départ k-means++), aucun après le
    ///   dernier. `Control::Stop` garde le meilleur des essais terminés (au moins un, sinon
    ///   `Cancelled` ; voir `KMeans::fit_with_progress`).
    Progress { done: usize, total: usize },
}

pub struct Port {
    pub name: &'static str,
    pub value_type: ValueType,
}

impl BlockKind {
    pub fn name(&self) -> &'static str {
        match self {
            BlockKind::LoadCsv { .. } => "LoadCsv",
            BlockKind::Impute { .. } => "Imputer",
            BlockKind::OneHotEncode { .. } => "OneHotEncoder",
            BlockKind::SplitTarget { .. } => "SplitTarget",
            BlockKind::SelectFeatures { .. } => "SelectFeatures",
            BlockKind::TrainTestSplit { .. } => "TrainTestSplit",
            BlockKind::StandardScale => "Scaler",
            BlockKind::SimpleLinearRegression => "LinearRegression",
            BlockKind::MultipleLinearRegression { .. } => "MultipleLinearRegression",
            BlockKind::KNearestNeighbors { .. } => "KNearestNeighbors",
            BlockKind::DecisionTree { .. } => "DecisionTree",
            BlockKind::LogisticRegression { .. } => "LogisticRegression",
            BlockKind::GridSearch { .. } => "GridSearch",
            BlockKind::CrossValidate { .. } => "CrossValidate",
            BlockKind::KMeans { .. } => "KMeans",
            BlockKind::ClusterReport => "ClusterReport",
            BlockKind::Evaluate => "Evaluate",
        }
    }

    pub fn inputs(&self) -> Vec<Port> {
        match self {
            BlockKind::GridSearch { fold_prep, .. } if !fold_prep.is_empty() => vec![
                Port {
                    name: X,
                    value_type: ValueType::Features,
                },
                Port {
                    name: X_RAW,
                    value_type: ValueType::Features,
                },
                Port {
                    name: Y,
                    value_type: ValueType::Target,
                },
            ],
            BlockKind::LoadCsv { .. } => vec![],
            BlockKind::SplitTarget { .. } | BlockKind::OneHotEncode { .. } | BlockKind::SelectFeatures { .. } => vec![Port {
                name: DATASET,
                value_type: ValueType::Dataset,
            }],

            BlockKind::TrainTestSplit { .. } => vec![
                Port {
                    name: X,
                    value_type: ValueType::Features,
                },
                Port {
                    name: Y,
                    value_type: ValueType::Target,
                },
            ],

            BlockKind::StandardScale | BlockKind::Impute { .. } | BlockKind::KMeans { .. } => vec![Port {
                name: X,
                value_type: ValueType::Features,
            }],

            BlockKind::ClusterReport => vec![
                Port {
                    name: CLUSTERER,
                    value_type: ValueType::Clusterer,
                },
                Port {
                    name: X,
                    value_type: ValueType::Features,
                },
            ],

            BlockKind::SimpleLinearRegression
            | BlockKind::MultipleLinearRegression { .. }
            | BlockKind::LogisticRegression { .. }
            | BlockKind::KNearestNeighbors { .. }
            | BlockKind::DecisionTree { .. }
            | BlockKind::GridSearch { .. }
            | BlockKind::CrossValidate { .. } => vec![
                Port {
                    name: X,
                    value_type: ValueType::Features,
                },
                Port {
                    name: Y,
                    value_type: ValueType::Target,
                },
            ],
            BlockKind::Evaluate => vec![
                Port {
                    name: MODEL,
                    value_type: ValueType::Model,
                },
                Port {
                    name: X,
                    value_type: ValueType::Features,
                },
                Port {
                    name: Y,
                    value_type: ValueType::Target,
                },
            ],
        }
    }

    pub fn outputs(&self) -> Vec<Port> {
        match self {
            BlockKind::LoadCsv { .. } | BlockKind::OneHotEncode { .. } => vec![Port {
                name: DATASET,
                value_type: ValueType::Dataset,
            }],
            BlockKind::SplitTarget { .. } => vec![
                Port {
                    name: X,
                    value_type: ValueType::Features,
                },
                Port {
                    name: Y,
                    value_type: ValueType::Target,
                },
            ],
            BlockKind::TrainTestSplit { .. } => vec![
                Port {
                    name: X_TRAIN,
                    value_type: ValueType::Features,
                },
                Port {
                    name: X_TEST,
                    value_type: ValueType::Features,
                },
                Port {
                    name: Y_TRAIN,
                    value_type: ValueType::Target,
                },
                Port {
                    name: Y_TEST,
                    value_type: ValueType::Target,
                },
            ],
            BlockKind::StandardScale | BlockKind::Impute { .. } | BlockKind::SelectFeatures { .. } => vec![Port {
                name: X,
                value_type: ValueType::Features,
            }],
            BlockKind::SimpleLinearRegression
            | BlockKind::MultipleLinearRegression { .. }
            | BlockKind::LogisticRegression { .. }
                |BlockKind::KNearestNeighbors { .. }
                | BlockKind::DecisionTree { .. }
             => {
                vec![Port {
                    name: MODEL,
                    value_type: ValueType::Model,
                }]
            }
            BlockKind::GridSearch { .. } => vec![
                Port {
                    name: MODEL,
                    value_type: ValueType::Model,
                },
                Port {
                    name: SEARCH,
                    value_type: ValueType::Search,
                },
            ],
            BlockKind::CrossValidate { .. } => vec![Port {
                name: VALIDATION,
                value_type: ValueType::Validation,
            }],
            BlockKind::Evaluate => vec![Port {
                name: REPORT,
                value_type: ValueType::Report,
            }],
            BlockKind::KMeans { .. } => vec![Port {
                name: CLUSTERER,
                value_type: ValueType::Clusterer,
            }],
            BlockKind::ClusterReport => vec![Port {
                name: REPORT,
                value_type: ValueType::ClusterReport,
            }],
        }
    }

    /// Exécute le bloc ; `on_epoch` reçoit les epochs d'entraînement (la
    /// progression de GridSearch et CrossValidate est ignorée : voir `run_with_events`).
    pub fn run(
        &self,
        inputs: &HashMap<&'static str, &Value>,
        on_epoch: &mut dyn FnMut(EpochInfo) -> Control,
    ) -> Result<HashMap<&'static str, Value>, ForgeError> {
        self.run_with_events(inputs, &mut |event| match event {
            BlockEvent::Epoch(info) => on_epoch(info),
            BlockEvent::Progress { .. } => Control::Continue,
        })
    }

    /// Exécute le bloc en racontant ses epochs et sa progression, sur tous les cœurs.
    pub fn run_with_events(
        &self,
        inputs: &HashMap<&'static str, &Value>,
        on_event: &mut dyn FnMut(BlockEvent) -> Control,
    ) -> Result<HashMap<&'static str, Value>, ForgeError> {
        self.run_with_parallelism(inputs, Parallelism::default(), on_event)
    }

    /// Comme `run_with_events` ; `parallelism` borne les threads des blocs qui enchaînent
    /// des entraînements indépendants (GridSearch, CrossValidate, les essais de KMeans).
    /// Les sorties n'en dépendent pas ; les événements restent envoyés sur le thread appelant.
    pub fn run_with_parallelism(
        &self,
        inputs: &HashMap<&'static str, &Value>,
        parallelism: Parallelism,
        on_event: &mut dyn FnMut(BlockEvent) -> Control,
    ) -> Result<HashMap<&'static str, Value>, ForgeError> {
        match self {
            BlockKind::LoadCsv { path } => {
                let dataset = load_csv(path)?;
                Ok(HashMap::from([(DATASET, Value::Dataset(dataset))]))
            }

            BlockKind::SplitTarget { target } => {
                let dataset = input(inputs, DATASET)?.as_dataset()?;
                // une cible texte devient des numéros de classe, avec leurs noms
                let (x, y, names) = dataset.split_labels(target)?;
                Ok(HashMap::from([
                    (X, Value::Features(x)),
                    (Y, Value::target(y, names)),
                ]))
            }

            BlockKind::SelectFeatures { label } => {
                let dataset = input(inputs, DATASET)?.as_dataset()?;
                Ok(HashMap::from([(X, Value::Features(features_without(dataset, label.as_deref())?))]))
            }

            BlockKind::TrainTestSplit { test_size, seed } => {
                let x = input(inputs, X)?.as_features()?;
                let target = input(inputs, Y)?;
                let (y, names) = (target.as_target()?, target.class_names().to_vec());

                let (x_train, x_test, y_train, y_test) = train_test_split(x, y, *test_size, *seed)?;
                Ok(HashMap::from([
                    (X_TRAIN, Value::Features(x_train)),
                    (X_TEST, Value::Features(x_test)),
                    (Y_TRAIN, Value::target(y_train, names.clone())),
                    (Y_TEST, Value::target(y_test, names)),
                ]))
            }

            BlockKind::StandardScale => {
                let x = input(inputs, X)?.as_features()?;

                // normalise toutes les lignes, avant la séparation train / test
                let mut scaler = StandardScaler::new();
                scaler.fit(x)?;
                let x_scaled = scaler.transform(x)?;

                Ok(HashMap::from([(X, Value::Features(x_scaled))]))
            }

            BlockKind::Impute { strategy } => {
                let x = input(inputs, X)?.as_features()?;
                let mut imputer = Imputer::new(*strategy);
                imputer.fit(x)?;
                let x_impute = imputer.transform(x)?;

                Ok(HashMap::from([(X, Value::Features(x_impute))]))

            }

            BlockKind::OneHotEncode { target } => {
                let dataset = input(inputs, DATASET)?.as_dataset()?;
                let columns: Vec<TextColumn> =
                    dataset.text_columns().iter().filter(|c| target.as_deref() != Some(c.name())).cloned().collect();

                // pas de colonne texte : rien à encoder, le dataset passe tel quel
                if columns.is_empty() {
                    return Ok(HashMap::from([(DATASET, Value::Dataset(dataset.clone()))]));
                }

                // apprend les catégories sur toutes les lignes, avant la séparation
                // train / test (même place que l'Imputer et le Scaler)
                let mut encoder = OneHotEncoder::new();
                encoder.fit(&columns)?;
                let encoded = encoder.transform_dataset(dataset)?;

                Ok(HashMap::from([(DATASET, Value::Dataset(encoded))]))
            }

            BlockKind::SimpleLinearRegression => {
                let x = input(inputs, X)?.as_features()?;
                let y = target_for(inputs, Task::Regression)?;

                let mut model = LinearRegression::new();
                model.fit_with_callback(x, y, &mut |info| on_event(BlockEvent::Epoch(info)))?;

                Ok(HashMap::from([(MODEL, Value::Model(Box::new(model)))]))
            }

            BlockKind::MultipleLinearRegression { lr, epochs, tol, penalty } => {
                let x = input(inputs, X)?.as_features()?;
                let y = target_for(inputs, Task::Regression)?;

                let mut model = MultipleLinearRegression::new(*lr, *epochs).with_penalty(*penalty);
                if let Some(t) = tol {
                    model = model.with_tolerance(*t);
                }
                model.fit_with_callback(x, y, &mut |info| on_event(BlockEvent::Epoch(info)))?;

                Ok(HashMap::from([(MODEL, Value::Model(Box::new(model)))]))
            }

            BlockKind::LogisticRegression { lr, epochs, tol, penalty } => {
                let x = input(inputs, X)?.as_features()?;
                let y = input(inputs, Y)?.as_target()?;

                let mut model = LogisticRegression::new(*lr, *epochs).with_penalty(*penalty);
                if let Some(t) = tol {
                    model = model.with_tolerance(*t)
                }
                model.fit_with_callback(x, y, &mut |info| on_event(BlockEvent::Epoch(info)))?;

                Ok(HashMap::from([(MODEL, Value::model(Box::new(model), class_names(inputs)?))]))
            }

            BlockKind::KNearestNeighbors { k } =>{
                let x  = input(inputs, X)?.as_features()?;
                let y = input(inputs, Y)?.as_target()?;

                let mut model = KNearestNeighbors::new(*k);
                model.fit(x, y)?;

                Ok(HashMap::from([(MODEL, Value::model(Box::new(model), class_names(inputs)?))]))
            }

            BlockKind::DecisionTree { task, max_depth, min_samples_split } => {
                let x = input(inputs, X)?.as_features()?;
                let y = target_for(inputs, *task)?;

                let mut model = DecisionTree::new(*task).with_min_samples_split(*min_samples_split);
                if let Some(d) = max_depth {
                    model = model.with_max_depth(*d);
                }
                model.fit(x, y)?;

                Ok(HashMap::from([(MODEL, Value::model(Box::new(model), class_names(inputs)?))]))
            }

            BlockKind::GridSearch { space, split, n_splits, scoring, seed, fold_prep } => {
                let x = input(inputs, X)?.as_features()?;
                let y = target_for(inputs, space.task())?;

                let names = class_names(inputs)?;

                split.check_task(space.task())?;
                let x_folds = if fold_prep.is_empty() { x } else { input(inputs, X_RAW)?.as_features()? };
                // le modèle final est ré-entraîné ici, sur `x` et non sur les lignes des plis
                let mut search = GridSearch::new(space.param_grid(), |p| prepared(fold_prep, space.build(p)?))
                    .with_cv(split.cv(*n_splits, *seed))
                    .with_class_names(&names)
                    .with_refit(false)
                    .with_parallelism(parallelism);
                if let Some(s) = scoring {
                    search = search.with_scoring(*s);
                }
                // progression avant chaque entraînement de pli, puis les epochs
                // du ré-entraînement final
                let result = search.fit_with_events(x_folds, y, &mut |event| match event {
                    SearchEvent::Training { done, total } => on_event(BlockEvent::Progress { done, total }),
                    SearchEvent::Epoch(info) => on_event(BlockEvent::Epoch(info)),
                })?;
                let mut model = space.build(&result.report.best_params)?;
                model.fit_with_callback(x, y, &mut |info| on_event(BlockEvent::Epoch(info)))?;

                Ok(HashMap::from([
                    (MODEL, Value::model(model, names)),
                    (SEARCH, Value::Search(result.report)),
                ]))
            }

            BlockKind::CrossValidate { space, split, n_splits, scoring, seed, fold_prep } => {
                let x = input(inputs, X)?.as_features()?;
                let y = target_for(inputs, space.task())?;

                split.check_task(space.task())?;
                let params = space.single()?;
                let report = cross_validate_with_names(
                    || prepared(fold_prep, space.build(&params)?),
                    x,
                    y,
                    &split.cv(*n_splits, *seed),
                    *scoring,
                    input(inputs, Y)?.class_names(),
                    &mut |done, total| on_event(BlockEvent::Progress { done, total }),
                    parallelism,
                )?;

                Ok(HashMap::from([(VALIDATION, Value::Validation(report))]))
            }

            BlockKind::KMeans { k, max_iter, n_init, seed } => {
                let x = input(inputs, X)?.as_features()?;
                let mut model = KMeans::new(*k).with_max_iter(*max_iter).with_n_init(*n_init).with_seed(*seed).with_parallelism(parallelism);
                // un événement avant chaque essai ; `Control::Stop` garde le meilleur essai fini
                model.fit_with_progress(x, &mut |done, total| on_event(BlockEvent::Progress { done, total }))?;
                Ok(HashMap::from([(CLUSTERER, Value::Clusterer(Box::new(model)))]))
            }

            BlockKind::ClusterReport => {
                let model = input(inputs, CLUSTERER)?.as_clusterer()?;
                let x = input(inputs, X)?.as_features()?;
                Ok(HashMap::from([(REPORT, Value::ClusterReport(evaluate_clusters(model, x)?))]))
            }

            BlockKind::Evaluate => {
                let model = input(inputs, MODEL)?.as_model()?;
                let x = input(inputs, X)?.as_features()?;
                target_for(inputs, model.task())?;

                // les numéros du modèle, pas ceux de la cible : venue d'un autre fichier,
                // elle peut numéroter les mêmes noms autrement
                let names = input(inputs, MODEL)?.class_names();
                let y = labels_for_model(names, input(inputs, Y)?)?;
                let report = evaluate_with_names(model, x, &y, names)?;

                Ok(HashMap::from([(REPORT, Value::Report(report))]))
            }
        }
    }
}

// Récupère le colis branché sur une entrée, ou MissingInput s'il n'y en a pas
fn input<'a>(
    inputs: &HashMap<&'static str, &'a Value>,
    name: &'static str,
) -> Result<&'a Value, ForgeError> {
    inputs
        .get(name)
        .copied()
        .ok_or_else(|| ForgeError::MissingInput {
            context: "BlockKind::run",
            port: name.to_string(),
        })
}

// Les colonnes numériques d'un dataset, sauf `label` s'il y en a un (il doit exister, en
// texte ou en nombre)
fn features_without(dataset: &crate::input_treat::dataset::Dataset, label: Option<&str>) -> Result<Vec<Vec<f32>>, ForgeError> {
    const CONTEXT: &str = "BlockKind::select_features";
    let skip = match label {
        Some(name) if dataset.text_column(name).is_ok() => None,
        Some(name) => Some(dataset.column_index(name)?),
        None => None,
    };
    let keep: Vec<usize> = (0..dataset.n_cols()).filter(|&j| Some(j) != skip).collect();
    if keep.is_empty() {
        return Err(ForgeError::EmptyData { context: CONTEXT });
    }
    Ok(dataset.rows().iter().map(|r| keep.iter().map(|&j| r[j]).collect()).collect())
}

// La cible d'un modèle. Une cible texte n'a que des numéros de classe, sans ordre ni
// distance : une régression les apprendrait sans erreur, pour rien.
fn target_for<'a>(inputs: &HashMap<&'static str, &'a Value>, task: Task) -> Result<&'a [f32], ForgeError> {
    let value = input(inputs, Y)?;
    if task == Task::Regression && !value.class_names().is_empty() {
        return Err(ForgeError::InvalidConfig {
            context: "BlockKind::target",
            reason: "the target is text : it needs a classification model, not a regression".to_string(),
        });
    }
    value.as_target()
}

// Les noms des classes de la cible branchée, à garder avec le modèle entraîné dessus
fn class_names(inputs: &HashMap<&'static str, &Value>) -> Result<Vec<String>, ForgeError> {
    Ok(input(inputs, Y)?.class_names().to_vec())
}

// Les étiquettes de `target`, avec les numéros de classe du modèle : c'est le nom qui fait le
// lien. Toute la cible est vérifiée, même un nom absent des lignes évaluées : sinon la même
// pipeline passerait ou non selon la graine de la séparation.
fn labels_for_model<'a>(model_names: &[String], target: &'a Value) -> Result<Cow<'a, [f32]>, ForgeError> {
    const CONTEXT: &str = "BlockKind::evaluate";
    let (y, names) = (target.as_target()?, target.class_names());
    if names == model_names {
        return Ok(Cow::Borrowed(y));
    }
    if names.is_empty() {
        return Err(y.first().map_or(ForgeError::EmptyData { context: CONTEXT }, |label| mixed_labels(CONTEXT, model_names, label)));
    }
    if model_names.is_empty() {
        return Err(mixed_labels(CONTEXT, model_names, &names[0]));
    }
    // numéro dans la cible -> numéro dans le modèle
    let numbers = class_numbers(CONTEXT, model_names, names)?;
    y.iter()
        .map(|&v| {
            let class = class_label(CONTEXT, v)?;
            let number = if class < 0.0 { None } else { numbers.get(class as usize) };
            number.copied().ok_or_else(|| ForgeError::ClassLabel { context: CONTEXT, problem: LabelProblem::Unnamed { class, names: names.len() } })
        })
        .collect()
}

// Le modèle d'un pli, avec son prétraitement s'il y en a un
fn prepared(steps: &[PrepStep], model: Box<dyn Model>) -> Result<Box<dyn Model>, ForgeError> {
    Ok(if steps.is_empty() { model } else { Box::new(Prepared::new(steps, model)) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::Clusterer;
    use crate::input_treat::dataset::{Dataset, TextColumn};
    use crate::input_treat::loader::parse_csv;
    use crate::model::evaluate::{ClusteringReport, EvaluationReport};
    use crate::model_selection::{cross_validation::{CrossValidationReport, cross_validate}, grid_search::{GridSearchReport, Params}};

    // Lance un bloc sans s'occuper des epochs
    fn run(
        kind: &BlockKind,
        inputs: &HashMap<&'static str, &Value>,
    ) -> Result<HashMap<&'static str, Value>, ForgeError> {
        kind.run(inputs, &mut |_| Control::Continue)
    }

    // ---------- données de test : y = 2x + 1 sur 10 points ----------

    fn xs() -> Vec<Vec<f32>> {
        (0..10).map(|i| vec![i as f32]).collect()
    }

    fn ys() -> Vec<f32> {
        (0..10).map(|i| 2.0 * i as f32 + 1.0).collect()
    }

    fn trained_model() -> Box<dyn Model> {
        let mut model = LinearRegression::new();
        model.fit(&xs(), &ys()).unwrap();
        Box::new(model)
    }

    // Un colis valide pour chaque type de port
    fn sample(value_type: ValueType) -> Value {
        match value_type {
            ValueType::Dataset => {
                let rows = xs().iter().zip(ys()).map(|(x, y)| vec![x[0], y]).collect();
                Value::Dataset(Dataset::new(vec!["x".to_string(), "y".to_string()], rows).unwrap())
            }
            ValueType::Features => Value::Features(xs()),
            ValueType::Target => Value::Target(ys()),
            ValueType::Model => Value::Model(trained_model()),
            ValueType::Clusterer => {
                let mut model = KMeans::new(2);
                model.fit(&xs()).unwrap();
                Value::Clusterer(Box::new(model))
            }
            ValueType::ClusterReport => Value::ClusterReport(ClusteringReport { inertia: 0.0, silhouette: None, sizes: vec![], clusters: vec![] }),
            ValueType::Report => Value::Report(EvaluationReport::Regression {
                r2: 1.0,
                mae: 0.0,
                rmse: 0.0,
                predictions: vec![],
            }),
            ValueType::Validation => Value::Validation(CrossValidationReport {
                scoring: Scoring::R2,
                split: SplitKind::KFold,
                n_splits: 3,
                folds: vec![],
                mean: 1.0,
                std: 0.0,
                stopped_early: false,
            }),
            ValueType::Search => Value::Search(GridSearchReport {
                scoring: Scoring::R2,
                split: SplitKind::KFold,
                n_splits: 3,
                candidates: vec![],
                n_candidates: 0,
                stopped_early: false,
                best_index: 0,
                best_params: Params::new(),
                best_score: 1.0,
            }),
        }
    }

    // Tous les blocs qui ne lisent pas de fichier
    fn blocks_without_file() -> Vec<BlockKind> {
        vec![
            BlockKind::SplitTarget {
                target: "y".to_string(),
            },
            BlockKind::TrainTestSplit {
                test_size: 0.2,
                seed: Some(42),
            },
            BlockKind::StandardScale,
            BlockKind::SimpleLinearRegression,
            BlockKind::MultipleLinearRegression {
                lr: 0.01,
                epochs: 1_000,
                tol: None,
                penalty: Penalty::None
            },
            BlockKind::LogisticRegression {
                lr: 0.1,
                epochs: 1_000,
                tol: None,
                penalty: Penalty::None,
            },
            BlockKind::Impute { strategy: ImputerStrategy::Mean },
            BlockKind::OneHotEncode { target: None },
            BlockKind::KNearestNeighbors { k: 3 },
            BlockKind::DecisionTree { task: Task::Regression, max_depth: Some(3), min_samples_split: 2 },
            BlockKind::GridSearch { fold_prep: vec![],
                space: SearchSpace::MultipleLinearRegression {
                    lr: vec![0.01],
                    epochs: vec![1_000],
                    alpha: vec![0.0, 0.1],
                    l1_ratio: None,
                    tol: None,
                },
                split: SplitKind::Auto,
                n_splits: 3,
                scoring: None,
                seed: 42,
            },
            cross_validate_ridge(SplitKind::Auto),
            BlockKind::Evaluate,
        ]
    }

    // ---------- validation croisée ----------

    fn cross_validate_ridge(split: SplitKind) -> BlockKind {
        BlockKind::CrossValidate { fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression { lr: vec![0.01], epochs: vec![500], alpha: vec![0.0], l1_ratio: None, tol: None },
            split,
            n_splits: 3,
            scoring: Some(Scoring::Mae),
            seed: 42,
        }
    }

    fn cross_validate_knn(split: SplitKind, k: Vec<usize>) -> BlockKind {
        BlockKind::CrossValidate { fold_prep: vec![], space: SearchSpace::KNearestNeighbors { k }, split, n_splits: 5, scoring: None, seed: 42 }
    }

    // 30 lignes, 10 de classe 1 (x >= 20)
    fn rare_ones() -> (Value, Value) {
        let x = (0..30).map(|i| vec![i as f32]).collect();
        let y = (0..30).map(|i| if i >= 20 { 1.0 } else { 0.0 }).collect();
        (Value::Features(x), Value::Target(y))
    }

    #[test]
    fn cross_validate_block_matches_the_function_and_sends_one_progress_per_fold() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let mut progress = Vec::new();
        let out = cross_validate_ridge(SplitKind::Auto)
            .run_with_events(&HashMap::from([(X, &x), (Y, &y)]), &mut |e| {
                match e {
                    BlockEvent::Progress { done, total } => progress.push((done, total)),
                    BlockEvent::Epoch(_) => panic!("les passes des plis ne sont pas envoyées"),
                }
                Control::Continue
            })
            .unwrap();
        assert_eq!(progress, vec![(0, 3), (1, 3), (2, 3)]);

        let report = out[VALIDATION].as_validation().unwrap();
        assert_eq!(report.split, SplitKind::KFold);
        let by_hand = cross_validate(
            || Ok(Box::new(MultipleLinearRegression::new(0.01, 500)) as Box<dyn Model>),
            &xs(),
            &ys(),
            &SplitKind::KFold.cv(3, 42),
            Some(Scoring::Mae),
        )
        .unwrap();
        assert_eq!(report.folds.iter().map(|f| f.score).collect::<Vec<_>>(), by_hand.fold_scores);
        assert_eq!((report.mean, report.std), (by_hand.mean, by_hand.std));
    }

    #[test]
    fn cross_validate_block_split_choice_changes_the_class_shares() {
        let (x, y) = rare_ones();
        let shares = |split| {
            let out = run(&cross_validate_knn(split, vec![3]), &HashMap::from([(X, &x), (Y, &y)])).unwrap();
            let report = out[VALIDATION].as_validation().unwrap();
            (report.split, report.folds.iter().map(|f| f.positive_share.unwrap()).collect::<Vec<f32>>())
        };
        // stratifié : 2 lignes de classe 1 sur 6 dans chaque pli
        let (split, stratified) = shares(SplitKind::Stratified);
        assert_eq!(split, SplitKind::Stratified);
        assert!(stratified.iter().all(|s| (s - 1.0 / 3.0).abs() < 1e-6), "{stratified:?}");
        assert_eq!(shares(SplitKind::Auto), (SplitKind::Stratified, stratified));
        // k-fold : les parts varient d'un pli à l'autre
        let (split, kfold) = shares(SplitKind::KFold);
        assert_eq!(split, SplitKind::KFold);
        assert!(kfold.iter().any(|s| (s - kfold[0]).abs() > 1e-6), "{kfold:?}");
    }

    #[test]
    fn cross_validate_block_rejects_a_grid_and_a_stratified_regression() {
        let (x, y) = rare_ones();
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        for k in [vec![], vec![1, 3]] {
            assert!(matches!(run(&cross_validate_knn(SplitKind::Auto, k), &inputs), Err(ForgeError::InvalidConfig { .. })));
        }
        assert!(matches!(
            run(&cross_validate_ridge(SplitKind::Stratified), &inputs),
            Err(ForgeError::InvalidConfig { context: "SplitKind::check_task", .. })
        ));
    }

    #[test]
    fn grid_search_block_uses_the_chosen_split() {
        let (x, y) = rare_ones();
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let report = |split| {
            let space = SearchSpace::KNearestNeighbors { k: vec![1, 3] };
            let kind = BlockKind::GridSearch { fold_prep: vec![], space, split, n_splits: 5, scoring: None, seed: 42 };
            run(&kind, &inputs).unwrap()[SEARCH].as_search().unwrap().clone()
        };
        assert_eq!(report(SplitKind::KFold).split, SplitKind::KFold);
        // automatique = stratifié pour un classifieur, comme avant l'ajout du choix
        assert_eq!(report(SplitKind::Auto), report(SplitKind::Stratified));

        let space = SearchSpace::MultipleLinearRegression { lr: vec![0.01], epochs: vec![5], alpha: vec![0.0], l1_ratio: None, tol: None };
        let kind = BlockKind::GridSearch { fold_prep: vec![], space, split: SplitKind::Stratified, n_splits: 5, scoring: None, seed: 42 };
        assert!(matches!(run(&kind, &inputs), Err(ForgeError::InvalidConfig { .. })));
    }

    // ---------- cohérence entre ports et run ----------

    #[test]
    fn run_accepts_declared_inputs_and_produces_declared_outputs() {
        for kind in blocks_without_file() {
            // un colis du bon type sur chaque entrée déclarée
            let values: Vec<(&'static str, Value)> = kind
                .inputs()
                .iter()
                .map(|p| (p.name, sample(p.value_type)))
                .collect();
            let inputs: HashMap<&'static str, &Value> =
                values.iter().map(|(name, v)| (*name, v)).collect();

            let outputs = match run(&kind, &inputs) {
                Ok(o) => o,
                Err(e) => panic!("{} : run a échoué : {}", kind.name(), e),
            };

            // exactement les sorties déclarées, avec le bon type
            assert_eq!(outputs.len(), kind.outputs().len(), "{}", kind.name());
            for port in kind.outputs() {
                let value = outputs
                    .get(port.name)
                    .unwrap_or_else(|| panic!("{} : sortie '{}' absente", kind.name(), port.name));
                assert_eq!(
                    value.value_type(),
                    port.value_type,
                    "{} : {}",
                    kind.name(),
                    port.name
                );
            }
        }
    }

    #[test]
    fn port_names_are_unique_within_a_block() {
        for kind in blocks_without_file() {
            let inputs: Vec<&str> = kind.inputs().iter().map(|p| p.name).collect();
            let outputs: Vec<&str> = kind.outputs().iter().map(|p| p.name).collect();

            for (i, name) in inputs.iter().enumerate() {
                assert!(
                    !inputs[..i].contains(name),
                    "{} : entrée '{}' en double",
                    kind.name(),
                    name
                );
            }
            for (i, name) in outputs.iter().enumerate() {
                assert!(
                    !outputs[..i].contains(name),
                    "{} : sortie '{}' en double",
                    kind.name(),
                    name
                );
            }
        }
    }

    // ---------- comportement de chaque bloc ----------

    #[test]
    fn load_csv_reads_a_file() {
        let path = std::env::temp_dir().join("forge_block_load_csv_test.csv");
        std::fs::write(&path, "x,y\n1,3\n2,5\n").unwrap();
        let kind = BlockKind::LoadCsv {
            path: path.to_string_lossy().to_string(),
        };

        let outputs = run(&kind, &HashMap::new()).unwrap();
        let ds = outputs.get(DATASET).unwrap().as_dataset().unwrap();

        assert_eq!(ds.headers(), &["x", "y"]);
        assert_eq!(ds.rows().len(), 2);
    }

    #[test]
    fn split_target_separates_x_and_y() {
        let dataset = sample(ValueType::Dataset);
        let inputs = HashMap::from([(DATASET, &dataset)]);
        let kind = BlockKind::SplitTarget {
            target: "y".to_string(),
        };

        let outputs = run(&kind, &inputs).unwrap();

        assert_eq!(
            outputs.get(X).unwrap().as_features().unwrap(),
            xs().as_slice()
        );
        assert_eq!(
            outputs.get(Y).unwrap().as_target().unwrap(),
            ys().as_slice()
        );
    }

    #[test]
    fn train_test_split_produces_right_sizes() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::TrainTestSplit {
            test_size: 0.2,
            seed: Some(42),
        };

        let outputs = run(&kind, &inputs).unwrap();

        assert_eq!(
            outputs.get(X_TRAIN).unwrap().as_features().unwrap().len(),
            8
        );
        assert_eq!(outputs.get(X_TEST).unwrap().as_features().unwrap().len(), 2);
        assert_eq!(outputs.get(Y_TRAIN).unwrap().as_target().unwrap().len(), 8);
        assert_eq!(outputs.get(Y_TEST).unwrap().as_target().unwrap().len(), 2);
    }

    #[test]
    fn standard_scale_uses_all_rows() {
        // [0, 2] -> moyenne 1, écart-type 1
        let x = Value::Features(vec![vec![0.0], vec![2.0]]);
        let inputs = HashMap::from([(X, &x)]);

        let outputs = run(&BlockKind::StandardScale, &inputs).unwrap();

        let scaled = outputs.get(X).unwrap().as_features().unwrap();
        assert!((scaled[0][0] - -1.0).abs() < 1e-4);
        assert!((scaled[1][0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn regression_then_evaluate_finds_the_line() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);

        for kind in [
            BlockKind::SimpleLinearRegression,
            BlockKind::MultipleLinearRegression {
                lr: 0.01,
                epochs: 10_000,
                tol: None,
                penalty: Penalty::None
            },
        ] {
            let model_out = run(&kind, &inputs).unwrap();
            let model = model_out.get(MODEL).unwrap();

            let eval_inputs = HashMap::from([(MODEL, model), (X, &x), (Y, &y)]);
            let eval_out = run(&BlockKind::Evaluate, &eval_inputs).unwrap();
            let report = eval_out.get(REPORT).unwrap().as_report().unwrap();

            let EvaluationReport::Regression {
                r2,
                mae,
                predictions,
                ..
            } = report
            else {
                panic!("rapport de régression attendu");
            };

            assert!(*r2 > 0.999, "{} : R2 = {}", kind.name(), *r2);
        }
    }

    // ---------- callback d'epoch ----------

    #[test]
    fn multiple_regression_reports_every_epoch() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::MultipleLinearRegression {
            lr: 0.01,
            epochs: 50,
            tol: None,
            penalty: Penalty::None
        };

        let mut count = 0;
        kind.run(&inputs, &mut |_| {
            count += 1;
            Control::Continue
        })
        .unwrap();

        assert_eq!(count, 50);
    }

    #[test]
    fn stop_from_callback_ends_training_early() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::MultipleLinearRegression {
            lr: 0.01,
            epochs: 1_000,
            tol: None,
            penalty: Penalty::None
        };

        let mut count = 0;
        let outputs = kind
            .run(&inputs, &mut |info| {
                count += 1;
                if info.epoch >= 10 {
                    Control::Stop
                } else {
                    Control::Continue
                }
            })
            .unwrap();

        // arrêt à l'epoch 10, et le modèle est quand même produit
        assert_eq!(count, 10);
        assert!(outputs.contains_key(MODEL));
    }

    #[test]
    fn non_training_blocks_never_call_the_callback() {
        let dataset = sample(ValueType::Dataset);
        let inputs = HashMap::from([(DATASET, &dataset)]);
        let kind = BlockKind::SplitTarget {
            target: "y".to_string(),
        };

        let mut count = 0;
        kind.run(&inputs, &mut |_| {
            count += 1;
            Control::Continue
        })
        .unwrap();

        assert_eq!(count, 0);
    }

    // ---------- erreurs ----------

    #[test]
    fn missing_input_returns_error() {
        let kind = BlockKind::SplitTarget {
            target: "y".to_string(),
        };

        let result = run(&kind, &HashMap::new());

        assert!(matches!(
            result,
            Err(ForgeError::MissingInput { ref port, .. }) if port == DATASET
        ));
    }

    #[test]
    fn wrong_value_type_returns_error() {
        // des features branchées là où il faut un dataset
        let x = sample(ValueType::Features);
        let inputs = HashMap::from([(DATASET, &x)]);
        let kind = BlockKind::SplitTarget {
            target: "y".to_string(),
        };

        let result = run(&kind, &inputs);

        assert!(matches!(result, Err(ForgeError::TypeMissMatch { .. })));
    }

    #[test]
    fn unknown_target_column_returns_error() {
        let dataset = sample(ValueType::Dataset);
        let inputs = HashMap::from([(DATASET, &dataset)]);
        let kind = BlockKind::SplitTarget {
            target: "prix".to_string(),
        };

        let result = run(&kind, &inputs);

        assert!(matches!(result, Err(ForgeError::UnknowColumn { .. })));
    }

    // ---------- régression logistique ----------

    // Cible binaire sur les mêmes x (0 à 9) : 1 si x >= 5, sinon 0
    fn binary_ys() -> Vec<f32> {
        (0..10).map(|i| if i >= 5 { 1.0 } else { 0.0 }).collect()
    }

    #[test]
    fn logistic_then_evaluate_gives_classification_report() {
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::LogisticRegression {
            lr: 0.1,
            epochs: 5_000,
            tol: None,
            penalty: Penalty::None,
        };

        let model_out = run(&kind, &inputs).unwrap();
        let model = model_out.get(MODEL).unwrap();

        let eval_inputs = HashMap::from([(MODEL, model), (X, &x), (Y, &y)]);
        let eval_out = run(&BlockKind::Evaluate, &eval_inputs).unwrap();
        let report = eval_out.get(REPORT).unwrap().as_report().unwrap();

        let EvaluationReport::Classification {
            accuracy,
            predictions,
            ..
        } = report
        else {
            panic!("rapport de classification attendu");
        };
        assert_eq!(*accuracy, 1.0, "prédictions : {predictions:?}");
    }

    #[test]
    fn logistic_reports_every_epoch() {
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::LogisticRegression {
            lr: 0.1,
            epochs: 50,
            tol: None,
            penalty: Penalty::None,
        };

        let mut count = 0;
        kind.run(&inputs, &mut |_| {
            count += 1;
            Control::Continue
        })
        .unwrap();

        assert_eq!(count, 50);
    }

    #[test]
    fn logistic_tolerance_stops_early() {
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::LogisticRegression {
            lr: 0.1,
            epochs: 5_000,
            tol: Some(1e-4),
            penalty: Penalty::None,
        };

        let mut count = 0;
        kind.run(&inputs, &mut |_| {
            count += 1;
            Control::Continue
        })
        .unwrap();

        assert!(count < 5_000, "{count} epochs");
    }
        // ---------- KNN ----------

    #[test]
    fn knn_then_evaluate_gives_classification_report() {
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::KNearestNeighbors { k: 3 };

        let model_out = run(&kind, &inputs).unwrap();
        let model = model_out.get(MODEL).unwrap();

        let eval_inputs = HashMap::from([(MODEL, model), (X, &x), (Y, &y)]);
        let eval_out = run(&BlockKind::Evaluate, &eval_inputs).unwrap();
        let report = eval_out.get(REPORT).unwrap().as_report().unwrap();

        let EvaluationReport::Classification { accuracy, predictions, .. } = report else {
            panic!("rapport de classification attendu");
        };
        assert_eq!(*accuracy, 1.0, "prédictions : {predictions:?}");
    }

    #[test]
    fn knn_never_calls_the_epoch_callback() {
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::KNearestNeighbors { k: 3 };

        let mut count = 0;
        kind.run(&inputs, &mut |_| {
            count += 1;
            Control::Continue
        })
        .unwrap();

        assert_eq!(count, 0);
    }

        #[test]
    fn impute_mean_fills_missing_values() {
        // [1, NaN, 3] -> moyenne des valeurs connues = 2
        let x = Value::Features(vec![vec![1.0], vec![f32::NAN], vec![3.0]]);
        let inputs = HashMap::from([(X, &x)]);
        let kind = BlockKind::Impute {
            strategy: ImputerStrategy::Mean,
        };

        let outputs = run(&kind, &inputs).unwrap();

        let filled = outputs.get(X).unwrap().as_features().unwrap();
        assert_eq!(filled, &[vec![1.0], vec![2.0], vec![3.0]]);
    }

    #[test]
    fn impute_median_ignores_outliers() {
        // [1, 2, 1000, NaN] -> médiane 2 (la moyenne vaudrait 334,3)
        let x = Value::Features(vec![vec![1.0], vec![2.0], vec![1000.0], vec![f32::NAN]]);
        let inputs = HashMap::from([(X, &x)]);
        let kind = BlockKind::Impute {
            strategy: ImputerStrategy::Median,
        };

        let outputs = run(&kind, &inputs).unwrap();

        let filled = outputs.get(X).unwrap().as_features().unwrap();
        assert_eq!(filled[3][0], 2.0);
    }

    #[test]
    fn impute_then_scale_leaves_no_nan() {
        // 2 colonnes avec des trous, imputées puis normalisées à la suite
        let x = Value::Features(vec![
            vec![1.0, 10.0],
            vec![f32::NAN, 20.0],
            vec![3.0, f32::NAN],
            vec![5.0, 40.0],
        ]);
        let inputs = HashMap::from([(X, &x)]);
        let kind = BlockKind::Impute {
            strategy: ImputerStrategy::Mean,
        };

        let imputed = run(&kind, &inputs).unwrap();
        let scale_inputs = HashMap::from([(X, imputed.get(X).unwrap())]);
        let scaled = run(&BlockKind::StandardScale, &scale_inputs).unwrap();

        let out = scaled.get(X).unwrap().as_features().unwrap();
        assert!(out.iter().flatten().all(|v| v.is_finite()), "{out:?}");
    }

    #[test]
    fn impute_column_with_only_missing_values_returns_error() {
        let x = Value::Features(vec![vec![1.0, f32::NAN], vec![2.0, f32::NAN]]);
        let inputs = HashMap::from([(X, &x)]);
        let kind = BlockKind::Impute {
            strategy: ImputerStrategy::Mean,
        };

        let result = run(&kind, &inputs);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn impute_never_calls_the_epoch_callback() {
        let x = sample(ValueType::Features);
        let inputs = HashMap::from([(X, &x)]);
        let kind = BlockKind::Impute {
            strategy: ImputerStrategy::Median,
        };

        let mut count = 0;
        kind.run(&inputs, &mut |_| {
            count += 1;
            Control::Continue
        })
        .unwrap();

        assert_eq!(count, 0);
    }

    // ---------- one-hot ----------

    #[test]
    fn one_hot_encode_block_name_and_ports() {
        let kind = BlockKind::OneHotEncode { target: None };

        assert_eq!(kind.name(), "OneHotEncoder");
        assert_eq!(kind.inputs().len(), 1);
        assert_eq!(kind.inputs()[0].name, DATASET);
        assert_eq!(kind.inputs()[0].value_type, ValueType::Dataset);
        assert_eq!(kind.outputs().len(), 1);
        assert_eq!(kind.outputs()[0].name, DATASET);
        assert_eq!(kind.outputs()[0].value_type, ValueType::Dataset);
    }

    #[test]
    fn one_hot_encode_then_split_target() {
        // comme un LoadCsv : surface numérique, ville texte, prix cible
        let dataset = Value::Dataset(
            parse_csv("surface,ville,prix\n50,Paris,300\n80,Lyon,250\n30,Paris,200\n40,,100")
                .unwrap(),
        );
        let inputs = HashMap::from([(DATASET, &dataset)]);

        let encoded = run(&BlockKind::OneHotEncode { target: None }, &inputs).unwrap();
        let ds = encoded.get(DATASET).unwrap().as_dataset().unwrap();
        assert_eq!(ds.headers(), &["surface", "prix", "ville_Lyon", "ville_Paris"]);
        assert!(ds.text_columns().is_empty());

        let split_inputs = HashMap::from([(DATASET, encoded.get(DATASET).unwrap())]);
        let kind = BlockKind::SplitTarget {
            target: "prix".to_string(),
        };
        let outputs = run(&kind, &split_inputs).unwrap();

        assert_eq!(
            outputs.get(X).unwrap().as_features().unwrap(),
            &[
                vec![50.0, 0.0, 1.0],
                vec![80.0, 1.0, 0.0],
                vec![30.0, 0.0, 1.0],
                // ville vide -> zéros
                vec![40.0, 0.0, 0.0],
            ]
        );
        assert_eq!(
            outputs.get(Y).unwrap().as_target().unwrap(),
            &[300.0, 250.0, 200.0, 100.0]
        );
    }

    #[test]
    fn one_hot_encode_without_text_columns_passes_through() {
        let dataset = sample(ValueType::Dataset);
        let inputs = HashMap::from([(DATASET, &dataset)]);

        let outputs = run(&BlockKind::OneHotEncode { target: None }, &inputs).unwrap();

        let ds = outputs.get(DATASET).unwrap().as_dataset().unwrap();
        let original = dataset.as_dataset().unwrap();
        assert_eq!(ds.headers(), original.headers());
        assert_eq!(ds.rows(), original.rows());
        assert!(ds.text_columns().is_empty());
    }

    #[test]
    fn one_hot_encode_text_column_with_only_missing_values_returns_error() {
        let dataset = Value::Dataset(
            Dataset::with_text_columns(
                vec!["y".to_string()],
                vec![vec![1.0], vec![2.0]],
                vec![TextColumn::new(
                    "ville".to_string(),
                    vec![String::new(), String::new()],
                )],
            )
            .unwrap(),
        );
        let inputs = HashMap::from([(DATASET, &dataset)]);

        let result = run(&BlockKind::OneHotEncode { target: None }, &inputs);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn one_hot_encode_wrong_value_type_returns_error() {
        let x = sample(ValueType::Features);
        let inputs = HashMap::from([(DATASET, &x)]);

        let result = run(&BlockKind::OneHotEncode { target: None }, &inputs);

        assert!(matches!(result, Err(ForgeError::TypeMissMatch { .. })));
    }

    #[test]
    fn one_hot_encode_never_calls_the_epoch_callback() {
        let dataset = Value::Dataset(parse_csv("ville,y\nParis,1\nLyon,2").unwrap());
        let inputs = HashMap::from([(DATASET, &dataset)]);

        let mut count = 0;
        BlockKind::OneHotEncode { target: None }
            .run(&inputs, &mut |_| {
                count += 1;
                Control::Continue
            })
            .unwrap();

        assert_eq!(count, 0);
    }

    #[test]
    fn one_hot_encode_constant_column_then_scale_has_no_zero_variance() {
        // "pays" toujours France : aucune colonne 0/1, le Scaler ne voit pas de colonne constante
        let dataset = Value::Dataset(
            parse_csv(
                "surface,ville,pays,prix\n50,Paris,France,300\n80,Lyon,France,250\n30,Paris,France,200\n40,,France,100",
            )
            .unwrap(),
        );
        let inputs = HashMap::from([(DATASET, &dataset)]);

        let encoded = run(&BlockKind::OneHotEncode { target: None }, &inputs).unwrap();
        let ds = encoded.get(DATASET).unwrap().as_dataset().unwrap();
        assert_eq!(ds.headers(), &["surface", "prix", "ville_Lyon", "ville_Paris"]);
        assert!(ds.text_columns().is_empty());

        let split_inputs = HashMap::from([(DATASET, encoded.get(DATASET).unwrap())]);
        let kind = BlockKind::SplitTarget {
            target: "prix".to_string(),
        };
        let split = run(&kind, &split_inputs).unwrap();

        let scale_inputs = HashMap::from([(X, split.get(X).unwrap())]);
        let scaled = run(&BlockKind::StandardScale, &scale_inputs).unwrap();
        let x = scaled.get(X).unwrap().as_features().unwrap();
        assert_eq!(x.len(), 4);
        assert!(x.iter().all(|r| r.len() == 3 && r.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn one_hot_encode_only_constant_text_without_numeric_returns_error() {
        let dataset = Value::Dataset(parse_csv("pays\nFrance\nFrance").unwrap());
        let inputs = HashMap::from([(DATASET, &dataset)]);

        let result = run(&BlockKind::OneHotEncode { target: None }, &inputs);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn one_hot_encode_too_many_categories_returns_error() {
        // identifiant : 60 valeurs différentes, au-delà de la limite par défaut (50)
        let mut csv = String::from("id,y\n");
        for i in 0..60 {
            csv.push_str(&format!("client{i},{i}\n"));
        }
        let dataset = Value::Dataset(parse_csv(&csv).unwrap());
        let inputs = HashMap::from([(DATASET, &dataset)]);

        let result = run(&BlockKind::OneHotEncode { target: None }, &inputs);

        assert!(matches!(
            result,
            Err(ForgeError::TooManyCategories { ref column, count: 60, max: 50, .. }) if column == "id"
        ));
    }

    // ---------- recherche sur grille ----------

    // Enchaîne parse -> SplitTarget -> TrainTestSplit -> GridSearch(x_train, y_train)
    // -> Evaluate(x_test, y_test) ; renvoie le bilan de recherche et le rapport.
    fn grid_search_pipeline(
        csv: &str,
        target: &str,
        kind: &BlockKind,
    ) -> (GridSearchReport, HashMap<&'static str, Value>) {
        let dataset = Value::Dataset(parse_csv(csv).unwrap());
        let split = run(
            &BlockKind::SplitTarget { target: target.to_string() },
            &HashMap::from([(DATASET, &dataset)]),
        )
        .unwrap();
        let tts = run(
            &BlockKind::TrainTestSplit { test_size: 0.25, seed: Some(3) },
            &HashMap::from([(X, split.get(X).unwrap()), (Y, split.get(Y).unwrap())]),
        )
        .unwrap();
        let searched = run(
            kind,
            &HashMap::from([(X, tts.get(X_TRAIN).unwrap()), (Y, tts.get(Y_TRAIN).unwrap())]),
        )
        .unwrap();
        let eval = run(
            &BlockKind::Evaluate,
            &HashMap::from([
                (MODEL, searched.get(MODEL).unwrap()),
                (X, tts.get(X_TEST).unwrap()),
                (Y, tts.get(Y_TEST).unwrap()),
            ]),
        )
        .unwrap();
        let search = searched.get(SEARCH).unwrap();
        assert_eq!(search.value_type(), ValueType::Search);
        (search.as_search().unwrap().clone(), eval)
    }

    // y = 2x + 1 sur 40 lignes, x entre 0 et 3.9
    fn line_csv() -> String {
        let mut csv = String::from("x,y\n");
        for i in 0..40 {
            let x = i as f32 / 10.0;
            csv.push_str(&format!("{x},{}\n", 2.0 * x + 1.0));
        }
        csv
    }

    // deux groupes : x < 20 -> classe 0, x >= 20 -> classe 1
    fn blobs_csv() -> String {
        let mut csv = String::from("x,classe\n");
        for i in 0..40 {
            csv.push_str(&format!("{i},{}\n", if i < 20 { 0 } else { 1 }));
        }
        csv
    }

    #[test]
    fn grid_search_block_name_and_ports() {
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::KNearestNeighbors { k: vec![1] },
            split: SplitKind::Auto,
            n_splits: 3,
            scoring: None,
            seed: 0,
        };
        assert_eq!(kind.name(), "GridSearch");
        let inputs: Vec<(&str, ValueType)> = kind.inputs().iter().map(|p| (p.name, p.value_type)).collect();
        assert_eq!(inputs, vec![(X, ValueType::Features), (Y, ValueType::Target)]);
        let outputs: Vec<(&str, ValueType)> = kind.outputs().iter().map(|p| (p.name, p.value_type)).collect();
        assert_eq!(outputs, vec![(MODEL, ValueType::Model), (SEARCH, ValueType::Search)]);
    }

    #[test]
    fn grid_search_pipeline_regression_ridge() {
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression {
                lr: vec![0.05],
                epochs: vec![2_000],
                alpha: vec![1.0, 0.0, 0.1],
                l1_ratio: None,
                tol: None,
            },
            split: SplitKind::Auto,
            n_splits: 3,
            scoring: None,
            seed: 42,
        };
        let (search, eval) = grid_search_pipeline(&line_csv(), "y", &kind);
        let report = eval.get(REPORT).unwrap().as_report().unwrap();

        assert_eq!(search.scoring, Scoring::R2);
        assert_eq!(search.n_splits, 3);
        assert_eq!(search.candidates.len(), 3);
        assert_eq!(search.best_params.get_f32("alpha").unwrap(), 0.0);
        assert!(search.best_score > 0.99, "{}", search.best_score);

        let EvaluationReport::Regression { r2, predictions, .. } = report else {
            panic!("rapport de régression attendu");
        };
        assert_eq!(predictions.len(), 10);
        assert!(*r2 > 0.99, "R2 test = {r2}");
    }

    #[test]
    fn grid_search_pipeline_regression_with_mae() {
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression {
                lr: vec![0.05],
                epochs: vec![2_000],
                alpha: vec![1.0, 0.0],
                l1_ratio: None,
                tol: None,
            },
            split: SplitKind::Auto,
            n_splits: 4,
            scoring: Some(Scoring::Mae),
            seed: 1,
        };
        let (search, _) = grid_search_pipeline(&line_csv(), "y", &kind);
        assert_eq!(search.scoring, Scoring::Mae);
        // erreur : la plus petite gagne (alpha 0)
        assert_eq!(search.best_index, 1);
        assert!(search.best_score < 0.05, "{}", search.best_score);
    }

    #[test]
    fn grid_search_pipeline_classification_knn() {
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::KNearestNeighbors { k: vec![1, 3, 5] },
            split: SplitKind::Auto,
            n_splits: 3,
            scoring: None,
            seed: 42,
        };
        let (search, eval) = grid_search_pipeline(&blobs_csv(), "classe", &kind);
        let report = eval.get(REPORT).unwrap().as_report().unwrap();

        assert_eq!(search.scoring, Scoring::Accuracy);
        assert_eq!(search.candidates.len(), 3);
        assert!(search.candidates.iter().all(|c| c.error.is_none()));
        assert!(search.best_score >= 0.9, "{}", search.best_score);

        let EvaluationReport::Classification { accuracy, predictions, .. } = report else {
            panic!("rapport de classification attendu");
        };
        assert_eq!(*accuracy, 1.0, "prédictions : {predictions:?}");
    }

    #[test]
    fn grid_search_block_is_deterministic_with_seed() {
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression {
                lr: vec![0.05],
                epochs: vec![100],
                alpha: vec![0.0, 0.5],
                l1_ratio: None,
                tol: None,
            },
            split: SplitKind::Auto,
            n_splits: 3,
            scoring: None,
            seed: 9,
        };
        let (a, _) = grid_search_pipeline(&line_csv(), "y", &kind);
        let (b, _) = grid_search_pipeline(&line_csv(), "y", &kind);
        assert_eq!(a, b);
    }

    #[test]
    fn grid_search_block_reports_only_refit_epochs() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression {
                lr: vec![0.01, 0.02],
                epochs: vec![30],
                alpha: vec![0.0],
                l1_ratio: None,
                tol: None,
            },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: None,
            seed: 0,
        };

        let mut count = 0;
        kind.run(&inputs, &mut |_| {
            count += 1;
            Control::Continue
        })
        .unwrap();

        // 2 candidats x 2 plis x 30 epochs ne sont pas envoyés : seulement le refit
        assert_eq!(count, 30);
    }

    #[test]
    fn grid_search_block_all_candidates_fail_returns_error() {
        // k = 50 > lignes d'entraînement : tous les candidats échouent
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::KNearestNeighbors { k: vec![50, 100] },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: None,
            seed: 0,
        };

        // erreur d'origine du premier candidat (k = 50 trop grand)
        assert!(matches!(
            run(&kind, &inputs),
            Err(ForgeError::InvalidParameter { name: "k", value, .. }) if value == 50.0
        ));
    }

    #[test]
    fn grid_search_block_bad_n_splits_returns_error() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression {
                lr: vec![0.01],
                epochs: vec![10],
                alpha: vec![0.0],
                l1_ratio: None,
                tol: None,
            },
            split: SplitKind::Auto,
            n_splits: 1,
            scoring: None,
            seed: 0,
        };

        // découpage vérifié avant les candidats : erreur d'origine
        assert!(matches!(run(&kind, &inputs), Err(ForgeError::InvalidParameter { name: "n_splits", .. })));
    }

    #[test]
    fn grid_search_block_wrong_task_scoring_returns_error() {
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::KNearestNeighbors { k: vec![1] },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: Some(Scoring::R2),
            seed: 0,
        };

        assert!(matches!(run(&kind, &inputs), Err(ForgeError::InvalidConfig { .. })));
    }

    #[test]
    fn grid_search_block_missing_input_returns_error() {
        let x = sample(ValueType::Features);
        let inputs = HashMap::from([(X, &x)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::KNearestNeighbors { k: vec![1] },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: None,
            seed: 0,
        };

        assert!(matches!(
            run(&kind, &inputs),
            Err(ForgeError::MissingInput { ref port, .. }) if port == Y
        ));
    }

    #[test]
    fn search_output_is_not_a_model() {
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::KNearestNeighbors { k: vec![1, 3] },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: None,
            seed: 0,
        };

        let outputs = run(&kind, &inputs).unwrap();
        assert!(outputs.get(SEARCH).unwrap().as_model().is_err());
        assert!(matches!(
            outputs.get(MODEL).unwrap().as_search(),
            Err(ForgeError::TypeMissMatch { .. })
        ));
    }

    #[test]
    fn grid_search_classification_block_in_generic_contract() {
        // même contrat ports / run que blocks_without_file, version classification
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::LogisticRegression { lr: vec![0.1], epochs: vec![20, 40], alpha: None, l1_ratio: None, tol: None },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: None,
            seed: 0,
        };

        let outputs = run(&kind, &inputs).unwrap();
        assert_eq!(outputs.len(), kind.outputs().len());
        for port in kind.outputs() {
            assert_eq!(outputs.get(port.name).unwrap().value_type(), port.value_type);
        }
        assert_eq!(outputs.get(SEARCH).unwrap().as_search().unwrap().scoring, Scoring::Accuracy);
    }

    // ---------- plus de deux classes ----------

    // 3 classes sur x = 0..9 : 0 (x < 3), 1 (x < 6), 2 sinon
    fn three_class_ys() -> Vec<f32> {
        (0..10).map(|i| (i / 3).min(2) as f32).collect()
    }

    #[test]
    fn knn_evaluate_with_three_classes_gives_a_three_class_report() {
        let x = sample(ValueType::Features);
        let y = Value::Target(three_class_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let model_out = run(&BlockKind::KNearestNeighbors { k: 1 }, &inputs).unwrap();

        let eval_inputs = HashMap::from([(MODEL, model_out.get(MODEL).unwrap()), (X, &x), (Y, &y)]);
        let eval_out = run(&BlockKind::Evaluate, &eval_inputs).unwrap();
        let EvaluationReport::Classification { accuracy, f1, roc, matrix, .. } = eval_out[REPORT].as_report().unwrap() else {
            panic!("rapport de classification attendu");
        };
        assert_eq!((*accuracy, *f1), (1.0, 1.0));
        assert_eq!(matrix.counts, [[3, 0, 0], [0, 3, 0], [0, 0, 4]]);
        assert!(roc.is_none());
    }

    // ---------- cible texte ----------

    // « ville » aide à prédire, « espece » est la cible ; 3 espèces selon x
    fn species() -> Value {
        let mut csv = String::from("x,ville,espece\n");
        for i in 0..30 {
            csv += &format!("{i},{},{}\n", ["Lyon", "Paris"][i % 2], ["tulipe", "lys", "rose"][i / 10]);
        }
        Value::Dataset(parse_csv(&csv).unwrap())
    }

    // encodage, cible, séparation : (x_train, x_test, y_train, y_test)
    fn prepared_species() -> HashMap<&'static str, Value> {
        let encode = BlockKind::OneHotEncode { target: Some("espece".to_string()) };
        let encoded = run(&encode, &HashMap::from([(DATASET, &species())])).unwrap();
        let ds = encoded[DATASET].as_dataset().unwrap();
        // la cible n'est pas devenue des variables
        assert_eq!(ds.headers(), &["x", "ville_Lyon", "ville_Paris"]);
        let split = run(&BlockKind::SplitTarget { target: "espece".to_string() }, &HashMap::from([(DATASET, &encoded[DATASET])])).unwrap();
        assert_eq!(split[Y].class_names(), ["lys", "rose", "tulipe"]);
        let tts = BlockKind::TrainTestSplit { test_size: 0.2, seed: Some(1) };
        run(&tts, &HashMap::from([(X, &split[X]), (Y, &split[Y])])).unwrap()
    }

    #[test]
    fn a_text_target_goes_through_the_pipeline_with_its_names() {
        let data = prepared_species();
        let train = HashMap::from([(X, &data[X_TRAIN]), (Y, &data[Y_TRAIN])]);
        let tree = BlockKind::DecisionTree { task: Task::Classification, max_depth: None, min_samples_split: 2 };
        for kind in [tree, BlockKind::KNearestNeighbors { k: 1 }, BlockKind::LogisticRegression { lr: 0.01, epochs: 50, tol: None, penalty: Penalty::None }] {
            let model = run(&kind, &train).unwrap();
            let eval = HashMap::from([(MODEL, &model[MODEL]), (X, &data[X_TEST]), (Y, &data[Y_TEST])]);
            let out = run(&BlockKind::Evaluate, &eval).unwrap();
            let report = out[REPORT].as_report().unwrap();
            assert_eq!(report.class_name(2.0), Some("tulipe"));
            let EvaluationReport::Classification { matrix, .. } = report else { panic!("rapport de classification attendu") };
            assert_eq!(matrix.classes, [0.0, 1.0, 2.0]);
        }
        let cv = run(&cross_validate_knn(SplitKind::Auto, vec![1]), &train).unwrap();
        assert!(cv[VALIDATION].as_validation().unwrap().folds.iter().all(|f| f.positive_share.is_none()));
    }

    #[test]
    fn a_missing_label_stops_the_split_with_its_row() {
        let ds = Value::Dataset(parse_csv("x,espece\n1,lys\n2,\n3,rose\n").unwrap());
        let r = run(&BlockKind::SplitTarget { target: "espece".to_string() }, &HashMap::from([(DATASET, &ds)]));
        assert!(matches!(r, Err(ForgeError::MissingLabel { ref column, row: 2, .. }) if column == "espece"));
    }

    #[test]
    fn a_text_target_encoded_by_mistake_is_an_error_not_a_leak() {
        // encodeur sans la cible : elle devient des colonnes, et ne peut plus être choisie
        let encoded = run(&BlockKind::OneHotEncode { target: None }, &HashMap::from([(DATASET, &species())])).unwrap();
        let r = run(&BlockKind::SplitTarget { target: "espece".to_string() }, &HashMap::from([(DATASET, &encoded[DATASET])]));
        assert!(matches!(r, Err(ForgeError::UnknowColumn { .. })));
        // la cible est la seule colonne texte : rien à encoder
        let ds = Value::Dataset(parse_csv("x,espece\n1,lys\n2,rose\n").unwrap());
        let kept = run(&BlockKind::OneHotEncode { target: Some("espece".to_string()) }, &HashMap::from([(DATASET, &ds)])).unwrap();
        let kept = kept[DATASET].as_dataset().unwrap();
        assert_eq!((kept.headers(), kept.text_columns().len()), (&["x".to_string()][..], 1));
    }

    #[test]
    fn a_test_file_without_every_class_is_not_scored_with_other_numbers() {
        // deux fichiers : dans le second, sans « lys », rose vaut 0 et tulipe 1
        let target = BlockKind::SplitTarget { target: "espece".to_string() };
        let split = |csv: &str| run(&target, &HashMap::from([(DATASET, &Value::Dataset(parse_csv(csv).unwrap()))])).unwrap();
        let train = split("x,espece\n0,lys\n1,lys\n10,rose\n11,rose\n20,tulipe\n21,tulipe\n");
        let test = split("x,espece\n10.5,rose\n20.5,tulipe\n10.2,rose\n");
        let model = run(&BlockKind::KNearestNeighbors { k: 1 }, &HashMap::from([(X, &train[X]), (Y, &train[Y])])).unwrap();
        let out = run(&BlockKind::Evaluate, &HashMap::from([(MODEL, &model[MODEL]), (X, &test[X]), (Y, &test[Y])])).unwrap();
        let EvaluationReport::Classification { accuracy, matrix, class_names, .. } = out[REPORT].as_report().unwrap() else { panic!() };
        assert_eq!(*accuracy, 1.0);
        // les classes du rapport sont celles du modèle, « lys » compris
        assert_eq!(*class_names, ["lys", "rose", "tulipe"]);
        assert_eq!(matrix.counts, [[0, 0, 0], [0, 2, 0], [0, 0, 1]]);
    }

    #[test]
    fn every_classifier_block_keeps_the_names_of_its_target() {
        let x = Value::Features((0..12).map(|i| vec![i as f32]).collect());
        let names = ["lys", "rose", "tulipe"].map(String::from).to_vec();
        let y = Value::target((0..12).map(|i| (i / 4) as f32).collect(), names.clone());
        for kind in [
            BlockKind::LogisticRegression { lr: 0.1, epochs: 5, tol: None, penalty: Penalty::None },
            BlockKind::KNearestNeighbors { k: 1 },
            BlockKind::DecisionTree { task: Task::Classification, max_depth: None, min_samples_split: 2 },
            BlockKind::GridSearch {
                fold_prep: vec![],
                space: SearchSpace::KNearestNeighbors { k: vec![1] },
                split: SplitKind::Auto,
                n_splits: 2,
                scoring: None,
                seed: 0,
            },
        ] {
            let out = run(&kind, &HashMap::from([(X, &x), (Y, &y)])).unwrap();
            assert_eq!(out[MODEL].class_names(), names, "{}", kind.name());
        }
    }

    #[test]
    fn two_files_get_the_same_report_from_the_pipeline_and_the_library() {
        use crate::model::persist::ModelFile;
        // le second fichier : autre ordre, sans « chat », des espaces et une colonne texte
        let train = parse_csv("x,ville,espece\n0,a,chat\n1,b,chat\n10,a,lys\n11,b,lys\n20,a,rose\n21,b,rose\n").unwrap();
        let test = parse_csv("x,ville,espece\n20.5,,rose\n10.2,z,  lys \n12,a,rose\n").unwrap();

        let (x, y, names) = train.split_labels("espece").unwrap();
        let mut knn = KNearestNeighbors::new(1);
        knn.fit(&x, &y).unwrap();
        let saved = ModelFile::new(&knn, vec!["x".into()]).unwrap().with_class_names(&names).to_json().unwrap();
        let file = ModelFile::from_json(&saved).unwrap();
        let (x, y) = test.split_labels_with("espece", &file.class_names).unwrap();
        let library = evaluate_with_names(&file.build().unwrap(), &x, &y, &file.class_names).unwrap();

        let target = BlockKind::SplitTarget { target: "espece".to_string() };
        let split = |ds: Dataset| run(&target, &HashMap::from([(DATASET, &Value::Dataset(ds))])).unwrap();
        let (train, test) = (split(train), split(test));
        let model = run(&BlockKind::KNearestNeighbors { k: 1 }, &HashMap::from([(X, &train[X]), (Y, &train[Y])])).unwrap();
        let out = run(&BlockKind::Evaluate, &HashMap::from([(MODEL, &model[MODEL]), (X, &test[X]), (Y, &test[Y])])).unwrap();

        for report in [&library, out[REPORT].as_report().unwrap()] {
            let EvaluationReport::Classification { accuracy, matrix, class_names, predictions, .. } = report else { panic!() };
            assert!((accuracy - 2.0 / 3.0).abs() < 1e-6);
            assert_eq!(predictions, &[2.0, 1.0, 1.0]);
            assert_eq!(*class_names, ["chat", "lys", "rose"]);
            assert_eq!(matrix.counts, [[0, 0, 0], [0, 1, 0], [0, 1, 1]]);
        }
    }

    #[test]
    fn test_labels_the_model_cannot_know_are_named_in_the_error() {
        let x = Value::Features(vec![vec![0.0], vec![1.0], vec![2.0]]);
        let named = |names: &[&str]| Value::target(vec![0.0, 1.0, 1.0], names.iter().map(|n| n.to_string()).collect());
        let numeric = Value::Target(vec![0.0, 1.0, 1.0]);
        let reason = |train: &Value, test: &Value| {
            let model = run(&BlockKind::KNearestNeighbors { k: 1 }, &HashMap::from([(X, &x), (Y, train)])).unwrap();
            match run(&BlockKind::Evaluate, &HashMap::from([(MODEL, &model[MODEL]), (X, &x), (Y, test)])) {
                Err(e @ ForgeError::ClassLabel { context: "BlockKind::evaluate", .. }) => e.to_string(),
                Err(e) => panic!("{e}"),
                Ok(_) => panic!("erreur attendue"),
            }
        };
        assert!(reason(&named(&["lys", "rose"]), &named(&["lys", "iris"])).contains("« iris »"));
        assert!(reason(&named(&["lys", "rose"]), &numeric).contains("label 0"));
        assert!(reason(&numeric, &named(&["lys", "rose"])).contains("« lys »"));
    }

    #[test]
    fn folds_use_the_names_of_the_whole_target() {
        // trois classes nommées, mais « tulipe » n'est pas dans les lignes d'entraînement
        let x = Value::Features((0..10).map(|i| vec![i as f32]).collect());
        let y = Value::target((0..10).map(|i| (i % 2) as f32).collect(), ["lys", "rose", "tulipe"].map(String::from).to_vec());
        let out = run(&cross_validate_knn(SplitKind::Auto, vec![1]), &HashMap::from([(X, &x), (Y, &y)])).unwrap();
        assert!(out[VALIDATION].as_validation().unwrap().folds.iter().all(|f| f.positive_share.is_none()));
    }

    #[test]
    fn the_search_uses_the_names_of_the_whole_target() {
        // k = 5 et une seule ligne de classe 1 : jamais prédite. Oui / non : rappel 0 partout ;
        // moyenne sur les classes : au moins 0,5
        let x = Value::Features((0..10).map(|i| vec![i as f32]).collect());
        let y = Value::target((0..10).map(|i| f32::from(u8::from(i % 5 == 0))).collect(), ["lys", "rose", "tulipe"].map(String::from).to_vec());
        let kind = BlockKind::GridSearch {
            fold_prep: vec![],
            space: SearchSpace::KNearestNeighbors { k: vec![5] },
            split: SplitKind::Stratified,
            n_splits: 2,
            scoring: Some(Scoring::Recall),
            seed: 0,
        };
        let out = run(&kind, &HashMap::from([(X, &x), (Y, &y)])).unwrap();
        assert_eq!(out[SEARCH].as_search().unwrap().best_score, 0.5);
    }

    #[test]
    fn two_named_classes_are_searched_and_validated_by_their_average() {
        // la même cible : nombres 0 / 1, puis deux noms. k = 5 ne prédit jamais la classe 1
        let x = Value::Features((0..10).map(|i| vec![i as f32]).collect());
        let labels: Vec<f32> = (0..10).map(|i| f32::from(u8::from(i % 5 == 0))).collect();
        let search = BlockKind::GridSearch {
            fold_prep: vec![],
            space: SearchSpace::KNearestNeighbors { k: vec![5] },
            split: SplitKind::Stratified,
            n_splits: 2,
            scoring: Some(Scoring::Recall),
            seed: 0,
        };
        let numeric = Value::target(labels.clone(), vec![]);
        let named = Value::target(labels, ["Lyon", "Paris"].map(String::from).to_vec());
        let best = |y: &Value| run(&search, &HashMap::from([(X, &x), (Y, y)])).unwrap()[SEARCH].as_search().unwrap().best_score;
        // 0 / 1 : rappel de la classe 1 ; deux noms : moyenne des rappels (1 et 0)
        assert_eq!((best(&numeric), best(&named)), (0.0, 0.5));
        let cv = BlockKind::CrossValidate { fold_prep: vec![], space: SearchSpace::KNearestNeighbors { k: vec![5] }, split: SplitKind::Stratified, n_splits: 2, scoring: Some(Scoring::Recall), seed: 0 };
        let validation = |y: &Value| run(&cv, &HashMap::from([(X, &x), (Y, y)])).unwrap();
        let mean = |y: &Value| validation(y)[VALIDATION].as_validation().unwrap().mean;
        assert_eq!((mean(&numeric), mean(&named)), (0.0, 0.5));
        let shares = |y: &Value| validation(y)[VALIDATION].as_validation().unwrap().folds.iter().map(|f| f.positive_share).collect::<Vec<_>>();
        // la part de « 1 » dans chaque pli n'a de sens que pour un oui / non
        assert!(shares(&numeric).iter().all(Option::is_some) && shares(&named).iter().all(Option::is_none));
    }

    #[test]
    fn a_regression_refuses_a_text_target() {
        let data = prepared_species();
        let train = HashMap::from([(X, &data[X_TRAIN]), (Y, &data[Y_TRAIN])]);
        for kind in [
            BlockKind::SimpleLinearRegression,
            BlockKind::MultipleLinearRegression { lr: 0.01, epochs: 5, tol: None, penalty: Penalty::None },
            BlockKind::DecisionTree { task: Task::Regression, max_depth: None, min_samples_split: 2 },
            cross_validate_ridge(SplitKind::Auto),
            BlockKind::GridSearch {
                fold_prep: vec![],
                space: SearchSpace::MultipleLinearRegression { lr: vec![0.01], epochs: vec![5], alpha: vec![0.0], l1_ratio: None, tol: None },
                split: SplitKind::Auto,
                n_splits: 3,
                scoring: None,
                seed: 0,
            },
        ] {
            assert!(matches!(run(&kind, &train), Err(ForgeError::InvalidConfig { context: "BlockKind::target", .. })), "{}", kind.name());
        }
    }

    #[test]
    fn regression_evaluate_with_large_targets_still_works() {
        // y = 2x + 1 (de 1 à 19) : aucune matrice de confusion en régression
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let model_out = run(&BlockKind::SimpleLinearRegression, &inputs).unwrap();

        let eval_inputs = HashMap::from([(MODEL, model_out.get(MODEL).unwrap()), (X, &x), (Y, &y)]);
        let eval_out = run(&BlockKind::Evaluate, &eval_inputs).unwrap();
        let EvaluationReport::Regression { r2, .. } = eval_out.get(REPORT).unwrap().as_report().unwrap() else {
            panic!("rapport de régression attendu");
        };
        assert!(*r2 > 0.999, "R2 = {r2}");
    }

    #[test]
    fn grid_search_block_accepts_three_classes() {
        let x = sample(ValueType::Features);
        let y = Value::Target(three_class_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        for space in [
            SearchSpace::KNearestNeighbors { k: vec![1, 3] },
            SearchSpace::LogisticRegression { lr: vec![0.1], epochs: vec![10], alpha: None, l1_ratio: None, tol: None },
        ] {
            let kind = BlockKind::GridSearch { fold_prep: vec![], space, split: SplitKind::Auto, n_splits: 2, scoring: None, seed: 0 };
            let out = run(&kind, &inputs).unwrap();
            assert_eq!(out[SEARCH].as_search().unwrap().split, SplitKind::Stratified);
            assert_eq!(out[MODEL].as_model().unwrap().classes(), [0.0, 1.0, 2.0]);
        }
    }

    #[test]
    fn grid_search_block_regression_accepts_non_binary_target() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression { lr: vec![0.01], epochs: vec![200], alpha: vec![0.0], l1_ratio: None, tol: Some(0.0) },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: Some(Scoring::Mae),
            seed: 0,
        };
        assert!(run(&kind, &inputs).is_ok());
    }

    #[test]
    fn grid_search_block_bad_tol_returns_error() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression { lr: vec![0.01], epochs: vec![10], alpha: vec![0.0], l1_ratio: None, tol: Some(-1.0) },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: None,
            seed: 0,
        };
        assert!(matches!(run(&kind, &inputs), Err(ForgeError::InvalidParameter { name: "tol", .. })));
    }

    #[test]
    fn grid_search_block_reports_progress_before_each_fold() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression {
                lr: vec![0.01, 0.02],
                epochs: vec![30],
                alpha: vec![0.0],
                l1_ratio: None,
                tol: None,
            },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: None,
            seed: 0,
        };

        let mut progress = Vec::new();
        let mut epochs = 0;
        kind.run_with_events(&inputs, &mut |e| {
            match e {
                BlockEvent::Progress { done, total } => progress.push((done, total)),
                BlockEvent::Epoch(_) => epochs += 1,
            }
            Control::Continue
        })
        .unwrap();

        assert_eq!(progress, vec![(0, 4), (1, 4), (2, 4), (3, 4), (4, 4)]);
        assert_eq!(epochs, 30);
    }

    #[test]
    fn grid_search_block_stop_on_progress_keeps_the_evaluated_candidates() {
        let x = sample(ValueType::Features);
        let y = Value::Target(binary_ys());
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        // 3 candidats x 2 plis : arrêt avant le 1er pli du 2e candidat
        let kind = BlockKind::GridSearch { fold_prep: vec![],
            space: SearchSpace::KNearestNeighbors { k: vec![1, 2, 3] },
            split: SplitKind::Auto,
            n_splits: 2,
            scoring: None,
            seed: 0,
        };

        let out = kind
            .run_with_events(&inputs, &mut |e| match e {
                BlockEvent::Progress { done: 2, .. } => Control::Stop,
                _ => Control::Continue,
            })
            .unwrap();
        let report = out.get(SEARCH).unwrap().as_search().unwrap();
        assert!(report.stopped_early);
        assert_eq!(report.n_candidates, 3);
        assert_eq!(report.candidates.len(), 1);
        assert!(out.contains_key(MODEL));
    }

    #[test]
    fn non_search_blocks_never_send_progress() {
        let x = sample(ValueType::Features);
        let y = sample(ValueType::Target);
        let inputs = HashMap::from([(X, &x), (Y, &y)]);
        let kind = BlockKind::MultipleLinearRegression { lr: 0.01, epochs: 10, tol: None, penalty: Penalty::None };
        let mut progress = 0;
        kind.run_with_events(&inputs, &mut |e| {
            if let BlockEvent::Progress { .. } = e {
                progress += 1;
            }
            Control::Continue
        })
        .unwrap();
        assert_eq!(progress, 0);
    }

    #[test]
    fn decision_tree_block_feeds_evaluate_for_both_tasks() {
        let x = Value::Features((0..20).map(|i| vec![i as f32]).collect());
        for (task, y) in [
            (Task::Regression, (0..20).map(|i| if i < 10 { 5.0 } else { 9.0 }).collect::<Vec<f32>>()),
            (Task::Classification, (0..20).map(|i| if i < 10 { 0.0 } else { 1.0 }).collect()),
        ] {
            let y = Value::Target(y);
            let kind = BlockKind::DecisionTree { task, max_depth: Some(1), min_samples_split: 2 };
            let out = run(&kind, &HashMap::from([(X, &x), (Y, &y)])).unwrap();
            let report = run(&BlockKind::Evaluate, &HashMap::from([(MODEL, &out[MODEL]), (X, &x), (Y, &y)])).unwrap();
            assert_eq!(report[REPORT].as_report().unwrap().predictions(), y.as_target().unwrap());
        }
    }

    #[test]
    fn grid_search_scores_the_raw_rows_and_refits_on_the_prepared_ones() {
        let raw: Vec<Vec<f32>> = (0..30).map(|i| vec![(i * i) as f32]).collect();
        let y = Value::Target((0..30).map(|i| 2.0 * (i * i) as f32 + 1.0).collect());
        let mut scaler = StandardScaler::new();
        scaler.fit(&raw).unwrap();
        let (x, raw) = (Value::Features(scaler.transform(&raw).unwrap()), Value::Features(raw));
        let space = || SearchSpace::MultipleLinearRegression { lr: vec![0.1], epochs: vec![300], alpha: vec![0.0], l1_ratio: None, tol: None };
        let search = |fold_prep| BlockKind::GridSearch { space: space(), split: SplitKind::KFold, n_splits: 3, scoring: None, seed: 42, fold_prep };

        assert!(search(vec![]).inputs().iter().all(|p| p.name != X_RAW));
        let kind = search(vec![PrepStep::Scale]);
        assert!(kind.inputs().iter().any(|p| p.name == X_RAW));
        let out = run(&kind, &HashMap::from([(X, &x), (X_RAW, &raw), (Y, &y)])).unwrap();
        let cv = BlockKind::CrossValidate { space: space(), split: SplitKind::KFold, n_splits: 3, scoring: None, seed: 42, fold_prep: vec![PrepStep::Scale] };
        let cv = run(&cv, &HashMap::from([(X, &raw), (Y, &y)])).unwrap();
        assert_eq!(out[SEARCH].as_search().unwrap().best_score, cv[VALIDATION].as_validation().unwrap().mean);

        // même modèle final qu'un bloc modèle branché sur les lignes préparées
        let plain = BlockKind::MultipleLinearRegression { lr: 0.1, epochs: 300, tol: None, penalty: Penalty::None };
        let plain = run(&plain, &HashMap::from([(X, &x), (Y, &y)])).unwrap();
        let predict = |v: &Value| v.as_model().unwrap().predict(x.as_features().unwrap()).unwrap();
        assert_eq!(predict(&out[MODEL]), predict(&plain[MODEL]));
    }

    // Deux groupes bien séparés, autour de 0 et de 10
    fn two_groups() -> Vec<Vec<f32>> {
        (0..12).map(|i| vec![if i < 6 { 0.0 } else { 10.0 } + (i % 6) as f32 * 0.3, (i % 3) as f32 * 0.2]).collect()
    }

    #[test]
    fn kmeans_block_needs_only_x_and_cluster_report_describes_it() {
        let kmeans = BlockKind::KMeans { k: 2, max_iter: 100, n_init: 3, seed: 1 };
        assert_eq!(kmeans.inputs().iter().map(|p| p.name).collect::<Vec<_>>(), [X]);
        assert_eq!(BlockKind::ClusterReport.inputs().iter().map(|p| p.name).collect::<Vec<_>>(), [CLUSTERER, X]);
        let x = Value::Features(two_groups());
        let out = run(&kmeans, &HashMap::from([(X, &x)])).unwrap();
        let model = &out[CLUSTERER];
        assert_eq!(model.as_clusterer().unwrap().centers().len(), 2);

        let report = run(&BlockKind::ClusterReport, &HashMap::from([(CLUSTERER, model), (X, &x)])).unwrap();
        let report = report[REPORT].as_cluster_report().unwrap();
        assert_eq!(report.sizes, [6, 6]);
        assert!(report.silhouette.unwrap() > 0.9, "{:?}", report.silhouette);
        assert!(report.inertia > 0.0 && report.clusters.len() == 12);
        // le mauvais genre de modèle : une erreur typée, à l'exécution comme dans le graphe
        let y = Value::Target(vec![0.0; 12]);
        let to_evaluate = run(&BlockKind::Evaluate, &HashMap::from([(MODEL, model), (X, &x), (Y, &y)]));
        assert!(matches!(to_evaluate, Err(ForgeError::TypeMissMatch { .. })));
        let linear = Value::Model(trained_model());
        let xs = Value::Features(xs());
        let to_report = run(&BlockKind::ClusterReport, &HashMap::from([(CLUSTERER, &linear), (X, &xs)]));
        assert!(matches!(to_report, Err(ForgeError::TypeMissMatch { .. })));
    }

    #[test]
    fn kmeans_block_tells_each_restart_keeps_the_best_on_stop_and_gives_its_centres() {
        let kmeans = BlockKind::KMeans { k: 2, max_iter: 100, n_init: 4, seed: 1 };
        let x = Value::Features(two_groups());
        let mut events = Vec::new();
        let out = kmeans
            .run_with_events(&HashMap::from([(X, &x)]), &mut |e| {
                if let BlockEvent::Progress { done, total } = e {
                    events.push((done, total));
                }
                Control::Continue
            })
            .unwrap();
        assert_eq!(events, [(0, 4), (1, 4), (2, 4), (3, 4)]);
        // les centres se lisent sur la valeur, pour les marquer sur un graphique
        let centres = out[CLUSTERER].as_clusterer().unwrap().centers().to_vec();
        let mut firsts: Vec<f32> = centres.iter().map(|c| c[0]).collect();
        firsts.sort_by(f32::total_cmp);
        assert!((firsts[0] - 0.75).abs() < 1e-4 && (firsts[1] - 10.75).abs() < 1e-4, "{centres:?}");
        // arrêté au 3e essai : le meilleur des deux premiers, comme avec n_init = 2
        let stopped = kmeans
            .run_with_events(&HashMap::from([(X, &x)]), &mut |e| match e {
                BlockEvent::Progress { done: 2, .. } => Control::Stop,
                _ => Control::Continue,
            })
            .unwrap();
        let two = run(&BlockKind::KMeans { k: 2, max_iter: 100, n_init: 2, seed: 1 }, &HashMap::from([(X, &x)])).unwrap();
        assert_eq!(stopped[CLUSTERER].as_clusterer().unwrap().centers(), two[CLUSTERER].as_clusterer().unwrap().centers());
        let none = kmeans.run_with_events(&HashMap::from([(X, &x)]), &mut |_| Control::Stop);
        assert!(matches!(none, Err(ForgeError::Cancelled { context: "KMeans::fit" })));
    }

    #[test]
    fn select_features_drops_only_the_label() {
        let ds = Dataset::with_text_columns(
            vec!["a".into(), "b".into(), "espece".into()],
            vec![vec![1.0, 2.0, 0.0], vec![3.0, 4.0, 1.0]],
            vec![TextColumn::new("nom".into(), vec!["x".into(), "y".into()])],
        )
        .unwrap();
        let data = Value::Dataset(ds);
        let x = |label: Option<&str>| {
            run(&BlockKind::SelectFeatures { label: label.map(str::to_string) }, &HashMap::from([(DATASET, &data)])).map(|out| out[X].as_features().unwrap().to_vec())
        };
        assert_eq!(x(None).unwrap(), [vec![1.0, 2.0, 0.0], vec![3.0, 4.0, 1.0]]);
        assert_eq!(x(Some("espece")).unwrap(), [vec![1.0, 2.0], vec![3.0, 4.0]]);
        // une étiquette texte n'est de toute façon pas dans les nombres
        assert_eq!(x(Some("nom")).unwrap(), x(None).unwrap());
        assert!(matches!(x(Some("absente")), Err(ForgeError::UnknowColumn { .. })));
        let one = Value::Dataset(Dataset::new(vec!["espece".into()], vec![vec![1.0]]).unwrap());
        let r = run(&BlockKind::SelectFeatures { label: Some("espece".into()) }, &HashMap::from([(DATASET, &one)]));
        assert!(matches!(r, Err(ForgeError::EmptyData { .. })));
        assert_eq!(BlockKind::SelectFeatures { label: None }.outputs().iter().map(|p| p.name).collect::<Vec<_>>(), [X]);
    }

    #[test]
    fn penalties_reach_the_models_of_the_blocks() {
        let x = Value::Features(xs());
        let y = Value::Target(ys());
        let kind = BlockKind::MultipleLinearRegression { lr: 0.01, epochs: 50, tol: None, penalty: Penalty::L1 { alpha: -1.0 } };
        assert!(matches!(run(&kind, &HashMap::from([(X, &x), (Y, &y)])), Err(ForgeError::InvalidParameter { .. })));
        let labels = Value::Target((0..10).map(|i| f32::from(u8::from(i > 4))).collect());
        let kind = BlockKind::LogisticRegression { lr: 0.1, epochs: 50, tol: None, penalty: Penalty::ElasticNet { alpha: 0.1, l1_ratio: 2.0 } };
        assert!(matches!(run(&kind, &HashMap::from([(X, &x), (Y, &labels)])), Err(ForgeError::InvalidParameter { .. })));
    }
}
