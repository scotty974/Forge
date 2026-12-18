use crate::{
    classification::{knn::KNearestNeighbors, regression_logistic::LogisticRegression},
    error::error::ForgeError,
    linear::multiple_linear::MultipleLinearRegression,
    model::{model::{Model, Task}, penalty::Penalty},
    model_selection::grid_search::{ParamGrid, Params},
    tree::decision_tree::DecisionTree,
};

pub const LR: &str = "lr";
pub const EPOCHS: &str = "epochs";
pub const ALPHA: &str = "alpha";
pub const L1_RATIO: &str = "l1_ratio";
pub const K: &str = "k";
pub const MAX_DEPTH: &str = "max_depth";
pub const MIN_SAMPLES_SPLIT: &str = "min_samples_split";

/// Grilles toutes prêtes pour les modèles de la crate : quel modèle, et quelles
/// valeurs essayer pour chacun de ses hyperparamètres.
/// (La régression linéaire simple n'a pas d'hyperparamètre : rien à chercher.)
#[derive(Debug, Clone, PartialEq)]
pub enum SearchSpace {
    /// Régression linéaire multiple ; `alpha` > 0 donne une pénalité (voir `Penalty`) :
    /// Ridge sans `l1_ratio`, Elastic Net sinon (`l1_ratio` 1 : Lasso).
    MultipleLinearRegression {
        lr: Vec<f32>,
        epochs: Vec<usize>,
        alpha: Vec<f32>,
        /// `None` : pas cherché, Ridge pur (part L1 nulle).
        l1_ratio: Option<Vec<f32>>,
        tol: Option<f32>,
    },
    /// Régression logistique ; `alpha` : pénalité sur les poids, comme la régression
    /// linéaire. `None` : sans pénalité, pas cherché.
    LogisticRegression {
        lr: Vec<f32>,
        epochs: Vec<usize>,
        alpha: Option<Vec<f32>>,
        /// `None` : pas cherché, part L1 nulle (Ridge). Ignoré sans `alpha`.
        l1_ratio: Option<Vec<f32>>,
        tol: Option<f32>,
    },
    KNearestNeighbors {
        k: Vec<usize>,
    },
    /// Régression ou classification selon `task`. `max_depth: None` : profondeur sans
    /// limite, qui n'est alors pas un réglage à chercher.
    DecisionTree {
        task: Task,
        max_depth: Option<Vec<usize>>,
        min_samples_split: Vec<usize>,
    },
}

impl SearchSpace {
    pub fn model_name(&self) -> &'static str {
        match self {
            SearchSpace::MultipleLinearRegression { .. } => "MultipleLinearRegression",
            SearchSpace::LogisticRegression { .. } => "LogisticRegression",
            SearchSpace::KNearestNeighbors { .. } => "KNearestNeighbors",
            SearchSpace::DecisionTree { .. } => "DecisionTree",
        }
    }

    pub fn task(&self) -> Task {
        match self {
            SearchSpace::MultipleLinearRegression { .. } => Task::Regression,
            SearchSpace::LogisticRegression { .. } | SearchSpace::KNearestNeighbors { .. } => Task::Classification,
            SearchSpace::DecisionTree { task, .. } => *task,
        }
    }

    /// Les réglages d'un espace réduit à une seule combinaison (un modèle aux
    /// réglages fixes) ; erreur s'il y en a plusieurs ou aucune.
    pub fn single(&self) -> Result<Params, ForgeError> {
        let mut candidates = self.param_grid().candidates()?;
        if candidates.len() != 1 {
            return Err(ForgeError::InvalidConfig {
                context: "SearchSpace::single",
                reason: format!("expected a single combination of parameters, found {}", candidates.len()),
            });
        }
        Ok(candidates.remove(0))
    }

    /// La grille correspondante (noms : `lr`, `epochs`, `alpha`, `l1_ratio`, `k`,
    /// `max_depth`, `min_samples_split`).
    pub fn param_grid(&self) -> ParamGrid {
        match self {
            SearchSpace::MultipleLinearRegression { lr, epochs, alpha, l1_ratio, .. } => {
                let grid = ParamGrid::new().add_f32(LR, lr).add_usize(EPOCHS, epochs).add_f32(ALPHA, alpha);
                match l1_ratio {
                    Some(ratios) => grid.add_f32(L1_RATIO, ratios),
                    None => grid,
                }
            }
            SearchSpace::LogisticRegression { lr, epochs, alpha, l1_ratio, .. } => {
                let mut grid = ParamGrid::new().add_f32(LR, lr).add_usize(EPOCHS, epochs);
                if let Some(alphas) = alpha {
                    grid = grid.add_f32(ALPHA, alphas);
                    if let Some(ratios) = l1_ratio {
                        grid = grid.add_f32(L1_RATIO, ratios);
                    }
                }
                grid
            }
            SearchSpace::KNearestNeighbors { k } => ParamGrid::new().add_usize(K, k),
            SearchSpace::DecisionTree { max_depth, min_samples_split, .. } => {
                let mut grid = ParamGrid::new();
                if let Some(depths) = max_depth {
                    grid = grid.add_usize(MAX_DEPTH, depths);
                }
                grid.add_usize(MIN_SAMPLES_SPLIT, min_samples_split)
            }
        }
    }

    /// Construit un modèle neuf pour un candidat de `param_grid`.
    /// Refuse lr <= 0, epochs = 0, alpha < 0, l1_ratio hors de [0, 1], tol < 0, k = 0,
    /// max_depth = 0 et min_samples_split < 2 (valeurs non finies comprises).
    pub fn build(&self, params: &Params) -> Result<Box<dyn Model>, ForgeError> {
        Ok(match self {
            SearchSpace::MultipleLinearRegression { tol, l1_ratio, .. } => {
                let mut m = MultipleLinearRegression::new(lr(params)?, epochs(params)?);
                // sans l1_ratio : `with_alpha`, la Ridge d'avant
                m = match l1_ratio {
                    None => m.with_alpha(alpha(params)?),
                    Some(_) => m.with_penalty(Penalty::ElasticNet { alpha: alpha(params)?, l1_ratio: ratio(params)? }),
                };
                if let Some(t) = tol {
                    m = m.with_tolerance(tolerance(*t)?);
                }
                Box::new(m)
            }
            SearchSpace::LogisticRegression { tol, alpha: alphas, l1_ratio, .. } => {
                let mut m = LogisticRegression::new(lr(params)?, epochs(params)?);
                if alphas.is_some() {
                    let l1_ratio = if l1_ratio.is_some() { ratio(params)? } else { 0.0 };
                    m = m.with_penalty(Penalty::ElasticNet { alpha: alpha(params)?, l1_ratio });
                }
                if let Some(t) = tol {
                    m = m.with_tolerance(tolerance(*t)?);
                }
                Box::new(m)
            }
            SearchSpace::KNearestNeighbors { .. } => {
                let k = params.get_usize(K)?;
                if k == 0 {
                    return Err(invalid(K, 0.0, "at least 1"));
                }
                Box::new(KNearestNeighbors::new(k))
            }
            SearchSpace::DecisionTree { task, max_depth, .. } => {
                let min = params.get_usize(MIN_SAMPLES_SPLIT)?;
                if min < 2 {
                    return Err(invalid(MIN_SAMPLES_SPLIT, min as f32, "at least 2"));
                }
                let mut m = DecisionTree::new(*task).with_min_samples_split(min);
                if max_depth.is_some() {
                    let depth = params.get_usize(MAX_DEPTH)?;
                    if depth == 0 {
                        return Err(invalid(MAX_DEPTH, 0.0, "at least 1"));
                    }
                    m = m.with_max_depth(depth);
                }
                Box::new(m)
            }
        })
    }
}

const CONTEXT: &str = "SearchSpace::build";

fn invalid(name: &'static str, value: f32, expected: &'static str) -> ForgeError {
    ForgeError::InvalidParameter { context: CONTEXT, name, value, expected }
}

fn lr(params: &Params) -> Result<f32, ForgeError> {
    let v = params.get_f32(LR)?;
    // écrit ainsi pour refuser aussi NaN
    if !(v > 0.0 && v.is_finite()) {
        return Err(invalid(LR, v, "a finite value > 0"));
    }
    Ok(v)
}

fn epochs(params: &Params) -> Result<usize, ForgeError> {
    let v = params.get_usize(EPOCHS)?;
    if v == 0 {
        return Err(invalid(EPOCHS, 0.0, "at least 1"));
    }
    Ok(v)
}

fn alpha(params: &Params) -> Result<f32, ForgeError> {
    let v = params.get_f32(ALPHA)?;
    if !(v >= 0.0 && v.is_finite()) {
        return Err(invalid(ALPHA, v, "a finite value >= 0"));
    }
    Ok(v)
}

fn ratio(params: &Params) -> Result<f32, ForgeError> {
    let v = params.get_f32(L1_RATIO)?;
    if !(0.0..=1.0).contains(&v) {
        return Err(invalid(L1_RATIO, v, "between 0 and 1"));
    }
    Ok(v)
}

fn tolerance(t: f32) -> Result<f32, ForgeError> {
    if !(t >= 0.0 && t.is_finite()) {
        return Err(invalid("tol", t, "a finite value >= 0"));
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_selection::grid_search::ParamValue;

    fn linear_space(tol: Option<f32>) -> SearchSpace {
        SearchSpace::MultipleLinearRegression {
            lr: vec![0.1, 0.01],
            epochs: vec![50],
            alpha: vec![0.0, 0.5, 1.0],
            l1_ratio: None,
            tol,
        }
    }

    fn logistic_space(tol: Option<f32>) -> SearchSpace {
        SearchSpace::LogisticRegression { lr: vec![0.1], epochs: vec![50, 100], alpha: None, l1_ratio: None, tol }
    }

    fn params(values: &[(&'static str, ParamValue)]) -> Params {
        let mut p = Params::new();
        for &(n, v) in values {
            p.set(n, v);
        }
        p
    }

    fn linear_params(lr: f32, epochs: usize, alpha: f32) -> Params {
        params(&[(LR, ParamValue::F32(lr)), (EPOCHS, ParamValue::Usize(epochs)), (ALPHA, ParamValue::F32(alpha))])
    }

    fn line() -> (Vec<Vec<f32>>, Vec<f32>) {
        let x: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32 / 10.0]).collect();
        let y = x.iter().map(|r| 2.0 * r[0] + 1.0).collect();
        (x, y)
    }

    // ---------- noms et grilles ----------

    #[test]
    fn task_matches_the_built_model() {
        let spaces = [
            SearchSpace::MultipleLinearRegression { lr: vec![0.1], epochs: vec![5], alpha: vec![0.0], l1_ratio: None, tol: None },
            SearchSpace::LogisticRegression { lr: vec![0.1], epochs: vec![5], alpha: None, l1_ratio: None, tol: None },
            SearchSpace::KNearestNeighbors { k: vec![3] },
        ];
        for s in spaces {
            let p = s.single().unwrap();
            assert_eq!(s.build(&p).unwrap().task(), s.task(), "{}", s.model_name());
        }
    }

    #[test]
    fn single_refuses_several_or_no_values() {
        for k in [vec![], vec![1, 3]] {
            assert!(matches!(SearchSpace::KNearestNeighbors { k }.single(), Err(ForgeError::InvalidConfig { .. })));
        }
    }

    #[test]
    fn model_names() {
        assert_eq!(linear_space(None).model_name(), "MultipleLinearRegression");
        assert_eq!(logistic_space(None).model_name(), "LogisticRegression");
        assert_eq!(SearchSpace::KNearestNeighbors { k: vec![1] }.model_name(), "KNearestNeighbors");
    }

    #[test]
    fn param_grid_names_and_sizes() {
        let names = |s: &SearchSpace| s.param_grid().entries().iter().map(|(n, _)| *n).collect::<Vec<_>>();
        assert_eq!(names(&linear_space(None)), vec!["lr", "epochs", "alpha"]);
        assert_eq!(names(&logistic_space(None)), vec!["lr", "epochs"]);
        assert_eq!(names(&SearchSpace::KNearestNeighbors { k: vec![1, 3] }), vec!["k"]);

        assert_eq!(linear_space(None).param_grid().candidates().unwrap().len(), 6);
        assert_eq!(logistic_space(None).param_grid().candidates().unwrap().len(), 2);
        assert_eq!(SearchSpace::KNearestNeighbors { k: vec![1, 3, 5] }.param_grid().candidates().unwrap().len(), 3);
    }

    #[test]
    fn param_grid_value_types() {
        let grid = linear_space(None).param_grid();
        let e = grid.entries();
        assert_eq!(e[0].1, vec![ParamValue::F32(0.1), ParamValue::F32(0.01)]);
        assert_eq!(e[1].1, vec![ParamValue::Usize(50)]);
        let k = SearchSpace::KNearestNeighbors { k: vec![3] }.param_grid();
        assert_eq!(k.entries()[0].1, vec![ParamValue::Usize(3)]);
    }

    #[test]
    fn every_candidate_builds_a_model_of_the_right_task() {
        for (space, task) in [
            (linear_space(None), Task::Regression),
            (logistic_space(None), Task::Classification),
            (SearchSpace::KNearestNeighbors { k: vec![1, 2] }, Task::Classification),
        ] {
            for p in space.param_grid().candidates().unwrap() {
                let m = space.build(&p).unwrap();
                assert_eq!(m.task(), task, "{} {p}", space.model_name());
            }
        }
    }

    // ---------- build : validation ----------

    #[test]
    fn build_rejects_bad_lr() {
        let space = linear_space(None);
        for lr in [0.0, -0.1, f32::NAN, f32::INFINITY] {
            assert!(
                matches!(space.build(&linear_params(lr, 10, 0.0)), Err(ForgeError::InvalidParameter { name: "lr", .. })),
                "lr = {lr}"
            );
        }
        let log = logistic_space(None);
        let p = params(&[(LR, ParamValue::F32(0.0)), (EPOCHS, ParamValue::Usize(10))]);
        assert!(matches!(log.build(&p), Err(ForgeError::InvalidParameter { name: "lr", .. })));
    }

    #[test]
    fn build_rejects_zero_epochs() {
        assert!(matches!(
            linear_space(None).build(&linear_params(0.1, 0, 0.0)),
            Err(ForgeError::InvalidParameter { name: "epochs", .. })
        ));
        let p = params(&[(LR, ParamValue::F32(0.1)), (EPOCHS, ParamValue::Usize(0))]);
        assert!(matches!(
            logistic_space(None).build(&p),
            Err(ForgeError::InvalidParameter { name: "epochs", .. })
        ));
    }

    #[test]
    fn build_rejects_bad_alpha_but_accepts_zero() {
        let space = linear_space(None);
        for alpha in [-0.1, f32::NAN, f32::INFINITY] {
            assert!(
                matches!(space.build(&linear_params(0.1, 10, alpha)), Err(ForgeError::InvalidParameter { name: "alpha", .. })),
                "alpha = {alpha}"
            );
        }
        assert!(space.build(&linear_params(0.1, 10, 0.0)).is_ok());
    }

    #[test]
    fn build_rejects_k_zero() {
        let space = SearchSpace::KNearestNeighbors { k: vec![0] };
        let p = params(&[(K, ParamValue::Usize(0))]);
        assert!(matches!(space.build(&p), Err(ForgeError::InvalidParameter { name: "k", .. })));
    }

    #[test]
    fn build_missing_param_returns_invalid_config() {
        let p = params(&[(LR, ParamValue::F32(0.1)), (EPOCHS, ParamValue::Usize(10))]);
        assert!(matches!(linear_space(None).build(&p), Err(ForgeError::InvalidConfig { .. })));
        assert!(matches!(
            SearchSpace::KNearestNeighbors { k: vec![1] }.build(&Params::new()),
            Err(ForgeError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn build_rejects_float_for_integer_param() {
        let p = params(&[(K, ParamValue::F32(3.0))]);
        assert!(matches!(
            SearchSpace::KNearestNeighbors { k: vec![] }.build(&p),
            Err(ForgeError::InvalidParameter { name: "k", .. })
        ));
    }

    // ---------- arbre de décision ----------

    #[test]
    fn decision_tree_space_builds_both_tasks_and_applies_its_params() {
        let x: Vec<Vec<f32>> = (0..8).map(|i| vec![i as f32]).collect();
        let y = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        for task in [Task::Regression, Task::Classification] {
            let space = SearchSpace::DecisionTree { task, max_depth: Some(vec![1, 2]), min_samples_split: vec![2, 5, 9] };
            assert_eq!((space.model_name(), space.task()), ("DecisionTree", task));
            assert_eq!(space.param_grid().candidates().unwrap().len(), 6);

            // sans limite : la profondeur n'est pas un réglage, et l'arbre apprend tout
            let free = SearchSpace::DecisionTree { task, max_depth: None, min_samples_split: vec![2] };
            let mut m = free.build(&free.single().unwrap()).unwrap();
            assert_eq!(m.task(), task);
            m.fit(&x, &y).unwrap();
            assert_eq!(m.predict(&x).unwrap(), y);

            let fit = |depth, min| {
                let p = params(&[(MAX_DEPTH, ParamValue::Usize(depth)), (MIN_SAMPLES_SPLIT, ParamValue::Usize(min))]);
                let mut m = space.build(&p).unwrap();
                m.fit(&x, &y).unwrap();
                let mut direct = DecisionTree::new(task).with_max_depth(depth).with_min_samples_split(min);
                direct.fit(&x, &y).unwrap();
                assert_eq!(m.predict(&x).unwrap(), direct.predict(&x).unwrap());
                direct.nodes().len()
            };
            assert!(fit(1, 2) < fit(3, 2));
            // 8 lignes : un groupe d'au moins 9 lignes n'existe pas
            assert_eq!(fit(3, 9), 1);
        }
    }

    #[test]
    fn decision_tree_space_rejects_bad_values() {
        let space = SearchSpace::DecisionTree { task: Task::Regression, max_depth: Some(vec![1]), min_samples_split: vec![2] };
        let build = |depth, min| space.build(&params(&[(MAX_DEPTH, ParamValue::Usize(depth)), (MIN_SAMPLES_SPLIT, ParamValue::Usize(min))]));
        assert!(matches!(build(0, 2), Err(ForgeError::InvalidParameter { name: MAX_DEPTH, .. })));
        assert!(matches!(build(1, 1), Err(ForgeError::InvalidParameter { name: MIN_SAMPLES_SPLIT, .. })));
        // une profondeur attendue mais absente n'est pas « sans limite »
        assert!(matches!(space.build(&params(&[(MIN_SAMPLES_SPLIT, ParamValue::Usize(2))])), Err(ForgeError::InvalidConfig { .. })));
    }

    // ---------- build : paramètres appliqués ----------

    #[test]
    fn build_applies_epochs() {
        let (x, y) = line();
        let mut m = linear_space(None).build(&linear_params(0.1, 7, 0.0)).unwrap();
        m.fit(&x, &y).unwrap();
        assert_eq!(m.loss_history().len(), 7);
    }

    #[test]
    fn tol_is_applied_to_linear_model() {
        let (x, y) = line();
        // tolérance énorme : arrêt dès la 2e epoch
        let mut with_tol = linear_space(Some(1e9)).build(&linear_params(0.1, 50, 0.0)).unwrap();
        with_tol.fit(&x, &y).unwrap();
        assert_eq!(with_tol.loss_history().len(), 2);

        let mut without = linear_space(None).build(&linear_params(0.1, 50, 0.0)).unwrap();
        without.fit(&x, &y).unwrap();
        assert_eq!(without.loss_history().len(), 50);
    }

    #[test]
    fn tol_is_applied_to_logistic_model() {
        let x: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..10).map(|i| if i >= 5 { 1.0 } else { 0.0 }).collect();
        let p = params(&[(LR, ParamValue::F32(0.1)), (EPOCHS, ParamValue::Usize(50))]);
        let mut with_tol = logistic_space(Some(1e9)).build(&p).unwrap();
        with_tol.fit(&x, &y).unwrap();
        assert_eq!(with_tol.loss_history().len(), 2);

        let mut without = logistic_space(None).build(&p).unwrap();
        without.fit(&x, &y).unwrap();
        assert_eq!(without.loss_history().len(), 50);
    }

    #[test]
    fn build_applies_alpha() {
        // Ridge (alpha > 0) rétrécit le poids par rapport à alpha = 0
        let (x, y) = line();
        let space = linear_space(None);
        let mut plain = space.build(&linear_params(0.1, 500, 0.0)).unwrap();
        let mut ridge = space.build(&linear_params(0.1, 500, 1.0)).unwrap();
        plain.fit(&x, &y).unwrap();
        ridge.fit(&x, &y).unwrap();
        let slope = |m: &Box<dyn Model>| {
            let p = m.predict(&[vec![0.0], vec![1.0]]).unwrap();
            p[1] - p[0]
        };
        assert!(slope(&ridge) < slope(&plain) - 0.1, "ridge {} / plain {}", slope(&ridge), slope(&plain));
    }

    #[test]
    fn build_applies_k() {
        // 3 points : avec k = 3 le vote est majoritaire (classe 0)
        let x = vec![vec![0.0], vec![1.0], vec![10.0]];
        let y = vec![0.0, 0.0, 1.0];
        let space = SearchSpace::KNearestNeighbors { k: vec![] };
        let mut k1 = space.build(&params(&[(K, ParamValue::Usize(1))])).unwrap();
        let mut k3 = space.build(&params(&[(K, ParamValue::Usize(3))])).unwrap();
        k1.fit(&x, &y).unwrap();
        k3.fit(&x, &y).unwrap();
        assert_eq!(k1.predict(&[vec![10.0]]).unwrap(), vec![1.0]);
        assert_eq!(k3.predict(&[vec![10.0]]).unwrap(), vec![0.0]);
    }

    // ---------- tol : validation ----------

    #[test]
    fn build_rejects_bad_tol_but_accepts_zero() {
        let log_params = params(&[(LR, ParamValue::F32(0.1)), (EPOCHS, ParamValue::Usize(10))]);
        for tol in [-1.0, -1e-9, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                matches!(
                    linear_space(Some(tol)).build(&linear_params(0.1, 10, 0.0)),
                    Err(ForgeError::InvalidParameter { name: "tol", .. })
                ),
                "linéaire tol = {tol}"
            );
            assert!(
                matches!(logistic_space(Some(tol)).build(&log_params), Err(ForgeError::InvalidParameter { name: "tol", .. })),
                "logistique tol = {tol}"
            );
        }
        assert!(linear_space(Some(0.0)).build(&linear_params(0.1, 10, 0.0)).is_ok());
        assert!(logistic_space(Some(0.0)).build(&log_params).is_ok());
    }

    #[test]
    fn zero_tol_model_trains() {
        let (x, y) = line();
        let mut m = linear_space(Some(0.0)).build(&linear_params(0.1, 20, 0.0)).unwrap();
        m.fit(&x, &y).unwrap();
        assert!(m.loss_history().len() <= 20 && !m.loss_history().is_empty());
    }


    #[test]
    fn l1_ratio_is_searched_only_when_given() {
        let with_ratio = SearchSpace::MultipleLinearRegression { lr: vec![0.1], epochs: vec![5], alpha: vec![0.1, 1.0], l1_ratio: Some(vec![0.0, 0.5, 1.0]), tol: None };
        assert_eq!(with_ratio.param_grid().candidates().unwrap().len(), 6);
        assert_eq!(linear_space(None).param_grid().candidates().unwrap().len(), 6);
        let logistic = SearchSpace::LogisticRegression { lr: vec![0.1], epochs: vec![5], alpha: None, l1_ratio: Some(vec![0.5]), tol: None };
        // sans alpha, pas de pénalité : l1_ratio est ignoré
        assert_eq!(logistic.param_grid().candidates().unwrap().len(), 1);
        let logistic = SearchSpace::LogisticRegression { lr: vec![0.1], epochs: vec![5], alpha: Some(vec![0.1, 0.2]), l1_ratio: Some(vec![0.5]), tol: None };
        assert_eq!(logistic.param_grid().candidates().unwrap().len(), 2);
        let bad = params(&[(LR, ParamValue::F32(0.1)), (EPOCHS, ParamValue::Usize(5)), (ALPHA, ParamValue::F32(0.1)), (L1_RATIO, ParamValue::F32(1.5))]);
        assert!(matches!(with_ratio.build(&bad), Err(ForgeError::InvalidParameter { name: "l1_ratio", .. })));
        assert!(matches!(logistic.build(&bad), Err(ForgeError::InvalidParameter { name: "l1_ratio", .. })));
        let good = params(&[(LR, ParamValue::F32(0.1)), (EPOCHS, ParamValue::Usize(5)), (ALPHA, ParamValue::F32(0.1)), (L1_RATIO, ParamValue::F32(0.5))]);
        assert!(with_ratio.build(&good).is_ok() && logistic.build(&good).is_ok());
    }
}
