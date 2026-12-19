use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::{
    cluster::Clusterer,
    error::error::ForgeError,
    metrics::clustering::{SILHOUETTE_MAX_ROWS, silhouette_sample},
    model::{callback::Control, persist::SavedClusterer},
    parallel::{Parallelism, Step, StopSignal, run_ordered},
};

const CONTEXT: &str = "KMeans::fit";

/// K-means : range les lignes en `k` groupes, sans colonne à prédire. Chaque groupe a un
/// centre (la moyenne de ses lignes) ; une ligne va au groupe du centre le plus proche
/// (distance euclidienne).
///
/// Départ « k-means++ » (des centres choisis au hasard, mais loin les uns des autres), puis
/// l'algorithme de Lloyd : ranger les lignes, recalculer les centres, jusqu'à ce que les
/// groupes ne bougent plus ou que les centres bougent de moins que la tolérance. Le tout
/// est refait `n_init` fois, et le meilleur essai (inertie la plus petite) est gardé. Même
/// graine, même résultat.
///
/// Les essais tournent en parallèle (`with_parallelism`, tous les cœurs par défaut). Les
/// tirages au hasard de chaque essai sont faits d'avance, dans l'ordre des essais, avec le
/// même générateur qu'en séquentiel : le résultat ne dépend pas du nombre de threads.
/// `fit_with_progress` raconte les essais et peut s'arrêter en route ; pause et annulation
/// (`Parallelism::with_pause`, `with_cancel`) agissent à chaque itération de Lloyd.
///
/// Mêmes règles que scikit-learn (`KMeans(algorithm="lloyd")`) : tolérance relative à la
/// variance moyenne des colonnes, un groupe vide reprend la ligne la plus loin de son
/// centre, à égalité de distance la ligne va au plus petit numéro de groupe.
///
/// Un `Clusterer`, pas un `Model` : `fit` ne prend que les lignes, `predict` donne le numéro
/// du groupe (0 à k − 1) de chaque ligne.
#[derive(Debug, Clone)]
pub struct KMeans {
    k: usize,
    max_iter: usize,
    tol: f32,
    n_init: usize,
    seed: u64,
    // centres de départ imposés (un seul essai) ; sinon k-means++
    init: Option<Vec<Vec<f32>>>,
    centers: Vec<Vec<f32>>,
    inertia: f32,
    n_iter: usize,
    parallelism: Parallelism,
}

impl KMeans {
    /// 300 itérations au plus, tolérance 1e-4, 10 essais, graine 0.
    pub fn new(k: usize) -> Self {
        KMeans { k, max_iter: 300, tol: 1e-4, n_init: 10, seed: 0, init: None, centers: Vec::new(), inertia: 0.0, n_iter: 0, parallelism: Parallelism::default() }
    }

    /// Un modèle déjà entraîné, pour prédire.
    pub(crate) fn from_centers(centers: Vec<Vec<f32>>) -> Self {
        KMeans { k: centers.len(), centers, ..Self::new(0) }
    }

    /// Nombre maximal d'itérations de Lloyd par essai.
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Arrêt quand Σ ‖déplacement des centres‖² <= `tol` × variance moyenne des colonnes.
    pub fn with_tolerance(mut self, tol: f32) -> Self {
        self.tol = tol;
        self
    }

    /// Nombre d'essais (départs différents) ; le meilleur est gardé.
    pub fn with_n_init(mut self, n_init: usize) -> Self {
        self.n_init = n_init;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Part de ces `k` centres au lieu de k-means++ ; un seul essai.
    pub fn with_init(mut self, centers: Vec<Vec<f32>>) -> Self {
        self.init = Some(centers);
        self
    }

    /// Combien d'essais peuvent tourner en même temps (tous les cœurs par défaut) ; pour
    /// `elbow`, combien d'essais de tous les `k`. Le résultat n'en dépend pas. Une pause
    /// (`Parallelism::with_pause`) fait attendre chaque essai à sa prochaine itération de
    /// Lloyd ; une annulation (`with_cancel`) les arrête là, et `fit` renvoie `Cancelled`.
    pub fn with_parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;
        self
    }

    pub fn k(&self) -> usize {
        self.k
    }

    /// Somme des carrés des distances de chaque ligne d'entraînement à son centre.
    pub fn inertia(&self) -> f32 {
        self.inertia
    }

    /// Itérations de Lloyd faites par le meilleur essai.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    // Centres en f64, après vérification de la ligne
    fn fitted(&self) -> Result<Vec<Vec<f64>>, ForgeError> {
        if self.centers.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        Ok(self.centers.iter().map(|c| to_f64(c)).collect())
    }

    fn check_row(&self, context: &'static str, row: &[f32]) -> Result<(), ForgeError> {
        let width = self.centers[0].len();
        if row.len() != width {
            return Err(ForgeError::LengthMismatch { context, left: row.len(), right: width });
        }
        finite_row(context, row)
    }

    // Les lignes, puis les réglages : `context` nomme l'appel (`KMeans::fit` ou `elbow`)
    fn check(&self, context: &'static str, x: &[Vec<f32>]) -> Result<(), ForgeError> {
        if x.is_empty() {
            return Err(ForgeError::EmptyData { context });
        }
        let width = x[0].len();
        if let Some(row) = x.iter().find(|row| row.len() != width) {
            return Err(ForgeError::LengthMismatch { context, left: row.len(), right: width });
        }
        x.iter().try_for_each(|row| finite_row(context, row))?;
        self.check_settings(context, x)
    }

    // Les réglages, sur des lignes déjà vérifiées
    fn check_settings(&self, context: &'static str, x: &[Vec<f32>]) -> Result<(), ForgeError> {
        let parameter = |name, value: f32, expected| Err(ForgeError::InvalidParameter { context, name, value, expected });
        if self.k == 0 || self.k > x.len() {
            return parameter("k", self.k as f32, "between 1 and the number of rows");
        }
        if self.max_iter == 0 {
            return parameter("max_iter", 0.0, "at least 1");
        }
        if self.n_init == 0 {
            return parameter("n_init", 0.0, "at least 1");
        }
        if !(self.tol >= 0.0 && self.tol.is_finite()) {
            return parameter("tol", self.tol, "a finite value >= 0");
        }
        if let Some(init) = &self.init {
            let width = x[0].len();
            if init.len() != self.k || init.iter().any(|c| c.len() != width) {
                return Err(ForgeError::InvalidConfig {
                    context,
                    reason: format!("the initial centres must be {} rows of {width} values", self.k),
                });
            }
            init.iter().try_for_each(|c| finite_row(context, c))?;
        }
        // moins de lignes différentes que de groupes : des centres en double, sans rien dire.
        // On compte sans copier, et on s'arrête dès `k` lignes différentes.
        let mut seen = HashSet::new();
        for row in x {
            seen.insert(Row(row));
            if seen.len() >= self.k {
                return Ok(());
            }
        }
        parameter("k", self.k as f32, "at most the number of different rows")
    }
}

impl KMeans {
    // Les départs de chaque essai, dans l'ordre. Les tirages sont faits ici, d'un seul
    // générateur et dans l'ordre des essais, comme si les essais s'enchaînaient : chaque
    // essai peut ensuite tourner sur n'importe quel thread sans changer le résultat.
    fn starts(&self, n: usize) -> Vec<Start> {
        if self.init.is_some() {
            return vec![Start::Given];
        }
        let mut rng = StdRng::seed_from_u64(self.seed);
        (0..self.n_init).map(|_| draw(&mut rng, n, self.k)).collect()
    }

    // Un essai : départ puis Lloyd. `stop` est lu à chaque itération (pause, arrêt) : un
    // essai arrêté en route rend un résultat que `run_ordered` jette.
    fn run(&self, x: &[Vec<f32>], start: &Start, tol: f64, stop: &StopSignal) -> Run {
        let centers = match (start, &self.init) {
            (Start::Given, Some(init)) => init.iter().map(|c| to_f64(c)).collect(),
            (Start::Drawn { first, uniforms }, _) => plus_plus(x, self.k, *first, uniforms),
            (Start::Given, None) => unreachable!("a given start needs initial centres"),
        };
        lloyd(x, centers, self.max_iter, tol, stop)
    }

    /// Comme `fit`, en racontant les essais : `on_restart(done, total)` est appelé avant
    /// chaque essai, sur le thread appelant et dans l'ordre, une fois les `done` premiers
    /// terminés (les suivants peuvent déjà tourner, comme pour `cross_validate_detailed`).
    /// Mêmes appels et même modèle quel que soit le nombre de threads.
    ///
    /// `Control::Stop` garde le meilleur des essais terminés ; s'il n'y en a aucun,
    /// `Cancelled`. Une annulation (`Parallelism::with_cancel`) arrête aussi les essais en
    /// cours et renvoie `Cancelled`, sans rien garder.
    pub fn fit_with_progress(&mut self, x: &[Vec<f32>], on_restart: &mut dyn FnMut(usize, usize) -> Control) -> Result<(), ForgeError> {
        self.check(CONTEXT, x)?;
        let tol = self.tol as f64 * mean_variance(x);
        let starts = self.starts(x.len());
        let total = starts.len();
        let model = &*self;
        let runs = run_ordered(
            &self.parallelism,
            total,
            &mut |i, _: &[Option<Run>]| if matches!(on_restart(i, total), Control::Stop) { Step::StopFrom(i) } else { Step::Run },
            &|i, stop| model.run(x, &starts[i], tol, &stop),
        )
        .map_err(|_| ForgeError::Cancelled { context: CONTEXT })?;
        // dans l'ordre : le premier qui manque est celui où tout s'est arrêté
        let runs: Vec<Run> = runs.into_iter().map_while(|r| r).collect();
        if runs.is_empty() {
            return Err(ForgeError::Cancelled { context: CONTEXT });
        }
        self.keep_best(runs)
    }

    // Le meilleur essai (inertie la plus petite ; à égalité, le premier) devient le modèle
    fn keep_best(&mut self, runs: Vec<Run>) -> Result<(), ForgeError> {
        let mut best: Option<Run> = None;
        for run in runs {
            if best.as_ref().is_none_or(|b| run.inertia < b.inertia) {
                best = Some(run);
            }
        }
        let Some(best) = best else { return Err(ForgeError::NotFitted) };
        self.centers = best.centers.iter().map(|c| c.iter().map(|&v| v as f32).collect()).collect();
        self.inertia = best.inertia as f32;
        self.n_iter = best.n_iter;
        Ok(())
    }
}

// Le départ d'un essai : les centres imposés, ou les tirages de k-means++
enum Start {
    Given,
    // la ligne du premier centre, puis les tirages uniformes dans [0, 1), dans l'ordre
    Drawn { first: usize, uniforms: Vec<f64> },
}

// Les tirages d'un départ k-means++, dans l'ordre où `plus_plus` les utilise : leur nombre
// ne dépend que de `n` et `k`, pas des lignes (`trials` essais pour chaque centre après
// le premier).
fn draw(rng: &mut StdRng, n: usize, k: usize) -> Start {
    let first = rng.random_range(0..n);
    let uniforms = (0..(k - 1) * trials(k)).map(|_| rng.random::<f64>()).collect();
    Start::Drawn { first, uniforms }
}

fn trials(k: usize) -> usize {
    2 + (k as f64).ln() as usize
}

impl Clusterer for KMeans {
    fn name(&self) -> &'static str {
        "KMeans"
    }

    fn fit(&mut self, x: &[Vec<f32>]) -> Result<(), ForgeError> {
        self.fit_with_progress(x, &mut |_, _| Control::Continue)
    }

    /// Numéro du groupe le plus proche ; à égalité, le plus petit.
    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<usize>, ForgeError> {
        let centers = self.fitted()?;
        x.iter()
            .map(|row| {
                self.check_row("KMeans::predict", row)?;
                Ok(nearest(row, &centers).0)
            })
            .collect()
    }

    fn assign(&self, x: &[Vec<f32>]) -> Result<(Vec<usize>, Vec<Vec<f32>>), ForgeError> {
        let centers = self.fitted()?;
        let mut groups = Vec::with_capacity(x.len());
        let mut distances = Vec::with_capacity(x.len());
        for row in x {
            self.check_row("KMeans::transform", row)?;
            // les carrés en f64 décident du groupe, comme `predict`
            let squares: Vec<f64> = centers.iter().map(|c| squared(row, c)).collect();
            groups.push(closest(&squares).0);
            distances.push(squares.iter().map(|d| d.sqrt() as f32).collect());
        }
        Ok((groups, distances))
    }

    fn centers(&self) -> &[Vec<f32>] {
        &self.centers
    }

    fn to_saved(&self) -> Result<SavedClusterer, ForgeError> {
        if self.centers.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        Ok(SavedClusterer::KMeans { centers: self.centers.clone() })
    }
}

/// L'inertie de `template` (mêmes réglages, sauf `k`) pour chaque `k` : la courbe du
/// « coude », pour choisir le nombre de groupes là où elle cesse de baisser vite.
///
/// Chaque `k` est vérifié avant le premier entraînement : un `k` impossible (0, ou plus que
/// de lignes différentes) est une erreur `InvalidParameter` de contexte `elbow` qui le donne
/// (`value`), sans rien calculer. Une courbe à trous ne permettrait pas de lire le coude.
///
/// Pour l'inertie et la silhouette des mêmes modèles, avec progression : `elbow_curve`.
pub fn elbow(template: &KMeans, x: &[Vec<f32>], ks: &[usize]) -> Result<Vec<f32>, ForgeError> {
    let models = elbow_fits(template, x, ks, &mut |_, _| Control::Continue)?;
    Ok(models.iter().map(KMeans::inertia).collect())
}

/// Un point de `elbow_curve` : un nombre de groupes, l'inertie et la silhouette de son
/// meilleur essai.
#[derive(Debug, Clone, PartialEq)]
pub struct ElbowPoint {
    pub k: usize,
    /// Comme `KMeans::inertia` : sur les lignes d'entraînement.
    pub inertia: f32,
    /// Silhouette moyenne (−1 à 1) des groupes de ce modèle sur les mêmes lignes, calculée
    /// comme `evaluate_clusters` : au plus `SILHOUETTE_MAX_ROWS` lignes tirées avec la
    /// graine 0, les mêmes pour chaque `k`. `None` s'il n'y a pas entre 2 et n − 1 groupes
    /// parmi ces lignes (k = 1, par exemple).
    pub silhouette: Option<f32>,
}

/// L'inertie et la silhouette de `template` pour chaque `k`, des mêmes modèles : la courbe
/// du coude, et celle de la silhouette (plus haut, mieux séparé). Les inerties sont
/// exactement celles de `elbow`, et le modèle d'un `k` est celui de `fit` avec ce `k`.
///
/// Mêmes vérifications que `elbow`. Les essais de tous les `k` se répartissent sur les
/// threads de `template` (`with_parallelism`), puis les silhouettes, une par `k`.
/// `on_step(done, total)` est appelé sur le thread appelant, dans l'ordre, avant chaque
/// travail : les essais d'abord (`total` = essais de tous les `k` + un calcul de silhouette
/// par `k`). Mêmes appels et mêmes valeurs quel que soit le nombre de threads.
///
/// `Control::Stop`, comme une annulation (`Parallelism::with_cancel`), renvoie
/// `Cancelled` de contexte `elbow` : une courbe à trous ne se lirait pas.
pub fn elbow_curve(
    template: &KMeans,
    x: &[Vec<f32>],
    ks: &[usize],
    on_step: &mut dyn FnMut(usize, usize) -> Control,
) -> Result<Vec<ElbowPoint>, ForgeError> {
    const CONTEXT: &str = "elbow";
    // les centres imposés ne servent pas ici : k-means++ et `n_init` essais pour chaque `k`
    let fits = ks.len() * template.n_init;
    let total = fits + ks.len();
    let models = elbow_fits(template, x, ks, &mut |done, _| on_step(done, total))?;
    let silhouettes = run_ordered(
        &template.parallelism,
        models.len(),
        &mut |i, _: &[Option<Result<Option<f32>, ForgeError>>]| {
            if matches!(on_step(fits + i, total), Control::Stop) { Step::StopFrom(i) } else { Step::Run }
        },
        &|i, _| {
            let labels = models[i].predict(x)?;
            match silhouette_sample(x, &labels, SILHOUETTE_MAX_ROWS, 0) {
                Ok(s) => Ok(Some(s)),
                // un seul groupe, ou une ligne par groupe : pas de silhouette
                Err(ForgeError::InvalidConfig { .. }) => Ok(None),
                Err(e) => Err(e),
            }
        },
    )
    .map_err(|_| ForgeError::Cancelled { context: CONTEXT })?;
    models
        .iter()
        .zip(silhouettes)
        .map(|(m, s)| {
            let silhouette = s.ok_or(ForgeError::Cancelled { context: CONTEXT })??;
            Ok(ElbowPoint { k: m.k, inertia: m.inertia, silhouette })
        })
        .collect()
}

// Les modèles de chaque `k`, entraînés comme `fit`. `on_fit(done, total)` avant chaque
// essai, `total` étant le nombre d'essais de tous les `k` ; `Control::Stop` : `Cancelled`.
fn elbow_fits(
    template: &KMeans,
    x: &[Vec<f32>],
    ks: &[usize],
    on_fit: &mut dyn FnMut(usize, usize) -> Control,
) -> Result<Vec<KMeans>, ForgeError> {
    const CONTEXT: &str = "elbow";
    let model = |k| KMeans { k, init: None, ..template.clone() };
    if let Some(&k) = ks.first() {
        model(k).check(CONTEXT, x)?;
    }
    for &k in ks.iter().skip(1) {
        model(k).check_settings(CONTEXT, x)?;
    }
    // tous les essais de tous les `k` à la suite : un seul lot de travaux, réparti sur les
    // threads, puis le meilleur essai de chaque `k`, comme `fit`
    let tol = template.tol as f64 * mean_variance(x);
    let models: Vec<KMeans> = ks.iter().map(|&k| model(k)).collect();
    let jobs: Vec<(usize, Start)> =
        models.iter().enumerate().flat_map(|(m, model)| model.starts(x.len()).into_iter().map(move |s| (m, s))).collect();
    let total = jobs.len();
    let runs = run_ordered(
        &template.parallelism,
        total,
        &mut |i, _: &[Option<Run>]| if matches!(on_fit(i, total), Control::Stop) { Step::StopFrom(i) } else { Step::Run },
        &|i, stop| {
            let (m, start) = &jobs[i];
            models[*m].run(x, start, tol, &stop)
        },
    )
    .map_err(|_| ForgeError::Cancelled { context: CONTEXT })?;
    if runs.iter().any(Option::is_none) {
        return Err(ForgeError::Cancelled { context: CONTEXT });
    }
    let mut runs = runs.into_iter().flatten();
    models
        .into_iter()
        .map(|mut m| {
            let mine = runs.by_ref().take(m.n_init).collect();
            m.keep_best(mine)?;
            Ok(m)
        })
        .collect()
}

// Une ligne comme clé : 0 et −0 sont la même valeur (les lignes sont déjà finies)
struct Row<'a>(&'a [f32]);

impl PartialEq for Row<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for Row<'_> {}

impl Hash for Row<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.iter().for_each(|v| (v + 0.0).to_bits().hash(state));
    }
}

// Un essai : centres, inertie, itérations
struct Run {
    centers: Vec<Vec<f64>>,
    inertia: f64,
    n_iter: usize,
}

fn to_f64(row: &[f32]) -> Vec<f64> {
    row.iter().map(|&v| f64::from(v)).collect()
}

fn finite_row(context: &'static str, row: &[f32]) -> Result<(), ForgeError> {
    match row.iter().find(|v| !v.is_finite()) {
        Some(&value) => Err(ForgeError::InvalidParameter { context, name: "feature value", value, expected: "a finite number" }),
        None => Ok(()),
    }
}

// Distance² d'une ligne (f32, convertie à la volée : pas de copie des données) à un centre
fn squared(row: &[f32], center: &[f64]) -> f64 {
    row.iter().zip(center).map(|(&x, y)| (f64::from(x) - y) * (f64::from(x) - y)).sum()
}

// Distance² entre deux centres
fn squared_centers(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

// (numéro, valeur) de la plus petite distance² ; à égalité, le plus petit numéro
fn closest(squares: &[f64]) -> (usize, f64) {
    squares.iter().enumerate().fold((0, f64::INFINITY), |best, (j, &d)| if d < best.1 { (j, d) } else { best })
}

fn nearest(row: &[f32], centers: &[Vec<f64>]) -> (usize, f64) {
    let mut best = (0, f64::INFINITY);
    for (j, c) in centers.iter().enumerate() {
        let d = squared(row, c);
        if d < best.1 {
            best = (j, d);
        }
    }
    best
}

// Moyenne des variances des colonnes (variance de population, comme numpy)
fn mean_variance(x: &[Vec<f32>]) -> f64 {
    let (n, width) = (x.len() as f64, x[0].len());
    if width == 0 {
        return 0.0;
    }
    let total: f64 = (0..width)
        .map(|j| {
            let mean = x.iter().map(|r| f64::from(r[j])).sum::<f64>() / n;
            x.iter().map(|r| (f64::from(r[j]) - mean) * (f64::from(r[j]) - mean)).sum::<f64>() / n
        })
        .sum();
    total / width as f64
}

// k-means++ glouton (comme scikit-learn) : le premier centre au hasard, chaque suivant parmi
// 2 + ln(k) candidats tirés selon la distance² au centre le plus proche, celui qui réduit
// le plus la somme de ces distances.
fn plus_plus(x: &[Vec<f32>], k: usize, first: usize, uniforms: &[f64]) -> Vec<Vec<f64>> {
    let n = x.len();
    let trials = trials(k);
    let mut uniforms = uniforms.iter();
    let mut centers = vec![to_f64(&x[first])];
    let mut closest: Vec<f64> = x.iter().map(|r| squared(r, &centers[0])).collect();
    let mut potential: f64 = closest.iter().sum();
    let mut cumulative = vec![0.0; n];
    while centers.len() < k {
        let mut sum = 0.0;
        for (c, d) in cumulative.iter_mut().zip(&closest) {
            sum += d;
            *c = sum;
        }
        let mut best: Option<(f64, Vec<f64>, Vec<f64>)> = None;
        for _ in 0..trials {
            let target = uniforms.next().expect("drawn for every trial") * potential;
            // première ligne dont la somme cumulée atteint la cible
            let candidate = to_f64(&x[cumulative.partition_point(|&c| c < target).min(n - 1)]);
            let updated: Vec<f64> = x.iter().zip(&closest).map(|(r, &d)| d.min(squared(r, &candidate))).collect();
            let total: f64 = updated.iter().sum();
            if best.as_ref().is_none_or(|(b, ..)| total < *b) {
                best = Some((total, candidate, updated));
            }
        }
        let Some((total, candidate, updated)) = best else { break };
        centers.push(candidate);
        closest = updated;
        potential = total;
    }
    centers
}

// Lloyd, avec les mêmes arrêts que scikit-learn : groupes inchangés, ou déplacement total
// des centres (au carré) sous la tolérance. Sans arrêt strict, les lignes sont rangées une
// dernière fois avec les centres finaux. Les tampons sont alloués une fois par essai.
// `stop` est lu avant chaque itération : il fait attendre pendant une pause, et sort de la
// boucle si l'essai ne sera pas gardé (son résultat est alors jeté par l'appelant).
fn lloyd(x: &[Vec<f32>], mut centers: Vec<Vec<f64>>, max_iter: usize, tol: f64, stop: &StopSignal) -> Run {
    let n = x.len();
    let mut labels = vec![0usize; n];
    // aucune ligne n'a ce groupe : le premier tour ne peut pas être « inchangé »
    let mut previous = vec![usize::MAX; n];
    let mut next = centers.clone();
    let mut counts = vec![0.0f64; centers.len()];
    let mut strict = false;
    let mut n_iter = 0;
    for i in 0..max_iter {
        if stop.hold() {
            break;
        }
        n_iter = i + 1;
        for (label, row) in labels.iter_mut().zip(x) {
            *label = nearest(row, &centers).0;
        }
        update_centers(x, &centers, &labels, &mut next, &mut counts);
        let shift: f64 = centers.iter().zip(&next).map(|(a, b)| squared_centers(a, b)).sum();
        std::mem::swap(&mut centers, &mut next);
        if previous == labels {
            strict = true;
            break;
        }
        if shift <= tol {
            break;
        }
        // les groupes de ce tour deviennent « ceux d'avant » ; `labels` sera réécrit en entier
        std::mem::swap(&mut previous, &mut labels);
    }
    if !strict {
        for (label, row) in labels.iter_mut().zip(x) {
            *label = nearest(row, &centers).0;
        }
    }
    let inertia = x.iter().zip(&labels).map(|(r, &l)| squared(r, &centers[l])).sum();
    Run { centers, inertia, n_iter }
}

// Moyenne de chaque groupe, écrite dans `new`. Un groupe vide reprend, dans l'ordre, les
// lignes les plus loin de leur centre (celui d'avant la mise à jour), qui quittent alors le leur.
fn update_centers(x: &[Vec<f32>], old: &[Vec<f64>], labels: &[usize], new: &mut [Vec<f64>], counts: &mut [f64]) {
    new.iter_mut().for_each(|c| c.fill(0.0));
    counts.fill(0.0);
    for (r, &l) in x.iter().zip(labels) {
        new[l].iter_mut().zip(r).for_each(|(s, &v)| *s += f64::from(v));
        counts[l] += 1.0;
    }
    if counts.contains(&0.0) {
        let empty: Vec<usize> = (0..counts.len()).filter(|&j| counts[j] == 0.0).collect();
        let distance: Vec<f64> = x.iter().zip(labels).map(|(r, &l)| squared(r, &old[l])).collect();
        let mut far: Vec<usize> = (0..x.len()).collect();
        // les plus loin d'abord ; à égalité, la première ligne
        far.sort_by(|&a, &b| distance[b].total_cmp(&distance[a]).then(a.cmp(&b)));
        for (&j, &i) in empty.iter().zip(&far) {
            let from = labels[i];
            new[from].iter_mut().zip(&x[i]).for_each(|(s, &v)| *s -= f64::from(v));
            counts[from] -= 1.0;
            new[j].iter_mut().zip(&x[i]).for_each(|(s, &v)| *s = f64::from(v));
            counts[j] = 1.0;
        }
    }
    for ((c, &count), o) in new.iter_mut().zip(counts.iter()).zip(old) {
        if count > 0.0 {
            c.iter_mut().for_each(|v| *v /= count);
        } else {
            c.copy_from_slice(o);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    /// Trois groupes bien séparés autour de (0, 0), (10, 0) et (0, 10).
    fn blobs() -> Vec<Vec<f32>> {
        let mut x = Vec::new();
        for (cx, cy) in [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)] {
            for i in 0..10 {
                let a = i as f32 * 0.7;
                x.push(vec![cx + a.cos() * (0.3 + 0.05 * i as f32), cy + a.sin() * 0.4]);
            }
        }
        x
    }

    #[test]
    fn finds_well_separated_groups() {
        let x = blobs();
        let mut m = KMeans::new(3).with_seed(4);
        m.fit(&x).unwrap();
        let labels = m.predict(&x).unwrap();
        // chaque bloc de 10 lignes a un seul groupe, et les trois sont différents
        let firsts: Vec<usize> = (0..3).map(|b| labels[b * 10]).collect();
        for b in 0..3 {
            assert!(labels[b * 10..b * 10 + 10].iter().all(|l| *l == firsts[b]), "{labels:?}");
        }
        assert!(firsts[0] != firsts[1] && firsts[1] != firsts[2] && firsts[0] != firsts[2]);
        assert!(m.n_iter() >= 1 && m.inertia() > 0.0);
        // inertie : somme des carrés des distances à son centre
        let d = m.transform(&x).unwrap();
        let inertia: f32 = d.iter().zip(&labels).map(|(r, l)| r[*l].powi(2)).sum();
        assert!((inertia - m.inertia()).abs() < 1e-3 * m.inertia(), "{inertia} != {}", m.inertia());
        // `assign` donne les deux d'un coup, les mêmes
        assert_eq!(m.assign(&x).unwrap(), (labels, d));
    }

    #[test]
    fn same_seed_same_result() {
        let x = blobs();
        let run = |seed| {
            let mut m = KMeans::new(4).with_seed(seed).with_n_init(3);
            m.fit(&x).unwrap();
            (m.centers().to_vec(), m.inertia().to_bits(), m.n_iter())
        };
        assert_eq!(run(7), run(7));
    }

    #[test]
    fn matches_sklearn_from_given_centres() {
        // scikit-learn 1.8 : KMeans(3, init=..., n_init=1, algorithm="lloyd").fit(x)
        let x: Vec<Vec<f32>> =
            [[1.0, 2.0], [1.5, 1.8], [5.0, 8.0], [8.0, 8.0], [1.0, 0.6], [9.0, 11.0], [8.0, 2.0], [10.0, 2.0], [9.0, 3.0]]
                .map(|r| r.to_vec())
                .to_vec();
        let init = vec![vec![1.0, 2.0], vec![5.0, 8.0], vec![8.0, 2.0]];
        let mut m = KMeans::new(3).with_init(init);
        m.fit(&x).unwrap();
        assert_eq!(m.predict(&x).unwrap(), [0, 0, 1, 1, 0, 1, 2, 2, 2]);
        let expected = [[1.1666666, 1.4666667], [7.3333335, 9.0], [9.0, 2.3333333]];
        for (c, e) in m.centers().iter().zip(expected) {
            assert!(c.iter().zip(e).all(|(a, b)| (a - b).abs() < 1e-5), "{c:?} != {e:?}");
        }
        assert!((m.inertia() - 18.646667).abs() < 1e-4, "{}", m.inertia());
        assert_eq!(m.n_iter(), 2);
    }

    #[test]
    fn an_empty_group_takes_the_farthest_row() {
        // le centre (100, 100) n'attire personne : il reprend la ligne la plus loin du sien
        let x = [[0.0], [1.0], [2.0], [10.0]].map(|r| r.to_vec()).to_vec();
        let mut m = KMeans::new(2).with_init(vec![vec![1.0], vec![100.0]]).with_max_iter(1);
        m.fit(&x).unwrap();
        assert_eq!(m.centers(), &[vec![1.0], vec![10.0]]);
        assert_eq!(m.predict(&x).unwrap(), [0, 0, 0, 1]);
    }

    #[test]
    fn clear_groups_survive_reordering_other_seeds_and_doubled_rows() {
        let x = blobs();
        let sorted = |m: &KMeans| {
            let mut c = m.centers().to_vec();
            c.sort_by(|a, b| a.partial_cmp(b).unwrap());
            c
        };
        let fit = |x: &[Vec<f32>], seed| {
            let mut m = KMeans::new(3).with_seed(seed);
            m.fit(x).unwrap();
            m
        };
        let base = fit(&x, 0);
        let mut reversed = x.clone();
        reversed.reverse();
        let doubled: Vec<Vec<f32>> = x.iter().flat_map(|r| [r.clone(), r.clone()]).collect();
        for (what, m, factor) in [("graine 7", fit(&x, 7), 1.0), ("ordre inverse", fit(&reversed, 0), 1.0), ("lignes doublées", fit(&doubled, 3), 2.0)] {
            for (a, b) in sorted(&m).iter().zip(sorted(&base)) {
                assert!(a.iter().zip(&b).all(|(u, v)| (u - v).abs() < 1e-5), "{what} : {a:?} != {b:?}");
            }
            assert!((m.inertia() - factor * base.inertia()).abs() < 1e-4 * base.inertia().max(1.0), "{what} : {}", m.inertia());
        }
        // une colonne, k = nombre de lignes : chaque ligne est son propre centre
        let line: Vec<Vec<f32>> = [3.0, -1.0, 7.5, 0.0].map(|v| vec![v]).to_vec();
        let mut m = KMeans::new(4);
        m.fit(&line).unwrap();
        assert_eq!(m.inertia(), 0.0);
        let groups = m.predict(&line).unwrap();
        for (row, g) in line.iter().zip(groups) {
            assert_eq!(m.centers()[g], *row);
        }
        // distances euclidiennes, pas leurs carrés
        let d = m.transform(&[vec![1.0]]).unwrap();
        assert_eq!(d[0].iter().map(|v| v * 1000.0).map(f32::round).collect::<Vec<_>>(), m.centers().iter().map(|c| ((c[0] - 1.0).abs() * 1000.0).round()).collect::<Vec<_>>());
    }

    #[test]
    fn elbow_gives_one_inertia_per_k_and_they_go_down() {
        let x = blobs();
        let inertias = elbow(&KMeans::new(1).with_seed(1), &x, &[1, 2, 3, 4]).unwrap();
        assert_eq!(inertias.len(), 4);
        assert!(inertias.windows(2).all(|w| w[1] <= w[0]), "{inertias:?}");
        // au coude : de 2 à 3 groupes l'inertie chute, de 3 à 4 presque plus
        assert!(inertias[1] - inertias[2] > 10.0 * (inertias[2] - inertias[3]), "{inertias:?}");
    }

    #[test]
    fn bad_inputs_are_typed_errors() {
        let x = blobs();
        let name = |r: Result<(), ForgeError>| match r {
            Err(ForgeError::InvalidParameter { name, .. }) => name,
            r => panic!("{r:?}"),
        };
        assert_eq!(name(KMeans::new(0).fit(&x)), "k");
        assert_eq!(name(KMeans::new(31).fit(&x)), "k");
        assert_eq!(name(KMeans::new(2).with_max_iter(0).fit(&x)), "max_iter");
        assert_eq!(name(KMeans::new(2).with_n_init(0).fit(&x)), "n_init");
        assert_eq!(name(KMeans::new(2).with_tolerance(-1.0).fit(&x)), "tol");
        assert_eq!(name(KMeans::new(2).fit(&[vec![1.0], vec![f32::NAN]])), "feature value");
        // trois lignes, mais deux seulement différentes
        assert_eq!(name(KMeans::new(3).fit(&[vec![1.0], vec![1.0], vec![2.0]])), "k");
        assert!(matches!(KMeans::new(1).fit(&[]), Err(ForgeError::EmptyData { .. })));
        assert!(matches!(KMeans::new(1).fit(&[vec![1.0], vec![1.0, 2.0]]), Err(ForgeError::LengthMismatch { .. })));
        assert!(matches!(KMeans::new(2).with_init(vec![vec![1.0]]).fit(&x), Err(ForgeError::InvalidConfig { .. })));
        assert!(matches!(KMeans::new(2).predict(&x), Err(ForgeError::NotFitted)));
        let mut m = KMeans::new(2);
        m.fit(&x).unwrap();
        assert!(matches!(m.predict(&[vec![1.0]]), Err(ForgeError::LengthMismatch { .. })));
        assert!(matches!(m.predict(&[vec![1.0, f32::INFINITY]]), Err(ForgeError::InvalidParameter { .. })));
    }

    /// Plus de lignes, en quatre paquets qui se chevauchent : des essais qui ne finissent
    /// pas tous au même endroit.
    fn cloud() -> Vec<Vec<f32>> {
        (0..400)
            .map(|i| {
                let a = i as f32 * 0.37;
                let (cx, cy) = [(0.0, 0.0), (3.0, 1.0), (1.0, 4.0), (5.0, 5.0)][i % 4];
                vec![cx + a.sin() * 1.6, cy + (a * 1.3).cos() * 1.4, (a * 0.7).sin()]
            })
            .collect()
    }

    fn summary(m: &KMeans) -> (Vec<Vec<u32>>, u32, usize) {
        (m.centers().iter().map(|c| c.iter().map(|v| v.to_bits()).collect()).collect(), m.inertia().to_bits(), m.n_iter())
    }

    #[test]
    fn progress_comes_before_each_restart_in_order_and_changes_nothing() {
        let x = cloud();
        let mut plain = KMeans::new(4).with_seed(3).with_n_init(6).with_parallelism(Parallelism::SEQUENTIAL);
        plain.fit(&x).unwrap();
        for threads in [1, 3, 14] {
            let mut calls = Vec::new();
            let mut m = KMeans::new(4).with_seed(3).with_n_init(6).with_parallelism(Parallelism::new(threads));
            m.fit_with_progress(&x, &mut |done, total| {
                calls.push((done, total));
                Control::Continue
            })
            .unwrap();
            assert_eq!(calls, (0..6).map(|d| (d, 6)).collect::<Vec<_>>(), "{threads} threads");
            assert_eq!(summary(&m), summary(&plain), "{threads} threads");
        }
    }

    #[test]
    fn a_stop_keeps_the_best_finished_restart_and_none_finished_is_cancelled() {
        let x = cloud();
        // les 3 premiers départs sont ceux d'un `n_init` de 3 : mêmes tirages, dans l'ordre
        let mut three = KMeans::new(4).with_seed(9).with_n_init(3);
        three.fit(&x).unwrap();
        for threads in [1, 4] {
            let mut m = KMeans::new(4).with_seed(9).with_n_init(10).with_parallelism(Parallelism::new(threads));
            m.fit_with_progress(&x, &mut |done, _| if done == 3 { Control::Stop } else { Control::Continue }).unwrap();
            assert_eq!(summary(&m), summary(&three), "{threads} threads");
            let mut none = KMeans::new(4).with_parallelism(Parallelism::new(threads));
            let r = none.fit_with_progress(&x, &mut |_, _| Control::Stop);
            assert!(matches!(r, Err(ForgeError::Cancelled { context: "KMeans::fit" })), "{r:?}");
            assert!(none.centers().is_empty());
        }
    }

    #[test]
    fn a_cancel_stops_the_lloyd_loop_and_keeps_nothing() {
        let x = cloud();
        for threads in [1, 4] {
            // l'annulation arrive au milieu des itérations du premier essai
            let checks = Arc::new(AtomicUsize::new(0));
            let counter = checks.clone();
            let cancel: crate::parallel::PauseCheck = Arc::new(move || counter.fetch_add(1, Ordering::SeqCst) >= 3);
            let mut m = KMeans::new(4).with_n_init(50).with_tolerance(0.0).with_parallelism(Parallelism::new(threads).with_cancel(cancel));
            let r = m.fit(&x);
            assert!(matches!(r, Err(ForgeError::Cancelled { context: "KMeans::fit" })), "{r:?}");
            assert!(m.centers().is_empty());
            // 50 essais complets demanderaient des centaines de relectures
            assert!(checks.load(Ordering::SeqCst) < 60, "{threads} threads : {}", checks.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn a_pause_holds_each_restart_at_its_next_iteration_without_changing_the_result() {
        let x = cloud();
        let mut plain = KMeans::new(4).with_seed(5);
        plain.fit(&x).unwrap();
        for threads in [1, 4] {
            let paused = Arc::new(AtomicBool::new(true));
            let (check, waited) = (paused.clone(), Arc::new(AtomicUsize::new(0)));
            let count = waited.clone();
            let pause: crate::parallel::PauseCheck = Arc::new(move || {
                let on = check.load(Ordering::SeqCst);
                if on {
                    count.fetch_add(1, Ordering::SeqCst);
                }
                on
            });
            let released = Arc::new(AtomicBool::new(false));
            let flag = released.clone();
            let release = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(80));
                flag.store(true, Ordering::SeqCst);
                paused.store(false, Ordering::SeqCst);
            });
            let mut m = KMeans::new(4).with_seed(5).with_parallelism(Parallelism::new(threads).with_pause(pause));
            m.fit(&x).unwrap();
            // l'entraînement n'a pas pu finir avant la reprise
            assert!(released.load(Ordering::SeqCst), "{threads} threads");
            release.join().unwrap();
            // sur plusieurs threads, le pool partagé peut faire attendre le départ (un autre test
            // qui l'utilise) : la pause n'est alors peut-être jamais vue. Sur un thread, pas de pool
            // et pas d'attente du planificateur : c'est Lloyd qui a attendu.
            if threads == 1 {
                assert!(waited.load(Ordering::SeqCst) >= 1);
            }
            assert_eq!(summary(&m), summary(&plain), "{threads} threads");
        }
    }

    #[test]
    fn the_curve_gives_the_inertia_of_elbow_and_the_silhouette_of_each_fitted_model() {
        use crate::model::evaluate::evaluate_clusters;
        let x = cloud();
        let template = KMeans::new(1).with_seed(2).with_n_init(4);
        let ks: Vec<usize> = (1..=6).collect();
        let inertias = elbow(&template, &x, &ks).unwrap();
        let mut reference: Option<Vec<ElbowPoint>> = None;
        for threads in [1, 3, 14] {
            let mut calls = Vec::new();
            let t = template.clone().with_parallelism(Parallelism::new(threads));
            let curve = elbow_curve(&t, &x, &ks, &mut |done, total| {
                calls.push((done, total));
                Control::Continue
            })
            .unwrap();
            // 6 k × 4 essais, puis une silhouette par k
            assert_eq!(calls, (0..30).map(|d| (d, 30)).collect::<Vec<_>>(), "{threads} threads");
            assert_eq!(curve.iter().map(|p| p.k).collect::<Vec<_>>(), ks);
            assert_eq!(curve.iter().map(|p| p.inertia.to_bits()).collect::<Vec<_>>(), inertias.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!(curve[0].silhouette, None, "un seul groupe : pas de silhouette");
            match &reference {
                Some(r) => assert_eq!(&curve, r, "{threads} threads"),
                None => reference = Some(curve),
            }
        }
        // chaque point est le modèle de `fit` pour ce k, et sa silhouette celle de son bilan
        let curve = reference.unwrap();
        for p in &curve[1..] {
            let mut m = KMeans::new(p.k).with_seed(2).with_n_init(4);
            m.fit(&x).unwrap();
            assert_eq!(m.inertia().to_bits(), p.inertia.to_bits(), "k = {}", p.k);
            assert_eq!(evaluate_clusters(&m, &x).unwrap().silhouette, p.silhouette, "k = {}", p.k);
        }
    }

    #[test]
    fn the_curve_stops_or_refuses_as_a_whole() {
        let x = cloud();
        let template = KMeans::new(1).with_n_init(2);
        for stop_at in [0, 5, 13] {
            let r = elbow_curve(&template, &x, &[2, 3, 4, 5, 6], &mut |done, _| if done == stop_at { Control::Stop } else { Control::Continue });
            assert!(matches!(r, Err(ForgeError::Cancelled { context: "elbow" })), "{stop_at} : {r:?}");
        }
        let cancelled = template.clone().with_parallelism(Parallelism::new(3).with_cancel(Arc::new(|| true)));
        assert!(matches!(elbow_curve(&cancelled, &x, &[2, 3], &mut |_, _| Control::Continue), Err(ForgeError::Cancelled { .. })));
        assert!(matches!(elbow(&cancelled, &x, &[2, 3]), Err(ForgeError::Cancelled { .. })));
        // un k impossible : la même erreur qu'`elbow`, avant tout calcul
        let few = [[0.0], [1.0], [5.0]].map(|r| r.to_vec()).to_vec();
        match elbow_curve(&KMeans::new(1), &few, &[2, 4], &mut |_, _| panic!("rien ne doit commencer")) {
            Err(ForgeError::InvalidParameter { context: "elbow", name: "k", value, .. }) => assert_eq!(value, 4.0),
            r => panic!("{r:?}"),
        }
    }

    #[test]
    fn elbow_checks_every_k_before_fitting_and_names_the_bad_one() {
        let x = [[0.0], [1.0], [5.0]].map(|r| r.to_vec()).to_vec();
        match elbow(&KMeans::new(1), &x, &[1, 2, 4]) {
            Err(ForgeError::InvalidParameter { context: "elbow", name: "k", value, .. }) => assert_eq!(value, 4.0),
            r => panic!("{r:?}"),
        }
    }
}
