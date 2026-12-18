//! Le nombre de threads ne change aucun résultat : recherche sur grille, validation
//! croisée, k-means et coude donnent, bit pour bit, la même chose sur 1 thread, sur
//! plusieurs, sur tous les cœurs (0) et sur plus de threads que de travaux.

use ml::{
    cluster::{
        Clusterer,
        kmeans::{KMeans, elbow},
    },
    error::error::ForgeError,
    model::{callback::Control, model::Task},
    model_selection::{
        cross_validation::cross_validate_with_names,
        grid_search::{GridSearch, GridSearchResult, SearchEvent},
        kfold::{Cv, KFold},
        search_space::SearchSpace,
    },
    parallel::Parallelism,
};

/// 1 thread, quelques-uns, tous les cœurs, et bien plus que de travaux.
const THREADS: [usize; 5] = [1, 0, 2, 3, 64];

// Un générateur fixe : les mêmes données à chaque exécution
fn noise(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn rows(n: usize, width: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut s = seed;
    (0..n).map(|_| (0..width).map(|_| noise(&mut s) * 4.0).collect()).collect()
}

fn regression(n: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
    let x = rows(n, 3, 1);
    let mut s = 7;
    let y = x.iter().map(|r| 1.5 * r[0] - 2.0 * r[1] + 0.5 * r[2] + noise(&mut s)).collect();
    (x, y)
}

fn classes(n: usize, k: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
    let x = rows(n, 2, 3);
    let mut s = 11;
    let y = x
        .iter()
        .map(|r| {
            let v = r[0] + 0.7 * r[1] + noise(&mut s);
            ((v + 4.0) / 8.0 * k as f32).clamp(0.0, k as f32 - 1.0).floor()
        })
        .collect();
    (x, y)
}

// Ce qui doit être identique : tout le rapport, et les prédictions du modèle final
fn fingerprint(result: &Result<GridSearchResult, ForgeError>, x: &[Vec<f32>]) -> String {
    match result {
        Ok(r) => {
            let predictions = r.best_model.as_ref().map(|m| m.predict(x).unwrap().iter().map(|p| p.to_bits()).collect::<Vec<_>>());
            format!("{:?}\n{predictions:?}", r.report)
        }
        Err(e) => format!("error: {e:?}"),
    }
}

fn single(space: &SearchSpace) -> Result<Box<dyn ml::model::model::Model>, ForgeError> {
    space.build(&space.single()?)
}

fn search_on(space: &SearchSpace, x: &[Vec<f32>], y: &[f32], parallelism: Parallelism) -> Result<GridSearchResult, ForgeError> {
    GridSearch::new(space.param_grid(), |p| space.build(p))
        .with_cv(Cv::Auto(KFold::new(4).with_shuffle(5)))
        .with_parallelism(parallelism)
        .fit(x, y)
}

fn same_for_every_thread_count(space: SearchSpace, x: &[Vec<f32>], y: &[f32]) {
    let reference = fingerprint(&search_on(&space, x, y, Parallelism::SEQUENTIAL), x);
    for threads in THREADS {
        let other = fingerprint(&search_on(&space, x, y, Parallelism::new(threads)), x);
        assert_eq!(other, reference, "{} threads, {}", threads, space.model_name());
    }
}

#[test]
fn grid_search_regression_with_penalties_is_the_same_on_any_number_of_threads() {
    let (x, y) = regression(120);
    same_for_every_thread_count(
        SearchSpace::MultipleLinearRegression {
            lr: vec![0.01, 0.05],
            epochs: vec![150],
            alpha: vec![0.0, 0.1, 1.0],
            l1_ratio: Some(vec![0.0, 0.5, 1.0]),
            tol: None,
        },
        &x,
        &y,
    );
    same_for_every_thread_count(
        SearchSpace::DecisionTree { task: Task::Regression, max_depth: Some(vec![1, 3, 6]), min_samples_split: vec![2, 10] },
        &x,
        &y,
    );
}

#[test]
fn grid_search_binary_and_multiclass_are_the_same_on_any_number_of_threads() {
    for k in [2, 4] {
        let (x, y) = classes(150, k);
        same_for_every_thread_count(
            SearchSpace::LogisticRegression {
                lr: vec![0.05, 0.2],
                epochs: vec![80],
                alpha: Some(vec![0.0, 0.05]),
                l1_ratio: Some(vec![0.0, 1.0]),
                tol: Some(1e-4),
            },
            &x,
            &y,
        );
        same_for_every_thread_count(SearchSpace::KNearestNeighbors { k: vec![1, 3, 7, 15] }, &x, &y);
        same_for_every_thread_count(
            SearchSpace::DecisionTree { task: Task::Classification, max_depth: None, min_samples_split: vec![2, 5, 20] },
            &x,
            &y,
        );
    }
}

#[test]
fn cross_validation_is_the_same_on_any_number_of_threads() {
    let names: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
    let (x, y) = classes(150, 3);
    let cv = Cv::Auto(KFold::new(5).with_shuffle(2));
    let run = |threads, names: &[String]| {
        let mut announced = Vec::new();
        let report = cross_validate_with_names(
            || single(&SearchSpace::LogisticRegression { lr: vec![0.1], epochs: vec![60], alpha: Some(vec![0.01]), l1_ratio: None, tol: None }),
            &x,
            &y,
            &cv,
            None,
            names,
            &mut |done, total| {
                announced.push((done, total));
                Control::Continue
            },
            Parallelism::new(threads),
        );
        (format!("{report:?}"), announced)
    };
    for names in [&names[..], &[]] {
        let reference = run(1, names);
        assert_eq!(reference.1, (0..5).map(|d| (d, 5)).collect::<Vec<_>>());
        for threads in THREADS {
            assert_eq!(run(threads, names), reference, "{threads} threads");
        }
    }
}

#[test]
fn kmeans_restarts_and_elbow_are_the_same_on_any_number_of_threads() {
    let x = rows(600, 3, 9);
    let fit = |threads| {
        let mut m = KMeans::new(5).with_n_init(7).with_seed(3).with_parallelism(Parallelism::new(threads));
        m.fit(&x).unwrap();
        let bits = |v: &[Vec<f32>]| v.iter().flatten().map(|c| c.to_bits()).collect::<Vec<_>>();
        (bits(m.centers()), m.inertia().to_bits(), m.n_iter(), m.predict(&x).unwrap())
    };
    let reference = fit(1);
    let curve = |threads| {
        let template = KMeans::new(1).with_n_init(4).with_seed(8).with_parallelism(Parallelism::new(threads));
        elbow(&template, &x, &[1, 2, 3, 5, 8]).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    let reference_curve = curve(1);
    for threads in THREADS {
        assert_eq!(fit(threads), reference, "{threads} threads");
        assert_eq!(curve(threads), reference_curve, "{threads} threads");
    }
    // le coude refait exactement `fit` pour chaque k
    let mut alone = KMeans::new(3).with_n_init(4).with_seed(8);
    alone.fit(&x).unwrap();
    assert_eq!(reference_curve[2], alone.inertia().to_bits());
}

#[test]
fn a_stop_in_the_middle_of_a_parallel_search_keeps_what_one_thread_keeps() {
    let (x, y) = classes(200, 3);
    // des entraînements assez longs pour que des plis tournent encore au moment de l'arrêt
    let space = SearchSpace::LogisticRegression { lr: vec![0.01, 0.05, 0.1, 0.2, 0.3], epochs: vec![400], alpha: None, l1_ratio: None, tol: None };
    let stopped = |threads, at: usize| {
        let mut seen = Vec::new();
        let result = GridSearch::new(space.param_grid(), |p| space.build(p))
            .with_cv(Cv::Auto(KFold::new(3).with_shuffle(1)))
            .with_parallelism(Parallelism::new(threads))
            .fit_with_events(&x, &y, &mut |e| match e {
                SearchEvent::Training { done, total } => {
                    seen.push(done);
                    if done == at && done < total { Control::Stop } else { Control::Continue }
                }
                SearchEvent::Epoch(_) => Control::Continue,
            });
        (fingerprint(&result, &x), seen)
    };
    // arrêt au 2e pli du candidat 2 : les candidats 0 et 1 sont gardés
    for at in [7, 1, 12] {
        let reference = stopped(1, at);
        for threads in [2, 4, 14] {
            assert_eq!(stopped(threads, at), reference, "{threads} threads, arrêt à {at}");
        }
    }
    assert!(stopped(1, 1).0.starts_with("error: Cancelled"));
    assert!(stopped(4, 7).0.contains("stopped_early: true"));
}

#[test]
fn a_failing_job_gives_the_error_of_the_first_failing_job() {
    let (x, y) = regression(80);
    // un pas énorme : la descente diverge, pour chaque candidat ou pour certains
    for lr in [vec![1e6, 1e7, 1e8], vec![0.05, 1e7, 0.01]] {
        let space = SearchSpace::MultipleLinearRegression { lr, epochs: vec![200], alpha: vec![0.0], l1_ratio: None, tol: None };
        same_for_every_thread_count(space, &x, &y);
    }
    // la validation croisée renvoie l'erreur du premier pli en échec
    let cv = Cv::KFold(KFold::new(4));
    let failing = |threads| {
        let r = cross_validate_with_names(
            || single(&SearchSpace::MultipleLinearRegression { lr: vec![1e7], epochs: vec![200], alpha: vec![0.0], l1_ratio: None, tol: None }),
            &x,
            &y,
            &cv,
            None,
            &[],
            &mut |_, _| Control::Continue,
            Parallelism::new(threads),
        );
        format!("{r:?}")
    };
    let reference = failing(1);
    assert!(reference.starts_with("Err("), "{reference}");
    for threads in THREADS {
        assert_eq!(failing(threads), reference);
    }
}

// Un modèle qui échoue quand la ligne repère est dans le pli de test
struct FailsOn {
    inner: ml::linear::multiple_linear::MultipleLinearRegression,
    marker: Option<f32>,
    panics: bool,
}

impl ml::model::model::Model for FailsOn {
    fn name(&self) -> &'static str {
        "FailsOn"
    }
    fn task(&self) -> Task {
        Task::Regression
    }
    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        self.fit_with_callback(x, y, &mut |_| Control::Continue)
    }
    fn fit_with_callback(
        &mut self,
        x: &[Vec<f32>],
        y: &[f32],
        callback: &mut dyn FnMut(ml::model::callback::EpochInfo) -> Control,
    ) -> Result<(), ForgeError> {
        if let Some(m) = self.marker {
            if !x.iter().any(|r| r[0] == m) {
                if self.panics {
                    panic!("panique voulue");
                }
                return Err(ForgeError::Diverged { epoch: 7 });
            }
        }
        self.inner.fit_with_callback(x, y, callback)
    }
    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        self.inner.predict(x)
    }
}

// x[0] = i / 10 : la ligne repère du pli f (KFold(3) sans mélange, 30 lignes) est 10 f / 10
fn marked_rows() -> (Vec<Vec<f32>>, Vec<f32>) {
    let x: Vec<Vec<f32>> = (0..30).map(|i| vec![i as f32 / 10.0, (i % 7) as f32]).collect();
    let y = x.iter().map(|r| r[0] * 2.0 - r[1]).collect();
    (x, y)
}

#[test]
fn a_candidate_failing_on_its_first_middle_or_last_fold_is_the_same_on_any_number_of_threads() {
    let (x, y) = marked_rows();
    // candidat c : None = sain, Some(f) = échoue sur le pli f
    let plans: [&[Option<usize>]; 4] = [
        &[None, Some(0), None, Some(2), None],
        &[Some(1), None, None],
        &[None, None, Some(2)],
        &[Some(0), Some(1), Some(2)],
    ];
    for plan in plans {
        let grid = ml::model_selection::grid_search::ParamGrid::new().add_usize("c", &(0..plan.len()).collect::<Vec<_>>());
        let run = |threads, stop_at: usize| {
            let mut seen = Vec::new();
            let result = GridSearch::new(grid.clone(), |p| {
                let fold = plan[p.get_usize("c")?];
                let model: Box<dyn ml::model::model::Model> = Box::new(FailsOn {
                    inner: ml::linear::multiple_linear::MultipleLinearRegression::new(0.02, 300),
                    marker: fold.map(|f| f as f32),
                    panics: false,
                });
                Ok(model)
            })
            .with_cv(Cv::KFold(KFold::new(3)))
            .with_parallelism(Parallelism::new(threads))
            .fit_with_events(&x, &y, &mut |e| match e {
                SearchEvent::Training { done, .. } => {
                    seen.push(done);
                    if done == stop_at { Control::Stop } else { Control::Continue }
                }
                SearchEvent::Epoch(_) => Control::Continue,
            });
            (fingerprint(&result, &x), seen)
        };
        for stop_at in [usize::MAX, 1, 4, 7] {
            let reference = run(1, stop_at);
            for threads in [2, 3, 14, 64] {
                for _ in 0..5 {
                    assert_eq!(run(threads, stop_at), reference, "{plan:?}, {threads} threads, arrêt à {stop_at}");
                }
            }
        }
    }
}


#[test]
fn a_panic_in_a_job_that_one_thread_never_runs_does_not_reach_the_caller() {
    let (x, y) = marked_rows();
    // le candidat 3 panique sur son pli 1, mais l'arrêt arrive avant lui : 1 thread ne
    // l'entraîne jamais, plusieurs threads peuvent l'avoir démarré en avance
    let run = |threads, panicking: usize, stop_at: usize| {
        let grid = ml::model_selection::grid_search::ParamGrid::new().add_usize("c", &[0, 1, 2, 3]);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let result = GridSearch::new(grid, |p| {
                let c = p.get_usize("c")?;
                let model: Box<dyn ml::model::model::Model> = Box::new(FailsOn {
                    inner: ml::linear::multiple_linear::MultipleLinearRegression::new(0.02, 300),
                    marker: (c == panicking).then_some(1.0),
                    panics: c == 3,
                });
                Ok(model)
            })
            .with_cv(Cv::KFold(KFold::new(3)))
            .with_refit(false)
            .with_parallelism(Parallelism::new(threads))
            .fit_with_events(&x, &y, &mut |e| match e {
                SearchEvent::Training { done, .. } if done == stop_at => Control::Stop,
                _ => Control::Continue,
            });
            fingerprint(&result, &x)
        }))
        .map_err(|_| "panique")
    };
    for (panicking, stop_at) in [(3, 7), (3, 1)] {
        let reference = run(1, panicking, stop_at);
        assert!(reference.is_ok(), "1 thread ne lance jamais le candidat qui panique");
        for threads in [2, 4, 14] {
            assert_eq!(run(threads, panicking, stop_at), reference, "{threads} threads, arrêt à {stop_at}");
        }
    }
}

// Échoue sur le pli dont la ligne repère `error_on` est en test, panique sur celui de `panic_on`
struct Trap {
    inner: ml::linear::multiple_linear::MultipleLinearRegression,
    error_on: Option<f32>,
    panic_on: Option<f32>,
}

impl ml::model::model::Model for Trap {
    fn name(&self) -> &'static str {
        "Trap"
    }
    fn task(&self) -> Task {
        Task::Regression
    }
    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        self.fit_with_callback(x, y, &mut |_| Control::Continue)
    }
    fn fit_with_callback(
        &mut self,
        x: &[Vec<f32>],
        y: &[f32],
        callback: &mut dyn FnMut(ml::model::callback::EpochInfo) -> Control,
    ) -> Result<(), ForgeError> {
        let tested = |m: Option<f32>| m.is_some_and(|m| !x.iter().any(|r| r[0] == m));
        if tested(self.panic_on) {
            panic!("panique voulue");
        }
        if tested(self.error_on) {
            return Err(ForgeError::Diverged { epoch: 7 });
        }
        self.inner.fit_with_callback(x, y, callback)
    }
    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        self.inner.predict(x)
    }
}

#[test]
fn a_panic_reaches_the_caller_only_where_one_thread_meets_it_and_after_the_same_events() {
    let (x, y) = marked_rows();
    // (candidat, pli en erreur, pli qui panique) ; 4 candidats × 3 plis, sans arrêt
    let cases: [(usize, Option<usize>, Option<usize>); 3] = [
        (1, Some(0), Some(2)), // échoue au pli 0 : son pli 2 n'est jamais entraîné
        (0, None, Some(1)),    // panique au pli 1 du premier candidat : après les événements 0 et 1
        (2, None, Some(0)),
    ];
    for (candidate, error_on, panic_on) in cases {
        let run = |threads| {
            let mut seen = Vec::new();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let grid = ml::model_selection::grid_search::ParamGrid::new().add_usize("c", &[0, 1, 2, 3]);
                let result = GridSearch::new(grid, |p| {
                    let c = p.get_usize("c")?;
                    let model: Box<dyn ml::model::model::Model> = Box::new(Trap {
                        inner: ml::linear::multiple_linear::MultipleLinearRegression::new(0.02, 300),
                        error_on: error_on.filter(|_| c == candidate).map(|f| f as f32),
                        panic_on: panic_on.filter(|_| c == candidate).map(|f| f as f32),
                    });
                    Ok(model)
                })
                .with_cv(Cv::KFold(KFold::new(3)))
                .with_refit(false)
                .with_parallelism(Parallelism::new(threads))
                .fit_with_events(&x, &y, &mut |e| {
                    if let SearchEvent::Training { done, .. } = e {
                        seen.push(done);
                    }
                    Control::Continue
                });
                fingerprint(&result, &x)
            }))
            .map_err(|_| "panique");
            (outcome, seen)
        };
        let reference = run(1);
        for threads in [2, 4, 14] {
            for _ in 0..5 {
                assert_eq!(run(threads), reference, "candidat {candidate}, {threads} threads");
            }
        }
    }
}

// Compte les epochs et les entraînements finis, pour voir ce qui tourne pendant une pause
struct Counted {
    inner: ml::linear::multiple_linear::MultipleLinearRegression,
    epochs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    finished: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl ml::model::model::Model for Counted {
    fn name(&self) -> &'static str {
        "Counted"
    }
    fn task(&self) -> Task {
        Task::Regression
    }
    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        self.fit_with_callback(x, y, &mut |_| Control::Continue)
    }
    fn fit_with_callback(
        &mut self,
        x: &[Vec<f32>],
        y: &[f32],
        callback: &mut dyn FnMut(ml::model::callback::EpochInfo) -> Control,
    ) -> Result<(), ForgeError> {
        use std::sync::atomic::Ordering::SeqCst;
        self.inner.fit_with_callback(x, y, &mut |info| {
            self.epochs.fetch_add(1, SeqCst);
            callback(info)
        })?;
        self.finished.fetch_add(1, SeqCst);
        Ok(())
    }
    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        self.inner.predict(x)
    }
}

#[test]
fn during_a_pause_running_folds_wait_and_the_stop_keeps_what_one_thread_keeps() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    };
    let (x, y) = regression(2_000);
    // comme Forge Lab : la pause est lue à l'événement 4 ; l'événement suivant attend la fin
    // de la pause, et « Arrêter » (depuis un autre thread) lève la pause et arrête la recherche
    let run = |threads: usize| {
        let (paused, stop) = (Arc::new(AtomicBool::new(false)), AtomicBool::new(false));
        let (epochs, finished) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let check = paused.clone();
        let setting = Parallelism::new(threads).with_pause(Arc::new(move || check.load(SeqCst)));
        let mut seen = Vec::new();
        let (result, during_pause) = std::thread::scope(|scope| {
            let user = scope.spawn(|| {
                while !paused.load(SeqCst) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                // le temps que chaque entraînement en cours atteigne son epoch suivante
                std::thread::sleep(std::time::Duration::from_millis(40));
                let before = (epochs.load(SeqCst), finished.load(SeqCst));
                std::thread::sleep(std::time::Duration::from_millis(200));
                let after = (epochs.load(SeqCst), finished.load(SeqCst));
                stop.store(true, SeqCst);
                paused.store(false, SeqCst);
                (before, after)
            });
            let result = GridSearch::new(ml::model_selection::grid_search::ParamGrid::new().add_f32("lr", &[0.001, 0.002, 0.003, 0.004, 0.005, 0.006]), |p| {
                let model: Box<dyn ml::model::model::Model> = Box::new(Counted {
                    inner: ml::linear::multiple_linear::MultipleLinearRegression::new(p.get_f32("lr")?, 40_000),
                    epochs: epochs.clone(),
                    finished: finished.clone(),
                });
                Ok(model)
            })
            .with_cv(Cv::KFold(KFold::new(3)))
            .with_refit(false)
            .with_parallelism(setting)
            .fit_with_events(&x, &y, &mut |e| match e {
                SearchEvent::Training { done, total } if done < total => {
                    seen.push(done);
                    if done == 4 {
                        paused.store(true, SeqCst);
                        return Control::Continue;
                    }
                    while paused.load(SeqCst) {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    if stop.swap(false, SeqCst) { Control::Stop } else { Control::Continue }
                }
                _ => Control::Continue,
            });
            (fingerprint(&result, &x), user.join().unwrap())
        });
        (result, seen, during_pause)
    };
    let (reference, reference_seen, _) = run(1);
    // arrêt à l'événement 5 : seul le candidat 0 était fini
    assert_eq!(reference_seen, vec![0, 1, 2, 3, 4, 5]);
    assert!(reference.contains("stopped_early: true"));
    for threads in [2, 4, 14] {
        let (result, seen, (before, after)) = run(threads);
        assert_eq!(after, before, "{threads} threads : des entraînements ont avancé pendant la pause");
        assert_eq!((result, seen), (reference.clone(), reference_seen.clone()), "{threads} threads");
    }
}
