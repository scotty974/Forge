//! Des entraînements indépendants en même temps, sur plusieurs cœurs (rayon).
//!
//! Seuls des travaux entiers sont répartis : les plis d'une validation croisée, les
//! candidats × plis d'une recherche sur grille, les essais de k-means, les `k` du coude.
//! Pause (`Parallelism::with_pause`) et annulation (`Parallelism::with_cancel`) sont lues
//! par chaque travail à chaque epoch (itération de Lloyd pour k-means).
//! Chaque entraînement reste sur un seul thread, et ses résultats sont rangés dans
//! l'ordre des travaux puis combinés dans cet ordre : le résultat ne dépend donc pas du
//! nombre de threads, et reste identique, bit pour bit, à celui d'un calcul sur un seul cœur.
//!
//! Les threads viennent d'un pool propre à Forge (un par taille, gardé pour les appels
//! suivants), jamais du pool global de rayon. Un travail lancé depuis l'un de ces threads
//! s'exécute sur place : une recherche sur grille parallèle ne démarre pas un second pool
//! par candidat.

use std::{
    collections::HashMap,
    fmt,
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::Duration,
};

use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};

/// Au plus ce nombre de threads par processeur logique (`available_parallelism`, ce que ce
/// module appelle « cœurs ») : au-delà, `Parallelism::new` est ramené à
/// `MAX_THREADS_PER_CORE × cœurs` (plus de threads n'accélère rien et coûte de la mémoire).
pub const MAX_THREADS_PER_CORE: usize = 4;

/// Ce qui dit aux entraînements en cours de se mettre en pause (voir `Parallelism::with_pause`).
pub type PauseCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// Le nombre de threads qu'un calcul peut occuper pour ses travaux indépendants.
///
/// - `Parallelism::default()` (ou `ALL_CORES`, ou `new(0)`) : tous les cœurs de la machine ;
/// - `Parallelism::SEQUENTIAL` (ou `new(1)`) : tout sur le thread appelant, sans pool ;
/// - `Parallelism::new(n)` : au plus `n` threads, et au plus `MAX_THREADS_PER_CORE` par cœur.
///
/// Le résultat est le même quel que soit ce réglage : seule la durée change.
///
/// « Cœurs » veut dire processeurs logiques (`std::thread::available_parallelism`). Un calcul
/// lancé depuis un thread de rayon (un pool de Forge, mais aussi le `par_iter` d'un
/// utilisateur) s'exécute sur ce thread, sans nouveaux threads.
#[derive(Clone, Default)]
pub struct Parallelism {
    // 0 : tous les cœurs
    limit: usize,
    pause: Option<PauseCheck>,
    cancel: Option<PauseCheck>,
}

impl fmt::Debug for Parallelism {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Parallelism")
            .field("limit", &self.limit)
            .field("pause", &self.pause.is_some())
            .field("cancel", &self.cancel.is_some())
            .finish()
    }
}

/// Même réglage demandé (pas forcément les threads réellement utilisés :
/// `new(cores) != ALL_CORES`, et `new(100) != new(56)` même si les deux donnent 56 threads), et
/// la même pause et la même annulation : deux rappels ne sont égaux que si c'est le même `Arc`.
impl PartialEq for Parallelism {
    fn eq(&self, other: &Self) -> bool {
        let same = |a: &Option<PauseCheck>, b: &Option<PauseCheck>| match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        self.limit == other.limit && same(&self.pause, &other.pause) && same(&self.cancel, &other.cancel)
    }
}

impl Eq for Parallelism {}

impl Parallelism {
    /// Tous les cœurs de la machine.
    pub const ALL_CORES: Parallelism = Parallelism { limit: 0, pause: None, cancel: None };
    /// Un seul thread : les travaux s'exécutent l'un après l'autre, sur le thread appelant.
    pub const SEQUENTIAL: Parallelism = Parallelism { limit: 1, pause: None, cancel: None };

    /// Au plus `threads` threads ; 0 veut dire tous les cœurs. Au-delà de
    /// `max_threads()`, c'est `max_threads()`.
    pub const fn new(threads: usize) -> Self {
        Parallelism { limit: threads, pause: None, cancel: None }
    }

    /// Tous les cœurs sauf un, et au moins un : de quoi garder une fenêtre réactive.
    pub fn leave_one_core() -> Self {
        Parallelism::new((cores() - 1).max(1))
    }

    /// Le plus grand nombre de threads accepté : `MAX_THREADS_PER_CORE` × cœurs.
    pub fn max_threads() -> usize {
        MAX_THREADS_PER_CORE * cores()
    }

    /// Pause des entraînements : tant que `paused()` répond vrai, chacun attend à son
    /// prochain rappel d'epoch (et aucun nouveau ne démarre), sur un seul thread comme sur
    /// plusieurs. Sans effet sur le résultat. Les essais de k-means (`KMeans`, `elbow`,
    /// `elbow_curve`) attendent à leur prochaine itération de Lloyd. Les modèles sans epochs
    /// (k plus proches voisins, arbres) vont au bout de l'entraînement en cours.
    ///
    /// Les threads d'un calcul en pause restent occupés : un autre calcul avec le même
    /// réglage, lancé pendant ce temps, attend la fin de la pause pour en avoir.
    pub fn with_pause(mut self, paused: PauseCheck) -> Self {
        self.pause = Some(paused);
        self
    }

    /// Annulation : dès que `cancelled()` répond vrai, les entraînements en cours s'arrêtent à
    /// leur prochain rappel d'epoch (itération de Lloyd pour k-means), aucun nouveau ne
    /// démarre, et le calcul renvoie `ForgeError::Cancelled` sans aucun résultat : même le
    /// travail que les autres attendent s'arrête, au lieu d'aller au bout. Contrairement à un
    /// `Control::Stop` (qui garde ce qui est fini), rien n'est gardé.
    ///
    /// Lu par les validations croisées, les recherches sur grille, `KMeans` et `elbow` /
    /// `elbow_curve`. `map` l'ignore. Tant que `cancelled()` répond faux, le résultat n'en
    /// dépend pas.
    pub fn with_cancel(mut self, cancelled: PauseCheck) -> Self {
        self.cancel = Some(cancelled);
        self
    }

    /// Le réglage demandé : `None` pour tous les cœurs.
    pub fn limit(&self) -> Option<usize> {
        (self.limit > 0).then_some(self.limit)
    }

    /// Le nombre de threads utilisés : la limite (au plus `max_threads()`), ou le nombre
    /// de cœurs.
    pub fn threads(&self) -> usize {
        if self.limit == 0 { cores() } else { self.limit.min(Self::max_threads()) }
    }

    /// Démarre tout de suite les threads de ce réglage (sinon, au premier calcul qui en a
    /// besoin, et seulement autant que de travaux). Ils sont gardés pour tout le processus :
    /// à faire une fois, par exemple au lancement d'une application, pour que le premier
    /// calcul n'attende pas leur démarrage.
    pub fn start_threads(&self) {
        if self.threads() > 1 {
            pool(self.threads(), self.threads());
        }
    }

    // Combien de travaux à la fois pour `jobs` travaux : 1 sur un thread de Forge (pas de
    // pool dans le pool), et jamais plus que de travaux.
    fn width(&self, jobs: usize) -> usize {
        if rayon::current_thread_index().is_some() { 1 } else { self.threads().min(jobs).max(1) }
    }

    fn paused(&self) -> bool {
        self.pause.as_ref().is_some_and(|p| p())
    }

    fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(|c| c())
    }

    /// `f` appliquée à chaque élément, les résultats dans l'ordre des éléments. Si `f`
    /// panique, c'est la panique du premier élément (dans l'ordre) qui est relancée, comme
    /// pour une boucle ; les éléments après une panique ne commencent plus.
    pub fn map<T, U, F>(&self, items: &[T], f: F) -> Vec<U>
    where
        T: Sync,
        U: Send,
        F: Fn(&T) -> U + Sync + Send,
    {
        let width = self.width(items.len());
        if width == 1 {
            return items.iter().map(f).collect();
        }
        // la première panique (par numéro) : les éléments d'après ne commencent plus, ceux
        // d'avant vont au bout, comme dans une boucle qui s'arrête à la première panique
        let first_panic = AtomicUsize::new(usize::MAX);
        let outcomes: Vec<Option<std::thread::Result<U>>> = pool(self.threads(), width).install(|| {
            items
                .par_iter()
                .enumerate()
                .map(|(i, item)| {
                    if i > first_panic.load(Ordering::Relaxed) {
                        return None;
                    }
                    let outcome = catch_unwind(AssertUnwindSafe(|| f(item)));
                    if outcome.is_err() {
                        first_panic.fetch_min(i, Ordering::Relaxed);
                    }
                    Some(outcome)
                })
                .collect()
        });
        let mut values = Vec::with_capacity(items.len());
        for outcome in outcomes {
            match outcome {
                Some(Ok(value)) => values.push(value),
                Some(Err(panic)) => resume_unwind(panic),
                // après une panique : jamais atteint, elle est relancée avant
                None => unreachable!("an item after a panic"),
            }
        }
        values
    }
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, NonZeroUsize::get)
}

// Un pool par réglage (`threads`), créé à la première demande avec `needed` threads
// (jamais plus que de travaux), agrandi s'il en faut plus, puis gardé
fn pool(threads: usize, needed: usize) -> Arc<ThreadPool> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
    let needed = needed.clamp(1, threads);
    let mut pools = POOLS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    match pools.get(&threads) {
        Some(p) if p.current_num_threads() >= needed => p.clone(),
        // l'ancien pool s'arrête quand plus personne ne s'en sert
        _ => {
            let p = Arc::new(
                ThreadPoolBuilder::new()
                    .num_threads(needed)
                    .thread_name(|i| format!("forge-{i}"))
                    .build()
                    .expect("rayon could not start its threads"),
            );
            pools.insert(threads, p.clone());
            p
        }
    }
}

/// Ce que l'appelant décide pour un travail (voir `run_ordered`).
pub(crate) enum Step {
    /// Le garder : son résultat sera rendu.
    Run,
    /// Ne pas le faire : il ne rend rien (s'il tourne déjà, on lui demande de s'arrêter).
    Skip,
    /// Rien à partir du travail `k` (au plus celui-ci) : ceux d'avant vont au bout et sont
    /// rendus ; ceux qui tournent à partir de `k` sont priés de s'arrêter, et rien d'eux
    /// n'est rendu.
    StopFrom(usize),
}

/// Ce qu'un travail regarde à chaque epoch : s'il peut s'arrêter (son résultat ne sera
/// pas gardé), et s'il doit attendre (pause). Lu sans verrou.
#[derive(Clone, Copy)]
pub(crate) struct StopSignal<'a> {
    from: &'a AtomicUsize,
    skipped: &'a [AtomicBool],
    pause: Option<&'a (dyn Fn() -> bool + Send + Sync)>,
    // l'annulation (`Parallelism::with_cancel`) : arrêt dur, rien n'est gardé
    cancel: Option<&'a (dyn Fn() -> bool + Send + Sync)>,
    job: usize,
}

impl StopSignal<'_> {
    /// Ce travail peut s'arrêter : son résultat ne sera pas gardé (travail sauté, coupé par
    /// `StopFrom`, ou calcul annulé).
    pub(crate) fn requested(&self) -> bool {
        self.job >= self.from.load(Ordering::Relaxed)
            || self.skipped[self.job].load(Ordering::Relaxed)
            || self.cancel.is_some_and(|c| c())
    }

    /// Attend tant que la pause est demandée, sauf si ce travail peut s'arrêter. Puis :
    /// faut-il arrêter l'entraînement ?
    pub(crate) fn hold(&self) -> bool {
        if let Some(paused) = self.pause {
            while paused() && !self.requested() {
                std::thread::sleep(PAUSE_POLL);
            }
        }
        self.requested()
    }
}

// Arrête tous les travaux si on quitte le scope sur une panique
struct StopOnUnwind<'a>(&'a AtomicUsize);

impl Drop for StopOnUnwind<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(0, Ordering::Relaxed);
        }
    }
}

// Intervalle de relecture de la pause
const PAUSE_POLL: Duration = Duration::from_millis(5);

/// Le calcul a été annulé (`Parallelism::with_cancel`) : aucun résultat n'est rendu.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Halted;

/// Travaux numérotés de 0 à `n − 1`, au plus `width` à la fois, rendus exactement comme
/// par une boucle.
///
/// `decide(i, results)` est appelé sur le thread appelant, dans l'ordre des numéros, une
/// fois que tous les travaux d'avant sont finis (ou sautés) : `results[..i]` est alors
/// exactement ce qu'une boucle aurait vu, et c'est là que vivent la progression et
/// l'arrêt. Un rappel `FnMut` de l'appelant n'est donc jamais appelé depuis un autre
/// thread, toujours dans l'ordre, avec les mêmes valeurs que sur un seul thread.
///
/// Pour occuper les threads, les travaux suivants démarrent sans attendre leur décision
/// (dans l'ordre, jamais plus de `width` en cours) ; une décision `Skip` ou `StopFrom`
/// leur demande de s'arrêter (voir `StopSignal`) et jette leur résultat. Sur un seul
/// thread, chaque travail ne démarre qu'après sa décision : c'est une boucle ordinaire.
///
/// `results[i]` est `Some` si et seulement si `decide(i)` a dit `Run`. Une panique dans un
/// travail n'est relancée sur le thread appelant que si une boucle l'aurait vue : le
/// travail a été décidé `Run`, et la panique arrive après les décisions de tous ceux
/// d'avant, comme dans une boucle. Les autres travaux sont alors priés de s'arrêter.
///
/// Annulé (`Parallelism::with_cancel`) : les travaux en cours, y compris celui que les
/// décisions attendent, sont priés de s'arrêter (`StopSignal::requested`), aucun autre ne
/// démarre et aucune décision n'est plus prise ; une fois ceux en cours revenus, `Halted`.
pub(crate) fn run_ordered<T: Send>(
    parallelism: &Parallelism,
    n: usize,
    decide: &mut dyn FnMut(usize, &[Option<T>]) -> Step,
    job: &(dyn Fn(usize, StopSignal) -> T + Sync),
) -> Result<Vec<Option<T>>, Halted> {
    let from = AtomicUsize::new(usize::MAX);
    let skipped: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
    let pause = parallelism.pause.as_deref();
    let cancel = parallelism.cancel.as_deref();
    let signal = |job| StopSignal { from: &from, skipped: &skipped, pause, cancel, job };
    let mut results: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let width = parallelism.width(n);

    if width == 1 {
        for i in 0..n {
            if parallelism.cancelled() {
                return Err(Halted);
            }
            match decide(i, &results) {
                Step::Run => {
                    let value = job(i, signal(i));
                    // annulé pendant le travail : il a pu s'arrêter en route
                    if parallelism.cancelled() {
                        return Err(Halted);
                    }
                    results[i] = Some(value);
                }
                Step::Skip => {}
                Step::StopFrom(k) => {
                    results[k.min(i)..].iter_mut().for_each(|r| *r = None);
                    break;
                }
            }
        }
        return Ok(results);
    }

    let (tx, rx) = mpsc::channel::<(usize, std::thread::Result<T>)>();
    // `arrived[i]` : le travail `i` a rendu son résultat (gardé ou non)
    let mut arrived = vec![false; n];
    // résultats arrivés avant leur décision
    let mut early: Vec<Option<std::thread::Result<T>>> = (0..n).map(|_| None).collect();
    let (mut started, mut decided, mut in_flight) = (0, 0, 0);
    let mut stopped = false;
    let mut halted = false;
    // une panique qu'une boucle aurait vue : relancée une fois tout arrêté
    let mut panic = None;

    pool(parallelism.threads(), width).in_place_scope(|scope| {
        // une progression (ou un arrêt) qui panique dans `decide` : le scope attend encore
        // les travaux lancés ; on leur demande de s'arrêter plutôt que d'aller au bout
        let _stop_on_unwind = StopOnUnwind(&from);
        // un résultat décidé `Run` : gardé, ou sa panique arrête tout
        let mut keep = |i: usize, outcome: std::thread::Result<T>, results: &mut [Option<T>], stopped: &mut bool| match outcome {
            Ok(value) => results[i] = Some(value),
            Err(p) => {
                from.store(0, Ordering::Relaxed);
                *stopped = true;
                panic.get_or_insert(p);
            }
        };
        loop {
            // annulé : tout s'arrête, rien n'est gardé ; on attend ceux qui tournent encore
            if !halted && parallelism.cancelled() {
                halted = true;
                stopped = true;
                from.store(0, Ordering::Relaxed);
                early.iter_mut().for_each(|r| *r = None);
            }
            // décider dans l'ordre, tant que tous les travaux d'avant sont réglés
            while !stopped && decided < n && (decided == 0 || arrived[decided - 1] || skipped[decided - 1].load(Ordering::Relaxed)) {
                let i = decided;
                decided += 1;
                match decide(i, &results) {
                    Step::Run => {
                        if let Some(outcome) = early[i].take() {
                            keep(i, outcome, &mut results, &mut stopped);
                        }
                    }
                    Step::Skip => {
                        skipped[i].store(true, Ordering::Relaxed);
                        early[i] = None;
                    }
                    Step::StopFrom(k) => {
                        from.store(k.min(i), Ordering::Relaxed);
                        results[k.min(i)..].iter_mut().for_each(|r| *r = None);
                        early.iter_mut().for_each(|r| *r = None);
                        stopped = true;
                    }
                }
            }
            // remplir les places libres avec les travaux suivants, dans l'ordre (pas
            // pendant une pause)
            let paused = parallelism.paused();
            while !stopped && !paused && in_flight < width && started < n {
                let i = started;
                started += 1;
                if skipped[i].load(Ordering::Relaxed) {
                    continue;
                }
                let (tx, stop) = (tx.clone(), signal(i));
                in_flight += 1;
                scope.spawn(move |_| {
                    let _ = tx.send((i, catch_unwind(AssertUnwindSafe(|| job(i, stop)))));
                });
            }
            if in_flight == 0 {
                if !stopped && decided < n {
                    // en pause, rien ne tourne : attendre la reprise
                    std::thread::sleep(PAUSE_POLL);
                    continue;
                }
                break;
            }
            let (i, outcome) = rx.recv().expect("a running job holds the sender");
            in_flight -= 1;
            arrived[i] = true;
            // jeté s'il a été sauté ou arrêté (sa panique aussi : une boucle ne l'aurait
            // pas lancé) ; gardé s'il est décidé ; sinon, attend sa décision
            if skipped[i].load(Ordering::Relaxed) || i >= from.load(Ordering::Relaxed) {
                continue;
            }
            if i < decided {
                keep(i, outcome, &mut results, &mut stopped);
            } else {
                early[i] = Some(outcome);
            }
        }
    });
    if let Some(p) = panic {
        resume_unwind(p);
    }
    if halted {
        return Err(Halted);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn absurd_thread_counts_are_capped_and_pools_never_outgrow_their_jobs() {
        assert_eq!(Parallelism::new(40_000).threads(), Parallelism::max_threads());
        assert_eq!(Parallelism::max_threads(), MAX_THREADS_PER_CORE * cores());
        // un réglage énorme pour 3 travaux : 3 threads, pas des milliers
        let setting = Parallelism::new(40_000);
        let seen = setting.map(&[0, 1, 2], |_| rayon::current_num_threads());
        assert!(seen.iter().all(|&n| n <= 3), "{seen:?}");
    }

    #[test]
    fn map_raises_the_first_panic_in_order_like_a_loop() {
        for threads in [1, 2, 8] {
            let r = catch_unwind(|| {
                Parallelism::new(threads).map(&(0..40).collect::<Vec<usize>>(), |&i| {
                    if i == 3 || i == 30 {
                        std::panic::panic_any(i);
                    }
                    i
                })
            });
            let payload = r.unwrap_err();
            assert_eq!(payload.downcast_ref::<usize>(), Some(&3), "{threads} threads");
        }
    }

    #[test]
    fn paused_jobs_wait_at_their_next_epoch_and_no_new_job_starts() {
        let paused = Arc::new(AtomicBool::new(false));
        let check = paused.clone();
        let setting = Parallelism::new(4).with_pause(Arc::new(move || check.load(Ordering::Relaxed)));
        let (epochs, finished) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let (results, during_pause) = std::thread::scope(|scope| {
            let watcher = scope.spawn(|| {
                // pause dès que des travaux tournent, puis reprise
                while epochs.load(Ordering::SeqCst) < 4 {
                    std::thread::yield_now();
                }
                paused.store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(30));
                let (e, f) = (epochs.load(Ordering::SeqCst), finished.load(Ordering::SeqCst));
                std::thread::sleep(Duration::from_millis(150));
                let after = (epochs.load(Ordering::SeqCst), finished.load(Ordering::SeqCst));
                paused.store(false, Ordering::SeqCst);
                ((e, f), after)
            });
            let results = run_ordered(&setting, 12, &mut |_, _: &[Option<usize>]| Step::Run, &|i, signal| {
                for _ in 0..40 {
                    epochs.fetch_add(1, Ordering::SeqCst);
                    if signal.hold() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                finished.fetch_add(1, Ordering::SeqCst);
                i
            }).unwrap();
            (results, watcher.join().unwrap())
        });
        assert_eq!(results, (0..12).map(Some).collect::<Vec<_>>());
        // en pause : plus aucune epoch, aucun travail fini, aucun nouveau lancé
        let (before, after) = during_pause;
        assert_eq!(after, before);
    }

    #[test]
    fn threads_follow_the_setting() {
        assert_eq!(Parallelism::SEQUENTIAL.threads(), 1);
        assert_eq!(Parallelism::new(3).threads(), 3);
        assert_eq!(Parallelism::new(0), Parallelism::ALL_CORES);
        assert_eq!(Parallelism::default().threads(), cores());
        assert_eq!(Parallelism::default().limit(), None);
        assert!(Parallelism::leave_one_core().threads() >= 1);
    }

    #[test]
    fn map_keeps_the_order_for_any_number_of_threads() {
        let items: Vec<u64> = (0..1_000).collect();
        let expected: Vec<u64> = items.iter().map(|v| v * v + 1).collect();
        for threads in [0, 1, 2, 3, 64] {
            assert_eq!(Parallelism::new(threads).map(&items, |v| v * v + 1), expected, "{threads} threads");
        }
        assert!(Parallelism::default().map(&Vec::<u8>::new(), |v| *v).is_empty());
    }

    // Des travaux de durées très différentes : les derniers finissent souvent les premiers
    fn slow(i: usize) {
        std::thread::sleep(std::time::Duration::from_micros(((i * 7919) % 13) as u64 * 300));
    }

    #[test]
    fn decisions_come_in_order_and_see_every_earlier_result() {
        for threads in [1, 2, 4, 50] {
            let mut seen = Vec::new();
            let results = run_ordered(
                &Parallelism::new(threads),
                20,
                &mut |i, results: &[Option<usize>]| {
                    // comme une boucle : chaque travail d'avant gardé a déjà rendu
                    assert!((0..i).all(|j| results[j].is_some() == (j % 5 != 4)), "{i}: {results:?}");
                    seen.push(i);
                    if i % 5 == 4 { Step::Skip } else { Step::Run }
                },
                &|i, _| {
                    slow(i);
                    i * 10
                },
            ).unwrap();
            assert_eq!(seen, (0..20).collect::<Vec<_>>());
            let expected: Vec<Option<usize>> = (0..20).map(|i| (i % 5 != 4).then_some(i * 10)).collect();
            assert_eq!(results, expected, "{threads} threads");
        }
    }

    #[test]
    fn at_most_width_jobs_run_at_once() {
        let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        run_ordered(&Parallelism::new(3), 30, &mut |_, _: &[Option<()>]| Step::Run, &|_, _| {
            let now = running.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            running.fetch_sub(1, Ordering::SeqCst);
        }).unwrap();
        assert!(peak.load(Ordering::SeqCst) <= 3, "{}", peak.load(Ordering::SeqCst));
    }

    #[test]
    fn stop_from_keeps_the_earlier_jobs_and_cuts_the_later_ones() {
        for threads in [1, 4] {
            let cut = AtomicUsize::new(0);
            let results = run_ordered(
                &Parallelism::new(threads),
                12,
                &mut |i, _: &[Option<usize>]| if i == 6 { Step::StopFrom(3) } else { Step::Run },
                &|i, signal| {
                    // 0 à 5 : immédiats ; ensuite, des travaux longs qui regardent le signal
                    if i >= 6 {
                        for _ in 0..2_000 {
                            if signal.requested() {
                                cut.fetch_add(1, Ordering::SeqCst);
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                    i
                },
            ).unwrap();
            let expected: Vec<Option<usize>> = (0..12).map(|i| (i < 3).then_some(i)).collect();
            assert_eq!(results, expected, "{threads} threads");
            // sur un thread, rien n'a démarré après la décision ; sinon, les travaux partis
            // en avance ont été coupés
            if threads == 1 {
                assert_eq!(cut.load(Ordering::SeqCst), 0);
            }
        }
    }

    #[test]
    fn a_skipped_job_that_already_runs_is_told_to_stop() {
        let told = AtomicUsize::new(0);
        let results = run_ordered(
            &Parallelism::new(4),
            4,
            &mut |i, _: &[Option<usize>]| if i == 0 { Step::Run } else { Step::Skip },
            &|i, signal| {
                if i == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                } else {
                    for _ in 0..2_000 {
                        if signal.requested() {
                            told.fetch_add(1, Ordering::SeqCst);
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
                i
            },
        ).unwrap();
        assert_eq!(results, vec![Some(0), None, None, None]);
        assert_eq!(told.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn a_panicking_decision_stops_the_running_jobs_instead_of_waiting_for_them() {
        // une progression qui panique au 3e travail, pendant que des travaux longs (jusqu'à
        // 3 s, coupés par le signal) tournent déjà : la panique arrive vite à l'appelant
        let start = std::time::Instant::now();
        let r = catch_unwind(|| {
            run_ordered(
                &Parallelism::new(4),
                8,
                &mut |i, _: &[Option<usize>]| {
                    assert!(i != 2, "progression en panne");
                    Step::Run
                },
                &|i, signal| {
                    for _ in 0..if i < 2 { 0 } else { 3_000 } {
                        if signal.requested() {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    i
                },
            ).unwrap()
        });
        assert!(r.is_err());
        assert!(start.elapsed() < Duration::from_millis(1_000), "{:?}", start.elapsed());
    }

    #[test]
    fn a_panic_in_a_job_reaches_the_caller() {
        let r = catch_unwind(|| {
            run_ordered(&Parallelism::new(3), 8, &mut |_, _: &[Option<()>]| Step::Run, &|i, _| {
                assert!(i != 5, "travail 5");
            }).unwrap()
        });
        assert!(r.is_err());
    }

    #[test]
    fn a_cancel_stops_every_running_job_even_the_awaited_one_and_keeps_nothing() {
        for threads in [1, 4] {
            let cancel = Arc::new(AtomicBool::new(false));
            let check = cancel.clone();
            let setting = Parallelism::new(threads).with_cancel(Arc::new(move || check.load(Ordering::Relaxed)));
            let (decided, started) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let begin = std::time::Instant::now();
            let r = std::thread::scope(|scope| {
                scope.spawn(|| {
                    while started.load(Ordering::SeqCst) == 0 {
                        std::thread::yield_now();
                    }
                    std::thread::sleep(Duration::from_millis(20));
                    cancel.store(true, Ordering::SeqCst);
                });
                run_ordered(
                    &setting,
                    12,
                    &mut |_, _: &[Option<usize>]| {
                        decided.fetch_add(1, Ordering::SeqCst);
                        Step::Run
                    },
                    &|i, signal| {
                        started.fetch_add(1, Ordering::SeqCst);
                        // 3 s chacun, sauf arrêt : le premier (celui qu'on attend) aussi
                        for _ in 0..3_000 {
                            if signal.requested() {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        i
                    },
                )
            });
            assert_eq!(r, Err(Halted), "{threads} threads");
            assert!(begin.elapsed() < Duration::from_millis(1_500), "{threads} threads : {:?}", begin.elapsed());
            // plus aucune décision après l'annulation : seulement celles d'avant
            assert!(decided.load(Ordering::SeqCst) <= threads.max(1), "{}", decided.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn without_a_cancel_the_check_changes_nothing() {
        let setting = Parallelism::new(3).with_cancel(Arc::new(|| false));
        let results = run_ordered(&setting, 9, &mut |_, _: &[Option<usize>]| Step::Run, &|i, s| {
            assert!(!s.requested());
            i * 2
        });
        assert_eq!(results, Ok((0..9).map(|i| Some(i * 2)).collect()));
        assert_ne!(setting, Parallelism::new(3));
        assert_eq!(setting.clone(), setting);
    }

    #[test]
    fn work_started_from_a_forge_thread_stays_on_it() {
        let widths = Parallelism::new(4).map(&[0, 1, 2, 3], |_| Parallelism::new(4).width(10));
        assert_eq!(widths, [1, 1, 1, 1]);
    }
}
