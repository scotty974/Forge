use rand::{SeedableRng, rngs::StdRng};

use crate::{error::error::ForgeError, model::model::Task, utils::shuffle::shuffle};

/// Un pli : (indices d'entraînement, indices de test), triés par ordre croissant.
pub type Fold = (Vec<usize>, Vec<usize>);

/// Découpage en `n_splits` plis consécutifs (après mélange éventuel).
/// Les tailles des plis de test diffèrent d'au plus 1 : les `n % k` premiers
/// plis reçoivent une ligne de plus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KFold {
    pub n_splits: usize,
    pub shuffle: bool,
    /// Graine du mélange (ignorée si `shuffle` vaut false) : même graine, mêmes plis.
    pub seed: u64,
}

/// Comme `KFold`, mais chaque pli garde (à une ligne près) les proportions de
/// chaque classe de `y`. Les classes sont comparées à la valeur exacte.
///
/// Choix : si une classe a moins de lignes que `n_splits`, on renvoie une
/// erreur `InvalidParameter` (plutôt qu'un avertissement comme sklearn),
/// car certains plis de test n'auraient alors aucun exemple de cette classe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StratifiedKFold {
    pub n_splits: usize,
    pub shuffle: bool,
    pub seed: u64,
}

/// Le choix du découpage, sans ses paramètres (blocs `GridSearch` et `CrossValidate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplitKind {
    /// Stratifié pour la classification, k-fold pour la régression.
    #[default]
    Auto,
    KFold,
    Stratified,
}

impl SplitKind {
    /// Le découpage correspondant en `n_splits` plis, toujours mélangé avec `seed`.
    pub fn cv(self, n_splits: usize, seed: u64) -> Cv {
        match self {
            SplitKind::Auto => Cv::Auto(KFold::new(n_splits).with_shuffle(seed)),
            SplitKind::KFold => Cv::KFold(KFold::new(n_splits).with_shuffle(seed)),
            SplitKind::Stratified => Cv::Stratified(StratifiedKFold::new(n_splits).with_shuffle(seed)),
        }
    }

    /// Erreur si le découpage n'a pas de sens pour la tâche : une cible
    /// numérique n'a pas de classes à répartir entre les plis.
    pub fn check_task(self, task: Task) -> Result<(), ForgeError> {
        if self == SplitKind::Stratified && task == Task::Regression {
            return Err(ForgeError::InvalidConfig {
                context: "SplitKind::check_task",
                reason: "a stratified split needs a classification model".to_string(),
            });
        }
        Ok(())
    }
}

/// Stratégie de découpage utilisée par la validation croisée.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cv {
    /// Choix selon la tâche du modèle : stratifié pour la classification,
    /// k-fold classique pour la régression (mêmes paramètres).
    Auto(KFold),
    KFold(KFold),
    Stratified(StratifiedKFold),
}

impl Default for Cv {
    /// 5 plis mélangés, graine 42, stratifiés si classification.
    fn default() -> Self {
        Cv::Auto(KFold::new(5).with_shuffle(42))
    }
}

impl Cv {
    /// Construit les plis pour `y`, selon la tâche du modèle.
    pub fn split(&self, y: &[f32], task: Task) -> Result<Vec<Fold>, ForgeError> {
        match self {
            Cv::KFold(kf) => kf.split(y.len()),
            Cv::Stratified(skf) => skf.split(y),
            Cv::Auto(kf) => match task {
                Task::Regression => kf.split(y.len()),
                Task::Classification => StratifiedKFold {
                    n_splits: kf.n_splits,
                    shuffle: kf.shuffle,
                    seed: kf.seed,
                }
                .split(y),
            },
        }
    }

    /// Le découpage réellement utilisé pour cette tâche (jamais `SplitKind::Auto`).
    pub fn resolve(&self, task: Task) -> SplitKind {
        match (self, task) {
            (Cv::KFold(_), _) | (Cv::Auto(_), Task::Regression) => SplitKind::KFold,
            (Cv::Stratified(_), _) | (Cv::Auto(_), Task::Classification) => SplitKind::Stratified,
        }
    }

    pub fn n_splits(&self) -> usize {
        match self {
            Cv::Auto(kf) | Cv::KFold(kf) => kf.n_splits,
            Cv::Stratified(skf) => skf.n_splits,
        }
    }
}

// n_splits doit être entre 2 et le nombre de lignes
fn check_n_splits(context: &'static str, n_splits: usize, n_samples: usize) -> Result<(), ForgeError> {
    if n_samples == 0 {
        return Err(ForgeError::EmptyData { context });
    }
    if n_splits < 2 || n_splits > n_samples {
        return Err(ForgeError::InvalidParameter {
            context,
            name: "n_splits",
            value: n_splits as f32,
            expected: "between 2 and the number of rows",
        });
    }
    Ok(())
}

// Transforme « le pli de chaque ligne » en liste de (train, test) triés
fn folds_from_assignment(fold_of: &[usize], n_splits: usize) -> Vec<Fold> {
    (0..n_splits)
        .map(|f| {
            let mut train = Vec::with_capacity(fold_of.len());
            let mut test = Vec::new();
            for (i, &fi) in fold_of.iter().enumerate() {
                if fi == f {
                    test.push(i);
                } else {
                    train.push(i);
                }
            }
            (train, test)
        })
        .collect()
}

impl KFold {
    /// `n_splits` plis, sans mélange.
    pub fn new(n_splits: usize) -> Self {
        KFold { n_splits, shuffle: false, seed: 0 }
    }

    /// Active le mélange avec la graine donnée.
    pub fn with_shuffle(mut self, seed: u64) -> Self {
        self.shuffle = true;
        self.seed = seed;
        self
    }

    pub fn split(&self, n_samples: usize) -> Result<Vec<Fold>, ForgeError> {
        check_n_splits("KFold::split", self.n_splits, n_samples)?;

        let mut order: Vec<usize> = (0..n_samples).collect();
        if self.shuffle {
            let mut rng = StdRng::seed_from_u64(self.seed);
            shuffle(&mut order, &mut rng);
        }

        // blocs consécutifs : les `extra` premiers plis ont une ligne de plus
        let base = n_samples / self.n_splits;
        let extra = n_samples % self.n_splits;
        let mut fold_of = vec![0usize; n_samples];
        let mut start = 0;
        for f in 0..self.n_splits {
            let size = base + usize::from(f < extra);
            for &idx in &order[start..start + size] {
                fold_of[idx] = f;
            }
            start += size;
        }

        Ok(folds_from_assignment(&fold_of, self.n_splits))
    }
}

impl StratifiedKFold {
    pub fn new(n_splits: usize) -> Self {
        StratifiedKFold { n_splits, shuffle: false, seed: 0 }
    }

    pub fn with_shuffle(mut self, seed: u64) -> Self {
        self.shuffle = true;
        self.seed = seed;
        self
    }

    pub fn split(&self, y: &[f32]) -> Result<Vec<Fold>, ForgeError> {
        const CONTEXT: &str = "StratifiedKFold::split";
        check_n_splits(CONTEXT, self.n_splits, y.len())?;

        // regrouper les indices par classe (valeur exacte, -0.0 == 0.0)
        let mut classes: Vec<(f32, Vec<usize>)> = Vec::new();
        for (i, &label) in y.iter().enumerate() {
            if !label.is_finite() {
                return Err(ForgeError::InvalidParameter {
                    context: CONTEXT,
                    name: "class label",
                    value: label,
                    expected: "a finite value",
                });
            }
            match classes.iter_mut().find(|(c, _)| *c == label) {
                Some((_, idx)) => idx.push(i),
                None => classes.push((label, vec![i])),
            }
        }
        // ordre des classes indépendant de l'ordre des lignes
        classes.sort_by(|a, b| a.0.total_cmp(&b.0));

        if let Some((_, smallest)) = classes.iter().min_by_key(|(_, idx)| idx.len()) {
            if smallest.len() < self.n_splits {
                return Err(ForgeError::InvalidParameter {
                    context: CONTEXT,
                    name: "n_splits",
                    value: self.n_splits as f32,
                    expected: "at most the number of rows of the smallest class",
                });
            }
        }

        let mut rng = StdRng::seed_from_u64(self.seed);
        // classes mises bout à bout, puis distribuées à tour de rôle :
        // chaque pli reçoit la même part de chaque classe (à une ligne près)
        // et les tailles totales diffèrent d'au plus 1.
        let mut fold_of = vec![0usize; y.len()];
        let mut position = 0usize;
        for (_, mut idx) in classes {
            if self.shuffle {
                shuffle(&mut idx, &mut rng);
            }
            for i in idx {
                fold_of[i] = position % self.n_splits;
                position += 1;
            }
        }

        Ok(folds_from_assignment(&fold_of, self.n_splits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------- SplitKind ----------

    #[test]
    fn split_kind_gives_the_matching_shuffled_cv() {
        let y: Vec<f32> = (0..20).map(|i| (i % 2) as f32).collect();
        for (kind, cv) in [
            (SplitKind::Auto, Cv::Auto(KFold::new(4).with_shuffle(7))),
            (SplitKind::KFold, Cv::KFold(KFold::new(4).with_shuffle(7))),
            (SplitKind::Stratified, Cv::Stratified(StratifiedKFold::new(4).with_shuffle(7))),
        ] {
            assert_eq!(kind.cv(4, 7), cv);
        }
        // Auto donne les mêmes plis que le découpage vers lequel il se résout
        for task in [Task::Regression, Task::Classification] {
            let auto = SplitKind::Auto.cv(4, 7);
            let resolved = auto.resolve(task);
            assert_ne!(resolved, SplitKind::Auto);
            assert_eq!(auto.split(&y, task).unwrap(), resolved.cv(4, 7).split(&y, task).unwrap());
        }
        assert_eq!(SplitKind::default(), SplitKind::Auto);
    }

    #[test]
    fn stratified_is_refused_for_a_regression_only() {
        assert!(matches!(SplitKind::Stratified.check_task(Task::Regression), Err(ForgeError::InvalidConfig { .. })));
        assert!(SplitKind::Stratified.check_task(Task::Classification).is_ok());
        for kind in [SplitKind::Auto, SplitKind::KFold] {
            assert!(kind.check_task(Task::Regression).is_ok() && kind.check_task(Task::Classification).is_ok());
        }
    }

    #[test]
    fn kfold_sizes_differ_by_at_most_one() {
        let folds = KFold::new(3).split(10).unwrap();
        let sizes: Vec<usize> = folds.iter().map(|(_, t)| t.len()).collect();
        assert_eq!(sizes, vec![4, 3, 3]);
        for (train, test) in &folds {
            assert_eq!(train.len() + test.len(), 10);
        }
    }

    #[test]
    fn stratified_keeps_proportions() {
        // 6 zéros, 3 uns, 3 plis : chaque pli a 2 zéros et 1 un
        let y = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let folds = StratifiedKFold::new(3).with_shuffle(7).split(&y).unwrap();
        for (_, test) in folds {
            let ones = test.iter().filter(|&&i| y[i] == 1.0).count();
            assert_eq!((test.len(), ones), (3, 1));
        }
    }

    #[test]
    fn stratified_rejects_too_small_class() {
        let y = [0.0, 0.0, 0.0, 1.0];
        assert!(matches!(
            StratifiedKFold::new(2).split(&y),
            Err(ForgeError::InvalidParameter { name: "n_splits", .. })
        ));
    }

    // Vérifie qu'un découpage est une vraie partition :
    // chaque indice est en test exactement une fois, train ∩ test vide,
    // train ∪ test = toutes les lignes, indices triés.
    fn assert_partition(folds: &[Fold], n: usize) {
        let mut seen = vec![0usize; n];
        for (train, test) in folds {
            assert!(train.windows(2).all(|w| w[0] < w[1]), "train non trié : {train:?}");
            assert!(test.windows(2).all(|w| w[0] < w[1]), "test non trié : {test:?}");
            assert_eq!(train.len() + test.len(), n);
            for i in test {
                assert!(!train.contains(i), "{i} à la fois en train et en test");
                seen[*i] += 1;
            }
            let mut all: Vec<usize> = train.iter().chain(test).copied().collect();
            all.sort();
            assert_eq!(all, (0..n).collect::<Vec<_>>());
        }
        assert!(seen.iter().all(|&c| c == 1), "chaque ligne doit être testée une fois : {seen:?}");
    }

    fn test_sizes(folds: &[Fold]) -> Vec<usize> {
        folds.iter().map(|(_, t)| t.len()).collect()
    }

    // ---------- KFold : tailles et partition ----------

    #[test]
    fn kfold_sizes_for_several_n_and_k() {
        let cases: [(usize, usize, Vec<usize>); 6] = [
            (10, 2, vec![5, 5]),
            (10, 5, vec![2, 2, 2, 2, 2]),
            (11, 3, vec![4, 4, 3]),
            (7, 7, vec![1; 7]),
            (13, 4, vec![4, 3, 3, 3]),
            (2, 2, vec![1, 1]),
        ];
        for (n, k, expected) in cases {
            let folds = KFold::new(k).split(n).unwrap();
            assert_eq!(folds.len(), k);
            assert_eq!(test_sizes(&folds), expected, "n = {n}, k = {k}");
            assert_partition(&folds, n);
        }
    }

    #[test]
    fn kfold_without_shuffle_uses_consecutive_blocks() {
        let folds = KFold::new(3).split(7).unwrap();
        assert_eq!(folds[0].1, vec![0, 1, 2]);
        assert_eq!(folds[1].1, vec![3, 4]);
        assert_eq!(folds[2].1, vec![5, 6]);
        assert_eq!(folds[0].0, vec![3, 4, 5, 6]);
    }

    #[test]
    fn kfold_shuffle_is_still_a_partition_with_same_sizes() {
        let folds = KFold::new(4).with_shuffle(3).split(23).unwrap();
        assert_eq!(test_sizes(&folds), vec![6, 6, 6, 5]);
        assert_partition(&folds, 23);
    }

    // ---------- KFold : mélange et graine ----------

    #[test]
    fn kfold_shuffle_differs_from_no_shuffle() {
        let plain = KFold::new(5).split(50).unwrap();
        let shuffled = KFold::new(5).with_shuffle(42).split(50).unwrap();
        assert_ne!(plain, shuffled);
    }

    #[test]
    fn kfold_same_seed_gives_same_folds() {
        let a = KFold::new(5).with_shuffle(7).split(50).unwrap();
        let b = KFold::new(5).with_shuffle(7).split(50).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn kfold_different_seed_gives_different_folds() {
        let a = KFold::new(5).with_shuffle(1).split(50).unwrap();
        let b = KFold::new(5).with_shuffle(2).split(50).unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn kfold_seed_is_ignored_without_shuffle() {
        let a = KFold { n_splits: 3, shuffle: false, seed: 1 }.split(9).unwrap();
        let b = KFold { n_splits: 3, shuffle: false, seed: 99 }.split(9).unwrap();
        assert_eq!(a, b);
    }

    // ---------- KFold : bornes ----------

    #[test]
    fn kfold_n_splits_zero_or_one_returns_error() {
        for k in [0, 1] {
            assert!(matches!(
                KFold::new(k).split(10),
                Err(ForgeError::InvalidParameter { name: "n_splits", .. })
            ));
        }
    }

    #[test]
    fn kfold_n_splits_equal_to_n_is_leave_one_out() {
        let folds = KFold::new(6).split(6).unwrap();
        assert_eq!(test_sizes(&folds), vec![1; 6]);
        assert_partition(&folds, 6);
    }

    #[test]
    fn kfold_n_splits_greater_than_n_returns_error() {
        assert!(matches!(
            KFold::new(7).split(6),
            Err(ForgeError::InvalidParameter { name: "n_splits", .. })
        ));
    }

    #[test]
    fn kfold_no_rows_returns_error() {
        assert!(matches!(KFold::new(2).split(0), Err(ForgeError::EmptyData { .. })));
    }

    // ---------- StratifiedKFold ----------

    // nombre de lignes de la classe `c` dans chaque pli de test
    fn class_counts(folds: &[Fold], y: &[f32], c: f32) -> Vec<usize> {
        folds.iter().map(|(_, t)| t.iter().filter(|&&i| y[i] == c).count()).collect()
    }

    #[test]
    fn stratified_imbalanced_classes_keep_proportions() {
        // 16 zéros, 4 uns, 4 plis : 4 zéros + 1 un par pli
        let mut y = vec![0.0; 16];
        y.extend([1.0; 4]);
        let folds = StratifiedKFold::new(4).with_shuffle(11).split(&y).unwrap();
        assert_partition(&folds, 20);
        assert_eq!(class_counts(&folds, &y, 0.0), vec![4; 4]);
        assert_eq!(class_counts(&folds, &y, 1.0), vec![1; 4]);
    }

    #[test]
    fn stratified_uneven_counts_differ_by_at_most_one() {
        // 7 zéros, 5 uns, 3 deux, 3 plis
        let mut y = vec![0.0; 7];
        y.extend([1.0; 5]);
        y.extend([2.0; 3]);
        // ordre des lignes mélangé à la main
        y.swap(0, 14);
        y.swap(3, 9);
        let folds = StratifiedKFold::new(3).with_shuffle(5).split(&y).unwrap();
        assert_partition(&folds, y.len());
        for c in [0.0, 1.0, 2.0] {
            let counts = class_counts(&folds, &y, c);
            let (min, max) = (counts.iter().min().unwrap(), counts.iter().max().unwrap());
            assert!(max - min <= 1, "classe {c} : {counts:?}");
        }
        let sizes = test_sizes(&folds);
        assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1, "{sizes:?}");
    }

    #[test]
    fn stratified_multi_class_and_float_labels() {
        // 3 classes dont une non entière (2.5), 2 plis
        let y = [2.5, 0.0, 7.0, 2.5, 0.0, 7.0, 2.5, 0.0, 7.0, 2.5, 0.0, 7.0];
        let folds = StratifiedKFold::new(2).split(&y).unwrap();
        assert_partition(&folds, y.len());
        for c in [0.0, 2.5, 7.0] {
            assert_eq!(class_counts(&folds, &y, c), vec![2, 2], "classe {c}");
        }
    }

    #[test]
    fn stratified_same_seed_same_folds_different_seed_differs() {
        let y: Vec<f32> = (0..40).map(|i| (i % 2) as f32).collect();
        let a = StratifiedKFold::new(4).with_shuffle(3).split(&y).unwrap();
        let b = StratifiedKFold::new(4).with_shuffle(3).split(&y).unwrap();
        let c = StratifiedKFold::new(4).with_shuffle(4).split(&y).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_partition(&c, 40);
    }

    #[test]
    fn stratified_smallest_class_below_n_splits_returns_error() {
        // la classe 2 n'a que 2 lignes pour 3 plis
        let y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0];
        assert!(matches!(
            StratifiedKFold::new(3).split(&y),
            Err(ForgeError::InvalidParameter { name: "n_splits", .. })
        ));
        // avec 2 plis c'est accepté
        assert!(StratifiedKFold::new(2).split(&y).is_ok());
    }

    #[test]
    fn stratified_nan_or_infinite_label_returns_error() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let y = [0.0, 1.0, bad, 0.0, 1.0, 1.0];
            assert!(matches!(
                StratifiedKFold::new(2).split(&y),
                Err(ForgeError::InvalidParameter { name: "class label", .. })
            ));
        }
    }

    #[test]
    fn stratified_negative_zero_is_the_same_class_as_zero() {
        // -0.0 et 0.0 sont égaux avec `==` : une seule classe de 4 lignes.
        // (s'ils étaient séparés, chaque « classe » n'aurait que 2 lignes
        // et 3 plis seraient refusés)
        let y = [0.0, -0.0, 0.0, -0.0, 1.0, 1.0, 1.0, 1.0];
        let folds = StratifiedKFold::new(3).split(&y).unwrap();
        assert_partition(&folds, 8);
        // 4 zéros répartis 2/1/1 et 4 uns répartis sur 3 plis
        let zeros: Vec<usize> =
            folds.iter().map(|(_, t)| t.iter().filter(|&&i| y[i] == 0.0).count()).collect();
        assert_eq!(zeros.iter().sum::<usize>(), 4);
        assert!(zeros.iter().all(|&c| (1..=2).contains(&c)), "{zeros:?}");
    }

    #[test]
    fn stratified_bounds_and_empty_input() {
        assert!(matches!(StratifiedKFold::new(2).split(&[]), Err(ForgeError::EmptyData { .. })));
        assert!(matches!(
            StratifiedKFold::new(1).split(&[0.0, 1.0]),
            Err(ForgeError::InvalidParameter { name: "n_splits", .. })
        ));
        assert!(matches!(
            StratifiedKFold::new(5).split(&[0.0, 1.0, 0.0, 1.0]),
            Err(ForgeError::InvalidParameter { name: "n_splits", .. })
        ));
    }

    #[test]
    fn stratified_single_class_behaves_like_a_partition() {
        let y = [3.0; 9];
        let folds = StratifiedKFold::new(3).with_shuffle(1).split(&y).unwrap();
        assert_eq!(test_sizes(&folds), vec![3, 3, 3]);
        assert_partition(&folds, 9);
    }

    // ---------- Cv ----------

    fn imbalanced_y() -> Vec<f32> {
        // 12 zéros puis 3 uns : un k-fold sans mélange mettrait tous les uns
        // dans le dernier pli
        let mut y = vec![0.0; 12];
        y.extend([1.0; 3]);
        y
    }

    #[test]
    fn cv_auto_is_stratified_for_classification() {
        let y = imbalanced_y();
        let kf = KFold::new(3);
        let auto = Cv::Auto(kf).split(&y, Task::Classification).unwrap();
        let strat = StratifiedKFold::new(3).split(&y).unwrap();
        assert_eq!(auto, strat);
        assert_eq!(class_counts(&auto, &y, 1.0), vec![1, 1, 1]);
    }

    #[test]
    fn cv_auto_keeps_shuffle_and_seed_for_stratified() {
        let y = imbalanced_y();
        let auto = Cv::Auto(KFold::new(3).with_shuffle(9)).split(&y, Task::Classification).unwrap();
        let strat = StratifiedKFold::new(3).with_shuffle(9).split(&y).unwrap();
        assert_eq!(auto, strat);
    }

    #[test]
    fn cv_auto_is_plain_kfold_for_regression() {
        // valeurs toutes différentes : un stratifié refuserait (1 ligne par classe)
        let y: Vec<f32> = (0..10).map(|i| i as f32 * 1.5).collect();
        let kf = KFold::new(5).with_shuffle(2);
        assert_eq!(Cv::Auto(kf).split(&y, Task::Regression).unwrap(), kf.split(10).unwrap());
    }

    #[test]
    fn cv_explicit_variants_ignore_the_task() {
        let y = imbalanced_y();
        let kf = KFold::new(3);
        let skf = StratifiedKFold::new(3);
        assert_eq!(Cv::KFold(kf).split(&y, Task::Classification).unwrap(), kf.split(15).unwrap());
        assert_eq!(Cv::Stratified(skf).split(&y, Task::Regression).unwrap(), skf.split(&y).unwrap());
        // le k-fold sans mélange met bien les 3 uns dans le dernier pli
        let plain = Cv::KFold(kf).split(&y, Task::Classification).unwrap();
        assert_eq!(class_counts(&plain, &y, 1.0), vec![0, 0, 3]);
    }

    #[test]
    fn cv_n_splits_and_default() {
        assert_eq!(Cv::Auto(KFold::new(4)).n_splits(), 4);
        assert_eq!(Cv::KFold(KFold::new(3)).n_splits(), 3);
        assert_eq!(Cv::Stratified(StratifiedKFold::new(6)).n_splits(), 6);
        assert_eq!(Cv::default(), Cv::Auto(KFold { n_splits: 5, shuffle: true, seed: 42 }));
    }
}
