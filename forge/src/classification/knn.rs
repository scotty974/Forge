use crate::{
    error::error::ForgeError,
    metrics::classification::{
        distance::euclidian_distance,
        labels::{class_indices, class_labels, distinct_classes, is_binary, model_classes, rounded_labels},
    },
    model::{
        model::{Model, Task},
        persist::SavedModel,
    },
};

/// Le vote des voisins, voix après voix. C'est la seule règle de décision du modèle :
/// la classe qui a le plus de voix, et à égalité la plus petite (la première de `classes`).
/// Les classes sont désignées par leur position dans les classes triées du modèle.
#[derive(Debug, Clone, PartialEq)]
pub struct Ballot {
    counts: Vec<usize>,
    leader: usize,
    cast: usize,
}

impl Ballot {
    pub fn new(n_classes: usize) -> Self {
        Ballot { counts: vec![0; n_classes], leader: 0, cast: 0 }
    }

    /// Une voix de plus pour la classe `class`. Renvoie la classe en tête après cette voix :
    /// avec les voisins du plus proche au plus lointain, c'est la réponse pour k = 1, 2, …
    pub fn add(&mut self, class: usize) -> usize {
        self.counts[class] += 1;
        self.cast += 1;
        // seule la classe qui vient de gagner une voix peut prendre la tête
        let (c, best) = (self.counts[class], self.counts[self.leader]);
        if c > best || (c == best && class < self.leader) {
            self.leader = class;
        }
        self.leader
    }

    /// La classe en tête (la réponse du modèle) ; la première si aucune voix.
    pub fn leader(&self) -> usize {
        self.leader
    }

    /// Les voix de chaque classe.
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// Le nombre de voix.
    pub fn cast(&self) -> usize {
        self.cast
    }

    /// La part des voix de chaque classe (celles de `predict_class_proba`).
    pub fn shares(&self) -> Vec<f32> {
        self.counts.iter().map(|&n| n as f32 / self.cast.max(1) as f32).collect()
    }
}

/// Les `k` lignes de `x` les plus proches de `row` : (numéro, distance euclidienne), la plus
/// proche d'abord. À distance égale, la première ligne passe devant, comme un tri stable.
/// Toutes les lignes s'il y en a moins de `k`.
pub fn nearest(x: &[Vec<f32>], row: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut d: Vec<(usize, f32)> = x.iter().map(|xi| euclidian_distance(row, xi)).enumerate().collect();
    // distance puis numéro : un ordre total, donc une sélection partielle (rapide) donne
    // exactement les k premières lignes du tri stable
    let order = |a: &(usize, f32), b: &(usize, f32)| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0));
    let k = k.min(d.len());
    if k == 0 {
        return Vec::new();
    }
    if k < d.len() {
        d.select_nth_unstable_by(k - 1, order);
        d.truncate(k);
    }
    d.sort_unstable_by(order);
    d
}

#[derive(Debug, Clone)]
pub struct KNearestNeighbors {
    k: usize,
    x: Vec<Vec<f32>>,
    y: Vec<f32>,
    classes: Vec<f32>,
}

impl KNearestNeighbors {
    pub fn new(k: usize) -> Self {
        KNearestNeighbors {
            k,
            x: Vec::new(),
            y: Vec::new(),
            classes: Vec::new(),
        }
    }

    /// Un modèle déjà entraîné, pour prédire.
    pub(crate) fn from_parts(k: usize, x: Vec<Vec<f32>>, y: Vec<f32>) -> Self {
        let y = rounded_labels(&y);
        KNearestNeighbors { k, x, classes: model_classes(&y), y }
    }

    /// Le nombre de voisins consultés.
    pub fn k(&self) -> usize {
        self.k
    }

    /// Les lignes mémorisées (vide avant `fit`).
    pub fn rows(&self) -> &[Vec<f32>] {
        &self.x
    }

    /// La classe de chaque ligne mémorisée.
    pub fn labels(&self) -> &[f32] {
        &self.y
    }

    /// Les k lignes mémorisées les plus proches de `row`, celles qui votent (voir `nearest`).
    pub fn nearest(&self, row: &[f32]) -> Result<Vec<(usize, f32)>, ForgeError> {
        self.check_row(row)?;
        Ok(nearest(&self.x, row, self.k))
    }

    /// Le vote des k plus proches voisins, pour chaque ligne : ce que `predict` et
    /// `predict_class_proba` en retiennent.
    pub fn ballots(&self, x: &[Vec<f32>]) -> Result<Vec<Ballot>, ForgeError> {
        let class_of = class_indices(&self.y, &self.classes);
        x.iter()
            .map(|row| {
                let mut ballot = Ballot::new(self.classes.len());
                for (i, _) in self.nearest(row)? {
                    ballot.add(class_of[i]);
                }
                Ok(ballot)
            })
            .collect()
    }

    fn check_row(&self, row: &[f32]) -> Result<(), ForgeError> {
        let Some(first) = self.x.first() else { return Err(ForgeError::NotFitted) };
        if row.len() != first.len() {
            return Err(ForgeError::LengthMismatch { context: "KNearestNeighbors::predict", left: row.len(), right: first.len() });
        }
        Ok(())
    }

    // Part des k voisins pour chaque classe
    fn shares(&self, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        Ok(self.ballots(x)?.iter().map(Ballot::shares).collect())
    }
}

impl Model for KNearestNeighbors {
    fn name(&self) -> &'static str {
        "KNearestNeighbors"
    }

    fn to_saved(&self) -> Result<SavedModel, ForgeError> {
        if self.x.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        Ok(SavedModel::KNearestNeighbors { k: self.k, x: self.x.clone(), y: self.y.clone() })
    }

    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        if x.is_empty() {
            return Err(ForgeError::EmptyData {
                context: "KNearestNeighbors::fit",
            });
        }

        if x.len() != y.len() {
            return Err(ForgeError::LengthMismatch {
                context: "KNearestNeighbors::fit",
                left: x.len(),
                right: y.len(),
            });
        }

        if self.k == 0 || self.k > x.len() {
            return Err(ForgeError::InvalidParameter {
                context: "KNearestNeighbors::fit",
                name: "k",
                value: self.k as f32,
                expected: "between 1 and the numbers of rows",
            });
        }

        // refuse aussi une cible qui ressemble à un nombre à prédire
        distinct_classes("KNearestNeighbors::fit", y)?;
        self.y = class_labels("KNearestNeighbors::fit", y)?;
        self.classes = model_classes(&self.y);
        self.x = x.to_vec();

        Ok(())
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        // égalité : la plus petite classe (voir `Ballot`)
        Ok(self.ballots(x)?.iter().map(|b| self.classes[b.leader()]).collect())
    }

    /// Part de voisins de classe 1 : seulement k + 1 valeurs possibles.
    fn predict_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<f32>>, ForgeError> {
        let shares = self.shares(x)?;
        Ok(is_binary(&self.classes).then(|| shares.iter().map(|s| s[1]).collect()))
    }

    fn classes(&self) -> &[f32] {
        &self.classes
    }

    /// Part des voisins de chaque classe.
    fn predict_class_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<Vec<f32>>>, ForgeError> {
        self.shares(x).map(Some)
    }

    fn task(&self) -> crate::model::model::Task {
        Task::Classification
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::evaluate::{evaluate, EvaluationReport};

    /// Deux groupes bien séparés sur 2 colonnes :
    /// classe 0 autour de (0, 0), classe 1 autour de (10, 10).
    fn two_groups() -> (Vec<Vec<f32>>, Vec<f32>) {
        let x = vec![
            vec![0.0, 0.0], vec![1.0, 0.5], vec![0.5, 1.0], vec![1.0, 1.0],
            vec![10.0, 10.0], vec![9.0, 9.5], vec![9.5, 9.0], vec![9.0, 9.0],
        ];
        let y = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        (x, y)
    }

    fn trained(k: usize) -> KNearestNeighbors {
        let (x, y) = two_groups();
        let mut model = KNearestNeighbors::new(k);
        model.fit(&x, &y).unwrap();
        model
    }

    // ---------- probabilités ----------

    #[test]
    fn probability_is_the_share_of_neighbors_of_class_one() {
        let mut model = KNearestNeighbors::new(4);
        model.fit(&[vec![0.1], vec![0.2], vec![0.3], vec![0.4], vec![10.0]], &[0.0, 1.0, 1.0, 1.0, 0.0]).unwrap();
        assert_eq!(model.predict_proba(&[vec![0.0]]).unwrap(), Some(vec![0.75]));
        assert!(matches!(KNearestNeighbors::new(1).predict_proba(&[vec![0.0]]), Err(ForgeError::NotFitted)));
    }

    // ---------- vote ----------

    #[test]
    fn a_ballot_keeps_the_class_with_most_votes_and_the_smallest_on_a_tie() {
        let mut b = Ballot::new(3);
        assert_eq!((b.leader(), b.cast()), (0, 0));
        assert_eq!(b.add(2), 2);
        // égalité 1 - 1 : la plus petite
        assert_eq!(b.add(1), 1);
        assert_eq!(b.add(2), 2);
        assert_eq!(b.add(0), 2);
        assert_eq!(b.add(0), 0);
        assert_eq!((b.counts(), b.cast()), (&[2, 1, 2][..], 5));
        assert_eq!(b.shares(), vec![0.4, 0.2, 0.4]);
    }

    #[test]
    fn nearest_rows_come_closest_first_and_the_first_row_wins_a_tie() {
        let x = [vec![5.0], vec![1.0], vec![-1.0], vec![1.0], vec![3.0]];
        assert_eq!(nearest(&x, &[0.0], 3), vec![(1, 1.0), (2, 1.0), (3, 1.0)]);
        assert_eq!(nearest(&x, &[4.0], 2), vec![(0, 1.0), (4, 1.0)]);
        assert_eq!(nearest(&x, &[0.0], 9).len(), 5);
        assert!(nearest(&[], &[0.0], 2).is_empty());
    }

    #[test]
    fn nearest_keeps_exactly_the_start_of_a_full_stable_sort() {
        // petites coordonnées entières : beaucoup de distances égales ; une ligne NaN
        let mut s = 12345u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for round in 0..200 {
            let n = 1 + (next() % 40) as usize;
            let mut x: Vec<Vec<f32>> = (0..n).map(|_| vec![(next() % 4) as f32, (next() % 3) as f32 - 1.0]).collect();
            if round % 7 == 0 {
                x[n / 2][0] = f32::NAN;
            }
            let row = [(next() % 4) as f32 - 0.5 * (round % 2) as f32, 0.0];
            let mut full: Vec<(usize, f32)> = x.iter().map(|xi| euclidian_distance(&row, xi)).enumerate().collect();
            full.sort_by(|a, b| a.1.total_cmp(&b.1));
            for k in 0..=n + 2 {
                let got = nearest(&x, &row, k);
                let want = &full[..k.min(n)];
                assert_eq!(got.len(), want.len());
                assert!(got.iter().zip(want).all(|(g, w)| g.0 == w.0 && g.1.to_bits() == w.1.to_bits()), "{round} k={k} {got:?} {want:?}");
            }
        }
    }

    #[test]
    fn the_model_shows_its_neighbors_and_its_ballots() {
        // 10, 3, 7 à tour de rôle : k = 2 donne des égalités entre classes éparses
        let x: Vec<Vec<f32>> = (0..30).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..30).map(|i| [10.0, 3.0, 7.0][i % 3]).collect();
        for k in [1, 2, 3, 4] {
            let mut m = KNearestNeighbors::new(k);
            m.fit(&x, &y).unwrap();
            assert_eq!((m.k(), m.rows(), m.labels()), (k, &x[..], &y[..]));
            let queries: Vec<Vec<f32>> = (0..59).map(|i| vec![i as f32 * 0.5]).collect();
            let ballots = m.ballots(&queries).unwrap();
            let (pred, proba) = (m.predict(&queries).unwrap(), m.predict_class_proba(&queries).unwrap().unwrap());
            for (((q, b), p), pp) in queries.iter().zip(&ballots).zip(&pred).zip(&proba) {
                assert_eq!((m.classes()[b.leader()], &b.shares()), (*p, pp));
                let near = m.nearest(q).unwrap();
                assert_eq!(near, nearest(&x, q, k));
                assert_eq!(near.iter().filter(|(i, _)| y[*i] == *p).count(), b.counts()[b.leader()]);
            }
        }
        assert!(matches!(m_unfit().nearest(&[0.0]), Err(ForgeError::NotFitted)));
        assert!(matches!(trained(1).nearest(&[0.0]), Err(ForgeError::LengthMismatch { .. })));
    }

    fn m_unfit() -> KNearestNeighbors {
        KNearestNeighbors::new(1)
    }

    // ---------- prédiction ----------

    #[test]
    fn new_points_go_to_the_nearest_group() {
        let model = trained(3);
        let pred = model.predict(&[vec![0.8, 0.2], vec![9.7, 9.9]]).unwrap();
        assert_eq!(pred, vec![0.0, 1.0]);
    }

    #[test]
    fn k1_on_train_data_gives_back_y() {
        // Avec k = 1, chaque point du train est son propre voisin (distance 0)
        let (x, y) = two_groups();
        let model = trained(1);
        assert_eq!(model.predict(&x).unwrap(), y);
    }

    #[test]
    fn majority_vote_beats_the_single_nearest_neighbor() {
        // Le plus proche de 0.0 est de classe 0 (à 0.1),
        // mais les deux suivants (0.2 et 0.3) sont de classe 1.
        let x = vec![vec![0.1], vec![0.2], vec![0.3], vec![10.0]];
        let y = vec![0.0, 1.0, 1.0, 0.0];
        let query = [vec![0.0]];

        let mut k1 = KNearestNeighbors::new(1);
        k1.fit(&x, &y).unwrap();
        assert_eq!(k1.predict(&query).unwrap(), vec![0.0], "k = 1 : suit le plus proche");

        let mut k3 = KNearestNeighbors::new(3);
        k3.fit(&x, &y).unwrap();
        assert_eq!(k3.predict(&query).unwrap(), vec![1.0], "k = 3 : le vote l'emporte");
    }

    #[test]
    fn tie_with_even_k_predicts_zero() {
        // k = 2, un voisin de chaque classe : la règle choisie donne 0
        let x = vec![vec![-1.0], vec![1.0]];
        let y = vec![0.0, 1.0];
        let mut model = KNearestNeighbors::new(2);
        model.fit(&x, &y).unwrap();
        assert_eq!(model.predict(&[vec![0.0]]).unwrap(), vec![0.0]);
    }

    #[test]
    fn predict_returns_one_value_per_row() {
        let model = trained(3);
        let rows = vec![vec![0.0, 0.0]; 5];
        assert_eq!(model.predict(&rows).unwrap().len(), 5);
    }

    #[test]
    fn task_is_classification() {
        assert_eq!(KNearestNeighbors::new(3).task(), Task::Classification);
    }

    #[test]
    fn evaluate_gives_classification_report() {
        let (x, y) = two_groups();
        let model = trained(3);
        let report = evaluate(&model, &x, &y).unwrap();
        let EvaluationReport::Classification { accuracy, f1, .. } = report else {
            panic!("rapport de classification attendu");
        };
        assert_eq!(accuracy, 1.0);
        assert_eq!(f1, 1.0);
    }

    // ---------- plus de deux classes ----------

    #[test]
    fn several_classes_vote_and_ties_go_to_the_smallest_label() {
        let x: Vec<Vec<f32>> = [0.0, 1.0, 10.0, 11.0, 20.0, 21.0].iter().map(|v| vec![*v]).collect();
        let y = [7.0, 7.0, 3.0, 3.0, 5.0, 5.0];
        let mut m = KNearestNeighbors::new(2);
        m.fit(&x, &y).unwrap();
        assert_eq!(m.classes(), [3.0, 5.0, 7.0]);
        assert_eq!(m.predict(&x).unwrap(), y);
        // un voisin de classe 7, un de classe 3
        let between = [vec![5.6]];
        assert_eq!(m.predict(&between).unwrap(), [3.0]);
        assert_eq!(m.predict_class_proba(&between).unwrap().unwrap(), [[0.5, 0.0, 0.5]]);
        assert!(m.predict_proba(&between).unwrap().is_none());
    }

    // Valeurs de KNeighborsClassifier(5, algorithm="brute") (scikit-learn 1.8)
    #[test]
    fn negative_and_scattered_labels_match_sklearn() {
        let x: Vec<Vec<f32>> = (0..58).map(|i| vec![((i * 37) % 61) as f32 / 7.0, ((i * 23) % 59) as f32 / 5.0]).collect();
        let labels = [10.0, -4.0, 3.0, 7.0];
        let class = |(i, r): (usize, &Vec<f32>)| labels[((r[0] / 3.0) as usize + (r[1] / 4.0) as usize + usize::from(i % 5 == 0)) % 4];
        let y: Vec<f32> = x.iter().enumerate().map(class).collect();
        let queries = [[1.03, 2.07], [4.11, 9.3], [7.77, 1.5], [8.3, 10.9], [2.5, 6.6], [6.2, 4.4]].map(|q| q.to_vec());
        let mut m = KNearestNeighbors::new(5);
        m.fit(&x, &y).unwrap();
        assert_eq!(m.classes(), [-4.0, 3.0, 7.0, 10.0]);
        assert_eq!(m.predict(&queries).unwrap(), [-4.0, 3.0, 3.0, 10.0, 3.0, 3.0]);
        assert_eq!(
            m.predict_class_proba(&queries).unwrap().unwrap(),
            [[0.6, 0.2, 0.2, 0.0], [0.2, 0.6, 0.2, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.2, 0.8, 0.0, 0.0], [0.4, 0.6, 0.0, 0.0]]
        );
    }

    #[test]
    fn a_yes_no_gives_both_class_probabilities() {
        let mut m = KNearestNeighbors::new(4);
        m.fit(&[vec![0.1], vec![0.2], vec![0.3], vec![0.4], vec![10.0]], &[0.0, 1.0, 1.0, 1.0, 0.0]).unwrap();
        assert_eq!(m.predict_class_proba(&[vec![0.0]]).unwrap().unwrap(), [[0.25, 0.75]]);
        m.fit(&[vec![0.0], vec![1.0], vec![2.0], vec![3.0]], &[0.0; 4]).unwrap();
        assert_eq!(m.classes(), [0.0, 1.0]);
        assert_eq!(m.predict_proba(&[vec![0.0]]).unwrap(), Some(vec![0.0]));
    }

    // ---------- erreurs ----------

    #[test]
    fn a_target_that_is_not_a_class_is_refused() {
        let x: Vec<Vec<f32>> = (0..101).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..101).map(|i| i as f32).collect();
        assert!(matches!(KNearestNeighbors::new(1).fit(&x, &y), Err(ForgeError::TooManyClasses { .. })));
        let r = KNearestNeighbors::new(1).fit(&x[..2], &[1.5, 2.0]);
        assert!(matches!(r, Err(ForgeError::InvalidParameter { name: "class label", .. })));
    }

    #[test]
    fn k_zero_returns_error() {
        let (x, y) = two_groups();
        let mut model = KNearestNeighbors::new(0);
        assert!(matches!(model.fit(&x, &y), Err(ForgeError::InvalidParameter { .. })));
    }

    #[test]
    fn k_larger_than_train_returns_error() {
        let (x, y) = two_groups(); // 8 lignes
        let mut model = KNearestNeighbors::new(9);
        assert!(matches!(model.fit(&x, &y), Err(ForgeError::InvalidParameter { .. })));
    }

    #[test]
    fn k_equal_to_train_size_is_accepted() {
        let (x, y) = two_groups();
        let mut model = KNearestNeighbors::new(8);
        assert!(model.fit(&x, &y).is_ok());
    }

    #[test]
    fn predict_before_fit_returns_error() {
        let model = KNearestNeighbors::new(3);
        assert!(matches!(model.predict(&[vec![0.0, 0.0]]), Err(ForgeError::NotFitted)));
    }

    #[test]
    fn empty_data_returns_error() {
        let mut model = KNearestNeighbors::new(1);
        assert!(matches!(model.fit(&[], &[]), Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn different_lengths_return_error() {
        let mut model = KNearestNeighbors::new(1);
        let result = model.fit(&[vec![1.0], vec![2.0]], &[0.0]);
        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }

    #[test]
    fn predict_with_wrong_number_of_columns_returns_error() {
        let model = trained(3); // entraîné sur 2 colonnes
        let result = model.predict(&[vec![1.0, 2.0, 3.0]]);
        assert!(matches!(result, Err(ForgeError::LengthMismatch { .. })));
    }
}