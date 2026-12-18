use serde::{Deserialize, Serialize};

use crate::{
    error::error::ForgeError,
    metrics::classification::labels::{argmax, class_indices, class_labels, distinct_classes, is_binary},
    model::{
        model::{Model, Task},
        persist::SavedModel,
    },
};

/// Une question posée par l'arbre : `x[feature] <= threshold` ?
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Split {
    pub feature: usize,
    pub threshold: f32,
    /// Numéro du nœud suivant si la réponse est oui, si elle est non.
    pub left: usize,
    pub right: usize,
}

/// Un nœud de l'arbre. Sans `split`, c'est une feuille.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    /// Moyenne de la cible sur les lignes d'entraînement du nœud ; en
    /// classification oui / non, c'est donc la part de la classe 1. Pour d'autres
    /// classes, c'est la plus fréquente (la plus petite à égalité).
    pub value: f32,
    /// Nombre de lignes d'entraînement passées par ce nœud.
    pub n_samples: usize,
    /// Part de chaque classe, dans l'ordre des classes ; vide pour une régression ou un oui / non.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shares: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<Split>,
}

/// Arbre de décision binaire (CART), pour une régression ou une classification.
///
/// Critère de découpe : MSE en régression, Gini en classification. Sur des
/// étiquettes 0 / 1, Gini = 2p(1 − p) est le double de la variance p(1 − p) : le
/// même score sert donc aux deux. Au-delà de deux classes, il faut compter chacune.
///
/// À égalité, la première colonne puis le plus petit seuil gagnent
/// (scikit-learn départage les colonnes au hasard).
#[derive(Debug, Clone)]
pub struct DecisionTree {
    task: Task,
    max_depth: Option<usize>,
    min_samples_split: usize,
    n_features: usize,
    // Les enfants sont désignés par leur numéro, pas par des `Box` : un arbre
    // très profond ne risque pas de dépasser la pile d'appels.
    nodes: Vec<Node>,
    classes: Vec<f32>,
}

impl DecisionTree {
    /// Profondeur illimitée, et au moins 2 lignes pour découper un nœud.
    pub fn new(task: Task) -> Self {
        DecisionTree { task, max_depth: None, min_samples_split: 2, n_features: 0, nodes: Vec::new(), classes: Vec::new() }
    }

    /// Un arbre déjà entraîné, pour prédire. `classes` : vide pour un oui / non.
    pub(crate) fn from_parts(task: Task, n_features: usize, nodes: Vec<Node>, mut classes: Vec<f32>) -> Self {
        if task == Task::Classification && classes.is_empty() {
            classes = vec![0.0, 1.0];
        }
        DecisionTree { n_features, nodes, classes, ..Self::new(task) }
    }

    /// Nombre maximal de questions entre la racine et une feuille.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = Some(max_depth);
        self
    }

    /// Un nœud de moins de `n` lignes devient une feuille.
    pub fn with_min_samples_split(mut self, n: usize) -> Self {
        self.min_samples_split = n;
        self
    }

    /// Les nœuds, la racine en premier. Vide avant `fit`.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Profondeur réelle : 0 pour une racine seule.
    pub fn depth(&self) -> usize {
        // un enfant est toujours rangé après son parent
        let mut depth = vec![0; self.nodes.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(s) = &node.split {
                depth[s.left] = depth[i] + 1;
                depth[s.right] = depth[i] + 1;
            }
        }
        depth.into_iter().max().unwrap_or(0)
    }

    /// Les nœuds traversés par une ligne, de la racine à la feuille.
    pub fn path(&self, row: &[f32]) -> Result<Vec<usize>, ForgeError> {
        if self.nodes.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        check_row("DecisionTree::predict", row, self.n_features)?;
        let mut path = vec![0];
        let mut current = 0;
        while let Some(s) = &self.nodes[current].split {
            current = if row[s.feature] <= s.threshold { s.left } else { s.right };
            path.push(current);
        }
        Ok(path)
    }

    // Les classes si elles ne sont pas celles d'un oui / non, sinon rien
    fn several_classes(&self) -> &[f32] {
        if is_binary(&self.classes) { &[] } else { &self.classes }
    }

    // La feuille atteinte par chaque ligne
    fn leaves(&self, x: &[Vec<f32>]) -> Result<Vec<&Node>, ForgeError> {
        x.iter().map(|row| Ok(&self.nodes[*self.path(row)?.last().ok_or(ForgeError::NotFitted)?])).collect()
    }

    /// Les réponses de l'arbre coupé à la profondeur `depth` : un nœud de ce niveau répond
    /// comme une feuille. Ce sont celles d'un arbre entraîné avec `with_max_depth(depth)` sur
    /// les mêmes lignes, car chaque question est choisie sans connaître la limite.
    pub fn predict_at_depth(&self, x: &[Vec<f32>], depth: usize) -> Result<Vec<f32>, ForgeError> {
        x.iter()
            .map(|row| {
                let path = self.path(row)?;
                Ok(self.answer(&self.nodes[path[depth.min(path.len() - 1)]]))
            })
            .collect()
    }

    // La réponse d'un nœud pris comme feuille : la règle de `predict`
    fn answer(&self, node: &Node) -> f32 {
        match self.task {
            // la moyenne, ou la classe la plus fréquente
            Task::Regression => node.value,
            Task::Classification if !is_binary(&self.classes) => node.value,
            // part de 1 ; égalité : 0, comme les autres classifieurs
            Task::Classification => f32::from(u8::from(node.value > 0.5)),
        }
    }

    fn leaf_values(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        Ok(self.leaves(x)?.into_iter().map(|leaf| leaf.value).collect())
    }
}

// Bonne largeur, et seulement des nombres finis : un NaN partirait toujours à droite
fn check_row(context: &'static str, row: &[f32], n_features: usize) -> Result<(), ForgeError> {
    if row.len() != n_features {
        return Err(ForgeError::LengthMismatch { context, left: row.len(), right: n_features });
    }
    match row.iter().find(|v| !v.is_finite()) {
        Some(&value) => Err(ForgeError::InvalidParameter { context, name: "feature value", value, expected: "a finite number" }),
        None => Ok(()),
    }
}

fn mean(y: &[f64], rows: &[usize]) -> f64 {
    rows.iter().map(|&i| y[i]).sum::<f64>() / rows.len() as f64
}

// Note d'une découpe, mise à jour à mesure que les lignes passent à gauche du seuil
trait SplitScore {
    /// Toutes les lignes à droite.
    fn start(&mut self, rows: &[usize]);
    fn move_left(&mut self, row: usize);
    /// Plus haut = mieux.
    fn score(&self, n_left: f64, n_right: f64) -> f64;
}

// Régression et oui / non : minimiser l'erreur des deux côtés revient à maximiser
// somme_gauche² / n_gauche + somme_droite² / n_droite (cible centrée).
struct Variance<'a> {
    y: &'a [f64],
    center: f64,
    total: f64,
    left: f64,
}

impl SplitScore for Variance<'_> {
    fn start(&mut self, rows: &[usize]) {
        self.total = rows.iter().map(|&i| self.y[i] - self.center).sum();
        self.left = 0.0;
    }

    fn move_left(&mut self, row: usize) {
        self.left += self.y[row] - self.center;
    }

    fn score(&self, n_left: f64, n_right: f64) -> f64 {
        let right = self.total - self.left;
        self.left * self.left / n_left + right * right / n_right
    }
}

// Gini à N classes : le minimiser revient à maximiser la même expression avec, de
// chaque côté, la somme des carrés des effectifs des classes.
struct Gini<'a> {
    class_of: &'a [usize],
    left: Vec<f64>,
    right: Vec<f64>,
    // sommes des carrés de `left` et de `right`, tenues à jour : (n ± 1)² = n² ± 2n + 1
    left_squares: f64,
    right_squares: f64,
}

impl SplitScore for Gini<'_> {
    fn start(&mut self, rows: &[usize]) {
        self.left.fill(0.0);
        self.right.fill(0.0);
        rows.iter().for_each(|&i| self.right[self.class_of[i]] += 1.0);
        self.left_squares = 0.0;
        self.right_squares = self.right.iter().map(|n| n * n).sum();
    }

    fn move_left(&mut self, row: usize) {
        let class = self.class_of[row];
        self.left_squares += 2.0 * self.left[class] + 1.0;
        self.right_squares -= 2.0 * self.right[class] - 1.0;
        self.left[class] += 1.0;
        self.right[class] -= 1.0;
    }

    fn score(&self, n_left: f64, n_right: f64) -> f64 {
        self.left_squares / n_left + self.right_squares / n_right
    }
}

// La meilleure question pour ces lignes, ou None si toutes les colonnes y sont constantes
fn best_split(x: &[Vec<f32>], rows: &[usize], n_features: usize, split: &mut dyn SplitScore) -> Option<(usize, f32)> {
    let mut best: Option<(f64, usize, f32)> = None;
    let mut sorted = rows.to_vec();
    for feature in 0..n_features {
        sorted.sort_by(|&a, &b| x[a][feature].total_cmp(&x[b][feature]));
        split.start(&sorted);
        for (k, pair) in sorted.windows(2).enumerate() {
            split.move_left(pair[0]);
            let (a, b) = (x[pair[0]][feature], x[pair[1]][feature]);
            if a == b {
                continue;
            }
            let score = split.score((k + 1) as f64, (sorted.len() - k - 1) as f64);
            if best.is_none_or(|(s, ..)| score > s) {
                // le milieu ; arrondi à `b`, il enverrait les deux valeurs à gauche
                let middle = a / 2.0 + b / 2.0;
                best = Some((score, feature, if middle >= a && middle < b { middle } else { a }));
            }
        }
    }
    best.map(|(_, feature, threshold)| (feature, threshold))
}

impl Model for DecisionTree {
    fn name(&self) -> &'static str {
        "Decision Tree"
    }

    fn to_saved(&self) -> Result<SavedModel, ForgeError> {
        if self.nodes.is_empty() {
            return Err(ForgeError::NotFitted);
        }
        Ok(SavedModel::DecisionTree { task: self.task, n_features: self.n_features, nodes: self.nodes.clone(), classes: self.several_classes().to_vec() })
    }

    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError> {
        const CONTEXT: &str = "DecisionTree::fit";
        if x.is_empty() {
            return Err(ForgeError::EmptyData { context: CONTEXT });
        }
        if x.len() != y.len() {
            return Err(ForgeError::LengthMismatch { context: CONTEXT, left: x.len(), right: y.len() });
        }
        if self.max_depth == Some(0) {
            return Err(ForgeError::InvalidParameter { context: CONTEXT, name: "max_depth", value: 0.0, expected: "at least 1" });
        }
        if self.min_samples_split < 2 {
            return Err(ForgeError::InvalidParameter {
                context: CONTEXT,
                name: "min_samples_split",
                value: self.min_samples_split as f32,
                expected: "at least 2",
            });
        }
        let n_features = x[0].len();
        x.iter().try_for_each(|row| check_row(CONTEXT, row, n_features))?;
        if let Some(&value) = y.iter().find(|v| !v.is_finite()) {
            return Err(ForgeError::InvalidParameter { context: CONTEXT, name: "target value", value, expected: "a finite number" });
        }
        let (labels, classes) = match self.task {
            Task::Regression => (y.to_vec(), Vec::new()),
            Task::Classification => (class_labels(CONTEXT, y)?, distinct_classes(CONTEXT, y)?),
        };
        let y: Vec<f64> = labels.iter().map(|&v| f64::from(v)).collect();
        // rempli seulement au-delà du oui / non
        let class_of = if is_binary(&classes) { Vec::new() } else { class_indices(&labels, &classes) };

        let leaf = |rows: &[usize]| {
            if class_of.is_empty() {
                return Node { value: mean(&y, rows) as f32, n_samples: rows.len(), shares: Vec::new(), split: None };
            }
            let mut counts = vec![0usize; classes.len()];
            rows.iter().for_each(|&i| counts[class_of[i]] += 1);
            let shares: Vec<f32> = counts.iter().map(|&n| (n as f64 / rows.len() as f64) as f32).collect();
            Node { value: classes[argmax(&shares)], n_samples: rows.len(), shares, split: None }
        };
        let all: Vec<usize> = (0..x.len()).collect();
        let mut nodes = vec![leaf(&all)];
        // nœuds à découper : numéro, lignes, profondeur
        let mut todo = vec![(0, all, 0)];
        while let Some((id, rows, depth)) = todo.pop() {
            let pure = rows.iter().all(|&i| y[i] == y[rows[0]]);
            if pure || rows.len() < self.min_samples_split || self.max_depth.is_some_and(|max| depth >= max) {
                continue;
            }
            // un nœud impur est découpé même sans gain immédiat : les
            // questions suivantes peuvent en apporter un (« ou exclusif »)
            let best = if class_of.is_empty() {
                let mut score = Variance { y: &y, center: mean(&y, &rows), total: 0.0, left: 0.0 };
                best_split(x, &rows, n_features, &mut score)
            } else {
                let zeros = vec![0.0; classes.len()];
                let mut score =
                    Gini { class_of: &class_of, left: zeros.clone(), right: zeros, left_squares: 0.0, right_squares: 0.0 };
                best_split(x, &rows, n_features, &mut score)
            };
            let Some((feature, threshold)) = best else { continue };
            let (yes, no): (Vec<usize>, Vec<usize>) = rows.into_iter().partition(|&i| x[i][feature] <= threshold);
            let left = nodes.len();
            nodes.extend([leaf(&yes), leaf(&no)]);
            nodes[id].split = Some(Split { feature, threshold, left, right: left + 1 });
            todo.extend([(left + 1, no, depth + 1), (left, yes, depth + 1)]);
        }
        self.n_features = n_features;
        self.nodes = nodes;
        self.classes = match self.task {
            Task::Classification if is_binary(&classes) => vec![0.0, 1.0],
            _ => classes,
        };
        Ok(())
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        Ok(self.leaves(x)?.into_iter().map(|leaf| self.answer(leaf)).collect())
    }

    /// Classification : part de la classe 1 dans la feuille atteinte.
    fn predict_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<f32>>, ForgeError> {
        match self.task {
            Task::Regression => Ok(None),
            Task::Classification => {
                let values = self.leaf_values(x)?;
                Ok(is_binary(&self.classes).then_some(values))
            }
        }
    }

    fn classes(&self) -> &[f32] {
        &self.classes
    }

    /// Classification : part de chaque classe dans la feuille atteinte.
    fn predict_class_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<Vec<f32>>>, ForgeError> {
        if self.task == Task::Regression {
            return Ok(None);
        }
        let shares = |leaf: &Node| match is_binary(&self.classes) {
            true => vec![1.0 - leaf.value, leaf.value],
            false => leaf.shares.clone(),
        };
        Ok(Some(self.leaves(x)?.into_iter().map(shares).collect()))
    }

    fn task(&self) -> Task {
        self.task
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Aucune valeur en double dans une colonne : scikit-learn n'a rien à départager
    fn data() -> (Vec<Vec<f32>>, Vec<f32>, Vec<f32>) {
        let x: Vec<Vec<f32>> = (0..58).map(|i| vec![((i * 37) % 61) as f32 / 7.0, ((i * 23) % 59) as f32 / 5.0]).collect();
        let value = x.iter().enumerate().map(|(i, r)| r[0] * r[0] - 3.0 * r[1] + ((i * 13) % 7) as f32).collect();
        let class = x.iter().enumerate().map(|(i, r)| f32::from(u8::from(r[0] + r[1] + ((i * 5) % 4) as f32 > 11.0))).collect();
        (x, value, class)
    }

    fn queries() -> Vec<Vec<f32>> {
        [[1.03, 2.07], [4.11, 9.3], [7.77, 1.5], [8.3, 10.9], [2.5, 6.6], [6.2, 4.4]].map(|q| q.to_vec()).to_vec()
    }

    fn close(got: &[f32], expected: &[f32]) {
        assert_eq!(got.len(), expected.len());
        assert!(got.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-3), "{got:?} != {expected:?}");
    }

    // Valeurs de DecisionTreeRegressor / DecisionTreeClassifier (scikit-learn 1.8),
    // identiques pour 30 valeurs de random_state.

    #[test]
    fn regression_matches_sklearn() {
        let (x, y, _) = data();
        let mut t = DecisionTree::new(Task::Regression).with_max_depth(3);
        t.fit(&x, &y).unwrap();
        close(&t.predict(&queries()).unwrap(), &[-4.1, -26.8912, 52.6671, 37.5904, -4.1, 37.5904]);
        assert_eq!((t.nodes().len(), t.depth()), (15, 3));
        let root = t.nodes()[0].split.as_ref().unwrap();
        assert_eq!(root.feature, 0);
        close(&[root.threshold], &[4.6429]);

        let mut t = DecisionTree::new(Task::Regression).with_max_depth(5).with_min_samples_split(8);
        t.fit(&x, &y).unwrap();
        close(&t.predict(&queries()).unwrap(), &[-2.251, -26.8912, 52.6671, 40.758, -5.949, 34.8871]);
        assert_eq!((t.nodes().len(), t.depth()), (25, 5));
        assert!(t.predict_proba(&queries()).unwrap().is_none());
    }

    #[test]
    fn classification_matches_sklearn() {
        let (x, _, y) = data();
        for (tree, expected, nodes, depth) in [
            (DecisionTree::new(Task::Classification).with_max_depth(3), [0.3462, 0.0, 0.0, 1.0, 0.3462, 0.6667], 11, 3),
            (DecisionTree::new(Task::Classification).with_max_depth(5).with_min_samples_split(8), [0.3529, 0.8, 0.0, 1.0, 0.3529, 0.6667], 13, 5),
            (DecisionTree::new(Task::Classification), [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 31, 11),
        ] {
            let mut t = tree;
            t.fit(&x, &y).unwrap();
            let p = t.predict_proba(&queries()).unwrap().unwrap();
            close(&p, &expected);
            assert_eq!((t.nodes().len(), t.depth()), (nodes, depth));
            let classes: Vec<f32> = p.iter().map(|p| f32::from(u8::from(*p > 0.5))).collect();
            assert_eq!(t.predict(&queries()).unwrap(), classes);
        }
    }

    #[test]
    fn a_deep_tree_cut_at_a_depth_answers_like_a_tree_limited_to_it() {
        let (x, value, class) = data();
        let three: Vec<f32> = class.iter().zip(&value).map(|(c, v)| if *v > 30.0 { 7.0 } else { c * 7.0 + 3.0 }).collect();
        for (task, y) in [(Task::Regression, value), (Task::Classification, class), (Task::Classification, three)] {
            let mut deep = DecisionTree::new(task);
            deep.fit(&x, &y).unwrap();
            for depth in 1..=deep.depth() + 2 {
                let mut limited = DecisionTree::new(task).with_max_depth(depth);
                limited.fit(&x, &y).unwrap();
                assert_eq!(deep.predict_at_depth(&x, depth).unwrap(), limited.predict(&x).unwrap(), "{task:?} {depth}");
            }
            assert_eq!(deep.predict_at_depth(&x, 0).unwrap(), DecisionTree::new(task).with_max_depth(1).fit_root(&x, &y));
        }
        assert!(matches!(DecisionTree::new(Task::Regression).predict_at_depth(&x, 2), Err(ForgeError::NotFitted)));
    }

    impl DecisionTree {
        // la réponse de la racine seule, pour toutes les lignes
        fn fit_root(mut self, x: &[Vec<f32>], y: &[f32]) -> Vec<f32> {
            self.fit(x, y).unwrap();
            let root = self.nodes[0].clone();
            x.iter().map(|_| self.answer(&root)).collect()
        }
    }

    #[test]
    fn unlimited_tree_learns_the_training_rows_perfectly() {
        let (x, value, class) = data();
        for (task, y) in [(Task::Regression, value), (Task::Classification, class)] {
            let mut t = DecisionTree::new(task);
            t.fit(&x, &y).unwrap();
            assert_eq!(t.predict(&x).unwrap(), y);
        }
        // ou exclusif : aucune première question n'apporte de gain
        let x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]].map(|r| r.to_vec());
        let mut t = DecisionTree::new(Task::Classification);
        t.fit(&x, &[0.0, 1.0, 1.0, 0.0]).unwrap();
        assert_eq!(t.predict(&x).unwrap(), [0.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn path_goes_from_the_root_to_the_leaf_that_answers() {
        let (x, y, _) = data();
        let mut t = DecisionTree::new(Task::Regression).with_max_depth(4);
        t.fit(&x, &y).unwrap();
        for row in &x {
            let path = t.path(row).unwrap();
            assert_eq!(path[0], 0);
            for step in path.windows(2) {
                let s = t.nodes()[step[0]].split.as_ref().unwrap();
                assert_eq!(step[1], if row[s.feature] <= s.threshold { s.left } else { s.right });
                assert!(t.nodes()[step[1]].n_samples < t.nodes()[step[0]].n_samples);
            }
            let leaf = &t.nodes()[*path.last().unwrap()];
            assert!(leaf.split.is_none());
            assert_eq!(t.predict(std::slice::from_ref(row)).unwrap(), [leaf.value]);
        }
    }

    #[test]
    fn a_very_deep_tree_does_not_overflow_the_stack() {
        // réponses alternées : chaque question n'isole qu'une ligne ou presque
        let n = 1_200;
        let x: Vec<Vec<f32>> = (0..n).map(|i| vec![i as f32]).collect();
        let y: Vec<f32> = (0..n).map(|i| (i % 2) as f32).collect();
        let mut t = DecisionTree::new(Task::Classification);
        t.fit(&x, &y).unwrap();
        assert!(t.depth() > 500, "{}", t.depth());
        assert_eq!(t.predict(&x).unwrap(), y);
    }

    #[test]
    fn rows_that_look_the_same_share_a_leaf() {
        let x = vec![vec![1.0], vec![1.0], vec![1.0], vec![2.0]];
        let mut t = DecisionTree::new(Task::Classification);
        t.fit(&x, &[1.0, 0.0, 0.0, 1.0]).unwrap();
        close(&t.predict_proba(&x).unwrap().unwrap(), &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0]);
        // deux valeurs qui se suivent en f32 : le seuil les sépare quand même
        let (a, b) = (1.0f32, 1.0f32.next_up());
        t.fit(&[vec![a], vec![b]], &[0.0, 1.0]).unwrap();
        assert_eq!(t.predict(&[vec![a], vec![b]]).unwrap(), [0.0, 1.0]);
    }

    // Mêmes conditions que les deux tests scikit-learn ci-dessus, avec trois classes
    #[test]
    fn several_classes_match_sklearn() {
        let (x, _, _) = data();
        let class = |(i, r): (usize, &Vec<f32>)| {
            if r[0] + r[1] + ((i * 5) % 9) as f32 > 13.0 {
                2.0
            } else if r[0] > r[1] + ((i * 3) % 7) as f32 - 4.0 {
                5.0
            } else {
                9.0
            }
        };
        let y: Vec<f32> = x.iter().enumerate().map(class).collect();
        let tree = || DecisionTree::new(Task::Classification);
        for (mut t, shares, classes, nodes, depth) in [
            (
                tree().with_max_depth(2),
                [[0.5385, 0.4615, 0.0], [0.7429, 0.0, 0.2571], [0.0, 1.0, 0.0], [0.7429, 0.0, 0.2571], [0.7429, 0.0, 0.2571], [0.5385, 0.4615, 0.0]],
                [2.0, 2.0, 5.0, 2.0, 2.0, 2.0],
                5,
                2,
            ),
            (
                tree().with_max_depth(3),
                [[1.0, 0.0, 0.0], [0.64, 0.0, 0.36], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.64, 0.0, 0.36], [0.0, 1.0, 0.0]],
                [2.0, 2.0, 5.0, 2.0, 2.0, 5.0],
                9,
                3,
            ),
            (
                tree().with_max_depth(5).with_min_samples_split(8),
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.5385, 0.0, 0.4615], [0.0, 1.0, 0.0]],
                [2.0, 9.0, 5.0, 2.0, 2.0, 5.0],
                13,
                5,
            ),
            (
                tree(),
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                [2.0, 9.0, 5.0, 2.0, 9.0, 5.0],
                15,
                6,
            ),
        ] {
            t.fit(&x, &y).unwrap();
            for (got, expected) in t.predict_class_proba(&queries()).unwrap().unwrap().iter().zip(&shares) {
                close(got, expected);
            }
            assert_eq!(t.predict(&queries()).unwrap(), classes);
            assert_eq!((t.nodes().len(), t.depth()), (nodes, depth));
        }
    }

    #[test]
    fn several_classes_reach_pure_leaves_and_ties_go_to_the_smallest_label() {
        let (x, _, _) = data();
        let y: Vec<f32> = (0..x.len()).map(|i| [3.0, 8.0, 4.0][i % 3]).collect();
        let mut t = DecisionTree::new(Task::Classification);
        t.fit(&x, &y).unwrap();
        assert_eq!(t.predict(&x).unwrap(), y);
        assert_eq!(t.classes(), [3.0, 4.0, 8.0]);
        assert!(t.predict_proba(&x).unwrap().is_none());
        // lignes identiques : une seule feuille, deux classes à égalité
        t.fit(&[vec![1.0], vec![1.0]], &[8.0, 3.0]).unwrap();
        assert_eq!(t.predict(&[vec![1.0]]).unwrap(), [3.0]);
        assert_eq!(t.predict_class_proba(&[vec![1.0]]).unwrap().unwrap(), [[0.5, 0.5]]);
    }

    #[test]
    fn a_yes_no_tree_has_no_class_shares_to_store() {
        let (x, value, class) = data();
        let mut t = DecisionTree::new(Task::Classification).with_max_depth(3);
        t.fit(&x, &class).unwrap();
        assert!(t.nodes().iter().all(|n| n.shares.is_empty()));
        assert_eq!(t.classes(), [0.0, 1.0]);
        let (ones, both) = (t.predict_proba(&x).unwrap().unwrap(), t.predict_class_proba(&x).unwrap().unwrap());
        assert!(ones.iter().zip(&both).all(|(p, b)| b[..] == [1.0 - p, *p]));
        let mut t = DecisionTree::new(Task::Regression);
        t.fit(&x, &value).unwrap();
        assert!(t.classes().is_empty() && t.predict_class_proba(&x).unwrap().is_none());
    }

    #[test]
    fn bad_inputs_are_typed_errors() {
        let x = vec![vec![1.0], vec![2.0]];
        let tree = || DecisionTree::new(Task::Classification);
        assert!(matches!(tree().predict(&x), Err(ForgeError::NotFitted)));
        assert!(matches!(tree().fit(&[], &[]), Err(ForgeError::EmptyData { .. })));
        assert!(matches!(tree().fit(&x, &[1.0]), Err(ForgeError::LengthMismatch { .. })));
        assert!(matches!(tree().fit(&[vec![1.0], vec![]], &[0.0, 1.0]), Err(ForgeError::LengthMismatch { .. })));
        let name = |r: Result<(), ForgeError>| match r {
            Err(ForgeError::InvalidParameter { name, .. }) => name,
            r => panic!("{r:?}"),
        };
        assert_eq!(name(tree().with_max_depth(0).fit(&x, &[0.0, 1.0])), "max_depth");
        assert_eq!(name(tree().with_min_samples_split(1).fit(&x, &[0.0, 1.0])), "min_samples_split");
        assert_eq!(name(tree().fit(&x, &[0.0, 2.5])), "class label");
        assert_eq!(name(tree().fit(&[vec![1.0], vec![f32::NAN]], &[0.0, 1.0])), "feature value");
        assert_eq!(name(DecisionTree::new(Task::Regression).fit(&x, &[0.0, f32::NAN])), "target value");
        let mut t = tree();
        t.fit(&x, &[0.0, 1.0]).unwrap();
        assert!(matches!(t.predict(&[vec![1.0, 2.0]]), Err(ForgeError::LengthMismatch { .. })));
        assert!(t.predict(&[vec![f32::NAN]]).is_err());
    }
}
