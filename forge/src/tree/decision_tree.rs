use serde::{Deserialize, Serialize};

use crate::{
    error::error::ForgeError,
    metrics::classification::confusion_matrix::check_binary_labels,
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
    /// classification, c'est donc la part de la classe 1.
    pub value: f32,
    /// Nombre de lignes d'entraînement passées par ce nœud.
    pub n_samples: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<Split>,
}

/// Arbre de décision binaire (CART), pour une régression ou un oui / non.
///
/// Critère de découpe : MSE en régression, Gini en classification. Sur des
/// étiquettes 0 / 1, Gini = 2p(1 − p) est le double de la variance p(1 − p) :
/// une seule recherche de seuil suffit donc aux deux.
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
}

impl DecisionTree {
    /// Profondeur illimitée, et au moins 2 lignes pour découper un nœud.
    pub fn new(task: Task) -> Self {
        DecisionTree { task, max_depth: None, min_samples_split: 2, n_features: 0, nodes: Vec::new() }
    }

    /// Un arbre déjà entraîné, pour prédire.
    pub(crate) fn from_parts(task: Task, n_features: usize, nodes: Vec<Node>) -> Self {
        DecisionTree { n_features, nodes, ..Self::new(task) }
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

    fn leaf_values(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        x.iter().map(|row| Ok(self.nodes[*self.path(row)?.last().ok_or(ForgeError::NotFitted)?].value)).collect()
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

// La meilleure question pour ces lignes, ou None si toutes les colonnes y sont
// constantes. Minimiser l'erreur des deux côtés revient à maximiser
// somme_gauche² / n_gauche + somme_droite² / n_droite (cible centrée).
fn best_split(x: &[Vec<f32>], y: &[f64], rows: &[usize], n_features: usize) -> Option<(usize, f32)> {
    let center = mean(y, rows);
    let mut best: Option<(f64, usize, f32)> = None;
    let mut sorted = rows.to_vec();
    for feature in 0..n_features {
        sorted.sort_by(|&a, &b| x[a][feature].total_cmp(&x[b][feature]));
        let total: f64 = sorted.iter().map(|&i| y[i] - center).sum();
        let mut left = 0.0;
        for (k, pair) in sorted.windows(2).enumerate() {
            left += y[pair[0]] - center;
            let (a, b) = (x[pair[0]][feature], x[pair[1]][feature]);
            if a == b {
                continue;
            }
            let (n_left, n_right) = ((k + 1) as f64, (sorted.len() - k - 1) as f64);
            let right = total - left;
            let score = left * left / n_left + right * right / n_right;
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
        Ok(SavedModel::DecisionTree { task: self.task, n_features: self.n_features, nodes: self.nodes.clone() })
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
        let y: Vec<f64> = match self.task {
            Task::Regression => y.iter().map(|&v| f64::from(v)).collect(),
            Task::Classification => {
                check_binary_labels(CONTEXT, y)?;
                y.iter().map(|&v| f64::from(v.round())).collect()
            }
        };

        let leaf = |rows: &[usize]| Node { value: mean(&y, rows) as f32, n_samples: rows.len(), split: None };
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
            let Some((feature, threshold)) = best_split(x, &y, &rows, n_features) else { continue };
            let (yes, no): (Vec<usize>, Vec<usize>) = rows.into_iter().partition(|&i| x[i][feature] <= threshold);
            let left = nodes.len();
            nodes.extend([leaf(&yes), leaf(&no)]);
            nodes[id].split = Some(Split { feature, threshold, left, right: left + 1 });
            todo.extend([(left + 1, no, depth + 1), (left, yes, depth + 1)]);
        }
        self.n_features = n_features;
        self.nodes = nodes;
        Ok(())
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        let values = self.leaf_values(x)?;
        Ok(match self.task {
            Task::Regression => values,
            // égalité dans la feuille : 0, comme les autres classifieurs
            Task::Classification => values.into_iter().map(|p| if p > 0.5 { 1.0 } else { 0.0 }).collect(),
        })
    }

    /// Classification : part de la classe 1 dans la feuille atteinte.
    fn predict_proba(&self, x: &[Vec<f32>]) -> Result<Option<Vec<f32>>, ForgeError> {
        match self.task {
            Task::Regression => Ok(None),
            Task::Classification => self.leaf_values(x).map(Some),
        }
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
        assert_eq!(name(tree().fit(&x, &[0.0, 2.0])), "class label");
        assert_eq!(name(tree().fit(&[vec![1.0], vec![f32::NAN]], &[0.0, 1.0])), "feature value");
        assert_eq!(name(DecisionTree::new(Task::Regression).fit(&x, &[0.0, f32::NAN])), "target value");
        let mut t = tree();
        t.fit(&x, &[0.0, 1.0]).unwrap();
        assert!(matches!(t.predict(&[vec![1.0, 2.0]]), Err(ForgeError::LengthMismatch { .. })));
        assert!(t.predict(&[vec![f32::NAN]]).is_err());
    }
}
