//! Regroupement : des modèles sans cible, qui rangent les lignes en groupes.
//!
//! Ce n'est pas un `Model` : il n'y a rien à prédire ni à comparer, donc ni validation
//! croisée, ni recherche sur grille, ni `evaluate` (voir `evaluate_clusters`).

pub mod kmeans;

use crate::{error::error::ForgeError, model::persist::SavedClusterer};

/// Un modèle de regroupement par centres : chaque ligne va au groupe du centre le plus
/// proche (distance euclidienne).
pub trait Clusterer {
    /// Apprend les groupes à partir des lignes seules.
    fn fit(&mut self, x: &[Vec<f32>]) -> Result<(), ForgeError>;

    /// Le groupe de chaque ligne, de 0 à `centers().len() − 1`.
    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<usize>, ForgeError> {
        Ok(self.assign(x)?.0)
    }

    /// Distance de chaque ligne au centre de chaque groupe (colonne `j` : groupe `j`).
    fn transform(&self, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, ForgeError> {
        Ok(self.assign(x)?.1)
    }

    /// `predict` et `transform` en un seul passage : le groupe est le plus proche des
    /// centres dans ces distances (à égalité, le plus petit numéro).
    fn assign(&self, x: &[Vec<f32>]) -> Result<(Vec<usize>, Vec<Vec<f32>>), ForgeError>;

    /// Les centres, un par groupe. Vide avant `fit`.
    fn centers(&self) -> &[Vec<f32>];

    fn name(&self) -> &'static str;

    /// Ce qu'il faut garder pour prédire, pour `ModelFile::new_clusterer`.
    fn to_saved(&self) -> Result<SavedClusterer, ForgeError>;
}
