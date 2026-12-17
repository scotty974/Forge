use serde::{Deserialize, Serialize};

use crate::{
    error::error::ForgeError,
    model::{
        callback::{Control, EpochInfo},
        persist::SavedModel,
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    Regression,
    Classification,
}
pub trait Model {
    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError>;

    fn fit_with_callback(
        &mut self,
        x: &[Vec<f32>],
        y: &[f32],
        _callback: &mut dyn FnMut(EpochInfo) -> Control,
    ) -> Result<(), ForgeError> {
        self.fit(x, y)
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError>;

    /// Classification : probabilité de la classe 1 pour chaque ligne, sur laquelle
    /// `predict` applique son seuil. `None` si le modèle n'en donne pas.
    fn predict_proba(&self, _x: &[Vec<f32>]) -> Result<Option<Vec<f32>>, ForgeError> {
        Ok(None)
    }

    fn name(&self) -> &'static str;
    fn loss_history(&self) -> &[f32] {
        &[]
    }

    fn task(&self) -> Task {
        Task::Regression
    }

    /// Ce que le modèle a appris, pour l'enregistrer (voir `model::persist::ModelFile`).
    /// `NotFitted` avant `fit` ; `InvalidConfig` pour un modèle qui ne s'enregistre pas.
    fn to_saved(&self) -> Result<SavedModel, ForgeError> {
        Err(ForgeError::InvalidConfig { context: "Model::to_saved", reason: format!("{} can't be saved", self.name()) })
    }
}
