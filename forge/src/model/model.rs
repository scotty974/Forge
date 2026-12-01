use crate::{error::error::ForgeError, model::callback::{Control, EpochInfo}};

pub trait Model {
    fn fit(&mut self, x: &[Vec<f32>], y: &[f32]) -> Result<(), ForgeError>;

    /// Default implementation ignores the callback entirely and just calls `fit`.
    /// Override this when the model trains iteratively and should support progress
    /// reporting / early stopping via `Control::Stop`.
    fn fit_with_callback(
        &mut self,
        x: &[Vec<f32>],
        y: &[f32],
        _callback: &mut dyn FnMut(EpochInfo) -> Control,
    ) -> Result<(), ForgeError> {
        self.fit(x, y)
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError>;
    fn name(&self) -> &'static str;
    fn loss_history(&self) -> &[f32] {
        &[]
    }
}