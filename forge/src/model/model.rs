use crate::{
    error::error::ForgeError,
    model::callback::{Control, EpochInfo},
};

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
    fn name(&self) -> &'static str;
    fn loss_history(&self) -> &[f32] {
        &[]
    }

}
