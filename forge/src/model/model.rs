use crate::error::error::ForgeError;

pub trait Model {
    fn fit(&mut self, x:&[Vec<f32>], y:&[f32]) -> Result<(), ForgeError>;
    fn predict(&self, x:&[Vec<f32>]) -> Result<Vec<f32>, ForgeError>;
    fn name(&self) -> &'static str;
}