use crate::{
    error::error::ForgeError,
    model::model::Model,
    utils::calcul_linear::get_coefficient,
};

pub struct LinearRegression {
    weights: f32,
    bias: f32,
}

impl LinearRegression {
    pub fn new() -> Self {
        LinearRegression {
            weights: 0.0,
            bias: 0.0,
        }
    }

    pub fn slope(&self) -> f32 {
        self.weights
    }

    pub fn intercept(&self) -> f32 {
        self.bias
    }
}

impl Model for LinearRegression {
    fn name(&self) -> &'static str {
        "Linear Regression"
    }

    fn fit(
        &mut self,
        x: &[Vec<f32>],
        y: &[f32],
    ) -> Result<(), ForgeError> {
        let mut x_row = Vec::new();
        for row in x {
            if row.len() != 1 {
                return Err(ForgeError::InvalidParameter {
                    context: "LinearRegression::fit",
                    name: "number of columns",
                    value: row.len() as f32,
                    expected: "exactly 1 column",
                });
            }
            x_row.push(row[0]);
        }
        (self.weights, self.bias) = get_coefficient(&x_row, y)?;
        Ok(())
    }

    fn predict(&self, x: &[Vec<f32>]) -> Result<Vec<f32>, ForgeError> {
        let mut prediction: Vec<f32> = Vec::new();
        let mut x_row = Vec::new();

        for row in x {
            if row.len() != 1 {
                return Err(ForgeError::InvalidParameter {
                    context: "LinearRegression::fit",
                    name: "number of colums",
                    value: row.len() as f32,
                    expected: "exactly 1 column",
                });
            }
            x_row.push(row[0]);
        }

        for item in x_row {
            let y = self.weights * item + self.bias;
            prediction.push(y);
        }

        Ok(prediction)
    }
   
}
