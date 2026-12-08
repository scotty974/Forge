use crate::error::error::ForgeError;

pub fn sigmoid(x:f32) -> f32{
    let z = (-x).exp();
    1.0 / (1.0 + z)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_of_zero_is_one_half() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn large_positive_goes_to_one() {
        assert!(sigmoid(10.0) > 0.99, "sigmoid(10) = {}", sigmoid(10.0));
    }

    #[test]
    fn large_negative_goes_to_zero() {
        assert!(sigmoid(-10.0) < 0.01, "sigmoid(-10) = {}", sigmoid(-10.0));
    }

    #[test]
    fn is_symmetric() {
        // σ(-x) = 1 - σ(x)
        for x in [0.5, 1.0, 3.0, 7.0] {
            assert!((sigmoid(-x) - (1.0 - sigmoid(x))).abs() < 1e-6, "x = {x}");
        }
    }

    #[test]
    fn extreme_values_do_not_give_nan() {
        assert_eq!(sigmoid(-1000.0), 0.0);
        assert_eq!(sigmoid(1000.0), 1.0);
    }
}