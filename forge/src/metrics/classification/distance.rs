pub fn euclidian_distance(x:&[f32], y:&[f32]) -> f32{
    let d = x.iter().zip(y).map(|(xi, yi)| (xi - yi).powi(2)).sum::<f32>().sqrt();
    d
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangle_3_4_5() {
        assert!((euclidian_distance(&[0.0, 0.0], &[3.0, 4.0]) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn same_point_is_zero() {
        assert_eq!(euclidian_distance(&[1.5, -2.0, 7.0], &[1.5, -2.0, 7.0]), 0.0);
    }

    #[test]
    fn opposite_differences_do_not_cancel() {
        // l'ancien bug : -1 et +1 s'annulaient
        let d = euclidian_distance(&[0.0, 0.0], &[1.0, -1.0]);
        assert!((d - 2.0_f32.sqrt()).abs() < 1e-6, "d = {d}");
    }

    #[test]
    fn is_symmetric() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, -1.0, 0.5];
        assert_eq!(euclidian_distance(&a, &b), euclidian_distance(&b, &a));
    }

    #[test]
    fn never_negative_nor_nan() {
        let d = euclidian_distance(&[0.0], &[3.0]);
        assert!((d - 3.0).abs() < 1e-6, "d = {d}");
    }
}