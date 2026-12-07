pub fn accuracy(y_true: &[f32], y_pred: &[f32]) -> f32 {
    let score = y_true
        .iter()
        .zip(y_pred)
        .filter(|(y, yi)| yi.round() == y.round())
        .count() as f32
        / y_true.len() as f32;

    score
}
