pub fn precision(tp:f32, fp:f32) -> f32 {
    let score = (tp / (tp+fp)) as f32;

    score
}