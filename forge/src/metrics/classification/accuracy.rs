pub fn accuracy(y_true:&[f32], y_total:&[f32]) -> f32{
    let score = (y_true.len() / y_total.len()) as f32;

    score
}




