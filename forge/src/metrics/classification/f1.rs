pub fn f1_score(precision:f32, recall:f32)->f32{
    let f1_score = 2.0 * (precision * recall / precision+recall) as f32;

    f1_score
}