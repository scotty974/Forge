pub fn f1_score(precision:f32, recall:f32)->f32{

    let deno = precision+recall;

    if deno == 0.0 {
        return 0.0
    }

    let f1_score = 2.0 * precision * recall / deno;

    f1_score
}