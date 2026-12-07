use crate::metrics::classification::confusion_matrix::ConfusionMatrix;

pub fn recall(cm:ConfusionMatrix) -> f32 {
    let deno = cm.tp + cm.false_n;
    if deno == 0{
        return 0.0
    }

    let score = cm.tp as f32 / deno as f32;

    score
}