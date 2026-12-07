use crate::metrics::classification::confusion_matrix::ConfusionMatrix;

pub fn accuracy(cm:ConfusionMatrix) -> f32 {

    let deno = cm.tp + cm.tn + cm.fp + cm.false_n;
    if deno == 0{
        return 0.0
    }

    let total = (cm.tp + cm.tn) as f32 / deno as f32;
    total
}
