use crate::metrics::classification::confusion_matrix::ConfusionMatrix;

pub fn precision(cm:ConfusionMatrix) -> f32 {
    let score = (cm.tp as f32 / (cm.tp as f32 +cm.fp as f32)) as f32;

    score
}