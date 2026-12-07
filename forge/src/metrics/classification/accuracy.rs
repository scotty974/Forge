use crate::metrics::classification::confusion_matrix::ConfusionMatrix;

pub fn accuracy(cm:ConfusionMatrix) -> f32 {
    let total = (cm.tp + cm.tn) as f32 / (cm.tp + cm.tn + cm.fp + cm.false_n) as f32;
    total
}
