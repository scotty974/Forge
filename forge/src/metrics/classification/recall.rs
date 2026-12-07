use crate::metrics::classification::confusion_matrix::ConfusionMatrix;

pub fn recall(cm:ConfusionMatrix) -> f32 {
    let score = (cm.tp as f32 / (cm.tp as f32+cm.false_n as f32));

    score
}