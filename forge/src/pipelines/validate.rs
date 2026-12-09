use std::collections::{HashMap, VecDeque};

use crate::{
    error::error::ForgeError,
    pipelines::graph::{NodeId, Pipeline},
};

// Vérifie le graphe entier avant toute exécution.
pub fn validate(pipeline: &Pipeline) -> Result<(), ForgeError> {
    // 1. Le graphe n'est pas vide
    if pipeline.nodes().is_empty() {
        return Err(ForgeError::EmptyData { context: "validate" });
    }

    // 2. Chaque lien est valide (blocs, ports et types)
    for link in pipeline.links() {
        pipeline.check_link(link.from, &link.from_port, link.to, &link.to_port)?;
    }

    // 3. Chaque entrée de chaque bloc est branchée
    for node in pipeline.nodes() {
        for port in node.kind.inputs() {
            let connected = pipeline
                .links()
                .iter()
                .any(|l| l.to == node.id && l.to_port == port.name);

            if !connected {
                return Err(ForgeError::MissingInput {
                    context: "validate",
                    port: port.name.to_string(),
                });
            }
        }
    }

    // 4. Pas de boucle
    topological_order(pipeline)?;

    Ok(())
}

// Ordre d'exécution des blocs (algorithme de Kahn).
// Renvoie Cycle si certains blocs s'attendent en boucle.
pub fn topological_order(pipeline: &Pipeline) -> Result<Vec<NodeId>, ForgeError> {
    // 1. Compter les fils entrants de chaque bloc
    let mut in_degree: HashMap<NodeId, usize> =
        pipeline.nodes().iter().map(|n| (n.id, 0)).collect();
    for link in pipeline.links() {
        *in_degree.entry(link.to).or_insert(0) += 1;
    }

    // 2. La file de départ : les blocs qui n'attendent personne
    let mut queue: VecDeque<NodeId> = pipeline
        .nodes()
        .iter()
        .filter(|n| in_degree.get(&n.id) == Some(&0))
        .map(|n| n.id)
        .collect();

    // 3. Sortir un bloc, libérer ceux qu'il alimente
    let mut order = Vec::new();
    while let Some(id) = queue.pop_front() {
        order.push(id);
        for link in pipeline.links().iter().filter(|l| l.from == id) {
            if let Some(count) = in_degree.get_mut(&link.to) {
                *count -= 1;
                if *count == 0 {
                    queue.push_back(link.to);
                }
            }
        }
    }

    // 4. Un bloc manquant = une boucle
    if order.len() < pipeline.nodes().len() {
        return Err(ForgeError::Cycle {
            context: "topological_order",
        });
    }
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipelines::{
        block::{BlockKind, DATASET, MODEL, X, X_TEST, X_TRAIN, Y, Y_TEST, Y_TRAIN},
        graph::Link,
    };

    // Le pipeline immobilier complet : 6 blocs, 10 fils
    fn immobilier() -> (Pipeline, Vec<NodeId>) {
        let mut p = Pipeline::new();
        let load = p.add_blocks(BlockKind::LoadCsv { path: "data.csv".to_string() });
        let split = p.add_blocks(BlockKind::SplitTarget { target: "prix".to_string() });
        let tts = p.add_blocks(BlockKind::TrainTestSplit { test_size: 0.2, seed: Some(42) });
        let scaler = p.add_blocks(BlockKind::StandardScale);
        let reg = p.add_blocks(BlockKind::MultipleLinearRegression { lr: 0.005, epochs: 1_000, tol: None, alpha:0.0 });
        let eval = p.add_blocks(BlockKind::Evaluate);

        p.connect(load, DATASET, split, DATASET).unwrap();
        p.connect(split, X, tts, X).unwrap();
        p.connect(split, Y, tts, Y).unwrap();
        p.connect(tts, X_TRAIN, scaler, X_TRAIN).unwrap();
        p.connect(tts, X_TEST, scaler, X_TEST).unwrap();
        p.connect(scaler, X_TRAIN, reg, X).unwrap();
        p.connect(tts, Y_TRAIN, reg, Y).unwrap();
        p.connect(reg, MODEL, eval, MODEL).unwrap();
        p.connect(scaler, X_TEST, eval, X).unwrap();
        p.connect(tts, Y_TEST, eval, Y).unwrap();

        (p, vec![load, split, tts, scaler, reg, eval])
    }

    // Deux scalers branchés l'un sur l'autre : toutes les entrées sont branchées, mais en boucle
    fn two_scalers_in_a_loop() -> Pipeline {
        let mut p = Pipeline::new();
        let a = p.add_blocks(BlockKind::StandardScale);
        let b = p.add_blocks(BlockKind::StandardScale);
        p.connect(a, X_TRAIN, b, X_TRAIN).unwrap();
        p.connect(a, X_TEST, b, X_TEST).unwrap();
        p.connect(b, X_TRAIN, a, X_TRAIN).unwrap();
        p.connect(b, X_TEST, a, X_TEST).unwrap();
        p
    }

    // ---------- validate : cas valides ----------

    #[test]
    fn validate_full_pipeline_is_ok() {
        let (p, _) = immobilier();

        assert!(validate(&p).is_ok());
    }

    #[test]
    fn validate_single_block_without_inputs_is_ok() {
        let mut p = Pipeline::new();
        p.add_blocks(BlockKind::LoadCsv { path: "data.csv".to_string() });

        assert!(validate(&p).is_ok());
    }

    // ---------- validate : erreurs ----------

    #[test]
    fn validate_empty_pipeline_returns_error() {
        let p = Pipeline::new();

        let result = validate(&p);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn validate_unconnected_input_returns_error() {
        let mut p = Pipeline::new();
        p.add_blocks(BlockKind::SplitTarget { target: "prix".to_string() });

        let result = validate(&p);

        assert!(matches!(
            result,
            Err(ForgeError::MissingInput { ref port, .. }) if port == DATASET
        ));
    }

    #[test]
    fn validate_one_missing_input_among_several_returns_error() {
        // pipeline complet, sauf le fil y_test vers Evaluate
        let mut p = Pipeline::new();
        let tts = p.add_blocks(BlockKind::TrainTestSplit { test_size: 0.2, seed: None });
        let reg = p.add_blocks(BlockKind::SimpleLinearRegression);
        let eval = p.add_blocks(BlockKind::Evaluate);
        let split = p.add_blocks(BlockKind::SplitTarget { target: "prix".to_string() });
        let load = p.add_blocks(BlockKind::LoadCsv { path: "data.csv".to_string() });

        p.connect(load, DATASET, split, DATASET).unwrap();
        p.connect(split, X, tts, X).unwrap();
        p.connect(split, Y, tts, Y).unwrap();
        p.connect(tts, X_TRAIN, reg, X).unwrap();
        p.connect(tts, Y_TRAIN, reg, Y).unwrap();
        p.connect(reg, MODEL, eval, MODEL).unwrap();
        p.connect(tts, X_TEST, eval, X).unwrap();
        // pas de fil vers l'entrée y d'Evaluate

        let result = validate(&p);

        assert!(matches!(
            result,
            Err(ForgeError::MissingInput { ref port, .. }) if port == Y
        ));
    }

    #[test]
    fn validate_invalid_link_returns_error() {
        let mut p = Pipeline::new();
        let split = p.add_blocks(BlockKind::SplitTarget { target: "prix".to_string() });
        let tts = p.add_blocks(BlockKind::TrainTestSplit { test_size: 0.2, seed: None });
        // x (Features) vers y (Target), sans passer par connect
        p.push_link_unchecked(Link {
            from: split,
            from_port: X.to_string(),
            to: tts,
            to_port: Y.to_string(),
        });

        let result = validate(&p);

        assert!(matches!(result, Err(ForgeError::TypeMissMatch { .. })));
    }

    #[test]
    fn validate_link_to_unknown_block_returns_error() {
        let mut p = Pipeline::new();
        let load = p.add_blocks(BlockKind::LoadCsv { path: "data.csv".to_string() });
        p.push_link_unchecked(Link {
            from: load,
            from_port: DATASET.to_string(),
            to: 42,
            to_port: DATASET.to_string(),
        });

        let result = validate(&p);

        assert!(matches!(result, Err(ForgeError::UnknowNode { id: 42, .. })));
    }

    #[test]
    fn validate_loop_returns_error() {
        let p = two_scalers_in_a_loop();

        let result = validate(&p);

        assert!(matches!(result, Err(ForgeError::Cycle { .. })));
    }

    // ---------- topological_order ----------

    #[test]
    fn topological_order_follows_a_chain() {
        let mut p = Pipeline::new();
        let load = p.add_blocks(BlockKind::LoadCsv { path: "data.csv".to_string() });
        let split = p.add_blocks(BlockKind::SplitTarget { target: "prix".to_string() });
        p.connect(load, DATASET, split, DATASET).unwrap();

        let order = topological_order(&p).unwrap();

        assert_eq!(order, vec![load, split]);
    }

    #[test]
    fn topological_order_puts_every_source_before_its_target() {
        let (p, ids) = immobilier();

        let order = topological_order(&p).unwrap();

        assert_eq!(order.len(), ids.len());
        let position = |id: NodeId| order.iter().position(|&o| o == id).unwrap();
        for link in p.links() {
            assert!(
                position(link.from) < position(link.to),
                "le bloc {} doit passer avant le bloc {}",
                link.from,
                link.to
            );
        }
    }

    #[test]
    fn topological_order_does_not_depend_on_insertion_order() {
        // blocs ajoutés dans le désordre : Evaluate d'abord, LoadCsv en dernier
        let mut p = Pipeline::new();
        let split = p.add_blocks(BlockKind::SplitTarget { target: "prix".to_string() });
        let load = p.add_blocks(BlockKind::LoadCsv { path: "data.csv".to_string() });
        p.connect(load, DATASET, split, DATASET).unwrap();

        let order = topological_order(&p).unwrap();

        assert_eq!(order, vec![load, split]);
    }

    #[test]
    fn topological_order_includes_independent_blocks() {
        let mut p = Pipeline::new();
        p.add_blocks(BlockKind::LoadCsv { path: "a.csv".to_string() });
        p.add_blocks(BlockKind::LoadCsv { path: "b.csv".to_string() });

        let order = topological_order(&p).unwrap();

        assert_eq!(order.len(), 2);
    }

    #[test]
    fn topological_order_loop_returns_error() {
        let p = two_scalers_in_a_loop();

        let result = topological_order(&p);

        assert!(matches!(result, Err(ForgeError::Cycle { .. })));
    }
}
