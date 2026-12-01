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