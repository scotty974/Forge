use std::collections::HashMap;

use crate::{
    error::error::ForgeError,
    pipelines::{
        graph::{NodeId, Pipeline},
        validate::{topological_order, validate},
        value::Value,
    },
};

pub fn execute(pipeline: &Pipeline) -> Result<HashMap<(NodeId, String), Value>, ForgeError> {
    validate(pipeline)?;
    let order = topological_order(pipeline)?;
    let mut shop: HashMap<(NodeId, String), Value> = HashMap::new();

    for id in order {
        let bloc = pipeline.node(id)?;

        // a + b + c : rassembler les entrées, puis lancer le bloc
        let outputs = {
            let mut inputs: HashMap<&'static str, &Value> = HashMap::new();

            for port in bloc.kind.inputs() {
                let link = pipeline
                    .links()
                    .iter()
                    .find(|l| l.to == id && l.to_port == port.name)
                    .ok_or_else(|| ForgeError::MissingInput {
                        context: "execute",
                        port: port.name.to_string(),
                    })?;

                let value = shop
                    .get(&(link.from, link.from_port.clone()))
                    .ok_or_else(|| ForgeError::MissingInput {
                        context: "execute",
                        port: port.name.to_string(),
                    })?;

                inputs.insert(port.name, value);
            }

            bloc.kind.run(&inputs)?
        };

        // d : ranger les sorties dans le magasin
        for (port, value) in outputs {
            shop.insert((id, port.to_string()), value);
        }
    }

    Ok(shop)
}
