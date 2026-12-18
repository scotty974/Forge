use crate::{error::error::ForgeError, pipelines::block::BlockKind};

pub type NodeId = usize;

pub struct Node {
    pub id: NodeId,
    pub kind: BlockKind,
}

pub struct Link {
    pub from: NodeId,
    pub from_port: String,
    pub to: NodeId,
    pub to_port: String,
}

pub struct Pipeline {
    nodes: Vec<Node>,
    links: Vec<Link>,
    next_id: NodeId,
}

impl Pipeline {
    #[cfg(test)]
    pub(crate) fn push_link_unchecked(&mut self, link: Link) {
        self.links.push(link);
    }
    pub fn new() -> Self {
        Pipeline {
            nodes: Vec::new(),
            links: Vec::new(),
            next_id: 0,
        }
    }

    pub fn add_blocks(&mut self, kind: BlockKind) -> NodeId {
        let id = self.next_id;
        self.nodes.push(Node { id, kind });
        self.next_id += 1;
        id
    }

    pub fn node(&self, id: NodeId) -> Result<&Node, ForgeError> {
        self.nodes
            .iter()
            .find(|&i| i.id == id)
            .ok_or(ForgeError::UnknowNode {
                context: "Pipeline::node",
                id,
            })
    }
    pub fn check_link(
        &self,
        from: NodeId,
        from_port: &str,
        to: NodeId,
        to_port: &str,
    ) -> Result<(), ForgeError> {
        let out_port = self
            .node(from)?
            .kind
            .outputs()
            .into_iter()
            .find(|p| p.name == from_port)
            .ok_or_else(|| ForgeError::UnknowPort {
                context: "Pipeline::connect",
                node: from,
                port: from_port.to_string(),
            })?;
        let in_port = self
            .node(to)?
            .kind
            .inputs()
            .into_iter()
            .find(|p| p.name == to_port)
            .ok_or_else(|| ForgeError::UnknowPort {
                context: "Pipeline::connect",
                node: to,
                port: to_port.to_string(),
            })?;

        if in_port.value_type != out_port.value_type {
            return Err(ForgeError::TypeMissMatch {
                context: "Pipeline::connect",
                expected: in_port.value_type.name().to_string(),
                found: out_port.value_type.name(),
            });
        }
        Ok(())
    }

    pub fn connect(
        &mut self,
        from: NodeId,
        from_port: &str,
        to: NodeId,
        to_port: &str,
    ) -> Result<(), ForgeError> {
        self.check_link(from, from_port, to, to_port)?;
        if self
            .links
            .iter()
            .any(|l| l.to == to && l.to_port == to_port)
        {
            return Err(ForgeError::InputAlreadyConnected {
                context: "Pipeline::connect",
                node: to,
                port: to_port.to_string(),
            });
        }

        self.links.push(Link {
            from,
            from_port: from_port.to_string(),
            to,
            to_port: to_port.to_string(),
        });
        Ok(())
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn links(&self) -> &[Link] {
        &self.links
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::penalty::Penalty;
    use crate::pipelines::block::{DATASET, MODEL, REPORT, X, X_TEST, X_TRAIN, Y, Y_TEST, Y_TRAIN};

    fn load() -> BlockKind {
        BlockKind::LoadCsv {
            path: "data.csv".to_string(),
        }
    }

    fn split_target() -> BlockKind {
        BlockKind::SplitTarget {
            target: "y".to_string(),
        }
    }

    fn train_test_split() -> BlockKind {
        BlockKind::TrainTestSplit {
            test_size: 0.2,
            seed: Some(42),
        }
    }

    // ---------- add_blocks / node ----------

    #[test]
    fn add_blocks_gives_distinct_increasing_ids() {
        let mut p = Pipeline::new();

        let a = p.add_blocks(load());
        let b = p.add_blocks(split_target());
        let c = p.add_blocks(BlockKind::Evaluate);

        assert_eq!((a, b, c), (0, 1, 2));
        assert_eq!(p.nodes().len(), 3);
    }

    #[test]
    fn node_finds_block_by_id() {
        let mut p = Pipeline::new();
        p.add_blocks(load());
        let id = p.add_blocks(BlockKind::Evaluate);

        let node = p.node(id).unwrap();

        assert_eq!(node.id, id);
        assert_eq!(node.kind.name(), "Evaluate");
    }

    #[test]
    fn node_unknown_id_returns_error() {
        let p = Pipeline::new();

        let result = p.node(7);

        assert!(matches!(result, Err(ForgeError::UnknowNode { id: 7, .. })));
    }

    // ---------- connect : cas valides ----------

    #[test]
    fn connect_valid_link_is_stored() {
        let mut p = Pipeline::new();
        let a = p.add_blocks(load());
        let b = p.add_blocks(split_target());

        p.connect(a, DATASET, b, DATASET).unwrap();

        assert_eq!(p.links().len(), 1);
        let link = &p.links()[0];
        assert_eq!((link.from, link.to), (a, b));
        assert_eq!(link.from_port, DATASET);
        assert_eq!(link.to_port, DATASET);
    }

    #[test]
    fn connect_one_output_to_several_blocks() {
        let mut p = Pipeline::new();
        let split = p.add_blocks(split_target());
        let scaler = p.add_blocks(BlockKind::StandardScale);
        let reg = p.add_blocks(BlockKind::SimpleLinearRegression);

        p.connect(split, X, scaler, X).unwrap();
        p.connect(split, X, reg, X).unwrap();

        assert_eq!(p.links().len(), 2);
    }

    #[test]
    fn connect_full_immobilier_pipeline() {
        let mut p = Pipeline::new();
        let load = p.add_blocks(load());
        let split = p.add_blocks(split_target());
        let tts = p.add_blocks(train_test_split());
        let scaler = p.add_blocks(BlockKind::StandardScale);
        let reg = p.add_blocks(BlockKind::MultipleLinearRegression {
            lr: 0.005,
            epochs: 1_000,
            tol: None,
            penalty: Penalty::None
        });
        let eval = p.add_blocks(BlockKind::Evaluate);

        p.connect(load, DATASET, split, DATASET).unwrap();
        p.connect(split, X, scaler, X).unwrap();
        p.connect(scaler, X, tts, X).unwrap();
        p.connect(split, Y, tts, Y).unwrap();
        p.connect(tts, X_TRAIN, reg, X).unwrap();
        p.connect(tts, Y_TRAIN, reg, Y).unwrap();
        p.connect(reg, MODEL, eval, MODEL).unwrap();
        p.connect(tts, X_TEST, eval, X).unwrap();
        p.connect(tts, Y_TEST, eval, Y).unwrap();

        assert_eq!(p.links().len(), 9);
        assert!(
            p.node(eval)
                .unwrap()
                .kind
                .outputs()
                .iter()
                .any(|port| port.name == REPORT)
        );
    }

    // ---------- connect : erreurs ----------

    #[test]
    fn connect_unknown_from_node_returns_error() {
        let mut p = Pipeline::new();
        let b = p.add_blocks(split_target());

        let result = p.connect(99, DATASET, b, DATASET);

        assert!(matches!(result, Err(ForgeError::UnknowNode { id: 99, .. })));
    }

    #[test]
    fn connect_unknown_to_node_returns_error() {
        let mut p = Pipeline::new();
        let a = p.add_blocks(load());

        let result = p.connect(a, DATASET, 99, DATASET);

        assert!(matches!(result, Err(ForgeError::UnknowNode { id: 99, .. })));
    }

    #[test]
    fn connect_unknown_port_returns_error() {
        let mut p = Pipeline::new();
        let a = p.add_blocks(load());
        let b = p.add_blocks(split_target());

        let result = p.connect(a, "inexistant", b, DATASET);

        assert!(matches!(
            result,
            Err(ForgeError::UnknowPort { ref port, .. }) if port == "inexistant"
        ));
    }

    #[test]
    fn connect_input_used_as_output_returns_error() {
        let mut p = Pipeline::new();
        let split = p.add_blocks(split_target());
        let tts = p.add_blocks(train_test_split());

        // "dataset" est une entrée de SplitTarget, pas une sortie
        let result = p.connect(split, DATASET, tts, X);

        assert!(matches!(result, Err(ForgeError::UnknowPort { .. })));
    }

    #[test]
    fn connect_wrong_type_returns_error() {
        let mut p = Pipeline::new();
        let split = p.add_blocks(split_target());
        let tts = p.add_blocks(train_test_split());

        // x (Features) vers l'entrée y (Target)
        let result = p.connect(split, X, tts, Y);

        assert!(matches!(result, Err(ForgeError::TypeMissMatch { .. })));
    }

    #[test]
    fn connect_input_already_connected_returns_error() {
        let mut p = Pipeline::new();
        let split_a = p.add_blocks(split_target());
        let split_b = p.add_blocks(split_target());
        let tts = p.add_blocks(train_test_split());

        p.connect(split_a, X, tts, X).unwrap();
        let result = p.connect(split_b, X, tts, X);

        assert!(matches!(
            result,
            Err(ForgeError::InputAlreadyConnected { ref port, .. }) if port == X
        ));
    }

    #[test]
    fn failed_connect_adds_no_link() {
        let mut p = Pipeline::new();
        let split = p.add_blocks(split_target());
        let tts = p.add_blocks(train_test_split());

        let _ = p.connect(split, X, tts, Y);

        assert!(p.links().is_empty());
    }

    #[test]
    fn a_clusterer_and_a_model_cannot_be_linked_to_each_others_blocks() {
        use crate::pipelines::block::CLUSTERER;
        let mut p = Pipeline::new();
        let kmeans = p.add_blocks(BlockKind::KMeans { k: 2, max_iter: 10, n_init: 1, seed: 0 });
        let evaluate = p.add_blocks(BlockKind::Evaluate);
        let report = p.add_blocks(BlockKind::ClusterReport);
        let linear = p.add_blocks(BlockKind::SimpleLinearRegression);
        assert!(matches!(p.connect(kmeans, CLUSTERER, evaluate, MODEL), Err(ForgeError::TypeMissMatch { .. })));
        assert!(matches!(p.connect(linear, MODEL, report, CLUSTERER), Err(ForgeError::TypeMissMatch { .. })));
        assert!(p.connect(kmeans, CLUSTERER, report, CLUSTERER).is_ok());
    }
}
