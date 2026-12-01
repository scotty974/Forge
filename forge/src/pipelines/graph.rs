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

    pub fn connect(
        &mut self,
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



    pub fn nodes(&self) -> &[Node]{
        &self.nodes
    }

    pub fn links(&self) -> &[Link]{
        &self.links
    }
}
