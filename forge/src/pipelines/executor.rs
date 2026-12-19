use std::collections::HashMap;

use crate::{
    error::error::ForgeError,
    parallel::Parallelism,
    model::callback::{Control, EpochInfo},
    pipelines::{
        block::BlockEvent,
        graph::{NodeId, Pipeline},
        validate::{topological_order, validate},
        value::Value,
    },
};

// Ce que l'exécuteur raconte pendant qu'il travaille
pub enum ExecEvent {
    BlockStarted { node: NodeId },
    Epoch { node: NodeId, info: EpochInfo },
    /// Progression d'un bloc à plusieurs entraînements (GridSearch, CrossValidate, KMeans) :
    /// `done` entraînements sur `total` sont faits, le suivant commence
    /// (`done == total`, GridSearch seulement : il reste le ré-entraînement final).
    Progress { node: NodeId, done: usize, total: usize },
    BlockFinished { node: NodeId },
}

// Raccourci : exécute le pipeline sans écouter les événements
pub fn execute(pipeline: &Pipeline) -> Result<HashMap<(NodeId, String), Value>, ForgeError> {
    execute_with_events(pipeline, &mut |_| Control::Continue)
}

// Exécute le pipeline en envoyant un événement à chaque étape.
// Répondre Stop sur un BlockStarted annule l'exécution (Cancelled).
// Répondre Stop sur un Epoch arrête seulement l'entraînement en cours.
// Répondre Stop sur un Progress arrête la recherche sur grille : le bloc garde
// le meilleur candidat déjà évalué et la suite du pipeline s'exécute
// (si aucun candidat n'est allé au bout : Cancelled, ou l'erreur du premier
// candidat en échec s'il y en a déjà eu un). Pour CrossValidate, il garde les
// plis terminés s'il y en a au moins 2, sinon : Cancelled. Pour KMeans, il garde le
// meilleur des essais terminés (au moins un, sinon : Cancelled).
pub fn execute_with_events(
    pipeline: &Pipeline,
    on_event: &mut dyn FnMut(ExecEvent) -> Control,
) -> Result<HashMap<(NodeId, String), Value>, ForgeError> {
    execute_with(pipeline, Parallelism::default(), on_event)
}

// Comme `execute_with_events`, avec au plus `parallelism` threads pour les entraînements
// indépendants d'un bloc (plis, candidats, essais de KMeans). Les blocs, eux, s'exécutent
// l'un après l'autre, et les événements arrivent tous sur le thread appelant, dans l'ordre.
// Les sorties ne dépendent pas du nombre de threads.
pub fn execute_with(
    pipeline: &Pipeline,
    parallelism: Parallelism,
    on_event: &mut dyn FnMut(ExecEvent) -> Control,
) -> Result<HashMap<(NodeId, String), Value>, ForgeError> {
    validate(pipeline)?;
    let order = topological_order(pipeline)?;
    let mut shop: HashMap<(NodeId, String), Value> = HashMap::new();

    for id in order {
        let bloc = pipeline.node(id)?;

        // prévenir que le bloc démarre, et s'arrêter si on nous le demande
        if matches!(on_event(ExecEvent::BlockStarted { node: id }), Control::Stop) {
            return Err(ForgeError::Cancelled {
                context: "execute_with_events",
            });
        }

        // rassembler les entrées, puis lancer le bloc
        let outputs = {
            let mut inputs: HashMap<&'static str, &Value> = HashMap::new();

            for port in bloc.kind.inputs() {
                let link = pipeline
                    .links()
                    .iter()
                    .find(|l| l.to == id && l.to_port == port.name)
                    .ok_or_else(|| ForgeError::MissingInput {
                        context: "execute_with_events",
                        port: port.name.to_string(),
                    })?;

                let value = shop
                    .get(&(link.from, link.from_port.clone()))
                    .ok_or_else(|| ForgeError::MissingInput {
                        context: "execute_with_events",
                        port: port.name.to_string(),
                    })?;

                inputs.insert(port.name, value);
            }

            // chaque epoch / progression du bloc devient un événement, avec le numéro du bloc
            bloc.kind.run_with_parallelism(&inputs, parallelism.clone(), &mut |event| match event {
                BlockEvent::Epoch(info) => on_event(ExecEvent::Epoch { node: id, info }),
                BlockEvent::Progress { done, total } => on_event(ExecEvent::Progress { node: id, done, total }),
            })?
        };

        // ranger les sorties dans le magasin
        for (port, value) in outputs {
            shop.insert((id, port.to_string()), value);
        }

        on_event(ExecEvent::BlockFinished { node: id });
    }

    Ok(shop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::penalty::Penalty;
    use crate::{
        input_treat::loader::load_csv, linear::multiple_linear::MultipleLinearRegression, model::{evaluate::{EvaluationReport, evaluate}, model::Model}, pipelines::block::{
            BlockKind, DATASET, MODEL, REPORT, X, X_TEST, X_TRAIN, Y, Y_TEST, Y_TRAIN,
        }, preprocessing::scaler::StandardScaler, utils::split::train_test_split,
    };

    // Écrit un CSV y = 3x + 2 sur 20 points dans le dossier temporaire.
    // Un nom de fichier par test : les tests tournent en parallèle.
    fn write_csv(name: &str) -> String {
        let mut content = String::from("x,y\n");
        for i in 0..20 {
            let x = i as f32;
            content.push_str(&format!("{},{}\n", x, 3.0 * x + 2.0));
        }
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, content).unwrap();
        path.to_string_lossy().to_string()
    }

    fn multiple_regression() -> BlockKind {
        BlockKind::MultipleLinearRegression {
            lr: 0.05,
            epochs: 5_000,
            tol: None,
            penalty: Penalty::None
        }
    }

    // Le pipeline complet : chargement, cible, scaler, split, régression, évaluation.
    // Renvoie le pipeline, l'identifiant de la régression et celui d'Evaluate.
    fn build(path: String, regression: BlockKind) -> (Pipeline, NodeId, NodeId) {
        let mut p = Pipeline::new();
        let load = p.add_blocks(BlockKind::LoadCsv { path });
        let split = p.add_blocks(BlockKind::SplitTarget {
            target: "y".to_string(),
        });
        let tts = p.add_blocks(BlockKind::TrainTestSplit {
            test_size: 0.2,
            seed: Some(42),
        });
        let scaler = p.add_blocks(BlockKind::StandardScale);
        let reg = p.add_blocks(regression);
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

        (p, reg, eval)
    }

    fn r2_of(shop: &HashMap<(NodeId, String), Value>, eval: NodeId) -> f32 {
        let report = shop.get(&(eval, REPORT.to_string()))
            .expect("rapport absent du magasin")
            .as_report()
            .unwrap();

        let EvaluationReport::Regression { r2, .. } = report else {
            panic!("rapport de regression attendu")
        };

        *r2
            
    }

    // ---------- exécution complète ----------

    #[test]
    fn execute_full_pipeline_with_simple_regression() {
        let path = write_csv("forge_exec_simple.csv");
        let (p, _, eval) = build(path, BlockKind::SimpleLinearRegression);

        let shop = execute(&p).unwrap();

        let r2 = r2_of(&shop, eval);
        assert!(r2 > 0.999, "R2 = {r2}");
    }

    #[test]
    fn execute_full_pipeline_with_multiple_regression() {
        let path = write_csv("forge_exec_multiple.csv");
        let (p, _, eval) = build(path, multiple_regression());

        let shop = execute(&p).unwrap();

        let r2 = r2_of(&shop, eval);
        assert!(r2 > 0.999, "R2 = {r2}");
    }

    #[test]
    fn execute_gives_same_r2_as_calling_functions_by_hand() {
        let path = write_csv("forge_exec_by_hand.csv");

        // à la main, comme dans le main
        let dataset = load_csv(&path).unwrap();
        let (x, y) = dataset.split_target("y").unwrap();
        let mut scaler = StandardScaler::new();
        scaler.fit(&x).unwrap();
        let x = scaler.transform(&x).unwrap();
        let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.2, Some(42)).unwrap();
        let mut model = MultipleLinearRegression::new(0.05, 5_000);
        model.fit(&x_train, &y_train).unwrap();
        let by_hand = evaluate(&model, &x_test, &y_test).unwrap();
        let EvaluationReport::Regression { r2, .. } = by_hand else {
            panic!("rapport de régression attendu")
        };
        // avec le pipeline
        let (p, _, eval) = build(path, multiple_regression());
        let shop = execute(&p).unwrap();
        let by_pipeline = r2_of(&shop, eval);

        assert!(
            (r2 - by_pipeline).abs() < 1e-6,
            "à la main : {r2}, pipeline : {by_pipeline}"
        );
    }

    #[test]
    fn shop_contains_every_output_of_every_block() {
        let path = write_csv("forge_exec_shop.csv");
        let (p, _, _) = build(path, BlockKind::SimpleLinearRegression);

        let shop = execute(&p).unwrap();

        for node in p.nodes() {
            for port in node.kind.outputs() {
                let key = (node.id, port.name.to_string());
                let value = shop.get(&key).unwrap_or_else(|| {
                    panic!("sortie manquante : bloc {}, port {}", node.id, port.name)
                });
                assert_eq!(value.value_type(), port.value_type);
            }
        }
    }

    #[test]
    fn one_output_can_feed_two_blocks() {
        let path = write_csv("forge_exec_fanout.csv");
        let mut p = Pipeline::new();
        let load = p.add_blocks(BlockKind::LoadCsv { path });
        let split = p.add_blocks(BlockKind::SplitTarget {
            target: "y".to_string(),
        });
        let simple = p.add_blocks(BlockKind::SimpleLinearRegression);
        // données non normalisées : il faut un learning rate plus petit
        let multiple = p.add_blocks(BlockKind::MultipleLinearRegression {
            lr: 0.001,
            epochs: 1_000,
            tol: None,
            penalty: Penalty::None
        });

        p.connect(load, DATASET, split, DATASET).unwrap();
        // les mêmes x et y alimentent les deux régressions
        p.connect(split, X, simple, X).unwrap();
        p.connect(split, Y, simple, Y).unwrap();
        p.connect(split, X, multiple, X).unwrap();
        p.connect(split, Y, multiple, Y).unwrap();

        let shop = execute(&p).unwrap();

        assert!(shop.contains_key(&(simple, MODEL.to_string())));
        assert!(shop.contains_key(&(multiple, MODEL.to_string())));
    }

    // ---------- événements ----------

    #[test]
    fn events_follow_execution_order() {
        let path = write_csv("forge_exec_events_order.csv");
        let mut p = Pipeline::new();
        let load = p.add_blocks(BlockKind::LoadCsv { path });
        let split = p.add_blocks(BlockKind::SplitTarget {
            target: "y".to_string(),
        });
        p.connect(load, DATASET, split, DATASET).unwrap();

        let mut events: Vec<(&'static str, NodeId)> = Vec::new();
        execute_with_events(&p, &mut |event| {
            match event {
                ExecEvent::BlockStarted { node } => events.push(("started", node)),
                ExecEvent::Epoch { node, .. } => events.push(("epoch", node)),
                ExecEvent::Progress { node, .. } => events.push(("progress", node)),
                ExecEvent::BlockFinished { node } => events.push(("finished", node)),
            }
            Control::Continue
        })
        .unwrap();

        assert_eq!(
            events,
            vec![
                ("started", load),
                ("finished", load),
                ("started", split),
                ("finished", split),
            ]
        );
    }

    #[test]
    fn every_epoch_is_reported_with_its_block() {
        let path = write_csv("forge_exec_events_epochs.csv");
        let (p, reg, _) = build(
            path,
            BlockKind::MultipleLinearRegression {
                lr: 0.05,
                epochs: 50,
                tol: None,
                penalty: Penalty::None
            },
        );

        let mut epoch_nodes: Vec<NodeId> = Vec::new();
        execute_with_events(&p, &mut |event| {
            if let ExecEvent::Epoch { node, .. } = event {
                epoch_nodes.push(node);
            }
            Control::Continue
        })
        .unwrap();

        assert_eq!(epoch_nodes.len(), 50);
        assert!(epoch_nodes.iter().all(|&n| n == reg));
    }

    #[test]
    fn losses_can_be_collected_from_events() {
        let path = write_csv("forge_exec_events_losses.csv");
        let (p, _, _) = build(path, multiple_regression());

        let mut losses: Vec<f32> = Vec::new();
        execute_with_events(&p, &mut |event| {
            if let ExecEvent::Epoch { info, .. } = event {
                losses.push(info.loss);
            }
            Control::Continue
        })
        .unwrap();

        // la loss diminue au fil de l'entraînement
        assert!(!losses.is_empty());
        assert!(losses.last().unwrap() < losses.first().unwrap());
    }

    #[test]
    fn stop_on_epoch_stops_training_but_finishes_the_pipeline() {
        let path = write_csv("forge_exec_events_stop_epoch.csv");
        let (p, _, eval) = build(path, multiple_regression());

        let mut epochs = 0;
        let shop = execute_with_events(&p, &mut |event| {
            if let ExecEvent::Epoch { .. } = event {
                epochs += 1;
                return Control::Stop;
            }
            Control::Continue
        })
        .unwrap();

        // une seule epoch, puis l'évaluation a quand même eu lieu
        assert_eq!(epochs, 1);
        assert!(shop.contains_key(&(eval, REPORT.to_string())));
    }

    #[test]
    fn stop_on_block_started_cancels_execution() {
        let path = write_csv("forge_exec_events_cancel.csv");
        let (p, _, eval) = build(path, BlockKind::SimpleLinearRegression);

        let result = execute_with_events(&p, &mut |event| match event {
            ExecEvent::BlockStarted { node } if node == eval => Control::Stop,
            _ => Control::Continue,
        });

        assert!(matches!(result, Err(ForgeError::Cancelled { .. })));
    }

    // ---------- erreurs ----------

    #[test]
    fn execute_empty_pipeline_returns_error() {
        let p = Pipeline::new();

        let result = execute(&p);

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn execute_validates_before_running() {
        // SplitTarget sans entrée : refusé avant toute exécution
        let mut p = Pipeline::new();
        p.add_blocks(BlockKind::SplitTarget {
            target: "y".to_string(),
        });

        let result = execute(&p);

        assert!(matches!(result, Err(ForgeError::MissingInput { .. })));
    }

    #[test]
    fn execute_propagates_block_error_missing_file() {
        let mut p = Pipeline::new();
        p.add_blocks(BlockKind::LoadCsv {
            path: "ce/fichier/n_existe/pas.csv".to_string(),
        });

        let result = execute(&p);

        assert!(matches!(result, Err(ForgeError::Io(_))));
    }

    #[test]
    fn execute_propagates_block_error_unknown_target() {
        let path = write_csv("forge_exec_bad_target.csv");
        let mut p = Pipeline::new();
        let load = p.add_blocks(BlockKind::LoadCsv { path });
        let split = p.add_blocks(BlockKind::SplitTarget {
            target: "prix".to_string(),
        });
        p.connect(load, DATASET, split, DATASET).unwrap();

        let result = execute(&p);

        assert!(matches!(result, Err(ForgeError::UnknowColumn { .. })));
    }

    // ---------- progression (GridSearch) ----------

    fn grid_search() -> BlockKind {
        use crate::model_selection::{kfold::SplitKind, search_space::SearchSpace};
        BlockKind::GridSearch {
            fold_prep: vec![],
            space: SearchSpace::MultipleLinearRegression {
                lr: vec![0.01, 0.05],
                epochs: vec![50],
                alpha: vec![0.0],
                l1_ratio: None,
                tol: None,
            },
            split: SplitKind::Auto,
            n_splits: 3,
            scoring: None,
            seed: 1,
        }
    }

    #[test]
    fn progress_events_carry_the_grid_search_node() {
        let path = write_csv("forge_exec_events_progress.csv");
        let (p, gs, _) = build(path, grid_search());

        let mut progress: Vec<(NodeId, usize, usize)> = Vec::new();
        execute_with_events(&p, &mut |event| {
            if let ExecEvent::Progress { node, done, total } = event {
                progress.push((node, done, total));
            }
            Control::Continue
        })
        .unwrap();

        let expected: Vec<(NodeId, usize, usize)> = (0..=6).map(|d| (gs, d, 6)).collect();
        assert_eq!(progress, expected);
    }

    #[test]
    fn stop_on_progress_stops_the_search_but_finishes_the_pipeline() {
        let path = write_csv("forge_exec_events_progress_stop.csv");
        let (p, gs, eval) = build(path, grid_search());

        // 2 candidats x 3 plis : arrêt avant le 1er pli du 2e candidat
        let shop = execute_with_events(&p, &mut |event| match event {
            ExecEvent::Progress { done: 3, .. } => Control::Stop,
            _ => Control::Continue,
        })
        .unwrap();

        let report = shop.get(&(gs, crate::pipelines::block::SEARCH.to_string())).unwrap().as_search().unwrap();
        assert!(report.stopped_early);
        assert_eq!(report.candidates.len(), 1);
        assert!(shop.contains_key(&(eval, REPORT.to_string())));
    }

    #[test]
    fn stop_on_first_progress_cancels_with_an_error() {
        let path = write_csv("forge_exec_events_progress_cancel.csv");
        let (p, _, _) = build(path, grid_search());

        let result = execute_with_events(&p, &mut |event| match event {
            ExecEvent::Progress { .. } => Control::Stop,
            _ => Control::Continue,
        });

        assert!(matches!(result, Err(ForgeError::Cancelled { context: "GridSearch::fit" })));
    }

    #[test]
    fn stop_on_an_epoch_of_the_refit_keeps_the_whole_search_and_finishes_the_pipeline() {
        let path = write_csv("forge_exec_events_refit_stop.csv");
        let (p, gs, eval) = build(path, grid_search());

        // arrêt à la 5e passe du ré-entraînement (50 prévues)
        let mut epochs = 0;
        let shop = execute_with_events(&p, &mut |event| match event {
            ExecEvent::Epoch { node, .. } => {
                assert_eq!(node, gs);
                epochs += 1;
                if epochs == 5 { Control::Stop } else { Control::Continue }
            }
            _ => Control::Continue,
        })
        .unwrap();

        assert_eq!(epochs, 5);
        let report = shop.get(&(gs, crate::pipelines::block::SEARCH.to_string())).unwrap().as_search().unwrap();
        assert!(!report.stopped_early);
        assert_eq!(report.candidates.len(), 2);
        assert!(shop.contains_key(&(eval, REPORT.to_string())));
    }
}
