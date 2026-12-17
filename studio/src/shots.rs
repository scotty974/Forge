//! Captures d'écran scriptées, pour vérifier l'interface sans la piloter à la main.
//! Uniquement en build debug : `FORGE_SHOTS=<dossier> cargo run`.
//! `FORGE_SHOTS_FROM=20` : seulement « Optimiser les paramètres » et « Validation croisée ».

use std::path::PathBuf;
use std::time::Duration;

use iced::{Point, Task, window};
use ml::pipelines::block::{X, X_TRAIN, Y, Y_TRAIN};

use crate::graph::{BlockType, Params};
use crate::{App, Message, Page};

#[derive(Debug, Clone)]
pub enum Shot {
    Step(usize),
    Taken(usize, &'static str, ScreenshotData),
}

#[derive(Clone)]
pub struct ScreenshotData(pub window::Screenshot);

impl std::fmt::Debug for ScreenshotData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Screenshot")
    }
}

pub fn dir() -> Option<PathBuf> {
    std::env::var_os("FORGE_SHOTS").map(PathBuf::from)
}

impl App {
    pub fn shot(&mut self, shot: Shot) -> Task<Message> {
        match shot {
            Shot::Step(i) => self.shot_step(i),
            Shot::Taken(i, name, data) => {
                if let Some(d) = dir() {
                    let _ = std::fs::create_dir_all(&d);
                    let _ = write_bmp(&d.join(format!("{name}.bmp")), &data.0);
                }
                Task::done(Message::Shot(Shot::Step(i + 1)))
            }
        }
    }

    fn shot_step(&mut self, i: usize) -> Task<Message> {
        let id = |k: BlockType| self.graph.first(|b| b == k);
        let (reg, eval, norm) = (id(BlockType::MultipleRegression), id(BlockType::Evaluate), id(BlockType::Normalisation));
        let load = id(BlockType::LoadCsv);
        let csv = self.load_node().map(|n| n.params.path.clone()).unwrap_or_default();
        // premier run sans arrêt anticipé, pour avoir le temps de photographier l'entraînement
        if i == 1 {
            if let Some(n) = reg.and_then(|r| self.graph.node_mut(r)) {
                n.params.early_stop = false;
            }
        }
        if i == FOLDS {
            self.demo_with_folds();
        }
        if !self.folds_ready(i) {
            return Task::perform(async { std::thread::sleep(Duration::from_millis(50)) }, move |_| Message::Shot(Shot::Step(i)));
        }
        let id = |k: BlockType| self.graph.first(|b| b == k);
        let (search, cv) = (id(BlockType::GridSearch), id(BlockType::CrossValidate));
        let (messages, name, wait): (Vec<Message>, Option<&'static str>, u64) = match i {
            0 => (vec![], Some("1_editeur"), 1500),
            1 => (vec![Message::Launch], None, 300),
            2 => (vec![Message::TogglePause], Some("2_execution"), 200),
            3 => (vec![Message::TogglePause], Some("3_execute"), 6000),
            4 => (vec![Message::Select(eval)], Some("4_resultats"), 500),
            5 => (vec![Message::Select(reg)], Some("5_reglages"), 500),
            6 => (
                vec![Message::Select(None), Message::LibraryQuery("rég".into()), Message::LibraryPress(BlockType::MultipleRegression)],
                Some("6_apercu"),
                500,
            ),
            7 => (
                vec![
                    Message::Escape,
                    Message::LibraryQuery(String::new()),
                    Message::WireStart(norm.unwrap_or(0), X),
                    Message::WireHover(eval.map(|e| (e, X))),
                ],
                Some("7_lien"),
                500,
            ),
            8 => (vec![Message::Escape, Message::Nav(Page::Resultats), Message::Predict], Some("8_executions"), 700),
            9 => (vec![Message::Nav(Page::Donnees)], Some("9_donnees"), 700),
            10 => (
                vec![Message::Nav(Page::Editeur), Message::Select(None), Message::FileDropped(std::path::PathBuf::from(&csv)), Message::Select(load)],
                Some("10_charger_csv"),
                700,
            ),
            11 => (vec![Message::FileHovered(true)], Some("11_depot"), 500),
            // sélecteur Windows : chronométré de l'extérieur, puis on quitte
            12 => (vec![Message::FileHovered(false), Message::ChooseFile(load.unwrap_or(0))], None, 8000),
            FOLDS => (vec![Message::Select(search)], Some("20_recherche_reglages"), 1500),
            21 => (vec![Message::Select(cv)], Some("21_validation_reglages"), 500),
            // le moteur fait la recherche, puis la validation : en pause le temps de chaque capture
            22 => (vec![Message::Select(None), Message::Launch], None, 0),
            23 => (vec![Message::TogglePause], Some("23_recherche_execution"), 300),
            24 => (vec![Message::TogglePause], None, 0),
            25 => (vec![Message::TogglePause], Some("25_validation_execution"), 300),
            26 => (vec![Message::TogglePause], None, 0),
            27 => (vec![Message::Select(search)], Some("27_recherche_bilan"), 500),
            28 => (vec![Message::Select(cv)], Some("28_validation_bilan"), 500),
            29 => (vec![Message::Nav(Page::Resultats)], Some("29_resultats"), 700),
            _ => return iced::exit(),
        };
        if i == 12 {
            // repère pour le chronométrage externe du sélecteur
            println!("CHOOSE {}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis()));
        }
        let mut tasks: Vec<Task<Message>> = messages.into_iter().map(|m| self.update(m)).collect();
        let sleep = Task::perform(async move { std::thread::sleep(Duration::from_millis(wait)) }, |_| ());
        tasks.push(match name {
            Some(name) => sleep
                .then(|_| window::latest())
                .then(|id| id.map_or_else(Task::none, window::screenshot))
                .map(move |s| Message::Shot(Shot::Taken(i, name, ScreenshotData(s)))),
            None => sleep.map(move |_| Message::Shot(Shot::Step(i + 1))),
        });
        Task::batch(tasks)
    }
}

/// Première étape du scénario « Optimiser les paramètres » et « Validation croisée ».
const FOLDS: usize = 20;

impl App {
    /// L'exécution en est au point que l'étape `i` photographie (ou elle est finie).
    fn folds_ready(&self, i: usize) -> bool {
        let done = |k| self.graph.first(|b| b == k).and_then(|id| self.search_progress.get(&id)).map(|p| p.0);
        !self.is_running()
            || match i {
                23 => done(BlockType::GridSearch).is_some_and(|d| d >= 5),
                25 => done(BlockType::CrossValidate).is_some(),
                27 => false,
                _ => true,
            }
    }

    /// La démo, avec une recherche à la place du modèle et une validation croisée
    /// sur les mêmes lignes d'apprentissage.
    fn demo_with_folds(&mut self) {
        let Some(split) = self.graph.first(|k| k == BlockType::TrainTestSplit) else { return };
        if let Some(n) = self.graph.first(|k| k == BlockType::MultipleRegression).and_then(|r| self.graph.node_mut(r)) {
            n.kind = BlockType::GridSearch;
            n.params = Params::for_kind(BlockType::GridSearch);
            // assez long pour photographier la recherche en cours
            n.params.grid_epochs = vec![5_000];
        }
        let cv = self.graph.add(BlockType::CrossValidate, Point::new(900.0, 80.0));
        if let Some(n) = self.graph.node_mut(cv) {
            n.params.epochs = 20_000;
        }
        for (from, to) in [(X_TRAIN, X), (Y_TRAIN, Y)] {
            let _ = self.graph.connect(split, from, cv, to);
        }
    }
}

/// BMP 32 bits, lignes de haut en bas.
fn write_bmp(path: &std::path::Path, s: &window::Screenshot) -> std::io::Result<()> {
    let (w, h) = (s.size.width, s.size.height);
    let data_len = w * h * 4;
    let mut out = Vec::with_capacity(54 + data_len as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(54 + data_len).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(-(h as i32)).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&[0; 24]);
    for px in s.rgba.chunks_exact(4) {
        out.extend_from_slice(&[px[2], px[1], px[0], 255]);
    }
    std::fs::write(path, out)
}
