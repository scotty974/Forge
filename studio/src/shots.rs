//! Captures d'écran scriptées, pour vérifier l'interface sans la piloter à la main.
//! Uniquement en build debug : `FORGE_SHOTS=<dossier> cargo run`.
//! `FORGE_SHOTS_CSV=<fichier>`, `FORGE_SHOTS_TARGET=<colonne>` et `FORGE_SHOTS_MODEL=<bloc>` :
//! parcours guidé, résultats, prédiction et explication sur ce fichier, avec ce modèle.
//! Avec `FORGE_SHOTS_FOLDS=1`, une recherche des réglages de ce modèle et une validation croisée.
//! `FORGE_SHOTS_FROM=20` : seulement « Optimiser les paramètres » et « Validation croisée ».
//! `FORGE_SHOTS_SIZE=800x700` : une fenêtre de cette taille au lieu de 1440 × 900.
//! `FORGE_SHOTS_PAGES=4` : 4 pages de résultats de plus avant le bas de la page (au plus 8).
//! `FORGE_SHOTS_GROUPS=1` (avec `FORGE_SHOTS_CSV`) : « Chercher des groupes », `FORGE_SHOTS_TARGET`
//! servant d'étiquette, puis les réglages des k-moyennes, l'exécution, les résultats et le choix
//! d'une pénalité. `FORGE_SHOTS_PENALTY=l1|l2|elastic_net` : le modèle choisi est pénalisé.

use std::path::PathBuf;
use std::time::Duration;

use iced::{Point, Task, window};
use ml::pipelines::block::{X, X_TRAIN, Y, Y_TRAIN};

use crate::graph::{BlockType, PenaltyChoice, Params, Preset, ScoreChoice, SearchModel};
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

/// Taille de la fenêtre : 1440 × 900, ou `FORGE_SHOTS_SIZE=800x700` pendant des captures
/// (pour voir une fenêtre étroite).
pub fn window_size() -> iced::Size {
    let asked = std::env::var("FORGE_SHOTS_SIZE").ok().filter(|_| cfg!(debug_assertions) && dir().is_some());
    let parsed = asked.as_deref().and_then(|s| s.split_once('x')).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
    parsed.map_or(iced::Size::new(1440.0, 900.0), |(w, h)| iced::Size::new(w, h))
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
        if let Some(csv) = std::env::var_os("FORGE_SHOTS_CSV") {
            if std::env::var_os("FORGE_SHOTS_GROUPS").is_some() {
                return self.shot_groups(i, csv.into());
            }
            return self.shot_file(i, csv.into());
        }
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
        self.play(i, messages, name, wait)
    }

    /// Envoie les messages, attend, photographie si l'étape a un nom, et passe à la suivante.
    fn play(&mut self, i: usize, messages: Vec<Message>, name: Option<&'static str>, wait: u64) -> Task<Message> {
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

/// Noms des pages de résultats en plus (voir `FORGE_SHOTS_PAGES`).
const PAGES: [&str; 8] = ["6a1_page", "6a2_page", "6a3_page", "6a4_page", "6a5_page", "6a6_page", "6a7_page", "6a8_page"];

impl App {
    /// Un fichier, une colonne et un modèle au choix.
    fn shot_file(&mut self, i: usize, csv: PathBuf) -> Task<Message> {
        if i > 2 && self.is_running() {
            return Task::perform(async { std::thread::sleep(Duration::from_millis(50)) }, move |_| Message::Shot(Shot::Step(i)));
        }
        let var = |name: &str| std::env::var(name).unwrap_or_default();
        let model = self.graph.first(BlockType::is_model);
        let scroll = |y: f32| {
            iced::widget::operation::scroll_to(crate::views::PAGE, iced::widget::scrollable::AbsoluteOffset { x: None, y: Some(y) })
        };
        let pages = var("FORGE_SHOTS_PAGES").parse().unwrap_or(0_usize).min(PAGES.len());
        let first_error = self.eval_out().and_then(|e| e.rows_to_show(true, 1).first().copied()).unwrap_or(0);
        let mut offset = None;
        let (messages, name, wait): (Vec<Message>, Option<&'static str>, u64) = match i {
            0 => {
                self.graph = Default::default();
                (vec![Message::FileDropped(csv), Message::SetTarget(var("FORGE_SHOTS_TARGET"))], Some("1_guide"), 1500)
            }
            1 => (vec![Message::BuildGuide(false)], None, 300),
            2 => {
                let kind = BlockType::ALL.into_iter().find(|k| k.key() == var("FORGE_SHOTS_MODEL"));
                if let (Some(kind), Some(n)) = (kind, model.and_then(|m| self.graph.node_mut(m))) {
                    (n.kind, n.params) = (kind, if n.kind == kind { n.params.clone() } else { Params::for_kind(kind) });
                    let penalty = PenaltyChoice::ALL.into_iter().find(|p| format!("{:?}", p).to_lowercase() == var("FORGE_SHOTS_PENALTY").replace('_', ""));
                    if let Some(penalty) = penalty.filter(|_| kind.has_penalty()) {
                        (n.params.penalty, n.params.alpha, n.params.l1_ratio) = (penalty, 0.01, 0.5);
                    }
                    let search = SearchModel::ALL.into_iter().find(|s| s.kind() == kind);
                    if let Some(search) = search.filter(|_| !var("FORGE_SHOTS_FOLDS").is_empty()) {
                        n.kind = BlockType::GridSearch;
                        n.params = Params { scoring: ScoreChoice::F1, ..Params::default() }.with_preset(search, Preset::Quick);
                        let cv = self.graph.add(BlockType::CrossValidate, Point::new(900.0, 80.0));
                        if let Some(n) = self.graph.node_mut(cv) {
                            n.params.search_model = search;
                        }
                        if let Some(split) = self.graph.first(|k| k == BlockType::TrainTestSplit) {
                            for (from, to) in [(X_TRAIN, X), (Y_TRAIN, Y)] {
                                let _ = self.graph.connect(split, from, cv, to);
                            }
                        }
                    }
                }
                (vec![Message::Select(None), Message::Launch], None, 100)
            }
            3 => (vec![Message::Select(model)], Some("2_bloc"), 700),
            4 => (vec![Message::Nav(Page::Resultats), Message::Predict], Some("3_resultats"), 700),
            // la page s'allonge d'abord : défiler avant s'arrêterait à l'ancienne fin
            5 => (vec![Message::ExplainRow(first_error), Message::ToggleDetails], None, 300),
            6 | 8 | 10 => {
                offset = Some(620.0 * (i / 2 - 2) as f32);
                (vec![], None, 300)
            }
            7 => (vec![], Some("4_resultats_suite"), 300),
            9 => (vec![], Some("5_resultats_suite"), 300),
            11 => (vec![], Some("6_resultats_suite"), 300),
            // `FORGE_SHOTS_PAGES` pages de plus : une fenêtre étroite allonge beaucoup la page
            i if i < 12 + 2 * pages => match (i - 12) % 2 {
                0 => {
                    offset = Some(620.0 * (3 + (i - 12) / 2) as f32);
                    (vec![], None, 300)
                }
                _ => (vec![], Some(PAGES[(i - 12) / 2]), 300),
            },
            // le bas de la page (matrice, tableau par réponse), quelle que soit sa longueur
            i if i == 12 + 2 * pages => {
                offset = Some(f32::MAX);
                (vec![], None, 300)
            }
            i if i == 13 + 2 * pages => (vec![], Some("6z_resultats_fin"), 300),
            i if i == 14 + 2 * pages => (vec![Message::Nav(Page::Donnees)], Some("7_donnees"), 700),
            i if i == 15 + 2 * pages => (vec![Message::Nav(Page::Essais)], Some("8_essais"), 700),
            _ => return iced::exit(),
        };
        let play = self.play(i, messages, name, wait);
        match offset {
            Some(y) => Task::batch([scroll(y), play]),
            None => play,
        }
    }
}

impl App {
    /// « Chercher des groupes » sur un fichier : guide, réglages, exécution en pause, résultats,
    /// autres axes du nuage, puis le choix d'une pénalité dans une régression ajoutée.
    fn shot_groups(&mut self, i: usize, csv: PathBuf) -> Task<Message> {
        if i == 6 && self.is_running() {
            return Task::perform(async { std::thread::sleep(Duration::from_millis(50)) }, move |_| Message::Shot(Shot::Step(i)));
        }
        let var = |name: &str| std::env::var(name).unwrap_or_default();
        let kmeans = self.graph.first(|k| k == BlockType::KMeans);
        let scroll = |y: f32| {
            iced::widget::operation::scroll_to(crate::views::PAGE, iced::widget::scrollable::AbsoluteOffset { x: None, y: Some(y) })
        };
        let mut offset = None;
        let second = self.clusters_out().and_then(|(_, c)| c.features.get(2).cloned()).unwrap_or_default();
        let (messages, name, wait): (Vec<Message>, Option<&'static str>, u64) = match i {
            0 => {
                self.graph = Default::default();
                (vec![Message::FileDropped(csv), Message::SetTarget(var("FORGE_SHOTS_TARGET"))], Some("g1_guide"), 1500)
            }
            1 => (vec![Message::BuildGroups(false)], None, 300),
            2 => (vec![Message::Select(kmeans)], Some("g2_reglages"), 700),
            3 => (vec![Message::Select(None), Message::Launch], None, 60),
            4 => (vec![Message::TogglePause, Message::Select(kmeans)], Some("g3_execution"), 300),
            5 => (vec![Message::TogglePause], None, 0),
            6 => (vec![Message::Nav(Page::Resultats)], Some("g4_resultats"), 900),
            7 => {
                offset = Some(620.0);
                (vec![], None, 300)
            }
            8 => (vec![], Some("g5_resultats_suite"), 300),
            9 => {
                offset = Some(f32::MAX);
                (vec![], None, 300)
            }
            10 => (vec![], Some("g6_resultats_fin"), 300),
            11 => {
                offset = Some(0.0);
                (vec![Message::ClusterAxisX(second)], None, 300)
            }
            12 => (vec![], Some("g7_autres_axes"), 300),
            13 => {
                let reg = self.graph.add(BlockType::LogisticRegression, Point::new(700.0, 420.0));
                (
                    vec![
                        Message::Nav(Page::Editeur),
                        Message::Select(Some(reg)),
                        Message::DraftPenalty(PenaltyChoice::ElasticNet),
                        Message::DraftAlpha("0,05".into()),
                        Message::DraftL1Ratio("0,3".into()),
                    ],
                    Some("g8_penalite"),
                    700,
                )
            }
            14 => (vec![Message::DraftAlpha("0".into()), Message::ApplyDraft], Some("g9_penalite_refusee"), 500),
            _ => return iced::exit(),
        };
        let play = self.play(i, messages, name, wait);
        match offset {
            Some(y) => Task::batch([scroll(y), play]),
            None => play,
        }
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
