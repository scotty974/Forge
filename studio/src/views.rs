//! Toutes les vues : barre du haut, éditeur (bibliothèque, plan de travail,
//! inspecteur), pages Résultats et Données, barre d'état.
//!
//! Pour des personnes du métier : les termes d'usage (epochs, loss, learning rate,
//! alpha, test size), les mesures d'abord, les phrases en complément.

use iced::alignment::{Horizontal, Vertical};
use iced::widget::{
    Id, Space, button, canvas, checkbox, column, container, mouse_area, pick_list, row, scrollable, slider, stack,
    text, text_input, toggler,
};
use iced::{Alignment, Color, Fill, FillPortion, Length, Padding, mouse};

use ml::model::explain::Explanation;

use crate::charts::{ConfusionChart, Icon, KCurveChart, KnnPlaneChart, Logo, LossChart, Minimap, Play, RocChart, ScatterChart, TreeBox, TreeChart, tree_height};
use crate::runner::{KCurve, TreePath};
use ml::tree::decision_tree::DecisionTree;
use crate::editor::Editor;
use crate::graph::{BlockType, Category, Node, Params, Preset, ScoreChoice, ScoreOption, SearchModel, SplitChoice, SplitOption};
use crate::runner::{EvalOut, Metrics, ModelOut, NodeOutput, SearchOut, ValidationOut, Voter, Why, score_pm, score_text, scoring_label, split_text};
use crate::style::{self, BOLD};
use crate::{App, Draft, El, LRS, Message, NodeRun, Page, SEARCH_ID, fmt, lr_index};

// ---------- petites briques ----------

fn hline<'a>() -> El<'a> {
    container(Space::new()).width(Fill).height(1).style(style::fill(style::LINE)).into()
}

fn vline<'a>() -> El<'a> {
    container(Space::new()).width(1).height(Fill).style(style::fill(style::LINE)).into()
}

fn fill_x() -> Space {
    Space::new().width(Fill)
}

fn gap(h: f32) -> Space {
    Space::new().height(h)
}

fn muted<'a>(s: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(s).size(14).color(style::MUTED)
}

/// Titre de page (Titre 28 de la charte).
fn h1<'a>(s: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(s).size(28).font(BOLD)
}

/// Titre de carte ou de section.
fn section<'a>(s: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(s).size(16).font(BOLD)
}

fn field<'a>(s: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(s).size(14).font(BOLD)
}

/// Petit surtitre cuivre (« Modèle », « Nouveau projet »).
fn kicker<'a>(s: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(s).size(12).color(style::COPPER)
}

fn dot<'a>(color: Color, size: f32) -> El<'a> {
    container(Space::new().width(size).height(size)).style(style::rounded_fill(color, size / 2.0)).into()
}

/// Une valeur affichée (réglage, mesure).
fn val<'a>(s: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(s).size(13)
}

/// Une ligne « libellé ……… valeur », avec un filet dessous.
fn kv<'a>(label: impl text::IntoFragment<'a>, value: impl Into<El<'a>>) -> El<'a> {
    column![
        row![text(label).size(14).color(style::MUTED), fill_x(), value.into()].align_y(Alignment::Center).padding([10, 0]),
        hline(),
    ]
    .into()
}

/// « surface_m2 » → « Surface m2 »
pub fn pretty(name: &str) -> String {
    let s = name.replace('_', " ");
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => s,
    }
}

/// « prix_k_euros » → « prix k euros », pour l'insérer dans une phrase.
fn in_sentence(name: &str) -> String {
    name.replace('_', " ")
}

fn cell(v: f32) -> String {
    if !v.is_finite() {
        return "—".into();
    }
    if v.fract() == 0.0 && v.abs() < 1e7 {
        format!("{v:.0}")
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').replace('.', ",")
    }
}

/// Arrondi « rond » vers le haut : 1, 2 ou 5 × 10^k.
fn nice_ceil(v: f32) -> usize {
    let v = v.max(10.0);
    let mag = 10f32.powf(v.log10().floor());
    [1.0, 2.0, 5.0, 10.0].into_iter().map(|m| m * mag).find(|s| *s >= v).unwrap_or(10.0 * mag) as usize
}

fn pct(x: f32) -> String {
    format!("{} %", fmt::num(x * 100.0, 1))
}

/// Petite carte chiffrée sur fond doux (inspecteur).
fn mini_card<'a>(label: impl ToString, value: String) -> El<'a> {
    container(column![text(label.to_string()).size(12).color(style::MUTED), text(value).size(20).font(BOLD)].spacing(2))
        .padding([10, 12])
        .width(Fill)
        .style(style::soft_card)
        .into()
}

/// Carte chiffrée des pages (« Passes 560 sur 100 000 maximum »).
fn stat_card<'a>(label: impl ToString, value: String, sub: String) -> El<'a> {
    container(
        column![
            text(label.to_string()).size(13).color(style::MUTED),
            text(value).size(26).font(BOLD),
            text(sub).size(12).color(style::MUTED),
        ]
        .spacing(2),
    )
    .padding([16, 20])
    .width(Fill)
    .style(style::soft_card)
    .into()
}

fn card<'a>(content: impl Into<El<'a>>) -> container::Container<'a, Message> {
    container(content).padding(24).width(Fill).style(style::card)
}

#[derive(Clone, Copy)]
enum Pill {
    /// Cuivre : l'action principale de l'écran.
    Primary,
    /// Encre : action forte secondaire.
    Dark,
    /// Blanc à filet : tout le reste.
    Outline,
}

fn pill_style(kind: Pill) -> (Color, fn(&iced::Theme, button::Status) -> button::Style) {
    match kind {
        Pill::Primary => (style::ON_ACCENT, style::btn_primary),
        Pill::Dark => (style::ON_ACCENT, style::btn_dark),
        Pill::Outline => (style::INK, style::btn_outline),
    }
}

/// Bouton en pilule, de la largeur de son contenu.
fn pill<'a>(label: &'a str, kind: Pill) -> button::Button<'a, Message> {
    let (fg, st) = pill_style(kind);
    button(text(label).size(14).font(BOLD).color(fg)).padding([9, 20]).style(st)
}

/// Bouton en pilule qui occupe toute la largeur (panneaux).
fn pill_wide<'a>(label: &'a str, kind: Pill) -> button::Button<'a, Message> {
    let (fg, st) = pill_style(kind);
    button(container(text(label).size(14).font(BOLD).color(fg)).center_x(Fill)).width(Fill).padding([10, 12]).style(st)
}

fn placeholder<'a>(title: &'a str, body: &'a str, action: Option<(&'a str, Message)>) -> El<'a> {
    let mut col = column![text(title).size(22).font(BOLD), muted(body).size(15)].spacing(8).align_x(Alignment::Center);
    if let Some((label, msg)) = action {
        col = col.push(gap(12.0)).push(pill(label, Pill::Primary).on_press(msg));
    }
    container(col).center(Fill).into()
}

// ---------- vue principale ----------

pub fn view(app: &App) -> El<'_> {
    let body: El = match app.page {
        Page::Editeur => editor_page(app),
        Page::Resultats => results_page(app),
        Page::Donnees => data_page(app),
        Page::Essais => runs_page(app),
    };
    let main = column![
        container(header(app)).style(style::panel),
        hline(),
        row![container(rail(app)).height(Fill).style(style::panel), vline(), container(body).width(Fill).height(Fill)].height(Fill),
        hline(),
        container(status_bar(app)).style(style::panel),
    ];
    let main: El = if app.drop_hover {
        stack![
            main,
            container(
                container(
                    column![
                        canvas(Icon(BlockType::LoadCsv, false)).width(40).height(40),
                        text("Déposez votre fichier ici").size(20).font(BOLD),
                        muted("Il sera chargé dans le bloc « Charger CSV », créé si nécessaire."),
                        text("Le fichier est lu sur cet ordinateur. Rien n'est envoyé sur Internet.").size(12).color(style::MUTED),
                    ]
                    .spacing(10)
                    .align_x(Alignment::Center),
                )
                .padding([40, 64])
                .style(|_| container::Style {
                    background: Some(style::SURFACE.into()),
                    border: iced::Border { color: style::FAINT, width: 1.0, radius: 16.0.into() },
                    ..Default::default()
                }),
            )
            .center(Fill)
            .style(|_| container::Style { background: Some(Color { a: 0.94, ..style::CANVAS }.into()), ..Default::default() }),
        ]
        .into()
    } else {
        main.into()
    };

    let message = app.error.as_ref().map(|e| (e, true)).or(app.notice.as_ref().map(|n| (n, false)));
    match message {
        Some((msg, is_error)) => {
            let mut line = row![].spacing(12).align_y(Alignment::Center);
            if is_error {
                line = line.push(dot(style::COPPER, 8.0));
            }
            line = line.push(text(msg.as_str()).size(14).color(style::ON_ACCENT)).push(
                button(text("×").size(17).color(style::ON_ACCENT))
                    .padding([0, 6])
                    .style(|_, _| button::Style::default())
                    .on_press(Message::DismissToast),
            );
            let toast = container(line).padding([10, 20]).max_width(680).style(style::toast);
            stack![
                main,
                container(toast).width(Fill).height(Fill).align_x(Horizontal::Center).align_y(Vertical::Bottom).padding(48)
            ]
            .into()
        }
        None => main.into(),
    }
}

/// La barre de gauche : les quatre pages de l'atelier.
fn rail(app: &App) -> El<'_> {
    let tab = |label: &'static str, icon: BlockType, page: Page| {
        let on = app.page == page;
        button(
            column![canvas(Icon(icon, on)).width(26).height(26), text(label).size(12)].spacing(5).align_x(Alignment::Center).width(Fill),
        )
        .width(76)
        .padding([9, 0])
        .style(style::rail(on))
        .on_press(Message::Nav(page))
    };
    column![
        tab("Pipeline", BlockType::TrainTestSplit, Page::Editeur),
        tab("Données", BlockType::LoadCsv, Page::Donnees),
        tab("Résultats", BlockType::Evaluate, Page::Resultats),
        tab("Essais", BlockType::GridSearch, Page::Essais),
    ]
    .spacing(4)
    .padding([10, 6])
    .into()
}

/// Un nom raccourci pour tenir sur une ligne.
fn short_name(name: &str, max: usize) -> String {
    if name.chars().count() <= max {
        return name.into();
    }
    let start: String = name.chars().take(max - 1).collect();
    format!("{}…", start.trim_end())
}

fn header(app: &App) -> El<'_> {
    let brand = row![
        canvas(Logo).width(22).height(22),
        text("Forge Lab").size(16).font(BOLD),
        container(Space::new()).width(1).height(18).style(style::fill(style::LINE)),
        text(short_name(&app.project_name(), 40)).size(14).font(BOLD).wrapping(text::Wrapping::None),
        text(if app.unsaved { "•" } else { "" }).size(14).color(style::COPPER),
        project_actions(app),
    ]
    .spacing(10)
    .align_y(Alignment::Center);

    let (label, color) = app.status();
    let mut status = row![].spacing(8).align_y(Alignment::Center);
    if app.is_running() && !app.paused {
        status = status.push(dot(color, 7.0));
    }
    let status_color = if color == style::COPPER && !app.is_running() { color } else { style::MUTED };
    status = status.push(text(label).size(13).color(status_color));

    let actions: El = if app.is_running() {
        let stop = button(row![text("■").size(10), text(stop_label(app)).size(14).font(BOLD)].spacing(8).align_y(Alignment::Center))
            .padding([9, 18])
            .style(style::btn_outline)
            .on_press_maybe((!app.stop_requested).then_some(Message::StopTraining));
        let pause = if app.paused {
            pill("Reprendre", Pill::Primary).on_press(Message::TogglePause)
        } else {
            pill("Pause", Pill::Outline).on_press(Message::TogglePause)
        };
        row![pause, stop].spacing(8).into()
    } else {
        // reste cliquable même s'il manque quelque chose : le message dit quoi régler
        let ready = app.issues().is_empty();
        let fg = if ready { style::ON_ACCENT } else { style::MUTED };
        button(
            row![canvas(Play).width(8).height(9), text("Entraîner").size(14).font(BOLD).color(fg)].spacing(8).align_y(Alignment::Center),
        )
        .padding([9, 20])
        .style(if ready { style::btn_primary } else { style::btn_muted })
        .on_press(Message::Launch)
        .into()
    };

    row![
        container(brand).width(Fill),
        container(
            row![status, actions]
                .spacing(14)
                .align_y(Alignment::Center),
        )
        .width(Fill)
        .align_x(Horizontal::Right),
    ]
    .padding([8, 16])
    .align_y(Alignment::Center)
    .into()
}

/// Ouvrir, Enregistrer, Enregistrer sous : le projet en fichier `.forge`.
fn project_actions(app: &App) -> El<'_> {
    let action = |label: &'static str, msg: Option<Message>| button(text(label).size(13).wrapping(text::Wrapping::None)).padding([5, 7]).style(style::btn_ghost).on_press_maybe(msg);
    row![
        action("Ouvrir", (!app.is_running()).then_some(Message::OpenProject(None))),
        action("Enregistrer", Some(Message::SaveProject)),
        action("Enregistrer sous", Some(Message::SaveProjectAs)),
    ]
    .spacing(2)
    .align_y(Alignment::Center)
    .into()
}

/// Projets récents : réouverture en un clic.
fn recent_projects(app: &App) -> Option<El<'_>> {
    if app.recent_projects.is_empty() {
        return None;
    }
    let mut col = column![field("Projets récents"), gap(2.0)].spacing(2);
    for path in app.recent_projects.iter().take(5) {
        col = col.push(
            button(
                row![
                    text(crate::files::file_name(path)).size(14).width(Fill),
                    text(crate::files::folder_name(path)).size(12).color(style::MUTED),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            )
            .width(Fill)
            .padding([7, 10])
            .style(style::btn_ghost)
            .on_press_maybe((!app.is_running()).then(|| Message::OpenProject(Some(path.clone())))),
        );
    }
    Some(col.into())
}

fn status_bar(app: &App) -> El<'_> {
    let (label, color) = app.validation();
    let n = app.graph.nodes.len();
    let l = app.graph.edges.len();
    let counts = format!("{n} bloc{} · {l} lien{}", if n > 1 { "s" } else { "" }, if l > 1 { "s" } else { "" });
    let check: El = if color == style::COPPER {
        row![dot(style::COPPER, 6.0), text(label).size(12).color(style::INK)].spacing(6).align_y(Alignment::Center).into()
    } else {
        text(label).size(12).color(style::MUTED).into()
    };
    row![text(counts).size(12).color(style::MUTED), check, fill_x(), text("Calcul sur cet ordinateur").size(12).color(style::MUTED)]
        .spacing(20)
        .padding([7, 20])
        .align_y(Alignment::Center)
        .into()
}

// ---------- éditeur ----------

fn editor_page(app: &App) -> El<'_> {
    let mut center = column![canvas_area(app)];
    if app.run_panel {
        center = center.push(hline()).push(container(run_panel(app)).style(style::panel));
    }
    row![
        container(library(app)).height(Fill).style(style::panel),
        vline(),
        container(center).width(Fill).height(Fill),
        vline(),
        container(inspector(app)).width(320).height(Fill).style(style::panel),
    ]
    .into()
}

fn library(app: &App) -> El<'_> {
    let query = app.library_query.to_lowercase();
    let search = stack![
        text_input("Chercher un bloc", &app.library_query)
            .id(Id::new(SEARCH_ID))
            .on_input(Message::LibraryQuery)
            .padding(Padding { top: 9.0, right: 40.0, bottom: 9.0, left: 12.0 })
            .size(14)
            .style(style::search),
        container(container(text("/").size(11)).padding([0, 6]).style(style::kbd_light))
            .width(Fill)
            .height(Fill)
            .align_x(Horizontal::Right)
            .align_y(Vertical::Center)
            .padding([0, 10]),
    ];

    let mut list = column![].spacing(2);
    let mut count = 0;
    for cat in Category::ALL {
        let blocks: Vec<BlockType> = BlockType::ALL
            .into_iter()
            .filter(|k| k.category() == cat && k.title().to_lowercase().contains(&query))
            .collect();
        if blocks.is_empty() {
            continue;
        }
        count += blocks.len();
        list = list.push(gap(12.0)).push(text(cat.label()).size(12).color(style::MUTED)).push(gap(4.0));
        for kind in blocks {
            let picked = app.library_pick == Some(kind);
            let item = container(
                row![canvas(Icon(kind, picked)).width(24).height(24), text(kind.title()).size(14)].spacing(12).align_y(Alignment::Center),
            )
            .padding([6, 8])
            .width(Fill)
            .style(move |_| style::library_item(picked, false));
            list = list.push(mouse_area(item).on_press(Message::LibraryPress(kind)).interaction(mouse::Interaction::Grab));
        }
    }

    let mut top = column![search].spacing(10);
    if !app.library_query.is_empty() {
        top = top.push(text(format!("{count} résultat{}", if count > 1 { "s" } else { "" })).size(12).color(style::MUTED));
    }
    column![
        scrollable(container(column![top, list]).padding([16, 14]))
            .direction(scrollable::Direction::Vertical(scrollable::Scrollbar::new().width(4).scroller_width(4)))
            .height(Fill),
        container(text("Glissez un bloc sur le plan de travail, puis reliez ses points.").size(13).color(style::MUTED)).padding([16, 18]),
    ]
    .width(240)
    .into()
}

/// Plan de travail vide : partir d'un fichier, en un clic.
fn start_card(app: &App) -> El<'_> {
    let mut col = column![
        text("Commencez par vos données").size(22).font(BOLD),
        muted("Choisissez un fichier, puis la colonne à prédire.").size(15),
        muted("Forge Lab construit et entraîne le modèle.").size(15),
        gap(8.0),
        row![
            pill("Choisir un fichier CSV", Pill::Primary).on_press(Message::OpenCsv),
            pill("Essayer avec un exemple", Pill::Outline).on_press(Message::OpenExample),
        ]
        .spacing(10),
        gap(2.0),
        text("Vous pouvez aussi déposer le fichier sur la fenêtre.").size(13).color(style::MUTED),
    ]
    .spacing(6)
    .align_x(Alignment::Center);
    if !app.recent.is_empty() {
        col = col.push(gap(14.0)).push(field("Fichiers récents"));
        for path in app.recent.iter().take(3) {
            let line = row![
                text(short_name(&crate::files::file_name(path), 32)).size(14).width(Fill),
                text(short_name(&crate::files::folder_name(path), 18)).size(12).color(style::MUTED),
            ]
            .spacing(8)
            .align_y(Alignment::Center);
            col = col.push(button(line).width(360).padding([7, 12]).style(style::btn_ghost).on_press(Message::FileDropped(path.into())));
        }
    }
    col.push(gap(10.0))
        .push(text("Le fichier est lu sur cet ordinateur. Rien n'est envoyé sur Internet.").size(12).color(style::MUTED))
        .into()
}

fn canvas_area(app: &App) -> El<'_> {
    let mut layers: Vec<El> = vec![canvas(Editor { app }).width(Fill).height(Fill).into()];

    if app.graph.nodes.is_empty() && app.placing.is_none() {
        layers.push(container(start_card(app)).center(Fill).into());
    }

    let zoom_btn = |label: &'static str, msg: Message| button(text(label).size(15)).padding([2, 10]).style(style::btn_ghost).on_press(msg);
    let zoom = container(
        row![
            zoom_btn("−", Message::ZoomStep(1.0 / 1.2)),
            text(format!("{} %", (app.zoom * 100.0).round())).size(12).width(48).align_x(Horizontal::Center),
            zoom_btn("+", Message::ZoomStep(1.2)),
            container(Space::new()).width(1).height(16).style(style::fill(style::LINE)),
            zoom_btn("⤢", Message::Fit),
        ]
        .spacing(2)
        .align_y(Alignment::Center),
    )
    .padding([4, 8])
    .style(style::floating);

    let mut bottom = row![zoom, fill_x()].align_y(Alignment::End);
    if !app.graph.nodes.is_empty() {
        let highlight = app.selected.or_else(|| app.node_runs.iter().find(|(_, r)| **r == NodeRun::Running).map(|(id, _)| *id));
        bottom = bottom.push(
            container(canvas(Minimap { graph: &app.graph, highlight }).width(Fill).height(Fill)).width(140).height(90).style(style::minimap),
        );
    }

    // « 2 choses à régler avant d'entraîner », comme dans la maquette 08
    let mut overlay = column![].spacing(12);
    let issues = app.issues();
    if app.guiding() {
        overlay = overlay.push(
            container(
                row![
                    column![
                        field("Votre fichier est chargé"),
                        text("Dites ce que vous voulez prédire : les autres blocs seront ajoutés et reliés pour vous.").size(13).color(style::MUTED),
                    ]
                    .spacing(2)
                    .width(Fill),
                    pill("Choisir quoi prédire", Pill::Primary).on_press(Message::Nav(Page::Donnees)),
                ]
                .spacing(16)
                .align_y(Alignment::Center),
            )
            .padding([12, 16])
            .width(Fill)
            .style(style::banner),
        );
    } else if !app.graph.nodes.is_empty() && !issues.is_empty() && !app.is_running() {
        let n = issues.len();
        let title = if n > 1 { format!("{n} points à corriger avant l'entraînement") } else { "1 point à corriger avant l'entraînement".into() };
        let detail = issues.iter().take(3).cloned().collect::<Vec<_>>().join(" · ") + if n > 3 { " …" } else { "" };
        overlay = overlay.push(
            container(
                row![dot(style::INK, 6.0), text(title).size(13).font(BOLD), text(detail).size(13).color(style::MUTED)]
                    .spacing(12)
                    .align_y(Alignment::Center),
            )
            .padding([10, 16])
            .width(Fill)
            .style(style::banner),
        );
    }
    overlay = overlay.push(bottom);
    layers.push(container(overlay).height(Fill).align_y(Vertical::Bottom).padding(16).into());
    stack(layers).into()
}

fn run_panel(app: &App) -> El<'_> {
    let model = app.model_id();
    let losses: &[f32] = model.and_then(|m| app.losses_of(m)).unwrap_or(&[]);
    let n = losses.len();
    let x_max = if app.is_running() { nice_ceil(n as f32 * 1.4) } else { n.max(1) };
    let early = app.model_out().is_some_and(ModelOut::early_stopped);
    let digits = loss_digits(model.and_then(|m| app.graph.model_kind(m)));
    let searching = model.and_then(|m| app.search_progress.get(&m)).filter(|(done, total)| app.is_running() && done < total);
    let validating = app.run_progress().2.filter(|id| app.is_running() && app.graph.kind(*id) == Some(BlockType::CrossValidate)).and_then(|id| app.fold_progress(id));
    // seulement une « Validation croisée » : pas de courbe d'erreur à montrer
    let only_folds = model.is_none() && app.graph.first(|k| k == BlockType::CrossValidate).is_some();
    let summary = match (searching, losses.last()) {
        _ if validating.is_some() => format!("validation croisée : {}", validating.as_deref().unwrap_or_default()),
        (Some((done, total)), _) => format!("recherche : entraînement {} / {}", fmt::int(done + 1), fmt::int(*total)),
        (None, Some(l)) => format!("epoch {} · loss {}", fmt::int(n), fmt::num(*l, digits)),
        (None, None) => String::new(),
    };

    let mut head = row![
        text(if only_folds { "Validation croisée" } else { "Loss" }).size(14).font(BOLD),
        text(if only_folds { "chaque pli est noté par un modèle entraîné sur les autres" } else { "échelle log, plus bas est meilleur" })
            .size(12)
            .color(style::MUTED),
        fill_x(),
        text(summary).size(12).color(style::MUTED),
    ]
    .spacing(12)
    .align_y(Alignment::Center);
    if !app.is_running() {
        head = head.push(button(text("×").size(17).color(style::MUTED)).padding([0, 8]).style(style::btn_ghost).on_press(Message::CloseRunPanel));
    }

    let mut journal = column![].spacing(5);
    for line in &app.journal {
        let label = if line.sub { format!("    {}", line.label) } else { line.label.clone() };
        journal = journal.push(
            row![
                text(label).size(12).color(if line.sub { style::MUTED } else { style::INK }),
                fill_x(),
                text(line.status.as_str()).size(12).color(line.color),
            ]
            .padding(Padding { right: 12.0, ..Padding::ZERO }),
        );
    }

    let left: El = if only_folds {
        let (big, small) = match (app.is_running(), app.validations().first()) {
            (true, _) => (validating.unwrap_or_default(), "le score moyen s'affiche à la fin".to_string()),
            (false, Some((_, v))) => (v.score(), validation_sentence(v)),
            (false, None) => (String::new(), "Aucun pli noté.".into()),
        };
        container(column![text(big).size(26).font(BOLD).color(style::COPPER), muted(small).size(13)].spacing(6).align_x(Alignment::Center))
            .center(Fill)
            .into()
    } else {
        canvas(LossChart { losses, x_max, live: app.is_running(), early_stop: early }).width(Fill).height(Fill).into()
    };
    column![
        container(head).padding(Padding { top: 12.0, right: 16.0, bottom: 8.0, left: 20.0 }),
        row![
            container(left)
                .padding([6, 14])
                .width(FillPortion(3)),
            vline(),
            column![
                container(text("Journal").size(12).color(style::MUTED)).padding(Padding { top: 4.0, left: 16.0, ..Padding::ZERO }),
                scrollable(container(journal).padding([8, 16])).anchor_bottom().height(Fill),
            ]
            .width(FillPortion(2)),
        ]
        .height(Fill),
    ]
    .height(250)
    .into()
}

// ---------- inspecteur ----------

/// L'inspecteur : un en-tête, un corps qui défile, un pied d'actions.
fn panel<'a>(kick: &str, title: String, tag: String, body: El<'a>, footer: Option<El<'a>>) -> El<'a> {
    let head = column![
        kicker(kick.to_string()),
        row![text(title).size(20).font(BOLD).width(Fill), text(tag).size(12).color(style::MUTED)].align_y(Alignment::Center),
    ]
    .spacing(4)
    .padding(Padding { top: 20.0, right: 20.0, bottom: 8.0, left: 20.0 });
    let mut col = column![head, scrollable(container(body).padding(Padding { top: 8.0, right: 20.0, bottom: 20.0, left: 20.0 }).width(Fill)).height(Fill)];
    if let Some(f) = footer {
        col = col.push(container(f).padding([16, 20]));
    }
    col.into()
}

fn inspector(app: &App) -> El<'_> {
    if let Some(w) = app.wiring {
        return link_inspector(app, w);
    }
    if app.is_running() {
        return run_inspector(app);
    }
    if let Some(kind) = app.library_pick {
        return preview_inspector(kind);
    }
    if let Some(node) = app.selected.and_then(|id| app.graph.node(id)) {
        if node.kind == BlockType::Evaluate {
            if let Some(e) = app.fresh_result().and_then(|r| r.eval(node.id)) {
                return results_inspector(app, node, e);
            }
        }
        return node_inspector(app, node);
    }
    overview_inspector(app)
}

fn link_inspector(app: &App, w: crate::Wiring) -> El<'_> {
    let end = |label: &'static str, node: Option<&Node>, port: &str, ty: Option<ml::pipelines::value::ValueType>| -> El<'_> {
        let body: El = match node {
            Some(n) => column![
                text(n.kind.title()).size(15).font(BOLD),
                val(format!("{port} · {}", ty.map_or("?", |t| t.name()))).color(style::MUTED),
            ]
            .spacing(2)
            .into(),
            None => muted("Survolez un point d'entrée").into(),
        };
        container(column![text(label).size(12).color(style::MUTED), body].spacing(4)).padding([12, 14]).width(Fill).style(style::soft_card).into()
    };
    let from = app.graph.node(w.from);
    let to = w.hover.and_then(|(id, _)| app.graph.node(id));
    let to_ty = w.hover.and_then(|(id, port)| app.graph.kind(id)?.inputs().into_iter().find(|p| p.name == port)).map(|p| p.ty);

    let mut body = column![
        end("De", from, w.from_port, Some(w.ty)),
        end("Vers", to, w.hover.map_or("", |h| h.1), to_ty),
        gap(8.0),
        field("Vérifications"),
    ]
    .spacing(10);
    match w.hover {
        Some((id, port)) => {
            for (label, ok) in app.graph.check_link(w.from, w.from_port, id, port) {
                let (icon, color) = if ok { ("✓", style::INK) } else { ("✕", style::COPPER) };
                body = body.push(kv(label, text(icon).size(15).font(BOLD).color(color)));
            }
        }
        None => body = body.push(muted(format!("Les points compatibles avec « {} » restent en couleur ; les autres sont grisés.", w.ty.name()))),
    }
    panel(
        "Lien",
        "Nouveau lien".into(),
        "en cours".into(),
        body.into(),
        Some(text("Relâchez sur un point compatible pour créer le lien. Échap pour annuler.").size(13).color(style::MUTED).into()),
    )
}

/// Les blocs dans l'ordre où ils s'exécutent (de haut en bas, puis de gauche à droite à égalité).
fn pipeline_order(app: &App) -> Vec<&Node> {
    let g = &app.graph;
    let mut done: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    while out.len() < g.nodes.len() {
        let mut ready: Vec<&Node> = g
            .nodes
            .iter()
            .filter(|n| !done.contains(&n.id))
            .filter(|n| g.edges.iter().filter(|e| e.to == n.id).all(|e| done.contains(&e.from)))
            .collect();
        if ready.is_empty() {
            // boucle impossible en principe : on ajoute le reste tel quel
            out.extend(g.nodes.iter().filter(|n| !done.contains(&n.id)));
            break;
        }
        ready.sort_by(|a, b| (a.pos.y, a.pos.x).partial_cmp(&(b.pos.y, b.pos.x)).unwrap_or(std::cmp::Ordering::Equal));
        let first = ready[0];
        done.push(first.id);
        out.push(first);
    }
    out
}

/// Libellé du bouton d'arrêt : montre que le clic a été reçu.
fn stop_label(app: &App) -> &'static str {
    if app.stop_requested { "Arrêt demandé…" } else { "Arrêter" }
}

/// Pendant l'entraînement : les étapes, comme dans la maquette 02.
fn run_inspector(app: &App) -> El<'_> {
    // le modèle en cours d'entraînement, sinon le modèle affiché
    let current = app.run_progress().2.and_then(|id| app.graph.node(id));
    let running = current.filter(|n| n.kind.is_model());
    let model = running.or_else(|| app.model_id().and_then(|m| app.graph.node(m)));
    let losses = model.and_then(|m| app.live_losses.get(&m.id)).map_or(&[][..], Vec::as_slice);
    let digits = loss_digits(model.map(Node::model_kind));
    let max = model.filter(|m| m.kind.is_iterative()).map(|m| m.params.epochs);
    // « Optimiser les paramètres » en cours de validation croisée
    let searching = running
        .filter(|n| n.kind == BlockType::GridSearch)
        .and_then(|n| app.search_progress.get(&n.id).map(|p| (n, *p)));

    // « Validation croisée » en cours, ou seule à produire un résultat dans ce graphe
    let validating = current.filter(|n| n.kind == BlockType::CrossValidate).or_else(|| match model {
        Some(_) => None,
        None => app.graph.nodes.iter().find(|n| n.kind == BlockType::CrossValidate),
    });

    let mut body = match searching {
        _ if validating.is_some() => {
            let n = validating.expect("testé juste au-dessus");
            let fold = app.search_progress.get(&n.id).map_or("—".into(), |(done, total)| format!("{} / {total}", done + 1));
            column![
                row![mini_card("Pli", fold), mini_card("Mesure", n.params.scoring.short().to_string())].spacing(10),
                gap(4.0),
                text(format!("{} : un entraînement par pli, noté sur le pli mis de côté", n.model_kind().title())).size(12).color(style::MUTED),
            ]
        }
        Some((n, (done, total))) if done < total => {
            let splits = n.params.n_splits.max(1);
            column![
                row![
                    mini_card("Entraînements", format!("{} / {}", fmt::int(done + 1), fmt::int(total))),
                    mini_card("Combinaison", format!("{} / {}", fmt::int(done / splits + 1), fmt::int(total.div_ceil(splits)))),
                ]
                .spacing(10),
                gap(4.0),
                text(format!("validation croisée sur {splits} plis, puis ré-entraînement du meilleur réglage")).size(12).color(style::MUTED),
            ]
        }
        _ => column![
            row![
                mini_card("Epochs", fmt::int(losses.len())),
                mini_card("Loss", losses.last().map_or("—".into(), |l| fmt::num(*l, digits))),
            ]
            .spacing(10),
            gap(4.0),
            match (max, model.map(|m| m.kind)) {
                (Some(m), _) => text(format!("sur {} epochs au maximum", fmt::int(m))).size(12).color(style::MUTED),
                (None, Some(BlockType::GridSearch)) => text(match (searching, model.map(|m| app.node_run(m.id))) {
                    (Some(_), _) => "ré-entraînement du meilleur réglage",
                    (None, Some(NodeRun::Done)) => "recherche terminée",
                    _ => "la recherche n'a pas encore commencé",
                })
                .size(12)
                .color(style::MUTED),
                (None, _) => text("calcul direct, sans epochs").size(12).color(style::MUTED),
            },
        ],
    }
    .push(gap(12.0))
    .push(text("Étapes").size(12).color(style::MUTED))
    .spacing(4);
    for node in pipeline_order(app) {
        let run = app.node_run(node.id);
        let (status, color) = match run {
            NodeRun::Done => ("Terminé", style::INK),
            NodeRun::Running => ("En cours", style::COPPER),
            _ => ("En attente", style::FAINT),
        };
        let current = run == NodeRun::Running;
        let line = row![
            dot(color, 7.0),
            text(node.kind.title()).size(14).font(if current { BOLD } else { style::REGULAR }).width(Fill),
            text(status).size(12).color(style::MUTED),
        ]
        .spacing(12)
        .align_y(Alignment::Center);
        let c = container(line).padding([9, 12]).width(Fill);
        body = body.push(if current { c.style(style::rounded_fill(style::COPPER_SOFT, 10.0)) } else { c });
    }
    body = body.push(gap(12.0));
    if model.is_some() {
        body = body.push(muted(
            "La pause conserve ce que le modèle a déjà appris. « Arrêter » fige le modèle dans son état actuel et passe à « Évaluer ».",
        ));
    }
    if app.graph.first(|k| k == BlockType::CrossValidate).is_some() {
        body = body.push(muted(
            "Pendant « Validation croisée », pause, arrêt et annulation prennent effet à la fin du pli en cours. « Arrêter » garde les plis déjà notés, s'il y en a au moins 2, puis la suite s'exécute.",
        ));
    }
    if app.graph.first(|k| k == BlockType::GridSearch).is_some() {
        body = body.push(muted(
            "Pendant « Optimiser les paramètres », « Arrêter » met fin à la recherche : la meilleure combinaison déjà évaluée sur tous ses plis est ré-entraînée, puis la suite s'exécute.",
        ));
    }
    let footer = row![
        pill_wide("Tout annuler", Pill::Outline).on_press(Message::CancelAll),
        pill_wide(stop_label(app), Pill::Dark).on_press_maybe((!app.stop_requested).then_some(Message::StopTraining)),
    ]
    .spacing(10);
    panel(
        if app.paused { "En pause" } else { "Entraînement en cours" },
        if app.paused { "Le modèle est en attente.".into() } else { "Le modèle apprend à partir de vos données.".into() },
        String::new(),
        body.into(),
        Some(footer.into()),
    )
}

/// Liste de fichiers chargeables en un clic.
fn file_list<'a>(id: usize, paths: &[&String], show_folder: bool) -> El<'a> {
    let mut col = column![].spacing(2);
    for path in paths {
        let mut line = row![text(crate::files::file_name(path)).size(13).width(Fill)].spacing(8).align_y(Alignment::Center);
        if show_folder {
            line = line.push(text(crate::files::folder_name(path)).size(12).color(style::MUTED));
        }
        col = col.push(button(line).width(Fill).padding([7, 10]).style(style::btn_ghost).on_press(Message::LoadPath(id, (*path).clone())));
    }
    col.into()
}

fn ports_list<'a>(kind: BlockType) -> El<'a> {
    let mut col = column![field("Entrées et sorties"), gap(2.0)];
    for (port, dir) in kind.inputs().into_iter().map(|p| (p, "entrée")).chain(kind.outputs().into_iter().map(|p| (p, "sortie"))) {
        col = col.push(port_row(port.name, muted(dir).size(13).into()));
    }
    col.into()
}

fn port_row<'a>(name: &'static str, right: El<'a>) -> El<'a> {
    column![
        row![
            container(Space::new().width(8).height(8)).style(|_| container::Style {
                border: iced::Border { color: style::FAINT, width: 1.4, radius: 4.0.into() },
                ..Default::default()
            }),
            val(name).width(70),
            right
        ]
        .spacing(12)
        .align_y(Alignment::Center)
        .padding([10, 0]),
        hline(),
    ]
    .into()
}

fn defaults_of(kind: BlockType) -> Vec<(&'static str, String)> {
    let d = Params::for_kind(kind);
    match kind {
        BlockType::LoadCsv => vec![("Fichier", "à choisir".into())],
        BlockType::SelectTarget => vec![("Colonne à prédire", "dernière colonne".into())],
        BlockType::TrainTestSplit => vec![("Part mise de côté", format!("{} %", d.test_size * 100.0)), ("Mélange", "oui".into())],
        BlockType::OneHotEncode => vec![("Encodage", "une colonne 0 / 1 par valeur".into())],
        BlockType::Impute => vec![("Remplacer par", d.fill.label().into())],
        BlockType::Normalisation => vec![("Méthode", "standard".into())],
        BlockType::SimpleRegression => vec![("Méthode", "calcul direct".into())],
        BlockType::MultipleRegression | BlockType::LogisticRegression => vec![
            ("Learning rate", fmt::short(d.lr)),
            ("Epochs max", fmt::int(d.epochs)),
            ("Early stopping", "non".into()),
        ],
        BlockType::RidgeRegression => vec![
            ("Learning rate", fmt::short(d.lr)),
            ("Epochs max", fmt::int(d.epochs)),
            ("Early stopping", "non".into()),
            ("Alpha (L2)", fmt::short(d.alpha)),
        ],
        BlockType::KNearestNeighbors => vec![("Voisins (k)", d.k.to_string()), ("Décision", "vote majoritaire".into())],
        BlockType::RegressionTree | BlockType::ClassificationTree => vec![
            ("Profondeur maximale", d.max_depth.to_string()),
            ("Découpe un groupe dès", format!("{} lignes", d.min_split)),
        ],
        BlockType::GridSearch => vec![
            ("Modèle", d.search_model.to_string()),
            ("Combinaisons", fmt::int(d.combinations())),
            ("Plis", d.n_splits.to_string()),
            ("Découpage", d.split.label(d.search_model.is_classifier()).into()),
            ("Mesure", d.scoring.label(d.search_model.is_classifier()).into()),
        ],
        BlockType::CrossValidate => vec![
            ("Modèle", d.search_model.to_string()),
            ("Plis", d.n_splits.to_string()),
            ("Découpage", d.split.label(d.search_model.is_classifier()).into()),
            ("Mesure", d.scoring.label(d.search_model.is_classifier()).into()),
        ],
        BlockType::Evaluate => vec![("Mesures", "adaptées au modèle".into())],
    }
}

/// Décimales pour afficher l'erreur : celle d'un oui/non reste petite (< 1).
fn loss_digits(kind: Option<BlockType>) -> usize {
    if kind.is_some_and(BlockType::is_classifier) { 3 } else { 1 }
}

fn preview_inspector<'a>(kind: BlockType) -> El<'a> {
    let mut body = column![muted(kind.description()), gap(12.0), ports_list(kind), gap(16.0), field("Réglages de départ")].spacing(6);
    for (label, value) in defaults_of(kind) {
        body = body.push(kv(label, val(value)));
    }
    panel(
        kind.category().label(),
        kind.title().into(),
        "aperçu".into(),
        body.into(),
        Some(text("Glissez-le sur le plan de travail, ou appuyez sur Entrée pour l'ajouter au centre.").size(13).color(style::MUTED).into()),
    )
}

/// « Terminé après 789 passes : le modèle ne progressait plus, il s'est arrêté tout seul. »
fn training_sentence(m: &ModelOut) -> String {
    match m.stop {
        crate::runner::StopReason::Tolerance => {
            format!("Terminé après {} epochs : le modèle ne progressait plus, l'entraînement s'est arrêté automatiquement.", fmt::int(m.epochs))
        }
        crate::runner::StopReason::MaxEpochs => {
            format!("Terminé après les {} epochs prévues. Le modèle aurait peut-être pu progresser encore.", fmt::int(m.epochs))
        }
        crate::runner::StopReason::Manual => format!("Arrêté manuellement après {} epochs.", fmt::int(m.epochs)),
        crate::runner::StopReason::Direct => match (&m.neighbors, &m.tree) {
            (_, Some(t)) => format!("Construit sans epochs. {}", tree_sentence(t)),
            (Some(n), _) => format!(
                "{} lignes mémorisées, sans epochs : chaque prédiction suit le vote des {} plus proches.",
                fmt::int(n.y.len()),
                n.k
            ),
            _ => "Calcul direct, sans epochs.".into(),
        },
    }
}

/// « 2 colonnes de texte transformées en 5 colonnes 0 / 1. 1 colonne constante retirée. »
/// `columns` compte aussi les colonnes constantes (`skipped`), retirées sans colonne 0 / 1.
pub(crate) fn one_hot_sentence(columns: usize, added: usize, skipped: usize) -> String {
    let s = |n: usize| if n > 1 { "s" } else { "" };
    let encoded = columns.saturating_sub(skipped);
    let mut out = if encoded > 0 {
        format!(
            "{encoded} colonne{} de texte transformée{} en {added} colonne{} 0 / 1.",
            s(encoded),
            s(encoded),
            s(added)
        )
    } else {
        "Aucune colonne 0 / 1 créée.".to_string()
    };
    if skipped > 0 {
        out.push_str(&format!(
            " {skipped} colonne{} de texte constante{} (une seule valeur) retirée{}.",
            s(skipped),
            s(skipped),
            s(skipped)
        ));
    }
    out
}

/// « Le modèle explique 98,6 % des différences. »
fn score_sentence(metrics: &Metrics) -> String {
    match *metrics {
        Metrics::Regression { r2, .. } if r2 < 0.0 => "Le modèle fait moins bien que prédire toujours la moyenne.".into(),
        Metrics::Regression { r2, .. } => format!("Le modèle explique {} des différences.", pct(r2)),
        Metrics::Classification { accuracy, .. } => format!("Le modèle prédit correctement {} des cas.", pct(accuracy)),
    }
}

fn node_inspector<'a>(app: &'a App, node: &'a Node) -> El<'a> {
    let d = &app.draft;
    let has_draft = matches!(
        node.kind,
        BlockType::MultipleRegression
            | BlockType::RidgeRegression
            | BlockType::LogisticRegression
            | BlockType::KNearestNeighbors
            | BlockType::TrainTestSplit
            | BlockType::SelectTarget
            | BlockType::Impute
            | BlockType::GridSearch
            | BlockType::CrossValidate
    );
    let mut body = column![muted(node.kind.description()), gap(12.0)].spacing(8);

    match node.kind {
        BlockType::LoadCsv => {
            let name = std::path::Path::new(&node.params.path)
                .file_name()
                .map_or("Aucun fichier".to_string(), |n| n.to_string_lossy().to_string());
            body = body.push(field("Fichier")).push(
                row![
                    text(name).size(14).width(Fill),
                    button(text("Choisir…").size(13)).padding([7, 14]).style(style::btn_outline).on_press(Message::ChooseFile(node.id)),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
            if let Some(data) = app.datasets.get(&node.params.path) {
                body = body
                    .push(gap(4.0))
                    .push(kv("Lignes", val(fmt::int(data.dataset.n_row()))))
                    .push(kv("Colonnes", val((data.dataset.n_cols() + data.dataset.text_columns().len()).to_string())))
                    .push(kv("Séparateur", val(data.separator)));
            }
            // chargement en un clic, sans passer par le sélecteur Windows
            let recent: Vec<&String> = app.recent.iter().filter(|p| **p != node.params.path).take(5).collect();
            let nearby: Vec<&String> = app.nearby.iter().filter(|p| **p != node.params.path && !recent.contains(p)).take(8).collect();
            if !recent.is_empty() {
                body = body.push(gap(8.0)).push(field("Fichiers récents")).push(file_list(node.id, &recent, true));
            }
            if !nearby.is_empty() {
                let folder = crate::files::folder_name(nearby[0]);
                body = body.push(gap(8.0)).push(field(format!("Dans « {folder} »"))).push(file_list(node.id, &nearby, false));
            }
            body = body
                .push(gap(6.0))
                .push(muted("Astuce : glissez un fichier CSV sur la fenêtre pour le charger directement."))
                .push(muted("Les colonnes à exclure se sélectionnent dans la page Données."));
        }
        BlockType::SelectTarget => {
            let headers = app.headers_for(node.id);
            body = body.push(field("Ce que vous voulez prédire"));
            body = if headers.is_empty() {
                body.push(muted("Reliez d'abord un bloc « Charger CSV » contenant un fichier."))
            } else {
                body.push(pick_list(headers, d.target.clone(), Message::DraftTarget).padding(10).width(Fill).style(style::select))
                    .push(muted("Les autres colonnes servent de base à la prédiction."))
            };
        }
        BlockType::OneHotEncode => {
            let texts = app.text_columns_for(node.id);
            body = body.push(field("Colonnes de texte du fichier"));
            body = if texts.is_empty() {
                body.push(muted("Aucune colonne de texte : les données passeront telles quelles."))
            } else {
                texts.iter().fold(body, |b, (name, n)| {
                    b.push(row![text(pretty(name)).size(14).width(Fill), val(format!("{n} valeur{}", if *n > 1 { "s" } else { "" }))])
                })
            };
            body = body.push(gap(4.0)).push(
                container(text("Placez ce bloc juste après « Charger CSV » et avant « Choisir la cible ». Chaque valeur devient une colonne « nom_valeur » à 1 sur ses lignes, 0 ailleurs ; une case vide donne des 0 partout. Une colonne de texte ne peut pas être la cible.").size(13))
                    .padding([12, 14])
                    .width(Fill)
                    .style(style::soft_card),
            );
        }
        BlockType::Impute => {
            body = body
                .push(field("Remplacer chaque case vide par"))
                .push(pick_list(crate::graph::Fill::ALL, Some(d.fill), Message::DraftFill).padding(10).width(Fill).style(style::select))
                .push(muted(match d.fill {
                    crate::graph::Fill::Mean => "La moyenne des valeurs connues de la colonne. Simple, mais tirée par les valeurs extrêmes.",
                    crate::graph::Fill::Median => "La valeur du milieu de la colonne : insensible aux valeurs extrêmes.",
                }))
                .push(gap(4.0))
                .push(
                    container(text("Placez ce bloc juste après « Choisir la cible » et avant « Normaliser » : une case vide rendrait toute la colonne inutilisable. Une colonne entièrement vide doit être exclue dans la page Données.").size(13))
                        .padding([12, 14])
                        .width(Fill)
                        .style(style::soft_card),
                );
        }
        BlockType::TrainTestSplit => {
            let pct = (d.test_size * 100.0).round() as u32;
            body = body
                .push(row![field("Part réservée à la vérification"), fill_x(), val(format!("{pct} %"))])
                .push(slider(0.05..=0.5, d.test_size, Message::DraftTestSize).step(0.05_f32).style(style::range))
                .push(gap(6.0))
                .push(row![field("Mélanger les lignes"), fill_x(), toggler(d.shuffle).on_toggle(Message::DraftShuffle).size(20).style(style::switch)])
                .push(muted("Sans mélange, les dernières lignes du fichier servent à la vérification. Le mélange est identique d'un essai à l'autre, pour des résultats comparables."));
        }
        BlockType::MultipleRegression | BlockType::RidgeRegression | BlockType::LogisticRegression => {
            let normalized = app.graph.normalizer_of(node.id, ml::pipelines::block::X).is_some();
            body = training_settings(d, node.kind == BlockType::RidgeRegression, body);
            let hint = match (node.kind.is_classifier(), normalized) {
                (false, true) => "Les colonnes sont à la même échelle : un learning rate entre 0,001 et 0,05 est recommandé.",
                (false, false) => {
                    "Les colonnes ne sont pas à la même échelle : gardez un learning rate faible (0,001 ou moins) ou ajoutez « Normaliser » en amont."
                }
                (true, true) => {
                    "Les colonnes sont à la même échelle : un learning rate entre 0,05 et 0,5 est recommandé. La colonne à prédire doit valoir 0 ou 1."
                }
                (true, false) => "Ajoutez « Normaliser » en amont de ce bloc pour accélérer l'apprentissage. La colonne à prédire doit valoir 0 ou 1.",
            };
            body = body.push(gap(4.0)).push(container(text(hint).size(13)).padding([12, 14]).width(Fill).style(style::soft_card));
        }
        BlockType::KNearestNeighbors => {
            let normalized = app.graph.normalizer_of(node.id, ml::pipelines::block::X).is_some();
            body = neighbors_settings(d, body);
            let hint = if normalized {
                "Les colonnes sont à la même échelle : chacune pèse autant dans la ressemblance entre deux lignes. La colonne à prédire doit valoir 0 ou 1."
            } else {
                "Ajoutez « Normaliser » en amont : sans cela, les colonnes aux grandes valeurs dominent la ressemblance entre deux lignes. La colonne à prédire doit valoir 0 ou 1."
            };
            body = body.push(gap(4.0)).push(container(text(hint).size(13)).padding([12, 14]).width(Fill).style(style::soft_card));
        }
        BlockType::RegressionTree | BlockType::ClassificationTree => {
            body = tree_settings(d, body);
            let hint = if node.kind.is_classifier() {
                "Un arbre compare chaque colonne à un seuil : « Normaliser » n'y change rien. La colonne à prédire doit valoir 0 ou 1."
            } else {
                "Un arbre compare chaque colonne à un seuil : « Normaliser » n'y change rien. Il ne prédit jamais au-delà des valeurs vues à l'apprentissage."
            };
            body = body.push(gap(4.0)).push(container(text(hint).size(13)).padding([12, 14]).width(Fill).style(style::soft_card));
        }
        BlockType::GridSearch => body = grid_search_settings(app, node, body),
        BlockType::CrossValidate => body = cross_validation_settings(app, node, body),
        _ => {}
    }
    if let Some(e) = &d.error {
        body = body.push(text(e.as_str()).size(13).color(style::COPPER));
    }

    // ports, avec ce qui y est branché
    body = body.push(gap(10.0)).push(field("Entrées et sorties"));
    for port in node.kind.inputs() {
        let right: El = match app.graph.input_link(node.id, port.name) {
            Some(e) => text(format!("← {}", app.graph.kind(e.from).map_or("?", BlockType::title))).size(13).color(style::MUTED).into(),
            None => text("à relier").size(13).color(style::COPPER).into(),
        };
        body = body.push(port_row(port.name, right));
    }
    for port in node.kind.outputs() {
        let links = app.graph.output_links(node.id, port.name);
        let right: El = if links.is_empty() {
            text("libre").size(13).color(style::MUTED).into()
        } else {
            let mut names: Vec<&str> = links.iter().map(|e| app.graph.kind(e.to).map_or("?", BlockType::title)).collect();
            names.dedup();
            text(format!("→ {}", names.join(", "))).size(13).color(style::MUTED).into()
        };
        body = body.push(port_row(port.name, right));
    }

    // dernier entraînement
    if let Some(out) = app.result.as_deref().and_then(|r| r.nodes.get(&node.id)) {
        body = body.push(gap(10.0)).push(field("Dernier entraînement"));
        let sentence = match out {
            NodeOutput::Load { rows, cols } => format!("{} lignes et {cols} colonnes lues.", fmt::int(*rows)),
            NodeOutput::Target { features } => format!("{features} colonnes utilisées pour la prédiction."),
            NodeOutput::Split { train, test } => format!("{} lignes pour apprendre, {} pour vérifier.", fmt::int(*train), fmt::int(*test)),
            NodeOutput::Model(m) => format!("{} Durée : {}.", training_sentence(m), fmt::duration_ms(m.duration)),
            NodeOutput::Search(sr) => search_sentence(sr),
            NodeOutput::Validation(v) => validation_sentence(v),
            NodeOutput::Eval(e) => score_sentence(&e.metrics),
            NodeOutput::Norm => "Colonnes mises à la même échelle.".into(),
            NodeOutput::OneHot { columns: 0, .. } => "Aucune colonne de texte : les données passent telles quelles.".into(),
            NodeOutput::OneHot { columns, added, skipped } => one_hot_sentence(*columns, *added, *skipped),
            NodeOutput::Impute { filled: 0 } => "Aucune case vide : les données passent telles quelles.".into(),
            NodeOutput::Impute { filled } => format!("{} cases vides complétées.", fmt::int(*filled)),
        };
        let mut info = column![].spacing(6);
        if let NodeOutput::Validation(v) = out {
            info = info.push(text(v.score()).size(26).font(BOLD).color(style::COPPER));
        }
        info = info.push(text(sentence).size(14));
        if let NodeOutput::Validation(v) = out {
            info = info.push(gap(4.0)).push(fold_table(v));
        }
        if let NodeOutput::Search(sr) = out {
            info = info.push(gap(4.0)).push(search_table(sr, 8, "page Résultats"));
        }
        if app.dirty {
            info = info.push(text("Les réglages ont été modifiés depuis : relancez l'entraînement.").size(12).color(style::COPPER));
        }
        body = body.push(container(info).padding([12, 14]).width(Fill).style(style::soft_card));
    }

    let footer: El = if has_draft {
        column![
            row![
                pill_wide("Réinitialiser", Pill::Outline).on_press(Message::ResetDraft),
                pill_wide("Appliquer", Pill::Dark).on_press(Message::ApplyDraft),
            ]
            .spacing(10),
            row![
                button(text("Dupliquer").size(13)).padding(0).style(style::btn_link).on_press(Message::Duplicate),
                fill_x(),
                button(text("Supprimer le bloc").size(13)).padding(0).style(style::btn_link).on_press(Message::DeleteSelected),
            ],
        ]
        .spacing(14)
        .into()
    } else {
        row![
            pill_wide("Dupliquer", Pill::Outline).on_press(Message::Duplicate),
            pill_wide("Supprimer", Pill::Dark).on_press(Message::DeleteSelected),
        ]
        .spacing(10)
        .into()
    };
    panel(node.kind.category().label(), node.kind.title().into(), String::new(), body.into(), Some(footer))
}

/// Réglages d'un modèle à passes : vitesse, passes, arrêt automatique et, pour une
/// ridge, la pénalité.
fn training_settings<'a>(d: &'a Draft, ridge: bool, mut body: iced::widget::Column<'a, Message>) -> iced::widget::Column<'a, Message> {
    let lr_i = fmt::parse(&d.lr).map_or(6, lr_index);
    body = body
        .push(field("Réglages"))
        .push(text("Learning rate").size(13).color(style::MUTED))
        .push(text_input("0,01", &d.lr).on_input(Message::DraftLr).padding(10).size(14).style(style::input))
        .push(
            slider(0.0..=(LRS.len() - 1) as f32, lr_i as f32, |v| Message::DraftLrIndex(v.round() as usize))
                .step(1.0_f32)
                .style(style::range),
        )
        .push(text("Trop élevé, l'apprentissage devient instable ; trop faible, il est lent.").size(12).color(style::MUTED))
        .push(gap(6.0))
        .push(text("Epochs max").size(13).color(style::MUTED))
        .push(text_input("1000", &d.epochs).on_input(Message::DraftEpochs).padding(10).size(14).style(style::input))
        .push(gap(6.0))
        .push(row![
            text("Early stopping").size(14),
            fill_x(),
            toggler(d.early_stop).on_toggle(Message::DraftEarlyStop).size(20).style(style::switch)
        ]);
    if d.early_stop {
        body = body
            .push(text("Seuil d'arrêt").size(13).color(style::MUTED))
            .push(text_input("1e-6", &d.tol).on_input(Message::DraftTol).padding(10).size(14).style(style::input))
            .push(text("L'entraînement s'arrête automatiquement lorsque l'erreur diminue de moins que ce seuil.").size(12).color(style::MUTED));
    }
    if ridge {
        body = body
            .push(gap(6.0))
            .push(text("Alpha (pénalité L2)").size(13).color(style::MUTED))
            .push(text_input("1", &d.alpha).on_input(Message::DraftAlpha).padding(10).size(14).style(style::input))
            .push(
                text("0 : régression multiple classique ; plus elle est forte, plus les poids restent petits. Learning rate × alpha doit rester sous 1, sinon l'apprentissage diverge.")
                    .size(12)
                    .color(style::MUTED),
            );
    }
    body
}

/// Réglage des plus proches voisins.
fn neighbors_settings<'a>(d: &'a Draft, mut body: iced::widget::Column<'a, Message>) -> iced::widget::Column<'a, Message> {
    let k = d.k.trim().parse::<usize>().unwrap_or(5).clamp(1, 25);
    body = body
        .push(field("Réglages"))
        .push(text("Nombre de voisins (k)").size(13).color(style::MUTED))
        .push(text_input("5", &d.k).on_input(Message::DraftK).padding(10).size(14).style(style::input))
        .push(slider(1.0..=25.0, k as f32, |v| Message::DraftK((v.round() as usize).to_string())).step(1.0_f32).style(style::range))
        .push(
            text("Peu de voisins : le modèle colle aux cas particuliers ; beaucoup : il lisse les décisions. Un nombre impair évite les égalités.")
                .size(12)
                .color(style::MUTED),
        );
    body
}

/// Réglages d'un arbre de décision.
fn tree_settings<'a>(d: &'a Draft, mut body: iced::widget::Column<'a, Message>) -> iced::widget::Column<'a, Message> {
    body = body.push(field("Réglages"));
    if !d.deep {
        let depth = d.max_depth.trim().parse::<usize>().unwrap_or(4).clamp(1, 15);
        body = body
            .push(text("Profondeur maximale").size(13).color(style::MUTED))
            .push(text_input("4", &d.max_depth).on_input(Message::DraftMaxDepth).padding(10).size(14).style(style::input))
            .push(slider(1.0..=15.0, depth as f32, |v| Message::DraftMaxDepth((v.round() as usize).to_string())).step(1.0_f32).style(style::range));
    }
    body.push(row![text("Sans limite de profondeur").size(14), fill_x(), toggler(d.deep).on_toggle(Message::DraftDeep).size(20).style(style::switch)])
        .push(
            text("Le nombre de questions posées avant de répondre. Trop : l'arbre apprend par cœur les lignes d'apprentissage ; trop peu : il reste grossier.")
                .size(12)
                .color(style::MUTED),
        )
        .push(gap(6.0))
        .push(text("Lignes minimum pour découper un groupe").size(13).color(style::MUTED))
        .push(text_input("2", &d.min_split).on_input(Message::DraftMinSplit).padding(10).size(14).style(style::input))
        .push(text("Plus ce nombre est grand, moins l'arbre s'attache aux cas particuliers.").size(12).color(style::MUTED))
}

fn results_inspector<'a>(app: &'a App, node: &'a Node, e: &'a EvalOut) -> El<'a> {
    let model = app.fresh_result().and_then(|r| r.model(e.model));
    let (big, caption) = match e.metrics {
        Metrics::Regression { r2, .. } => (pct(r2), "des différences expliquées"),
        Metrics::Classification { accuracy, .. } => (pct(accuracy), "de bonnes réponses"),
    };
    let mut body = column![
        container(column![text(big).size(30).font(BOLD).color(style::COPPER), text(caption).size(13).color(style::MUTED)].spacing(2))
            .padding([14, 16])
            .width(Fill)
            .style(style::rounded_fill(style::COPPER_SOFT, 12.0)),
        text(format!("sur {} lignes que le modèle n'avait jamais vues", fmt::int(e.y_true.len()))).size(12).color(style::MUTED),
        gap(6.0),
    ]
    .spacing(6);
    for (name, value) in e.metrics.all() {
        body = body.push(kv(name, val(value)));
    }
    if let Some(m) = model {
        body = match (&m.neighbors, &m.tree) {
            (Some(n), _) => body.push(kv("Voisins (k)", val(n.k.to_string()))),
            (_, Some(t)) => body.push(kv("Profondeur de l'arbre", val(t.depth().to_string()))),
            _ => body.push(kv("Epochs", val(fmt::int(m.epochs)))),
        };
    }
    if let Some(sr) = app.fresh_result().and_then(|r| r.search(e.model)) {
        body = body
            .push(gap(6.0))
            .push(field("Réglages retenus par la recherche"))
            .push(text(sr.best_params()).size(13))
            .push(text(format!("{} en validation croisée : {}", scoring_label(sr.report.scoring), score_text(sr.report.scoring, sr.report.best_score))).size(12).color(style::MUTED));
    }
    body = body.push(gap(10.0)).push(field(prediction_title(e))).push(prediction_chart(e, String::new(), 200.0));
    if let Some(m) = model.filter(|m| m.has_weights()) {
        body = body.push(gap(10.0)).push(field("Ce qui compte le plus")).push(weight_bars(m, false));
        let note = if m.scaling.is_some() { "Poids calculés sur des colonnes mises à la même échelle." } else { "Poids calculés sur les colonnes brutes." };
        body = body.push(text(note).size(12).color(style::MUTED));
    }
    let footer = column![
        pill_wide("Exporter le modèle", Pill::Dark).on_press(Message::ExportModel),
        pill_wide("Copier le rapport", Pill::Outline).on_press(Message::CopyReport),
    ]
    .spacing(8);
    panel("Résultat", node.kind.title().into(), String::new(), body.into(), Some(footer.into()))
}

fn overview_inspector(app: &App) -> El<'_> {
    let mut body = column![].spacing(6);
    if app.graph.nodes.is_empty() {
        body = body.push(field("Pour commencer")).push(gap(2.0));
        for (i, step) in [
            "Choisissez un fichier CSV.",
            "Cliquez sur la colonne que vous voulez prédire.",
            "Forge Lab ajoute les blocs, les relie et entraîne le modèle.",
        ]
        .into_iter()
        .enumerate()
        {
            body = body.push(
                row![text(format!("{}", i + 1)).size(14).font(BOLD).color(style::COPPER).width(16), text(step).size(14)]
                    .spacing(10)
                    .padding([6, 0]),
            );
        }
        if let Some(recent) = recent_projects(app) {
            body = body.push(gap(14.0)).push(recent);
        }
        body = body
            .push(gap(8.0))
            .push(muted("Vous préférez construire vous-même ? Glissez les blocs depuis la liste de gauche, puis reliez leurs points."))
            .push(gap(4.0))
            .push(muted("Ctrl+O ouvre un projet .forge."));
    } else {
        body = body.push(field("Vérification"));
        let issues = if app.guiding() { vec!["Il reste à choisir ce que vous voulez prédire".to_string()] } else { app.issues() };
        if issues.is_empty() {
            body = body.push(kv("Tous les blocs sont reliés", text("✓").size(15).color(style::INK)));
        }
        for issue in issues.iter().take(10) {
            body = body.push(column![
                row![dot(style::COPPER, 6.0), text(issue.clone()).size(14)].spacing(10).align_y(Alignment::Center).padding([9, 0]),
                hline()
            ]);
        }
        let evaluated = app.model_out().zip(app.eval_out());
        let validations = app.validations();
        let has_results = evaluated.is_some() || !validations.is_empty();
        if has_results {
            body = body.push(gap(12.0)).push(field("Dernier entraînement"));
        }
        if let Some((m, e)) = evaluated {
            body = body.push(
                container(column![text(score_sentence(&e.metrics)).size(14).font(BOLD), text(training_sentence(m)).size(13).color(style::MUTED)].spacing(6))
                    .padding([12, 14])
                    .width(Fill)
                    .style(style::soft_card),
            );
        }
        for (_, v) in validations {
            body = body.push(
                container(column![text(format!("Validation croisée : {}", v.score())).size(14).font(BOLD), text(validation_sentence(v)).size(13).color(style::MUTED)].spacing(6))
                    .padding([12, 14])
                    .width(Fill)
                    .style(style::soft_card),
            );
        }
        if has_results {
            body = body
                .push(gap(4.0))
                .push(pill_wide("Voir les résultats", Pill::Dark).on_press(Message::Nav(Page::Resultats)));
        }
        body = body.push(gap(12.0)).push(muted("Cliquez sur un bloc pour le configurer. Faites glisser depuis un point de sortie pour le relier."));
    }
    let n = app.graph.nodes.len();
    panel(
        "Projet",
        app.project_name(),
        format!("{n} bloc{}", if n > 1 { "s" } else { "" }),
        body.into(),
        Some(text("Ctrl+Entrée : entraîner · Ctrl+S : enregistrer · Ctrl+O : ouvrir · Suppr : supprimer le bloc · / : rechercher").size(12).color(style::MUTED).into()),
    )
}

/// Ce qui compte le plus : une barre par colonne, la plus forte en cuivre.
/// `plain` : nom joli et effet en mots ; sinon nom brut et poids chiffré.
fn weight_bars<'a>(m: &ModelOut, plain: bool) -> El<'a> {
    let mut items: Vec<(String, f32)> = m
        .features
        .iter()
        .map(|f| if plain { pretty(f) } else { f.clone() })
        .zip(m.weights.iter().copied())
        .collect();
    items.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    let max = items.first().map_or(1.0, |i| i.1.abs()).max(1e-9);

    let mut col = column![].spacing(12);
    for (i, (name, w)) in items.into_iter().enumerate() {
        let a = ((w.abs() / max) * 1000.0).round().clamp(14.0, 1000.0) as u16;
        let color = if i == 0 { style::COPPER } else { style::INK };
        let mut bar = row![container(Space::new()).width(FillPortion(a)).height(6).style(style::rounded_fill(color, 3.0))];
        if a < 1000 {
            bar = bar.push(Space::new().width(FillPortion(1000 - a)));
        }
        let right: El = if plain {
            let effect = match (m.is_classifier(), w >= 0.0) {
                (false, true) => "augmente",
                (false, false) => "diminue",
                (true, true) => "favorise « oui »",
                (true, false) => "favorise « non »",
            };
            text(effect).size(12).color(style::MUTED).width(100).align_x(Horizontal::Right).into()
        } else {
            val(fmt::num(w, 2)).width(56).align_x(Horizontal::Right).into()
        };
        col = col.push(
            row![
                text(name).size(if plain { 14 } else { 12 }).width(if plain { FillPortion(4) } else { Length::Fixed(110.0) }),
                container(bar).width(if plain { FillPortion(5) } else { Length::Fill }).style(style::rounded_fill(style::SURFACE, 3.0)),
                right,
            ]
            .spacing(12)
            .align_y(Alignment::Center),
        );
    }
    col.into()
}

/// Titre du graphique de prédictions, selon le type de modèle.
fn prediction_title(e: &EvalOut) -> &'static str {
    match e.metrics {
        Metrics::Regression { .. } => "Prédit contre réel",
        Metrics::Classification { .. } => "Bonnes et mauvaises réponses",
    }
}

/// Nuage réel/prédit pour un nombre, tableau des bonnes réponses pour un oui/non.
fn prediction_chart<'a>(e: &'a EvalOut, unit: String, height: f32) -> El<'a> {
    match e.metrics {
        Metrics::Regression { .. } => canvas(ScatterChart { y_true: &e.y_true, y_pred: &e.y_pred, unit }).width(Fill).height(height).into(),
        Metrics::Classification { .. } => canvas(ConfusionChart { m: e.confusion() }).width(Fill).height(height).into(),
    }
}

// ---------- page Résultats ----------

/// Mise en page des pages : contenu à gauche, carte d'actions à droite, tout défile.
fn page_frame<'a>(main: impl Into<El<'a>>, side: El<'a>) -> El<'a> {
    scrollable(
        row![container(main).width(Fill), container(side).padding(24).width(340).style(style::soft_card)]
            .spacing(32)
            .padding(Padding { top: 32.0, right: 40.0, bottom: 40.0, left: 40.0 }),
    )
    .height(Fill)
    .into()
}

/// Une valeur prédite ou réelle, lisible : « 312 », « oui », « oui (82 %) ».
fn shown(v: f32, classifier: bool, predicted: bool) -> String {
    if classifier {
        let yes = if v >= 0.5 { "oui" } else { "non" };
        if predicted && v.fract() != 0.0 { format!("{yes} ({} %)", fmt::num(v.max(1.0 - v) * 100.0, 0)) } else { yes.into() }
    } else {
        fmt::num(v, if v.abs() >= 100.0 { 0 } else { 1 })
    }
}

/// Plus proches voisins : les classes placées sur deux colonnes au choix.
fn knn_plane<'a>(app: &App, m: &'a ModelOut, e: &'a EvalOut) -> Option<El<'a>> {
    let n = m.neighbors.as_ref()?;
    let dims = m.features.len();
    if dims < 2 || e.x_test.len() != e.y_true.len() {
        return None;
    }
    let (mut ax, mut ay) = app.knn_axes;
    if ax >= dims {
        ax = 0;
    }
    if ay >= dims || ay == ax {
        ay = if ax == 0 { 1 } else { 0 };
    }
    let pick = |label: &'static str, i: usize, on: fn(String) -> Message| {
        column![
            text(label).size(12).color(style::MUTED),
            pick_list(m.features.clone(), Some(m.features[i].clone()), on).padding([6, 10]).text_size(13).style(style::select),
        ]
        .spacing(4)
    };
    let swatch = |color: Color| container(Space::new().width(10).height(10)).style(style::rounded_fill(color, 5.0));
    let legend = row![
        swatch(style::INK),
        muted("non").size(12),
        swatch(style::COPPER),
        muted("oui").size(12),
        container(Space::new().width(12).height(12)).style(|_| container::Style {
            border: iced::Border { color: style::INK, width: 1.5, radius: 6.0.into() },
            ..container::Style::default()
        }),
        muted("mal prédit").size(12),
    ]
    .spacing(6)
    .align_y(Alignment::Center);
    let note = if dims > 2 {
        "Fond : la réponse du modèle en chaque point du plan, les autres colonnes tenues à leur moyenne. Gros points : lignes de vérification, couleur de leur réponse réelle ; petits points : lignes d'apprentissage."
    } else {
        "Fond : la réponse du modèle en chaque point du plan. Gros points : lignes de vérification, couleur de leur réponse réelle ; petits points : lignes d'apprentissage."
    };
    Some(
        column![
            row![text("Les classes sur deux colonnes").size(13).font(BOLD), fill_x(), legend].align_y(Alignment::Center),
            row![pick("Abscisse", ax, Message::KnnAxisX), pick("Ordonnée", ay, Message::KnnAxisY)].spacing(12),
            canvas(KnnPlaneChart {
                neighbors: n,
                x_test: &e.x_test,
                y_true: &e.y_true,
                y_pred: &e.y_pred,
                axes: (ax, ay),
                names: (&m.features[ax], &m.features[ay]),
                scaling: m.scaling.as_ref(),
            })
            .width(Fill)
            .height(320),
            text(note).size(12).color(style::MUTED),
        ]
        .spacing(10)
        .into(),
    )
}

/// Plus proches voisins : bonnes réponses selon le nombre de voisins, avec sa légende.
fn knn_curve(e: &EvalOut) -> Option<El<'_>> {
    let c = e.k_curve.as_ref()?;
    let best = c.test.iter().enumerate().fold(0, |b, (i, v)| if *v > c.test[b] { i } else { b });
    let pct = |v: f32| format!("{} %", (v * 100.0).round());
    let advice = match c.test.get(c.k.saturating_sub(1)) {
        Some(&now) if best + 1 != c.k && c.test[best] - now >= 0.01 => format!(
            "Avec {} voisins, le modèle atteindrait {} de bonnes réponses en vérification, contre {} avec {} aujourd'hui.",
            best + 1,
            pct(c.test[best]),
            pct(now),
            c.k
        ),
        Some(_) => format!("Avec {} voisins, le modèle est au mieux de ce que permettent ces données.", c.k),
        None => format!("Courbe tracée de 1 à {} voisins.", c.test.len()),
    };
    Some(
        column![
            row![
                text("Bonnes réponses selon le nombre de voisins").size(13).font(BOLD),
                fill_x(),
                muted("trait plein : vérification · pointillé : apprentissage").size(12)
            ]
            .align_y(Alignment::Center),
            canvas(KCurveChart { train: &c.train, test: &c.test, k: c.k }).width(Fill).height(200),
            text(advice).size(13).color(style::MUTED),
        ]
        .spacing(10)
        .into(),
    )
}

/// Nombre de groupes finaux d'un arbre.
fn leaves(t: &DecisionTree) -> usize {
    t.nodes().iter().filter(|n| n.split.is_none()).count()
}

/// « Au plus 4 questions mènent chaque ligne vers l'un des 12 groupes de l'arbre. »
pub fn tree_sentence(t: &DecisionTree) -> String {
    match t.depth() {
        0 => "L'arbre ne pose aucune question : il répond la même chose pour toutes les lignes.".into(),
        1 => "Une seule question répartit les lignes en 2 groupes.".into(),
        d => format!("Au plus {d} questions mènent chaque ligne vers l'un des {} groupes de l'arbre.", fmt::int(leaves(t))),
    }
}

/// Réponse d'un groupe : « 62 % de oui » ou « ≈ 210,4 ».
fn group_answer(value: f32, classifier: bool) -> String {
    if classifier { format!("{} % de oui", fmt::num(value * 100.0, 0)) } else { format!("≈ {}", fmt::compact(value, 1)) }
}

/// Assez de décimales pour distinguer la valeur du seuil. Égaux à l'arrondi de
/// « Normaliser » près, ils s'écrivent pareil, avec 2 décimales au plus.
fn value_and_threshold(value: f32, threshold: f32) -> (String, String) {
    let write = |v: f32, d: usize| {
        let s = if d == 2 { fmt::compact(v, d) } else { fmt::num(v, d) };
        if s.contains(',') && !s.contains('e') { s.trim_end_matches('0').trim_end_matches(',').to_string() } else { s }
    };
    let same = (value - threshold).abs() <= 1e-5 * value.abs().max(threshold.abs());
    let digits = (2..=6).find(|&d| same || write(value, d) != write(threshold, d)).unwrap_or(6);
    (write(value, digits), write(threshold, digits))
}

/// Un seuil seul : jusqu'à quatre décimales s'il est petit.
fn threshold_text(t: f32) -> String {
    if t != 0.0 && t.abs() < 0.1 { fmt::short((t * 1e4).round() / 1e4) } else { value_and_threshold(t, t).1 }
}

/// Niveaux de questions dessinés : au-delà, les cases seraient illisibles.
const TREE_LEVELS: usize = 3;

/// Les cases du haut de l'arbre, la racine en premier. Les groupes du bas sont répartis à
/// intervalles réguliers, et chaque question est centrée au-dessus de ses deux réponses.
fn tree_boxes(m: &ModelOut, levels: usize) -> Vec<TreeBox> {
    let Some(tree) = &m.tree else { return Vec::new() };
    // nœud et niveau de chaque case ; un enfant vient toujours après son parent
    let (mut drawn, mut boxes) = (vec![(0, 0)], Vec::<TreeBox>::new());
    while let Some(&(id, level)) = drawn.get(boxes.len()) {
        let node = &tree.nodes()[id];
        let children = node.split.as_ref().filter(|_| level < levels).map(|s| {
            drawn.extend([(s.left, level + 1), (s.right, level + 1)]);
            (drawn.len() - 2, drawn.len() - 1)
        });
        boxes.push(TreeBox {
            x: 0.0,
            level,
            question: node.split.as_ref().map(|s| (m.features.get(s.feature).cloned().unwrap_or_default(), threshold_text(m.threshold(s)))),
            answer: group_answer(node.value, m.is_classifier()),
            rows: fmt::count(node.n_samples, "ligne"),
            children,
        });
    }
    let bottom = boxes.iter().filter(|b| b.children.is_none()).count() as f32;
    // les cases du bas, de gauche à droite
    let (mut todo, mut slot) = (vec![0], 0.0);
    while let Some(i) = todo.pop() {
        match boxes[i].children {
            Some((left, right)) => todo.extend([right, left]),
            None => {
                boxes[i].x = (slot + 0.5) / bottom;
                slot += 1.0;
            }
        }
    }
    for i in (0..boxes.len()).rev() {
        if let Some((left, right)) = boxes[i].children {
            boxes[i].x = (boxes[left].x + boxes[right].x) / 2.0;
        }
    }
    boxes
}

/// Le haut de l'arbre en liste à puces, pour le rapport.
pub fn tree_outline(m: &ModelOut) -> String {
    let boxes = tree_boxes(m, TREE_LEVELS);
    let mut s = String::new();
    let mut todo = vec![(0, String::new())];
    while let Some((i, answer)) = todo.pop() {
        let Some(b) = boxes.get(i) else { break };
        if !answer.is_empty() {
            let more = if b.question.is_some() && b.children.is_none() { " …" } else { "" };
            s += &format!("{}- {answer} : {} ({}){more}\n", "  ".repeat(b.level - 1), b.answer, b.rows);
        }
        if let (Some((name, t)), Some((left, right))) = (&b.question, b.children) {
            todo.extend([(right, format!("{name} > {t}")), (left, format!("{name} ≤ {t}"))]);
        }
    }
    s
}

/// Le schéma de l'arbre, sur toute la largeur.
fn tree_card<'a>(m: &ModelOut) -> Option<El<'a>> {
    let depth = m.tree.as_ref()?.depth();
    if depth == 0 {
        return None;
    }
    let mut boxes = tree_boxes(m, TREE_LEVELS);
    for (name, _) in boxes.iter_mut().filter_map(|b| b.question.as_mut()) {
        *name = pretty(name);
    }
    let mut note = "À gauche, les lignes sous le seuil (≤) ; à droite, celles au-dessus (>). En orange, les groupes qui donnent la réponse.".to_string();
    if depth > TREE_LEVELS {
        note += &format!(" Seuls les {TREE_LEVELS} premiers niveaux de questions sur {depth} sont dessinés.");
    }
    let height = tree_height(&boxes);
    Some(card(
        column![
            column![section("L'arbre de décision"), text(note).size(12).color(style::MUTED)].spacing(2),
            canvas(TreeChart { boxes }).width(Fill).height(height),
        ]
        .spacing(18),
    ).into())
}

/// Score selon la profondeur : montre quand l'arbre se met à apprendre par cœur.
fn depth_curve(e: &EvalOut, classifier: bool) -> Option<El<'_>> {
    let c = e.depth_curve.as_ref()?;
    let title = if classifier { "Bonnes réponses selon la profondeur" } else { "Part expliquée selon la profondeur" };
    Some(
        column![
            text(title).size(13).font(BOLD),
            muted("trait plein : vérification · pointillé : apprentissage").size(12),
            canvas(KCurveChart { train: &c.train, test: &c.test, k: c.k }).width(Fill).height(200),
            text(depth_advice(c)).size(13).color(style::MUTED),
        ]
        .spacing(8)
        .into(),
    )
}

fn depth_advice(c: &KCurve) -> String {
    let pct = |v: f32| format!("{}\u{a0}%", (v * 100.0).round());
    // à score égal, l'arbre le plus court
    let best = c.test.iter().enumerate().fold(0, |b, (i, v)| if *v > c.test[b] { i } else { b });
    let Some(&now) = c.test.get(c.k.saturating_sub(1)) else { return String::new() };
    if c.test[best] - now < 0.01 {
        return format!("À la profondeur {}, l'arbre est au mieux (à 1 point près) de ce que permettent ces données.", c.k);
    }
    let gain = format!("À la profondeur {}, l'arbre atteindrait {} en vérification, contre {} aujourd'hui", best + 1, pct(c.test[best]), pct(now));
    if best + 1 < c.k {
        format!("{gain} : au-delà, il apprend par cœur les lignes d'apprentissage.")
    } else {
        format!("{gain} : il lui manque des questions.")
    }
}

/// Courbe ROC d'un classifieur et ce que veut dire son aire.
fn roc_card(e: &EvalOut) -> Option<El<'_>> {
    let roc = e.roc.as_ref()?;
    let [[tn, fp], [fn_, tp]] = e.confusion();
    let (fpr, tpr) = (fp as f32 / (fp + tn).max(1) as f32, tp as f32 / (tp + fn_).max(1) as f32);
    let auc = roc.auc();
    let verdict = if auc >= 0.9 {
        "Le modèle distingue très bien les « oui » des « non »."
    } else if auc >= 0.75 {
        "Le modèle distingue bien les « oui » des « non »."
    } else if auc >= 0.6 {
        "Le modèle distingue un peu les « oui » des « non »."
    } else if auc >= 0.4 {
        "Le modèle ne fait guère mieux que le hasard pour classer les lignes."
    } else {
        "Le modèle classe les lignes à l'envers : les « non » reçoivent souvent une probabilité plus élevée que les « oui »."
    };
    let explain = column![
        text(fmt::num(auc, 3)).size(26).font(BOLD).color(style::COPPER),
        muted("aire sous la courbe (AUC) : 1 = parfait, 0,5 = hasard").size(12),
        gap(4.0),
        text(verdict).size(14),
        text(format!("Pour un « oui » et un « non » tirés au hasard, le « oui » reçoit la probabilité la plus élevée dans {} des cas.", pct(auc)))
            .size(13)
            .color(style::MUTED),
        text(format!("Point orange : le seuil actuel de 50 % retrouve {} des « oui », avec {} de fausses alertes parmi les « non ».", pct(tpr), pct(fpr)))
            .size(13)
            .color(style::MUTED),
    ]
    .spacing(8);
    Some(
        card(
            column![
                row![section("Courbe ROC"), fill_x(), muted("pointillé : réponses au hasard").size(12)].align_y(Alignment::Center),
                row![canvas(RocChart { points: &roc.points, current: (fpr, tpr) }).width(FillPortion(3)).height(280), container(explain).width(FillPortion(2))]
                    .spacing(24)
                    .align_y(Alignment::Center),
            ]
            .spacing(12),
        )
        .into(),
    )
}

// ---------- optimiser les paramètres ----------

/// Réglages d'« Optimiser les paramètres » dans l'inspecteur : modèle, valeurs à
/// essayer (texte libre + jeux tout prêts), plis, mesure, et le nombre d'entraînements.
fn grid_search_settings<'a>(app: &'a App, node: &'a Node, mut body: iced::widget::Column<'a, Message>) -> iced::widget::Column<'a, Message> {
    let d = &app.draft;
    let model = d.search_model;
    let classifier = model.is_classifier();
    let grid = d.grid();

    // une liste de valeurs : le champ, puis ce qui a été compris ou ce qui ne va pas
    fn list_field<'a>(label: &'a str, placeholder: &'a str, value: &'a str, on: fn(String) -> Message, parsed: Result<Vec<String>, String>) -> El<'a> {
        let note = match parsed {
            Ok(v) => text(format!("{} valeur{} : {}", v.len(), if v.len() > 1 { "s" } else { "" }, v.join(" · "))).size(12).color(style::MUTED),
            Err(e) => text(e).size(12).color(style::COPPER),
        };
        column![
            text(label).size(13).color(style::MUTED),
            text_input(placeholder, value).on_input(on).padding(10).size(14).style(style::input),
            note
        ]
        .spacing(4)
        .into()
    }
    let floats = |r: &Result<Vec<f32>, String>| r.clone().map(|v| v.iter().map(|x| fmt::exact(*x)).collect());
    let ints = |r: &Result<Vec<usize>, String>| r.clone().map(|v| v.iter().map(|x| fmt::int(*x)).collect());

    let mut presets = row![].spacing(6);
    for p in Preset::ALL {
        presets = presets.push(button(text(p.label()).size(12)).padding([4, 10]).style(style::btn_outline).on_press(Message::DraftPreset(p)));
    }

    body = body
        .push(field("Modèle à optimiser"))
        .push(pick_list(SearchModel::ALL, Some(model), Message::DraftSearchModel).padding(10).width(Fill).style(style::select))
        .push(gap(6.0))
        .push(field("Valeurs à essayer"))
        .push(presets);
    if matches!(model, SearchModel::Ridge | SearchModel::Logistic) {
        body = body
            .push(list_field("Learning rates", "0,01 ; 0,1", &d.grid_lr, Message::DraftGridLr, floats(&grid.lr)))
            .push(list_field("Epochs", "500 ; 1000", &d.grid_epochs, Message::DraftGridEpochs, ints(&grid.epochs)));
    }
    if model == SearchModel::Ridge {
        body = body.push(list_field("Alphas (pénalité L2)", "0 ; 0,1 ; 1", &d.grid_alpha, Message::DraftGridAlpha, floats(&grid.alpha)));
    }
    if model == SearchModel::Knn {
        body = body.push(list_field("Valeurs de k", "1 ; 3 ; 5", &d.grid_k, Message::DraftGridK, ints(&grid.k)));
    }
    if model.is_tree() {
        body = body
            .push(list_field("Profondeurs maximales", "2 ; 4 ; 8", &d.grid_depth, Message::DraftGridDepth, ints(&grid.depth)))
            .push(list_field("Lignes minimum pour découper un groupe", "2 ; 10", &d.grid_split, Message::DraftGridSplit, ints(&grid.split)));
    }
    body = body.push(
        text("Séparez les valeurs par des points-virgules, avec la virgule décimale (0,01 ; 0,1 ; 1), ou par des virgules avec le point décimal (0.01, 0.1, 1). Chaque combinaison de valeurs est essayée.")
            .size(12)
            .color(style::MUTED),
    );

    let splits = d.n_splits;
    body = fold_settings(
        d,
        "Les lignes d'apprentissage sont partagées en plis : chaque combinaison est entraînée une fois par pli, sur les autres plis, puis notée sur le pli mis de côté.",
        "Mesure à optimiser",
        body,
    );

    // le nombre d'entraînements, en direct
    let count: El = match grid.combinations(model) {
        Some(c) => {
            let total = c * splits;
            let mut col = column![
                text(format!("{} × {splits} plis = {} entraînements", fmt::count(c, "combinaison"), fmt::int(total)))
                    .size(14)
                    .font(BOLD),
                text("puis 1 ré-entraînement du meilleur réglage sur toutes les lignes d'apprentissage").size(12).color(style::MUTED),
            ]
            .spacing(2);
            if total > 500 {
                col = col.push(text("C'est beaucoup : la recherche risque d'être longue. Retirez des valeurs ou réduisez les plis.").size(12).color(style::COPPER));
            }
            container(col).padding([12, 14]).width(Fill).style(style::rounded_fill(style::COPPER_SOFT, 10.0)).into()
        }
        None => container(text("Corrigez les valeurs signalées pour voir le nombre d'entraînements.").size(13).color(style::COPPER))
            .padding([12, 14])
            .width(Fill)
            .style(style::soft_card)
            .into(),
    };
    body = body.push(gap(4.0)).push(count);

    let mut hint = String::from(
        "À placer après « Séparer », sur x_train / y_train. Les lignes de vérification restent pour « Évaluer » : elles ne servent ni à entraîner ni à choisir le réglage.",
    );
    hint.push_str(folds_note(app, node.id));
    if classifier {
        hint.push_str(BINARY_NOTE);
    }
    body.push(gap(4.0)).push(container(text(hint).size(13)).padding([12, 14]).width(Fill).style(style::soft_card))
}

/// Comment la préparation en amont se combine aux plis.
fn folds_note(app: &App, id: usize) -> &'static str {
    let prep = app.graph.fold_prep(id).is_some();
    let normalized = app.graph.normalizer_of(id, ml::pipelines::block::X).is_some();
    // un arbre compare chaque colonne à un seuil : lui conseiller « Normaliser » serait inutile
    if app.draft.search_model.is_tree() && !normalized {
        return if prep {
            " « Compléter les manques » est recalculé dans chaque pli, sur ses lignes d'apprentissage seulement."
        } else {
            ""
        };
    }
    match (prep, normalized) {
        (true, true) => " « Normaliser » et « Compléter les manques » sont recalculés dans chaque pli, sur ses lignes d'apprentissage seulement : le pli noté n'influence pas la préparation.",
        (true, false) => " « Compléter les manques » est recalculé dans chaque pli, sur ses lignes d'apprentissage seulement. Ajoutez « Normaliser » en amont pour des résultats plus stables.",
        _ => " Ajoutez « Normaliser » en amont pour des résultats plus stables.",
    }
}

const BINARY_NOTE: &str = " La colonne à prédire doit valoir 0 ou 1.";

/// Plis, découpage et mesure : réglages communs à « Optimiser les paramètres » et
/// « Validation croisée ». `explain` : ce qui est entraîné et noté à chaque pli.
fn fold_settings<'a>(d: &'a Draft, explain: &'a str, score_title: &'a str, body: iced::widget::Column<'a, Message>) -> iced::widget::Column<'a, Message> {
    let classifier = d.search_model.is_classifier();
    body.push(gap(6.0))
        .push(row![field("Plis de validation croisée"), fill_x(), val(d.n_splits.to_string())])
        .push(slider(2.0..=10.0, d.n_splits as f32, |v| Message::DraftSplits(v.round() as usize)).step(1.0_f32).style(style::range))
        .push(text(explain).size(12).color(style::MUTED))
        .push(gap(6.0))
        .push(field("Découpage"))
        .push(
            pick_list(
                SplitChoice::for_task(classifier).into_iter().map(|choice| SplitOption { choice, classifier }).collect::<Vec<_>>(),
                Some(SplitOption { choice: d.split, classifier }),
                |o| Message::DraftSplit(o.choice),
            )
            .padding(10)
            .width(Fill)
            .style(style::select),
        )
        .push(text(d.split.sentence(classifier)).size(12).color(style::MUTED))
        .push(gap(6.0))
        .push(field(score_title))
        .push(
            pick_list(
                ScoreChoice::for_task(classifier).into_iter().map(|choice| ScoreOption { choice, classifier }).collect::<Vec<_>>(),
                Some(ScoreOption { choice: d.scoring, classifier }),
                |o| Message::DraftScoring(o.choice),
            )
            .padding(10)
            .width(Fill)
            .style(style::select),
        )
}

/// Réglages de « Validation croisée » : un modèle et ses réglages, puis les plis.
fn cross_validation_settings<'a>(app: &'a App, node: &'a Node, mut body: iced::widget::Column<'a, Message>) -> iced::widget::Column<'a, Message> {
    let d = &app.draft;
    let model = d.search_model;
    body = body
        .push(field("Modèle à noter"))
        .push(pick_list(SearchModel::ALL, Some(model), Message::DraftSearchModel).padding(10).width(Fill).style(style::select))
        .push(gap(6.0));
    body = match model {
        SearchModel::Knn => neighbors_settings(d, body),
        m if m.is_tree() => tree_settings(d, body),
        _ => training_settings(d, model == SearchModel::Ridge, body),
    };
    body = fold_settings(
        d,
        "Les lignes reçues sont partagées en plis : le modèle est entraîné une fois par pli, sur les autres plis, puis noté sur le pli mis de côté.",
        "Mesure",
        body,
    );
    let mut hint = String::from(
        "Pour comparer des réglages, placez ce bloc après « Séparer », sur x_train / y_train : les lignes de vérification restent pour « Évaluer ». Pour simplement estimer un score, reliez-le directement à toutes les lignes.",
    );
    hint.push_str(folds_note(app, node.id));
    if model.is_classifier() {
        hint.push_str(BINARY_NOTE);
    }
    body.push(gap(4.0)).push(container(text(hint).size(13)).padding([12, 14]).width(Fill).style(style::soft_card))
}

/// « Bonnes réponses, moyenne ± écart-type sur 5 plis stratifiés. »
fn validation_sentence(v: &ValidationOut) -> String {
    let r = &v.report;
    let mut s = format!("{}, moyenne ± écart-type", scoring_label(r.scoring));
    match v.cut() {
        Some(cut) => s.push_str(&format!(". {cut}")),
        None => s.push_str(&format!(" sur {}.", split_text(r.split, r.n_splits))),
    }
    s
}

/// Une ligne par pli : score, lignes apprises et notées, part de 1 pour un oui / non.
fn fold_table<'a>(v: &ValidationOut) -> El<'a> {
    let classifier = v.model.is_classifier();
    let line = |cells: [String; 4], share: Option<String>, head: bool| {
        let cell = |s: String, portion: u16, bold: bool| {
            let t = text(s).size(if head { 12 } else { 13 }).width(FillPortion(portion));
            if head { t.color(style::MUTED) } else { t.font(if bold { BOLD } else { style::REGULAR }) }
        };
        let [fold, score, train, test] = cells;
        let mut r = row![cell(fold, 2, false), cell(score, 4, true), cell(train, 3, false), cell(test, 3, false)].spacing(6).padding([6, 0]);
        if let Some(s) = share {
            r = r.push(cell(s, 4, false));
        }
        r
    };
    let mut table = column![line(
        ["Pli".into(), "Score".into(), "Appris".into(), "Notées".into()],
        classifier.then(|| "Part de 1".into()),
        true
    )];
    for (i, fold) in v.report.folds.iter().enumerate() {
        table = table.push(hline()).push(line(
            [(i + 1).to_string(), score_text(v.report.scoring, fold.score), fmt::int(fold.n_train), fmt::int(fold.n_test)],
            classifier.then(|| fold.positive_share.map_or("—".into(), pct)),
            false,
        ));
    }
    let note = if classifier {
        "Appris : lignes servant à entraîner ; notées : lignes du pli mis de côté ; part de 1 : part de oui parmi les lignes notées."
    } else {
        "Appris : lignes servant à entraîner ; notées : lignes du pli mis de côté."
    };
    table.push(gap(6.0)).push(text(note).size(12).color(style::MUTED)).into()
}

/// Ce que l'écart entre les plis dit de la stabilité du modèle, en une phrase.
/// Repères simples, pas un test statistique. `None` avec moins de 3 plis : trop peu
/// pour juger un écart.
fn stability_note(report: &ml::model_selection::cross_validation::CrossValidationReport) -> Option<&'static str> {
    use ml::model_selection::scoring::Scoring;
    if report.folds.len() < 3 {
        return None;
    }
    // les erreurs sont dans l'unité de la cible : leur écart se juge par rapport à la moyenne
    let spread = match report.scoring {
        Scoring::Mse | Scoring::Rmse | Scoring::Mae if report.mean > 0.0 => report.std / report.mean,
        _ => report.std,
    };
    Some(match spread {
        s if s.is_nan() => return None,
        s if s < 0.05 => "Score stable : il change peu d'un pli à l'autre.",
        s if s < 0.15 => "Score assez stable : il varie un peu selon les lignes choisies.",
        _ => "Score instable : il dépend beaucoup des lignes choisies. Un seul découpage pourrait être trompeur.",
    })
}

/// Carte de la page Résultats : le score moyen, son écart et le détail des plis.
fn validation_card<'a>(v: &'a ValidationOut) -> El<'a> {
    let r = &v.report;
    let mut col = column![
        column![
            section(format!("Validation croisée · {}", v.model.title())),
            text(v.settings.as_str()).size(12).color(style::MUTED),
        ]
        .spacing(2),
        row![
            stat_card(scoring_label(r.scoring), v.score(), format!("moyenne ± écart-type sur {}", fmt::count(r.folds.len(), "pli"))),
            stat_card(
                "Découpage",
                if r.split == ml::model_selection::kfold::SplitKind::Stratified { "Stratifié" } else { "K-fold" }.to_string(),
                format!("{} prévus", fmt::count(r.n_splits, "pli")),
            ),
            stat_card("Temps de calcul", fmt::duration_ms(v.duration), "sur cet ordinateur".into()),
        ]
        .spacing(16),
    ]
    .spacing(18);
    if let Some(cut) = v.cut() {
        col = col.push(text(cut).size(13).color(style::COPPER));
    }
    if let Some(note) = stability_note(r) {
        col = col.push(text(note).size(14));
    }
    col = col.push(fold_table(v)).push(
        text("Un écart faible : le score dépend peu des lignes choisies. Un écart élevé : il change beaucoup d'un pli à l'autre. Ce bloc ne garde aucun modèle : pour prédire, ajoutez un bloc modèle.")
            .size(12)
            .color(style::MUTED),
    );
    card(col).into()
}

/// Page Résultats d'un graphe sans modèle évalué : seulement des validations croisées.
fn validation_page<'a>(app: &'a App, validations: Vec<(usize, &'a ValidationOut)>) -> El<'a> {
    let target = app.target_name().map_or("la valeur".into(), |t| in_sentence(&t));
    let first = validations[0].1;
    let (kick, headline, detail) = if validations.len() == 1 {
        (
            format!("{} · {target}", first.model.title()),
            format!("Score estimé : {}", first.score()),
            validation_sentence(first),
        )
    } else {
        (target, "Vos validations croisées".to_string(), "Le score estimé de chaque modèle, pli par pli.".to_string())
    };
    let mut intro = column![kicker(kick), h1(headline), text(detail).size(16).color(style::MUTED)].spacing(8);
    if app.dirty {
        intro = intro.push(stale_note());
    }
    let mut main = column![intro].spacing(32);
    for (_, v) in validations {
        main = main.push(validation_card(v));
    }
    let side = column![
        section("Conserver ces résultats"),
        pill_wide("Exporter le rapport", Pill::Dark).on_press(Message::ExportReport),
        pill_wide("Copier le rapport", Pill::Outline).on_press(Message::CopyReport),
        gap(4.0),
        text("Calculé sur cet ordinateur. Vos données ne le quittent jamais.").size(12).color(style::MUTED),
    ]
    .spacing(8);
    page_frame(main, side.into())
}

fn stale_note<'a>() -> text::Text<'a> {
    text("Les blocs ont été modifiés depuis cet entraînement : relancez-le pour mettre ces résultats à jour.").size(13).color(style::COPPER)
}

/// « 9 combinaisons évaluées sur 5 plis. Meilleur réglage : … »
fn search_sentence(sr: &SearchOut) -> String {
    let r = &sr.report;
    let mut s = format!(
        "{} évaluée{} sur {} plis. Meilleur réglage : {} ({} {}).",
        fmt::count(r.candidates.len(), "combinaison"),
        if r.candidates.len() > 1 { "s" } else { "" },
        r.n_splits,
        sr.best_params(),
        fmt::lower_first(scoring_label(r.scoring)),
        score_text(r.scoring, r.best_score),
    );
    if r.stopped_early {
        s.push_str(&format!(" Recherche arrêtée avant la fin ({} à essayer au départ).", fmt::count(r.n_candidates, "combinaison")));
    }
    if let Some(cut) = sr.refit_cut() {
        s.push_str(&format!(" {cut}"));
    }
    let failed = sr.ranked.iter().filter(|c| c.score.is_none()).count();
    if failed > 0 {
        s.push_str(&format!(" {failed} en échec."));
    }
    s
}

/// Les combinaisons essayées, la meilleure en tête et surlignée. `max` : nombre de
/// lignes affichées ; `elsewhere` : où trouver les autres.
fn search_table<'a>(sr: &'a SearchOut, max: usize, elsewhere: &str) -> El<'a> {
    let scoring = sr.report.scoring;
    let mut table = column![
        row![
            text("Réglages").size(12).color(style::MUTED).width(FillPortion(3)),
            text(format!("{} (moyenne ± écart)", scoring_label(scoring))).size(12).color(style::MUTED).width(FillPortion(2)),
        ]
        .spacing(10)
        .padding([6, 10])
    ]
    .spacing(2);
    for c in sr.ranked.iter().take(max) {
        let score: El = match (c.score, &c.error) {
            (Some((mean, std)), _) => text(score_pm(scoring, mean, std)).size(13).font(if c.best { BOLD } else { style::REGULAR }).into(),
            (None, Some(e)) => text(format!("échec : {e}")).size(12).color(style::MUTED).into(),
            (None, None) => text("—").size(13).into(),
        };
        let mut name = column![text(c.params.as_str()).size(13).font(if c.best { BOLD } else { style::REGULAR })];
        if c.best {
            name = name.push(text("Retenu").size(11).color(style::COPPER));
        }
        let line = row![
            name.width(FillPortion(3)),
            container(score).width(FillPortion(2)),
        ]
        .spacing(10)
        .padding([8, 10])
        .align_y(Alignment::Center);
        table = table.push(if c.best { container(line).width(Fill).style(style::rounded_fill(style::COPPER_SOFT, 8.0)) } else { container(line).width(Fill) });
    }
    if sr.ranked.len() > max {
        table = table.push(text(format!("… et {} ({elsewhere})", fmt::count(sr.ranked.len() - max, "autre"))).size(12).color(style::MUTED));
    }
    table.into()
}

/// Carte de la page Résultats : le meilleur réglage et toutes les combinaisons.
fn search_card<'a>(sr: &'a SearchOut, held_out: bool) -> El<'a> {
    let r = &sr.report;
    let scoring = r.scoring;
    let best = sr.ranked.iter().find(|c| c.best);
    let mut col = column![
        column![
            section("Recherche des meilleurs paramètres"),
            text(format!(
                "{} × {} = {} entraînements sur les lignes d'apprentissage, départagés par : {}.",
                fmt::count(r.n_candidates, "combinaison"),
                split_text(r.split, r.n_splits),
                fmt::int(sr.trainings()),
                fmt::lower_first(scoring_label(scoring))
            ))
            .size(12)
            .color(style::MUTED),
        ]
        .spacing(2),
        row![
            stat_card("Réglages retenus", sr.best_params(), sr.model.kind.title().into()),
            stat_card(
                format!("{} en validation croisée", scoring_label(scoring)),
                score_text(scoring, r.best_score),
                best.and_then(|c| c.score).map_or(String::new(), |(m, s)| format!("moyenne ± écart : {}", score_pm(scoring, m, s))),
            ),
        ]
        .spacing(16),
    ]
    .spacing(18);
    if r.stopped_early {
        col = col.push(
            text(format!(
                "Recherche arrêtée avant la fin : {} sur {}. Le meilleur réglage a été retenu parmi ce qui a été évalué.",
                fmt::count(r.candidates.len(), "combinaison"),
                fmt::int(r.n_candidates)
            ))
            .size(13)
            .color(style::COPPER),
        );
    }
    if let Some(cut) = sr.refit_cut() {
        col = col.push(text(cut).size(13).color(style::COPPER));
    }
    let mut note = String::from("Le réglage retenu est ré-entraîné sur toutes les lignes d'apprentissage.");
    if held_out {
        note.push_str(" Les mesures de vérification portent sur les lignes mises de côté par « Séparer » : elles n'ont servi ni à entraîner ni à choisir le réglage.");
    }
    // au-delà, la page deviendrait lente à afficher
    col = col.push(search_table(sr, 50, "toutes dans le rapport exporté")).push(text(note).size(12).color(style::MUTED));
    card(col).into()
}

/// Nom d'un modèle dans la comparaison, avec le réglage qui le distingue.
pub fn model_label(app: &App, id: usize) -> String {
    let Some(n) = app.graph.node(id) else { return "Modèle".into() };
    let title = n.kind.title();
    if n.kind == BlockType::GridSearch {
        // le modèle entraîné : le réglage du bloc a pu changer depuis
        let trained = app.result.as_deref().and_then(|r| r.model(id)).map_or(n.model_kind(), |m| m.kind);
        format!("{} · paramètres optimisés", trained.title())
    } else if n.kind == BlockType::KNearestNeighbors {
        format!("{title} · k = {}", n.params.k)
    } else if n.kind.is_tree() {
        format!("{title} · profondeur {}", n.params.depth_limit().map_or("sans limite".into(), |d| d.to_string()))
    } else if n.kind.is_iterative() {
        format!("{title} · lr {}", fmt::short(n.params.lr))
    } else {
        title.to_string()
    }
}

/// Comparaison des modèles entraînés ensemble, quand il y en a plusieurs.
fn comparison<'a>(app: &'a App) -> Option<El<'a>> {
    let models = app.compared();
    if models.len() < 2 {
        return None;
    }
    let active = app.model_id();
    let same_task = models.iter().all(|(_, m, _)| m.is_classifier() == models[0].1.is_classifier());
    let same_rows = models.iter().all(|(_, _, e)| e.y_true == models[0].2.y_true);
    let best = models
        .iter()
        .filter(|_| same_task)
        .max_by(|a, b| a.2.metrics.score().total_cmp(&b.2.metrics.score()))
        .map(|(id, ..)| *id);
    let (score_head, second_head) = if same_task {
        (models[0].2.metrics.score_name(), models[0].2.metrics.second().0)
    } else {
        ("Score", "Second")
    };

    let head = |s: &'static str| text(s).size(12).color(style::MUTED).width(Fill);
    let mut table = column![
        row![
            text("Modèle").size(12).color(style::MUTED).width(Length::FillPortion(2)),
            head(score_head),
            head(second_head),
            head("Sur l'apprentissage"),
            head("Temps"),
            head(""),
        ]
        .padding([10, 20])
    ];
    let mut ranked = models.clone();
    ranked.sort_by(|a, b| b.2.metrics.score().total_cmp(&a.2.metrics.score()));
    for (id, m, e) in ranked {
        let shown = active == Some(id);
        let tag = if Some(id) == best { "Meilleur score" } else { "" };
        let line = row![
            column![
                text(model_label(app, id)).size(14).font(BOLD),
                text(tag).size(12).color(style::COPPER),
            ]
            .width(Length::FillPortion(2)),
            text(pct(e.metrics.score())).size(14).font(BOLD).width(Fill),
            text(e.metrics.second().1).size(14).width(Fill),
            text(pct(m.train_score)).size(14).width(Fill),
            text(fmt::duration_ms(m.duration)).size(14).width(Fill),
            text(if shown { "Affiché ci-dessous" } else { "Voir le détail" })
                .size(12)
                .color(if shown { style::MUTED } else { style::COPPER })
                .width(Fill),
        ]
        .padding([12, 20])
        .align_y(Alignment::Center);
        let line = button(line).width(Fill).padding(0).style(style::btn_ghost).on_press(Message::PickModel(id));
        table = table.push(hline()).push(if shown {
            container(line).width(Fill).style(style::fill(style::COPPER_SOFT))
        } else {
            container(line).width(Fill)
        });
    }

    let subtitle = if same_rows {
        format!("{} modèles évalués sur les mêmes {} lignes de test. Cliquez sur un modèle pour voir son détail.", models.len(), fmt::int(models[0].2.y_true.len()))
    } else {
        "Attention : ces modèles ne sont pas évalués sur les mêmes lignes ; reliez-les au même découpage pour une comparaison équitable.".into()
    };
    let mut block = column![
        column![section("Comparaison des modèles"), text(subtitle).size(13).color(if same_rows { style::MUTED } else { style::COPPER })].spacing(4),
        container(table).width(Fill).clip(true).style(style::card),
    ]
    .spacing(14);
    if !same_task {
        block = block.push(text("Ces modèles ne prédisent pas le même type de valeur : leurs scores ne se comparent pas directement.").size(13).color(style::COPPER));
    }
    Some(block.into())
}

/// Le meilleur essai pour chaque mesure : des scores de mesures différentes ne se comparent pas.
fn best_runs(history: &[crate::RunRecord]) -> Vec<usize> {
    let mut best: Vec<(&'static str, f32, usize)> = Vec::new();
    for (i, r) in history.iter().enumerate() {
        let Some(m) = r.metrics else { continue };
        match best.iter_mut().find(|(name, ..)| *name == m.score_name()) {
            Some(b) if m.score() > b.1 => (b.1, b.2) = (m.score(), i),
            Some(_) => {}
            None => best.push((m.score_name(), m.score(), i)),
        }
    }
    best.into_iter().map(|(_, _, i)| i).collect()
}

/// Tous les entraînements de la session, le plus récent en premier.
fn runs_page(app: &App) -> El<'_> {
    if app.history.is_empty() {
        return placeholder(
            "Aucun essai pour l'instant",
            "Chaque entraînement s'ajoute ici, avec ses hyperparamètres et ses mesures.",
            (!app.is_running()).then_some(("Ouvrir le pipeline", Message::Nav(Page::Editeur))),
        );
    }
    let head = |s: &'static str, w: u16| text(s).size(12).color(style::MUTED).width(FillPortion(w));
    let mut table = column![
        row![head("Essai", 1), head("Modèle", 3), head("Hyperparamètres", 4), head("Score de test", 2), head("Autre mesure", 2), head("Normalisé", 1), head("Fin", 3)]
            .spacing(12)
            .padding([10, 20])
    ];
    let best = best_runs(&app.history);
    let last = app.history.last().map_or(0, |r| r.run);
    for (i, r) in app.history.iter().enumerate().rev() {
        let kind = match (r.searched, &r.validation) {
            (true, _) => "réglages trouvés par recherche",
            (false, Some(_)) => "validation croisée",
            (false, None) if r.run == last => "dernier essai",
            _ => "",
        };
        let mut model = column![text(r.model).size(14)];
        if !kind.is_empty() {
            model = model.push(text(kind).size(12).color(style::MUTED));
        }
        let (score, name) = match (&r.validation, r.metrics) {
            (Some(v), _) => (score_pm(v.scoring, v.mean, v.std), scoring_label(v.scoring)),
            (None, Some(m)) => (fmt::num(m.score(), 3), m.score_name()),
            (None, None) => ("—".into(), ""),
        };
        let is_best = best.contains(&i) && app.history.len() > 1;
        let score = column![
            text(score).size(14).font(BOLD).color(if is_best { style::COPPER } else { style::INK }),
            text(if is_best { format!("{name}, meilleur") } else { name.to_string() }).size(12).color(style::MUTED),
        ];
        let second = r.metrics.map_or("—".into(), |m| {
            let (name, value) = m.second();
            format!("{name} {value}")
        });
        let line = row![
            text(r.run.to_string()).size(14).color(style::MUTED).width(FillPortion(1)),
            model.width(FillPortion(3)),
            text(r.settings_or_dash()).size(13).width(FillPortion(4)),
            score.width(FillPortion(2)),
            text(second).size(13).width(FillPortion(2)),
            text(if r.normalized { "oui" } else { "non" }).size(13).width(FillPortion(1)),
            text(r.end()).size(13).color(style::MUTED).width(FillPortion(3)),
        ]
        .spacing(12)
        .padding([11, 20])
        .align_y(Alignment::Center);
        table = table.push(hline()).push(line);
    }
    let n = app.history.len();
    scrollable(
        column![
            h1("Essais"),
            text(format!("{n} résultat{} depuis l'ouverture du projet. Cette liste n'est pas enregistrée : exportez le rapport pour la garder.", if n > 1 { "s" } else { "" }))
                .size(15)
                .color(style::MUTED),
            gap(14.0),
            container(table).width(Fill).clip(true).style(style::card),
            gap(10.0),
            pill("Exporter le rapport", Pill::Outline).on_press(Message::ExportReport),
        ]
        .spacing(6)
        .padding([32, 40]),
    )
    .height(Fill)
    .into()
}

fn results_page(app: &App) -> El<'_> {
    let (Some(m), Some(e)) = (app.model_out(), app.eval_out()) else {
        let validations = app.validations();
        if !validations.is_empty() {
            return validation_page(app, validations);
        }
        let (body, action) = if app.graph.nodes.is_empty() {
            ("Choisissez un fichier pour créer votre premier modèle.", ("Choisir un fichier CSV", Message::OpenCsv))
        } else if app.guiding() {
            ("Choisissez d'abord ce que vous voulez prédire.", ("Choisir quoi prédire", Message::Nav(Page::Donnees)))
        } else {
            (
                "Reliez vos blocs jusqu'à « Évaluer » ou « Validation croisée » dans l'éditeur, puis lancez l'entraînement.",
                ("Entraîner", Message::Launch),
            )
        };
        return placeholder("Aucun résultat pour l'instant", body, (!app.is_running()).then_some(action));
    };
    let target = app.target_name().map_or("la valeur".into(), |t| in_sentence(&t));
    let n_test = e.y_true.len();
    let classifier = m.is_classifier();

    let detail = match e.metrics {
        Metrics::Regression { r2, .. } if r2 < 0.0 => {
            format!("R² négatif sur {} lignes de test : prédire toujours la moyenne de {target} ferait mieux.", fmt::int(n_test))
        }
        Metrics::Regression { r2, .. } => {
            format!("Explique {} de la variance de {target} sur {} lignes de test, jamais vues à l'entraînement.", pct(r2), fmt::int(n_test))
        }
        Metrics::Classification { accuracy, .. } => {
            format!("Répond correctement dans {} des cas sur {} lignes de test, jamais vues à l'entraînement.", pct(accuracy), fmt::int(n_test))
        }
    };
    let model_title = match app.model_id() {
        Some(id) if app.compared().len() > 1 || app.graph.kind(id) == Some(BlockType::GridSearch) => model_label(app, id),
        id => id.and_then(|id| app.graph.kind(id)).map_or("Modèle", BlockType::title).to_string(),
    };
    let mut intro = column![kicker(format!("Cible : {target}")), h1(model_title), text(detail).size(15).color(style::MUTED)].spacing(6);
    if app.dirty {
        intro = intro.push(stale_note());
    }
    let mut scores = row![].spacing(12);
    for (name, value) in e.metrics.all() {
        let sub = if name == m.score_name() { format!("{} sur le train", fmt::num(m.train_score, 3)) } else { "test".into() };
        scores = scores.push(stat_card(name, value, sub));
    }

    // ce qui compte le plus, et quelques prédictions
    let weights = match (&m.neighbors, &m.tree) {
        (_, Some(t)) => card(
            column![
                column![section(format!("Comment le modèle décide {target}")), text("Par une suite de questions sur les colonnes").size(12).color(style::MUTED)]
                    .spacing(2),
                text(tree_sentence(t)).size(14),
                depth_curve(e, classifier).unwrap_or_else(|| Space::new().into()),
            ]
            .spacing(18),
        ),
        (Some(n), _) => card(
            column![
                column![section(format!("Comment le modèle décide {target}")), text("Par comparaison avec les lignes d'apprentissage").size(12).color(style::MUTED)]
                    .spacing(2),
                text(format!(
                    "Pour une nouvelle ligne, le modèle cherche les {} lignes d'apprentissage qui lui ressemblent le plus, puis retient la réponse la plus fréquente parmi elles.",
                    n.k
                ))
                .size(14),
                knn_plane(app, m, e).unwrap_or_else(|| Space::new().into()),
                knn_curve(e).unwrap_or_else(|| column![
                    kv("Voisins (k)", val(n.k.to_string())),
                    kv("Lignes mémorisées", val(fmt::int(n.y.len()))),
                    kv("Colonnes comparées", val(m.features.len().to_string())),
                ]
                .spacing(6)
                .into()),
            ]
            .spacing(18),
        ),
        _ => card(
            column![
                column![section(format!("Ce qui compte le plus pour {target}")), text("Poids de chaque colonne dans la prédiction").size(12).color(style::MUTED)]
                    .spacing(2),
                weight_bars(m, true),
            ]
            .spacing(18),
        ),
    };
    let mut table = column![
        row![
            text("Ligne").size(12).color(style::MUTED).width(Fill),
            text("Réel").size(12).color(style::MUTED).width(Fill),
            text("Prédit").size(12).color(style::MUTED).width(Fill),
            Space::new().width(72),
        ]
        .padding([6, 12]),
    ]
    .spacing(2);
    let opened = app.explained_row.as_ref().map(|r| r.index);
    let rows = e.rows_to_show(app.show_errors, 5);
    if rows.is_empty() {
        table = table.push(container(text("Aucune erreur sur les lignes de vérification.").size(14)).padding([10, 12]));
    }
    for i in rows {
        let on = opened == Some(i);
        let line = row![
            text(format!("Ligne {}", i + 1)).size(14).width(Fill),
            text(shown(e.y_true[i], classifier, false)).size(14).color(style::MUTED).width(Fill),
            text(shown(e.y_pred[i], classifier, true)).size(14).font(BOLD).width(Fill),
            container(
                button(text(if on { "Fermer" } else { "Expliquer" }).size(13)).padding(0).style(style::btn_link).on_press(Message::ExplainRow(i))
            )
            .width(72)
            .align_x(Horizontal::Right),
        ]
        .padding([10, 12])
        .align_y(Alignment::Center);
        table = table.push(if on { container(line).style(style::rounded_fill(style::COPPER_SOFT, 10.0)) } else { container(line) });
    }
    let show = |label: &'static str, errors: bool| {
        button(text(label).size(12)).padding([4, 12]).style(style::segment(app.show_errors == errors)).on_press(Message::ShowErrors(errors))
    };
    let mut predictions = column![
        column![section("Prédictions sur les lignes de vérification"), text("Lignes que le modèle n'avait jamais vues").size(12).color(style::MUTED)]
            .spacing(2),
        container(row![show("Premières lignes", false), show("Plus grandes erreurs", true)]).padding(3).style(style::segment_track),
        table,
    ]
    .spacing(14);
    if let Some(r) = &app.explained_row {
        predictions = predictions.push(explained_row_card(m, e, r));
    }
    let predictions = card(predictions);

    let passes_sub = if m.kind.is_iterative() {
        format!("sur {} max · {}", fmt::int(m.max_epochs), m.stop.label())
    } else {
        m.stop.label().into()
    };
    let first_stat = match (&m.neighbors, &m.tree) {
        (Some(n), _) => stat_card("Voisins", n.k.to_string(), "vote majoritaire".into()),
        (_, Some(t)) => stat_card("Profondeur", t.depth().to_string(), format!("{} au bout des questions", fmt::count(leaves(t), "groupe"))),
        _ => stat_card("Epochs", fmt::int(m.epochs), passes_sub),
    };
    let stats = row![
        first_stat,
        stat_card("Temps de calcul", fmt::duration_ms(m.duration), "sur cet ordinateur".into()),
        stat_card(
            "Données",
            fmt::int(m.n_train + n_test),
            format!("{} lignes d'apprentissage, {} de vérification", fmt::int(m.n_train), fmt::int(n_test))
        ),
    ]
    .spacing(16);

    // détails techniques, repliés par défaut
    let toggle = button(
        row![text(if app.show_details { "▾" } else { "▸" }).size(12).color(style::MUTED), text("Détails techniques").size(14).color(style::MUTED)]
            .spacing(8)
            .align_y(Alignment::Center),
    )
    .padding([4, 0])
    .style(|_, _| button::Style::default())
    .on_press(Message::ToggleDetails);
    let mut details = column![toggle].spacing(16);
    if app.show_details {
        let gap_score = m.train_score - e.metrics.score();
        let gap_text = if gap_score.abs() < 0.02 {
            "Résultats comparables sur les lignes d'apprentissage et de vérification : le modèle généralise correctement."
        } else if gap_score > 0.0 {
            "Résultats nettement meilleurs sur les lignes d'apprentissage : le modèle a peut-être mémorisé les données au lieu de généraliser."
        } else {
            "Résultats meilleurs sur les lignes de vérification que sur celles d'apprentissage."
        };
        let mut measures = column![section("Mesures"), gap(4.0)];
        measures = measures.push(kv(format!("{} (apprentissage)", m.score_name()), val(fmt::num(m.train_score, 3))));
        for (name, value) in e.metrics.all() {
            measures = measures.push(kv(format!("{} (vérification)", name), val(value)));
        }
        measures = measures.push(gap(10.0)).push(text(gap_text).size(13).color(style::MUTED));

        let loss_card = card(
            column![
                row![section("Loss"), fill_x(), muted(format!("{} à chaque epoch, échelle log", m.loss_name())).size(12)]
                    .align_y(Alignment::Center),
                canvas(LossChart { losses: &m.losses, x_max: m.losses.len().max(1), live: false, early_stop: m.early_stopped() })
                    .width(Fill)
                    .height(240),
            ]
            .spacing(12),
        );
        let unit = app.target_name().map(|t| format!(" ({t})")).unwrap_or_default();
        let hint = if classifier { "en orange : bonnes réponses" } else { "sur la diagonale : prédiction parfaite" };
        let scatter = card(
            column![row![section(prediction_title(e)), fill_x(), muted(hint).size(12)].align_y(Alignment::Center), prediction_chart(e, unit, 240.0)]
                .spacing(12),
        );
        details = match m.has_weights() {
            // pas de passes ni de poids : la courbe d'erreur et les poids n'ont pas de sens
            false => details.push(row![scatter, card(measures)].spacing(16)),
            true => {
                let raw = card(column![section("Poids bruts"), weight_bars(m, false)].spacing(14));
                details.push(row![loss_card, scatter].spacing(16)).push(row![card(measures), raw].spacing(16))
            }
        };
        if let Some(roc) = roc_card(e) {
            details = details.push(roc);
        }
    }

    let mut main = column![intro, scores].spacing(24);
    if let Some(c) = comparison(app) {
        main = main.push(c);
    }
    if let Some((id, sr)) = app.model_id().and_then(|id| Some((id, app.result.as_deref()?.search(id)?))) {
        main = main.push(search_card(sr, app.graph.evaluated_on_held_out(id)));
    }
    for (_, v) in app.validations() {
        main = main.push(validation_card(v));
    }
    main = main.push(row![weights, predictions].spacing(16));
    if let Some(c) = tree_card(m) {
        main = main.push(c);
    }
    let main = main.push(stats).push(details);

    // essayer une prédiction
    let target_title = app.target_name().map_or("Valeur".into(), |t| pretty(&t));
    let mut side = column![section("Essayer une prédiction"), text("Modifiez les valeurs, puis cliquez sur Prédire.").size(13).color(style::MUTED), gap(6.0)].spacing(8);
    let texts = m.text_inputs();
    for (i, f) in m.features.iter().enumerate() {
        let value = app.predict_inputs.get(i).map_or("", String::as_str);
        if let Some((name, options)) = texts.iter().find(|(_, o)| o.iter().any(|o| o.feature == i)) {
            // une seule liste, à la place de la première colonne 0 / 1
            if options.iter().all(|o| o.feature >= i) {
                let chosen = options.iter().find(|o| app.predict_inputs.get(o.feature).is_some_and(|v| v == "1")).cloned();
                side = side.push(text(pretty(name)).size(13).color(style::MUTED)).push(
                    pick_list(options.clone(), chosen, |o| Message::PredictCategory(o.feature)).padding(10).width(Fill).style(style::select),
                );
            }
            continue;
        }
        side = side.push(text(pretty(f)).size(13).color(style::MUTED)).push(
            text_input("0", value)
                .on_input(move |s| Message::PredictInput(i, s))
                .on_submit(Message::Predict)
                .padding(10)
                .size(14)
                .style(style::input),
        );
    }
    side = side.push(gap(6.0)).push(pill_wide("Prédire", Pill::Primary).on_press(Message::Predict));
    if let Some(crate::Prediction { value: p, why }) = &app.prediction {
        let p = *p;
        let (caption, value) = if classifier {
            (format!("{target_title} : {} % de chances que ce soit oui", fmt::num(p * 100.0, 0)), if p > 0.5 { "Oui" } else { "Non" }.to_string())
        } else {
            (format!("{target_title} prédit"), format!("≈ {}", fmt::num(p, 1)))
        };
        side = side.push(
            container(column![text(caption).size(13).color(style::MUTED), text(value).size(30).font(BOLD).color(style::COPPER)].spacing(2))
                .padding([14, 18])
                .width(Fill)
                .style(style::rounded_fill(style::COPPER_SOFT, 12.0)),
        );
        if let Some(why) = why {
            side = side.push(why_card(m, why));
        }
    }
    side = side
        .push(gap(16.0))
        .push(section("Conserver ce modèle"))
        .push(pill_wide("Exporter le modèle", Pill::Dark).on_press(Message::ExportModel))
        .push(pill_wide("Exporter le rapport", Pill::Outline).on_press(Message::ExportReport))
        .push(pill_wide("Copier le rapport", Pill::Outline).on_press(Message::CopyReport))
        .push(gap(4.0))
        .push(text("Calculé sur cet ordinateur. Vos données ne le quittent jamais.").size(12).color(style::MUTED));

    page_frame(main, side.into())
}

/// Espaces insécables dans les guillemets : « oui » n'est jamais coupé après «.
fn keep_quotes(s: &str) -> String {
    s.replace("« ", "«\u{a0}").replace(" »", "\u{a0}»")
}

/// « Pourquoi ce résultat ? », dans la forme qui convient au modèle.
fn why_card<'a>(m: &ModelOut, why: &Why) -> El<'a> {
    match why {
        Why::Sum(e) => explanation_card(&m.features, e),
        Why::Push(e) => push_card(&m.features, e),
        Why::Votes(voters) => voters_card(&m.features, voters, m.scaling.is_some()),
        Why::Path(p) => path_card(p, m.is_classifier()),
    }
}

/// Sous le tableau des prédictions : une ligne de vérification, sa vraie réponse et l'explication.
fn explained_row_card<'a>(m: &ModelOut, e: &EvalOut, r: &crate::ExplainedRow) -> El<'a> {
    let (Some(&real), Some(&pred), Some(x)) = (e.y_true.get(r.index), e.y_pred.get(r.index), e.x_test.get(r.index)) else {
        return Space::new().into();
    };
    let verdict = if m.is_classifier() {
        let chance = format!("{} % de oui", fmt::num(r.prediction.value * 100.0, 0));
        let check = if real == pred { "bonne réponse" } else { "erreur" };
        format!("Réel : {} · prédit : {} ({chance}) · {check}", shown(real, true, false), shown(pred, true, false))
    } else {
        format!("Réel : {} · prédit : {} · écart : {}", fmt::num(real, 1), fmt::num(pred, 1), fmt::num((pred - real).abs(), 1))
    };
    let mut col = column![
        text(format!("Ligne {}", r.index + 1)).size(16).font(BOLD),
        text(verdict).size(13),
        text(row_values(&m.features, &m.unscaled(x), ROW_COLUMNS)).size(12).color(style::MUTED),
    ]
    .spacing(6);
    if let Some(why) = &r.prediction.why {
        col = col.push(gap(4.0)).push(why_card(m, why));
    }
    container(col).padding([16, 18]).width(Fill).style(style::soft_card).into()
}

/// Colonnes détaillées dans une explication ; les suivantes sont regroupées.
const EXPLAINED: usize = 5;

/// Les contributions, de la plus forte à la plus faible (sans tenir compte du signe).
/// Au-delà de `EXPLAINED`, le reste est additionné : la somme des lignes ne change pas.
fn ranked_contributions(features: &[String], e: &Explanation) -> Vec<(String, f32)> {
    let mut items: Vec<(String, f32)> = features.iter().map(|f| pretty(f)).zip(e.contributions.iter().copied()).collect();
    items.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    if items.len() > EXPLAINED + 1 {
        let rest = items.split_off(EXPLAINED);
        items.push((format!("{} autres colonnes", rest.len()), rest.iter().map(|i| i.1).sum()));
    }
    items
}

/// « +45,2 », « −12,1 » ; plus de décimales quand tous les effets sont petits.
fn signed(v: f32, largest: f32) -> String {
    let s = fmt::num(v.abs(), if largest >= 10.0 { 1 } else if largest >= 1.0 { 2 } else { 4 });
    if s.chars().all(|c| matches!(c, '0' | ',')) {
        s
    } else {
        format!("{}{s}", if v < 0.0 { "−" } else { "+" })
    }
}

/// L'explication en une phrase, au-dessus du détail. `items` : `ranked_contributions`.
/// Cite au plus deux colonnes, et la seconde seulement si elle pèse au moins 10 % de
/// la première. `None` sans aucune colonne.
fn explanation_sentence(items: &[(String, f32)]) -> Option<String> {
    let (name, first) = items.first()?;
    let largest = first.abs();
    let amount = |v: f32| signed(v.abs(), largest).trim_start_matches('+').to_string();
    let verb = |v: f32| if v < 0.0 { "baisser" } else { "monter" };
    if !signed(*first, largest).starts_with(['+', '−']) {
        return Some("Cette ligne est proche de la moyenne : aucune colonne ne change vraiment la prédiction.".into());
    }
    let mut s = format!("« {name} » fait {} la prédiction de {}", verb(*first), amount(*first));
    if let Some((name, v)) = items.get(1).filter(|i| i.1.abs() >= 0.1 * largest) {
        let also = if (*v < 0.0) == (*first < 0.0) { "aussi " } else { "" };
        s.push_str(&format!(" ; « {name} » la fait {also}{} de {}", verb(*v), amount(*v)));
    }
    Some(s + ".")
}

/// Sous la prédiction : d'où part le modèle, et l'effet de chaque colonne.
fn explanation_card<'a>(features: &[String], e: &Explanation) -> El<'a> {
    let items = ranked_contributions(features, e);
    let largest = items.iter().map(|i| i.1.abs()).fold(0.0, f32::max);
    let mut col = column![section("Pourquoi ce résultat ?")].spacing(8);
    if let Some(s) = explanation_sentence(&items) {
        col = col.push(text(keep_quotes(&s)).size(14));
    }
    let line = |name: String, value: String| row![text(name).size(13).width(Fill), text(value).size(13).font(BOLD)].spacing(8);
    col = col.push(line("Pour une ligne moyenne".into(), format!("≈ {}", fmt::num(e.base, 1)))).push(hline());
    for (name, c) in items {
        col = col.push(line(name, signed(c, largest)));
    }
    col.push(hline())
        .push(line("Prédiction".into(), format!("≈ {}", fmt::num(e.total(), 1))))
        .push(text("Chaque effet compare votre valeur à la moyenne de la colonne.").size(12).color(style::MUTED))
        .into()
}

/// En dessous (avant la sigmoïde), une colonne change la probabilité d'à peine un point.
const FAINT_PUSH: f32 = 0.05;

fn side_of(v: f32) -> &'static str {
    if v < 0.0 { "non" } else { "oui" }
}

/// La colonne qui soutient le plus la réponse du modèle (`yes`), puis la plus forte
/// contre elle ; à défaut, la deuxième qui la soutient. La seconde citée doit peser au
/// moins 10 % de la plus forte. `items` : `ranked_contributions`. `None` sans aucune colonne.
fn push_sentence(items: &[(String, f32)], yes: bool) -> Option<String> {
    let largest = items.first()?.1.abs();
    if largest < FAINT_PUSH {
        return Some("Cette ligne est proche de la moyenne : aucune colonne ne pousse vraiment vers « oui » ou vers « non ».".into());
    }
    let (answer, other) = if yes { ("oui", "non") } else { ("non", "oui") };
    // le groupe « n autres colonnes », placé après, n'est pas une colonne à citer
    let (with, against): (Vec<_>, Vec<_>) =
        items.iter().take(EXPLAINED).filter(|i| i.1.abs() >= 0.1 * largest).partition(|i| side_of(i.1) == answer);
    let Some((name, v)) = with.first() else {
        let name = &against.first()?.0;
        return Some(format!(
            "Une ligne moyenne donnerait déjà « {answer} » ; « {name} » pousse vers « {other} », mais pas assez pour changer la réponse."
        ));
    };
    let mut s = format!("« {name} » pousse le plus vers « {answer} »");
    match (against.first(), with.get(1)) {
        (Some((name, o)), _) if o.abs() > v.abs() => {
            s.push_str(&format!(", malgré « {name} », qui pousse plus fort vers « {other} »"));
        }
        (Some((name, _)), _) => s.push_str(&format!(" ; « {name} » pousse au contraire vers « {other} »")),
        (None, Some((name, _))) => s.push_str(&format!(", suivie de « {name} »")),
        (None, None) => {}
    }
    Some(s + ".")
}

/// Sous la prédiction d'une régression logistique : le sens et la force de chaque colonne.
fn push_card<'a>(features: &[String], e: &Explanation) -> El<'a> {
    let items = ranked_contributions(features, e);
    let largest = items.iter().map(|i| i.1.abs()).fold(1e-9, f32::max);
    let chance = |logit: f32| format!("{} % de oui", fmt::num(ml::utils::sigmoid::sigmoid(logit) * 100.0, 0));
    let line = |name: &str, value: String| row![text(name.to_string()).size(13).width(Fill), text(value).size(13).font(BOLD)].spacing(8);

    let mut col = column![section("Pourquoi ce résultat ?")].spacing(8);
    if let Some(s) = push_sentence(&items, e.total() > 0.0) {
        col = col.push(text(keep_quotes(&s)).size(14));
    }
    col = col.push(line("Pour une ligne moyenne", chance(e.base))).push(hline());
    for (name, v) in items {
        let part = ((v.abs() / largest) * 1000.0).round().clamp(14.0, 1000.0) as u16;
        let color = if v < 0.0 { style::INK } else { style::COPPER };
        let mut bar = row![container(Space::new()).width(FillPortion(part)).height(6).style(style::rounded_fill(color, 3.0))];
        if part < 1000 {
            bar = bar.push(Space::new().width(FillPortion(1000 - part)));
        }
        col = col.push(
            column![
                row![text(name).size(13).width(Fill), text(format!("vers « {} »", side_of(v))).size(12).color(style::MUTED)].spacing(8),
                bar,
            ]
            .spacing(4),
        );
    }
    col.push(hline())
        .push(line("Prédiction", chance(e.total())))
        .push(
            text("Chaque barre compare votre valeur à la moyenne de la colonne : plus elle est longue, plus la colonne pèse. Les barres ne s'additionnent pas en pourcentages.")
                .size(12)
                .color(style::MUTED),
        )
        .into()
}

/// Voisins détaillés ; les suivants sont seulement comptés.
const VOTERS_SHOWN: usize = 5;
/// Colonnes rappelées sous chaque voisin.
const VOTER_COLUMNS: usize = 4;
/// Colonnes rappelées pour la ligne de vérification expliquée.
const ROW_COLUMNS: usize = 8;

/// Le résultat du vote en une phrase. À égalité, le modèle répond non.
fn vote_sentence(voters: &[Voter]) -> String {
    let (n, yes) = (voters.len(), voters.iter().filter(|v| v.yes).count());
    let answer = if yes * 2 > n { "oui" } else { "non" };
    if n == 1 {
        return format!("La ligne d'apprentissage la plus proche est un « {answer} » : le modèle répond {answer}.");
    }
    if yes * 2 == n {
        return format!("Égalité entre les {n} lignes les plus proches : {yes} « oui » et {yes} « non ». Dans ce cas, le modèle répond non.");
    }
    let winners = yes.max(n - yes);
    if winners == n {
        format!("Les {n} lignes d'apprentissage les plus proches sont toutes des « {answer} » : le modèle répond {answer}.")
    } else {
        format!("{winners} des {n} lignes d'apprentissage les plus proches sont des « {answer} » : le modèle répond {answer}.")
    }
}

/// À quel point se fier à ce vote, en une phrase. Repères simples, pas une probabilité.
/// `None` à égalité : `vote_sentence` le dit déjà.
fn vote_confidence(voters: &[Voter]) -> Option<&'static str> {
    let (n, yes) = (voters.len(), voters.iter().filter(|v| v.yes).count());
    let winners = yes.max(n - yes);
    if winners * 2 == n {
        return None;
    }
    Some(if n < 3 {
        // l'unanimité d'un ou deux voisins ne prouve rien
        "Peu de voisins consultés : une seule ligne inhabituelle peut changer la réponse."
    } else if winners * 5 >= n * 4 {
        "Vote net : les lignes qui ressemblent à la vôtre vont presque toutes dans le même sens."
    } else if winners * 3 > n * 2 {
        "Vote assez net, mais pas unanime."
    } else {
        "Vote serré : à prendre avec prudence, un ou deux voisins différents pourraient changer la réponse."
    })
}

/// « surface m2 120 · chambres 3 · et 2 autres colonnes »
/// Au-delà de `max` colonnes (à une près), les suivantes sont seulement comptées.
fn row_values(features: &[String], values: &[f32], max: usize) -> String {
    let mut parts: Vec<String> = features.iter().zip(values).map(|(f, x)| format!("{} {}", in_sentence(f), cell(*x))).collect();
    if parts.len() > max + 1 {
        let rest = parts.len() - max;
        parts.truncate(max);
        parts.push(format!("et {rest} autres colonnes"));
    }
    parts.join(" · ")
}

/// Sous la prédiction d'un k-NN : le vote, puis les lignes qui ont voté.
fn voters_card<'a>(features: &[String], voters: &[Voter], scaled: bool) -> El<'a> {
    let mut col = column![section("Pourquoi ce résultat ?"), text(keep_quotes(&vote_sentence(voters))).size(14)].spacing(8);
    if let Some(s) = vote_confidence(voters) {
        col = col.push(text(s).size(14));
    }
    col = col.push(row![
        text("Ligne voisine").size(12).color(style::MUTED).width(Fill),
        text("Distance").size(12).color(style::MUTED),
    ]);
    for v in voters.iter().take(VOTERS_SHOWN) {
        col = col.push(hline()).push(
            column![
                row![
                    text(if v.yes { "Oui" } else { "Non" }).size(13).font(BOLD).width(Fill),
                    text(fmt::compact(v.distance, 2)).size(13),
                ],
                text(row_values(features, &v.values, VOTER_COLUMNS)).size(12).color(style::MUTED),
            ]
            .spacing(2),
        );
    }
    if let Some(rest) = voters.get(VOTERS_SHOWN..).filter(|r| !r.is_empty()) {
        let yes = rest.iter().filter(|v| v.yes).count();
        let s = format!("Et {} : {yes} « oui », {} « non ».", fmt::count(rest.len(), "autre"), rest.len() - yes);
        col = col.push(hline()).push(text(s).size(12).color(style::MUTED));
    }
    let note = if scaled {
        "Plus la distance est petite, plus la ligne ressemble à la vôtre. Toutes les colonnes comptent autant."
    } else {
        "Plus la distance est petite, plus la ligne ressemble à la vôtre. Sans « Normaliser », les colonnes aux grandes valeurs pèsent plus que les autres."
    };
    col.push(hline()).push(text(note).size(12).color(style::MUTED)).into()
}

/// Au plus ce nombre de questions listées sous une prédiction.
const STEPS_SHOWN: usize = 8;

/// « 3 questions mènent à un groupe de 12 lignes d'apprentissage, dont 92 % de « oui ». »
fn path_sentence(p: &TreePath, classifier: bool) -> String {
    let group = match p.rows {
        1 => "une seule ligne d'apprentissage".to_string(),
        n => format!("un groupe de {} lignes d'apprentissage", fmt::int(n)),
    };
    let start = match p.steps.len() {
        0 => return "L'arbre ne pose aucune question : il répond la même chose pour toutes les lignes.".into(),
        1 => format!("1 question mène à {group}"),
        n => format!("{n} questions mènent à {group}"),
    };
    if p.rows == 1 {
        let answer = if classifier { format!("« {} »", if p.value > 0.5 { "oui" } else { "non" }) } else { fmt::compact(p.value, 1) };
        format!("{start}, dont la réponse est {answer} : l'arbre la répète.")
    } else if classifier {
        format!("{start}, dont {} % de « oui ».", fmt::num(p.value * 100.0, 0))
    } else {
        format!("{start} : la prédiction est leur moyenne.")
    }
}

/// Sous la prédiction d'un arbre : les questions posées, de la première à la dernière.
fn path_card<'a>(p: &TreePath, classifier: bool) -> El<'a> {
    let mut col = column![section("Pourquoi ce résultat ?"), text(keep_quotes(&path_sentence(p, classifier))).size(14)].spacing(8);
    if !p.steps.is_empty() {
        col = col.push(row![
            text("Réponses de cette ligne").size(12).color(style::MUTED).width(Fill),
            text("Lignes restantes").size(12).color(style::MUTED),
        ]);
    }
    for s in p.steps.iter().take(STEPS_SHOWN) {
        let (value, threshold) = value_and_threshold(s.value, s.threshold);
        // pile sur le seuil, l'arrondi peut faire passer la valeur au-dessus : « 20 > 20 » serait faux
        let sign = if s.below { "≤" } else if value == threshold { "≥" } else { ">" };
        col = col.push(hline()).push(
            row![
                text(format!("{} : {value} {sign} {threshold}", pretty(&s.column))).size(13).width(Fill),
                text(fmt::int(s.rows)).size(13),
            ]
            .spacing(10),
        );
    }
    match p.steps.len().saturating_sub(STEPS_SHOWN) {
        0 => {}
        1 => col = col.push(hline()).push(text("Et 1 autre question.").size(12).color(style::MUTED)),
        n => col = col.push(hline()).push(text(format!("Et {n} autres questions.")).size(12).color(style::MUTED)),
    }
    col.into()
}

// ---------- page Données ----------

/// Parcours guidé : la colonne à prédire, ce qui va être fait, et le bouton pour le faire.
fn guide_panel<'a>(app: &'a App, headers: &'a [String], target: &str) -> El<'a> {
    let choices = row(headers.iter().map(|h| {
        let on = h == target;
        button(text(pretty(h)).size(13))
            .padding([6, 14])
            .style(if on { style::btn_primary } else { style::btn_outline })
            .on_press(Message::SetTarget(h.clone()))
            .into()
    }))
    .spacing(8)
    .wrap();
    let mut col = column![muted("Cliquez sur une colonne. Les autres serviront à la deviner."), choices].spacing(12);
    if app.data().is_some_and(|d| !d.dataset.text_columns().is_empty()) {
        col = col.push(text("Une colonne de texte peut aider à prédire, mais pas être prédite. Pour prédire oui ou non, écrivez 1 ou 0 dans le fichier.").size(12).color(style::MUTED));
    }
    match app.guide_plan() {
        None => {}
        Some(Err(e)) => col = col.push(container(text(keep_quotes(&e)).size(13)).padding(14).width(Fill).style(style::card)),
        Some(Ok(plan)) => {
            let mut steps = column![field("Ce que Forge Lab va faire")].spacing(8);
            for (i, step) in plan.steps().into_iter().enumerate() {
                let number = text(format!("{}", i + 1)).size(13).font(BOLD).color(style::COPPER).width(14);
                steps = steps.push(row![number, text(keep_quotes(&step)).size(13).width(Fill)].spacing(8));
            }
            for (name, why) in plan.ignored {
                steps = steps.push(text(keep_quotes(&format!("« {name} » ne sera pas utilisée : {why}."))).size(12).color(style::MUTED));
            }
            col = col
                .push(container(steps).padding(14).width(Fill).style(style::card))
                .push(pill_wide("Construire et entraîner", Pill::Primary).on_press(Message::BuildGuide(true)))
                .push(pill_wide("Construire sans entraîner", Pill::Outline).on_press(Message::BuildGuide(false)));
        }
    }
    col.into()
}

fn data_page(app: &App) -> El<'_> {
    let Some(load) = app.load_node() else {
        return placeholder(
            "Commencez par vos données",
            "Un fichier CSV exporté de votre caisse, de votre boutique en ligne ou d'un tableur suffit.",
            Some(("Choisir un fichier CSV", Message::OpenCsv)),
        );
    };
    let Some(d) = app.data() else {
        return placeholder(
            "Commencez par vos données",
            "Un fichier CSV exporté de votre caisse, de votre boutique en ligne ou d'un tableur suffit.",
            Some(("Choisir un fichier", Message::ChooseFile(load.id))),
        );
    };
    let guiding = app.guiding();
    let target = app.target_name().or_else(|| app.guide_target.clone().filter(|_| guiding)).unwrap_or_default();
    let headers = d.dataset.headers();

    let intro = column![
        kicker(format!("{} · {} lignes · {} colonnes", d.name, fmt::int(d.dataset.n_row()), d.dataset.n_cols() + d.dataset.text_columns().len())),
        row![
            column![h1("Vos données"), text("Vérifiez que le fichier est correctement lu, puis choisissez ce que vous voulez prédire.").size(16).color(style::MUTED)]
                .spacing(8)
                .width(Fill),
            pill("Changer de fichier", Pill::Outline).on_press(Message::ChooseFile(load.id)),
        ]
        .align_y(Alignment::End),
    ]
    .spacing(8);

    // aperçu : la colonne cible surlignée en cuivre doux
    let portion = |h: &String| FillPortion(h.chars().count().max(6) as u16);
    let cell_box = |content: text::Text<'static>, h: &String, is_target: bool| -> El<'static> {
        let c = container(content).width(portion(h)).padding([10, 14]);
        if is_target { c.style(style::fill(style::COPPER_SOFT)).into() } else { c.into() }
    };
    let header_row = headers.iter().fold(row![], |r, h| {
        let is_target = *h == target;
        let label = if is_target { format!("{h} · cible") } else { h.clone() };
        r.push(cell_box(text(label).size(12).color(if is_target { style::COPPER } else { style::MUTED }), h, is_target))
    });
    let mut table = column![header_row, hline()];
    for values in d.dataset.rows().iter().take(5) {
        let r = headers.iter().zip(values).fold(row![], |r, (h, v)| r.push(cell_box(text(cell(*v)).size(14), h, *h == target)));
        table = table.push(r).push(hline());
    }
    table = table.push(
        container(
            text(format!("Aperçu des 5 premières lignes sur {} · séparateur : {}", fmt::int(d.dataset.n_row()), d.separator))
                .size(12)
                .color(style::MUTED),
        )
        .padding([10, 14]),
    );
    let preview = container(table).width(Fill).clip(true).style(style::card);

    // une carte par colonne
    let cards: Vec<El> = d
        .stats
        .iter()
        .zip(&d.hist)
        .map(|(s, h)| {
            let is_target = s.name == target;
            let excluded = load.params.excluded.contains(&s.name);
            let (badge, bg, fg, bar) = if is_target {
                ("À prédire", style::COPPER_SOFT, style::COPPER, style::COPPER)
            } else if excluded {
                ("Ignorée", style::SURFACE, style::MUTED, style::FAINT)
            } else {
                ("Utilisée", style::SURFACE, style::INK, style::INK)
            };
            let peak = *h.iter().max().unwrap_or(&1) as f32;
            let bars = h.iter().fold(row![].spacing(4).height(52).align_y(Vertical::Bottom), |r, &c| {
                let height = (c as f32 / peak.max(1.0) * 52.0).max(3.0);
                r.push(container(Space::new()).width(Fill).height(height).style(style::rounded_fill(bar, 2.0)))
            });
            let body = column![
                row![text(pretty(&s.name)).size(15).font(BOLD).width(Fill), container(text(badge).size(11)).padding([3, 10]).style(style::pill(bg, fg))]
                    .align_y(Alignment::Center),
                column![bars, row![text("petit").size(11).color(style::MUTED), fill_x(), text("grand").size(11).color(style::MUTED)]].spacing(4),
                row![
                    text(format!("de {}", cell(s.min))).size(12).color(style::MUTED).width(Fill),
                    text(format!("moyenne {}", fmt::num(s.mean, 1))).size(12).color(style::MUTED).width(Fill).align_x(Horizontal::Center),
                    text(format!("à {}", cell(s.max))).size(12).color(style::MUTED).width(Fill).align_x(Horizontal::Right),
                ],
            ]
            .spacing(14);
            let c = container(body).padding([18, 20]).width(Fill);
            if is_target { c.style(style::accent_card) } else { c.style(style::card) }.into()
        })
        .collect();
    let mut grid = column![].spacing(16);
    let mut cards = cards.into_iter();
    loop {
        let chunk: Vec<El> = cards.by_ref().take(3).collect();
        if chunk.is_empty() {
            break;
        }
        let missing = 3 - chunk.len();
        let mut r = row(chunk).spacing(16);
        for _ in 0..missing {
            r = r.push(fill_x());
        }
        grid = grid.push(r);
    }

    let main = column![
        intro,
        preview,
        column![section("Vos colonnes"), text("Chaque barre indique le nombre de lignes par tranche de valeurs, de la plus petite à la plus grande.").size(13).color(style::MUTED)]
            .spacing(4),
        grid,
    ]
    .spacing(32);

    // ce qu'on prédit, et avec quoi
    let mut side = column![section(if guiding { "Que voulez-vous prédire ?" } else { "Ce que vous voulez prédire" }), gap(2.0)].spacing(8);
    side = if guiding {
        side.push(guide_panel(app, headers, &target))
    } else if app.target_node().is_some() {
        side.push(
            pick_list(headers.to_vec(), (!target.is_empty()).then(|| target.clone()), Message::SetTarget).padding(10).width(Fill).style(style::select),
        )
    } else {
        side.push(muted("Ajoutez un bloc « Choisir la cible » dans l'éditeur."))
    };
    side = side.push(gap(10.0)).push(section("Utiliser pour prédire")).push(gap(2.0));
    for h in headers.iter().filter(|h| **h != target) {
        let on = !load.params.excluded.contains(h);
        let name = h.clone();
        side = side.push(
            checkbox(on)
                .label(pretty(h))
                .size(18)
                .text_size(14)
                .spacing(10)
                .on_toggle(move |b| Message::ToggleFeature(name.clone(), b))
                .style(style::check),
        );
    }
    let ranges: Vec<f32> = d
        .stats
        .iter()
        .filter(|s| s.name != target && !load.params.excluded.contains(&s.name))
        .map(|s| s.max.abs().max(s.min.abs()))
        .collect();
    let (lo, hi) = ranges.iter().fold((f32::MAX, 0.0f32), |(a, b), v| (a.min(*v), b.max(*v)));
    if !guiding && hi > 0.0 && hi / lo.max(1e-3) > 50.0 {
        let has_norm = app.graph.nodes.iter().any(|n| n.kind == BlockType::Normalisation);
        let hint = format!(
            "Vos colonnes ont des échelles très différentes (de {} à {}) : {}",
            cell(lo),
            fmt::num(hi, 0),
            if has_norm { "le bloc « Normaliser » les harmonise." } else { "ajoutez « Normaliser » dans l'éditeur." }
        );
        side = side.push(gap(8.0)).push(container(text(hint).size(13)).padding(14).width(Fill).style(style::card));
    }
    // colonnes de texte : hors aperçu et hors cartes, utilisables seulement après encodage.
    // On peut les exclure (identifiants, dates…) comme les colonnes numériques.
    let texts = d.dataset.text_columns();
    if !texts.is_empty() {
        side = side.push(gap(10.0)).push(section("Colonnes de texte")).push(gap(2.0));
        for t in texts {
            let on = !load.params.excluded.iter().any(|e| e == t.name());
            let name = t.name().to_string();
            side = side.push(
                checkbox(on)
                    .label(format!("{} · texte", pretty(t.name())))
                    .size(18)
                    .text_size(14)
                    .spacing(10)
                    .on_toggle(move |b| Message::ToggleFeature(name.clone(), b))
                    .style(style::check),
            );
        }
        let has_encoder = app.text_is_encoded(load.id);
        let hint = if has_encoder {
            "Le bloc « Encoder le texte » transforme les colonnes cochées en colonnes 0 / 1. Décochez les identifiants et les dates : une valeur différente par ligne n'aide pas à prédire."
        } else {
            "Elles sont ignorées : ajoutez « Encoder le texte » dans l'éditeur, entre « Charger CSV » et « Choisir la cible », pour les utiliser."
        };
        if !guiding {
            side = side.push(gap(8.0)).push(container(text(hint).size(13)).padding(14).width(Fill).style(style::card));
        }
    }
    if !guiding {
        side = side.push(gap(12.0)).push(pill_wide("Retour à l'éditeur", Pill::Primary).on_press(Message::Nav(Page::Editeur)));
    }

    page_frame(main, side.into())
}

#[cfg(test)]
mod tests {
    use super::{KCurve, TreePath, depth_advice, path_sentence, threshold_text, value_and_threshold};
    use super::{Explanation, explanation_sentence, one_hot_sentence, push_sentence, ranked_contributions, row_values, signed, stability_note, validation_sentence, vote_confidence, vote_sentence};
    use crate::graph::BlockType;
    use crate::runner::{ValidationOut, Voter};
    use ml::model_selection::{
        cross_validation::{CrossValidationReport, FoldReport},
        kfold::SplitKind,
        scoring::Scoring,
    };

    // ---------- mesures ----------

    #[test]
    fn the_best_run_is_chosen_per_measure_and_ignores_runs_without_a_score() {
        use crate::runner::Metrics;
        let run = |metrics| crate::RunRecord {
            run: 1,
            node: 1,
            model: "",
            settings: String::new(),
            searched: false,
            stop: None,
            normalized: true,
            epochs: 0,
            metrics,
            validation: None,
        };
        let r2 = |r2| Some(Metrics::Regression { r2, mae: 1.0, rmse: 1.0 });
        let acc = |accuracy| Some(Metrics::Classification { accuracy, precision: 1.0, recall: 1.0, f1: 1.0, auc: None });
        let history = [run(r2(-2.5)), run(None), run(acc(0.7)), run(r2(0.9)), run(acc(0.99)), run(r2(0.4))];
        let mut best = super::best_runs(&history);
        best.sort();
        assert_eq!(best, [3, 4]);
        assert!(super::best_runs(&[run(None)]).is_empty());
    }

    #[test]
    fn a_negative_r2_is_not_read_as_a_share() {
        let say = |r2| super::score_sentence(&crate::runner::Metrics::Regression { r2, mae: 1.0, rmse: 1.0 });
        assert!(say(-2.573).contains("moins bien") && !say(-2.573).contains('%'));
        assert!(say(0.994).contains("99,4"));
    }

    // ---------- validation_sentence ----------

    #[test]
    fn validation_sentence_names_the_split_or_the_early_stop() {
        let fold = FoldReport { score: 0.8, n_train: 40, n_test: 10, positive_share: Some(0.5) };
        let mut v = ValidationOut {
            model: BlockType::KNearestNeighbors,
            settings: "k 3".into(),
            features: vec![],
            report: CrossValidationReport {
                scoring: Scoring::Accuracy,
                split: SplitKind::Stratified,
                n_splits: 5,
                folds: vec![fold; 2],
                mean: 0.8,
                std: 0.013,
                stopped_early: false,
            },
            duration: Default::default(),
        };
        assert_eq!(v.score(), "80,0 % ± 1,3");
        assert_eq!(validation_sentence(&v), "Bonnes réponses, moyenne ± écart-type sur 5 plis stratifiés.");
        v.report.stopped_early = true;
        assert_eq!(
            validation_sentence(&v),
            "Bonnes réponses, moyenne ± écart-type. Validation arrêtée avant la fin : la moyenne porte sur 2 plis sur 5."
        );
    }

    #[test]
    fn stability_note_judges_errors_relative_to_their_mean() {
        let fold = FoldReport { score: 0.8, n_train: 40, n_test: 10, positive_share: None };
        let note = |scoring, n, mean, std| {
            stability_note(&CrossValidationReport {
                scoring,
                split: SplitKind::KFold,
                n_splits: n,
                folds: vec![fold.clone(); n],
                mean,
                std,
                stopped_early: false,
            })
        };
        assert!(note(Scoring::R2, 5, 0.8, 0.01).unwrap().starts_with("Score stable"));
        assert!(note(Scoring::R2, 5, 0.8, 0.1).unwrap().starts_with("Score assez stable"));
        assert!(note(Scoring::Accuracy, 5, 0.8, 0.2).unwrap().starts_with("Score instable"));
        // 2 k€ d'écart : peu pour une erreur de 100, beaucoup pour une erreur de 4
        assert!(note(Scoring::Mae, 5, 100.0, 2.0).unwrap().starts_with("Score stable"));
        assert!(note(Scoring::Mae, 5, 4.0, 2.0).unwrap().starts_with("Score instable"));
        // une erreur nulle partout ne divise pas par zéro
        assert!(note(Scoring::Mae, 5, 0.0, 0.0).unwrap().starts_with("Score stable"));
        assert_eq!(note(Scoring::R2, 2, 0.8, 0.01), None);
        assert_eq!(note(Scoring::R2, 5, f32::NAN, f32::NAN), None);
    }

    // ---------- explication ----------

    #[test]
    fn ranked_contributions_keep_their_sum() {
        let names: Vec<String> = (0..9).map(|i| format!("col_{i}")).collect();
        let e = Explanation { base: 10.0, contributions: vec![1.0, -8.0, 2.0, 0.5, 3.0, -4.0, 5.0, 0.25, -1.5] };
        let items = ranked_contributions(&names, &e);
        assert_eq!(items[0], ("Col 1".to_string(), -8.0));
        assert_eq!(items.len(), 6);
        assert_eq!(items[5], ("4 autres colonnes".to_string(), 0.25));
        assert_eq!(e.base + items.iter().map(|i| i.1).sum::<f32>(), e.total());
        // une seule colonne de trop : la nommer prend autant de place
        let six = Explanation { base: 0.0, contributions: e.contributions[..6].to_vec() };
        assert!(ranked_contributions(&names[..6], &six).iter().all(|i| i.0.starts_with("Col ")));
    }

    #[test]
    fn signed_effects_are_readable() {
        assert_eq!(signed(45.23, 45.23), "+45,2");
        assert_eq!(signed(-12.1, 45.23), "−12,1");
        assert_eq!(signed(-0.01, 45.23), "0,0");
        assert_eq!(signed(0.0312, 0.0312), "+0,0312");
    }

    #[test]
    fn explanation_sentence_names_the_columns_that_matter() {
        let say = |items: &[(&str, f32)]| explanation_sentence(&items.iter().map(|(n, v)| (n.to_string(), *v)).collect::<Vec<_>>());
        assert_eq!(
            say(&[("Surface m2", 121.4), ("Distance", -33.6), ("Etage", 0.1)]).unwrap(),
            "« Surface m2 » fait monter la prédiction de 121,4 ; « Distance » la fait baisser de 33,6."
        );
        assert_eq!(
            say(&[("Surface m2", -121.4), ("Distance", -33.6)]).unwrap(),
            "« Surface m2 » fait baisser la prédiction de 121,4 ; « Distance » la fait aussi baisser de 33,6."
        );
        // la seconde pèse trop peu pour être citée
        assert_eq!(say(&[("Surface m2", 121.4), ("Etage", 0.3)]).unwrap(), "« Surface m2 » fait monter la prédiction de 121,4.");
        assert!(say(&[("Surface m2", 0.0), ("Etage", 0.0)]).unwrap().contains("proche de la moyenne"));
        assert_eq!(say(&[]), None);
    }

    #[test]
    fn quotes_never_break_from_their_word() {
        assert_eq!(super::keep_quotes("vers « oui » ou « non »."), "vers «\u{a0}oui\u{a0}» ou «\u{a0}non\u{a0}».");
    }

    #[test]
    fn push_sentence_shows_both_sides_when_they_matter() {
        let named = |items: &[(&str, f32)]| items.iter().map(|(n, v)| (n.to_string(), *v)).collect::<Vec<_>>();
        // réponse du modèle : le signe de la première colonne
        let say = |items: &[(&str, f32)]| push_sentence(&named(items), items.first().is_some_and(|i| i.1 > 0.0));
        assert_eq!(
            say(&[("Panier", 2.0), ("Visites", 1.5), ("Distance", -0.9)]).unwrap(),
            "« Panier » pousse le plus vers « oui » ; « Distance » pousse au contraire vers « non »."
        );
        assert_eq!(
            say(&[("Panier", -2.0), ("Visites", -1.5), ("Distance", 0.1)]).unwrap(),
            "« Panier » pousse le plus vers « non », suivie de « Visites »."
        );
        assert_eq!(say(&[("Panier", 2.0), ("Distance", -0.1)]).unwrap(), "« Panier » pousse le plus vers « oui ».");
        // le groupe final n'est jamais cité, même s'il pèse
        let grouped = [("A", 1.0), ("B", 0.9), ("C", 0.8), ("D", 0.7), ("E", 0.6), ("4 autres colonnes", -2.0)];
        assert_eq!(say(&grouped).unwrap(), "« A » pousse le plus vers « oui », suivie de « B ».");
        assert!(say(&[("Panier", 0.02)]).unwrap().contains("proche de la moyenne"));
        assert_eq!(say(&[]), None);

        // la plus forte pousse contre la réponse : la phrase commence par ce qui la soutient
        let items = named(&[("Distance", -2.0), ("Panier", 1.7), ("Visites", 0.9)]);
        assert_eq!(
            push_sentence(&items, true).unwrap(),
            "« Panier » pousse le plus vers « oui », malgré « Distance », qui pousse plus fort vers « non »."
        );
        assert_eq!(
            push_sentence(&items[..1], true).unwrap(),
            "Une ligne moyenne donnerait déjà « oui » ; « Distance » pousse vers « non », mais pas assez pour changer la réponse."
        );
    }

    #[test]
    fn depth_advice_names_the_kind_of_problem() {
        let curve = |k, test: &[f32]| KCurve { k, train: vec![1.0; test.len()], test: test.to_vec() };
        let s = depth_advice(&curve(4, &[0.7, 0.84, 0.84, 0.78]));
        assert!(s.starts_with("À la profondeur 2, l'arbre atteindrait 84\u{a0}%") && s.contains("contre 78\u{a0}%") && s.contains("par cœur"), "{s}");
        assert!(depth_advice(&curve(1, &[0.7, 0.84, 0.84])).ends_with("il lui manque des questions."));
        assert!(depth_advice(&curve(3, &[0.7, 0.845, 0.84])).contains("au mieux"));
    }

    #[test]
    fn a_path_shows_values_apart_from_their_threshold() {
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        assert_eq!(value_and_threshold(120.0, 82.5), pair("120", "82,5"));
        assert_eq!(value_and_threshold(0.0124, 0.0121), pair("0,0124", "0,0121"));
        assert_eq!(value_and_threshold(3.0, 3.0), pair("3", "3"));
        assert_eq!(value_and_threshold(20.000002, 20.0), pair("20", "20"));
        assert_eq!(threshold_text(100.0), "100");
        assert_eq!(threshold_text(0.0123), "0,0123");
        let step = crate::runner::TreeStep { column: "a".into(), value: 1.0, threshold: 2.0, below: true, rows: 12 };
        let path = |n: usize| TreePath { steps: vec![step.clone(); n], rows: 12, value: 0.92 };
        assert_eq!(path_sentence(&path(3), true), "3 questions mènent à un groupe de 12 lignes d'apprentissage, dont 92 % de « oui ».");
        assert_eq!(path_sentence(&path(1), false), "1 question mène à un groupe de 12 lignes d'apprentissage : la prédiction est leur moyenne.");
        assert!(path_sentence(&path(0), true).contains("aucune question"));
        let alone = TreePath { rows: 1, value: 0.0, ..path(7) };
        assert_eq!(path_sentence(&alone, true), "7 questions mènent à une seule ligne d'apprentissage, dont la réponse est « non » : l'arbre la répète.");
    }

    fn voters(answers: &[u8]) -> Vec<Voter> {
        answers.iter().map(|a| Voter { yes: *a == 1, distance: 0.5, values: vec![120.0, 3.5, 1.0, 2.0, 3.0, 4.0] }).collect()
    }

    #[test]
    fn vote_sentence_gives_the_count_and_the_answer() {
        assert_eq!(vote_sentence(&voters(&[1, 0, 1])), "2 des 3 lignes d'apprentissage les plus proches sont des « oui » : le modèle répond oui.");
        assert_eq!(vote_sentence(&voters(&[0, 0, 1])), "2 des 3 lignes d'apprentissage les plus proches sont des « non » : le modèle répond non.");
        assert!(vote_sentence(&voters(&[1, 1])).starts_with("Les 2 lignes d'apprentissage les plus proches sont toutes des « oui »"));
        assert!(vote_sentence(&voters(&[0])).ends_with("est un « non » : le modèle répond non."));
        // même règle que le moteur : l'égalité donne non
        assert!(vote_sentence(&voters(&[1, 0, 0, 1])).ends_with("2 « oui » et 2 « non ». Dans ce cas, le modèle répond non."));
    }

    #[test]
    fn vote_confidence_follows_the_majority_not_the_answer() {
        let starts = |answers: &[u8], s: &str| vote_confidence(&voters(answers)).unwrap().starts_with(s);
        assert!(starts(&[1, 1, 1, 1, 1], "Vote net") && starts(&[0, 0, 0, 0, 1], "Vote net"));
        assert!(starts(&[1, 1, 1, 1, 1, 0, 0], "Vote assez net"));
        assert!(starts(&[1, 1, 1, 1, 0, 0, 0], "Vote serré") && starts(&[0, 0, 1], "Vote serré"));
        assert!(starts(&[1], "Peu de voisins") && starts(&[0, 0], "Peu de voisins"));
        assert_eq!(vote_confidence(&voters(&[1, 0])), None);
        assert_eq!(vote_confidence(&voters(&[1, 0, 1, 0])), None);
        assert_eq!(vote_confidence(&[]), None);
    }

    #[test]
    fn row_values_stay_short() {
        let names: Vec<String> = ["surface_m2", "etage", "c", "d", "e", "f"].map(String::from).to_vec();
        let v = &voters(&[1])[0];
        assert_eq!(row_values(&names[..2], &v.values, 4), "surface m2 120 · etage 3,5");
        assert_eq!(row_values(&names, &v.values, 4), "surface m2 120 · etage 3,5 · c 1 · d 2 · et 2 autres colonnes");
    }

    // ---------- one_hot_sentence ----------

    #[test]
    fn one_hot_sentence_singular() {
        assert_eq!(one_hot_sentence(1, 1, 0), "1 colonne de texte transformée en 1 colonne 0 / 1.");
    }

    #[test]
    fn one_hot_sentence_plural() {
        assert_eq!(one_hot_sentence(2, 5, 0), "2 colonnes de texte transformées en 5 colonnes 0 / 1.");
        assert_eq!(one_hot_sentence(1, 3, 0), "1 colonne de texte transformée en 3 colonnes 0 / 1.");
    }

    #[test]
    fn one_hot_sentence_skipped_only() {
        assert_eq!(
            one_hot_sentence(1, 0, 1),
            "Aucune colonne 0 / 1 créée. 1 colonne de texte constante (une seule valeur) retirée."
        );
        assert_eq!(
            one_hot_sentence(2, 0, 2),
            "Aucune colonne 0 / 1 créée. 2 colonnes de texte constantes (une seule valeur) retirées."
        );
    }

    #[test]
    fn one_hot_sentence_mixed() {
        assert_eq!(
            one_hot_sentence(2, 3, 1),
            "1 colonne de texte transformée en 3 colonnes 0 / 1. 1 colonne de texte constante (une seule valeur) retirée."
        );
        assert_eq!(
            one_hot_sentence(5, 4, 3),
            "2 colonnes de texte transformées en 4 colonnes 0 / 1. 3 colonnes de texte constantes (une seule valeur) retirées."
        );
    }

    #[test]
    fn one_hot_sentence_zero_columns() {
        assert_eq!(one_hot_sentence(0, 0, 0), "Aucune colonne 0 / 1 créée.");
    }
}
