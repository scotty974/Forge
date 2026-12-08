//! Toutes les vues : barre du haut, éditeur (bibliothèque, toile, inspecteur),
//! pages Exécutions et Données, barre d'état.

use iced::alignment::{Horizontal, Vertical};
use iced::widget::{
    Id, Space, button, canvas, checkbox, column, container, mouse_area, pick_list, row, scrollable, slider, stack,
    text, text_input, toggler,
};
use iced::{Alignment, Color, Fill, FillPortion, Padding, mouse};

use crate::charts::{ConfusionChart, Icon, Logo, LossChart, Minimap, Play, ScatterChart};
use crate::editor::Editor;
use crate::graph::{BlockType, Category, Node, Params, type_color};
use crate::runner::{EvalOut, ModelOut, NodeOutput};
use crate::style::{self, BOLD, MONO};
use crate::{App, El, LRS, Message, NodeRun, Page, SEARCH_ID, fmt, lr_index};
use ml::pipelines::value::ValueType;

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

fn h1<'a>(s: &'a str) -> text::Text<'a> {
    text(s).size(30).font(BOLD)
}

fn section<'a>(s: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(s).size(17).font(BOLD)
}

fn field<'a>(s: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(s).size(14).font(BOLD)
}

fn small_caps<'a>(s: &str, color: Color) -> text::Text<'a> {
    text(s.to_uppercase()).size(12).font(BOLD).color(color)
}

fn dot<'a>(color: Color, size: f32) -> El<'a> {
    container(Space::new().width(size).height(size)).style(style::rounded_fill(color, size / 2.0)).into()
}

fn mono<'a>(s: impl text::IntoFragment<'a>) -> text::Text<'a> {
    text(s).size(13).font(MONO)
}

/// Une ligne « libellé ……… valeur » de l'inspecteur, avec un filet dessous.
fn kv<'a>(label: impl text::IntoFragment<'a>, value: impl Into<El<'a>>) -> El<'a> {
    column![
        row![text(label).size(14).color(style::MUTED), fill_x(), value.into()].align_y(Alignment::Center).padding([9, 0]),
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

fn cell(v: f32) -> String {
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

fn mini_card<'a>(label: impl ToString, value: String, color: Color) -> El<'a> {
    container(column![text(label.to_string()).size(13).color(style::MUTED), text(value).size(21).font(BOLD).color(color)].spacing(2))
        .padding([10, 12])
        .width(Fill)
        .style(style::card)
        .into()
}

fn stat_card<'a>(label: impl ToString, value: String, color: Color, sub: String) -> El<'a> {
    container(
        column![
            text(label.to_string()).size(14).color(style::MUTED),
            text(value).size(32).font(BOLD).color(color),
            text(sub).size(13).color(style::MUTED),
        ]
        .spacing(2),
    )
    .padding([18, 22])
    .width(Fill)
    .height(Fill)
    .style(style::stat_card)
    .into()
}

fn card<'a>(content: impl Into<El<'a>>) -> container::Container<'a, Message> {
    container(content).padding(24).width(Fill).style(style::card)
}

fn btn_rect<'a>(label: impl Into<El<'a>>, dark: bool) -> button::Button<'a, Message> {
    button(container(label).center_x(Fill))
        .width(Fill)
        .padding([11, 12])
        .style(if dark { dark_rect } else { style::btn_secondary })
}

fn dark_rect(theme: &iced::Theme, status: button::Status) -> button::Style {
    button::Style { border: iced::Border { radius: 12.0.into(), ..Default::default() }, ..style::btn_dark(theme, status) }
}

fn placeholder<'a>(title: &'a str, body: &'a str, action: Option<(&'a str, Message)>) -> El<'a> {
    let mut col = column![section(title), muted(body)].spacing(10).align_x(Alignment::Center);
    if let Some((label, msg)) = action {
        col = col.push(gap(8.0)).push(button(text(label).font(BOLD)).padding([11, 22]).style(dark_rect).on_press(msg));
    }
    container(col).center(Fill).into()
}

// ---------- vue principale ----------

pub fn view(app: &App) -> El<'_> {
    let body: El = match app.page {
        Page::Editeur => editor_page(app),
        Page::Executions => executions_page(app),
        Page::Donnees => data_page(app),
    };
    let main = column![header(app), hline(), container(body).height(Fill), hline(), status_bar(app)];
    let main: El = if app.drop_hover {
        stack![
            main,
            container(
                container(
                    container(
                        column![
                            canvas(Icon(BlockType::LoadCsv)).width(44).height(44),
                            text("Déposez le fichier CSV").size(22).font(BOLD).color(style::BRAISE),
                            muted("Il sera chargé dans le bloc « Charger CSV » (créé au besoin)."),
                        ]
                        .spacing(10)
                        .align_x(Alignment::Center),
                    )
                    .padding([28, 40])
                    .style(style::card),
                )
                .center(Fill)
                .style(|_| container::Style {
                    background: Some(Color { a: 0.06, ..style::BRAISE }.into()),
                    border: iced::Border { color: style::BRAISE, width: 2.0, radius: 18.0.into() },
                    ..Default::default()
                }),
            )
            .padding(16)
            .style(|_| container::Style { background: Some(Color { a: 0.93, ..style::WHITE }.into()), ..Default::default() }),
        ]
        .into()
    } else {
        main.into()
    };

    let message = app.error.as_ref().map(|e| (e, style::BRAISE)).or(app.notice.as_ref().map(|n| (n, style::WHITE)));
    match message {
        Some((msg, color)) => {
            let toast = container(
                row![
                    text(msg.as_str()).size(14).color(color),
                    button(text("×").size(17).color(style::WHITE))
                        .padding([0, 6])
                        .style(|_, _| button::Style::default())
                        .on_press(Message::DismissToast),
                ]
                .spacing(14)
                .align_y(Alignment::Center),
            )
            .padding([11, 16])
            .max_width(640)
            .style(style::tooltip);
            stack![
                main,
                container(toast).width(Fill).height(Fill).align_x(Horizontal::Center).align_y(Vertical::Bottom).padding(48)
            ]
            .into()
        }
        None => main.into(),
    }
}

fn header(app: &App) -> El<'_> {
    let brand = row![
        canvas(Logo).width(32).height(28),
        text("Forge").size(21).font(BOLD),
        text("Studio").size(21).font(BOLD).color(style::BRAISE),
        container(Space::new()).width(1).height(22).style(style::fill(style::LINE)),
        text("Projets").size(15).color(style::MUTED),
        text("/").size(15).color(style::WIRE_IDLE),
        text(app.project_name()).size(15).font(BOLD),
        text(if app.unsaved { "•" } else { "" }).size(15).color(style::AMBRE),
        project_actions(app),
    ]
    .spacing(10)
    .align_y(Alignment::Center);

    let tab = |label: &'static str, page: Page| {
        button(text(label).size(15)).padding([6, 16]).style(style::segment(app.page == page)).on_press(Message::Nav(page))
    };
    let tabs = container(row![tab("Éditeur", Page::Editeur), tab("Exécutions", Page::Executions), tab("Données", Page::Donnees)].spacing(2))
        .padding(3)
        .style(style::segment_track);

    let (label, color) = app.status();
    let status = row![dot(color, 8.0), text(label).size(14).color(style::MUTED)].spacing(8).align_y(Alignment::Center);

    let actions: El = if app.is_running() {
        row![
            button(text(if app.paused { "Reprendre" } else { "Pause" }).size(14).font(BOLD))
                .padding([9, 18])
                .style(style::btn_outline)
                .on_press(Message::TogglePause),
            button(row![text("■").size(12), text("Arrêter").size(14).font(BOLD)].spacing(8).align_y(Alignment::Center))
                .padding([9, 18])
                .style(style::btn_outline)
                .on_press(Message::StopTraining),
        ]
        .spacing(8)
        .into()
    } else {
        button(
            row![
                canvas(Play).width(10).height(11),
                text("Lancer").size(15).font(BOLD),
                container(text("Ctrl ↵").size(11).font(MONO)).padding([1, 6]).style(style::kbd_dark),
            ]
            .spacing(9)
            .align_y(Alignment::Center),
        )
        .padding([8, 14])
        .style(dark_rect)
        .on_press(Message::Launch)
        .into()
    };

    row![
        container(brand).width(Fill),
        tabs,
        container(row![status, actions].spacing(18).align_y(Alignment::Center)).width(Fill).align_x(Horizontal::Right),
    ]
    .padding([9, 16])
    .align_y(Alignment::Center)
    .into()
}

/// Ouvrir, Enregistrer, Enregistrer sous : le pipeline en fichier `.forge`.
fn project_actions(app: &App) -> El<'_> {
    let action = |label: &'static str, hint: &'static str, msg: Option<Message>| {
        button(
            row![text(label).size(13), text(hint).size(11).font(MONO).color(style::MUTED)]
                .spacing(6)
                .align_y(Alignment::Center),
        )
        .padding([5, 9])
        .style(style::btn_ghost)
        .on_press_maybe(msg)
    };
    row![
        action("Ouvrir", "Ctrl O", (!app.is_running()).then_some(Message::OpenProject(None))),
        action("Enregistrer", "Ctrl S", Some(Message::SaveProject)),
        action("Enregistrer sous", "", Some(Message::SaveProjectAs)),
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
    let mut col = column![field("Projets récents")].spacing(2);
    for path in app.recent_projects.iter().take(5) {
        col = col.push(
            button(
                row![
                    mono(crate::files::file_name(path)).width(Fill),
                    text(crate::files::folder_name(path)).size(12).color(style::MUTED),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            )
            .width(Fill)
            .padding([6, 8])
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
    let mut legend = row![].spacing(14).align_y(Alignment::Center);
    for ty in [ValueType::Dataset, ValueType::Features, ValueType::Target, ValueType::Model, ValueType::Report] {
        legend = legend.push(row![dot(type_color(ty), 7.0), text(ty.name()).size(13).color(style::MUTED)].spacing(6).align_y(Alignment::Center));
    }
    row![
        text(counts).size(13).color(style::MUTED),
        row![dot(color, 7.0), text(label).size(13).color(style::MUTED)].spacing(6).align_y(Alignment::Center),
        fill_x(),
        legend,
    ]
    .spacing(20)
    .padding([6, 16])
    .align_y(Alignment::Center)
    .into()
}

// ---------- éditeur ----------

fn editor_page(app: &App) -> El<'_> {
    let mut center = column![canvas_area(app)];
    if app.run_panel {
        center = center.push(hline()).push(run_panel(app));
    }
    row![
        library(app),
        vline(),
        container(center).width(Fill).height(Fill),
        vline(),
        container(inspector(app)).width(310).height(Fill).style(style::white),
    ]
    .into()
}

fn library(app: &App) -> El<'_> {
    let query = app.library_query.to_lowercase();
    let search = stack![
        text_input("Rechercher un bloc", &app.library_query)
            .id(Id::new(SEARCH_ID))
            .on_input(Message::LibraryQuery)
            .padding(Padding { top: 9.0, right: 40.0, bottom: 9.0, left: 12.0 })
            .size(15)
            .style(style::search),
        container(container(text("/").size(12).font(MONO)).padding([0, 6]).style(style::kbd_light))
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
        list = list.push(gap(10.0)).push(small_caps(cat.label(), style::MUTED)).push(gap(4.0));
        for kind in blocks {
            let picked = app.library_pick == Some(kind);
            let item = container(row![canvas(Icon(kind)).width(26).height(26), text(kind.title()).size(15)].spacing(12).align_y(Alignment::Center))
                .padding([6, 8])
                .width(Fill)
                .style(move |t| {
                    let s = style::library_item(picked)(t, button::Status::Active);
                    container::Style { background: s.background, border: s.border, ..Default::default() }
                });
            list = list.push(mouse_area(item).on_press(Message::LibraryPress(kind)).interaction(mouse::Interaction::Grab));
        }
    }

    let mut top = column![text("Blocs").size(16).font(BOLD), search].spacing(10);
    if !app.library_query.is_empty() {
        top = top.push(text(format!("{count} résultat{}", if count > 1 { "s" } else { "" })).size(13).color(style::MUTED));
    }
    column![
        scrollable(container(column![top, list]).padding([16, 14])).height(Fill),
        hline(),
        container(muted("Glissez un bloc sur le canevas, puis reliez une sortie à une entrée du même type.")).padding([14, 16]),
    ]
    .width(240)
    .into()
}

fn canvas_area(app: &App) -> El<'_> {
    let mut layers: Vec<El> = vec![canvas(Editor { app }).width(Fill).height(Fill).into()];

    if app.graph.nodes.is_empty() && app.placing.is_none() {
        layers.push(
            container(
                column![
                    section("L'atelier est vide"),
                    muted("Glissez « Charger CSV » depuis la bibliothèque pour commencer,"),
                    muted("ou déposez directement un fichier CSV sur la fenêtre."),
                    muted("Puis reliez chaque sortie à une entrée du même type."),
                ]
                .spacing(6)
                .align_x(Alignment::Center),
            )
            .center(Fill)
            .into(),
        );
    }

    let zoom_btn = |label: &'static str, msg: Message| {
        button(text(label).size(16)).padding([2, 10]).style(style::btn_ghost).on_press(msg)
    };
    let zoom = container(
        row![
            zoom_btn("−", Message::ZoomStep(1.0 / 1.2)),
            text(format!("{} %", (app.zoom * 100.0).round())).size(13).font(MONO).width(52).align_x(Horizontal::Center),
            zoom_btn("+", Message::ZoomStep(1.2)),
            container(Space::new()).width(1).height(18).style(style::fill(style::LINE)),
            zoom_btn("⤢", Message::Fit),
        ]
        .spacing(2)
        .align_y(Alignment::Center),
    )
    .padding(4)
    .style(style::floating);

    let mut bottom = row![zoom, fill_x()].align_y(Alignment::End);
    if !app.graph.nodes.is_empty() {
        let highlight = app.selected.or_else(|| app.node_runs.iter().find(|(_, r)| **r == NodeRun::Running).map(|(id, _)| *id));
        bottom = bottom.push(
            container(canvas(Minimap { graph: &app.graph, highlight }).width(Fill).height(Fill))
                .width(150)
                .height(100)
                .style(style::minimap),
        );
    }
    layers.push(container(bottom).height(Fill).align_y(Vertical::Bottom).padding(16).into());
    stack(layers).into()
}

fn run_panel(app: &App) -> El<'_> {
    let model = app.model_id();
    let losses: &[f32] = model.and_then(|m| app.losses_of(m)).unwrap_or(&[]);
    let n = losses.len();
    let x_max = if app.is_running() { nice_ceil(n as f32 * 1.4) } else { n.max(1) };
    let early = app.model_out().is_some_and(ModelOut::early_stopped);
    let digits = loss_digits(model.and_then(|m| app.graph.kind(m)));
    let summary = match losses.last() {
        Some(l) => format!("epoch {} · loss {}", fmt::int(n), fmt::num(*l, digits)),
        None => String::new(),
    };

    let mut head = row![
        column![text("Courbe de loss").size(15).font(BOLD), container(Space::new()).width(112).height(2).style(style::fill(style::BRAISE))]
            .spacing(8),
        fill_x(),
        text(summary).size(13).font(MONO).color(style::MUTED),
    ]
    .spacing(14)
    .align_y(Alignment::Center);
    if !app.is_running() {
        head = head.push(button(text("×").size(17).color(style::MUTED)).padding([0, 8]).style(style::btn_ghost).on_press(Message::CloseRunPanel));
    }

    let mut journal = column![].spacing(5);
    for line in &app.journal {
        let label = if line.sub { format!("   {}", line.label) } else { format!("›  {}", line.label) };
        journal = journal.push(
            row![
                text(label).size(13).font(MONO).color(if line.sub { style::MUTED } else { style::INK }),
                fill_x(),
                text(line.status.as_str()).size(13).font(MONO).color(line.color),
            ]
            .padding(Padding { right: 12.0, ..Padding::ZERO }),
        );
    }

    column![
        container(head).padding(Padding { top: 12.0, right: 16.0, bottom: 0.0, left: 20.0 }),
        hline(),
        row![
            container(canvas(LossChart { losses, x_max, live: app.is_running(), early_stop: early }).width(Fill).height(Fill))
                .padding([10, 14])
                .width(FillPortion(3)),
            vline(),
            column![
                container(text("Journal").size(13).font(BOLD).color(style::MUTED)).padding(Padding { top: 10.0, left: 14.0, ..Padding::ZERO }),
                scrollable(container(journal).padding([8, 14])).anchor_bottom().height(Fill),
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
fn panel<'a>(kicker: (&str, Color), title: String, tag: String, body: El<'a>, footer: Option<El<'a>>) -> El<'a> {
    let head = column![
        small_caps(kicker.0, kicker.1),
        row![text(title).size(21).font(BOLD).width(Fill), text(tag).size(12).font(MONO).color(style::MUTED)].align_y(Alignment::Center),
    ]
    .spacing(4)
    .padding([18, 20]);
    let mut col = column![head, hline(), scrollable(container(body).padding([16, 20]).width(Fill)).height(Fill)];
    if let Some(f) = footer {
        col = col.push(hline()).push(container(f).padding([14, 20]));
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
    let end = |label: &'static str, node: Option<&Node>, port: &str, ty: Option<ValueType>| -> El<'_> {
        let body: El = match node {
            Some(n) => column![
                text(n.kind.title()).size(15).font(BOLD),
                mono(format!("{port} · {}", ty.map_or("?", |t| t.name()))).color(style::MUTED),
            ]
            .spacing(2)
            .into(),
            None => muted("Survolez une entrée").into(),
        };
        container(column![text(label).size(13).color(style::MUTED), body].spacing(4)).padding([12, 14]).width(Fill).style(style::card).into()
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
                let (icon, color) = if ok { ("✓", style::PATINE) } else { ("✕", style::BRAISE) };
                body = body.push(kv(label, text(icon).size(15).font(BOLD).color(color)));
            }
        }
        None => body = body.push(muted(format!("Les entrées de type {} sont en couleur, les autres sont grisées.", w.ty.name()))),
    }
    panel(
        ("Inspecteur", style::MUTED),
        "Nouveau lien".into(),
        "en cours".into(),
        body.into(),
        Some(muted("Relâchez pour relier. Échap annule. Les entrées d'un autre type sont grisées.").into()),
    )
}

fn run_inspector(app: &App) -> El<'_> {
    let (done, total, current) = app.run_progress();
    let model = app.model_id().and_then(|m| app.graph.node(m));
    let losses = model.and_then(|m| app.live_losses.get(&m.id)).map_or(&[][..], Vec::as_slice);
    let current_title = current.and_then(|c| app.graph.kind(c)).map_or("—", BlockType::title);
    let planned = match model {
        Some(m) if m.kind.is_iterative() && m.params.early_stop => {
            format!("tol {} ou {}", fmt::short(m.params.tol), fmt::int(m.params.epochs))
        }
        Some(m) if m.kind.is_iterative() => format!("{} epochs", fmt::int(m.params.epochs)),
        _ => "calcul direct".into(),
    };
    let loss_title = format!("Loss ({})", model.map_or("MSE", |m| crate::runner::loss_name(m.kind)));
    let digits = loss_digits(model.map(|m| m.kind));
    let body = column![
        row![
            mini_card("Epoch", fmt::int(losses.len()), style::INK),
            mini_card(loss_title, losses.last().map_or("—".into(), |l| fmt::num(*l, digits)), style::INK),
        ]
        .spacing(10),
        gap(10.0),
        field("Progression du pipeline"),
        kv("Blocs terminés", mono(format!("{done} sur {total}"))),
        kv("Bloc en cours", mono(current_title)),
        kv("Arrêt prévu", mono(planned)),
        gap(10.0),
        muted("Arrêter l'entraînement garde le modèle tel qu'il est et poursuit vers Évaluer. Annuler stoppe tout le pipeline."),
    ]
    .spacing(6);
    let footer = row![
        btn_rect(text("Annuler tout").size(14).font(BOLD), false).on_press(Message::CancelAll),
        btn_rect(text("Arrêter l'entraînement").size(14).font(BOLD).color(style::WHITE), true).on_press(Message::StopTraining),
    ]
    .spacing(10);
    let kicker = model.map_or(Category::Model, |m| m.kind.category());
    panel(
        (kicker.label(), kicker.color()),
        model.map_or("Exécution".into(), |m| m.kind.title().into()),
        model.map_or(String::new(), |m| format!("bloc #{}", m.id)),
        body.into(),
        Some(footer.into()),
    )
}

/// Liste de fichiers chargeables en un clic.
fn file_list<'a>(id: usize, paths: &[&String], show_folder: bool) -> El<'a> {
    let mut col = column![].spacing(2);
    for path in paths {
        let mut line = row![mono(crate::files::file_name(path)).width(Fill)].spacing(8).align_y(Alignment::Center);
        if show_folder {
            line = line.push(text(crate::files::folder_name(path)).size(12).color(style::MUTED));
        }
        col = col.push(
            button(line)
                .width(Fill)
                .padding([6, 8])
                .style(style::btn_ghost)
                .on_press(Message::LoadPath(id, (*path).clone())),
        );
    }
    col.into()
}

fn ports_list<'a>(kind: BlockType) -> El<'a> {
    let mut col = column![field("Ports"), gap(2.0)];
    for (port, dir) in kind.inputs().into_iter().map(|p| (p, "entrée")).chain(kind.outputs().into_iter().map(|p| (p, "sortie"))) {
        col = col.push(kv_row(port.ty, port.name, muted(dir).into()));
    }
    col.into()
}

fn kv_row<'a>(ty: ValueType, name: &'static str, right: El<'a>) -> El<'a> {
    column![
        row![dot(type_color(ty), 9.0), mono(name).width(70), right].spacing(12).align_y(Alignment::Center).padding([9, 0]),
        hline(),
    ]
    .into()
}

fn defaults_of<'a>(kind: BlockType) -> Vec<(&'static str, String)> {
    let d = Params::for_kind(kind);
    match kind {
        BlockType::LoadCsv => vec![("Fichier", "à choisir".into())],
        BlockType::SelectTarget => vec![("Colonne cible", "dernière colonne".into())],
        BlockType::TrainTestSplit => vec![("Part de test", format!("{} %", d.test_size * 100.0)), ("Graine", "42".into())],
        BlockType::Normalisation => vec![("Méthode", "standard".into())],
        BlockType::SimpleRegression => vec![("Méthode", "moindres carrés".into())],
        BlockType::MultipleRegression | BlockType::LogisticRegression => vec![
            ("Learning rate", fmt::short(d.lr)),
            ("Epochs maximum", fmt::int(d.epochs)),
            ("Arrêt anticipé", "désactivé".into()),
        ],
        BlockType::Evaluate => vec![("Métriques", "R², MAE ou accuracy, précision, rappel, F1".into())],
    }
}

/// Décimales pour afficher une loss : la log loss reste petite (< 1).
fn loss_digits(kind: Option<BlockType>) -> usize {
    if kind.is_some_and(BlockType::is_classifier) { 3 } else { 1 }
}

fn preview_inspector<'a>(kind: BlockType) -> El<'a> {
    let mut body = column![text(kind.description()).size(15), gap(10.0), ports_list(kind), gap(14.0), field("Réglages par défaut")].spacing(6);
    for (label, value) in defaults_of(kind) {
        body = body.push(kv(label, mono(value)));
    }
    panel(
        (kind.category().label(), kind.color()),
        kind.title().into(),
        "aperçu".into(),
        body.into(),
        Some(muted("Glissez sur le canevas, ou appuyez sur ↵ pour l'ajouter au centre.").into()),
    )
}

fn node_inspector<'a>(app: &'a App, node: &'a Node) -> El<'a> {
    let d = &app.draft;
    let has_draft = matches!(
        node.kind,
        BlockType::MultipleRegression | BlockType::LogisticRegression | BlockType::TrainTestSplit | BlockType::SelectTarget
    );
    let mut body = column![].spacing(8);

    match node.kind {
        BlockType::LoadCsv => {
            let name = std::path::Path::new(&node.params.path)
                .file_name()
                .map_or("Aucun fichier".to_string(), |n| n.to_string_lossy().to_string());
            body = body.push(field("Fichier")).push(
                row![
                    mono(name).width(Fill),
                    button(text("Parcourir…").size(14)).padding([7, 12]).style(style::btn_secondary).on_press(Message::ChooseFile(node.id)),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
            if let Some(data) = app.datasets.get(&node.params.path) {
                body = body
                    .push(gap(4.0))
                    .push(kv("Lignes", mono(fmt::int(data.dataset.n_row()))))
                    .push(kv("Colonnes", mono(data.dataset.n_cols().to_string())))
                    .push(kv("Séparateur", mono(data.separator)));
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
                .push(muted("Les colonnes à ignorer se choisissent dans l'onglet Données."));
        }
        BlockType::SelectTarget => {
            let headers = app.headers_for(node.id);
            body = body.push(field("Colonne cible"));
            body = if headers.is_empty() {
                body.push(muted("Reliez d'abord un bloc « Charger CSV » avec un fichier."))
            } else {
                body.push(pick_list(headers, d.target.clone(), Message::DraftTarget).padding(10).width(Fill).style(style::select))
                    .push(muted("Toutes les autres colonnes deviennent les variables x."))
            };
        }
        BlockType::TrainTestSplit => {
            let pct = (d.test_size * 100.0).round() as u32;
            body = body
                .push(row![field("Part de test"), fill_x(), mono(format!("{pct} %")).color(style::AMBRE)])
                .push(slider(0.05..=0.5, d.test_size, Message::DraftTestSize).step(0.05_f32).style(style::range))
                .push(gap(6.0))
                .push(row![field("Mélanger (graine 42)"), fill_x(), toggler(d.shuffle).on_toggle(Message::DraftShuffle).size(20).style(style::switch)])
                .push(muted("Sans mélange, les dernières lignes du fichier servent de test."));
        }
        BlockType::MultipleRegression | BlockType::LogisticRegression => {
            let normalized = app
                .graph
                .input_link(node.id, ml::pipelines::block::X)
                .is_some_and(|e| app.graph.kind(e.from) == Some(BlockType::Normalisation));
            let lr_i = fmt::parse(&d.lr).map_or(6, lr_index);
            body = body
                .push(field("Learning rate"))
                .push(text_input("0,01", &d.lr).on_input(Message::DraftLr).font(MONO).padding(10).size(14).style(style::input))
                .push(
                    slider(0.0..=(LRS.len() - 1) as f32, lr_i as f32, |v| Message::DraftLrIndex(v.round() as usize))
                        .step(1.0_f32)
                        .style(style::range),
                )
                .push(text("Pas de chaque mise à jour des poids.").size(13).color(style::MUTED))
                .push(gap(6.0))
                .push(field("Epochs maximum"))
                .push(text_input("1000", &d.epochs).on_input(Message::DraftEpochs).font(MONO).padding(10).size(14).style(style::input))
                .push(gap(6.0))
                .push(row![field("Arrêt anticipé"), fill_x(), toggler(d.early_stop).on_toggle(Message::DraftEarlyStop).size(20).style(style::switch)]);
            if d.early_stop {
                body = body
                    .push(field("Tolérance"))
                    .push(text_input("1e-6", &d.tol).on_input(Message::DraftTol).font(MONO).padding(10).size(14).style(style::input))
                    .push(text("S'arrête quand la loss gagne moins que cette valeur.").size(13).color(style::MUTED));
            }
            let hint = match (node.kind.is_classifier(), normalized) {
                (false, true) => "Les données arrivent normalisées : un learning rate entre 0,001 et 0,05 convient.",
                (false, false) => {
                    "Les données ne sont pas normalisées : gardez un learning rate faible (≤ 0,001) ou ajoutez une normalisation."
                }
                (true, true) => "Les données arrivent normalisées : un learning rate entre 0,05 et 0,5 convient. La cible doit valoir 0 ou 1.",
                (true, false) => {
                    "Les données ne sont pas normalisées : ajoutez une normalisation pour converger plus vite. La cible doit valoir 0 ou 1."
                }
            };
            body = body.push(gap(4.0)).push(
                container(row![text("ⓘ").size(15).color(style::MUTED), text(hint).size(13)].spacing(10)).padding(12).width(Fill).style(style::info_box),
            );
        }
        kind => body = body.push(text(kind.description()).size(15)),
    }
    if let Some(e) = &d.error {
        body = body.push(text(e.as_str()).size(13).color(style::BRAISE));
    }

    // ports, avec ce qui y est branché
    body = body.push(gap(10.0)).push(field("Ports"));
    for port in node.kind.inputs() {
        let right: El = match app.graph.input_link(node.id, port.name) {
            Some(e) => text(format!("← {} · {}", app.graph.kind(e.from).map_or("?", BlockType::title), e.from_port))
                .size(13)
                .color(style::MUTED)
                .into(),
            None => text("non branchée").size(13).color(style::AMBRE).into(),
        };
        body = body.push(kv_row(port.ty, port.name, right));
    }
    for port in node.kind.outputs() {
        let links = app.graph.output_links(node.id, port.name);
        let right: El = if links.is_empty() {
            text("libre").size(13).color(style::MUTED).into()
        } else {
            let names: Vec<String> =
                links.iter().map(|e| format!("{} · {}", app.graph.kind(e.to).map_or("?", BlockType::title), e.to_port)).collect();
            text(format!("→ {}", names.join(", "))).size(13).color(style::MUTED).into()
        };
        body = body.push(kv_row(port.ty, port.name, right));
    }

    // dernière exécution
    if let Some(out) = app.result.as_deref().and_then(|r| r.nodes.get(&node.id)) {
        body = body.push(gap(10.0)).push(field("Dernière exécution"));
        let status = if app.dirty { mono("à relancer").color(style::AMBRE) } else { mono("terminé").color(style::PATINE) };
        body = body.push(kv("Statut", status));
        match out {
            NodeOutput::Load { rows, cols } => body = body.push(kv("Données lues", mono(format!("{} × {cols}", fmt::int(*rows))))),
            NodeOutput::Target { features } => body = body.push(kv("Variables x", mono(features.to_string()))),
            NodeOutput::Split { train, test } => {
                body = body.push(kv("Train", mono(fmt::int(*train)))).push(kv("Test", mono(fmt::int(*test))));
            }
            NodeOutput::Model(m) => {
                body = body
                    .push(kv("Epochs effectuées", mono(fmt::int(m.epochs))))
                    .push(kv("Arrêt", mono(m.stop.label())))
                    .push(kv("Durée", mono(fmt::duration_ms(m.duration))))
                    .push(kv(format!("{} train", m.score_name()), mono(fmt::num(m.train_score, 3))));
            }
            NodeOutput::Eval(e) => {
                body = body.push(kv(format!("{} test", e.metrics.score_name()), mono(fmt::num(e.metrics.score(), 3))))
            }
            NodeOutput::Norm => {}
        }
    }

    let footer: El = if has_draft {
        column![
            row![
                btn_rect(text("Réinitialiser").size(14).font(BOLD), false).on_press(Message::ResetDraft),
                btn_rect(text("Appliquer").size(14).font(BOLD).color(style::WHITE), true).on_press(Message::ApplyDraft),
            ]
            .spacing(10),
            row![
                button(text("Dupliquer").size(13)).padding(0).style(style::btn_link).on_press(Message::Duplicate),
                fill_x(),
                button(text("Supprimer le bloc").size(13).font(BOLD)).padding(0).style(style::btn_link).on_press(Message::DeleteSelected),
            ],
        ]
        .spacing(12)
        .into()
    } else {
        row![
            btn_rect(text("Dupliquer").size(14).font(BOLD), false).on_press(Message::Duplicate),
            btn_rect(text("Supprimer").size(14).font(BOLD).color(style::WHITE), true).on_press(Message::DeleteSelected),
        ]
        .spacing(10)
        .into()
    };
    let cat = node.kind.category();
    panel((cat.label(), cat.color()), node.kind.title().into(), format!("bloc #{}", node.id), body.into(), Some(footer))
}

fn results_inspector<'a>(app: &'a App, node: &'a Node, e: &'a crate::runner::EvalOut) -> El<'a> {
    let model = app.fresh_result().and_then(|r| r.model(e.model));
    let all = e.metrics.all();
    let mut cards = row![].spacing(8);
    for (name, value) in all.iter().take(2) {
        cards = cards.push(mini_card(format!("{name} test"), value.clone(), style::INK));
    }
    cards = cards.push(mini_card("Epochs", model.map_or("—".into(), |m| fmt::int(m.epochs)), style::INK));
    let mut body = column![cards].spacing(8);
    for (name, value) in all.iter().skip(2) {
        body = body.push(kv(format!("{name} test"), mono(value.clone())));
    }
    body = body.push(gap(8.0)).push(field(prediction_title(e))).push(prediction_chart(e, String::new(), 210.0));
    if let Some(m) = model {
        body = body.push(gap(8.0)).push(field("Poids des variables")).push(signed_weights(m, true));
        let note = if m.scaling.is_some() { "Poids sur données normalisées." } else { "Poids sur données brutes." };
        let effect = if m.is_classifier() { "En bleu : pousse vers la classe 0." } else { "En bleu : effet négatif sur la cible." };
        body = body.push(text(format!("{note} {effect}")).size(13).color(style::MUTED));
    }
    let footer = row![
        btn_rect(text("Copier le rapport").size(14).font(BOLD), false).on_press(Message::CopyReport),
        btn_rect(text("Exporter le modèle").size(14).font(BOLD).color(style::WHITE), true).on_press(Message::ExportModel),
    ]
    .spacing(10);
    panel(("Évaluation", style::PATINE), node.kind.title().into(), format!("bloc #{}", node.id), body.into(), Some(footer.into()))
}

fn overview_inspector(app: &App) -> El<'_> {
    let mut body = column![].spacing(6);
    if app.graph.nodes.is_empty() {
        body = body.push(field("Pour commencer"));
        for (i, step) in [
            "Glissez « Charger CSV » et choisissez un fichier.",
            "Ajoutez « Choisir la cible », puis un « Train / test split ».",
            "Une « Normalisation », une « Régression multiple » et « Évaluer ».",
            "Reliez chaque sortie à l'entrée du même type, puis Ctrl ↵.",
        ]
        .into_iter()
        .enumerate()
        {
            body = body.push(row![mono(format!("{}", i + 1)).color(style::BRAISE), text(step).size(14)].spacing(10).padding([6, 0]));
        }
        if let Some(recent) = recent_projects(app) {
            body = body.push(gap(12.0)).push(recent);
        }
        body = body.push(gap(6.0)).push(muted("Ctrl O ouvre un projet .forge ; vous pouvez aussi le déposer sur la fenêtre."));
    } else {
        body = body.push(field("Vérifications"));
        let missing = app.graph.unconnected_inputs();
        if missing.is_empty() {
            body = body.push(kv("Toutes les entrées sont branchées", text("✓").size(15).color(style::PATINE)));
        }
        for (id, port) in missing.iter().take(8) {
            let title = app.graph.kind(*id).map_or("?", BlockType::title);
            body = body.push(kv(format!("{title} · {port}"), text("non branchée").size(13).color(style::AMBRE)));
        }
        for n in &app.graph.nodes {
            if n.kind == BlockType::LoadCsv && n.params.path.is_empty() {
                body = body.push(kv(format!("Bloc #{} : fichier", n.id), text("à choisir").size(13).color(style::AMBRE)));
            }
            if n.kind == BlockType::SelectTarget && n.params.target.is_empty() {
                body = body.push(kv(format!("Bloc #{} : cible", n.id), text("à choisir").size(13).color(style::AMBRE)));
            }
        }
        if let (Some(m), Some(e)) = (app.model_out(), app.eval_out()) {
            body = body
                .push(gap(10.0))
                .push(field("Dernière exécution"));
            for (name, value) in e.metrics.all() {
                body = body.push(kv(format!("{name} test"), mono(value)));
            }
            body = body.push(kv("Epochs", mono(fmt::int(m.epochs))));
        }
        body = body.push(gap(10.0)).push(muted("Cliquez sur un bloc pour le régler. Tirez depuis un port de sortie pour créer un lien."));
    }
    panel(
        ("Pipeline", style::MUTED),
        app.project_name(),
        format!("{} blocs", app.graph.nodes.len()),
        body.into(),
        Some(muted("Ctrl ↵ lance le pipeline · Suppr retire le bloc sélectionné · / cherche un bloc.").into()),
    )
}

/// Poids signés : braise si positif, acier si négatif.
fn signed_weights<'a>(m: &ModelOut, raw_names: bool) -> El<'a> {
    let mut items: Vec<(String, f32)> = m
        .features
        .iter()
        .map(|f| if raw_names { f.clone() } else { pretty(f) })
        .zip(m.weights.iter().copied())
        .collect();
    items.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    let max = items.first().map_or(1.0, |i| i.1.abs()).max(1e-9);

    let mut col = column![].spacing(10);
    for (name, w) in items {
        let a = ((w.abs() / max) * 1000.0).round().clamp(14.0, 1000.0) as u16;
        let color = if w < 0.0 { style::ACIER } else { style::BRAISE };
        let mut bar = row![container(Space::new()).width(FillPortion(a)).height(7).style(style::rounded_fill(color, 4.0))];
        if a < 1000 {
            bar = bar.push(Space::new().width(FillPortion(1000 - a)));
        }
        col = col.push(
            row![
                text(name).size(if raw_names { 12 } else { 14 }).font(if raw_names { MONO } else { iced::Font::DEFAULT }).width(if raw_names { iced::Length::Fixed(140.0) } else { FillPortion(4) }),
                container(bar).width(if raw_names { Fill } else { FillPortion(5) }).style(style::rounded_fill(style::SURFACE, 4.0)),
                mono(fmt::num(w, 2)).width(62).align_x(Horizontal::Right),
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        );
    }
    col.into()
}

/// Titre du graphique de prédictions, selon le type de modèle.
fn prediction_title(e: &EvalOut) -> &'static str {
    match e.metrics {
        crate::runner::Metrics::Regression { .. } => "Prédiction contre réel",
        crate::runner::Metrics::Classification { .. } => "Matrice de confusion",
    }
}

/// Nuage vrai/prédit pour une régression, matrice de confusion pour une classification.
fn prediction_chart<'a>(e: &'a EvalOut, unit: String, height: f32) -> El<'a> {
    match e.metrics {
        crate::runner::Metrics::Regression { .. } => {
            canvas(ScatterChart { y_true: &e.y_true, y_pred: &e.y_pred, unit }).width(Fill).height(height).into()
        }
        crate::runner::Metrics::Classification { .. } => {
            canvas(ConfusionChart { m: e.confusion() }).width(Fill).height(height).into()
        }
    }
}

// ---------- page Exécutions ----------

fn page_frame<'a>(main: impl Into<El<'a>>, side: El<'a>) -> El<'a> {
    row![
        scrollable(container(main).padding([30, 32]).width(Fill)).height(Fill).width(Fill),
        vline(),
        container(scrollable(container(side).padding([26, 26]).width(Fill)).height(Fill)).width(340).height(Fill).style(style::panel),
    ]
    .into()
}

fn executions_page(app: &App) -> El<'_> {
    let (Some(m), Some(e)) = (app.model_out(), app.eval_out()) else {
        let action = (!app.is_running()).then_some(("Lancer le pipeline", Message::Launch));
        return placeholder(
            "Aucune exécution pour l'instant",
            "Construisez un pipeline jusqu'à « Évaluer » dans l'éditeur, puis lancez-le.",
            action,
        );
    };

    let score = e.metrics.score_name();
    let gap_score = m.train_score - e.metrics.score();
    let gap_text = if gap_score.abs() < 0.02 {
        "écart faible : pas de surapprentissage"
    } else if gap_score > 0.0 {
        "écart notable : surapprentissage possible"
    } else {
        "meilleur en test qu'en train"
    };
    let cards = row![
        stat_card(format!("{score} test"), fmt::num(e.metrics.score(), 3), style::BRAISE, format!("sur {} lignes de test", fmt::int(e.y_true.len()))),
        stat_card(format!("{score} train"), fmt::num(m.train_score, 3), style::INK, gap_text.into()),
        match e.metrics {
            crate::runner::Metrics::Regression { mae, .. } => stat_card("MAE test", fmt::num(mae, 2), style::INK, "erreur moyenne par ligne".into()),
            crate::runner::Metrics::Classification { precision, recall, f1, .. } => stat_card(
                "F1 test",
                fmt::num(f1, 3),
                style::INK,
                format!("précision {} · rappel {}", fmt::num(precision, 2), fmt::num(recall, 2)),
            ),
        },
        stat_card("Epochs", fmt::int(m.epochs), style::INK, format!("{} · {}", m.stop.label(), fmt::duration_ms(m.duration))),
    ]
    .spacing(14)
    .height(128);

    let loss_card = card(
        column![
            row![section("Courbe de loss"), fill_x(), muted(format!("{} par epoch, échelle log", m.loss_name()))].align_y(Alignment::Center),
            canvas(LossChart { losses: &m.losses, x_max: m.losses.len().max(1), live: false, early_stop: m.early_stopped() })
                .width(Fill)
                .height(260),
        ]
        .spacing(12),
    );
    let unit = app.target_name().map(|t| format!(" ({t})")).unwrap_or_default();
    let hint = if m.is_classifier() { "diagonale = bonnes réponses" } else { "diagonale = parfait" };
    let scatter = card(
        column![
            row![section(prediction_title(e)), fill_x(), muted(hint)].align_y(Alignment::Center),
            prediction_chart(e, unit, 260.0),
        ]
        .spacing(12),
    );
    let weights = card(
        column![
            row![
                section(if m.is_classifier() { "Poids des variables (logit)" } else { "Poids des variables" }),
                fill_x(),
                muted(if m.scaling.is_some() { "données normalisées" } else { "données brutes" })
            ]
                .align_y(Alignment::Center),
            signed_weights(m, false),
        ]
        .spacing(14),
    );

    // historique
    let head = |s: &'static str| text(s).size(14).font(BOLD).width(Fill);
    let mut history = column![
        container(row![head("Run"), head("Learning rate"), head("Normalisation"), head("Epochs"), head("Score test"), head("Métrique 2")].padding([10, 24]))
            .width(Fill)
            .style(style::fill(style::PANEL)),
    ];
    let last = app.history.len().saturating_sub(1);
    for (i, r) in app.history.iter().enumerate() {
        let current = i == last;
        let line = row![
            text(format!("Run {}", i + 1)).size(15).width(Fill).font(if current { BOLD } else { iced::Font::DEFAULT }).color(if current {
                style::BRAISE
            } else {
                style::INK
            }),
            text(r.lr.map_or("—".into(), fmt::short)).size(15).width(Fill),
            text(if r.normalized { "Oui" } else { "Non" }).size(15).width(Fill),
            text(fmt::int(r.epochs)).size(15).width(Fill),
            text(r.metrics.map_or("—".into(), |m| format!("{} {}", m.score_name(), fmt::num(m.score(), 3)))).size(15).font(BOLD).width(Fill),
            text(r.metrics.map_or("—".into(), |m| {
                let (n, v) = m.second();
                format!("{n} {v}")
            }))
            .size(15)
            .width(Fill),
        ]
        .padding([12, 24]);
        history = history.push(hline()).push(if current {
            container(line).width(Fill).style(style::fill(style::BRAISE_SOFT))
        } else {
            container(line).width(Fill)
        });
    }
    let history_card = container(
        column![
            row![section("Historique des exécutions"), fill_x(), muted("chaque lancement s'ajoute ici")].padding([18, 24]).align_y(Alignment::Center),
            history,
        ],
    )
    .width(Fill)
    .style(style::card);

    let main = column![
        column![h1("Exécutions"), muted("Résultats du dernier lancement et comparaison des réglages.")].spacing(6),
        cards,
        row![loss_card, scatter].spacing(14),
        weights,
        history_card,
    ]
    .spacing(20);

    // tester une prédiction
    let target = app.target_name().map_or("Valeur".into(), |t| pretty(&t));
    let mut side = column![section("Tester une prédiction"), gap(4.0)].spacing(8);
    for (i, f) in m.features.iter().enumerate() {
        let value = app.predict_inputs.get(i).map_or("", String::as_str);
        side = side.push(field(pretty(f))).push(
            text_input("0", value)
                .on_input(move |s| Message::PredictInput(i, s))
                .on_submit(Message::Predict)
                .padding(10)
                .size(15)
                .style(style::input),
        );
    }
    side = side.push(gap(4.0)).push(btn_rect(text("Prédire").size(15).font(BOLD), false).on_press(Message::Predict));
    if let Some(p) = app.prediction {
        let (caption, value) = if m.is_classifier() {
            (format!("{target} : probabilité {} %", fmt::num(p * 100.0, 1)), format!("classe {}", u8::from(p > 0.5)))
        } else {
            (format!("{target} estimé"), format!("≈ {}", fmt::num(p, 1)))
        };
        side = side.push(
            container(column![muted(caption), text(value).size(34).font(BOLD).color(style::BRAISE)].spacing(2))
                .padding([16, 20])
                .width(Fill)
                .style(style::rounded_fill(style::BRAISE_SOFT, 14.0)),
        );
    }
    side = side
        .push(gap(14.0))
        .push(section("Export"))
        .push(btn_rect(text("Exporter le modèle (JSON)").size(15).font(BOLD).color(style::WHITE), true).on_press(Message::ExportModel))
        .push(btn_rect(text("Exporter le rapport").size(15).font(BOLD), false).on_press(Message::ExportReport))
        .push(btn_rect(text("Copier le rapport").size(15).font(BOLD), false).on_press(Message::CopyReport));

    page_frame(main, side.into())
}

// ---------- page Données ----------

fn data_page(app: &App) -> El<'_> {
    let Some(load) = app.load_node() else {
        return placeholder(
            "Pas de bloc « Charger CSV »",
            "Ajoutez-en un dans l'éditeur pour importer un fichier.",
            Some(("Ouvrir l'éditeur", Message::Nav(Page::Editeur))),
        );
    };
    let Some(d) = app.data() else {
        return placeholder(
            "Aucun fichier chargé",
            "Choisissez un fichier CSV, ou glissez-le sur la fenêtre.",
            Some(("Choisir un fichier", Message::ChooseFile(load.id))),
        );
    };
    let target = app.target_name().unwrap_or_default();
    let headers = d.dataset.headers();

    // carte fichier
    let file = container(
        row![
            canvas(Icon(BlockType::LoadCsv)).width(36).height(36),
            column![
                text(format!("{} importé", d.name)).size(16).font(BOLD),
                muted(format!("Séparateur détecté : {} · aucune valeur manquante", d.separator)),
            ]
            .spacing(3),
            fill_x(),
            button(text("Changer de fichier").size(14).font(BOLD)).padding([9, 18]).style(style::btn_secondary).on_press(Message::ChooseFile(load.id)),
        ]
        .spacing(16)
        .align_y(Alignment::Center),
    )
    .padding([18, 24])
    .width(Fill)
    .style(style::accent_card(style::WIRE_IDLE));

    // aperçu
    let portion = |h: &String| FillPortion(h.chars().count().max(6) as u16);
    let header_row = headers.iter().fold(row![].padding([10, 24]).spacing(14), |r, h| {
        r.push(text(h.as_str()).size(13).font(MONO).width(portion(h)).align_x(Horizontal::Right).color(if *h == target {
            style::BRAISE
        } else {
            style::INK
        }))
    });
    let mut table = column![container(header_row).width(Fill).style(style::fill(style::PANEL)), hline()];
    for values in d.dataset.rows().iter().take(5) {
        let r = headers.iter().zip(values).fold(row![].padding([10, 24]).spacing(14), |r, (h, v)| {
            let t = text(cell(*v)).size(15).width(portion(h)).align_x(Horizontal::Right);
            r.push(if *h == target { t.font(BOLD).color(style::BRAISE) } else { t })
        });
        table = table.push(r).push(hline());
    }
    let preview = container(column![
        row![section("Aperçu"), fill_x(), muted(format!("5 premières lignes sur {}", fmt::int(d.dataset.n_row())))].padding([16, 24]).align_y(Alignment::Center),
        table,
    ])
    .width(Fill)
    .style(style::card);

    // cartes colonnes
    let cards: Vec<El> = d
        .stats
        .iter()
        .zip(&d.hist)
        .map(|(s, h)| {
            let is_target = s.name == target;
            let excluded = load.params.excluded.contains(&s.name);
            let (badge, bg, fg, bar) = if is_target {
                ("Cible", style::BRAISE, style::WHITE, style::BRAISE)
            } else if excluded {
                ("Ignorée", style::SURFACE, style::MUTED, style::WIRE_IDLE)
            } else {
                ("Variable", style::ACIER_SOFT, style::ACIER, style::ACIER)
            };
            let peak = *h.iter().max().unwrap_or(&1) as f32;
            let bars = h.iter().fold(row![].spacing(4).height(56).align_y(Vertical::Bottom), |r, &c| {
                let height = (c as f32 / peak.max(1.0) * 56.0).max(3.0);
                r.push(container(Space::new()).width(Fill).height(height).style(style::rounded_fill(bar, 2.0)))
            });
            let body = column![
                row![
                    text(pretty(&s.name)).size(15).font(BOLD).width(Fill),
                    container(text(badge).size(12).font(BOLD)).padding([2, 10]).style(style::pill(bg, fg)),
                ]
                .align_y(Alignment::Center),
                bars,
                row![
                    text(format!("min {}", cell(s.min))).size(13).color(style::MUTED).width(Fill),
                    text(format!("moy. {}", fmt::num(s.mean, 1))).size(13).color(style::MUTED).width(Fill).align_x(Horizontal::Center),
                    text(format!("max {}", cell(s.max))).size(13).color(style::MUTED).width(Fill).align_x(Horizontal::Right),
                ],
            ]
            .spacing(14);
            let c = container(body).padding([18, 20]).width(Fill);
            if is_target { c.style(style::accent_card(style::BRAISE)) } else { c.style(style::card) }.into()
        })
        .collect();
    let mut grid = column![].spacing(14);
    let mut cards = cards.into_iter();
    loop {
        let chunk: Vec<El> = cards.by_ref().take(3).collect();
        if chunk.is_empty() {
            break;
        }
        let missing = 3 - chunk.len();
        let mut r = row(chunk).spacing(14);
        for _ in 0..missing {
            r = r.push(fill_x());
        }
        grid = grid.push(r);
    }

    let main = column![
        column![h1("Données"), muted("Vérifiez vos colonnes, choisissez la cible et les variables à utiliser.")].spacing(6),
        file,
        preview,
        section("Colonnes"),
        grid,
    ]
    .spacing(20);

    // configuration
    let mut side = column![section("Configuration"), gap(6.0), field("Colonne cible")].spacing(8);
    side = if app.target_node().is_some() {
        side.push(pick_list(headers.to_vec(), (!target.is_empty()).then(|| target.clone()), Message::SetTarget).padding(10).width(Fill).style(style::select))
    } else {
        side.push(muted("Ajoutez un bloc « Choisir la cible » dans l'éditeur."))
    };
    side = side.push(gap(6.0)).push(field("Variables utilisées"));
    for h in headers.iter().filter(|h| **h != target) {
        let on = !load.params.excluded.contains(h);
        let name = h.clone();
        side = side.push(
            checkbox(on)
                .label(pretty(h))
                .size(18)
                .text_size(15)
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
    if hi > 0.0 && hi / lo.max(1e-3) > 50.0 {
        let has_norm = app.graph.nodes.iter().any(|n| n.kind == BlockType::Normalisation);
        let hint = format!(
            "Échelles très différentes (de {} à {}) : {}",
            cell(lo),
            fmt::num(hi, 0),
            if has_norm { "le pipeline contient bien une normalisation." } else { "ajoutez une normalisation dans l'éditeur." }
        );
        side = side.push(gap(6.0)).push(container(muted(hint)).padding(16).width(Fill).style(style::card));
    }
    side = side.push(gap(8.0)).push(
        button(text("Retour à l'éditeur").size(15).font(BOLD).width(Fill).align_x(Horizontal::Center))
            .width(Fill)
            .padding(14)
            .style(style::btn_braise)
            .on_press(Message::Nav(Page::Editeur)),
    );

    page_frame(main, side.into())
}

