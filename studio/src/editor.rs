//! Le plan de travail : grille de points, blocs à ports typés, fils à angles
//! droits, glisser-déposer, zoom. L'en-tête d'un bloc a la couleur de sa famille ;
//! un port et son fil, celle du type de donnée qui y passe.

use std::cell::Cell;

use iced::mouse::{self, Cursor, ScrollDelta};
use iced::widget::canvas::{self, Action, Cache, Event, Frame, Geometry, LineDash, Path, Stroke, Text};
use iced::{Color, Point, Rectangle, Renderer, Size, Theme, Vector, alignment, border};

use crate::charts;
use crate::fmt;
use crate::graph::{BlockType, HEADER_H, NODE_W, Node, footer_rows};
use crate::style;
use crate::{App, Message, NodeRun};

const PORT_HIT: f32 = 10.0;
const GRID: f32 = 20.0;

pub struct Editor<'a> {
    pub app: &'a App,
}

#[derive(Default)]
pub enum Drag {
    #[default]
    None,
    Node { id: usize, grab: Vector, start: Point, moved: bool },
    Pan { last: Point, moved: bool },
    Wire,
}

#[derive(Default)]
pub struct State {
    drag: Drag,
    cursor: Option<Point>,
    grid: Cache,
    grid_key: Cell<Option<(Vector, Size, u32)>>,
}

impl Editor<'_> {
    fn to_world(&self, screen: Point) -> Point {
        let app = self.app;
        Point::new((screen.x - app.offset.x) / app.zoom, (screen.y - app.offset.y) / app.zoom)
    }

    fn hit_node(&self, p: Point) -> Option<&Node> {
        self.app.graph.nodes.iter().rev().find(|n| n.rect().contains(p))
    }

    fn hit_output(&self, p: Point) -> Option<(usize, &'static str)> {
        self.app.graph.nodes.iter().rev().find_map(|n| {
            n.outputs_with_anchor().into_iter().find(|(_, q)| q.distance(p) < PORT_HIT).map(|(port, _)| (n.id, port.name))
        })
    }

    fn hit_input(&self, p: Point) -> Option<(usize, &'static str)> {
        self.app.graph.nodes.iter().rev().find_map(|n| {
            n.inputs_with_anchor().into_iter().find(|(_, q)| q.distance(p) < PORT_HIT).map(|(port, _)| (n.id, port.name))
        })
    }
}

impl canvas::Program<Message> for Editor<'_> {
    type State = State;

    fn update(&self, state: &mut State, event: &Event, bounds: Rectangle, cursor: Cursor) -> Option<Action<Message>> {
        let app = self.app;

        // la taille de la toile sert au zoom, au recentrage et à l'ajout au centre
        let size = bounds.size();
        if (size.width - app.canvas_size.width).abs() > 0.5 || (size.height - app.canvas_size.height).abs() > 0.5 {
            return Some(Action::publish(Message::CanvasResized(size)));
        }

        let Some(pos) = cursor.position_in(bounds) else {
            if let Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) = event {
                return match std::mem::take(&mut state.drag) {
                    Drag::Wire => Some(Action::publish(Message::WireEnd(None))),
                    Drag::None => None,
                    _ => Some(Action::request_redraw()),
                };
            }
            if state.cursor.take().is_some() && app.placing.is_some() {
                return Some(Action::request_redraw());
            }
            return None;
        };
        let world = self.to_world(pos);

        match event {
            Event::Mouse(mouse::Event::WheelScrolled { delta }) => {
                let factor = match delta {
                    ScrollDelta::Lines { y, .. } => 1.12f32.powf(*y),
                    ScrollDelta::Pixels { y, .. } => 1.0015f32.powf(*y),
                };
                Some(Action::publish(Message::ZoomAt(factor, pos)).and_capture())
            }
            Event::Mouse(mouse::Event::CursorMoved { .. }) => {
                state.cursor = Some(world);
                match &mut state.drag {
                    Drag::Node { id, grab, start, moved } => {
                        if !*moved && world.distance(*start) > 3.0 {
                            *moved = true;
                        }
                        moved.then(|| Action::publish(Message::NodeMoved(*id, world - *grab)))
                    }
                    Drag::Pan { last, moved } => {
                        let delta = pos - *last;
                        *last = pos;
                        if delta.x.abs() + delta.y.abs() > 0.5 {
                            *moved = true;
                        }
                        Some(Action::publish(Message::Pan(delta)))
                    }
                    Drag::Wire => {
                        let hover = self.hit_input(world);
                        if app.wiring.map(|w| w.hover) != Some(hover) {
                            Some(Action::publish(Message::WireHover(hover)))
                        } else {
                            Some(Action::request_redraw())
                        }
                    }
                    Drag::None => app.placing.map(|_| Action::request_redraw()),
                }
            }
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                if let Some(kind) = app.placing {
                    return Some(Action::publish(Message::Place(kind, world - Vector::new(NODE_W / 2.0, 20.0))).and_capture());
                }
                if app.is_running() {
                    // pendant un run, on peut seulement sélectionner et déplacer la vue
                    if let Some(node) = self.hit_node(world) {
                        return Some(Action::publish(Message::Select(Some(node.id))).and_capture());
                    }
                    state.drag = Drag::Pan { last: pos, moved: false };
                    return Some(Action::capture());
                }
                if let Some((from, port)) = self.hit_output(world) {
                    state.drag = Drag::Wire;
                    return Some(Action::publish(Message::WireStart(from, port)).and_capture());
                }
                if let Some((to, port)) = self.hit_input(world) {
                    // tirer sur une entrée branchée décroche le fil
                    if app.graph.input_link(to, port).is_some() {
                        state.drag = Drag::Wire;
                        return Some(Action::publish(Message::Detach(to, port)).and_capture());
                    }
                }
                if let Some(node) = self.hit_node(world) {
                    state.drag = Drag::Node { id: node.id, grab: world - node.pos, start: world, moved: false };
                    return Some(Action::capture());
                }
                state.drag = Drag::Pan { last: pos, moved: false };
                Some(Action::capture())
            }
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                if let Some(kind) = app.placing {
                    // glissé depuis la bibliothèque et relâché sur la toile
                    return Some(Action::publish(Message::Place(kind, world - Vector::new(NODE_W / 2.0, 20.0))));
                }
                match std::mem::take(&mut state.drag) {
                    Drag::Node { id, moved: false, .. } => Some(Action::publish(Message::Select(Some(id)))),
                    Drag::Pan { moved: false, .. } => Some(Action::publish(Message::Select(None))),
                    Drag::Wire => Some(Action::publish(Message::WireEnd(self.hit_input(world)))),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn draw(&self, state: &State, renderer: &Renderer, _theme: &Theme, bounds: Rectangle, _cursor: Cursor) -> Vec<Geometry> {
        let app = self.app;
        let (offset, zoom) = (app.offset, app.zoom);

        // grille de points, mise en cache tant que la vue ne bouge pas
        let key = Some((offset, bounds.size(), zoom.to_bits()));
        if state.grid_key.get() != key {
            state.grid.clear();
            state.grid_key.set(key);
        }
        let grid = state.grid.draw(renderer, bounds.size(), |frame| {
            frame.fill_rectangle(Point::ORIGIN, frame.size(), style::CANVAS);
            let step = GRID * zoom;
            if step < 6.0 {
                return;
            }
            let mut y = offset.y.rem_euclid(step);
            while y < bounds.height {
                let mut x = offset.x.rem_euclid(step);
                while x < bounds.width {
                    frame.fill_rectangle(Point::new(x - 0.9, y - 0.9), Size::new(1.8, 1.8), style::DOT);
                    x += step;
                }
                y += step;
            }
        });

        let mut frame = Frame::new(renderer, bounds.size());
        frame.translate(offset);
        frame.scale(zoom);

        // fils à la couleur de leur donnée, plus épais autour du bloc sélectionné (dessinés en dernier)
        let mut edges: Vec<_> = app.graph.edges.iter().collect();
        edges.sort_by_key(|e| touches_selected(app, e.from, e.to));
        for edge in edges {
            let (Some(a), Some(b)) = (app.graph.node(edge.from), app.graph.node(edge.to)) else { continue };
            let (Some(from), Some(to)) = (a.output_anchor(edge.from_port), b.input_anchor(edge.to_port)) else { continue };
            let active = touches_selected(app, edge.from, edge.to);
            let out_i = a.kind.outputs().iter().position(|p| p.name == edge.from_port).unwrap_or(0) as f32;
            let in_i = b.kind.inputs().iter().position(|p| p.name == edge.to_port).unwrap_or(0) as f32;
            let points = route(from, to, a.rect(), b.rect(), out_i, in_i);
            let pending = app.is_running() && app.node_run(edge.from) != NodeRun::Done;
            let s = if pending {
                stroke(style::FAINT, 1.4, true)
            } else {
                let outputs = a.kind.outputs();
                let color = outputs.iter().find(|p| p.name == edge.from_port).map_or(style::FAINT, |p| style::value_type(p.ty));
                if active { stroke(color, 2.8, false) } else { stroke(Color { a: 0.65, ..color }, 1.6, false) }
            };
            frame.stroke(&rounded(&points, 9.0), s);
        }

        // fil en cours de tracé
        if let (Some(w), Drag::Wire, Some(c)) = (app.wiring, &state.drag, state.cursor) {
            if let Some(from) = app.graph.node(w.from).and_then(|n| n.output_anchor(w.from_port)) {
                frame.stroke(&Path::line(from, c), stroke(style::value_type(w.ty), 2.2, true));
            }
        }

        // blocs
        for node in &app.graph.nodes {
            draw_node(&mut frame, app, node);
        }

        // bulle de vérification du type au-dessus de l'entrée visée
        if let Some(w) = app.wiring {
            if let Some((to, port)) = w.hover {
                if let Some(node) = app.graph.node(to) {
                    let target = node.kind.inputs().into_iter().find(|p| p.name == port);
                    if let (Some(t), Some(anchor)) = (target, node.input_anchor(port)) {
                        let ok = t.ty == w.ty;
                        let label = format!("{}  {} → {}", if ok { "✓" } else { "✕" }, w.ty.name(), t.ty.name());
                        let width = label.chars().count() as f32 * 7.4 + 22.0;
                        let tl = Point::new(anchor.x - width / 2.0, node.pos.y - 8.0);
                        let bg = Path::rounded_rectangle(tl, Size::new(width, 26.0), border::Radius::from(6.0));
                        frame.fill(&bg, if ok { style::INK } else { style::COPPER });
                        frame.fill_text(label_text(&label, tl + Vector::new(11.0, 13.0), 12.0, style::ON_ACCENT));
                    }
                }
            }
        }

        // fantôme du bloc glissé depuis la bibliothèque
        if let (Some(kind), Some(c)) = (app.placing, state.cursor) {
            let tl = c - Vector::new(NODE_W / 2.0, 20.0);
            let zone = Path::rounded_rectangle(tl - Vector::new(14.0, 14.0), Size::new(NODE_W + 28.0, 180.0), border::Radius::from(14.0));
            frame.fill(&zone, Color { a: 0.5, ..style::COPPER_SOFT });
            let body = Path::rounded_rectangle(tl, Size::new(NODE_W, 78.0), border::Radius::from(12.0));
            frame.fill(&body, Color { a: 0.96, ..style::PANEL });
            frame.stroke(&body, stroke(style::COPPER, 1.2, true));
            charts::draw_icon(&mut frame, kind, tl + Vector::new(24.0, 20.0), 22.0, true);
            frame.fill_text(Text { font: style::BOLD, ..label_text(kind.title(), tl + Vector::new(44.0, 20.0), 14.0, style::INK) });
            frame.stroke(
                &Path::line(tl + Vector::new(0.0, HEADER_H), tl + Vector::new(NODE_W, HEADER_H)),
                stroke(style::LINE, 1.0, false),
            );
            frame.fill_text(label_text("Relâchez pour ajouter", tl + Vector::new(14.0, 59.0), 12.5, style::MUTED));
        }

        vec![grid, frame.into_geometry()]
    }

    fn mouse_interaction(&self, state: &State, bounds: Rectangle, cursor: Cursor) -> mouse::Interaction {
        match state.drag {
            Drag::Node { moved: true, .. } | Drag::Pan { moved: true, .. } => return mouse::Interaction::Grabbing,
            Drag::Wire => return mouse::Interaction::Crosshair,
            _ => {}
        }
        let Some(pos) = cursor.position_in(bounds) else { return mouse::Interaction::default() };
        let world = self.to_world(pos);
        if self.app.placing.is_some() {
            mouse::Interaction::Copy
        } else if !self.app.is_running() && (self.hit_output(world).is_some() || self.hit_input(world).is_some()) {
            mouse::Interaction::Crosshair
        } else if self.hit_node(world).is_some() {
            mouse::Interaction::Pointer
        } else {
            mouse::Interaction::Grab
        }
    }
}

fn stroke(color: Color, width: f32, dashed: bool) -> Stroke<'static> {
    let mut s = Stroke::default().with_color(color).with_width(width);
    if dashed {
        s.line_dash = LineDash { segments: &[5.0, 4.0], offset: 0 };
    }
    s
}

/// Tracé à angles droits d'une sortie vers une entrée. Les « couloirs »
/// (index des ports) écartent les fils parallèles les uns des autres.
fn route(from: Point, to: Point, src: Rectangle, dst: Rectangle, out_i: f32, in_i: f32) -> Vec<Point> {
    if (from.y - to.y).abs() < 0.5 && to.x > from.x {
        return vec![from, to];
    }
    if to.x - from.x >= 36.0 {
        let mx = ((from.x + to.x) / 2.0 + (out_i - in_i) * 7.0).clamp(from.x + 12.0, to.x - 12.0);
        return vec![from, Point::new(mx, from.y), Point::new(mx, to.y), to];
    }
    // retour vers la gauche : on contourne par dessous
    let x1 = from.x + 16.0 + out_i * 9.0;
    let x2 = to.x - 16.0 - in_i * 9.0;
    let src_bottom = src.y + src.height;
    let yb = if dst.y > src_bottom + 20.0 {
        (src_bottom + dst.y) / 2.0 + (out_i + in_i) * 8.0 - 12.0
    } else {
        src_bottom.max(dst.y + dst.height) + 22.0 + (out_i + in_i) * 8.0
    };
    vec![from, Point::new(x1, from.y), Point::new(x1, yb), Point::new(x2, yb), Point::new(x2, to.y), to]
}

/// Polyligne aux coins arrondis.
fn rounded(points: &[Point], radius: f32) -> Path {
    Path::new(|b| {
        b.move_to(points[0]);
        for i in 1..points.len().saturating_sub(1) {
            let (a, c, d) = (points[i - 1], points[i], points[i + 1]);
            let r = radius.min(a.distance(c) / 2.0).min(c.distance(d) / 2.0);
            if r < 0.5 {
                b.line_to(c);
            } else {
                b.arc_to(c, d, r);
            }
        }
        b.line_to(*points.last().unwrap());
    })
}

pub fn label_text(content: &str, position: Point, size: f32, color: Color) -> Text {
    Text {
        content: content.to_string(),
        position,
        color,
        size: size.into(),
        font: style::REGULAR,
        align_y: alignment::Vertical::Center,
        ..Text::default()
    }
}

/// Le fil relie-t-il le bloc sélectionné ?
fn touches_selected(app: &App, from: usize, to: usize) -> bool {
    app.selected.is_some_and(|s| s == from || s == to)
}

fn fade(c: Color, faded: bool) -> Color {
    if faded { Color { a: c.a * 0.45, ..c } } else { c }
}

/// Lignes (libellé, valeur) du pied d'un bloc.
fn footer(app: &App, node: &Node) -> Vec<(String, String)> {
    let p = &node.params;
    match node.kind {
        BlockType::LoadCsv => {
            let name = std::path::Path::new(&p.path).file_name().map_or("—".into(), |n| n.to_string_lossy().to_string());
            let size = app.datasets.get(&p.path).map_or("—".into(), |d| {
                // cibles des « Choisir la cible » alimentés par ce fichier : jamais retirées
                let targets: Vec<&str> = app
                    .graph
                    .nodes
                    .iter()
                    .filter(|n| n.kind == BlockType::SelectTarget)
                    .filter(|n| app.graph.upstream(n.id, |k| k == BlockType::LoadCsv) == Some(node.id))
                    .map(|n| n.params.target.as_str())
                    .collect();
                let in_file = |e: &str| d.dataset.headers().iter().any(|h| h == e) || d.dataset.text_column(e).is_ok();
                // seules les exclusions qui visent une colonne du fichier (pas d'anciens noms)
                let excluded = p.excluded.iter().filter(|e| in_file(e) && !targets.contains(&e.as_str())).count();
                let cols = d.dataset.n_cols() + d.dataset.text_columns().len();
                format!("{} × {}", fmt::int(d.dataset.n_row()), cols.saturating_sub(excluded))
            });
            vec![("fichier".into(), fmt::clip(&name, 17)), ("taille".into(), size)]
        }
        BlockType::SelectTarget => {
            vec![("cible".into(), if p.target.is_empty() { "—".into() } else { fmt::clip(&p.target, 16) })]
        }
        BlockType::SelectFeatures => {
            vec![("étiquette".into(), if p.target.is_empty() { "aucune".into() } else { fmt::clip(&p.target, 15) })]
        }
        BlockType::KMeans => vec![
            ("groupes".into(), p.k.to_string()),
            ("essais".into(), fmt::int(p.n_init)),
            ("graine".into(), p.seed.to_string()),
        ],
        BlockType::ClusterReport => vec![("mesures".into(), "inertie, silhouette".into())],
        BlockType::TrainTestSplit => vec![
            ("test size".into(), format!("{} %", (p.test_size * 100.0).round())),
            ("mélange".into(), if p.shuffle { "oui".into() } else { "non".into() }),
        ],
        BlockType::OneHotEncode => vec![("encodage".into(), "0 / 1 par valeur".into())],
        BlockType::Impute => vec![("remplace par".into(), p.fill.label().into())],
        BlockType::Normalisation => vec![("méthode".into(), "standard".into())],
        BlockType::SimpleRegression => vec![("méthode".into(), "moindres carrés".into())],
        BlockType::MultipleRegression | BlockType::RidgeRegression | BlockType::LogisticRegression => {
            let done = app.fresh_result().and_then(|r| r.model(node.id)).map(|m| m.epochs);
            let mut rows = vec![
                ("lr".into(), fmt::short(p.lr)),
                (
                    "epochs".into(),
                    match done {
                        Some(d) => format!("{} / {}", fmt::int(d), fmt::int(p.epochs)),
                        None => fmt::int(p.epochs),
                    },
                ),
                ("early stop".into(), if p.early_stop { "oui".into() } else { "non".into() }),
            ];
            if node.kind == BlockType::RidgeRegression {
                rows.push(("alpha".into(), fmt::short(p.alpha)));
            } else {
                rows.push(("pénalité".into(), penalty_short(p)));
            }
            rows
        }
        BlockType::KNearestNeighbors => vec![("k".into(), p.k.to_string()), ("décision".into(), "vote".into())],
        BlockType::RegressionTree | BlockType::ClassificationTree => vec![
            ("profondeur".into(), p.depth_limit().map_or("sans limite".into(), |d| format!("{d} max"))),
            ("découpe".into(), format!("dès {} lignes", fmt::int(p.min_split))),
        ],
        BlockType::GridSearch => vec![
            ("modèle".into(), p.search_model.short().into()),
            ("essais".into(), format!("{} × {} plis", fmt::int(p.combinations()), p.n_splits)),
            ("mesure".into(), p.scoring.short().into()),
        ],
        BlockType::CrossValidate => vec![
            ("modèle".into(), p.search_model.short().into()),
            ("plis".into(), format!("{} · {}", p.n_splits, p.split.short())),
            ("mesure".into(), p.scoring.short().into()),
        ],
        BlockType::Evaluate => {
            let classifier = app
                .graph
                .input_link(node.id, ml::pipelines::block::MODEL)
                .and_then(|e| app.graph.model_kind(e.from))
                .is_some_and(BlockType::is_classifier);
            vec![("mesures".into(), if classifier { "bonnes réponses".into() } else { "R², écart moyen".into() })]
        }
    }
}

/// La pénalité en quelques caractères : « aucune », « L1 · 0,1 », « EN · 0,1 · 0,5 ».
fn penalty_short(p: &crate::graph::Params) -> String {
    use crate::graph::PenaltyChoice;
    match p.penalty {
        PenaltyChoice::None => "aucune".into(),
        PenaltyChoice::L1 => format!("L1 · {}", fmt::short(p.alpha)),
        PenaltyChoice::L2 => format!("L2 · {}", fmt::short(p.alpha)),
        PenaltyChoice::ElasticNet => format!("EN · {} · {}", fmt::short(p.alpha), fmt::short(p.l1_ratio)),
    }
}

fn draw_node(frame: &mut Frame, app: &App, node: &Node) {
    let size = node.size();
    let p = node.pos;
    let run = app.node_run(node.id);
    let faded = run == NodeRun::Pending;
    let selected = app.selected == Some(node.id);
    let highlighted = selected || run == NodeRun::Running;

    let body = Path::rounded_rectangle(p, size, border::Radius::from(10.0));
    frame.fill(&body, style::PANEL);

    // en-tête à la couleur de la famille : icône, titre, état ; éteint tant que le bloc attend
    let family = style::category(node.kind.category());
    let (band, on_band) = if faded { (style::SURFACE, style::MUTED) } else { (family, style::ON_ACCENT) };
    let top_corners = border::Radius { top_left: 10.0, top_right: 10.0, bottom_right: 0.0, bottom_left: 0.0 };
    frame.fill(&Path::rounded_rectangle(p, Size::new(NODE_W, HEADER_H), top_corners), band);
    charts::draw_icon_in(frame, node.kind, p + Vector::new(21.0, 20.0), 22.0, on_band, band);
    let border_stroke = if highlighted {
        Stroke::default().with_color(style::COPPER).with_width(2.4)
    } else {
        Stroke::default().with_color(style::LINE).with_width(1.0)
    };
    frame.stroke(&body, border_stroke);
    let max_chars = if run == NodeRun::Pending { 9 } else { 16 };
    frame.fill_text(Text {
        font: style::BOLD,
        ..label_text(&fmt::clip(node.kind.title(), max_chars), p + Vector::new(39.0, 20.0), 14.0, on_band)
    });
    let right = p + Vector::new(NODE_W - 18.0, 20.0);
    match run {
        NodeRun::Done => {
            let check = Path::new(|b| {
                b.move_to(right + Vector::new(-4.5, 0.0));
                b.line_to(right + Vector::new(-1.5, 3.0));
                b.line_to(right + Vector::new(4.5, -3.5));
            });
            frame.stroke(&check, Stroke::default().with_color(on_band).with_width(1.8));
        }
        NodeRun::Running => charts::draw_spinner(frame, right, 5.5, on_band),
        NodeRun::Pending => frame.fill_text(Text {
            align_x: alignment::Horizontal::Right.into(),
            ..label_text("en attente", right + Vector::new(6.0, 0.0), 11.5, style::MUTED)
        }),
        NodeRun::Idle => {}
    }
    let line = Stroke::default().with_color(style::LINE).with_width(1.0);

    // ports : entrées à gauche, sorties à droite, à la couleur de leur type de donnée.
    // Libre : rond creux ; relié : rond plein.
    let wiring = app.wiring;
    let port = |frame: &mut Frame, a: Point, filled: bool, color: Color| {
        if filled {
            frame.fill(&Path::circle(a, 4.5), color);
        } else {
            frame.fill(&Path::circle(a, 4.5), style::PANEL);
            frame.stroke(&Path::circle(a, 4.5), Stroke::default().with_color(color).with_width(1.4));
        }
    };
    for (input, a) in node.inputs_with_anchor() {
        let link = app.graph.input_link(node.id, input.name);
        let incompatible = wiring.is_some_and(|w| w.ty != input.ty || w.from == node.id);
        let candidate = wiring.is_some() && !incompatible;
        let hovered = wiring.and_then(|w| w.hover) == Some((node.id, input.name)) && !incompatible;
        let dim = faded || incompatible;
        if hovered {
            frame.fill(&Path::circle(a, 10.0), style::HOVER);
        }
        let color = style::value_type(input.ty);
        port(frame, a, (link.is_some() && !candidate) || hovered, fade(color, dim));
        frame.fill_text(label_text(input.name, a + Vector::new(13.0, 0.0), 11.5, fade(style::MUTED, dim)));
    }
    for (output, a) in node.outputs_with_anchor() {
        let links = app.graph.output_links(node.id, output.name);
        let wiring_here = wiring.is_some_and(|w| w.from == node.id && w.from_port == output.name);
        let color = style::value_type(output.ty);
        port(frame, a, !links.is_empty() || wiring_here, fade(color, faded));
        frame.fill_text(Text {
            align_x: alignment::Horizontal::Right.into(),
            ..label_text(output.name, a - Vector::new(13.0, 0.0), 11.5, fade(style::MUTED, faded))
        });
    }

    // pied : les réglages, en clair
    let top = node.ports_bottom();
    frame.stroke(&Path::line(Point::new(p.x, top), Point::new(p.x + NODE_W, top)), line);
    let mut y = top + 19.0;
    for (label, value) in footer(app, node) {
        frame.fill_text(label_text(&label, Point::new(p.x + 14.0, y), 12.0, fade(style::MUTED, faded)));
        frame.fill_text(Text {
            align_x: alignment::Horizontal::Right.into(),
            ..label_text(&value, Point::new(p.x + NODE_W - 14.0, y), 12.0, fade(style::INK, faded))
        });
        y += 18.0;
    }
    debug_assert!(footer_rows(node.kind) == footer(app, node).len());

    // pendant la validation croisée : le pli en cours
    if node.kind == BlockType::CrossValidate
        && run == NodeRun::Running
        && let Some(fold) = app.fold_progress(node.id)
    {
        y += 4.0;
        frame.fill_text(label_text("validation", Point::new(p.x + 14.0, y), 12.0, style::COPPER));
        frame.fill_text(Text {
            align_x: alignment::Horizontal::Right.into(),
            ..label_text(&fold, Point::new(p.x + NODE_W - 14.0, y), 12.0, style::COPPER)
        });
    }

    // « K-moyennes » : l'essai en cours, puis la courbe des k
    if node.kind == BlockType::KMeans && run == NodeRun::Running {
        let line = match (app.curve_progress.get(&node.id), app.search_progress.get(&node.id)) {
            (Some(&(done, total)), _) => Some(("courbe des k", done, total)),
            (None, Some(&(done, total))) => Some(("essai", done, total)),
            _ => None,
        };
        if let Some((label, done, total)) = line {
            y += 4.0;
            frame.fill_text(label_text(label, Point::new(p.x + 14.0, y), 12.0, style::COPPER));
            frame.fill_text(Text {
                align_x: alignment::Horizontal::Right.into(),
                ..label_text(&format!("{} / {}", fmt::int(done + 1), fmt::int(total)), Point::new(p.x + NODE_W - 14.0, y), 12.0, style::COPPER)
            });
        }
    }

    // pendant la recherche : entraînement en cours sur le total, puis les passes du ré-entraînement
    if node.kind == BlockType::GridSearch
        && run == NodeRun::Running
        && let Some(&(done, total)) = app.search_progress.get(&node.id)
    {
        y += 4.0;
        let (label, value) = if done < total {
            ("entraînement".to_string(), format!("{} / {}", fmt::int(done + 1), fmt::int(total)))
        } else {
            match app.live_losses.get(&node.id).filter(|l| !l.is_empty()) {
                Some(l) => ("meilleur, epoch".to_string(), fmt::int(l.len())),
                None => ("meilleur".to_string(), "ré-entraînement".to_string()),
            }
        };
        frame.fill_text(label_text(&label, Point::new(p.x + 14.0, y), 12.0, style::COPPER));
        frame.fill_text(Text {
            align_x: alignment::Horizontal::Right.into(),
            ..label_text(&value, Point::new(p.x + NODE_W - 14.0, y), 12.0, style::COPPER)
        });
    }

    // pendant l'entraînement : passe et erreur en direct
    if node.kind.is_iterative() && run == NodeRun::Running {
        if let Some(losses) = app.live_losses.get(&node.id).filter(|l| !l.is_empty()) {
            y += 4.0;
            frame.fill_text(label_text(&format!("epoch {}", fmt::int(losses.len())), Point::new(p.x + 14.0, y), 12.0, style::COPPER));
            frame.fill_text(Text {
                align_x: alignment::Horizontal::Right.into(),
                ..label_text(&fmt::num(*losses.last().unwrap(), 1), Point::new(p.x + NODE_W - 14.0, y), 12.0, style::COPPER)
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DataInfo;
    use crate::graph::Graph;
    use ml::pipelines::block::DATASET;

    // ---------- footer « Charger CSV » : taille ----------

    /// a, b numériques, ville texte, y cible : 4 colonnes.
    fn app(name: &str) -> App {
        let mut s = String::from("a,b,ville,y\n");
        for i in 0..5 {
            s.push_str(&format!("{i},{},{},{}\n", i % 2, ["Paris", "Lyon"][i % 2], 2 * i));
        }
        let path = std::env::temp_dir().join(name).to_string_lossy().to_string();
        std::fs::write(&path, s).unwrap();
        let mut app = App::init();
        app.datasets.insert(path.clone(), DataInfo::load(&path).unwrap());
        app.graph = Graph::demo(path, "y".into());
        app
    }

    fn size(app: &App) -> String {
        let load = app.load_node().unwrap();
        footer(app, load).into_iter().find(|(k, _)| k == "taille").unwrap().1
    }

    fn exclude(app: &mut App, cols: &[&str]) {
        let load = app.graph.first(|k| k == BlockType::LoadCsv).unwrap();
        app.graph.node_mut(load).unwrap().params.excluded = cols.iter().map(|c| c.to_string()).collect();
    }

    #[test]
    fn every_footer_has_the_number_of_rows_used_for_the_block_height() {
        let mut app = App::init();
        for kind in BlockType::ALL {
            let id = app.graph.add(kind, Point::ORIGIN);
            assert_eq!(footer(&app, app.graph.node(id).unwrap()).len(), footer_rows(kind), "{kind:?}");
        }
    }

    #[test]
    fn load_footer_counts_text_columns() {
        let app = app("forge_editor_footer_all.csv");
        assert_eq!(size(&app), "5 × 4");
    }

    #[test]
    fn load_footer_subtracts_real_numeric_and_text_exclusions() {
        let mut app = app("forge_editor_footer_real.csv");
        exclude(&mut app, &["b", "ville"]);
        assert_eq!(size(&app), "5 × 2");
    }

    #[test]
    fn load_footer_ignores_stale_exclusions() {
        let mut app = app("forge_editor_footer_stale.csv");
        exclude(&mut app, &["ancienne", "b"]);
        assert_eq!(size(&app), "5 × 3");
    }

    #[test]
    fn load_footer_ignores_target_exclusion() {
        let mut app = app("forge_editor_footer_target.csv");
        exclude(&mut app, &["y"]);
        assert_eq!(size(&app), "5 × 4");
    }

    #[test]
    fn load_footer_target_through_encoder_is_still_ignored() {
        let mut app = app("forge_editor_footer_enc.csv");
        let load = app.graph.first(|k| k == BlockType::LoadCsv).unwrap();
        let select = app.graph.first(|k| k == BlockType::SelectTarget).unwrap();
        let enc = app.graph.add(BlockType::OneHotEncode, Point::new(0.0, 0.0));
        app.graph.connect(load, DATASET, enc, DATASET).unwrap();
        app.graph.connect(enc, DATASET, select, DATASET).unwrap();
        exclude(&mut app, &["y", "ville"]);
        assert_eq!(size(&app), "5 × 3");
    }

    #[test]
    fn load_footer_target_of_another_file_is_subtracted() {
        // « Choisir la cible » d'un autre fichier : sa cible n'est pas protégée ici
        let mut app = app("forge_editor_footer_other.csv");
        let select = app.graph.first(|k| k == BlockType::SelectTarget).unwrap();
        app.graph.node_mut(select).unwrap().params.target = "a".into();
        let other = app.graph.add(BlockType::LoadCsv, Point::new(0.0, 0.0));
        app.graph.connect(other, DATASET, select, DATASET).unwrap();
        exclude(&mut app, &["a"]);
        assert_eq!(size(&app), "5 × 3");
    }
}
