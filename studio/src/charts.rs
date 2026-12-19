//! Petits dessins au canvas : icônes de blocs, courbe d'erreur, nuage réel/prédit,
//! mini-carte, monogramme FL.

use iced::mouse::Cursor;
use iced::widget::canvas::{self, Frame, Geometry, LineCap, LineDash, LineJoin, Path, Stroke, Text, path::Arc};
use iced::{Color, Point, Radians, Rectangle, Renderer, Size, Theme, Vector, alignment, border};

use ml::metrics::classification::{class_matrix::ClassMatrix, roc::RocPoint};

use crate::classes::Classes;
use crate::fmt;
use crate::graph::{BlockType, Graph};
use crate::runner::Neighbors;
use ml::model::model::Model;
use crate::style;

// ---------- icônes de blocs ----------

/// Icône d'un bloc à la couleur de sa famille, centrée sur `c`, côté `side`.
/// Active (choisie, en cours de pose), elle passe en cuivre.
pub fn draw_icon(frame: &mut Frame, kind: BlockType, c: Point, side: f32, active: bool) {
    let (color, tile) = if active { (style::COPPER, style::COPPER_SOFT) } else { (style::category(kind.category()), style::SURFACE) };
    draw_icon_in(frame, kind, c, side, color, tile);
}

/// La même, trait `color` sur un carré `tile`.
pub fn draw_icon_in(frame: &mut Frame, kind: BlockType, c: Point, side: f32, color: Color, tile: Color) {
    let k = side / 24.0;
    let tl = c - Vector::new(side / 2.0, side / 2.0);
    frame.fill(&Path::rounded_rectangle(tl, Size::new(side, side), border::Radius::from(6.0 * k)), tile);
    let s = Stroke::default().with_color(color).with_width(1.5 * k);
    let p = |x: f32, y: f32| c + Vector::new(x * k, y * k);
    match kind {
        BlockType::LoadCsv => {
            let body = Path::rounded_rectangle(p(-5.0, -6.0), Size::new(10.0 * k, 12.0 * k), border::Radius::from(3.5 * k));
            frame.stroke(&body, s);
            frame.stroke(&Path::line(p(-5.0, -2.0), p(5.0, -2.0)), s);
            frame.stroke(&Path::line(p(-5.0, 2.0), p(5.0, 2.0)), s);
        }
        BlockType::SelectTarget => {
            frame.stroke(&Path::circle(c, 6.0 * k), s);
            frame.stroke(&Path::circle(c, 3.0 * k), s);
            frame.fill(&Path::circle(c, 1.1 * k), color);
        }
        BlockType::TrainTestSplit => {
            let path = Path::new(|b| {
                b.move_to(p(-6.0, 0.0));
                b.line_to(p(-1.0, 0.0));
                b.move_to(p(5.5, -4.5));
                b.line_to(p(-1.0, 0.0));
                b.line_to(p(5.5, 4.5));
            });
            frame.stroke(&path, s);
        }
        BlockType::OneHotEncode => {
            // une ligne de quatre cases vides, une seule allumée : le « 1 » parmi les « 0 »
            for (i, x) in [-6.75, -3.25, 0.25, 3.75].into_iter().enumerate() {
                let cell = Path::rounded_rectangle(p(x, -1.5), Size::new(3.0 * k, 3.0 * k), border::Radius::from(0.8 * k));
                if i == 2 {
                    frame.fill(&cell, color);
                } else {
                    frame.stroke(&cell, s);
                }
            }
        }
        BlockType::Impute => {
            // grille de 2 × 2 cases : trois pleines, la quatrième en train d'être remplie
            for (x, y) in [(-3.0, -3.0), (3.0, -3.0), (-3.0, 3.0)] {
                frame.fill(&Path::circle(p(x, y), 2.0 * k), color);
            }
            frame.stroke(&Path::circle(p(3.0, 3.0), 2.4 * k), s);
            frame.fill(&Path::circle(p(3.0, 3.0), 0.9 * k), color);
        }
        BlockType::Normalisation => {
            for (y, x) in [(-4.0, -2.0), (0.0, 2.5), (4.0, -0.5)] {
                frame.stroke(&Path::line(p(-6.0, y), p(6.0, y)), s);
                frame.fill(&Path::circle(p(x, y), 1.8 * k), color);
            }
        }
        BlockType::SimpleRegression | BlockType::MultipleRegression | BlockType::RidgeRegression => {
            let path = Path::new(|b| {
                b.move_to(p(-6.0, 4.5));
                b.line_to(p(-2.0, 0.0));
                b.line_to(p(1.0, 2.5));
                b.line_to(p(6.0, -3.5));
                b.move_to(p(2.5, -3.5));
                b.line_to(p(6.0, -3.5));
                b.line_to(p(6.0, 0.0));
            });
            frame.stroke(&path, s);
        }
        BlockType::LogisticRegression => {
            // courbe en S entre les deux classes
            let base = Stroke::default().with_color(Color { a: 0.45, ..color }).with_width(1.0 * k);
            frame.stroke(&Path::line(p(-6.5, 5.0), p(6.5, 5.0)), base);
            frame.stroke(&Path::line(p(-6.5, -5.0), p(6.5, -5.0)), base);
            let path = Path::new(|b| {
                b.move_to(p(-6.5, 4.5));
                b.bezier_curve_to(p(-1.0, 4.5), p(1.0, -4.5), p(6.5, -4.5));
            });
            frame.stroke(&path, s);
        }
        BlockType::KNearestNeighbors => {
            // un point entouré de ses voisins
            let near = Stroke::default().with_color(Color { a: 0.45, ..color }).with_width(1.0 * k);
            frame.stroke(&Path::circle(c, 5.0 * k), near);
            frame.fill(&Path::circle(c, 1.8 * k), color);
            for (x, y) in [(-2.5, -3.0), (3.2, -1.5), (0.5, 3.6)] {
                frame.fill(&Path::circle(p(x, y), 1.2 * k), color);
            }
            for (x, y) in [(-6.5, 4.5), (6.3, 5.0), (5.5, -5.5)] {
                frame.stroke(&Path::circle(p(x, y), 1.1 * k), near);
            }
        }
        BlockType::RegressionTree | BlockType::ClassificationTree => {
            // une question, puis deux groupes
            for x in [-4.5, 4.5] {
                frame.stroke(&Path::line(p(0.0, -4.0), p(x, 4.0)), s);
            }
            frame.fill(&Path::circle(p(0.0, -4.5), 2.2 * k), color);
            for x in [-4.5, 4.5] {
                let cell = Path::rounded_rectangle(p(x - 2.0, 2.5), Size::new(4.0 * k, 4.0 * k), border::Radius::from(1.0 * k));
                frame.fill(&cell, tile);
                frame.stroke(&cell, s);
            }
        }
        BlockType::GridSearch => {
            // grille de 3 × 3 réglages essayés, le meilleur allumé
            for (i, y) in [-6.0, -1.5, 3.0].into_iter().enumerate() {
                for (j, x) in [-6.0, -1.5, 3.0].into_iter().enumerate() {
                    let cell = Path::rounded_rectangle(p(x, y), Size::new(3.0 * k, 3.0 * k), border::Radius::from(0.8 * k));
                    if (i, j) == (0, 2) {
                        frame.fill(&cell, color);
                    } else {
                        frame.stroke(&cell, Stroke::default().with_color(color).with_width(1.1 * k));
                    }
                }
            }
        }
        BlockType::CrossValidate => {
            // une barre de lignes par pli, la part mise de côté se décale de l'une à l'autre
            for (i, y) in [-6.0, -1.5, 3.0].into_iter().enumerate() {
                let bar = Path::rounded_rectangle(p(-6.5, y), Size::new(13.0 * k, 3.0 * k), border::Radius::from(1.0 * k));
                frame.stroke(&bar, Stroke::default().with_color(color).with_width(1.1 * k));
                let side = p(-6.5 + i as f32 * 4.33, y);
                frame.fill(&Path::rounded_rectangle(side, Size::new(4.33 * k, 3.0 * k), border::Radius::from(1.0 * k)), color);
            }
        }
        BlockType::SelectFeatures => {
            // trois colonnes gardées, une mise de côté (en pointillé)
            for x in [-6.0, -2.5, 1.0] {
                frame.fill(&Path::rounded_rectangle(p(x, -6.0), Size::new(2.4 * k, 12.0 * k), border::Radius::from(1.0 * k)), color);
            }
            let mut aside = Stroke::default().with_color(color).with_width(1.0 * k);
            let dash = [1.5 * k, 1.5 * k];
            aside.line_dash = LineDash { segments: &dash, offset: 0 };
            frame.stroke(&Path::rounded_rectangle(p(4.3, -6.0), Size::new(2.4 * k, 12.0 * k), border::Radius::from(1.0 * k)), aside);
        }
        BlockType::KMeans => {
            // trois paquets de points, chacun autour de son centre
            for (cx, cy) in [(-3.5, -3.0), (3.8, -2.0), (0.0, 4.0)] {
                frame.stroke(&Path::circle(p(cx, cy), 2.8 * k), Stroke::default().with_color(Color { a: 0.5, ..color }).with_width(1.0 * k));
                frame.fill(&Path::circle(p(cx, cy), 1.3 * k), color);
            }
        }
        BlockType::ClusterReport => {
            // des barres de tailles de groupes, et la silhouette en trait
            for (x, h) in [(-5.5, 9.0), (-1.25, 6.0), (3.0, 10.5)] {
                frame.stroke(&Path::rounded_rectangle(p(x, 5.5 - h), Size::new(2.6 * k, h * k), border::Radius::from(0.6 * k)), s);
            }
            frame.stroke(&Path::line(p(-6.5, 6.0), p(6.5, 6.0)), Stroke::default().with_color(color).with_width(1.0 * k));
        }
        BlockType::Evaluate => {
            for (x, h) in [(-5.5, 4.0), (-1.25, 7.5), (3.0, 11.0)] {
                frame.fill_rectangle(p(x, 5.5 - h), Size::new(2.6 * k, h * k), color);
            }
            frame.stroke(&Path::line(p(-6.5, 6.0), p(6.5, 6.0)), Stroke::default().with_color(color).with_width(1.0 * k));
        }
    }
}

/// Une icône de bloc en tant que widget (bibliothèque, inspecteur). Le booléen : actif.
pub struct Icon(pub BlockType, pub bool);

impl<Message> canvas::Program<Message> for Icon {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let side = bounds.width.min(bounds.height);
        draw_icon(&mut frame, self.0, Point::new(bounds.width / 2.0, bounds.height / 2.0), side, self.1);
        vec![frame.into_geometry()]
    }
}

/// Petit cercle qui tourne, pour un bloc en cours d'exécution.
pub fn draw_spinner(frame: &mut Frame, c: Point, r: f32, color: Color) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| (d.as_millis() % 1000) as f32 / 1000.0);
    let start = t * std::f32::consts::TAU;
    frame.stroke(&Path::circle(c, r), Stroke::default().with_color(Color { a: 0.18, ..color }).with_width(1.8));
    let arc = Path::new(|b| {
        b.arc(Arc { center: c, radius: r, start_angle: Radians(start), end_angle: Radians(start + 1.9) });
    });
    frame.stroke(&arc, Stroke::default().with_color(color).with_width(1.8));
}

// ---------- courbes ----------

/// Au plus ~`max` points, pour garder un tracé léger même sur 100 000 epochs.
fn sample(losses: &[f32], max: usize) -> Vec<(usize, f32)> {
    let step = (losses.len() / max).max(1);
    let mut pts: Vec<(usize, f32)> = losses.iter().copied().enumerate().step_by(step).collect();
    if let Some(&last) = losses.last() {
        if pts.last().map(|p| p.0) != Some(losses.len() - 1) {
            pts.push((losses.len() - 1, last));
        }
    }
    pts
}

/// Courbe de loss inscrite dans `area`. `x_max` : epoch au bord droit,
/// `y_range` : bornes en log10 (sinon calculées sur la courbe).
pub fn draw_loss(
    frame: &mut Frame,
    area: Rectangle,
    losses: &[f32],
    x_max: usize,
    y_range: Option<(f32, f32)>,
    color: Color,
    width: f32,
    live_dot: bool,
) {
    let pts: Vec<(usize, f32)> = sample(losses, 600)
        .into_iter()
        .filter(|(_, l)| l.is_finite() && *l > 0.0)
        .map(|(i, l)| (i, l.log10()))
        .collect();
    if pts.len() < 2 {
        return;
    }
    let n = x_max.max(1) as f32;
    let (lo, hi) = y_range.unwrap_or_else(|| pts.iter().fold((f32::MAX, f32::MIN), |(a, b), (_, v)| (a.min(*v), b.max(*v))));
    let span = (hi - lo).max(1e-6);
    let to_xy = |(i, v): (usize, f32)| {
        Point::new(area.x + i as f32 / n * area.width, area.y + (1.0 - (v - lo) / span) * area.height)
    };

    let path = Path::new(|b| {
        b.move_to(to_xy(pts[0]));
        for &p in &pts[1..] {
            b.line_to(to_xy(p));
        }
    });
    frame.stroke(&path, Stroke::default().with_color(color).with_width(width));
    if live_dot {
        frame.fill(&Path::circle(to_xy(*pts.last().unwrap()), width + 1.5), color);
    }
}

/// Nuage vrai/prédit avec la diagonale « prédiction parfaite ».
pub fn draw_scatter(frame: &mut Frame, area: Rectangle, y_true: &[f32], y_pred: &[f32], radius: f32) {
    if y_true.is_empty() {
        return;
    }
    let (lo, hi) = y_true.iter().chain(y_pred).fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    let span = (hi - lo).max(1e-6);
    let to_xy = |t: f32, p: f32| {
        Point::new(area.x + (t - lo) / span * area.width, area.y + (1.0 - (p - lo) / span) * area.height)
    };

    let mut s = Stroke::default().with_color(style::COPPER).with_width(1.5);
    s.line_dash = LineDash { segments: &[5.0, 4.0], offset: 0 };
    frame.stroke(&Path::line(to_xy(lo, lo), to_xy(hi, hi)), s);

    let dot = Color { a: 0.55, ..style::INK };
    let step = (y_true.len() / 400).max(1);
    for (t, p) in y_true.iter().zip(y_pred).step_by(step) {
        frame.fill(&Path::circle(to_xy(*t, *p), radius), dot);
    }
}

fn small(content: String, position: Point, align_x: alignment::Horizontal) -> Text {
    Text {
        content,
        position,
        color: style::MUTED,
        size: 12.0.into(),
        font: style::REGULAR,
        align_x: align_x.into(),
        align_y: alignment::Vertical::Center,
        ..Text::default()
    }
}

fn superscript(n: i32) -> String {
    const DIGITS: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
    let mut s = String::new();
    if n < 0 {
        s.push('⁻');
    }
    for c in n.abs().to_string().chars() {
        s.push(DIGITS[c.to_digit(10).unwrap_or(0) as usize]);
    }
    s
}

/// Pas « rond » pour une graduation : 1, 2 ou 5 × 10^k.
fn nice_step(range: f32, ticks: f32) -> f32 {
    let raw = (range / ticks).max(1.0);
    let mag = 10f32.powf(raw.log10().floor());
    [1.0, 2.0, 5.0, 10.0].into_iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag)
}

// ---------- courbe d'erreur, avec axes ----------

pub struct LossChart<'a> {
    pub losses: &'a [f32],
    /// Epoch au bord droit (pendant un run : un peu plus loin que l'epoch courante).
    pub x_max: usize,
    pub live: bool,
    pub early_stop: bool,
}

impl<Message> canvas::Program<Message> for LossChart<'_> {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let plot = Rectangle::new(Point::new(44.0, 10.0), Size::new(bounds.width - 68.0, bounds.height - 40.0));
        let finite: Vec<f32> = self.losses.iter().copied().filter(|l| l.is_finite() && *l > 0.0).collect();

        if finite.len() < 2 {
            frame.fill_text(Text {
                size: 14.0.into(),
                ..small(
                    "La courbe apparaît pendant l'entraînement.".into(),
                    Point::new(bounds.width / 2.0, bounds.height / 2.0),
                    alignment::Horizontal::Center,
                )
            });
            return vec![frame.into_geometry()];
        }

        // axe y : décades entières qui encadrent la courbe
        let lo = finite.iter().fold(f32::MAX, |a, v| a.min(*v)).log10().floor();
        let hi = finite.iter().fold(f32::MIN, |a, v| a.max(*v)).log10().ceil().max(lo + 1.0);
        let grid = Stroke::default().with_color(style::LINE).with_width(1.0);
        let decades = (hi - lo) as i32;
        let every = (decades / 5).max(1);
        for d in (0..=decades).step_by(every as usize) {
            let y = plot.y + plot.height * (1.0 - d as f32 / decades as f32);
            frame.stroke(&Path::line(Point::new(plot.x, y), Point::new(plot.x + plot.width, y)), grid);
            frame.fill_text(small(format!("10{}", superscript(lo as i32 + d)), Point::new(plot.x - 8.0, y), alignment::Horizontal::Right));
        }

        // axe x : epochs
        let step = nice_step(self.x_max as f32, 4.0) as usize;
        let mut e = 0;
        while e <= self.x_max {
            let x = plot.x + e as f32 / self.x_max.max(1) as f32 * plot.width;
            let align = if x > plot.x + plot.width - 24.0 { alignment::Horizontal::Right } else { alignment::Horizontal::Center };
            let x = if align == alignment::Horizontal::Right { plot.x + plot.width + 16.0 } else { x };
            frame.fill_text(small(fmt::int(e), Point::new(x, plot.y + plot.height + 14.0), align));
            e += step.max(1);
        }

        draw_loss(&mut frame, plot, self.losses, self.x_max, Some((lo, hi)), style::INK, 2.0, false);
        // le point du moment, en cuivre avec un halo doux
        if let Some(last) = self.losses.iter().rposition(|l| l.is_finite() && *l > 0.0) {
            let v = self.losses[last].log10();
            let p = Point::new(
                plot.x + last as f32 / self.x_max.max(1) as f32 * plot.width,
                plot.y + (1.0 - (v - lo) / (hi - lo).max(1e-6)) * plot.height,
            );
            frame.fill(&Path::circle(p, 9.0), style::COPPER_SOFT);
            frame.fill(&Path::circle(p, 5.0), style::COPPER);
        }
        if self.early_stop && !self.live {
            frame.fill_text(Text {
                color: style::INK,
                size: 13.0.into(),
                ..small("Early stopping".into(), Point::new(plot.x + plot.width - 4.0, plot.y + 10.0), alignment::Horizontal::Right)
            });
        }
        vec![frame.into_geometry()]
    }
}

// ---------- nuage vrai / prédit ----------

pub struct ScatterChart<'a> {
    pub y_true: &'a [f32],
    pub y_pred: &'a [f32],
    pub unit: String,
}

impl<Message> canvas::Program<Message> for ScatterChart<'_> {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let plot = Rectangle::new(Point::new(8.0, 8.0), Size::new(bounds.width - 16.0, bounds.height - 30.0));
        let axis = Stroke::default().with_color(style::LINE).with_width(1.0);
        let bottom = plot.y + plot.height;
        frame.stroke(&Path::line(Point::new(plot.x, plot.y), Point::new(plot.x, bottom)), axis);
        frame.stroke(&Path::line(Point::new(plot.x, bottom), Point::new(plot.x + plot.width, bottom)), axis);
        let label = |s: String, p: Point, a| small(s, p, a);
        frame.fill_text(label("prédit".into(), Point::new(plot.x + 8.0, plot.y + 6.0), alignment::Horizontal::Left));
        frame.fill_text(label(
            format!("réel{}", self.unit),
            Point::new(plot.x + plot.width, bottom + 12.0),
            alignment::Horizontal::Right,
        ));
        draw_scatter(&mut frame, plot, self.y_true, self.y_pred, 2.6);
        vec![frame.into_geometry()]
    }
}

// ---------- matrice de confusion ----------

/// Matrice de confusion binaire : lignes = réel, colonnes = prédit, `[[VN, FP], [FN, VP]]`.
pub struct ConfusionChart {
    pub m: [[usize; 2]; 2],
}

impl<Message> canvas::Program<Message> for ConfusionChart {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let label = |s: String, p: Point, a| small(s, p, a);
        let left = 64.0;
        let top = 22.0;
        let cell = Size::new(((bounds.width - left - 8.0) / 2.0).max(10.0), ((bounds.height - top - 8.0) / 2.0).max(10.0));
        let total = self.m.iter().flatten().sum::<usize>().max(1) as f32;

        for (j, name) in ["prédit non", "prédit oui"].into_iter().enumerate() {
            let x = left + cell.width * (j as f32 + 0.5);
            frame.fill_text(label(name.into(), Point::new(x, top / 2.0), alignment::Horizontal::Center));
        }
        for (i, name) in ["réel non", "réel oui"].into_iter().enumerate() {
            let y = top + cell.height * (i as f32 + 0.5);
            frame.fill_text(label(name.into(), Point::new(left - 10.0, y), alignment::Horizontal::Right));
        }
        for i in 0..2 {
            for j in 0..2 {
                let n = self.m[i][j];
                // diagonale = bonnes réponses (cuivre doux), hors diagonale = erreurs (gris doux)
                let color = if i == j { style::COPPER } else { style::INK };
                let tl = Point::new(left + cell.width * j as f32 + 3.0, top + cell.height * i as f32 + 3.0);
                let size = Size::new(cell.width - 6.0, cell.height - 6.0);
                let alpha = if i == j { 0.10 + 0.35 * n as f32 / total } else { 0.04 + 0.12 * n as f32 / total };
                frame.fill(&Path::rounded_rectangle(tl, size, border::Radius::from(10.0)), Color { a: alpha, ..color });
                let c = tl + Vector::new(size.width / 2.0, size.height / 2.0);
                frame.fill_text(Text {
                    content: fmt::int(n),
                    position: c,
                    color: style::INK,
                    size: 22.0.into(),
                    font: style::BOLD,
                    align_x: alignment::Horizontal::Center.into(),
                    align_y: alignment::Vertical::Center,
                    ..Text::default()
                });
            }
        }
        vec![frame.into_geometry()]
    }
}

// ---------- les classes : une couleur et une forme chacune ----------

const SHAPES: usize = 5;

/// Couleur et forme d'une classe, les mêmes dans tous les graphiques. Huit couleurs et cinq
/// formes qui n'avancent pas au même rythme : 40 classes se distinguent, et deux classes
/// voisines n'ont jamais la même forme. Un oui / non garde l'encre et le cuivre.
pub fn class_look(classes: &Classes, class: f32) -> (Color, usize) {
    if classes.yes_no() {
        return (if class > 0.5 { style::COPPER } else { style::INK }, 0);
    }
    classes.position(class).map_or((style::FAINT, 0), |i| (style::CLASSES[i % style::CLASSES.len()], i % SHAPES))
}

/// Rond, carré, triangle, losange ou croix, de surface comparable à un rond de rayon `r`.
fn shape_path(shape: usize, c: Point, r: f32) -> Path {
    let p = |x: f32, y: f32| c + Vector::new(x * r, y * r);
    match shape {
        0 => Path::circle(c, r),
        1 => Path::rectangle(p(-0.9, -0.9), Size::new(1.8 * r, 1.8 * r)),
        2 => polygon(&[p(0.0, -1.2), p(1.15, 0.85), p(-1.15, 0.85)]),
        3 => polygon(&[p(0.0, -1.3), p(1.3, 0.0), p(0.0, 1.3), p(-1.3, 0.0)]),
        _ => {
            let (a, b) = (0.42, 1.2);
            polygon(&[
                p(-a, -b), p(a, -b), p(a, -a), p(b, -a), p(b, a), p(a, a), p(a, b), p(-a, b), p(-a, a), p(-b, a), p(-b, -a), p(-a, -a),
            ])
        }
    }
}

fn polygon(points: &[Point]) -> Path {
    Path::new(|b| {
        for (i, p) in points.iter().enumerate() {
            if i == 0 { b.move_to(*p) } else { b.line_to(*p) }
        }
        b.close();
    })
}

/// Le repère d'une classe, dans une légende ou un tableau.
pub struct ClassMark {
    pub look: (Color, usize),
}

impl<Message> canvas::Program<Message> for ClassMark {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let (color, shape) = self.look;
        frame.fill(&shape_path(shape, frame.center(), bounds.width.min(bounds.height) * 0.38), color);
        vec![frame.into_geometry()]
    }
}

// ---------- matrice de confusion à plusieurs classes ----------

/// Au-delà, les cases et les noms ne se lisent plus : on donne les confusions en liste.
pub const MATRIX_CLASSES: usize = 10;

/// Réel en lignes, prédit en colonnes. La teinte suit la part de la ligne : une classe rare
/// se lit aussi bien qu'une classe fréquente.
pub struct MatrixChart<'a> {
    pub matrix: &'a ClassMatrix,
    pub classes: &'a Classes,
}

const MATRIX_ROW: f32 = 40.0;
const MATRIX_TOP: f32 = 44.0;

pub fn matrix_height(matrix: &ClassMatrix) -> f32 {
    MATRIX_TOP + matrix.classes.len() as f32 * MATRIX_ROW
}

impl<Message> canvas::Program<Message> for MatrixChart<'_> {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let n = self.matrix.classes.len().max(1);
        let names: Vec<String> = self.matrix.classes.iter().map(|c| self.classes.label(*c)).collect();
        // environ 6,5 px par caractère à cette taille
        const CHAR: f32 = 6.5;
        let longest = names.iter().map(|s| s.chars().count()).max().unwrap_or(0) as f32;
        // pas de `clamp` : dans un canvas étroit, le plafond passe sous le plancher, et il
        // l'emporte (`clamp` paniquerait)
        let mut left = (longest * CHAR + 28.0).max(56.0).min(bounds.width * 0.36);
        let mut cell = (bounds.width - left) / n as f32;
        // noms trop longs pour les colonnes : elles portent le numéro donné aux lignes
        let numbered = longest * CHAR + 8.0 > cell && longest > 3.0;
        if numbered {
            left = (left + 18.0).min(bounds.width * 0.4);
            cell = (bounds.width - left) / n as f32;
        }
        let axis = |s: &str, p: Point, a| Text { font: style::BOLD, ..small(s.to_string(), p, a) };
        frame.fill_text(axis("Prédit", Point::new(left + cell * n as f32 / 2.0, 8.0), alignment::Horizontal::Center));
        frame.fill_text(axis("Réel", Point::new(0.0, 28.0), alignment::Horizontal::Left));
        for (i, (name, counts)) in names.iter().zip(&self.matrix.counts).enumerate() {
            let head = if numbered { (i + 1).to_string() } else { name.clone() };
            frame.fill_text(small(head, Point::new(left + cell * (i as f32 + 0.5), 28.0), alignment::Horizontal::Center));

            let y = MATRIX_TOP + MATRIX_ROW * i as f32;
            let (color, shape) = class_look(self.classes, self.matrix.classes[i]);
            frame.fill(&shape_path(shape, Point::new(7.0, y + MATRIX_ROW / 2.0), 4.5), color);
            let row = if numbered { format!("{}. {name}", i + 1) } else { name.clone() };
            let chars = ((left - 24.0) / CHAR).max(3.0) as usize;
            let label = Text { color: style::INK, ..small(fmt::clip(&row, chars), Point::new(18.0, y + MATRIX_ROW / 2.0), alignment::Horizontal::Left) };
            frame.fill_text(label);

            let total = counts.iter().sum::<usize>().max(1) as f32;
            for (j, &count) in counts.iter().enumerate() {
                let share = count as f32 / total;
                let tl = Point::new(left + cell * j as f32 + 1.5, y + 1.5);
                let size = Size::new((cell - 3.0).max(1.0), MATRIX_ROW - 3.0);
                // diagonale : bonnes réponses, en cuivre ; ailleurs : erreurs, en encre
                let fill = match (i == j, count) {
                    (true, _) => Color { a: 0.10 + 0.40 * share, ..style::COPPER },
                    (false, 0) => Color { a: 0.03, ..style::INK },
                    (false, _) => Color { a: 0.08 + 0.30 * share, ..style::INK },
                };
                frame.fill(&Path::rounded_rectangle(tl, size, border::Radius::from(6.0)), fill);
                let faint = count == 0;
                frame.fill_text(Text {
                    content: fmt::int(count),
                    position: tl + Vector::new(size.width / 2.0, size.height / 2.0),
                    color: if faint { style::FAINT } else { style::INK },
                    size: if n <= 6 { 15.0 } else { 13.0 }.into(),
                    font: if i == j { style::BOLD } else { style::REGULAR },
                    align_x: alignment::Horizontal::Center.into(),
                    align_y: alignment::Vertical::Center,
                    ..Text::default()
                });
            }
        }
        vec![frame.into_geometry()]
    }
}

// ---------- courbe ROC ----------

/// Courbe ROC : « oui » (ou la seconde classe) retrouvés selon les fausses alertes, la diagonale du hasard
/// en pointillé, et en cuivre le point du modèle (son seuil de 50 %).
pub struct RocChart<'a> {
    /// La classe cherchée : « oui », ou son nom.
    pub class: String,
    pub points: &'a [RocPoint],
    /// (fausses alertes, « oui » retrouvés) avec les réponses du modèle.
    pub current: (f32, f32),
}

impl<Message> canvas::Program<Message> for RocChart<'_> {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let plot = Rectangle::new(Point::new(52.0, 22.0), Size::new(bounds.width - 68.0, bounds.height - 66.0));
        let at = |fpr: f32, tpr: f32| Point::new(plot.x + fpr * plot.width, plot.y + (1.0 - tpr) * plot.height);

        let grid = Stroke::default().with_color(style::LINE).with_width(1.0);
        for t in 0..=4 {
            let v = t as f32 / 4.0;
            let label = format!("{} %", v * 100.0);
            frame.stroke(&Path::line(at(0.0, v), at(1.0, v)), grid);
            frame.fill_text(small(label.clone(), at(0.0, v) - Vector::new(8.0, 0.0), alignment::Horizontal::Right));
            frame.fill_text(small(label, at(v, 0.0) + Vector::new(0.0, 14.0), alignment::Horizontal::Center));
        }
        frame.fill_text(small(format!("« {} » retrouvés", self.class), Point::new(0.0, 6.0), alignment::Horizontal::Left));
        frame.fill_text(small("fausses alertes".into(), at(1.0, 0.0) + Vector::new(0.0, 34.0), alignment::Horizontal::Right));

        let mut chance = Stroke::default().with_color(Color { a: 0.4, ..style::INK }).with_width(1.5);
        chance.line_dash = LineDash { segments: &[5.0, 4.0], offset: 0 };
        frame.stroke(&Path::line(at(0.0, 0.0), at(1.0, 1.0)), chance);

        let curve = Path::new(|b| {
            b.move_to(at(0.0, 0.0));
            for p in self.points {
                b.line_to(at(p.fpr, p.tpr));
            }
        });
        frame.stroke(&curve, Stroke::default().with_color(style::INK).with_width(2.0).with_line_join(LineJoin::Round));

        let p = at(self.current.0, self.current.1);
        frame.fill(&Path::circle(p, 9.0), style::COPPER_SOFT);
        frame.fill(&Path::circle(p, 5.0), style::COPPER);
        vec![frame.into_geometry()]
    }
}

// ---------- score selon un réglage (voisins, profondeur) ----------

/// Score (entre 0 et 1) selon un réglage k = 1, 2, … : le nombre de voisins ou la
/// profondeur d'un arbre. Vérification en encre, apprentissage en pointillé discret,
/// la valeur retenue marquée en cuivre. Un R² négatif est posé sur le bas du cadre.
pub struct KCurveChart<'a> {
    pub train: &'a [f32],
    pub test: &'a [f32],
    pub k: usize,
}

impl<Message> canvas::Program<Message> for KCurveChart<'_> {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let n = self.test.len().min(self.train.len());
        if n == 0 {
            return vec![frame.into_geometry()];
        }
        let plot = Rectangle::new(Point::new(44.0, 10.0), Size::new(bounds.width - 60.0, bounds.height - 40.0));

        // axe y : pourcentages, par pas de 10 %, qui encadrent les deux courbes
        let all = self.test[..n].iter().chain(&self.train[..n]);
        let lo = (all.fold(1.0_f32, |a, v| a.min(*v)) * 10.0).floor().clamp(0.0, 9.0) / 10.0;
        let hi = 1.0_f32;
        let to_y = |v: f32| plot.y + (1.0 - (v.max(lo) - lo) / (hi - lo)) * plot.height;
        // axe x : k = 1 à gauche, k = n à droite
        let to_x = |k: usize| plot.x + if n > 1 { (k - 1) as f32 / (n - 1) as f32 * plot.width } else { plot.width / 2.0 };

        let grid = Stroke::default().with_color(style::LINE).with_width(1.0);
        let ticks = ((hi - lo) * 10.0).round() as usize;
        let every = ticks.div_ceil(5).max(1);
        for t in (0..=ticks).step_by(every) {
            let v = lo + t as f32 / 10.0;
            let y = to_y(v);
            frame.stroke(&Path::line(Point::new(plot.x, y), Point::new(plot.x + plot.width, y)), grid);
            frame.fill_text(small(format!("{} %", (v * 100.0).round()), Point::new(plot.x - 8.0, y), alignment::Horizontal::Right));
        }
        let step = nice_step(n as f32, 5.0) as usize;
        let mut ks: Vec<usize> = std::iter::once(1).chain((step..=n).step_by(step.max(1))).collect();
        ks.dedup();
        for k in ks {
            frame.fill_text(small(k.to_string(), Point::new(to_x(k), plot.y + plot.height + 14.0), alignment::Horizontal::Center));
        }

        // le k retenu
        if (1..=n).contains(&self.k) {
            let x = to_x(self.k);
            let mut mark = Stroke::default().with_color(style::COPPER).with_width(1.5);
            mark.line_dash = LineDash { segments: &[4.0, 4.0], offset: 0 };
            frame.stroke(&Path::line(Point::new(x, plot.y), Point::new(x, plot.y + plot.height)), mark);
        }

        let line = |values: &[f32]| {
            Path::new(|b| {
                b.move_to(Point::new(to_x(1), to_y(values[0])));
                for (i, v) in values.iter().enumerate().skip(1) {
                    b.line_to(Point::new(to_x(i + 1), to_y(*v)));
                }
            })
        };
        let mut faint = Stroke::default().with_color(Color { a: 0.4, ..style::INK }).with_width(1.5);
        faint.line_dash = LineDash { segments: &[5.0, 4.0], offset: 0 };
        frame.stroke(&line(&self.train[..n]), faint);
        frame.stroke(&line(&self.test[..n]), Stroke::default().with_color(style::INK).with_width(2.0));

        if (1..=n).contains(&self.k) {
            let p = Point::new(to_x(self.k), to_y(self.test[self.k - 1]));
            frame.fill(&Path::circle(p, 9.0), style::COPPER_SOFT);
            frame.fill(&Path::circle(p, 5.0), style::COPPER);
        }
        vec![frame.into_geometry()]
    }
}

// ---------- arbre de décision ----------

/// Une case du schéma d'un arbre.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeBox {
    /// Centre de la case, de 0 (bord gauche) à 1 (bord droit).
    pub x: f32,
    pub level: usize,
    /// Colonne et seuil de la question ; `None` pour un groupe final.
    pub question: Option<(String, String)>,
    /// Ce que l'arbre répondrait en s'arrêtant là.
    pub answer: String,
    pub rows: String,
    /// Cases du dessous (≤, >). Absentes sous une question : la suite n'est pas dessinée.
    pub children: Option<(usize, usize)>,
}

const TREE_BOX_H: f32 = 72.0;
const TREE_LEVEL_H: f32 = 114.0;

/// Hauteur du schéma, avec la place des « … » sous le dernier niveau.
pub fn tree_height(boxes: &[TreeBox]) -> f32 {
    let levels = boxes.iter().map(|b| b.level).max().unwrap_or(0);
    levels as f32 * TREE_LEVEL_H + TREE_BOX_H + 24.0
}

pub struct TreeChart {
    pub boxes: Vec<TreeBox>,
}

impl<Message> canvas::Program<Message> for TreeChart {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let bottom = self.boxes.iter().filter(|b| b.children.is_none()).count().max(1);
        let w = (bounds.width / bottom as f32 - 10.0).clamp(40.0, 170.0);
        let top = |b: &TreeBox| Point::new(b.x * bounds.width, b.level as f32 * TREE_LEVEL_H + 1.0);
        // environ 6 px par caractère à cette taille
        let chars = ((w - 10.0) / 6.0) as usize;
        let cut = |s: &str, max: usize| {
            if s.chars().count() <= max { s.to_string() } else { s.chars().take(max.saturating_sub(1)).collect::<String>() + "…" }
        };
        let line = Stroke::default().with_color(Color { a: 0.35, ..style::INK }).with_width(1.2);
        for b in &self.boxes {
            let Some((left, right)) = b.children else { continue };
            let from = top(b) + Vector::new(0.0, TREE_BOX_H);
            for (child, sign, side) in [(left, "≤", -8.0), (right, ">", 8.0)] {
                let to = top(&self.boxes[child]);
                let mid = from.y + (to.y - from.y) / 2.0;
                let elbow = Path::new(|p| {
                    p.move_to(from);
                    p.line_to(Point::new(from.x, mid));
                    p.line_to(Point::new(to.x, mid));
                    p.line_to(to);
                });
                frame.stroke(&elbow, line);
                frame.fill_text(small(sign.into(), Point::new(to.x + side, mid + 11.0), alignment::Horizontal::Center));
            }
        }
        for b in &self.boxes {
            let at = top(b);
            let shape = Path::rounded_rectangle(at - Vector::new(w / 2.0, 0.0), Size::new(w, TREE_BOX_H), border::Radius::from(8.0));
            frame.fill(&shape, if b.question.is_some() { style::SURFACE } else { style::COPPER_SOFT });
            let mut write = |s: String, y: f32, bold: bool| {
                let mut t = small(s, at + Vector::new(0.0, y), alignment::Horizontal::Center);
                t.size = 11.5.into();
                if bold {
                    (t.font, t.color) = (style::BOLD, style::INK);
                }
                frame.fill_text(t);
            };
            match &b.question {
                Some((name, threshold)) => {
                    // le nom a sa propre ligne : coupé, il pourrait désigner deux colonnes
                    write(cut(name, chars), 13.0, true);
                    write(format!("≤ {threshold} ?"), 28.0, true);
                    write(cut(&b.answer, chars), 44.0, false);
                    write(b.rows.clone(), 59.0, false);
                }
                None => {
                    write(cut(&b.answer, chars), 28.0, true);
                    write(b.rows.clone(), 46.0, false);
                }
            }
            if b.question.is_some() && b.children.is_none() {
                write("…".into(), TREE_BOX_H + 10.0, true);
            }
        }
        vec![frame.into_geometry()]
    }
}

// ---------- plus proches voisins : les classes sur un plan ----------

/// Les lignes placées sur deux colonnes (abscisse, ordonnée) : le fond montre la
/// décision du modèle sur ce plan, les autres colonnes tenues à leur moyenne ;
/// les points de vérification portent leur classe réelle, cerclés s'ils sont mal prédits.
pub struct KnnPlaneChart<'a> {
    pub neighbors: &'a Neighbors,
    pub classes: &'a Classes,
    pub x_test: &'a [Vec<f32>],
    pub y_true: &'a [f32],
    pub y_pred: &'a [f32],
    /// Colonnes affichées (indices dans l'espace d'entrée du modèle).
    pub axes: (usize, usize),
    pub names: (&'a str, &'a str),
    /// Moyennes et écarts-types : graduations en valeurs brutes.
    pub scaling: Option<&'a (Vec<f32>, Vec<f32>)>,
}

/// Le fond (régions de décision) coûte cher : il est gardé tant que le modèle et
/// les axes ne changent pas.
#[derive(Default)]
pub struct PlaneCache {
    regions: canvas::Cache,
    key: std::cell::Cell<Option<(usize, usize, usize, usize)>>,
}

impl<Message> canvas::Program<Message> for KnnPlaneChart<'_> {
    type State = PlaneCache;

    fn draw(&self, state: &PlaneCache, renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let (ax, ay) = self.axes;
        let n = self.neighbors;
        let (rows, labels) = (n.rows(), n.labels());
        let dims = rows.first().map_or(0, Vec::len);
        if ax >= dims || ay >= dims || rows.is_empty() {
            return vec![];
        }
        let plot = Rectangle::new(Point::new(52.0, 22.0), Size::new(bounds.width - 64.0, bounds.height - 64.0));

        // étendue de chaque axe : toutes les lignes, avec une petite marge
        let range = |i: usize| {
            let (lo, hi) = rows.iter().chain(self.x_test).fold((f32::MAX, f32::MIN), |(a, b), r| (a.min(r[i]), b.max(r[i])));
            let pad = ((hi - lo) * 0.06).max(1e-3);
            (lo - pad, hi + pad)
        };
        let (x0, x1) = range(ax);
        let (y0, y1) = range(ay);
        let to_p = |x: f32, y: f32| {
            Point::new(plot.x + (x - x0) / (x1 - x0) * plot.width, plot.y + (1.0 - (y - y0) / (y1 - y0)) * plot.height)
        };

        // fond : vote du modèle sur une grille, les autres colonnes à leur moyenne
        let key = (rows.as_ptr() as usize, n.k(), ax, ay);
        if state.key.get() != Some(key) {
            state.regions.clear();
            state.key.set(Some(key));
        }
        let regions = state.regions.draw(renderer, bounds.size(), |frame| {
            let mut base = vec![0.0_f32; dims];
            for r in rows {
                for (b, v) in base.iter_mut().zip(r) {
                    *b += v / rows.len() as f32;
                }
            }
            let cell = 8.0;
            let cols = (plot.width.max(0.0) / cell).ceil() as usize;
            let lines = (plot.height.max(0.0) / cell).ceil() as usize;
            let grid: Vec<Vec<f32>> = (0..lines * cols)
                .map(|g| {
                    let (j, i) = (g / cols, g % cols);
                    let mut q = base.clone();
                    q[ax] = x0 + (i as f32 + 0.5) * cell / plot.width * (x1 - x0);
                    q[ay] = y1 - (j as f32 + 0.5) * cell / plot.height * (y1 - y0);
                    q
                })
                .collect();
            // le vote du modèle lui-même : sa réponse, et la part des voix qu'elle a reçues
            let Ok(ballots) = n.ballots(&grid) else { return };
            let possible = self.classes.values().len().max(2) as f32;
            for (g, ballot) in ballots.iter().enumerate() {
                let (j, i) = (g / cols, g % cols);
                let class = n.classes()[ballot.leader()];
                let share = ballot.shares()[ballot.leader()];
                // plus le vote est net, plus la teinte est franche
                let sure = ((share * possible - 1.0) / (possible - 1.0)).clamp(0.0, 1.0);
                let (color, _) = class_look(self.classes, class);
                // l'encre, plus claire, marque davantage que les autres couleurs
                let alpha = if color == style::INK { 0.03 + 0.07 * sure } else { 0.08 + 0.14 * sure };
                let tl = Point::new(plot.x + i as f32 * cell, plot.y + j as f32 * cell);
                let size = Size::new(cell.min(plot.x + plot.width - tl.x), cell.min(plot.y + plot.height - tl.y));
                frame.fill_rectangle(tl, size, Color { a: alpha, ..color });
            }
        });

        let mut frame = Frame::new(renderer, bounds.size());
        // axes et graduations, en valeurs brutes
        let axis = Stroke::default().with_color(style::LINE).with_width(1.0);
        let bottom = plot.y + plot.height;
        frame.stroke(&Path::line(Point::new(plot.x, plot.y), Point::new(plot.x, bottom)), axis);
        frame.stroke(&Path::line(Point::new(plot.x, bottom), Point::new(plot.x + plot.width, bottom)), axis);
        let raw = |i: usize, v: f32| match self.scaling {
            Some((mean, std)) => v * std[i] + mean[i],
            None => v,
        };
        let tick = |v: f32| fmt::num(v, if v.abs() >= 100.0 { 0 } else if v.abs() >= 10.0 { 1 } else { 2 });
        for t in [0.0_f32, 0.5, 1.0] {
            let vx = x0 + t * (x1 - x0);
            let px = to_p(vx, y0).x;
            frame.stroke(&Path::line(Point::new(px, bottom), Point::new(px, bottom + 4.0)), axis);
            frame.fill_text(small(tick(raw(ax, vx)), Point::new(px, bottom + 14.0), alignment::Horizontal::Center));
            let vy = y0 + t * (y1 - y0);
            let py = to_p(x0, vy).y;
            frame.stroke(&Path::line(Point::new(plot.x - 4.0, py), Point::new(plot.x, py)), axis);
            frame.fill_text(small(tick(raw(ay, vy)), Point::new(plot.x - 8.0, py), alignment::Horizontal::Right));
        }
        let name = |s: &str, p: Point, a| Text { color: style::INK, ..small(s.to_string(), p, a) };
        frame.fill_text(name(self.names.1, Point::new(plot.x, plot.y - 12.0), alignment::Horizontal::Left));
        frame.fill_text(name(self.names.0, Point::new(plot.x + plot.width, bottom + 34.0), alignment::Horizontal::Right));

        // lignes d'apprentissage : petites et discrètes
        let step = (rows.len() / 600).max(1);
        for (r, y) in rows.iter().zip(labels).step_by(step) {
            let (color, shape) = class_look(self.classes, *y);
            frame.fill(&shape_path(shape, to_p(r[ax], r[ay]), 2.0), Color { a: 0.28, ..color });
        }
        // lignes de vérification : classe réelle, cerclées si le modèle se trompe
        let ring = Stroke::default().with_color(style::PANEL).with_width(2.0);
        let miss = Stroke::default().with_color(style::INK).with_width(1.5);
        let step = (self.x_test.len() / 600).max(1);
        for ((r, t), p) in self.x_test.iter().zip(self.y_true).zip(self.y_pred).step_by(step) {
            let c = to_p(r[ax], r[ay]);
            let (color, shape) = class_look(self.classes, *t);
            // un peu plus grand quand il faut aussi lire la forme
            let mark = shape_path(shape, c, if self.classes.yes_no() { 4.0 } else { 5.0 });
            frame.fill(&mark, color);
            frame.stroke(&mark, ring);
            if t != p {
                frame.stroke(&Path::circle(c, 7.5), miss);
            }
        }
        vec![regions, frame.into_geometry()]
    }
}

// ---------- k-moyennes ----------

/// Couleur et forme d'un groupe, les mêmes dans le nuage, la légende et le tableau.
pub fn cluster_look(cluster: usize) -> (Color, usize) {
    (style::CLASSES[cluster % style::CLASSES.len()], cluster % SHAPES)
}

/// Le repère d'un groupe en tant que widget (légende, tableau).
pub struct ClusterMark(pub usize);

impl<Message> canvas::Program<Message> for ClusterMark {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let (color, shape) = cluster_look(self.0);
        frame.fill(&shape_path(shape, Point::new(bounds.width / 2.0, bounds.height / 2.0), bounds.width.min(bounds.height) / 2.6), color);
        vec![frame.into_geometry()]
    }
}

/// Courbe des k : l'inertie en haut, la silhouette en bas, le k choisi marqué.
pub struct ElbowChart<'a> {
    /// Par k croissant.
    pub points: &'a [ml::cluster::kmeans::ElbowPoint],
    pub k: usize,
}

impl<Message> canvas::Program<Message> for ElbowChart<'_> {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let pts = self.points;
        if pts.is_empty() {
            return vec![frame.into_geometry()];
        }
        let (k0, k1) = (pts[0].k, pts[pts.len() - 1].k);
        let left = 62.0;
        let width = (bounds.width - left - 16.0).max(10.0);
        let gap = 34.0;
        // 18 px au-dessus pour le titre, 24 en dessous pour les valeurs de k
        let h = ((bounds.height - 18.0 - 24.0 - gap) / 2.0).max(20.0);
        let top = Rectangle::new(Point::new(left, 18.0), Size::new(width, h));
        let bottom = Rectangle::new(Point::new(left, 18.0 + h + gap), Size::new(width, h));
        let to_x = |k: usize| left + if k1 > k0 { (k - k0) as f32 / (k1 - k0) as f32 * width } else { width / 2.0 };
        let grid = Stroke::default().with_color(style::LINE).with_width(1.0);

        // le k choisi, sur les deux courbes
        if (k0..=k1).contains(&self.k) {
            let mut mark = Stroke::default().with_color(style::COPPER).with_width(1.5);
            mark.line_dash = LineDash { segments: &[4.0, 4.0], offset: 0 };
            let x = to_x(self.k);
            for plot in [top, bottom] {
                frame.stroke(&Path::line(Point::new(x, plot.y), Point::new(x, plot.y + plot.height)), mark);
            }
        }
        for k in k0..=k1 {
            frame.fill_text(small(k.to_string(), Point::new(to_x(k), bottom.y + bottom.height + 14.0), alignment::Horizontal::Center));
        }

        // une courbe dans son cadre, ses valeurs extrêmes en graduations
        let mut panel = |plot: Rectangle, title: &str, values: Vec<(usize, f32)>, lo: f32, hi: f32, digits: usize| {
            frame.fill_text(Text { color: style::INK, ..small(title.to_string(), Point::new(plot.x, plot.y - 10.0), alignment::Horizontal::Left) });
            let span = (hi - lo).max(1e-6);
            let to_y = |v: f32| plot.y + (1.0 - (v - lo) / span) * plot.height;
            for v in [lo, (lo + hi) / 2.0, hi] {
                let y = to_y(v);
                frame.stroke(&Path::line(Point::new(plot.x, y), Point::new(plot.x + plot.width, y)), grid);
                frame.fill_text(small(fmt::num(v, digits), Point::new(plot.x - 8.0, y), alignment::Horizontal::Right));
            }
            if values.is_empty() {
                return;
            }
            let line = Path::new(|b| {
                b.move_to(Point::new(to_x(values[0].0), to_y(values[0].1)));
                for (k, v) in &values[1..] {
                    b.line_to(Point::new(to_x(*k), to_y(*v)));
                }
            });
            frame.stroke(&line, Stroke::default().with_color(style::INK).with_width(2.0));
            for (k, v) in &values {
                let p = Point::new(to_x(*k), to_y(*v));
                if *k == self.k {
                    frame.fill(&Path::circle(p, 8.0), style::COPPER_SOFT);
                    frame.fill(&Path::circle(p, 4.5), style::COPPER);
                } else {
                    frame.fill(&Path::circle(p, 3.0), style::INK);
                }
            }
        };
        let inertia: Vec<(usize, f32)> = pts.iter().map(|p| (p.k, p.inertia)).collect();
        let (ilo, ihi) = inertia.iter().fold((f32::MAX, f32::MIN), |(a, b), (_, v)| (a.min(*v), b.max(*v)));
        let digits = if ihi >= 100.0 { 0 } else if ihi >= 10.0 { 1 } else { 2 };
        panel(top, "Inertie (plus bas = groupes plus serrés)", inertia, ilo.min(ihi), ihi.max(ilo), digits);
        let sil: Vec<(usize, f32)> = pts.iter().filter_map(|p| Some((p.k, p.silhouette?))).collect();
        let (slo, shi) = sil.iter().fold((f32::MAX, f32::MIN), |(a, b), (_, v)| (a.min(*v), b.max(*v)));
        let (slo, shi) = if sil.is_empty() { (0.0, 1.0) } else { ((slo * 10.0).floor() / 10.0, (shi * 10.0).ceil() / 10.0) };
        panel(bottom, "Silhouette (plus haut = groupes mieux séparés)", sil, slo, shi.max(slo + 0.1), 1);
        vec![frame.into_geometry()]
    }
}

/// Les lignes regroupées sur deux colonnes, colorées par groupe, et les centres.
pub struct ClusterScatterChart<'a> {
    pub x: &'a [Vec<f32>],
    pub clusters: &'a [usize],
    pub centers: &'a [Vec<f32>],
    pub axes: (usize, usize),
    pub names: (&'a str, &'a str),
    /// Moyennes et écarts-types : graduations en valeurs du fichier.
    pub scaling: Option<&'a (Vec<f32>, Vec<f32>)>,
}

/// Points dessinés au plus : au-delà, une ligne sur n.
pub const SCATTER_MAX_POINTS: usize = 3_000;

impl<Message> canvas::Program<Message> for ClusterScatterChart<'_> {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let (ax, ay) = self.axes;
        let dims = self.x.first().map_or(0, Vec::len);
        if ax >= dims || ay >= dims || self.x.is_empty() {
            return vec![frame.into_geometry()];
        }
        let plot = Rectangle::new(Point::new(58.0, 22.0), Size::new((bounds.width - 70.0).max(10.0), (bounds.height - 64.0).max(10.0)));
        let range = |i: usize| {
            let (lo, hi) = self
                .x
                .iter()
                .chain(self.centers)
                .map(|r| r[i])
                .filter(|v| v.is_finite())
                .fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
            let pad = ((hi - lo) * 0.06).max(1e-3);
            (lo - pad, hi + pad)
        };
        let (x0, x1) = range(ax);
        let (y0, y1) = range(ay);
        let to_p = |x: f32, y: f32| Point::new(plot.x + (x - x0) / (x1 - x0) * plot.width, plot.y + (1.0 - (y - y0) / (y1 - y0)) * plot.height);

        let axis = Stroke::default().with_color(style::LINE).with_width(1.0);
        let bottom = plot.y + plot.height;
        frame.stroke(&Path::line(Point::new(plot.x, plot.y), Point::new(plot.x, bottom)), axis);
        frame.stroke(&Path::line(Point::new(plot.x, bottom), Point::new(plot.x + plot.width, bottom)), axis);
        let raw = |i: usize, v: f32| match self.scaling {
            Some((mean, std)) => v * std[i] + mean[i],
            None => v,
        };
        let tick = |v: f32| fmt::num(v, if v.abs() >= 100.0 { 0 } else if v.abs() >= 10.0 { 1 } else { 2 });
        for t in [0.0_f32, 0.5, 1.0] {
            let vx = x0 + t * (x1 - x0);
            let px = to_p(vx, y0).x;
            frame.stroke(&Path::line(Point::new(px, bottom), Point::new(px, bottom + 4.0)), axis);
            frame.fill_text(small(tick(raw(ax, vx)), Point::new(px, bottom + 14.0), alignment::Horizontal::Center));
            let vy = y0 + t * (y1 - y0);
            let py = to_p(x0, vy).y;
            frame.stroke(&Path::line(Point::new(plot.x - 4.0, py), Point::new(plot.x, py)), axis);
            frame.fill_text(small(tick(raw(ay, vy)), Point::new(plot.x - 8.0, py), alignment::Horizontal::Right));
        }
        let name = |s: &str, p: Point, a| Text { color: style::INK, ..small(s.to_string(), p, a) };
        frame.fill_text(name(self.names.1, Point::new(plot.x, plot.y - 12.0), alignment::Horizontal::Left));
        frame.fill_text(name(self.names.0, Point::new(plot.x + plot.width, bottom + 34.0), alignment::Horizontal::Right));

        let step = self.x.len().div_ceil(SCATTER_MAX_POINTS).max(1);
        for (r, c) in self.x.iter().zip(self.clusters).step_by(step) {
            if !(r[ax].is_finite() && r[ay].is_finite()) {
                continue;
            }
            let (color, shape) = cluster_look(*c);
            frame.fill(&shape_path(shape, to_p(r[ax], r[ay]), 3.0), Color { a: 0.55, ..color });
        }
        // les centres : grands, cerclés, numérotés
        for (i, c) in self.centers.iter().enumerate() {
            let p = to_p(c[ax], c[ay]);
            let (color, shape) = cluster_look(i);
            frame.fill(&Path::circle(p, 11.0), style::PANEL);
            frame.stroke(&Path::circle(p, 11.0), Stroke::default().with_color(style::INK).with_width(2.0));
            frame.fill(&shape_path(shape, p, 6.0), color);
            frame.fill_text(Text { color: style::INK, ..small(format!("{}", i + 1), p + Vector::new(15.0, -10.0), alignment::Horizontal::Left) });
        }
        vec![frame.into_geometry()]
    }
}

// ---------- mini-carte ----------

pub struct Minimap<'a> {
    pub graph: &'a Graph,
    pub highlight: Option<usize>,
}

impl<Message> canvas::Program<Message> for Minimap<'_> {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let Some(b) = self.graph.bounds() else { return vec![frame.into_geometry()] };
        let pad = 10.0;
        let k = ((bounds.width - pad * 2.0) / b.width).min((bounds.height - pad * 2.0) / b.height);
        let ox = (bounds.width - b.width * k) / 2.0;
        let oy = (bounds.height - b.height * k) / 2.0;
        for n in &self.graph.nodes {
            let r = n.rect();
            let p = Point::new(ox + (r.x - b.x) * k, oy + (r.y - b.y) * k);
            let size = Size::new((r.width * k - 6.0).max(4.0), (r.height * k * 0.55).max(4.0));
            let color = if self.highlight == Some(n.id) { style::COPPER } else { Color { a: 0.7, ..style::category(n.kind.category()) } };
            frame.fill(&Path::rounded_rectangle(p, size, border::Radius::from(2.0)), color);
        }
        vec![frame.into_geometry()]
    }
}

// ---------- monogramme FL ----------

/// Le symbole Forge Lab : un F encre et un L cuivre qui ferment le carré ensemble,
/// traits arrondis d'un sixième du côté.
pub fn draw_monogram(frame: &mut Frame, tl: Point, side: f32) {
    let w = side / 6.0;
    let h = w / 2.0;
    let p = |x: f32, y: f32| tl + Vector::new(x * side, y * side);
    let pen = |c: Color| Stroke { line_cap: LineCap::Round, line_join: LineJoin::Round, ..Stroke::default().with_color(c).with_width(w) };
    let f = Path::new(|b| {
        b.move_to(p(1.0 - h / side, h / side));
        b.line_to(p(h / side, h / side));
        b.line_to(p(h / side, 1.0 - h / side));
        b.move_to(p(h / side, 0.47));
        b.line_to(p(0.74, 0.47));
    });
    frame.stroke(&f, pen(style::INK));
    let l = Path::new(|b| {
        b.move_to(p(0.40, 1.0 - h / side));
        b.line_to(p(1.0 - h / side, 1.0 - h / side));
        b.line_to(p(1.0 - h / side, 0.68));
    });
    frame.stroke(&l, pen(style::COPPER));
}

/// Le monogramme en tant que widget, carré, centré dans ses bornes.
pub struct Logo;

impl<Message> canvas::Program<Message> for Logo {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let side = bounds.width.min(bounds.height);
        let tl = Point::new((bounds.width - side) / 2.0, (bounds.height - side) / 2.0);
        draw_monogram(&mut frame, tl, side);
        vec![frame.into_geometry()]
    }
}

/// Triangle « lecture » du bouton Entraîner (le glyphe ▶ s'affiche en emoji sous Windows).
pub struct Play;

impl<Message> canvas::Program<Message> for Play {
    type State = ();

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let (w, h) = (bounds.width, bounds.height);
        let tri = Path::new(|b| {
            b.move_to(Point::new(w * 0.15, h * 0.1));
            b.line_to(Point::new(w * 0.9, h * 0.5));
            b.line_to(Point::new(w * 0.15, h * 0.9));
            b.close();
        });
        frame.fill(&tri, style::ON_ACCENT);
        vec![frame.into_geometry()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::advanced::renderer::Headless;

    /// Un moteur de rendu sans fenêtre, en logiciel : le même que celui des captures sans GPU.
    fn renderer() -> Renderer {
        iced::futures::executor::block_on(<Renderer as Headless>::new(iced::Font::DEFAULT, iced::Pixels(16.0), Some("tiny-skia")))
            .expect("rendu logiciel")
    }

    fn draw(program: &impl canvas::Program<()>, width: f32, height: f32) -> Vec<Geometry> {
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(width, height));
        program.draw(&Default::default(), &renderer(), &Theme::Dark, bounds, Cursor::Unavailable)
    }

    #[test]
    fn a_matrix_is_drawn_at_any_width() {
        let names: Vec<String> = ["une ville au nom très long", "Lyon", "Paris"].map(String::from).to_vec();
        let classes = Classes::new(vec![0.0, 1.0, 2.0], &names);
        let matrix = ClassMatrix { classes: vec![0.0, 1.0, 2.0], counts: vec![vec![3, 1, 0], vec![0, 2, 1], vec![1, 0, 4]] };
        let chart = MatrixChart { matrix: &matrix, classes: &classes };
        // iced dessine un canvas jusqu'à 1 px de large, dans une fenêtre étroite
        for width in [0.0, 1.0, 50.0, 120.0, 155.0, 160.0, 300.0, 1000.0] {
            assert_eq!(draw(&chart, width, matrix_height(&matrix)).len(), 1, "largeur {width}");
        }
    }

    #[test]
    fn every_chart_survives_a_tiny_canvas() {
        use ml::model::model::Model;
        let mut knn = ml::classification::knn::KNearestNeighbors::new(2);
        let x: Vec<Vec<f32>> = (0..12).map(|i| vec![i as f32, (i % 3) as f32]).collect();
        let y: Vec<f32> = (0..12).map(|i| [3.0, 7.0, 10.0][i % 3]).collect();
        knn.fit(&x, &y).unwrap();
        let classes = Classes::new(y.clone(), &[]);
        let points = [RocPoint { fpr: 0.0, tpr: 0.0, threshold: 1.0 }, RocPoint { fpr: 1.0, tpr: 1.0, threshold: 0.0 }];
        let (losses, scores) = ([1.0, 0.5, 0.3], [0.5, 0.7, 0.6]);
        for (w, h) in [(0.0, 0.0), (1.0, 1.0), (20.0, 300.0), (300.0, 20.0)] {
            let plane = KnnPlaneChart {
                neighbors: &knn,
                classes: &classes,
                x_test: &x,
                y_true: &y,
                y_pred: &y,
                axes: (0, 1),
                names: ("a", "b"),
                scaling: None,
            };
            draw(&plane, w, h);
            draw(&RocChart { class: "oui".into(), points: &points, current: (0.5, 0.5) }, w, h);
            draw(&KCurveChart { train: &scores, test: &scores, k: 2 }, w, h);
            draw(&LossChart { losses: &losses, x_max: 3, live: false, early_stop: false }, w, h);
            draw(&ScatterChart { y_true: &losses, y_pred: &scores, unit: String::new() }, w, h);
            draw(&ConfusionChart { m: [[3, 1], [0, 2]] }, w, h);
        }
    }
}
