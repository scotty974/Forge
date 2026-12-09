//! Petits dessins au canvas : icônes de blocs, courbe d'erreur, nuage réel/prédit,
//! mini-carte, monogramme FL.

use iced::mouse::Cursor;
use iced::widget::canvas::{self, Frame, Geometry, LineCap, LineDash, LineJoin, Path, Stroke, Text, path::Arc};
use iced::{Color, Point, Radians, Rectangle, Renderer, Size, Theme, Vector, alignment, border};

use crate::fmt;
use crate::graph::{BlockType, Graph};
use crate::style;

// ---------- icônes de blocs ----------

/// Icône d'un bloc, trait encre sur un carré doux, centrée sur `c`, côté `side`.
/// Un bloc actif (sélectionné, en cours) passe en cuivre sur cuivre doux.
pub fn draw_icon(frame: &mut Frame, kind: BlockType, c: Point, side: f32, active: bool) {
    let (color, tile) = if active { (style::COPPER, style::COPPER_SOFT) } else { (style::INK, style::SURFACE) };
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
        BlockType::Normalisation => {
            for (y, x) in [(-4.0, -2.0), (0.0, 2.5), (4.0, -0.5)] {
                frame.stroke(&Path::line(p(-6.0, y), p(6.0, y)), s);
                frame.fill(&Path::circle(p(x, y), 1.8 * k), color);
            }
        }
        BlockType::SimpleRegression | BlockType::MultipleRegression => {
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
                ..small("Arrêt automatique".into(), Point::new(plot.x + plot.width - 4.0, plot.y + 10.0), alignment::Horizontal::Right)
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

// ---------- plus proches voisins : bonnes réponses selon k ----------

/// Taux de bonnes réponses selon le nombre de voisins consultés : vérification en
/// encre, apprentissage en pointillé discret, le k retenu marqué en cuivre.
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
        let lo = (all.fold(1.0_f32, |a, v| a.min(*v)) * 10.0).floor().min(9.0) / 10.0;
        let hi = 1.0_f32;
        let to_y = |v: f32| plot.y + (1.0 - (v - lo) / (hi - lo)) * plot.height;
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
            let color = if self.highlight == Some(n.id) { style::COPPER } else { style::FAINT };
            frame.fill(&Path::rounded_rectangle(p, size, border::Radius::from(2.0)), color);
        }
        vec![frame.into_geometry()]
    }
}

// ---------- monogramme FL ----------

/// Le symbole Forge Lab : un F encre et un L cuivre qui ferment le carré ensemble,
/// traits arrondis d'un sixième du côté. `light` : F en blanc (fond sombre).
pub fn draw_monogram(frame: &mut Frame, tl: Point, side: f32, light: bool) {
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
    frame.stroke(&f, pen(if light { style::WHITE } else { style::INK }));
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
        draw_monogram(&mut frame, tl, side, false);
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
        frame.fill(&tri, style::WHITE);
        vec![frame.into_geometry()]
    }
}
