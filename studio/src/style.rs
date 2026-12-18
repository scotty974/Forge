//! Identité visuelle Forge Lab : palette, police et styles des widgets.
//!
//! Un atelier sombre et dense, pour construire des pipelines : le plan de travail
//! d'abord, des panneaux un ton au-dessus, et la couleur réservée au sens (famille d'un
//! bloc, type de donnée d'un fil, action principale). Une seule famille de police, Inter.

use iced::widget::{button, checkbox, container, pick_list, slider, text_input, toggler};
use iced::{Background, Border, Color, Font, Theme, font};
use ml::pipelines::value::ValueType;

use crate::graph::Category;

const fn rgb(hex: u32) -> Color {
    Color {
        r: ((hex >> 16) & 0xff) as f32 / 255.0,
        g: ((hex >> 8) & 0xff) as f32 / 255.0,
        b: (hex & 0xff) as f32 / 255.0,
        a: 1.0,
    }
}

// ---------- surfaces, du fond vers l'avant ----------
/// Plan de travail, fond des pages et des champs de saisie.
pub const CANVAS: Color = rgb(0x1A1C20);
/// Panneaux, blocs et cartes.
pub const PANEL: Color = rgb(0x24272C);
/// Surface douce : cartes secondaires, survol.
pub const SURFACE: Color = rgb(0x2E3238);
/// Élément actif sur une surface douce.
pub const HOVER: Color = rgb(0x3C4149);

// ---------- texte et filets ----------
/// Texte courant, et fond des actions fortes secondaires.
pub const INK: Color = rgb(0xECEEF0);
/// Texte secondaire.
pub const MUTED: Color = rgb(0xA6ACB4);
/// Texte posé sur une couleur vive ou sur l'encre claire.
pub const ON_ACCENT: Color = rgb(0x17181A);
/// Filets et bordures.
pub const LINE: Color = rgb(0x383D45);
/// Ports libres, éléments inactifs.
pub const FAINT: Color = rgb(0x6E757F);
/// Points de la grille du plan de travail.
pub const DOT: Color = rgb(0x30343A);

// ---------- accent ----------
/// Cuivre : action principale, sélection, prédiction.
pub const COPPER: Color = rgb(0xF0885C);
/// Cuivre sombre : surligner une prédiction, l'élément actif.
pub const COPPER_SOFT: Color = rgb(0x44312A);

// ---------- couleurs de sens ----------
const CYAN: Color = rgb(0x6FC3D6);
const VIOLET: Color = rgb(0xB9A5EE);
const PINK: Color = rgb(0xEE9DC0);
const AMBER: Color = rgb(0xF0BE6A);
const GREEN: Color = rgb(0x8FD3A0);

/// Réponses d'une classification à plus de deux classes, dans cet ordre fixe. Choisies pour
/// rester distinctes côte à côte sur `PANEL`, y compris pour un daltonien ; la forme des
/// points (voir `charts::class_look`) fait le reste.
pub const CLASSES: [Color; 8] = [
    rgb(0xE0703F),
    rgb(0x3BA3BD),
    rgb(0x9B78DC),
    rgb(0x6FA83F),
    rgb(0xD65A8C),
    rgb(0xB88A1E),
    rgb(0x4F82DA),
    rgb(0x1FA283),
];

/// Couleur d'une famille de blocs : en-tête, icône, mini-carte.
pub fn category(c: Category) -> Color {
    match c {
        Category::Data => CYAN,
        Category::Prep => VIOLET,
        Category::Model => AMBER,
        Category::Eval => GREEN,
    }
}

/// Couleur du type de donnée qui passe dans un port ou un fil.
pub fn value_type(t: ValueType) -> Color {
    match t {
        ValueType::Dataset => CYAN,
        ValueType::Features => VIOLET,
        ValueType::Target => PINK,
        ValueType::Model | ValueType::Clusterer => AMBER,
        ValueType::Report | ValueType::Search | ValueType::Validation | ValueType::ClusterReport => GREEN,
    }
}

// ---------- police : Inter, une seule famille ----------
pub const INTER_REGULAR: &[u8] = include_bytes!("../assets/fonts/Inter-Regular.ttf");
pub const INTER_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/Inter-SemiBold.ttf");

/// Texte courant et valeurs.
pub const REGULAR: Font = Font::with_name("Inter");
/// Titres et libellés forts : Inter SemiBold.
pub const BOLD: Font = Font {
    weight: font::Weight::Semibold,
    ..REGULAR
};

pub fn theme() -> Theme {
    Theme::custom(
        "Forge Lab",
        iced::theme::Palette {
            background: CANVAS,
            text: INK,
            primary: COPPER,
            success: INK,
            warning: COPPER,
            danger: COPPER,
        },
    )
}

// ---------- conteneurs ----------
/// Carte à filet fin, coins à 10 px.
pub fn card(_: &Theme) -> container::Style {
    container::Style {
        background: Some(PANEL.into()),
        border: Border { color: LINE, width: 1.0, radius: 10.0.into() },
        ..Default::default()
    }
}

/// Carte mise en avant (colonne cible, élément actif) : filet cuivre.
pub fn accent_card(_: &Theme) -> container::Style {
    container::Style {
        background: Some(PANEL.into()),
        border: Border { color: COPPER, width: 1.0, radius: 10.0.into() },
        ..Default::default()
    }
}

/// Carte sur fond doux, sans filet (chiffres clés, explications).
pub fn soft_card(_: &Theme) -> container::Style {
    container::Style {
        background: Some(SURFACE.into()),
        border: Border { radius: 10.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Panneau : un ton au-dessus du plan de travail.
pub fn panel(_: &Theme) -> container::Style {
    container::Style {
        background: Some(PANEL.into()),
        ..Default::default()
    }
}

pub fn fill(color: Color) -> impl Fn(&Theme) -> container::Style {
    move |_| container::Style {
        background: Some(color.into()),
        ..Default::default()
    }
}

pub fn rounded_fill(color: Color, radius: f32) -> impl Fn(&Theme) -> container::Style {
    move |_| container::Style {
        background: Some(color.into()),
        border: Border { radius: radius.into(), ..Default::default() },
        ..Default::default()
    }
}

pub fn pill(bg: Color, fg: Color) -> impl Fn(&Theme) -> container::Style {
    move |_| container::Style {
        background: Some(bg.into()),
        text_color: Some(fg),
        border: Border { radius: 999.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Message passager : fond clair, texte sombre.
pub fn toast(_: &Theme) -> container::Style {
    container::Style {
        background: Some(INK.into()),
        text_color: Some(ON_ACCENT),
        border: Border { radius: 8.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Bandeau « choses à régler » en bas du plan de travail.
pub fn banner(_: &Theme) -> container::Style {
    container::Style {
        background: Some(SURFACE.into()),
        border: Border { radius: 10.0.into(), ..Default::default() },
        ..Default::default()
    }
}

// ---------- boutons ----------
fn hovered(c: Color, status: button::Status) -> Color {
    match status {
        button::Status::Hovered => Color { a: 0.88, ..c },
        button::Status::Pressed => Color { a: 0.75, ..c },
        button::Status::Disabled => Color { a: 0.35, ..c },
        button::Status::Active => c,
    }
}

/// Action principale : cuivre (« Entraîner », « Reprendre »).
pub fn btn_primary(_: &Theme, status: button::Status) -> button::Style {
    button::Style {
        background: Some(hovered(COPPER, status).into()),
        text_color: ON_ACCENT,
        border: Border { radius: 8.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Action principale pas encore possible : grise (il reste des choses à régler).
pub fn btn_muted(_: &Theme, status: button::Status) -> button::Style {
    button::Style {
        background: Some(if status == button::Status::Hovered { HOVER } else { SURFACE }.into()),
        text_color: MUTED,
        border: Border { radius: 8.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Action forte secondaire : fond clair (« Appliquer », « Exporter »).
pub fn btn_dark(_: &Theme, status: button::Status) -> button::Style {
    button::Style {
        background: Some(hovered(INK, status).into()),
        text_color: ON_ACCENT,
        border: Border { radius: 8.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Bouton à filet fin (« Plus tard », « Dupliquer », « Arrêter »).
pub fn btn_outline(_: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered | button::Status::Pressed => Some(SURFACE.into()),
        _ => None,
    };
    button::Style {
        background: bg,
        text_color: if status == button::Status::Disabled { MUTED } else { INK },
        border: Border { color: LINE, width: 1.0, radius: 8.0.into() },
        ..Default::default()
    }
}

/// Lien cuivre (« Voir pourquoi », « Supprimer le bloc »).
pub fn btn_link(_: &Theme, status: button::Status) -> button::Style {
    button::Style {
        background: None,
        text_color: hovered(COPPER, status),
        ..Default::default()
    }
}

/// Bouton transparent (fermer, éléments de liste).
pub fn btn_ghost(_: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered | button::Status::Pressed => Some(SURFACE.into()),
        _ => None,
    };
    button::Style {
        background: bg,
        text_color: if status == button::Status::Disabled { FAINT } else { INK },
        border: Border { radius: 10.0.into(), ..Default::default() },
        ..Default::default()
    }
}

// ---------- champs ----------
pub fn input(_: &Theme, status: text_input::Status) -> text_input::Style {
    let border = match status {
        text_input::Status::Focused { .. } => INK,
        text_input::Status::Hovered => FAINT,
        _ => LINE,
    };
    text_input::Style {
        background: Background::Color(CANVAS),
        border: Border { color: border, width: 1.0, radius: 10.0.into() },
        icon: MUTED,
        placeholder: FAINT,
        value: INK,
        selection: COPPER_SOFT,
    }
}

pub fn check(_: &Theme, status: checkbox::Status) -> checkbox::Style {
    let checked = match status {
        checkbox::Status::Active { is_checked }
        | checkbox::Status::Hovered { is_checked }
        | checkbox::Status::Disabled { is_checked } => is_checked,
    };
    checkbox::Style {
        background: Background::Color(if checked { COPPER } else { CANVAS }),
        icon_color: ON_ACCENT,
        border: Border {
            color: if checked { COPPER } else { FAINT },
            width: 1.5,
            radius: 5.0.into(),
        },
        text_color: Some(INK),
    }
}

pub fn range(_: &Theme, _: slider::Status) -> slider::Style {
    slider::Style {
        rail: slider::Rail {
            backgrounds: (INK.into(), LINE.into()),
            width: 4.0,
            border: Border { radius: 2.0.into(), ..Default::default() },
        },
        handle: slider::Handle {
            shape: slider::HandleShape::Circle { radius: 8.0 },
            background: PANEL.into(),
            border_width: 1.5,
            border_color: INK,
        },
    }
}

pub fn select(_: &Theme, status: pick_list::Status) -> pick_list::Style {
    let border = match status {
        pick_list::Status::Opened { .. } => INK,
        pick_list::Status::Hovered => FAINT,
        pick_list::Status::Active => LINE,
    };
    pick_list::Style {
        text_color: INK,
        placeholder_color: MUTED,
        handle_color: MUTED,
        background: Background::Color(CANVAS),
        border: Border { color: border, width: 1.0, radius: 10.0.into() },
    }
}

pub fn switch(_: &Theme, status: toggler::Status) -> toggler::Style {
    let on = match status {
        toggler::Status::Active { is_toggled } | toggler::Status::Hovered { is_toggled } | toggler::Status::Disabled { is_toggled } => is_toggled,
    };
    toggler::Style {
        background: Background::Color(if on { COPPER } else { FAINT }),
        background_border_width: 0.0,
        background_border_color: Color::TRANSPARENT,
        foreground: Background::Color(if on { ON_ACCENT } else { INK }),
        foreground_border_width: 0.0,
        foreground_border_color: Color::TRANSPARENT,
        text_color: Some(INK),
        border_radius: None,
        padding_ratio: 0.12,
    }
}

/// Choix exclusif : l'option active ressort sur une piste douce.
pub fn segment(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| button::Style {
        background: if active { Some(HOVER.into()) } else { None },
        text_color: if active || status == button::Status::Hovered { INK } else { MUTED },
        border: Border { radius: 8.0.into(), ..Default::default() },
        ..Default::default()
    }
}

pub fn segment_track(_: &Theme) -> container::Style {
    container::Style {
        background: Some(SURFACE.into()),
        border: Border { radius: 8.0.into(), ..Default::default() },
        ..Default::default()
    }
}

pub fn kbd_light(_: &Theme) -> container::Style {
    container::Style {
        text_color: Some(MUTED),
        border: Border { color: LINE, width: 1.0, radius: 5.0.into() },
        ..Default::default()
    }
}

/// Champ de recherche de la bibliothèque : fond doux, sans filet au repos.
pub fn search(_: &Theme, status: text_input::Status) -> text_input::Style {
    let focused = matches!(status, text_input::Status::Focused { .. });
    text_input::Style {
        background: Background::Color(if focused { CANVAS } else { SURFACE }),
        border: Border { color: if focused { INK } else { Color::TRANSPARENT }, width: 1.0, radius: 10.0.into() },
        icon: MUTED,
        placeholder: MUTED,
        value: INK,
        selection: COPPER_SOFT,
    }
}

/// Onglet de la barre de gauche.
pub fn rail(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| button::Style {
        background: if active { Some(SURFACE.into()) } else { None },
        text_color: if active || status == button::Status::Hovered { INK } else { MUTED },
        border: Border { radius: 8.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Élément de la bibliothèque de blocs.
pub fn library_item(picked: bool, hovered: bool) -> container::Style {
    container::Style {
        background: if picked {
            Some(COPPER_SOFT.into())
        } else if hovered {
            Some(SURFACE.into())
        } else {
            None
        },
        text_color: Some(INK),
        border: Border { radius: 10.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Mini-carte.
pub fn minimap(_: &Theme) -> container::Style {
    container::Style {
        background: Some(PANEL.into()),
        border: Border { color: LINE, width: 1.0, radius: 10.0.into() },
        ..Default::default()
    }
}

/// Barre de zoom et autres outils flottants.
pub fn floating(_: &Theme) -> container::Style {
    container::Style {
        background: Some(PANEL.into()),
        border: Border { color: LINE, width: 1.0, radius: 8.0.into() },
        ..Default::default()
    }
}
