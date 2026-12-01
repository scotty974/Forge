//! Identité visuelle Forge Studio : palette, polices et styles des widgets.

use iced::widget::{button, checkbox, container, pick_list, slider, text_input, toggler};
use iced::{Background, Border, Color, Font, Shadow, Theme, Vector, font};

const fn rgb(hex: u32) -> Color {
    Color {
        r: ((hex >> 16) & 0xff) as f32 / 255.0,
        g: ((hex >> 8) & 0xff) as f32 / 255.0,
        b: (hex & 0xff) as f32 / 255.0,
        a: 1.0,
    }
}

// ---------- palette ----------
pub const WHITE: Color = Color::WHITE;
pub const INK: Color = rgb(0x1A1C20);
pub const BRAISE: Color = rgb(0xF25C1F);
pub const AMBRE: Color = rgb(0xE0A100);
pub const ACIER: Color = rgb(0x3B7DD8);
pub const PATINE: Color = rgb(0x1F9E80);
pub const FEATURES: Color = rgb(0x8A8F98);

pub const MUTED: Color = rgb(0x6B6F76);
pub const LINE: Color = rgb(0xE6E6E3);
pub const WIRE_IDLE: Color = rgb(0xC9C9C5);
pub const DOT: Color = rgb(0xDCDCD8);
pub const SURFACE: Color = rgb(0xF4F4F2);
pub const PANEL: Color = rgb(0xFAFAF9);
pub const BRAISE_SOFT: Color = rgb(0xFEF0E8);
pub const ACIER_SOFT: Color = rgb(0xE8F0FB);

// ---------- polices ----------
pub const BOLD: Font = Font {
    weight: font::Weight::Semibold,
    ..Font::DEFAULT
};
pub const MONO: Font = Font::MONOSPACE;

pub fn theme() -> Theme {
    Theme::custom(
        "Forge Studio",
        iced::theme::Palette {
            background: WHITE,
            text: INK,
            primary: BRAISE,
            success: PATINE,
            warning: AMBRE,
            danger: BRAISE,
        },
    )
}

// ---------- conteneurs ----------
pub fn card(_: &Theme) -> container::Style {
    container::Style {
        background: Some(WHITE.into()),
        border: Border { color: LINE, width: 1.0, radius: 14.0.into() },
        ..Default::default()
    }
}

pub fn accent_card(color: Color) -> impl Fn(&Theme) -> container::Style {
    move |_| container::Style {
        background: Some(WHITE.into()),
        border: Border { color: Color { a: 0.45, ..color }, width: 1.0, radius: 14.0.into() },
        ..Default::default()
    }
}

pub fn stat_card(_: &Theme) -> container::Style {
    container::Style {
        background: Some(SURFACE.into()),
        border: Border { radius: 14.0.into(), ..Default::default() },
        ..Default::default()
    }
}

pub fn panel(_: &Theme) -> container::Style {
    container::Style {
        background: Some(PANEL.into()),
        ..Default::default()
    }
}

pub fn white(_: &Theme) -> container::Style {
    container::Style {
        background: Some(WHITE.into()),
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

pub fn tooltip(_: &Theme) -> container::Style {
    container::Style {
        background: Some(INK.into()),
        text_color: Some(WHITE),
        border: Border { radius: 8.0.into(), ..Default::default() },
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

/// Bouton noir arrondi (« Lancer », « Appliquer »).
pub fn btn_dark(_: &Theme, status: button::Status) -> button::Style {
    button::Style {
        background: Some(hovered(INK, status).into()),
        text_color: WHITE,
        border: Border { radius: 999.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Bouton plein couleur braise (« Continuer », « Relancer l'entraînement »).
pub fn btn_braise(_: &Theme, status: button::Status) -> button::Style {
    button::Style {
        background: Some(hovered(BRAISE, status).into()),
        text_color: WHITE,
        border: Border { radius: 12.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Bouton blanc à bordure fine (« Ajouter un bloc », « Pause »).
pub fn btn_outline(_: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered | button::Status::Pressed => SURFACE,
        _ => WHITE,
    };
    button::Style {
        background: Some(bg.into()),
        text_color: if status == button::Status::Disabled { MUTED } else { INK },
        border: Border { color: LINE, width: 1.0, radius: 999.0.into() },
        shadow: Shadow {
            color: Color { a: 0.05, ..INK },
            offset: Vector::new(0.0, 2.0),
            blur_radius: 6.0,
        },
        ..Default::default()
    }
}

/// Bouton secondaire rectangulaire arrondi (panneaux de droite).
pub fn btn_secondary(_: &Theme, status: button::Status) -> button::Style {
    let bg = match status {
        button::Status::Hovered | button::Status::Pressed => SURFACE,
        _ => WHITE,
    };
    button::Style {
        background: Some(bg.into()),
        text_color: INK,
        border: Border { color: LINE, width: 1.0, radius: 12.0.into() },
        ..Default::default()
    }
}

/// Lien souligné rouge (« Supprimer le bloc »).
pub fn btn_link(_: &Theme, status: button::Status) -> button::Style {
    button::Style {
        background: None,
        text_color: hovered(BRAISE, status),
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
        text_color: INK,
        border: Border { radius: 10.0.into(), ..Default::default() },
        ..Default::default()
    }
}

// ---------- champs ----------
pub fn input(_: &Theme, status: text_input::Status) -> text_input::Style {
    let border = match status {
        text_input::Status::Focused { .. } => BRAISE,
        text_input::Status::Hovered => WIRE_IDLE,
        _ => LINE,
    };
    text_input::Style {
        background: Background::Color(WHITE),
        border: Border { color: border, width: 1.0, radius: 10.0.into() },
        icon: MUTED,
        placeholder: WIRE_IDLE,
        value: INK,
        selection: Color { a: 0.25, ..BRAISE },
    }
}

pub fn check(_: &Theme, status: checkbox::Status) -> checkbox::Style {
    let checked = match status {
        checkbox::Status::Active { is_checked }
        | checkbox::Status::Hovered { is_checked }
        | checkbox::Status::Disabled { is_checked } => is_checked,
    };
    checkbox::Style {
        background: Background::Color(if checked { BRAISE } else { WHITE }),
        icon_color: WHITE,
        border: Border {
            color: if checked { BRAISE } else { WIRE_IDLE },
            width: 1.5,
            radius: 5.0.into(),
        },
        text_color: Some(INK),
    }
}

pub fn range(_: &Theme, _: slider::Status) -> slider::Style {
    slider::Style {
        rail: slider::Rail {
            backgrounds: (BRAISE.into(), LINE.into()),
            width: 5.0,
            border: Border { radius: 3.0.into(), ..Default::default() },
        },
        handle: slider::Handle {
            shape: slider::HandleShape::Circle { radius: 8.0 },
            background: BRAISE.into(),
            border_width: 3.0,
            border_color: WHITE,
        },
    }
}

pub fn select(_: &Theme, status: pick_list::Status) -> pick_list::Style {
    let border = match status {
        pick_list::Status::Opened { .. } => BRAISE,
        pick_list::Status::Hovered => WIRE_IDLE,
        pick_list::Status::Active => LINE,
    };
    pick_list::Style {
        text_color: INK,
        placeholder_color: MUTED,
        handle_color: INK,
        background: Background::Color(WHITE),
        border: Border { color: border, width: 1.0, radius: 10.0.into() },
    }
}

pub fn switch(_: &Theme, status: toggler::Status) -> toggler::Style {
    let on = match status {
        toggler::Status::Active { is_toggled } | toggler::Status::Hovered { is_toggled } | toggler::Status::Disabled { is_toggled } => is_toggled,
    };
    toggler::Style {
        background: Background::Color(if on { INK } else { LINE }),
        background_border_width: 0.0,
        background_border_color: Color::TRANSPARENT,
        foreground: Background::Color(WHITE),
        foreground_border_width: 0.0,
        foreground_border_color: Color::TRANSPARENT,
        text_color: Some(INK),
        border_radius: None,
        padding_ratio: 0.12,
    }
}

/// Onglets « Éditeur / Exécutions / Données » : un segment blanc sur fond gris.
pub fn segment(active: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| button::Style {
        background: if active { Some(WHITE.into()) } else { None },
        text_color: if active || status == button::Status::Hovered { INK } else { MUTED },
        border: Border { radius: 9.0.into(), ..Default::default() },
        shadow: if active {
            Shadow { color: Color { a: 0.08, ..INK }, offset: Vector::new(0.0, 1.0), blur_radius: 3.0 }
        } else {
            Shadow::default()
        },
        ..Default::default()
    }
}

pub fn segment_track(_: &Theme) -> container::Style {
    container::Style {
        background: Some(SURFACE.into()),
        border: Border { color: LINE, width: 1.0, radius: 12.0.into() },
        ..Default::default()
    }
}

/// Petite touche de clavier dans un bouton sombre (« Ctrl ↵ »).
pub fn kbd_dark(_: &Theme) -> container::Style {
    container::Style {
        text_color: Some(Color { a: 0.7, ..WHITE }),
        border: Border { color: Color { a: 0.3, ..WHITE }, width: 1.0, radius: 5.0.into() },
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

/// Champ de recherche de la bibliothèque : bordure sombre quand il a le focus.
pub fn search(_: &Theme, status: text_input::Status) -> text_input::Style {
    let border = match status {
        text_input::Status::Focused { .. } => INK,
        text_input::Status::Hovered => WIRE_IDLE,
        _ => LINE,
    };
    text_input::Style {
        background: Background::Color(WHITE),
        border: Border { color: border, width: if matches!(status, text_input::Status::Focused { .. }) { 1.5 } else { 1.0 }, radius: 10.0.into() },
        icon: MUTED,
        placeholder: MUTED,
        value: INK,
        selection: Color { a: 0.25, ..BRAISE },
    }
}

/// Élément de la bibliothèque de blocs.
pub fn library_item(picked: bool) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |_, status| button::Style {
        background: if picked {
            Some(SURFACE.into())
        } else if matches!(status, button::Status::Hovered | button::Status::Pressed) {
            Some(PANEL.into())
        } else {
            None
        },
        text_color: INK,
        border: Border { color: if picked { LINE } else { Color::TRANSPARENT }, width: 1.0, radius: 10.0.into() },
        ..Default::default()
    }
}

/// Encadré d'information (icône ⓘ) de l'inspecteur.
pub fn info_box(_: &Theme) -> container::Style {
    container::Style {
        background: Some(SURFACE.into()),
        border: Border { radius: 10.0.into(), ..Default::default() },
        ..Default::default()
    }
}

/// Mini-carte : cadre braise.
pub fn minimap(_: &Theme) -> container::Style {
    container::Style {
        background: Some(WHITE.into()),
        border: Border { color: BRAISE, width: 1.5, radius: 10.0.into() },
        shadow: Shadow { color: Color { a: 0.08, ..INK }, offset: Vector::new(0.0, 4.0), blur_radius: 12.0 },
        ..Default::default()
    }
}

/// Barre de zoom et autres outils flottants.
pub fn floating(_: &Theme) -> container::Style {
    container::Style {
        background: Some(WHITE.into()),
        border: Border { color: LINE, width: 1.0, radius: 10.0.into() },
        shadow: Shadow { color: Color { a: 0.06, ..INK }, offset: Vector::new(0.0, 2.0), blur_radius: 8.0 },
        ..Default::default()
    }
}
