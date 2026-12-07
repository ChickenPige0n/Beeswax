use gpui::{
    Animation, AnimationExt as _, BoxShadow, FontFallbacks, Image, ImageFormat, SharedString,
    SpringAnimation, SpringConfig, div, hsla, img, point, prelude::*, pulsating_between, px, rgb,
};
use std::{
    sync::{Arc, LazyLock},
    time::Duration,
};

// Beeswax Ambient Studio — Light Mode Design Tokens
pub const PRIMARY: u32 = 0x115e59;
pub const ON_PRIMARY: u32 = 0xffffff;
pub const PRIMARY_CONTAINER: u32 = 0x0f766e;
pub const SECONDARY_CONTAINER: u32 = 0xccfbf1;
pub const ON_SECONDARY_CONTAINER: u32 = 0x115e59;

pub const ERROR: u32 = 0xbe123c;
pub const ERROR_DARK: u32 = 0x9f1239;
pub const ERROR_CONTAINER: u32 = 0xffe4e6;
pub const ON_ERROR_CONTAINER: u32 = 0x881337;

pub const SURFACE_LOWEST: u32 = 0xffffff;
pub const SURFACE_LOW: u32 = 0xf8fafc;
pub const SURFACE_HIGH: u32 = 0xe2e8f0;

pub const ON_SURFACE: u32 = 0x0f172a;
pub const ON_SURFACE_VARIANT: u32 = 0x475569;
pub const OUTLINE: u32 = 0x64748b;
pub const OUTLINE_VARIANT: u32 = 0xcbd5e1;
pub const BORDER_SUBTLE: u32 = 0xe2e8f0;

pub const AMBER: u32 = 0xb45309;
pub const AMBER_DOT: u32 = 0xd97706;
pub const AMBER_SOFT: u32 = 0xfef3c7;
pub const AMBER_BORDER: u32 = 0xfde68a;

// Segoe Fluent Icons / Segoe MDL2 Assets codepoints (present on Windows 10 & 11)
pub const ICON_SETTINGS: &str = "\u{E713}";
pub const ICON_PLAY: &str = "\u{E768}";
pub const ICON_STOP: &str = "\u{E71A}";
pub const ICON_MIC: &str = "\u{E720}";
pub const ICON_REFRESH: &str = "\u{E72C}";
pub const ICON_BACK: &str = "\u{E72B}";
pub const ICON_CHECK: &str = "\u{E73E}";
pub const ICON_CHECK_CIRCLE: &str = "\u{E930}";
pub const ICON_DOWNLOAD: &str = "\u{E896}";
pub const ICON_CLOUD: &str = "\u{E753}";
pub const ICON_OPEN_NEW: &str = "\u{E8A7}";
pub const ICON_RESET: &str = "\u{E777}";
pub const ICON_CHEVRON_DOWN: &str = "\u{E70D}";
pub const ICON_CHEVRON_UP: &str = "\u{E70E}";
pub const ICON_MINIMIZE: &str = "\u{E921}";
pub const ICON_MAXIMIZE: &str = "\u{E922}";
pub const ICON_RESTORE: &str = "\u{E923}";
pub const ICON_CLOSE: &str = "\u{E8BB}";

/// Soft, diffused ambient shadow for outer Bento pods (avoids GPUI's harsh dark defaults).
pub fn shadow_pod() -> Vec<BoxShadow> {
    vec![
        BoxShadow {
            color: hsla(215. / 360., 0.28, 0.18, 0.045),
            offset: point(px(0.), px(2.)),
            blur_radius: px(10.),
            spread_radius: px(0.),
            inset: false,
        },
        BoxShadow {
            color: hsla(215. / 360., 0.24, 0.18, 0.025),
            offset: point(px(0.), px(1.)),
            blur_radius: px(2.),
            spread_radius: px(0.),
            inset: false,
        },
    ]
}

/// Whisper-soft lift for recessed cards, pill buttons, and select triggers.
pub fn shadow_control() -> Vec<BoxShadow> {
    vec![BoxShadow {
        color: hsla(215. / 360., 0.25, 0.18, 0.03),
        offset: point(px(0.), px(1.)),
        blur_radius: px(2.),
        spread_radius: px(0.),
        inset: false,
    }]
}

/// Subtle accent-tinted lift for the primary Start/Stop CTA.
pub fn shadow_cta(danger: bool) -> Vec<BoxShadow> {
    let hue = if danger { 346. / 360. } else { 174. / 360. };
    vec![BoxShadow {
        color: hsla(hue, 0.72, 0.26, 0.16),
        offset: point(px(0.), px(4.)),
        blur_radius: px(12.),
        spread_radius: px(-2.),
        inset: false,
    }]
}

/// Clean floating elevation for deferred dropdown overlays.
pub fn shadow_popover() -> Vec<BoxShadow> {
    vec![
        BoxShadow {
            color: hsla(215. / 360., 0.30, 0.14, 0.09),
            offset: point(px(0.), px(8.)),
            blur_radius: px(20.),
            spread_radius: px(-4.),
            inset: false,
        },
        BoxShadow {
            color: hsla(215. / 360., 0.24, 0.16, 0.04),
            offset: point(px(0.), px(2.)),
            blur_radius: px(5.),
            spread_radius: px(0.),
            inset: false,
        },
    ]
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PillTone {
    Ready,
    Active,
    Recording,
    Info,
    Danger,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ButtonTone {
    Primary,
    Secondary,
    DangerOutline,
    DangerSolid,
}

pub fn app_icon() -> gpui::Img {
    static ICON: LazyLock<Arc<Image>> = LazyLock::new(|| {
        Arc::new(Image::from_bytes(
            ImageFormat::Webp,
            include_bytes!("../../assets/icon.webp").to_vec(),
        ))
    });
    img(ICON.clone())
}

pub fn glyph(codepoint: &'static str, size: f32, color: u32) -> gpui::Div {
    glyph_inherit(codepoint, size).text_color(rgb(color))
}

pub fn glyph_inherit(codepoint: &'static str, size: f32) -> gpui::Div {
    let mut el = div()
        .font_family("Segoe Fluent Icons")
        .text_size(px(size))
        .line_height(px(size))
        .flex()
        .items_center()
        .justify_center()
        .child(codepoint);
    el.style().text.font_fallbacks = Some(FontFallbacks::from_fonts(vec![
        "Segoe MDL2 Assets".to_owned(),
    ]));
    el
}

pub fn mono_text(text: impl Into<SharedString>, size: f32, color: u32) -> gpui::Div {
    let mut el = div()
        .font_family("IBM Plex Mono")
        .text_size(px(size))
        .font_weight(gpui::FontWeight::MEDIUM)
        .text_color(rgb(color))
        .child(text.into());
    el.style().text.font_fallbacks = Some(FontFallbacks::from_fonts(vec![
        "Cascadia Mono".to_owned(),
        "Consolas".to_owned(),
        "Segoe UI".to_owned(),
    ]));
    el
}

pub fn status_pill(text: impl Into<SharedString>, tone: PillTone, pulse: bool) -> gpui::Div {
    let (bg, fg, dot) = match tone {
        PillTone::Ready => (SECONDARY_CONTAINER, ON_SECONDARY_CONTAINER, PRIMARY),
        PillTone::Active => (PRIMARY_CONTAINER, ON_PRIMARY, SECONDARY_CONTAINER),
        PillTone::Recording => (AMBER_SOFT, AMBER, AMBER_DOT),
        PillTone::Info => (SURFACE_HIGH, ON_SURFACE_VARIANT, OUTLINE),
        PillTone::Danger => (ERROR_CONTAINER, ON_ERROR_CONTAINER, ERROR),
    };
    let dot_el = if pulse {
        div()
            .size(px(6.))
            .rounded_full()
            .bg(rgb(dot))
            .with_animation(
                "status-dot-pulse",
                Animation::new(Duration::from_millis(1800))
                    .repeat()
                    .with_easing(pulsating_between(0.35, 1.0)),
                |el, alpha| el.opacity(alpha),
            )
            .into_any_element()
    } else {
        div()
            .size(px(6.))
            .rounded_full()
            .bg(rgb(dot))
            .into_any_element()
    };

    div()
        .h(px(24.))
        .px(px(10.))
        .rounded_full()
        .bg(rgb(bg))
        .text_color(rgb(fg))
        .flex()
        .items_center()
        .gap(px(6.))
        .child(dot_el)
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(gpui::FontWeight::MEDIUM)
                .child(text.into()),
        )
}

pub fn pill_button(
    id: &'static str,
    icon_code: Option<&'static str>,
    text: impl Into<SharedString>,
    tone: ButtonTone,
    enabled: bool,
) -> gpui::Stateful<gpui::Div> {
    let (bg, fg, border, hover_bg, icon_color) = match tone {
        ButtonTone::Primary => (
            PRIMARY_CONTAINER,
            ON_PRIMARY,
            PRIMARY_CONTAINER,
            PRIMARY,
            ON_PRIMARY,
        ),
        ButtonTone::Secondary => (
            SURFACE_LOWEST,
            ON_SURFACE,
            OUTLINE_VARIANT,
            SECONDARY_CONTAINER,
            PRIMARY,
        ),
        ButtonTone::DangerOutline => (
            SURFACE_LOWEST,
            ERROR,
            ERROR_CONTAINER,
            ERROR_CONTAINER,
            ERROR,
        ),
        ButtonTone::DangerSolid => (ERROR, ON_PRIMARY, ERROR, ERROR_DARK, ON_PRIMARY),
    };
    let mut el = div()
        .id(id)
        .h(px(28.))
        .px(px(12.))
        .rounded_full()
        .bg(rgb(bg))
        .border_1()
        .border_color(rgb(border))
        .shadow(shadow_control())
        .text_color(rgb(fg))
        .text_size(px(12.))
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .opacity(if enabled { 1. } else { 0.45 })
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.))
        .when(enabled, move |el| {
            el.cursor_pointer().hover(move |s| s.bg(rgb(hover_bg)))
        });
    if let Some(code) = icon_code {
        el = el.child(glyph(code, 11.5, icon_color));
    }
    el.child(text.into())
}

pub fn toggle_switch(
    id: &'static str,
    checked: bool,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let spring = SpringAnimation::new(SpringConfig::new(420., 32., 1.)).to(checked);
    let track = div()
        .id(id)
        .w(px(44.))
        .h(px(24.))
        .p(px(2.))
        .rounded_full()
        .opacity(if enabled { 1. } else { 0.45 })
        .flex()
        .items_center()
        .when(enabled, |el| el.cursor_pointer().on_click(on_click));

    track.with_spring((id, 1usize), spring, |el, phase| {
        let t = phase.0.clamp(0., 1.);
        let bg = phase.interpolate_clamped(rgb(OUTLINE_VARIANT), rgb(PRIMARY_CONTAINER));
        el.bg(bg).child(
            div()
                .ml(px(20. * t))
                .size(px(20.))
                .rounded_full()
                .bg(rgb(SURFACE_LOWEST))
                .shadow(shadow_control()),
        )
    })
}

pub fn progress_track(fraction: f32) -> gpui::Div {
    div()
        .h(px(7.))
        .w_full()
        .rounded_full()
        .bg(rgb(SURFACE_HIGH))
        .overflow_hidden()
        .child(
            div()
                .h_full()
                .w(gpui::relative(fraction.clamp(0., 1.)))
                .rounded_full()
                .bg(rgb(PRIMARY_CONTAINER)),
        )
}

/// 16-segment crisp level meter matching Ambient Studio design.
pub fn segmented_meter(fraction: f32, active: bool, height: f32) -> gpui::Div {
    const SEGMENTS: usize = 16;
    let clamped = if active { fraction.clamp(0., 1.) } else { 0. };
    let lit = (clamped * SEGMENTS as f32).round() as usize;
    let mut row = div()
        .h(px(height))
        .w_full()
        .flex()
        .items_center()
        .gap(px(3.));
    for idx in 0..SEGMENTS {
        let on = idx < lit;
        let color = if !on {
            SURFACE_HIGH
        } else if idx >= 13 {
            AMBER_DOT
        } else {
            PRIMARY_CONTAINER
        };
        row = row.child(div().flex_1().h_full().rounded_full().bg(rgb(color)));
    }
    row
}

/// 40-bar fine studio waveform summary computed from the 3-second enrollment clip.
pub fn waveform_peaks(samples: &[f32]) -> Vec<f32> {
    const BARS: usize = 40;
    if samples.is_empty() {
        return Vec::new();
    }
    let chunk_len = (samples.len() / BARS).max(1);
    let mut raw = Vec::with_capacity(BARS);
    let mut max_peak = 1e-4f32;
    for chunk in samples.chunks(chunk_len).take(BARS) {
        let rms = (chunk.iter().map(|v| v * v).sum::<f32>() / chunk.len() as f32).sqrt();
        max_peak = max_peak.max(rms);
        raw.push(rms);
    }
    raw.into_iter()
        .map(|v| (v / max_peak).clamp(0.14, 1.0))
        .collect()
}

pub fn studio_waveform(peaks: &[f32], progress: f32, playing: bool) -> gpui::Div {
    let count = peaks.len().max(1);
    let played_until = if playing {
        (progress.clamp(0., 1.) * count as f32).ceil() as usize
    } else {
        count
    };
    let mut row = div()
        .flex_1()
        .min_w(px(0.))
        .h(px(32.))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(3.));
    for (idx, &height) in peaks.iter().enumerate() {
        let color = if playing {
            if idx < played_until {
                PRIMARY
            } else {
                SURFACE_HIGH
            }
        } else {
            PRIMARY_CONTAINER
        };
        row = row.child(
            div()
                .flex_1()
                .h(gpui::relative(height))
                .rounded_full()
                .bg(rgb(color)),
        );
    }
    row
}

pub fn alert_banner(text: impl Into<SharedString>, is_error: bool) -> gpui::Div {
    let (bg, fg, border) = if is_error {
        (ERROR_CONTAINER, ON_ERROR_CONTAINER, 0xfecdd3)
    } else {
        (AMBER_SOFT, AMBER, AMBER_BORDER)
    };
    div()
        .px(px(14.))
        .py(px(10.))
        .rounded(px(12.))
        .border_1()
        .border_color(rgb(border))
        .bg(rgb(bg))
        .text_color(rgb(fg))
        .text_size(px(12.))
        .line_height(px(17.))
        .child(text.into())
}
