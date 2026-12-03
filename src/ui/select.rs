use super::theme::{
    BORDER_SUBTLE, ICON_CHECK, ICON_CHEVRON_DOWN, ICON_CHEVRON_UP, ON_SECONDARY_CONTAINER,
    ON_SURFACE, ON_SURFACE_VARIANT, OUTLINE, OUTLINE_VARIANT, PRIMARY, SECONDARY_CONTAINER,
    SURFACE_LOW, SURFACE_LOWEST, glyph, shadow_control, shadow_popover,
};
use super::{Beeswax, SELECT_MIC, SELECT_OUTPUT, SELECT_SPEAKER};
use beeswax::i18n::pick;
use gpui::{
    Animation, AnimationExt as _, Context, KeyDownEvent, deferred, div, ease_out_quint, prelude::*,
    px, rgb,
};
use std::time::Duration;

impl Beeswax {
    /// A device picker whose list is painted as a deferred overlay with a subtle
    /// pop-in transition so opening it never shifts surrounding Bento pods.
    pub(super) fn device_select(
        &self,
        kind: u8,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let (devices, selected) = match kind {
            SELECT_MIC => (&self.inputs, self.input),
            SELECT_OUTPUT => (&self.outputs, self.output),
            _ => (&self.speakers, self.speaker),
        };
        let busy = self.job.is_some();
        let open = self.open_select == Some(kind) && !busy;
        let select_epoch = self.select_epoch;
        let default_suffix = pick(self.lang, " (Default)", "（默认）");
        let label = devices
            .get(selected)
            .map(|device| {
                format!(
                    "{}{}",
                    device.name,
                    if device.is_default {
                        default_suffix
                    } else {
                        ""
                    }
                )
            })
            .unwrap_or_else(|| pick(self.lang, "No device available", "无可用设备").into());

        let options = devices
            .iter()
            .enumerate()
            .map(|(index, device)| {
                let is_selected = index == selected;
                let text = format!(
                    "{}{}",
                    device.name,
                    if device.is_default {
                        default_suffix
                    } else {
                        ""
                    }
                );
                div()
                    .id(("device-option", kind as usize * 1000 + index))
                    .px(px(10.))
                    .py(px(7.))
                    .rounded(px(8.))
                    .text_size(px(12.))
                    .text_color(rgb(if is_selected {
                        ON_SECONDARY_CONTAINER
                    } else {
                        ON_SURFACE
                    }))
                    .font_weight(if is_selected {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .cursor_pointer()
                    .bg(rgb(if is_selected {
                        SECONDARY_CONTAINER
                    } else {
                        SURFACE_LOWEST
                    }))
                    .hover(|style| {
                        style.bg(rgb(if is_selected {
                            SECONDARY_CONTAINER
                        } else {
                            SURFACE_LOW
                        }))
                    })
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .w(px(12.))
                            .flex()
                            .items_center()
                            .justify_center()
                            .when(is_selected, |el| el.child(glyph(ICON_CHECK, 11., PRIMARY))),
                    )
                    .child(div().flex_1().min_w(px(0.)).truncate().child(text))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.job.is_none() {
                            match kind {
                                SELECT_MIC => this.input = index,
                                SELECT_OUTPUT => this.output = index,
                                SELECT_SPEAKER => this.speaker = index,
                                _ => {}
                            }
                            this.open_select = None;
                            this.status.lock().unwrap().level = 0.;
                        }
                        cx.notify();
                    }))
            })
            .collect::<Vec<_>>();

        // Bottom routing strip pickers open upwards so they never clip off the window bottom.
        let upwards = kind == SELECT_MIC || kind == SELECT_OUTPUT;

        div()
            .relative()
            .w_full()
            .min_w(px(0.))
            .flex()
            .flex_col()
            .child(
                div()
                    .id(("device-select", kind as usize))
                    .track_focus(&self.select_focus[kind as usize])
                    .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                        if this.job.is_some() {
                            return;
                        }
                        let (count, selected) = match kind {
                            SELECT_MIC => (this.inputs.len(), &mut this.input),
                            SELECT_OUTPUT => (this.outputs.len(), &mut this.output),
                            _ => (this.speakers.len(), &mut this.speaker),
                        };
                        match event.keystroke.key.as_str() {
                            "up" if count > 0 => {
                                *selected = selected.saturating_sub(1);
                                this.open_select_menu(kind);
                            }
                            "down" if count > 0 => {
                                *selected = (*selected + 1).min(count - 1);
                                this.open_select_menu(kind);
                            }
                            "enter" | "space" => {
                                this.toggle_select_menu(kind);
                            }
                            "escape" => {
                                this.open_select = None;
                            }
                            _ => return,
                        }
                        cx.stop_propagation();
                        cx.notify();
                    }))
                    .h(px(34.))
                    .px(px(12.))
                    .rounded(px(10.))
                    .border_1()
                    .border_color(rgb(if open { PRIMARY } else { OUTLINE_VARIANT }))
                    .bg(rgb(SURFACE_LOWEST))
                    .shadow(shadow_control())
                    .opacity(if busy { 0.55 } else { 1. })
                    .when(!busy, |el| {
                        el.cursor_pointer()
                            .hover(|s| s.border_color(rgb(if open { PRIMARY } else { OUTLINE })))
                    })
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(0.))
                            .text_size(px(12.))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(rgb(ON_SURFACE))
                            .truncate()
                            .child(label),
                    )
                    .child(glyph(
                        if open {
                            ICON_CHEVRON_UP
                        } else {
                            ICON_CHEVRON_DOWN
                        },
                        10.,
                        ON_SURFACE_VARIANT,
                    ))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        if this.job.is_none() {
                            this.select_focus[kind as usize].focus(window, cx);
                            this.toggle_select_menu(kind);
                        }
                        cx.notify();
                    })),
            )
            .when(open, |element| {
                let menu = div()
                    .id(("device-options", kind as usize))
                    .absolute()
                    .left_0()
                    .right_0()
                    .p(px(4.))
                    .max_h(px(210.))
                    .overflow_y_scroll()
                    .rounded(px(12.))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .bg(rgb(SURFACE_LOWEST))
                    .shadow(shadow_popover())
                    .occlude()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .children(options)
                    .with_animation(
                        ("select-pop", select_epoch),
                        Animation::new(Duration::from_millis(160)).with_easing(ease_out_quint()),
                        move |el, t| {
                            let offset = px(30. + 8. * t);
                            if upwards {
                                el.bottom(offset).opacity(t)
                            } else {
                                el.top(offset).opacity(t)
                            }
                        },
                    );
                element.child(deferred(menu).with_priority(20))
            })
    }
}
