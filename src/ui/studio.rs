use super::theme::{
    AMBER, BORDER_SUBTLE, ButtonTone, ERROR, ERROR_DARK, ICON_BACK, ICON_CLOSE, ICON_MAXIMIZE,
    ICON_MIC, ICON_MINIMIZE, ICON_PLAY, ICON_REFRESH, ICON_RESTORE, ICON_SETTINGS, ICON_STOP,
    ON_PRIMARY, ON_SECONDARY_CONTAINER, ON_SURFACE, ON_SURFACE_VARIANT, OUTLINE, OUTLINE_VARIANT,
    PRIMARY, PRIMARY_CONTAINER, PillTone, SECONDARY_CONTAINER, SURFACE_HIGH, SURFACE_LOW,
    SURFACE_LOWEST, alert_banner, app_icon, glyph, glyph_inherit, mono_text, pill_button,
    progress_track, segmented_meter, shadow_control, shadow_cta, shadow_pod, status_pill,
    studio_waveform,
};
use super::{
    Beeswax, CHUNK_WAIT_MS, MODEL_LOOKAHEAD_MS, Page, SELECT_MIC, SELECT_OUTPUT, SELECT_SPEAKER,
};
use crate::{model_download, updates};
use beeswax::{
    audio::Status,
    i18n::{Language, pick},
};
use gpui::{
    Animation, AnimationExt as _, Context, SpringAnimation, SpringConfig, WindowControlArea, div,
    ease_out_quint, prelude::*, px, rgb,
};
use std::time::Duration;

impl Beeswax {
    pub(super) fn status_badge(
        &self,
        state: &Status,
        busy: bool,
    ) -> (&'static str, PillTone, bool) {
        let lang = self.lang;
        if self.runtime_error.is_some() {
            (
                pick(lang, "Runtime Error", "运行异常"),
                PillTone::Danger,
                false,
            )
        } else if state.recording {
            (
                pick(lang, "Enrolling", "正在录入"),
                PillTone::Recording,
                true,
            )
        } else if state.monitoring {
            (
                pick(lang, "Mic Check", "麦克风测试"),
                PillTone::Recording,
                true,
            )
        } else if state.previewing {
            (pick(lang, "Previewing", "正在试听"), PillTone::Info, true)
        } else if busy && state.gated {
            (pick(lang, "Gated", "静音门控"), PillTone::Active, false)
        } else if busy {
            (pick(lang, "Filtering", "过滤中"), PillTone::Active, false)
        } else if self.voice.is_some() {
            (pick(lang, "Ready", "已就绪"), PillTone::Ready, false)
        } else {
            (
                pick(lang, "Setup Needed", "待录入"),
                PillTone::Recording,
                false,
            )
        }
    }

    pub(super) fn render_header(
        &self,
        state: &Status,
        update_state: &updates::State,
        busy: bool,
        maximized: bool,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let lang = self.lang;
        let (badge_label, badge_tone, pulse) = self.status_badge(state, busy);
        let in_settings = self.page == Page::Settings;

        div()
            .h(px(44.))
            .pl(px(16.))
            .pr(px(8.))
            .bg(rgb(SURFACE_LOW))
            .border_b_1()
            .border_color(rgb(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .flex_shrink_0()
            // Draggable titlebar brand + live status + empty drag spacer
            .child(
                div()
                    .flex_1()
                    .h_full()
                    .min_w(px(0.))
                    .window_control_area(WindowControlArea::Drag)
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(app_icon().size(px(22.)).rounded(px(6.)))
                    .child(
                        div()
                            .text_size(px(14.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(ON_SURFACE))
                            .child("Beeswax"),
                    )
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(rgb(ON_SURFACE_VARIANT))
                            .child(if in_settings {
                                pick(lang, "Settings & Models", "设置与模型管理")
                            } else {
                                concat!("v", env!("CARGO_PKG_VERSION"))
                            }),
                    )
                    .child(
                        div()
                            .ml(px(4.))
                            .child(status_pill(badge_label, badge_tone, pulse)),
                    ),
            )
            // Right interactive pills + native Windows window controls
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .flex_shrink_0()
                    .when(!in_settings && update_state.available.is_some(), |row| {
                        let (version, url) = update_state.available.clone().unwrap_or_default();
                        let label = match lang {
                            Language::En => format!("Update v{version}"),
                            Language::ZhCn => format!("新版本 v{version}"),
                        };
                        row.child(
                            pill_button("open-update", None, label, ButtonTone::Secondary, true)
                                .on_click(cx.listener(move |_, _, _, cx| {
                                    updates::open_release(&url);
                                    cx.notify();
                                })),
                        )
                    })
                    .child(
                        div()
                            .h(px(28.))
                            .p(px(2.))
                            .rounded_full()
                            .bg(rgb(SURFACE_LOWEST))
                            .border_1()
                            .border_color(rgb(OUTLINE_VARIANT))
                            .flex()
                            .items_center()
                            .gap(px(2.))
                            .child(lang_pill("lang-en", "EN", lang == Language::En).on_click(
                                cx.listener(|this, _, _, cx| {
                                    this.choose_language(Language::En);
                                    cx.notify();
                                }),
                            ))
                            .child(
                                lang_pill("lang-zh", "中文", lang == Language::ZhCn).on_click(
                                    cx.listener(|this, _, _, cx| {
                                        this.choose_language(Language::ZhCn);
                                        cx.notify();
                                    }),
                                ),
                            ),
                    )
                    .when(!in_settings, |row| {
                        row.child(
                            pill_button(
                                "nav-settings",
                                Some(ICON_SETTINGS),
                                pick(lang, "Settings", "设置"),
                                ButtonTone::Secondary,
                                true,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_page(Page::Settings);
                                cx.notify();
                            })),
                        )
                    })
                    .when(in_settings, |row| {
                        row.child(
                            pill_button(
                                "nav-back",
                                Some(ICON_BACK),
                                pick(lang, "Back to Studio", "返回工作台"),
                                ButtonTone::Secondary,
                                true,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_page(Page::Studio);
                                cx.notify();
                            })),
                        )
                    })
                    // Subtle vertical divider before window controls
                    .child(
                        div()
                            .w(px(1.))
                            .h(px(16.))
                            .mx(px(2.))
                            .bg(rgb(OUTLINE_VARIANT)),
                    )
                    // Custom Windows caption buttons powered by native WindowControlArea
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.))
                            .child(window_control_button(
                                ICON_MINIMIZE,
                                WindowControlArea::Min,
                                false,
                            ))
                            .child(window_control_button(
                                if maximized {
                                    ICON_RESTORE
                                } else {
                                    ICON_MAXIMIZE
                                },
                                WindowControlArea::Max,
                                false,
                            ))
                            .child(window_control_button(
                                ICON_CLOSE,
                                WindowControlArea::Close,
                                true,
                            )),
                    ),
            )
    }

    pub(super) fn render_studio(
        &self,
        state: &Status,
        model_setup: &model_download::State,
        busy: bool,
        can_start: bool,
        filtering: bool,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let lang = self.lang;
        let mic_select = self.device_select(SELECT_MIC, cx);
        let output_select = self.device_select(SELECT_OUTPUT, cx);
        let speaker_select = self.device_select(SELECT_SPEAKER, cx);
        let has_notice = self.runtime_error.is_some()
            || model_setup.error.is_some()
            || model_setup.active
            || !state.note.is_empty();

        div()
            .w_full()
            .max_w(px(920.))
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(16.))
            // Row 1: Main Bento Grid (7 : 5 asymmetric split)
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_stretch()
                    .gap(px(20.))
                    .child(self.render_voice_pod(state, busy, speaker_select, cx))
                    .child(self.render_action_pod(
                        state,
                        model_setup,
                        busy,
                        can_start,
                        filtering,
                        cx,
                    )),
            )
            // Optional contextual alerts (runtime error, download progress/failure, CUDA fallback note)
            .when(has_notice, |col| {
                col.child(self.render_studio_notices(state, model_setup, cx))
            })
            // Row 2: 3-Column Audio Routing Strip
            .child(self.render_routing_strip(state, busy, filtering, mic_select, output_select, cx))
            // Subtle bottom status line
            .child(self.render_status_bar(state, busy, lang))
    }

    fn render_voice_pod(
        &self,
        state: &Status,
        busy: bool,
        speaker_select: impl IntoElement,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let lang = self.lang;
        let has_voice = self.voice.is_some();

        let status_chip_text = if state.recording {
            pick(lang, "Recording 6.0s", "录制中 6.0s")
        } else if has_voice {
            pick(lang, "Enrolled 3.0s", "已录入 3.0s")
        } else {
            pick(lang, "Not enrolled", "未录入")
        };

        let elapsed_secs = if state.previewing {
            (state.progress * 3.0).clamp(0.0, 3.0)
        } else {
            0.0
        };
        let time_label = format!("0:0{} / 0:03", elapsed_secs.round() as u32);

        div()
            .flex_grow(7.)
            .flex_shrink(1.)
            .flex_basis(px(0.))
            .min_w(px(0.))
            .rounded(px(16.))
            .bg(rgb(SURFACE_LOW))
            .border_1()
            .border_color(rgb(if !has_voice && !state.recording {
                0xf59e0b
            } else {
                BORDER_SUBTLE
            }))
            .shadow(shadow_pod())
            .p(px(20.))
            .flex()
            .flex_col()
            .justify_between()
            .gap(px(16.))
            // Pod header
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.))
                            .child(
                                div()
                                    .text_size(px(17.))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(ON_SURFACE))
                                    .child(pick(lang, "Target Voice", "目标声纹")),
                            )
                            .child(
                                div()
                                    .px(px(10.))
                                    .py(px(3.))
                                    .rounded_full()
                                    .bg(rgb(SURFACE_LOWEST))
                                    .border_1()
                                    .border_color(rgb(BORDER_SUBTLE))
                                    .shadow(shadow_control())
                                    .text_size(px(11.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(if has_voice && !state.recording {
                                        PRIMARY
                                    } else {
                                        AMBER
                                    }))
                                    .child(status_chip_text),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .when(has_voice && !state.recording, |row| {
                                let previewing = state.previewing;
                                row.child(
                                    pill_button(
                                        "pod-play",
                                        Some(if previewing { ICON_STOP } else { ICON_PLAY }),
                                        if previewing {
                                            pick(lang, "Stop", "停止")
                                        } else {
                                            pick(lang, "Play", "试听")
                                        },
                                        if previewing {
                                            ButtonTone::DangerOutline
                                        } else {
                                            ButtonTone::Secondary
                                        },
                                        !busy || previewing,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if this.job.is_some() {
                                            this.stop();
                                        } else {
                                            this.preview();
                                        }
                                        cx.notify();
                                    })),
                                )
                            })
                            .child(if state.recording {
                                pill_button(
                                    "pod-cancel-record",
                                    Some(ICON_STOP),
                                    pick(lang, "Cancel", "取消"),
                                    ButtonTone::DangerSolid,
                                    true,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.stop();
                                    cx.notify();
                                }))
                            } else {
                                pill_button(
                                    "pod-record",
                                    None,
                                    if has_voice {
                                        pick(lang, "Re-record", "重录")
                                    } else {
                                        pick(lang, "Record Voice", "录制声纹")
                                    },
                                    if has_voice {
                                        ButtonTone::Secondary
                                    } else {
                                        ButtonTone::Primary
                                    },
                                    !busy,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.begin(true, false);
                                    cx.notify();
                                }))
                            })
                            .when(has_voice && !state.recording, |row| {
                                row.child(
                                    pill_button(
                                        "pod-forget",
                                        None,
                                        pick(lang, "Clear", "清除"),
                                        ButtonTone::DangerOutline,
                                        !busy,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.forget_voice();
                                        cx.notify();
                                    })),
                                )
                            }),
                    ),
            )
            // Center: Waveform well OR Recording prompt OR Empty prompt
            .child(if state.recording {
                let captured = (state.progress * 6.0).min(6.0);
                div()
                    .rounded(px(12.))
                    .bg(rgb(SURFACE_LOWEST))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .px(px(14.))
                    .py(px(12.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(
                        div()
                            .text_size(px(12.5))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(rgb(ON_SURFACE))
                            .child(pick(
                                lang,
                                "Read aloud: “This is my voice. I am speaking clearly at my normal volume.”",
                                "请自然朗读：“这是我的声音，我正在以正常音量清晰地说话。”",
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.))
                            .child(div().flex_1().child(progress_track(state.progress)))
                            .child(mono_text(
                                format!("{captured:.1} / 6.0s"),
                                12.,
                                ON_SURFACE_VARIANT,
                            )),
                    )
                    .with_animation(
                        "voice-recording-enter",
                        Animation::new(Duration::from_millis(200)).with_easing(ease_out_quint()),
                        |el, t| el.opacity(t),
                    )
                    .into_any_element()
            } else if has_voice {
                div()
                    .rounded(px(12.))
                    .bg(rgb(SURFACE_LOWEST))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .px(px(16.))
                    .py(px(12.))
                    .flex()
                    .items_center()
                    .gap(px(14.))
                    .child(studio_waveform(
                        &self.waveform,
                        state.progress,
                        state.previewing,
                    ))
                    .child(
                        div()
                            .flex_shrink_0()
                            .child(mono_text(time_label, 12.5, ON_SURFACE_VARIANT)),
                    )
                    .into_any_element()
            } else {
                div()
                    .rounded(px(12.))
                    .bg(rgb(SURFACE_LOWEST))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .px(px(16.))
                    .py(px(14.))
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(13.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(ON_SURFACE))
                            .child(pick(
                                lang,
                                "Record a 6-second voice sample to begin",
                                "请先录制 6 秒个人声纹以开始降噪",
                            )),
                    )
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(rgb(ON_SURFACE_VARIANT))
                            .child(pick(
                                lang,
                                "Speak alone in a quiet moment. The clearest 3 seconds are extracted locally.",
                                "请在安静环境下独自说话 6 秒，系统会在本地自动提取最清晰的 3 秒片段。",
                            )),
                    )
                    .into_any_element()
            })
            // Bottom: Playback speaker selector
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(rgb(ON_SURFACE_VARIANT))
                            .flex_shrink_0()
                            .child(pick(lang, "Preview Speaker", "试听扬声器")),
                    )
                    .child(
                        div()
                            .flex_1()
                            .max_w(px(300.))
                            .min_w(px(0.))
                            .child(speaker_select),
                    ),
            )
    }

    fn render_action_pod(
        &self,
        state: &Status,
        model_setup: &model_download::State,
        busy: bool,
        can_start: bool,
        filtering: bool,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let lang = self.lang;
        let total_delay = state.capture_ms + CHUNK_WAIT_MS + MODEL_LOOKAHEAD_MS + state.buffer_ms;

        let engine_badge = if !state.engine.is_empty() && !state.model.is_empty() {
            format!("{} {}", state.engine, state.model)
        } else {
            format!(
                "{} {}",
                self.backend.label(),
                self.effective_precision_label()
            )
        };

        let chunk_value = if !filtering {
            pick(lang, "Idle", "待机").to_owned()
        } else if state.gated {
            pick(lang, "0.0 ms (gated)", "0.0 ms (门控)").to_owned()
        } else {
            format!("{:.1} ms", state.inference_ms)
        };

        let delay_value = if filtering {
            format!("≈{total_delay:.0} ms")
        } else {
            pick(lang, "Idle", "待机").to_owned()
        };

        let out_db = 20. * state.output_level.max(1e-5).log10();
        let out_frac = ((out_db + 60.) / 60.).clamp(0., 1.);
        let has_stream_issues = state.underruns > 0 || state.dropped > 0;
        let stream_issue_tag = if has_stream_issues {
            Some(match lang {
                Language::En => format!("{}g {}d", state.underruns, state.dropped),
                Language::ZhCn => format!("{}欠载 {}丢弃", state.underruns, state.dropped),
            })
        } else {
            None
        };

        let primary_label = if filtering {
            pick(lang, "Stop Filtering", "停止过滤")
        } else if busy {
            pick(lang, "Stop", "停止")
        } else if self.runtime_error.is_some() {
            pick(lang, "Unavailable", "环境不可用")
        } else if model_setup.active {
            pick(lang, "Preparing Models…", "正在准备模型…")
        } else if !model_setup.ready {
            pick(lang, "Models Missing", "缺少模型")
        } else if self.voice.is_none() {
            pick(lang, "Enroll Voice First", "请先录制声纹")
        } else {
            pick(lang, "Start Filtering", "开始过滤")
        };

        let actionable = busy || (can_start && self.voice.is_some() && !self.outputs.is_empty());
        let (cta_bg, cta_hover) = if busy {
            (ERROR, ERROR_DARK)
        } else if actionable {
            (PRIMARY_CONTAINER, PRIMARY)
        } else {
            (OUTLINE, ON_SURFACE_VARIANT)
        };

        // Smoothly animated Isolated Output drawer (glides open/closed with spring physics)
        let isolated_drawer = div()
            .w_full()
            .overflow_hidden()
            .child(
                div()
                    .w_full()
                    .h(px(52.))
                    .rounded(px(12.))
                    .bg(rgb(SURFACE_LOWEST))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .px(px(12.))
                    .py(px(8.))
                    .flex()
                    .flex_col()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(if state.gated {
                                                ON_SURFACE_VARIANT
                                            } else {
                                                PRIMARY
                                            }))
                                            .child(pick(lang, "Isolated Output", "分离后输出")),
                                    )
                                    .when_some(stream_issue_tag, |row, tag| {
                                        row.child(
                                            div()
                                                .px(px(6.))
                                                .py(px(1.))
                                                .rounded_full()
                                                .bg(rgb(SURFACE_HIGH))
                                                .child(mono_text(tag, 10., AMBER)),
                                        )
                                    }),
                            )
                            .child(mono_text(
                                if state.gated {
                                    pick(lang, "Muted", "静音").to_owned()
                                } else {
                                    format!("{out_db:.0} dB")
                                },
                                11.5,
                                ON_SURFACE_VARIANT,
                            )),
                    )
                    .child(segmented_meter(out_frac, filtering && !state.gated, 6.)),
            )
            .with_spring(
                "isolated-output-drawer",
                SpringAnimation::new(SpringConfig::new(260., 28., 1.)).to(filtering),
                |el, phase| {
                    let t = phase.0.clamp(0., 1.);
                    el.h(px(52. * t)).mt(px(12. * t)).opacity(t)
                },
            );

        div()
            .flex_grow(5.)
            .flex_shrink(1.)
            .flex_basis(px(0.))
            .min_w(px(0.))
            .rounded(px(16.))
            .bg(rgb(SURFACE_LOW))
            .border_1()
            .border_color(rgb(if filtering {
                PRIMARY_CONTAINER
            } else {
                BORDER_SUBTLE
            }))
            .shadow(shadow_pod())
            .p(px(20.))
            .flex()
            .flex_col()
            .justify_between()
            .gap(px(14.))
            .child(
                div()
                    .flex()
                    .flex_col()
                    // Engine header row
                    .child(
                        div()
                            .mb(px(12.))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(ON_SURFACE_VARIANT))
                                    .child(pick(lang, "Inference Engine", "推理引擎")),
                            )
                            .child(mono_text(engine_badge, 12.5, ON_SURFACE)),
                    )
                    // 2-column telemetry cards
                    .child(
                        div()
                            .flex()
                            .items_stretch()
                            .gap(px(12.))
                            .child(telemetry_card(
                                pick(lang, "Chunk Compute", "单块耗时"),
                                chunk_value,
                            ))
                            .child(telemetry_card(
                                pick(lang, "Added Delay", "附加延迟"),
                                delay_value,
                            )),
                    )
                    // Spring-animated Isolated Output drawer
                    .child(isolated_drawer),
            )
            // Primary CTA button
            .child(
                div()
                    .id("pod-shield-btn")
                    .w_full()
                    .h(px(46.))
                    .px(px(20.))
                    .rounded(px(14.))
                    .bg(rgb(cta_bg))
                    .shadow(shadow_cta(busy))
                    .text_color(rgb(ON_PRIMARY))
                    .text_size(px(14.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .flex()
                    .items_center()
                    .justify_center()
                    .gap(px(8.))
                    .when(busy || can_start, |el| {
                        el.cursor_pointer().hover(move |s| s.bg(rgb(cta_hover)))
                    })
                    .child(glyph(
                        if busy { ICON_STOP } else { ICON_PLAY },
                        14.,
                        ON_PRIMARY,
                    ))
                    .child(primary_label)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.job.is_some() {
                            this.stop();
                        } else if can_start {
                            this.begin(false, false);
                        }
                        cx.notify();
                    })),
            )
    }

    fn render_studio_notices(
        &self,
        state: &Status,
        model_setup: &model_download::State,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let lang = self.lang;
        div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .when(model_setup.active, |col| {
                let msg = model_setup.message.clone().unwrap_or_else(|| {
                    pick(lang, "Downloading voice models…", "正在下载语音模型…").to_owned()
                });
                col.child(
                    div()
                        .rounded(px(12.))
                        .bg(rgb(SURFACE_LOW))
                        .border_1()
                        .border_color(rgb(BORDER_SUBTLE))
                        .px(px(14.))
                        .py(px(10.))
                        .flex()
                        .flex_col()
                        .gap(px(6.))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(12.))
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(rgb(ON_SURFACE))
                                        .child(msg),
                                )
                                .child(mono_text(
                                    format!("{:.0}%", model_setup.progress * 100.),
                                    12.,
                                    PRIMARY,
                                )),
                        )
                        .child(progress_track(model_setup.progress)),
                )
            })
            .when(model_setup.error.is_some(), |col| {
                let err = model_setup.error.clone().unwrap_or_default();
                col.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(10.))
                        .child(div().flex_1().child(alert_banner(err, true)))
                        .child(
                            pill_button(
                                "retry-models",
                                None,
                                pick(lang, "Retry", "重试"),
                                ButtonTone::Secondary,
                                true,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.retry_model_download();
                                cx.notify();
                            })),
                        ),
                )
            })
            .when(!state.note.is_empty(), |col| {
                col.child(alert_banner(state.note.clone(), false))
            })
            .when(self.runtime_error.is_some(), |col| {
                col.child(alert_banner(
                    self.runtime_error.clone().unwrap_or_default(),
                    true,
                ))
            })
    }

    fn render_routing_strip(
        &self,
        state: &Status,
        busy: bool,
        filtering: bool,
        mic_select: impl IntoElement,
        output_select: impl IntoElement,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let lang = self.lang;
        let meter_active = state.recording || state.monitoring || filtering;
        let db = 20. * state.level.max(1e-5).log10();
        let level_frac = ((db + 60.) / 60.).clamp(0., 1.);
        let is_cable = self.output_is_cable();

        let mic_header = if state.capture_rate > 0 {
            match lang {
                Language::En => format!("Physical Mic ({} kHz)", state.capture_rate / 1000),
                Language::ZhCn => format!("物理麦克风 ({} kHz)", state.capture_rate / 1000),
            }
        } else {
            match lang {
                Language::En => format!("Physical Mic ({})", self.inputs.len()),
                Language::ZhCn => format!("物理麦克风 ({})", self.inputs.len()),
            }
        };

        div()
            .w_full()
            .pt(px(16.))
            .border_t_1()
            .border_color(rgb(BORDER_SUBTLE))
            .flex()
            .items_stretch()
            .gap(px(16.))
            // Column 1: Physical Microphone
            .child(
                div()
                    .flex_1()
                    .min_w(px(0.))
                    .rounded(px(16.))
                    .bg(rgb(SURFACE_LOW))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .shadow(shadow_pod())
                    .p(px(14.))
                    .flex()
                    .flex_col()
                    .justify_between()
                    .gap(px(10.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(ON_SURFACE_VARIANT))
                                    .truncate()
                                    .child(mic_header),
                            )
                            .child(
                                div()
                                    .id("refresh-devices")
                                    .size(px(24.))
                                    .rounded_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .opacity(if busy { 0.4 } else { 1. })
                                    .when(!busy, |el| {
                                        el.cursor_pointer().hover(|s| s.bg(rgb(SURFACE_HIGH)))
                                    })
                                    .child(glyph(ICON_REFRESH, 12., ON_SURFACE_VARIANT))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.refresh();
                                        cx.notify();
                                    })),
                            ),
                    )
                    .child(mic_select),
            )
            // Column 2: Virtual Output
            .child(
                div()
                    .flex_1()
                    .min_w(px(0.))
                    .rounded(px(16.))
                    .bg(rgb(SURFACE_LOW))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .shadow(shadow_pod())
                    .p(px(14.))
                    .flex()
                    .flex_col()
                    .justify_between()
                    .gap(px(10.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(ON_SURFACE_VARIANT))
                                    .child(pick(lang, "Virtual Output", "虚拟输出")),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(if is_cable {
                                        PRIMARY
                                    } else {
                                        ON_SURFACE_VARIANT
                                    }))
                                    .child(if self.outputs.is_empty() {
                                        pick(lang, "None", "无")
                                    } else if is_cable {
                                        pick(lang, "Virtual mic", "虚拟麦")
                                    } else {
                                        pick(lang, "Direct monitor", "直接监听")
                                    }),
                            ),
                    )
                    .child(output_select),
            )
            // Column 3: Mic Test & Segmented Meter
            .child(
                div()
                    .flex_1()
                    .min_w(px(0.))
                    .rounded(px(16.))
                    .bg(rgb(SURFACE_LOW))
                    .border_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .shadow(shadow_pod())
                    .p(px(14.))
                    .flex()
                    .flex_col()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                pill_button(
                                    "pod-test-mic",
                                    Some(if state.monitoring {
                                        ICON_STOP
                                    } else {
                                        ICON_MIC
                                    }),
                                    if state.monitoring {
                                        pick(lang, "Stop Test", "停止测试")
                                    } else {
                                        pick(lang, "Test Mic", "测试麦克风")
                                    },
                                    if state.monitoring {
                                        ButtonTone::DangerOutline
                                    } else {
                                        ButtonTone::Secondary
                                    },
                                    !busy || state.monitoring,
                                )
                                .on_click(cx.listener(
                                    |this, _, _, cx| {
                                        if this.job.is_some() {
                                            this.stop();
                                        } else {
                                            this.begin(true, true);
                                        }
                                        cx.notify();
                                    },
                                )),
                            )
                            .child(mono_text(
                                if meter_active {
                                    format!("{db:.0} dB")
                                } else {
                                    pick(lang, "Idle", "未采集").to_owned()
                                },
                                11.5,
                                if meter_active && db < -50. {
                                    AMBER
                                } else {
                                    ON_SURFACE_VARIANT
                                },
                            )),
                    )
                    .child(segmented_meter(level_frac, meter_active, 8.)),
            )
    }

    fn render_status_bar(&self, state: &Status, busy: bool, lang: Language) -> gpui::Div {
        let is_cable = self.output_is_cable();
        let db = 20. * state.level.max(1e-5).log10();
        let meter_active = state.recording || state.monitoring || (busy && !state.previewing);

        let right_tip = if self.outputs.is_empty() {
            pick(
                lang,
                "Install VB-CABLE or connect headphones, then refresh.",
                "请安装 VB-CABLE 或连接耳机后刷新设备。",
            )
        } else if meter_active && db < -50. {
            pick(
                lang,
                "Input below -50 dBFS; check mute switch and mic privacy.",
                "输入低于 -50 dBFS，请检查静音开关或麦克风权限。",
            )
        } else if is_cable {
            pick(
                lang,
                "Select CABLE Output as your mic in Discord, Zoom, Teams, or OBS.",
                "在会议或游戏语音中选择 CABLE Output 作为麦克风。",
            )
        } else {
            pick(
                lang,
                "Direct monitor active; wear headphones to avoid feedback.",
                "当前为直接监听，请佩戴耳机避免外放回声。",
            )
        };

        div()
            .px(px(4.))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(16.))
            .child(
                div()
                    .flex_1()
                    .min_w(px(0.))
                    .text_size(px(11.5))
                    .text_color(rgb(ON_SURFACE_VARIANT))
                    .truncate()
                    .child(state.message.clone()),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .text_size(px(11.5))
                    .text_color(rgb(if meter_active && db < -50. {
                        AMBER
                    } else {
                        OUTLINE
                    }))
                    .child(right_tip),
            )
    }
}

fn window_control_button(icon: &'static str, area: WindowControlArea, is_close: bool) -> gpui::Div {
    div()
        .w(px(30.))
        .h(px(28.))
        .rounded(px(6.))
        .window_control_area(area)
        .text_color(rgb(ON_SURFACE_VARIANT))
        .flex()
        .items_center()
        .justify_center()
        .hover(move |s| {
            if is_close {
                s.bg(rgb(ERROR)).text_color(rgb(ON_PRIMARY))
            } else {
                s.bg(rgb(SURFACE_HIGH)).text_color(rgb(ON_SURFACE))
            }
        })
        .child(glyph_inherit(icon, 10.))
}

fn telemetry_card(label: &'static str, value: String) -> gpui::Div {
    div()
        .flex_1()
        .min_w(px(0.))
        .rounded(px(12.))
        .bg(rgb(SURFACE_LOWEST))
        .border_1()
        .border_color(rgb(BORDER_SUBTLE))
        .shadow(shadow_control())
        .p(px(12.))
        .flex()
        .flex_col()
        .gap(px(4.))
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(gpui::FontWeight::MEDIUM)
                .text_color(rgb(ON_SURFACE_VARIANT))
                .child(label),
        )
        .child(
            div()
                .text_size(px(14.))
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(ON_SURFACE))
                .truncate()
                .child(value),
        )
}

fn lang_pill(id: &'static str, label: &'static str, selected: bool) -> gpui::Stateful<gpui::Div> {
    div()
        .id(id)
        .h_full()
        .px(px(10.))
        .rounded_full()
        .bg(rgb(if selected {
            SECONDARY_CONTAINER
        } else {
            SURFACE_LOWEST
        }))
        .text_color(rgb(if selected {
            ON_SECONDARY_CONTAINER
        } else {
            ON_SURFACE_VARIANT
        }))
        .text_size(px(11.5))
        .font_weight(if selected {
            gpui::FontWeight::SEMIBOLD
        } else {
            gpui::FontWeight::MEDIUM
        })
        .cursor_pointer()
        .hover(move |s| {
            s.text_color(rgb(if selected {
                ON_SECONDARY_CONTAINER
            } else {
                ON_SURFACE
            }))
        })
        .flex()
        .items_center()
        .justify_center()
        .child(label)
}
