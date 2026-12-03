use super::Beeswax;
use super::theme::{
    BORDER_SUBTLE, ButtonTone, ICON_CHECK_CIRCLE, ICON_CLOUD, ICON_DOWNLOAD, ICON_OPEN_NEW,
    ICON_RESET, ON_PRIMARY, ON_SECONDARY_CONTAINER, ON_SURFACE, ON_SURFACE_VARIANT,
    OUTLINE_VARIANT, PRIMARY, PRIMARY_CONTAINER, SECONDARY_CONTAINER, SURFACE_LOW, SURFACE_LOWEST,
    alert_banner, glyph, mono_text, pill_button, progress_track, shadow_control, shadow_pod,
    toggle_switch,
};
use crate::{model_download, updates};
use beeswax::{
    Backend, Precision,
    i18n::{Language, pick},
};
use gpui::{Context, div, prelude::*, px, rgb};

impl Beeswax {
    pub(super) fn render_settings(
        &self,
        model_setup: &model_download::State,
        update_state: &updates::State,
        busy: bool,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        div()
            .w_full()
            .max_w(px(920.))
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(16.))
            // Section 1: Voice Separation Model Library
            .child(self.render_models_card(model_setup, busy, cx))
            // Section 2: 2-Column Grid — Inference Backend & System Preferences
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_stretch()
                    .gap(px(20.))
                    .child(self.render_inference_card(model_setup, busy, cx))
                    .child(self.render_system_card(update_state, busy, cx)),
            )
    }

    fn render_models_card(
        &self,
        model_setup: &model_download::State,
        busy: bool,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let lang = self.lang;
        let used_mb = self.installed_bytes as f64 / 1_000_000.;
        let core_mb = model_download::core_expected_bytes() as f64 / 1_000_000.;
        let fp32_mb = model_download::FP32_MODEL_BYTES as f64 / 1_000_000.;
        let active_prec = self.effective_precision_label();
        let using_int8 = model_setup.ready && active_prec == "int8";
        let using_fp32 = model_setup.fp32_ready && active_prec == "fp32";

        let used_label = match lang {
            Language::En => format!("{used_mb:.1} MB used"),
            Language::ZhCn => format!("已占用 {used_mb:.1} MB"),
        };

        div()
            .w_full()
            .rounded(px(16.))
            .bg(rgb(SURFACE_LOW))
            .border_1()
            .border_color(rgb(BORDER_SUBTLE))
            .shadow(shadow_pod())
            .p(px(20.))
            .flex()
            .flex_col()
            .gap(px(14.))
            // Header
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .child(
                                div()
                                    .text_size(px(17.))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(ON_SURFACE))
                                    .child(pick(lang, "Voice Separation Models", "语音分离模型库")),
                            )
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(rgb(ON_SURFACE_VARIANT))
                                    .child(pick(
                                        lang,
                                        "Download local inference weights on demand; all models run offline.",
                                        "按需下载本地推理权重，所有模型均离线运行",
                                    )),
                            ),
                    )
                    .child(mono_text(used_label, 12.5, ON_SURFACE_VARIANT)),
            )
            // Model list
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    // Model 1: VoxLock Core (int8)
                    .child(
                        div()
                            .rounded(px(12.))
                            .bg(rgb(SURFACE_LOWEST))
                            .border_1()
                            .border_color(rgb(BORDER_SUBTLE))
                            .shadow(shadow_control())
                            .p(px(14.))
                            .flex()
                            .flex_col()
                            .gap(px(10.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(12.))
                                    .child(model_info(
                                        model_setup.ready,
                                        "VoxLock Core",
                                        "int8",
                                        format!("{core_mb:.1} MB"),
                                        pick(
                                            lang,
                                            "Low-latency real-time recommended",
                                            "低延迟实时推荐",
                                        ),
                                    ))
                                    .child(if model_setup.active {
                                        active_badge(
                                            pick(lang, "Downloading…", "下载中…"),
                                            SURFACE_LOW,
                                            ON_SURFACE_VARIANT,
                                        )
                                    } else if using_int8 {
                                        active_badge(
                                            pick(lang, "Active", "当前使用"),
                                            SECONDARY_CONTAINER,
                                            ON_SECONDARY_CONTAINER,
                                        )
                                    } else if model_setup.ready {
                                        pill_button(
                                            "use-int8",
                                            None,
                                            pick(lang, "Use Model", "切换使用"),
                                            ButtonTone::Secondary,
                                            !busy,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.choose_precision(Precision::Int8);
                                            cx.notify();
                                        }))
                                        .into_any_element()
                                    } else {
                                        pill_button(
                                            "download-core",
                                            Some(ICON_DOWNLOAD),
                                            pick(lang, "Download", "下载模型"),
                                            ButtonTone::Secondary,
                                            true,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.retry_model_download();
                                            cx.notify();
                                        }))
                                        .into_any_element()
                                    }),
                            )
                            .when(model_setup.active, |card| {
                                card.child(download_progress_row(model_setup.progress))
                            })
                            .when(model_setup.error.is_some(), |card| {
                                card.child(alert_banner(
                                    model_setup.error.clone().unwrap_or_default(),
                                    true,
                                ))
                            }),
                    )
                    // Model 2: VoxLock High-Fidelity (fp32)
                    .child(
                        div()
                            .rounded(px(12.))
                            .bg(rgb(SURFACE_LOWEST))
                            .border_1()
                            .border_color(rgb(BORDER_SUBTLE))
                            .shadow(shadow_control())
                            .p(px(14.))
                            .flex()
                            .flex_col()
                            .gap(px(10.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(12.))
                                    .child(model_info(
                                        model_setup.fp32_ready,
                                        "VoxLock High-Fidelity",
                                        "fp32",
                                        format!("{fp32_mb:.1} MB"),
                                        pick(
                                            lang,
                                            "Full-precision restoration, recommended for CUDA",
                                            "全精度人声还原，推荐配合 CUDA 使用",
                                        ),
                                    ))
                                    .child(if model_setup.fp32_active {
                                        active_badge(
                                            pick(lang, "Downloading…", "下载中…"),
                                            SURFACE_LOW,
                                            ON_SURFACE_VARIANT,
                                        )
                                    } else if using_fp32 {
                                        active_badge(
                                            pick(lang, "Active", "当前使用"),
                                            SECONDARY_CONTAINER,
                                            ON_SECONDARY_CONTAINER,
                                        )
                                    } else if model_setup.fp32_ready {
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(8.))
                                            .child(
                                                pill_button(
                                                    "use-fp32",
                                                    None,
                                                    pick(lang, "Use Model", "切换使用"),
                                                    ButtonTone::Secondary,
                                                    !busy,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.choose_precision(Precision::Fp32);
                                                    cx.notify();
                                                })),
                                            )
                                            .when(model_setup.ready, |row| {
                                                row.child(
                                                    pill_button(
                                                        "remove-fp32",
                                                        None,
                                                        pick(lang, "Remove", "移除"),
                                                        ButtonTone::DangerOutline,
                                                        !busy,
                                                    )
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.remove_fp32_model();
                                                        cx.notify();
                                                    })),
                                                )
                                            })
                                            .into_any_element()
                                    } else {
                                        pill_button(
                                            "download-fp32",
                                            Some(ICON_DOWNLOAD),
                                            pick(lang, "Download", "下载模型"),
                                            ButtonTone::Secondary,
                                            true,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.download_fp32_model();
                                            cx.notify();
                                        }))
                                        .into_any_element()
                                    }),
                            )
                            .when(model_setup.fp32_active, |card| {
                                card.child(download_progress_row(model_setup.fp32_progress))
                            })
                            .when(model_setup.fp32_error.is_some(), |card| {
                                card.child(alert_banner(
                                    model_setup.fp32_error.clone().unwrap_or_default(),
                                    true,
                                ))
                            }),
                    ),
            )
    }

    fn render_inference_card(
        &self,
        model_setup: &model_download::State,
        busy: bool,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let lang = self.lang;
        let cpu_selected = self.backend == Backend::Cpu;
        let cuda_selected = self.backend == Backend::Cuda;
        let cuda_enabled = self.cuda && !busy;
        let active_prec = self.effective_precision_label();
        let fp32_enabled = model_setup.fp32_ready && !busy;
        let int8_enabled = model_setup.ready && !busy;

        div()
            .flex_1()
            .min_w(px(0.))
            .rounded(px(16.))
            .bg(rgb(SURFACE_LOW))
            .border_1()
            .border_color(rgb(BORDER_SUBTLE))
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
                    .gap(px(14.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(17.))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(ON_SURFACE))
                                    .child(pick(lang, "Inference & Buffer", "推理后端与缓冲")),
                            )
                            .child(mono_text(self.providers.clone(), 11.5, ON_SURFACE_VARIANT)),
                    )
                    // Compute Backend segmented pill
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(ON_SURFACE_VARIANT))
                                    .child(pick(lang, "Compute Backend", "计算后端")),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .p(px(3.))
                                    .rounded_full()
                                    .bg(rgb(SURFACE_LOWEST))
                                    .border_1()
                                    .border_color(rgb(OUTLINE_VARIANT))
                                    .shadow(shadow_control())
                                    .flex()
                                    .items_center()
                                    .gap(px(3.))
                                    .child(
                                        segment_pill(
                                            "set-backend-cpu",
                                            "CPU",
                                            cpu_selected,
                                            !busy,
                                            true,
                                        )
                                        .on_click(
                                            cx.listener(|this, _, _, cx| {
                                                this.choose_backend(Backend::Cpu);
                                                cx.notify();
                                            }),
                                        ),
                                    )
                                    .child(
                                        segment_pill(
                                            "set-backend-cuda",
                                            if self.cuda {
                                                "CUDA (GPU)"
                                            } else {
                                                pick(lang, "CUDA (Unavailable)", "CUDA（不可用）")
                                            },
                                            cuda_selected,
                                            cuda_enabled,
                                            true,
                                        )
                                        .on_click(
                                            cx.listener(|this, _, _, cx| {
                                                this.choose_backend(Backend::Cuda);
                                                cx.notify();
                                            }),
                                        ),
                                    ),
                            ),
                    )
                    // 2-column sub-grid: Precision + Initial Buffer
                    .child(
                        div()
                            .flex()
                            .items_start()
                            .gap(px(12.))
                            // Precision
                            .child(
                                div()
                                    .flex_1()
                                    .min_w(px(0.))
                                    .flex()
                                    .flex_col()
                                    .gap(px(6.))
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(ON_SURFACE_VARIANT))
                                            .child(pick(lang, "Model Precision", "模型精度")),
                                    )
                                    .child(
                                        div()
                                            .w_full()
                                            .p(px(3.))
                                            .rounded_full()
                                            .bg(rgb(SURFACE_LOWEST))
                                            .border_1()
                                            .border_color(rgb(OUTLINE_VARIANT))
                                            .shadow(shadow_control())
                                            .flex()
                                            .items_center()
                                            .gap(px(2.))
                                            .child(
                                                segment_pill(
                                                    "set-prec-int8",
                                                    "int8",
                                                    active_prec == "int8",
                                                    int8_enabled,
                                                    false,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.choose_precision(Precision::Int8);
                                                    cx.notify();
                                                })),
                                            )
                                            .child(
                                                segment_pill(
                                                    "set-prec-fp32",
                                                    "fp32",
                                                    active_prec == "fp32",
                                                    fp32_enabled,
                                                    false,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.choose_precision(Precision::Fp32);
                                                    cx.notify();
                                                })),
                                            ),
                                    ),
                            )
                            // Initial Output Reserve
                            .child(
                                div()
                                    .flex_1()
                                    .min_w(px(0.))
                                    .flex()
                                    .flex_col()
                                    .gap(px(6.))
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(ON_SURFACE_VARIANT))
                                            .child(pick(lang, "Output Reserve", "初始缓冲")),
                                    )
                                    .child(
                                        div()
                                            .w_full()
                                            .p(px(3.))
                                            .rounded_full()
                                            .bg(rgb(SURFACE_LOWEST))
                                            .border_1()
                                            .border_color(rgb(OUTLINE_VARIANT))
                                            .shadow(shadow_control())
                                            .flex()
                                            .items_center()
                                            .gap(px(2.))
                                            .child(
                                                segment_pill(
                                                    "set-buf-40",
                                                    "40ms",
                                                    self.buffer_ms <= 40,
                                                    !busy,
                                                    false,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.choose_buffer_ms(40);
                                                    cx.notify();
                                                })),
                                            )
                                            .child(
                                                segment_pill(
                                                    "set-buf-60",
                                                    "60ms",
                                                    self.buffer_ms > 40,
                                                    !busy,
                                                    false,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.choose_buffer_ms(60);
                                                    cx.notify();
                                                })),
                                            ),
                                    ),
                            ),
                    ),
            )
            .child(
                div()
                    .text_size(px(11.5))
                    .text_color(rgb(ON_SURFACE_VARIANT))
                    .child(if self.cuda && !model_setup.fp32_ready {
                        pick(
                            lang,
                            "Download the fp32 model above so CUDA accelerates LSTM layers.",
                            "下载上方 fp32 模型后，CUDA GPU 即可加速全部 LSTM 层。",
                        )
                    } else if busy {
                        pick(
                            lang,
                            "Stop active filtering to change backend or model precision.",
                            "请先停止当前过滤以更改推理后端或模型精度。",
                        )
                    } else {
                        pick(
                            lang,
                            "40 ms minimizes delay; 60 ms adds headroom against underruns.",
                            "40 ms 延迟更低；60 ms 提供更稳健的抗欠载余量。",
                        )
                    }),
            )
    }

    fn render_system_card(
        &self,
        update_state: &updates::State,
        busy: bool,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let lang = self.lang;

        div()
            .flex_1()
            .min_w(px(0.))
            .rounded(px(16.))
            .bg(rgb(SURFACE_LOW))
            .border_1()
            .border_color(rgb(BORDER_SUBTLE))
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
                    .gap(px(14.))
                    // Header + Mic privacy external link
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .text_size(px(17.))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(ON_SURFACE))
                                    .child(pick(lang, "System & Privacy", "系统与隐私")),
                            )
                            .child(
                                div()
                                    .id("open-mic-privacy")
                                    .flex()
                                    .items_center()
                                    .gap(px(4.))
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(PRIMARY))
                                    .cursor_pointer()
                                    .hover(|s| s.text_color(rgb(PRIMARY_CONTAINER)))
                                    .child(pick(lang, "Mic Privacy", "麦克风权限"))
                                    .child(glyph(ICON_OPEN_NEW, 11., PRIMARY))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.open_mic_privacy();
                                        cx.notify();
                                    })),
                            ),
                    )
                    // Toggle switches with smooth spring motion
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(12.))
                            .child(preference_toggle_row(
                                "toggle-silence-gate",
                                pick(lang, "Silence Gate (Skip Quiet Blocks)", "静音门控省电"),
                                pick(
                                    lang,
                                    "Bypasses inference below -60 dBFS after 200 ms.",
                                    "低于 -60 dBFS 持续 200 ms 时自动跳过推理。",
                                ),
                                self.silence_gate,
                                !busy,
                                cx.listener(|this, _, _, cx| {
                                    this.toggle_silence_gate();
                                    cx.notify();
                                }),
                            ))
                            .child(preference_toggle_row(
                                "toggle-auto-start",
                                pick(lang, "Auto-start Filtering on Launch", "启动后自动开启过滤"),
                                pick(
                                    lang,
                                    "Starts isolating automatically when voice profile is ready.",
                                    "打开应用且声纹与模型就绪时自动开始实时过滤。",
                                ),
                                self.auto_start,
                                true,
                                cx.listener(|this, _, _, cx| {
                                    this.toggle_auto_start();
                                    cx.notify();
                                }),
                            )),
                    ),
            )
            // Bottom border footer: Reset defaults + local persistence / update indicator
            .child(
                div()
                    .pt(px(12.))
                    .border_t_1()
                    .border_color(rgb(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        pill_button(
                            "reset-defaults",
                            Some(ICON_RESET),
                            pick(lang, "Reset Defaults", "恢复默认"),
                            ButtonTone::DangerOutline,
                            !busy,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.reset_preferences();
                            cx.notify();
                        })),
                    )
                    .child(
                        if let Some((version, url)) = update_state.available.clone() {
                            div()
                                .id("settings-open-update")
                                .flex()
                                .items_center()
                                .gap(px(4.))
                                .text_size(px(12.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(PRIMARY))
                                .cursor_pointer()
                                .child(match lang {
                                    Language::En => format!("Update v{version}"),
                                    Language::ZhCn => format!("更新 v{version}"),
                                })
                                .child(glyph(ICON_OPEN_NEW, 11., PRIMARY))
                                .on_click(cx.listener(move |_, _, _, cx| {
                                    updates::open_release(&url);
                                    cx.notify();
                                }))
                                .into_any_element()
                        } else {
                            div()
                                .text_size(px(11.5))
                                .text_color(rgb(ON_SURFACE_VARIANT))
                                .child(pick(lang, "Saved locally", "自动保存至本地"))
                                .into_any_element()
                        },
                    ),
            )
    }
}

fn model_info(
    installed: bool,
    name: &'static str,
    tag: &'static str,
    size_label: String,
    detail: &'static str,
) -> gpui::Div {
    div()
        .flex()
        .items_center()
        .gap(px(12.))
        .min_w(px(0.))
        .child(
            div()
                .size(px(36.))
                .rounded_full()
                .flex_shrink_0()
                .bg(rgb(if installed {
                    SECONDARY_CONTAINER
                } else {
                    SURFACE_LOW
                }))
                .border_1()
                .border_color(rgb(if installed {
                    SECONDARY_CONTAINER
                } else {
                    BORDER_SUBTLE
                }))
                .flex()
                .items_center()
                .justify_center()
                .child(glyph(
                    if installed {
                        ICON_CHECK_CIRCLE
                    } else {
                        ICON_CLOUD
                    },
                    16.,
                    PRIMARY,
                )),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(3.))
                .min_w(px(0.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .child(
                            div()
                                .text_size(px(13.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(ON_SURFACE))
                                .child(name),
                        )
                        .child(
                            div()
                                .px(px(8.))
                                .py(px(1.))
                                .rounded_full()
                                .bg(rgb(SURFACE_LOW))
                                .border_1()
                                .border_color(rgb(BORDER_SUBTLE))
                                .child(mono_text(tag, 11., ON_SURFACE_VARIANT)),
                        )
                        .child(mono_text(size_label, 11.5, ON_SURFACE_VARIANT)),
                )
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(rgb(ON_SURFACE_VARIANT))
                        .truncate()
                        .child(detail),
                ),
        )
}

fn active_badge(text: &'static str, bg: u32, fg: u32) -> gpui::AnyElement {
    div()
        .h(px(28.))
        .px(px(12.))
        .rounded_full()
        .bg(rgb(bg))
        .text_color(rgb(fg))
        .text_size(px(12.))
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .flex()
        .items_center()
        .justify_center()
        .child(text)
        .into_any_element()
}

fn download_progress_row(progress: f32) -> gpui::Div {
    div()
        .flex()
        .items_center()
        .gap(px(12.))
        .child(div().flex_1().child(progress_track(progress)))
        .child(mono_text(
            format!("{:.0}%", (progress * 100.).clamp(0., 100.)),
            12.,
            ON_SURFACE_VARIANT,
        ))
}

fn segment_pill(
    id: &'static str,
    label: &'static str,
    selected: bool,
    enabled: bool,
    primary_style: bool,
) -> gpui::Stateful<gpui::Div> {
    let (bg, fg) = if selected && primary_style {
        (PRIMARY_CONTAINER, ON_PRIMARY)
    } else if selected {
        (SECONDARY_CONTAINER, ON_SECONDARY_CONTAINER)
    } else {
        (SURFACE_LOWEST, ON_SURFACE_VARIANT)
    };
    div()
        .id(id)
        .flex_1()
        .h(px(28.))
        .px(px(10.))
        .rounded_full()
        .bg(rgb(bg))
        .text_color(rgb(fg))
        .text_size(px(12.))
        .font_weight(if selected {
            gpui::FontWeight::SEMIBOLD
        } else {
            gpui::FontWeight::MEDIUM
        })
        .opacity(if enabled || selected { 1. } else { 0.45 })
        .flex()
        .items_center()
        .justify_center()
        .when(selected && primary_style, |el| el.shadow(shadow_control()))
        .when(enabled, |el| {
            el.cursor_pointer().hover(move |s| {
                if selected {
                    s
                } else {
                    s.text_color(rgb(ON_SURFACE))
                }
            })
        })
        .child(label)
}

fn preference_toggle_row(
    id: &'static str,
    title: &'static str,
    subtitle: &'static str,
    checked: bool,
    enabled: bool,
    on_click: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> gpui::Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.))
        .child(
            div()
                .flex_1()
                .min_w(px(0.))
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(
                    div()
                        .text_size(px(12.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(ON_SURFACE))
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(11.5))
                        .text_color(rgb(ON_SURFACE_VARIANT))
                        .child(subtitle),
                ),
        )
        .child(toggle_switch(id, checked, enabled, on_click))
}
