mod select;
mod settings;
mod studio;
pub mod theme;

use crate::{model_download, profile, updates};
use beeswax::{
    Backend, Precision,
    audio::{self, Device, Job, JobOptions, Status},
    i18n::{self, Language, pick},
    model,
};
use gpui::{
    Animation, AnimationExt as _, Context, FocusHandle, FontFallbacks, KeyDownEvent, MouseButton,
    Window, div, ease_out_quint, prelude::*, px, rgb,
};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use theme::{ON_SURFACE, SURFACE_LOWEST, waveform_peaks};

/// The streaming model keeps about three 128-sample hops of lookahead (384 / 16000).
pub(super) const MODEL_LOOKAHEAD_MS: f32 = 24.;
/// Average wait while a 40 ms block fills.
pub(super) const CHUNK_WAIT_MS: f32 = 20.;

pub(super) const SELECT_MIC: u8 = 0;
pub(super) const SELECT_OUTPUT: u8 = 1;
pub(super) const SELECT_SPEAKER: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Page {
    Studio,
    Settings,
}

pub struct Beeswax {
    pub(super) page: Page,
    pub(super) page_epoch: usize,
    pub(super) select_epoch: usize,
    pub(super) inputs: Vec<Device>,
    pub(super) outputs: Vec<Device>,
    pub(super) input: usize,
    pub(super) speakers: Vec<Device>,
    pub(super) speaker: usize,
    pub(super) output: usize,
    pub(super) open_select: Option<u8>,
    pub(super) select_focus: [FocusHandle; 3],
    pub(super) status: Arc<Mutex<Status>>,
    pub(super) job: Option<Job>,
    pub(super) cache: Arc<audio::ModelCache>,
    pub(super) voice: Option<Vec<f32>>,
    pub(super) waveform: Vec<f32>,
    pub(super) model_dir: PathBuf,
    pub(super) data_dir: PathBuf,
    pub(super) runtime_error: Option<String>,
    pub(super) backend: Backend,
    pub(super) precision: Precision,
    pub(super) buffer_ms: u32,
    pub(super) silence_gate: bool,
    pub(super) auto_start: bool,
    pub(super) lang: Language,
    pub(super) cuda: bool,
    pub(super) providers: String,
    pub(super) installed_bytes: u64,
    pub(super) model_setup: Arc<Mutex<model_download::State>>,
    pub(super) update_state: Arc<Mutex<updates::State>>,
}

impl Beeswax {
    pub fn new(
        model_dir: PathBuf,
        data_dir: PathBuf,
        runtime_error: Option<String>,
        update_repository: Option<String>,
        lang: Language,
        cx: &mut Context<Self>,
    ) -> Self {
        i18n::set_language(lang);
        let voice = profile::load(&data_dir);
        let message = Self::startup_message(lang, &data_dir, &voice);
        let cuda = runtime_error.is_none() && model::cuda_available();
        let providers = format_providers(runtime_error.is_none(), lang);
        let backend = match profile::load_backend(&data_dir) {
            Some(Backend::Cuda) if cuda => Backend::Cuda,
            _ => Backend::Cpu,
        };
        let has_fp32 = model_download::fp32_model_present(&model_dir);
        let precision = match profile::load_precision(&data_dir) {
            Some(Precision::Fp32) if has_fp32 => Precision::Fp32,
            Some(Precision::Int8) => Precision::Int8,
            _ if backend == Backend::Cuda && has_fp32 => Precision::Fp32,
            _ => Precision::Int8,
        };
        let buffer_ms = profile::load_buffer_ms(&data_dir);
        let silence_gate = profile::load_silence_gate(&data_dir);
        let auto_start = profile::load_auto_start(&data_dir);
        let installed_bytes = model_download::total_installed_bytes(&model_dir);
        let voice_opt = voice.ok();
        let waveform = voice_opt.as_deref().map(waveform_peaks).unwrap_or_default();
        let model_setup = Arc::new(Mutex::new(model_download::State::for_directory(&model_dir)));
        let update_state = Arc::new(Mutex::new(updates::State::default()));
        let mut app = Self {
            page: Page::Studio,
            page_epoch: 0,
            select_epoch: 0,
            inputs: vec![],
            outputs: vec![],
            input: 0,
            speakers: vec![],
            speaker: 0,
            output: 0,
            open_select: None,
            select_focus: std::array::from_fn(|_| cx.focus_handle()),
            status: Arc::new(Mutex::new(Status {
                message: runtime_error.clone().unwrap_or(message),
                ..Default::default()
            })),
            job: None,
            cache: Arc::new(audio::ModelCache::new()),
            voice: voice_opt,
            waveform,
            model_dir,
            data_dir,
            runtime_error,
            backend,
            precision,
            buffer_ms,
            silence_gate,
            auto_start,
            lang,
            cuda,
            providers,
            installed_bytes,
            model_setup,
            update_state,
        };
        app.refresh();
        model_download::start(app.model_dir.clone(), app.model_setup.clone());
        updates::start(update_repository, app.update_state.clone());

        if app.auto_start
            && app.runtime_error.is_none()
            && app.voice.is_some()
            && !app.inputs.is_empty()
            && !app.outputs.is_empty()
            && app.model_setup.lock().unwrap().ready
        {
            app.begin(false, false);
        }

        cx.spawn(async move |view, cx| {
            let mut last_snapshot = PollSnapshot::default();
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(60))
                    .await;
                if view
                    .update(cx, |this, cx| {
                        let mut changed = false;
                        if this.job.as_ref().is_some_and(Job::finished) {
                            this.job.take();
                            let sample = this.status.lock().unwrap().enrollment.take();
                            if let Some(sample) = sample {
                                if let Err(e) = profile::save(&this.data_dir, &sample) {
                                    this.status.lock().unwrap().message = match this.lang {
                                        Language::En => format!(
                                            "Enrolled for this session, but could not save: {e}"
                                        ),
                                        Language::ZhCn => {
                                            format!("本次会话声纹已录入，但保存失败：{e}")
                                        }
                                    };
                                }
                                this.waveform = waveform_peaks(&sample);
                                this.voice = Some(sample);
                            }
                            changed = true;
                        }
                        let current = PollSnapshot::capture(this);
                        if current.model_files() != last_snapshot.model_files() {
                            this.installed_bytes =
                                model_download::total_installed_bytes(&this.model_dir);
                        }
                        if changed || current != last_snapshot {
                            last_snapshot = current;
                            cx.notify();
                        }
                    })
                    .is_err()
                {
                    break;
                }
            }
        })
        .detach();
        app
    }

    fn startup_message(
        lang: Language,
        data_dir: &std::path::Path,
        voice: &anyhow::Result<Vec<f32>>,
    ) -> String {
        match voice {
            Ok(_) => pick(
                lang,
                "Voice profile loaded. Ready to filter.",
                "已加载声纹配置，随时可开始过滤。",
            )
            .to_owned(),
            Err(_) if !data_dir.join("voice.json").exists() => pick(
                lang,
                "Record a 6-second voice sample to get started.",
                "请先录制一段 6 秒的个人语音以开始使用。",
            )
            .to_owned(),
            Err(e) => match lang {
                Language::En => format!("Saved enrollment could not be loaded: {e}. Record again."),
                Language::ZhCn => format!("无法加载已保存的声纹：{e}。请重新录制。"),
            },
        }
    }

    pub(super) fn open_page(&mut self, page: Page) {
        if self.page != page {
            if page == Page::Settings {
                self.installed_bytes = model_download::total_installed_bytes(&self.model_dir);
            }
            self.page = page;
            self.page_epoch = self.page_epoch.wrapping_add(1);
        }
        self.open_select = None;
    }

    pub(super) fn open_select_menu(&mut self, kind: u8) {
        if self.open_select != Some(kind) {
            self.open_select = Some(kind);
            self.select_epoch = self.select_epoch.wrapping_add(1);
        }
    }

    pub(super) fn toggle_select_menu(&mut self, kind: u8) {
        if self.open_select == Some(kind) {
            self.open_select = None;
        } else {
            self.open_select = Some(kind);
            self.select_epoch = self.select_epoch.wrapping_add(1);
        }
    }

    pub(super) fn effective_precision_label(&self) -> &'static str {
        let has_fp32 = self.model_setup.lock().unwrap().fp32_ready;
        match self.precision {
            Precision::Fp32 if has_fp32 => "fp32",
            Precision::Int8 => "int8",
            _ if self.backend == Backend::Cuda && has_fp32 => "fp32",
            _ => "int8",
        }
    }

    pub(super) fn choose_language(&mut self, lang: Language) {
        if self.lang == lang {
            return;
        }
        self.lang = lang;
        i18n::set_language(lang);
        profile::save_language(&self.data_dir, lang);
        self.providers = format_providers(self.runtime_error.is_none(), lang);
        if self.job.is_none() && self.runtime_error.is_none() {
            let voice = profile::load(&self.data_dir);
            self.status.lock().unwrap().message =
                Self::startup_message(lang, &self.data_dir, &voice);
        }
        let mut update = self.update_state.lock().unwrap();
        if let Some((version, _)) = update.available.clone() {
            update.message = Some(match lang {
                Language::En => format!("Beeswax {version} is available"),
                Language::ZhCn => format!("发现新版本 Beeswax {version}"),
            });
        } else if update.message.is_some() {
            let ver = env!("CARGO_PKG_VERSION");
            update.message = Some(match lang {
                Language::En => format!("Beeswax {ver} is up to date"),
                Language::ZhCn => format!("当前已是最新版本 Beeswax {ver}"),
            });
        }
    }

    pub(super) fn refresh(&mut self) {
        if self.job.is_some() {
            return;
        }
        let old_input = self.inputs.get(self.input).map(|d| d.id.clone());
        let old_output = self.outputs.get(self.output).map(|d| d.id.clone());
        let old_speaker = self.speakers.get(self.speaker).map(|d| d.id.clone());
        match (audio::devices(true), audio::devices(false)) {
            (Ok(inputs), Ok(outputs)) => {
                self.inputs = inputs
                    .into_iter()
                    .filter(|d| !d.name.to_lowercase().contains("cable"))
                    .collect();
                self.speakers = outputs
                    .iter()
                    .filter(|d| !d.name.to_lowercase().contains("cable"))
                    .cloned()
                    .collect();
                self.speaker = self
                    .speakers
                    .iter()
                    .position(|d| Some(&d.id) == old_speaker.as_ref())
                    .unwrap_or_else(|| {
                        self.speakers.iter().position(|d| d.is_default).unwrap_or(0)
                    });
                self.outputs = outputs;
                self.input = self
                    .inputs
                    .iter()
                    .position(|d| Some(&d.id) == old_input.as_ref())
                    .unwrap_or_else(|| self.inputs.iter().position(|d| d.is_default).unwrap_or(0));
                self.output = self
                    .outputs
                    .iter()
                    .position(|d| Some(&d.id) == old_output.as_ref())
                    .or_else(|| {
                        self.outputs
                            .iter()
                            .position(|d| d.name.to_lowercase().contains("cable"))
                    })
                    .or_else(|| self.outputs.iter().position(|d| d.is_default))
                    .unwrap_or(0);
            }
            (Err(e), _) | (_, Err(e)) => {
                self.status.lock().unwrap().message = match self.lang {
                    Language::En => format!("Cannot enumerate audio devices: {e}"),
                    Language::ZhCn => format!("无法枚举音频设备：{e}"),
                }
            }
        }
    }

    pub(super) fn begin(&mut self, record: bool, monitor: bool) {
        if self.job.is_some() {
            return;
        }
        if !record && !self.model_setup.lock().unwrap().ready {
            self.status.lock().unwrap().message = pick(
                self.lang,
                "Required voice models are not ready yet.",
                "所需的语音模型尚未就绪。",
            )
            .into();
            return;
        }
        let Some(input) = self.inputs.get(self.input) else {
            self.status.lock().unwrap().message = pick(
                self.lang,
                "Connect a physical microphone, then refresh devices.",
                "请连接物理麦克风后刷新设备列表。",
            )
            .into();
            return;
        };
        if !record {
            if let Some(error) = &self.runtime_error {
                self.status.lock().unwrap().message = error.clone();
                return;
            }
            if self.voice.is_none() {
                self.status.lock().unwrap().message =
                    pick(self.lang, "Record your voice first.", "请先录制个人声纹。").into();
                return;
            }
            if self.outputs.is_empty() {
                self.status.lock().unwrap().message = pick(
                    self.lang,
                    "Connect headphones, speakers or VB-CABLE, then refresh devices.",
                    "请连接耳机、扬声器或安装 VB-CABLE 后刷新设备列表。",
                )
                .into();
                return;
            }
        }
        *self.status.lock().unwrap() = Status {
            active: true,
            recording: record && !monitor,
            monitoring: monitor,
            message: if monitor {
                pick(
                    self.lang,
                    "Opening microphone for level check…",
                    "正在打开麦克风进行音量测试…",
                )
            } else if record {
                pick(
                    self.lang,
                    "Opening microphone for enrollment…",
                    "正在打开麦克风准备录入声纹…",
                )
            } else {
                pick(
                    self.lang,
                    "Preparing voice separator…",
                    "正在准备人声分离引擎…",
                )
            }
            .into(),
            ..Default::default()
        };
        let options = JobOptions {
            precision: self.precision,
            silence_gate: self.silence_gate,
            reserve_ms: self.buffer_ms,
        };
        self.job = Some(Job::start_with_options(
            input.id.clone(),
            self.outputs.get(self.output).map(|d| d.id.clone()),
            self.model_dir.clone(),
            if record { None } else { self.voice.clone() },
            self.status.clone(),
            monitor,
            self.backend,
            options,
            self.cache.clone(),
        ));
        self.open_select = None;
    }

    pub(super) fn retry_model_download(&mut self) {
        model_download::start(self.model_dir.clone(), self.model_setup.clone());
    }

    pub(super) fn download_fp32_model(&mut self) {
        model_download::start_fp32(self.model_dir.clone(), self.model_setup.clone());
    }

    pub(super) fn remove_fp32_model(&mut self) {
        if self.job.is_some() {
            return;
        }
        if model_download::remove_fp32(&self.model_dir, &self.model_setup).is_ok() {
            if self.precision == Precision::Fp32 {
                self.precision = Precision::Int8;
                profile::save_precision(&self.data_dir, Precision::Int8);
            }
            self.cache.clear();
            self.installed_bytes = model_download::total_installed_bytes(&self.model_dir);
        }
    }

    pub(super) fn preview(&mut self) {
        if self.job.is_some() {
            return;
        }
        let Some(sample) = self.voice.clone() else {
            return;
        };
        let Some(device) = self.speakers.get(self.speaker) else {
            self.status.lock().unwrap().message = pick(
                self.lang,
                "Connect headphones or speakers, then refresh devices.",
                "请连接耳机或扬声器后刷新设备列表。",
            )
            .into();
            return;
        };
        *self.status.lock().unwrap() = Status {
            active: true,
            previewing: true,
            message: match self.lang {
                Language::En => format!("Playing enrollment clip on {}", device.name),
                Language::ZhCn => format!("正在通过 {} 试听声纹片段", device.name),
            },
            ..Default::default()
        };
        self.open_select = None;
        self.job = Some(Job::preview(device.id.clone(), sample, self.status.clone()));
    }

    pub(super) fn forget_voice(&mut self) {
        if self.job.is_some() {
            return;
        }
        match profile::forget(&self.data_dir) {
            Ok(()) => {
                self.voice = None;
                self.waveform.clear();
                self.cache.clear();
                self.status.lock().unwrap().message =
                    pick(self.lang, "Voice profile removed.", "已清除声纹配置。").into();
            }
            Err(e) => {
                self.status.lock().unwrap().message = match self.lang {
                    Language::En => format!("Could not delete profile: {e}"),
                    Language::ZhCn => format!("无法删除声纹配置：{e}"),
                };
            }
        }
    }

    pub(super) fn stop(&mut self) {
        if let Some(job) = &self.job {
            job.cancel();
            self.status.lock().unwrap().message = pick(self.lang, "Stopping…", "正在停止…").into();
        }
    }

    pub(super) fn output_is_cable(&self) -> bool {
        self.outputs
            .get(self.output)
            .is_some_and(|device| device.name.to_lowercase().contains("cable"))
    }

    pub(super) fn choose_backend(&mut self, backend: Backend) {
        if self.job.is_some() || (backend == Backend::Cuda && !self.cuda) {
            return;
        }
        self.backend = backend;
        profile::save_backend(&self.data_dir, backend);
        // Switching to CUDA automatically prefers fp32 if installed; CPU prefers int8.
        let has_fp32 = self.model_setup.lock().unwrap().fp32_ready;
        let recommended = if backend == Backend::Cuda && has_fp32 {
            Precision::Fp32
        } else {
            Precision::Int8
        };
        self.precision = recommended;
        profile::save_precision(&self.data_dir, recommended);
        self.cache.clear();
    }

    pub(super) fn choose_precision(&mut self, precision: Precision) {
        if self.job.is_some() {
            return;
        }
        if precision == Precision::Fp32 && !self.model_setup.lock().unwrap().fp32_ready {
            return;
        }
        self.precision = precision;
        profile::save_precision(&self.data_dir, precision);
        self.cache.clear();
    }

    pub(super) fn choose_buffer_ms(&mut self, buffer_ms: u32) {
        if self.job.is_some() {
            return;
        }
        self.buffer_ms = if buffer_ms <= 40 { 40 } else { 60 };
        profile::save_buffer_ms(&self.data_dir, self.buffer_ms);
    }

    pub(super) fn toggle_silence_gate(&mut self) {
        if self.job.is_some() {
            return;
        }
        self.silence_gate = !self.silence_gate;
        profile::save_silence_gate(&self.data_dir, self.silence_gate);
    }

    pub(super) fn toggle_auto_start(&mut self) {
        self.auto_start = !self.auto_start;
        profile::save_auto_start(&self.data_dir, self.auto_start);
    }

    pub(super) fn reset_preferences(&mut self) {
        if self.job.is_some() {
            return;
        }
        self.backend = Backend::Cpu;
        self.precision = Precision::Int8;
        self.buffer_ms = 60;
        self.silence_gate = true;
        self.auto_start = false;
        self.cache.clear();
        profile::reset_preferences(&self.data_dir, self.lang);
        self.status.lock().unwrap().message = pick(
            self.lang,
            "Settings restored to defaults.",
            "已恢复默认设置。",
        )
        .into();
    }

    pub(super) fn open_mic_privacy(&mut self) {
        if let Err(e) = std::process::Command::new("explorer.exe")
            .arg("ms-settings:privacy-microphone")
            .spawn()
        {
            self.status.lock().unwrap().message = match self.lang {
                Language::En => format!("Could not open microphone settings: {e}"),
                Language::ZhCn => format!("无法打开麦克风隐私设置：{e}"),
            };
        }
    }
}

impl Render for Beeswax {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let state = self.status.lock().unwrap().clone();
        let model_setup = self.model_setup.lock().unwrap().clone();
        let update_state = self.update_state.lock().unwrap().clone();
        let busy = self.job.is_some();
        let can_start = model_setup.ready && self.runtime_error.is_none();
        let filtering = busy && !state.recording && !state.monitoring && !state.previewing;
        let maximized = window.is_maximized();
        let page_epoch = self.page_epoch;

        let mut root = div()
            .id("app")
            .size_full()
            .bg(rgb(SURFACE_LOWEST))
            .text_color(rgb(ON_SURFACE))
            .font_family(if self.lang.is_zh() {
                "Microsoft YaHei UI"
            } else {
                "Inter"
            })
            .flex()
            .flex_col()
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                if event.keystroke.key == "escape" {
                    if this.open_select.take().is_some() {
                        cx.notify();
                    } else if this.page == Page::Settings {
                        this.open_page(Page::Studio);
                        cx.notify();
                    }
                }
            }));
        root.style().text.font_fallbacks = Some(FontFallbacks::from_fonts(vec![
            "Inter".to_owned(),
            "Segoe UI".to_owned(),
            "Microsoft YaHei UI".to_owned(),
            "Microsoft YaHei".to_owned(),
        ]));

        let body = match self.page {
            Page::Studio => {
                self.render_studio(&state, &model_setup, busy, can_start, filtering, cx)
            }
            Page::Settings => self.render_settings(&model_setup, &update_state, busy, cx),
        };
        let animated_body = div()
            .w_full()
            .flex()
            .flex_col()
            .items_center()
            .child(body)
            .with_animation(
                ("page-enter", page_epoch),
                Animation::new(Duration::from_millis(220)).with_easing(ease_out_quint()),
                |el, t| el.opacity(t).pt(px((1. - t) * 10.)),
            );

        root.child(self.render_header(&state, &update_state, busy, maximized, cx))
            .child(
                div()
                    .id("main-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .child(animated_body),
            )
            .when(self.open_select.is_some(), |element| {
                element.child(
                    div()
                        .id("select-scrim")
                        .absolute()
                        .inset_0()
                        .occlude()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                if this.open_select.take().is_some() {
                                    cx.notify();
                                }
                            }),
                        ),
                )
            })
    }
}

fn format_providers(runtime_ok: bool, lang: Language) -> String {
    if runtime_ok {
        let names = model::providers();
        if names.is_empty() {
            pick(lang, "none", "无").to_owned()
        } else {
            names.join(", ")
        }
    } else {
        pick(lang, "unavailable", "不可用").to_owned()
    }
}

#[derive(Default, PartialEq, Eq)]
struct PollSnapshot {
    active: bool,
    recording: bool,
    monitoring: bool,
    previewing: bool,
    gated: bool,
    level_q: i32,
    out_level_q: i32,
    progress_q: i32,
    inference_q: i32,
    buffer_q: i32,
    underruns: usize,
    dropped: usize,
    capture_rate: u32,
    message: String,
    note: String,
    model_ready: bool,
    model_active: bool,
    model_progress_q: i32,
    model_msg: Option<String>,
    model_err: Option<String>,
    fp32_ready: bool,
    fp32_active: bool,
    fp32_progress_q: i32,
    fp32_err: Option<String>,
    update_msg: Option<String>,
    update_ver: Option<String>,
}

impl PollSnapshot {
    fn model_files(&self) -> (bool, bool, bool, bool) {
        (
            self.model_ready,
            self.model_active,
            self.fp32_ready,
            self.fp32_active,
        )
    }

    fn capture(app: &Beeswax) -> Self {
        let s = app.status.lock().unwrap();
        let m = app.model_setup.lock().unwrap();
        let u = app.update_state.lock().unwrap();
        Self {
            active: s.active,
            recording: s.recording,
            monitoring: s.monitoring,
            previewing: s.previewing,
            gated: s.gated,
            level_q: (s.level * 500.) as i32,
            out_level_q: (s.output_level * 500.) as i32,
            progress_q: (s.progress * 200.) as i32,
            inference_q: (s.inference_ms * 10.) as i32,
            buffer_q: s.buffer_ms as i32,
            underruns: s.underruns,
            dropped: s.dropped,
            capture_rate: s.capture_rate,
            message: s.message.clone(),
            note: s.note.clone(),
            model_ready: m.ready,
            model_active: m.active,
            model_progress_q: (m.progress * 100.) as i32,
            model_msg: m.message.clone(),
            model_err: m.error.clone(),
            fp32_ready: m.fp32_ready,
            fp32_active: m.fp32_active,
            fp32_progress_q: (m.fp32_progress * 100.) as i32,
            fp32_err: m.fp32_error.clone(),
            update_msg: u.message.clone(),
            update_ver: u.available.as_ref().map(|(v, _)| v.clone()),
        }
    }
}
