//! Explicit enrollment/UI development build; never substitutes unfiltered audio.
pub fn cuda_available() -> bool {
    false
}
pub fn providers() -> Vec<&'static str> {
    Vec::new()
}
pub fn installed_models(_: &std::path::Path) -> Vec<&'static str> {
    Vec::new()
}
pub fn preload_cuda_dylibs(_: &[std::path::PathBuf]) -> Vec<String> {
    Vec::new()
}
pub struct Extractor;
impl Extractor {
    pub fn new(
        folder: &std::path::Path,
        sample: &[f32],
        backend: crate::Backend,
    ) -> anyhow::Result<Self> {
        Self::new_with_precision(folder, sample, backend, crate::Precision::Auto)
    }
    pub fn new_with_precision(
        _: &std::path::Path,
        _: &[f32],
        _: crate::Backend,
        _: crate::Precision,
    ) -> anyhow::Result<Self> {
        anyhow::bail!(
            "{}",
            crate::i18n::tr(
                "Inference is not included in this development build. Build with default features.",
                "当前开发构建未包含推理功能，请使用默认特性构建。"
            )
        )
    }
    pub fn reset_state(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
    pub fn reset(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
    pub fn warmup(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
    pub fn engine(&self) -> crate::Backend {
        crate::Backend::Cpu
    }
    pub fn note(&self) -> Option<&str> {
        None
    }
    pub fn model_label(&self) -> &'static str {
        "none"
    }
    pub fn push(&mut self, _: &[f32]) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!(
            "{}",
            crate::i18n::tr("Inference unavailable", "推理功能不可用")
        )
    }
    pub fn push_into(&mut self, _: &[f32], _: &mut Vec<f32>) -> anyhow::Result<()> {
        anyhow::bail!(
            "{}",
            crate::i18n::tr("Inference unavailable", "推理功能不可用")
        )
    }
}
