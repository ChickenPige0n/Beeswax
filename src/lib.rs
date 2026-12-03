pub mod audio;
pub mod cpu;
pub mod dsp;
pub mod i18n;
#[cfg(feature = "inference")]
pub mod model;
#[cfg(not(feature = "inference"))]
#[path = "model_disabled.rs"]
pub mod model;
pub mod runtime;

/// Which ONNX Runtime execution provider runs the separation model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    /// Portable CPU inference.
    #[default]
    Cpu,
    /// NVIDIA GPU inference through ONNX Runtime's CUDA provider.
    Cuda,
}

impl Backend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Cuda => "CUDA",
        }
    }
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Preferred separation model precision. Falls back to an installed model if the
/// requested precision file is not present on disk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// Choose `fp32` on CUDA when available, otherwise `int8`.
    #[default]
    Auto,
    /// Quantized int8 model (`chunk_int8.onnx`).
    Int8,
    /// Full-precision fp32 model (`chunk.onnx` / `chunk_fp32.onnx`).
    Fp32,
}

impl Precision {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Int8 => "int8",
            Self::Fp32 => "fp32",
        }
    }
}

impl std::fmt::Display for Precision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}
