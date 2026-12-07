pub const RATE: usize = 16_000;
pub const HOP: usize = 128;
pub const FFT: usize = 512;
pub const CHUNK: usize = 640;
const RESAMPLER_TAPS: usize = 64;
const RESAMPLER_PHASES: usize = 4096;

/// Streaming windowed-sinc resampling. Retains phase and filter history across callbacks.
pub enum Resampler {
    Passthrough,
    Sinc(SincResampler),
}

impl Resampler {
    pub fn new(input: u32, output: u32) -> Self {
        if input == output {
            Self::Passthrough
        } else {
            Self::Sinc(SincResampler::new(input, output))
        }
    }

    pub fn push_into(&mut self, input: &[f32], out: &mut Vec<f32>) {
        match self {
            Self::Passthrough => {
                out.clear();
                out.extend_from_slice(input);
            }
            Self::Sinc(sinc) => sinc.push_into(input, out),
        }
    }

    pub fn push(&mut self, input: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        self.push_into(input, &mut out);
        out
    }
}

/// Polyphase filter with a continuous phase across output clock adjustments.
pub struct SincResampler {
    samples: Vec<f32>,
    position: f64,
    base_step: f64,
    step: f64,
    coefficients: Vec<f32>,
}

impl SincResampler {
    pub fn new(input: u32, output: u32) -> Self {
        let cutoff = (output as f64 / input as f64).min(1.) * 0.94;
        let mut coefficients = Vec::with_capacity(RESAMPLER_PHASES * RESAMPLER_TAPS);
        for phase in 0..RESAMPLER_PHASES {
            let fraction = phase as f64 / RESAMPLER_PHASES as f64;
            let row_start = coefficients.len();
            let mut norm = 0.;
            for tap in 0..RESAMPLER_TAPS {
                let x = tap as f64 - 31. - fraction;
                let a = std::f64::consts::PI * x * cutoff;
                let sinc = if a.abs() < 1e-9 { 1. } else { a.sin() / a };
                let window = 0.5 + 0.5 * (std::f64::consts::PI * x / 32.).cos();
                let weight = sinc * window * cutoff;
                coefficients.push(weight as f32);
                norm += weight;
            }
            for weight in &mut coefficients[row_start..] {
                *weight /= norm as f32;
            }
        }
        Self {
            samples: vec![0.; 32],
            position: 32.,
            step: input as f64 / output as f64,
            base_step: input as f64 / output as f64,
            coefficients,
        }
    }
    pub fn set_rate_ratio(&mut self, ratio: f64) {
        self.step = self.base_step / ratio.clamp(0.9975, 1.0025);
    }

    pub fn push_into(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.clear();
        self.samples.extend_from_slice(input);
        let needed = (input.len() as f64 / self.step).ceil() as usize;
        if out.capacity() < needed {
            out.reserve(needed - out.len());
        }
        let samples = self.samples.as_slice();
        while self.position + 32. < samples.len() as f64 {
            let center = self.position.floor() as isize;
            let phase = ((self.position - center as f64) * RESAMPLER_PHASES as f64) as usize;
            let weights = &self.coefficients[phase * RESAMPLER_TAPS..(phase + 1) * RESAMPLER_TAPS];
            let start = (center - 31) as usize;
            let window = &samples[start..start + RESAMPLER_TAPS];
            let mut sums = [0f32; 8];
            for (s, w) in window
                .as_chunks::<8>()
                .0
                .iter()
                .zip(weights.as_chunks::<8>().0)
            {
                for lane in 0..8 {
                    sums[lane] += s[lane] * w[lane];
                }
            }
            out.push(sums.into_iter().sum());
            self.position += self.step;
        }
        let remove = (self.position.floor() as usize).saturating_sub(32);
        if remove > 0 {
            let remaining = self.samples.len() - remove;
            self.samples.copy_within(remove.., 0);
            self.samples.truncate(remaining);
            self.position -= remove as f64;
        }
    }
}

pub struct OverlapAdd {
    sum: [f32; FFT],
    weight: [f32; FFT],
    window: [f32; FFT],
}
impl Default for OverlapAdd {
    fn default() -> Self {
        Self::new()
    }
}
impl OverlapAdd {
    pub fn new() -> Self {
        let mut window = [0.; FFT];
        for (i, slot) in window.iter_mut().enumerate() {
            *slot = (0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / FFT as f32).cos()).powi(2);
        }
        Self {
            sum: [0.; FFT],
            weight: [0.; FFT],
            window,
        }
    }
    pub fn push(&mut self, frames: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        let mut skip = 0;
        self.push_into(frames, &mut skip, &mut out);
        out
    }
    pub fn push_into(&mut self, frames: &[f32], skip: &mut usize, out: &mut Vec<f32>) {
        let (frames, remainder) = frames.as_chunks::<FFT>();
        assert!(remainder.is_empty());
        out.reserve(frames.len() * HOP);
        for frame in frames {
            for ((sum, weight), (&sample, &win)) in self
                .sum
                .iter_mut()
                .zip(&mut self.weight)
                .zip(frame.iter().zip(&self.window))
            {
                *sum += sample;
                *weight += win;
            }
            let drop = (*skip).min(HOP);
            *skip -= drop;
            for i in drop..HOP {
                let w = self.weight[i];
                out.push(-0.5 * self.sum[i] / if w > 1e-11 { w } else { 1. });
            }
            self.sum.copy_within(HOP.., 0);
            self.weight.copy_within(HOP.., 0);
            self.sum[FFT - HOP..].fill(0.);
            self.weight[FFT - HOP..].fill(0.);
        }
    }
}

/// Second-order Butterworth high-pass. Removes the sub-80 Hz rumble that laptop and
/// headset microphones pick up, which otherwise eats headroom and distracts the model.
pub struct HighPass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl HighPass {
    pub fn new(rate: f32, cutoff: f32) -> Self {
        let w0 = std::f32::consts::TAU * cutoff / rate;
        let cos = w0.cos();
        let alpha = w0.sin() / (2. * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1. + alpha;
        Self {
            b0: (1. + cos) / 2. / a0,
            b1: -(1. + cos) / a0,
            b2: (1. + cos) / 2. / a0,
            a1: -2. * cos / a0,
            a2: (1. - alpha) / a0,
            x1: 0.,
            x2: 0.,
            y1: 0.,
            y2: 0.,
        }
    }

    pub fn process(&mut self, samples: &mut [f32]) {
        let (mut x1, mut x2, mut y1, mut y2) = (self.x1, self.x2, self.y1, self.y2);
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        for sample in samples.iter_mut() {
            let x = *sample;
            let y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;
            *sample = y;
        }
        (self.x1, self.x2, self.y1, self.y2) = (x1, x2, y1, y2);
    }
}

pub fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.;
    }
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

/// 40 ms blocks of silence the model still sees before inference is skipped. The
/// hangover lets the recurrent state and overlap-add history settle into silence,
/// so speech after a pause joins a stream that is already quiet, not a hard cut.
pub const GATE_HANGOVER_CHUNKS: usize = 5;
/// Silence longer than this (1 s) makes the carried recurrent state stale; the
/// first speech block clears only `h/c`, leaving the output cadence untouched.
pub const GATE_RESET_CHUNKS: usize = 25;
/// RMS below this is treated as true silence (-60 dBFS). Quiet room tone and
/// speech stay above it; digital silence and muted microphones fall below.
pub const GATE_SILENCE_RMS: f32 = 0.001;

/// What a filtering loop should do with one 40 ms block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateAction {
    /// Run the model normally.
    Run,
    /// Emit silence without running the model.
    Skip,
    /// Clear the model's recurrent state, then run the model on this block.
    ResumeState,
}

/// Decides when a 40 ms block can bypass the separation model. Disabled paths
/// always return `Run`, which keeps the benchmark A/B honest.
pub struct Gate {
    silent: usize,
    enabled: bool,
}

impl Gate {
    pub fn new(enabled: bool) -> Self {
        Self { silent: 0, enabled }
    }

    pub fn next(&mut self, samples: &[f32]) -> GateAction {
        if !self.enabled {
            return GateAction::Run;
        }
        if rms(samples) > GATE_SILENCE_RMS {
            let long_pause = self.silent > GATE_RESET_CHUNKS;
            self.silent = 0;
            if long_pause {
                GateAction::ResumeState
            } else {
                GateAction::Run
            }
        } else {
            self.silent = self.silent.saturating_add(1);
            if self.silent > GATE_HANGOVER_CHUNKS {
                GateAction::Skip
            } else {
                GateAction::Run
            }
        }
    }
}

pub fn enrollment(x: &[f32]) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(
        x.len() >= 3 * RATE,
        crate::i18n::tr(
            "Record at least three seconds of speech.",
            "请录制至少 3 秒的清晰语音。"
        )
    );
    anyhow::ensure!(
        x.iter().all(|v| v.is_finite()),
        crate::i18n::tr("Invalid microphone samples.", "麦克风采样数据无效。")
    );
    let size = 3 * RATE;
    let mut energy: f64 = x[..size].iter().map(|v| (*v as f64).powi(2)).sum();
    let mut best = (energy, 0);
    for i in size..x.len().min(30 * RATE) {
        energy += (x[i] as f64).powi(2) - (x[i - size] as f64).powi(2);
        if energy > best.0 {
            best = (energy, i + 1 - size);
        }
    }
    let sample = x[best.1..best.1 + size].to_vec();
    anyhow::ensure!(
        rms(&sample) > 0.003,
        crate::i18n::tr(
            "Recording is too quiet. Move closer and record again.",
            "录音音量过小，请靠近麦克风后重新录制。"
        )
    );
    anyhow::ensure!(
        sample.iter().filter(|v| v.abs() >= 0.99).count() < size / 100,
        crate::i18n::tr(
            "Recording is clipping. Lower the microphone level and record again.",
            "录音出现削波失真，请调低麦克风增益后重新录制。"
        )
    );
    Ok(sample)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    #[test]
    fn resampling_is_independent_of_callback_boundaries() {
        let input: Vec<_> = (0..48000).map(|i| (i as f32 * 0.07).sin()).collect();
        let whole = Resampler::new(48000, 16000).push(&input);
        let mut r = Resampler::new(48000, 16000);
        let split: Vec<_> = input.chunks(137).flat_map(|c| r.push(c)).collect();
        assert_eq!(whole.len(), split.len());
        assert!(whole.iter().zip(split).all(|(a, b)| (a - b).abs() < 1e-5));
        assert!((whole.len() as i32 - 16000).abs() < 32);
    }
    #[test]
    fn output_clock_adjustments_preserve_history_and_limit_rate() {
        for rate in [16000, 48000] {
            let mut resampler = SincResampler::new(16000, rate);
            let mut out = Vec::new();
            resampler.push_into(&[0.5; CHUNK], &mut out);
            for (ratio, expected) in [(1.05, 1.0025), (0.98, 0.9975), (1., 1.)] {
                resampler.set_rate_ratio(ratio);
                let mut count = 0;
                for _ in 0..25 {
                    resampler.push_into(&[0.5; CHUNK], &mut out);
                    assert!(out.iter().all(|v| (v - 0.5).abs() < 1e-5));
                    count += out.len();
                }
                assert!((count as f64 - f64::from(rate) * expected).abs() <= 1.);
            }
        }
    }

    #[test]
    fn identity_resampling_preserves_samples_without_delay() {
        let input: Vec<_> = (0..640).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut r = Resampler::new(16000, 16000);
        assert_eq!(r.push(&input), input);
    }
    #[test]
    fn upsampling_is_stable_across_callback_boundaries() {
        let input: Vec<_> = (0..16000).map(|i| (i as f32 * 0.07).sin()).collect();
        let whole = Resampler::new(16000, 48000).push(&input);
        let mut r = Resampler::new(16000, 48000);
        let split: Vec<_> = input.chunks(137).flat_map(|c| r.push(c)).collect();
        assert_eq!(whole.len(), split.len());
        let max_error = whole
            .iter()
            .zip(split)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        // Re-basing the stream phase can select an adjacent polyphase table row.
        assert!(max_error < 0.0001, "max error was {max_error}");
        assert!((whole.len() as i32 - 48000).abs() < 100);
    }
    #[test]
    fn resampling_rejects_out_of_band_audio() {
        let input: Vec<_> = (0..48000)
            .map(|i| (std::f32::consts::TAU * 12000. * i as f32 / 48000.).sin())
            .collect();
        let out = Resampler::new(48000, 16000).push(&input);
        assert!(rms(&out[100..]) < 0.01);
    }
    #[test]
    fn polyphase_resampling_matches_windowed_sinc_reference() {
        let input: Vec<_> = (0..4800)
            .map(|i| {
                let t = i as f32 / 48000.;
                0.2 * (std::f32::consts::TAU * 7300. * t).sin()
                    + 0.1 * (std::f32::consts::TAU * 900. * t).sin()
            })
            .collect();
        let actual = Resampler::new(48000, 16000).push(&input);
        let mut samples = VecDeque::from(vec![0.; 32]);
        samples.extend(input);
        let mut position: f64 = 32.;
        let mut expected = Vec::new();
        let cutoff = 16000. / 48000. * 0.94;
        while position + 32. < samples.len() as f64 {
            let center = position.floor() as isize;
            let mut sum = 0.;
            let mut norm = 0.;
            for i in center - 31..=center + 32 {
                let x = i as f64 - position;
                let a = std::f64::consts::PI * x * cutoff;
                let sinc = if a.abs() < 1e-9 { 1. } else { a.sin() / a };
                let window = 0.5 + 0.5 * (std::f64::consts::PI * x / 32.).cos();
                let weight = sinc * window * cutoff;
                sum += samples[i as usize] as f64 * weight;
                norm += weight;
            }
            expected.push((sum / norm) as f32);
            position += 3.;
        }
        assert_eq!(actual.len(), expected.len());
        let max_error = actual
            .iter()
            .zip(expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0., f32::max);
        assert!(max_error < 0.0001, "max error was {max_error}");
    }
    #[test]
    fn overlap_add_restores_windowed_signal_and_gain() {
        let mut ola = OverlapAdd::new();
        let frame: Vec<_> = ola.window.iter().map(|w| -2. * w).collect();
        for _ in 0..8 {
            let out = ola.push(&frame);
            assert!(out[1..].iter().all(|v| (v - 1.).abs() < 1e-5));
        }
    }
    #[test]
    fn high_pass_removes_rumble_and_keeps_speech() {
        let rate = 16000.;
        let mut rumble = vec![0.; 16000];
        let mut voice = vec![0.; 16000];
        for (i, (r, v)) in rumble.iter_mut().zip(voice.iter_mut()).enumerate() {
            let t = i as f32 / rate;
            *r = (std::f32::consts::TAU * 30. * t).sin();
            *v = (std::f32::consts::TAU * 1000. * t).sin();
        }
        let mut hp = HighPass::new(rate, 70.);
        hp.process(&mut rumble);
        let mut hp = HighPass::new(rate, 70.);
        hp.process(&mut voice);
        assert!(rms(&rumble[2000..]) < 0.2, "30 Hz should be attenuated");
        assert!(rms(&voice[2000..]) > 0.6, "1 kHz should pass");
    }

    #[test]
    fn enrollment_rejects_silence_and_clipping() {
        assert!(enrollment(&vec![0.; 48000]).is_err());
        assert!(enrollment(&vec![1.; 48000]).is_err());
        let mut x = vec![0.; 48000];
        x.extend(vec![0.1; 48000]);
        assert_eq!(enrollment(&x).unwrap(), vec![0.1; 48000]);
    }

    #[test]
    fn silence_gate_waits_for_hangover_and_resets_on_speech() {
        let loud = vec![0.05; CHUNK];
        let silent = vec![0.; CHUNK];
        let mut gate = Gate::new(true);
        assert_eq!(gate.next(&loud), GateAction::Run);
        for _ in 0..GATE_HANGOVER_CHUNKS {
            assert_eq!(gate.next(&silent), GateAction::Run, "the hangover runs");
        }
        assert_eq!(
            gate.next(&silent),
            GateAction::Skip,
            "after the hangover the block is skipped"
        );
        assert_eq!(
            gate.next(&loud),
            GateAction::Run,
            "speech immediately re-enables the model"
        );
        for _ in 0..GATE_HANGOVER_CHUNKS {
            assert_eq!(gate.next(&silent), GateAction::Run);
        }

        let mut long = Gate::new(true);
        for _ in 0..=GATE_RESET_CHUNKS {
            let _ = long.next(&silent);
        }
        assert_eq!(
            long.next(&loud),
            GateAction::ResumeState,
            "a long pause clears only the recurrent state on speech"
        );

        let mut disabled = Gate::new(false);
        for _ in 0..20 {
            assert_eq!(disabled.next(&silent), GateAction::Run);
        }
    }
}
