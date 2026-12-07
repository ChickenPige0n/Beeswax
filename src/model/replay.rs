//! Persistent device buffers and synchronous transfers for CUDA Graph replay.
use super::{BLOCK_FRAMES, BLOCK_WAV_LEN, FFT};
use anyhow::{Result, ensure};
use libloading::Library;
use ort::{memory::Allocator, value::Tensor};
use std::ffi::c_void;

type Memcpy = unsafe extern "system" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type Synchronize = unsafe extern "system" fn(*mut c_void) -> i32;

pub(super) struct Replay {
    pub wav: Tensor<f32>,
    frames: [f32; BLOCK_FRAMES * FFT],
    copy: Memcpy,
    synchronize: Synchronize,
    _library: Library,
}

impl Replay {
    pub fn new(allocator: &Allocator) -> Result<Self> {
        #[cfg(windows)]
        let library: Library =
            libloading::os::windows::Library::open_already_loaded("cudart64_12.dll")?.into();
        #[cfg(not(windows))]
        let library = unsafe { Library::new("libcudart.so.12")? };
        // CUDA Runtime API signatures. The library stays loaded for both calls.
        let (copy, synchronize) = unsafe {
            (
                *library.get::<Memcpy>(b"cudaMemcpy\0")?,
                *library.get::<Synchronize>(b"cudaStreamSynchronize\0")?,
            )
        };
        Ok(Self {
            wav: Tensor::new(allocator, [1usize, BLOCK_WAV_LEN])?,
            frames: [0.; BLOCK_FRAMES * FFT],
            copy,
            synchronize,
            _library: library,
        })
    }

    pub fn upload(&mut self, samples: &[f32]) -> Result<()> {
        debug_assert_eq!(samples.len(), BLOCK_WAV_LEN);
        // The device tensor and source both hold one padded block. Pageable
        // host input can be staged, so wait before ORT uses its own stream.
        let result = unsafe {
            (self.copy)(
                self.wav.data_ptr_mut(),
                samples.as_ptr().cast(),
                size_of_val(samples),
                1,
            )
        };
        ensure!(result == 0, "CUDA audio upload failed ({result})");
        let result = unsafe { (self.synchronize)(std::ptr::null_mut()) };
        ensure!(
            result == 0,
            "CUDA audio upload synchronization failed ({result})"
        );
        Ok(())
    }

    pub fn download(&mut self, frames: &Tensor<f32>) -> Result<&[f32]> {
        // ORT writes the preallocated [1, BLOCK_FRAMES, FFT] tensor and
        // synchronizes inference before returning. Device-to-host copies block.
        let result = unsafe {
            (self.copy)(
                self.frames.as_mut_ptr().cast(),
                frames.data_ptr(),
                size_of_val(&self.frames),
                2,
            )
        };
        ensure!(result == 0, "CUDA audio download failed ({result})");
        Ok(&self.frames)
    }
}
