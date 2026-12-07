use windows_sys::{
    Win32::{Foundation::HANDLE, System::Threading::*},
    core::w,
};

pub(super) struct AudioPriority(HANDLE);

impl AudioPriority {
    pub(super) fn enter() -> Self {
        // All calls apply to this worker. A null registration handle leaves it
        // at ordinary Windows thread priority scheduling.
        unsafe {
            let thread = GetCurrentThread();
            let power = THREAD_POWER_THROTTLING_STATE {
                Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
                ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                StateMask: 0,
            };
            SetThreadInformation(
                thread,
                ThreadPowerThrottling,
                (&raw const power).cast(),
                size_of_val(&power) as u32,
            );
            let mut index = 0;
            let handle = AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut index);
            if handle.is_null() {
                SetThreadPriority(thread, THREAD_PRIORITY_HIGHEST);
            }
            Self(handle)
        }
    }
}

impl Drop for AudioPriority {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // The worker releases its own successful MMCSS registration.
            unsafe {
                AvRevertMmThreadCharacteristics(self.0);
            }
        }
    }
}
