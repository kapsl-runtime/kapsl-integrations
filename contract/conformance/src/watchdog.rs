//! A pack call that never returns fails the run instead of hanging it.

use std::sync::Mutex;
use std::time::{Duration, Instant};

static CURRENT: Mutex<Option<(String, Instant)>> = Mutex::new(None);

/// Start watching. A call armed for longer than `limit` ends the process
/// with exit status 3.
pub fn start(limit: Duration) {
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(250));
        let current = CURRENT.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some((label, since)) = current {
            if since.elapsed() > limit {
                println!(
                    "FAIL  watchdog  `{label}` did not return within {} s",
                    limit.as_secs()
                );
                std::process::exit(3);
            }
        }
    });
}

pub fn arm(label: &str) {
    *CURRENT.lock().unwrap_or_else(|p| p.into_inner()) = Some((label.to_string(), Instant::now()));
}

pub fn disarm() {
    *CURRENT.lock().unwrap_or_else(|p| p.into_inner()) = None;
}
