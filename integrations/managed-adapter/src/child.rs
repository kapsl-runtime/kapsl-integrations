//! The server process an adapter runs (vLLM, SGLang).
//!
//! The server stays in the adapter's process group: the engine stops a broken
//! adapter by killing its group, and that has to reach the server and every
//! worker it started. Its output goes to a private log file and not to the
//! adapter's stderr, because it can contain model inputs (moved from the
//! engine's `child_output.rs`). `stop` ends the server and the processes it
//! started, found through Linux `/proc` while the server is still running.

use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kapsl_managed_abi::{ErrorCode, Failure};

use crate::failure;
use crate::openai::OpenAiServer;

/// How long the processes get after SIGKILL to disappear.
#[cfg(unix)]
const KILL_WAIT: Duration = Duration::from_secs(2);
#[cfg(unix)]
const POLL: Duration = Duration::from_millis(50);

pub struct ServerProcess {
    name: &'static str,
    log_path: PathBuf,
    child: Mutex<Option<Child>>,
}

impl ServerProcess {
    /// Spawns `command` with its output appended to `log_path` (created
    /// with mode 0600 on Unix). Stdin is closed.
    pub fn spawn(name: &'static str, command: &mut Command, log_path: &Path) -> io::Result<Self> {
        let mut options = OpenOptions::new();
        options.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let archive = Arc::new(Mutex::new(options.open(log_path)?));
        let mut child = command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdout = child.stdout.take().expect("stdout was piped");
        let stderr = child.stderr.take().expect("stderr was piped");
        for (stream, reader) in [
            ("stdout", Box::new(stdout) as Box<dyn Read + Send>),
            ("stderr", Box::new(stderr) as Box<dyn Read + Send>),
        ] {
            let archive = archive.clone();
            if let Err(error) = std::thread::Builder::new()
                .name(format!("{name}-{stream}"))
                .spawn(move || archive_output(reader, archive))
            {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        }
        Ok(Self {
            name,
            log_path: log_path.to_path_buf(),
            child: Mutex::new(Some(child)),
        })
    }

    pub fn log_path(&self) -> &Path {
        &self.log_path
    }

    pub fn id(&self) -> Option<u32> {
        self.lock().as_ref().map(Child::id)
    }

    /// The exit status once the server has exited.
    pub fn exited(&self) -> io::Result<Option<ExitStatus>> {
        match self.lock().as_mut() {
            Some(child) => child.try_wait(),
            None => Ok(None),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Child>> {
        self.child
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Stops the server and the processes it started: SIGTERM, `grace` to
    /// exit, then SIGKILL. Blocks; call it from a blocking task. Returns
    /// whether everything is gone. Idempotent.
    pub fn stop(&self, grace: Duration) -> bool {
        let Some(mut child) = self.lock().take() else {
            return true;
        };
        stop_tree(self.name, &mut child, grace)
    }

    /// Waits until `path` answers, the server exits or `timeout` passes.
    pub async fn wait_ready(
        &self,
        server: &OpenAiServer,
        path: &str,
        timeout: Duration,
    ) -> Result<(), Failure> {
        let started = Instant::now();
        loop {
            match self.exited() {
                Ok(Some(status)) => {
                    return Err(failure(
                        ErrorCode::BackendError,
                        format!(
                            "{} exited during startup ({status}); see {}",
                            self.name,
                            self.log_path.display()
                        ),
                    ))
                }
                Ok(None) if self.id().is_none() => {
                    return Err(failure(
                        ErrorCode::BackendError,
                        format!("{} was stopped during startup", self.name),
                    ))
                }
                Ok(None) => {}
                Err(error) => {
                    return Err(failure(
                        ErrorCode::BackendError,
                        format!("check {}: {error}", self.name),
                    ))
                }
            }
            if server.probe(path, Duration::from_secs(2)).await.is_ok() {
                return Ok(());
            }
            if started.elapsed() >= timeout {
                return Err(failure(
                    ErrorCode::BackendError,
                    format!(
                        "{} did not become ready within {} s; see {}",
                        self.name,
                        timeout.as_secs(),
                        self.log_path.display()
                    ),
                ));
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        self.stop(Duration::from_secs(5));
    }
}

fn archive_output(mut reader: impl Read, archive: Arc<Mutex<std::fs::File>>) {
    let mut buffer = [0_u8; 8192];
    let mut archive_failed = false;
    loop {
        let count = match reader.read(&mut buffer) {
            Ok(0) => return,
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        if !archive_failed {
            let mut file = archive
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Err(error) = file.write_all(&buffer[..count]) {
                archive_failed = true;
                eprintln!("managed adapter: cannot archive server output: {error}");
            }
        }
    }
}

#[cfg(unix)]
fn stop_tree(name: &str, child: &mut Child, grace: Duration) -> bool {
    let root = child.id() as i32;
    if child.try_wait().ok().flatten().is_some() {
        // The workers of an exited server are orphans now; nothing links
        // them to it any more.
        return true;
    }
    let tree = descendants(root);
    signal(root, libc::SIGTERM);
    let deadline = Instant::now() + grace;
    while Instant::now() < deadline && child.try_wait().ok().flatten().is_none() {
        std::thread::sleep(POLL);
    }
    for &pid in &tree {
        if alive(pid) {
            signal(pid, libc::SIGTERM);
        }
    }
    let deadline = Instant::now() + grace.min(Duration::from_secs(5));
    while Instant::now() < deadline && tree.iter().any(|&pid| alive(pid)) {
        std::thread::sleep(POLL);
    }
    signal(root, libc::SIGKILL);
    let _ = child.kill();
    let _ = child.wait();
    for &pid in &tree {
        if alive(pid) {
            signal(pid, libc::SIGKILL);
        }
    }
    let deadline = Instant::now() + KILL_WAIT;
    while Instant::now() < deadline {
        if !tree.iter().any(|&pid| alive(pid)) {
            return true;
        }
        std::thread::sleep(POLL);
    }
    eprintln!("managed adapter: processes started by {name} still exist after SIGKILL");
    false
}

#[cfg(not(unix))]
fn stop_tree(_name: &str, child: &mut Child, _grace: Duration) -> bool {
    if child.try_wait().ok().flatten().is_none() {
        let _ = child.kill();
    }
    child.wait().is_ok()
}

#[cfg(unix)]
fn signal(pid: i32, signal: i32) {
    // SAFETY: kill(2) on a positive pid has no memory effects.
    unsafe {
        let _ = libc::kill(pid, signal);
    }
}

/// Whether `pid` exists and is not a zombie.
#[cfg(unix)]
fn alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the process exists.
    if unsafe { libc::kill(pid, 0) } != 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        if let Some((state, _, _)) = parse_stat(&stat) {
            return !matches!(state, b'Z' | b'X' | b'x');
        }
    }
    true
}

/// Every process below `root`, from Linux `/proc`; empty elsewhere.
#[cfg(unix)]
fn descendants(root: i32) -> Vec<i32> {
    #[cfg(target_os = "linux")]
    {
        let mut parents = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/proc") {
            for entry in entries.flatten() {
                let Ok(pid) = entry.file_name().to_string_lossy().parse::<i32>() else {
                    continue;
                };
                if let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) {
                    if let Some((_, parent, _)) = parse_stat(&stat) {
                        parents.push((pid, parent));
                    }
                }
            }
        }
        let mut found = Vec::new();
        let mut frontier = vec![root];
        while let Some(parent) = frontier.pop() {
            for &(pid, ppid) in &parents {
                if ppid == parent && !found.contains(&pid) {
                    found.push(pid);
                    frontier.push(pid);
                }
            }
        }
        found
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = root;
        Vec::new()
    }
}

/// State, parent pid and process group from a Linux `/proc/<pid>/stat`.
/// The command field is parenthesized and may contain spaces or
/// parentheses, so the fields after it are found from the last `)`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn parse_stat(stat: &str) -> Option<(u8, i32, i32)> {
    let command_end = stat.rfind(')')?;
    let mut fields = stat.get(command_end + 1..)?.split_whitespace();
    let state = *fields.next()?.as_bytes().first()?;
    let parent = fields.next()?.parse().ok()?;
    let group = fields.next()?.parse().ok()?;
    Some((state, parent, group))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_stat_fields_follow_the_last_parenthesis() {
        let stat = "4242 (python3 (worker) x) S 4100 4000 4000 0 -1";
        assert_eq!(parse_stat(stat), Some((b'S', 4100, 4000)));
        assert_eq!(parse_stat("garbage"), None);
    }

    #[cfg(unix)]
    #[test]
    fn stop_ends_the_server_and_its_children() {
        let dir = std::env::temp_dir().join(format!("kapsl-child-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("server.log");
        // A parent that ignores SIGTERM and a child that keeps running.
        let mut command = Command::new("sh");
        command.args(["-c", "trap '' TERM; echo started; sleep 60 & wait"]);
        let process = ServerProcess::spawn("test-server", &mut command, &log).unwrap();
        let root = process.id().unwrap() as i32;
        let deadline = Instant::now() + Duration::from_secs(5);
        while descendants(root).is_empty() && Instant::now() < deadline {
            std::thread::sleep(POLL);
        }
        let tree = descendants(root);
        #[cfg(target_os = "linux")]
        assert!(!tree.is_empty(), "the sleep child is visible");
        assert!(process.stop(Duration::from_millis(200)));
        assert!(!alive(root));
        assert!(tree.iter().all(|&pid| !alive(pid)));
        assert!(
            process.stop(Duration::from_millis(200)),
            "stop is idempotent"
        );
        let deadline = Instant::now() + Duration::from_secs(2);
        while std::fs::read_to_string(&log).unwrap_or_default().is_empty()
            && Instant::now() < deadline
        {
            std::thread::sleep(POLL);
        }
        assert!(std::fs::read_to_string(&log).unwrap().contains("started"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
