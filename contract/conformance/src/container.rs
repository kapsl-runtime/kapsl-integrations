//! A managed pack in a container: the pack's entrypoint inside the image that
//! its manifest pins, under the rules the engine starts it with (CONTRACT.md,
//! "Running in a container").

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::case::{Case, Device};
use crate::manifest::ContainerImage;
use crate::watchdog;

/// How long the adapter gets to exit after the stop signal, as in the engine.
const STOP_GRACE: Duration = Duration::from_secs(5);
/// How long a container that ended gets to disappear from Docker's list.
const GONE_WAIT: Duration = Duration::from_secs(10);

/// Runs `docker` to its end and returns what it printed.
fn docker(arguments: &[String]) -> Result<String, String> {
    let action = format!("docker {}", arguments[0]);
    watchdog::arm(&action);
    let output = Command::new("docker")
        .args(arguments)
        .stdin(Stdio::null())
        .output();
    watchdog::disarm();
    let output = output.map_err(|error| format!("cannot run `{action}`: {error}"))?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    } else {
        Err(format!(
            "`{action}` failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ))
    }
}

fn words<const N: usize>(words: [&str; N]) -> Vec<String> {
    words.map(str::to_string).to_vec()
}

/// The user and group the container runs as: the kit's own.
#[cfg(target_os = "linux")]
fn user() -> Result<String, String> {
    // SAFETY: both only read this process's credentials.
    let (user, group) = unsafe { (libc::geteuid(), libc::getegid()) };
    Ok(format!("{user}:{group}"))
}

#[cfg(not(target_os = "linux"))]
fn user() -> Result<String, String> {
    Err("a container pack runs on Linux only".into())
}

/// The value of `--mount` for a path that is the same in the container.
fn mount(path: &Path, read_only: bool) -> Result<String, String> {
    let path = path
        .to_str()
        .filter(|path| !path.contains([',', '"', '\n']))
        .ok_or_else(|| format!("{} cannot be mounted: rename it", path.display()))?;
    let access = if read_only { ",readonly" } else { "" };
    Ok(format!("type=bind,source={path},target={path}{access}"))
}

/// The GPUs of a case.
#[derive(Debug, PartialEq)]
struct Gpus {
    /// In the order of the case's devices, which is how the adapter numbers
    /// them from 0.
    uuids: Vec<String>,
    /// For each GPU its position in the order of the PCI bus.
    bus_positions: Vec<usize>,
}

impl Gpus {
    /// `None` for a case without a GPU. `listing` is what `nvidia-smi` says:
    /// one `index, uuid` per line, numbered in the order of the PCI bus.
    fn find(
        devices: &[Device],
        listing: impl FnOnce() -> Result<String, String>,
    ) -> Result<Option<Self>, String> {
        if devices.iter().all(|device| device.kind == "cpu") {
            return Ok(None);
        }
        if let Some(other) = devices
            .iter()
            .find(|device| !matches!(device.kind.as_str(), "cuda" | "tensorrt"))
        {
            return Err(format!(
                "a container gets NVIDIA GPUs only, not a `{}` device next to them",
                other.kind
            ));
        }
        let listing = listing()?;
        let uuids = devices
            .iter()
            .map(|device| {
                listing
                    .lines()
                    .filter_map(|line| line.split_once(','))
                    .find(|(index, _)| index.trim() == device.device_id.to_string())
                    .map(|(_, uuid)| uuid.trim().to_string())
                    .ok_or_else(|| format!("nvidia-smi lists no GPU {}", device.device_id))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bus_positions = devices
            .iter()
            .map(|device| {
                devices
                    .iter()
                    .filter(|other| other.device_id < device.device_id)
                    .count()
            })
            .collect();
        Ok(Some(Self {
            uuids,
            bus_positions,
        }))
    }

    fn arguments(&self) -> Vec<String> {
        let visible: Vec<String> = self.bus_positions.iter().map(usize::to_string).collect();
        words([
            "--gpus",
            // Docker reads the value as CSV, so the list is one quoted field.
            &format!("\"device={}\"", self.uuids.join(",")),
            "--env",
            "CUDA_DEVICE_ORDER=PCI_BUS_ID",
            "--env",
            &format!("CUDA_VISIBLE_DEVICES={}", visible.join(",")),
        ])
    }
}

fn nvidia_smi() -> Result<String, String> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=index,uuid", "--format=csv,noheader"])
        .output()
        .map_err(|error| format!("cannot run nvidia-smi: {error}"))?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        Err("nvidia-smi failed".into())
    }
}

/// The folders of the case's models: a model that is a folder, or the folder
/// its file is in.
fn model_folders(case: &Case) -> Vec<PathBuf> {
    let mut folders = Vec::new();
    for model in [Some(&case.model), case.invalid_model.as_ref()]
        .into_iter()
        .flatten()
    {
        let folder = if model.is_dir() {
            model.as_path()
        } else {
            model.parent().unwrap_or(model)
        };
        if !folders.iter().any(|known| known == folder) {
            folders.push(folder.to_path_buf());
        }
    }
    folders
}

/// Creates the containers of one pack.
pub struct Launcher {
    container: ContainerImage,
    pack_root: PathBuf,
    program: PathBuf,
    models: Vec<PathBuf>,
    gpus: Option<Gpus>,
    user: String,
}

impl Launcher {
    /// `root` and `program` are absolute paths.
    pub fn new(
        container: &ContainerImage,
        root: &Path,
        program: &Path,
        case: &Case,
    ) -> Result<Self, String> {
        Ok(Self {
            user: user()?,
            container: container.clone(),
            pack_root: root.to_path_buf(),
            program: program.to_path_buf(),
            models: model_folders(case),
            gpus: Gpus::find(&case.devices, nvidia_smi)?,
        })
    }

    /// Whether the adapter numbers its devices from 0.
    pub fn renumbers_devices(&self) -> bool {
        self.gpus.is_some()
    }

    /// The image is pinned by digest, and Docker has it. The engine pulls it
    /// when it installs the pack and never when it starts one.
    pub fn check_image(&self) -> Result<String, String> {
        let image = &self.container.image;
        let pinned = image.split_once("@sha256:").is_some_and(|(name, digest)| {
            !name.is_empty()
                && digest.len() == 64
                && digest.bytes().all(|byte| byte.is_ascii_hexdigit())
        });
        if !pinned {
            return Err(format!("{image} is not pinned by a sha256 digest"));
        }
        docker(&words(["image", "inspect", "--format", "{{.Id}}", image]))
            .map(|_| image.clone())
            .map_err(|error| format!("{error}; pull it before the run: docker pull {image}"))
    }

    /// The arguments of `docker create`, the same as the engine's but for
    /// `--rm`: a kit that is killed must not leave a container behind.
    fn create_arguments(
        &self,
        name: &str,
        work: &Path,
        protocol: &str,
    ) -> Result<Vec<String>, String> {
        let text = |path: &Path| {
            path.to_str()
                .map(str::to_string)
                .ok_or_else(|| format!("{} is not UTF-8", path.display()))
        };
        let work_text = text(work)?;
        let mut arguments = words([
            "create",
            "--interactive",
            "--rm",
            "--name",
            name,
            "--pull",
            "never",
            "--log-driver",
            "none",
            "--init",
            "--no-healthcheck",
            "--network",
            "none",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            &self.user,
            "--workdir",
            &work_text,
            "--entrypoint",
            &text(&self.program)?,
            "--label",
            "ai.kapsl.conformance=1",
        ]);
        for folder in self.models.iter().chain([&self.pack_root]) {
            arguments.extend(["--mount".into(), mount(folder, true)?]);
        }
        arguments.extend(["--mount".into(), mount(work, false)?]);
        if let Some(bytes) = self.container.shm_bytes {
            arguments.extend(["--shm-size".into(), bytes.to_string()]);
        }
        arguments.extend(["--env".into(), format!("HOME={work_text}")]);
        match &self.gpus {
            Some(gpus) => arguments.extend(gpus.arguments()),
            // An image may ask for every GPU by itself.
            None => arguments.extend(words(["--env", "NVIDIA_VISIBLE_DEVICES=void"])),
        }
        arguments.extend([self.container.image.clone(), protocol.to_string()]);
        Ok(arguments)
    }

    /// Create a container that runs the entrypoint with `protocol` as its
    /// argument, and the command that starts it and connects to it.
    pub fn create(&self, protocol: &str) -> Result<(Container, Command), String> {
        static CREATED: AtomicU64 = AtomicU64::new(0);
        let name = format!(
            "kapsl-conformance-{}-{}",
            std::process::id(),
            CREATED.fetch_add(1, Ordering::Relaxed)
        );
        let work = std::env::temp_dir().join(&name);
        std::fs::create_dir(&work)
            .map_err(|error| format!("cannot create {}: {error}", work.display()))?;
        // From here on `container` removes the folder and the container.
        let mut container = Container {
            id: name.clone(),
            work,
            gone: false,
        };
        let arguments = self.create_arguments(&name, &container.work, protocol)?;
        container.id = docker(&arguments)?
            .lines()
            .last()
            .unwrap_or_default()
            .to_string();
        let mut start = Command::new("docker");
        start.args(["start", "--attach", "--interactive", &container.id]);
        Ok((container, start))
    }
}

/// A container of the kit. Dropping it removes it.
pub struct Container {
    /// Docker's id, or the name while there is none.
    id: String,
    /// The adapter's working directory, the only place it can write.
    work: PathBuf,
    gone: bool,
}

impl Container {
    /// Wait until Docker no longer lists the container. Only that proves that
    /// none of its processes is left.
    pub fn wait_gone(&mut self) -> Result<(), String> {
        let deadline = Instant::now() + GONE_WAIT;
        loop {
            // An empty list is an answer. `docker inspect` fails alike for a
            // container that is gone and for a Docker that does not answer.
            let listed = docker(&words([
                "ps",
                "--all",
                "--no-trunc",
                "--quiet",
                "--filter",
                &format!("id={}", self.id),
            ]))?;
            if listed.is_empty() {
                self.gone = true;
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "Docker still lists container {} after {} s",
                    self.id,
                    GONE_WAIT.as_secs()
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// Stop the container as the engine does: the stop signal, a kill after
    /// the grace time, and the proof that it is gone.
    pub fn stop(&mut self) -> Result<(), String> {
        let grace = STOP_GRACE.as_secs().to_string();
        let stopped = docker(&words(["stop", "-t", &grace, &self.id]));
        self.remove();
        // A stop that failed does not matter for a container that is gone.
        self.wait_gone().map_err(|error| {
            stopped
                .err()
                .map_or(error.clone(), |stop| format!("{error}; {stop}"))
        })
    }

    fn remove(&self) {
        // Docker may be removing it already, or have done so.
        let _ = docker(&words(["rm", "--force", "--volumes", &self.id]));
    }
}

impl Drop for Container {
    fn drop(&mut self) {
        if !self.gone {
            self.remove();
        }
        let _ = std::fs::remove_dir_all(&self.work);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(kind: &str, device_id: u32) -> Device {
        Device {
            kind: kind.into(),
            device_id,
        }
    }

    fn launcher(gpus: Option<Gpus>) -> Launcher {
        Launcher {
            container: ContainerImage {
                image: "example/server@sha256:00".into(),
                shm_bytes: Some(1024),
            },
            pack_root: "/packs/fake".into(),
            program: "/packs/fake/bin/adapter".into(),
            models: vec!["/models/a".into(), "/models/b".into()],
            gpus,
            user: "1000:1001".into(),
        }
    }

    fn values<'a>(arguments: &'a [String], option: &str) -> Vec<&'a str> {
        arguments
            .windows(2)
            .filter(|pair| pair[0] == option)
            .map(|pair| pair[1].as_str())
            .collect()
    }

    #[test]
    fn a_container_gets_the_engines_rules() {
        let arguments = launcher(None)
            .create_arguments("kit-1", Path::new("/tmp/kit-1"), "--protocol")
            .unwrap();
        for (option, expected) in [
            ("--pull", vec!["never"]),
            ("--network", vec!["none"]),
            ("--cap-drop", vec!["ALL"]),
            ("--security-opt", vec!["no-new-privileges"]),
            ("--user", vec!["1000:1001"]),
            ("--workdir", vec!["/tmp/kit-1"]),
            ("--entrypoint", vec!["/packs/fake/bin/adapter"]),
            ("--shm-size", vec!["1024"]),
            (
                "--mount",
                vec![
                    "type=bind,source=/models/a,target=/models/a,readonly",
                    "type=bind,source=/models/b,target=/models/b,readonly",
                    "type=bind,source=/packs/fake,target=/packs/fake,readonly",
                    "type=bind,source=/tmp/kit-1,target=/tmp/kit-1",
                ],
            ),
            (
                "--env",
                vec!["HOME=/tmp/kit-1", "NVIDIA_VISIBLE_DEVICES=void"],
            ),
        ] {
            assert_eq!(values(&arguments, option), expected, "{option}");
        }
        assert!(arguments.contains(&"--init".to_string()));
        assert_eq!(
            arguments[arguments.len() - 2..],
            ["example/server@sha256:00", "--protocol"]
        );
    }

    #[test]
    fn gpus_are_chosen_by_uuid_and_numbered_in_the_cases_order() {
        let listing = || Ok("0, GPU-a\n1, GPU-b\n2, GPU-c\n".to_string());
        let gpus = Gpus::find(&[device("cuda", 2), device("cuda", 0)], listing).unwrap();
        assert_eq!(
            gpus,
            Some(Gpus {
                uuids: vec!["GPU-c".into(), "GPU-a".into()],
                bus_positions: vec![1, 0],
            })
        );
        let arguments = launcher(gpus)
            .create_arguments("kit-1", Path::new("/tmp/kit-1"), "--protocol")
            .unwrap();
        assert_eq!(values(&arguments, "--gpus"), ["\"device=GPU-c,GPU-a\""]);
        assert_eq!(
            values(&arguments, "--env"),
            [
                "HOME=/tmp/kit-1",
                "CUDA_DEVICE_ORDER=PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES=1,0"
            ]
        );

        assert!(Gpus::find(&[device("cuda", 3)], listing).is_err());
        assert!(Gpus::find(&[device("cuda", 0), device("cpu", 0)], listing).is_err());
        let unused = || -> Result<String, String> { panic!("no GPU, so no nvidia-smi") };
        assert_eq!(Gpus::find(&[device("cpu", 0)], unused), Ok(None));
    }

    #[test]
    fn a_path_docker_would_misread_is_refused() {
        assert!(mount(Path::new("/models/a,b"), true).is_err());
    }
}
