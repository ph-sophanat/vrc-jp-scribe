//! Auto-launch the local Japanese ASR Python service so the app is a single
//! double-click instead of "start two terminals". The child is killed when this
//! guard is dropped (i.e. when the app exits).
//!
//! If the service venv can't be found (e.g. a stripped-down deployment), we
//! return a guard with no child and assume the user started `server.py`
//! themselves — the worker's health check will then report whether it's up.

use crate::state::{ServerState, Shared};
use anyhow::{Context, Result};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub struct Service {
    child: Option<Child>,
    /// Windows Job Object holding the child. Dropping/closing it (which the OS
    /// does automatically when our process dies by ANY means) kills the child,
    /// so the Python service can't outlive the app even on a crash/forced quit.
    #[cfg(windows)]
    _job: Option<job::Job>,
}

impl Service {
    /// Spawn `server.py` via its venv interpreter. `device` is "cpu" or "cuda";
    /// `model` is the ASR backend ("reazonspeech" or "kotoba-whisper").
    pub fn spawn(device: &str, model: &str, port: u16) -> Result<Service> {
        // Idempotent: if something is already serving this port (a service left
        // running, or the user started one), reuse it instead of loading a second
        // copy of the model.
        if port_in_use(port) {
            eprintln!("[service] port {port} already in use — reusing the running ASR service");
            return Ok(Service::none());
        }

        let Some((py, script, dir)) = locate() else {
            eprintln!("[service] venv not found — assuming ASR service is already running");
            return Ok(Service::none());
        };

        let mut cmd = Command::new(&py);
        cmd.arg(&script)
            .arg("--device")
            .arg(device)
            .arg("--model")
            .arg(model)
            .arg("--port")
            .arg(port.to_string())
            .current_dir(&dir);

        // Don't pop a console window for the child process.
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let child = cmd
            .spawn()
            .with_context(|| format!("spawning ASR service: {}", py.display()))?;
        eprintln!("[service] launched {} (device={device}, model={model}, port={port})", script.display());

        // Tie the child's lifetime to ours via a kill-on-close Job Object, so it
        // dies with the app even if we exit without running Drop (panic, forced
        // quit, console window closed). Best-effort: if it fails we still rely on
        // the explicit kill in Drop for the normal exit path.
        #[cfg(windows)]
        let _job = {
            let j = job::Job::enclose(&child);
            if j.is_none() {
                eprintln!("[service] note: kill-on-close job unavailable; \
                           service will be stopped on clean exit only");
            }
            j
        };

        Ok(Service {
            child: Some(child),
            #[cfg(windows)]
            _job,
        })
    }

    /// A guard that manages no process.
    pub fn none() -> Service {
        Service {
            child: None,
            #[cfg(windows)]
            _job: None,
        }
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
            eprintln!("[service] stopped ASR service");
        }
    }
}

/// Quick TCP probe: is anything listening on 127.0.0.1:`port`?
fn port_in_use(port: u16) -> bool {
    let addr = format!("127.0.0.1:{port}");
    match addr.parse() {
        Ok(sa) => TcpStream::connect_timeout(&sa, Duration::from_millis(300)).is_ok(),
        Err(_) => false,
    }
}

/// Thread-safe handle the UI uses to Start / Kill the ASR service on demand.
/// Holds the spawn parameters so it can relaunch, and the current `Service` guard
/// (so a kill still drops the kill-on-close job). Shared as `Arc<ServiceCtl>`.
pub struct ServiceCtl {
    inner: Mutex<Service>,
    device: String,
    model: String,
    port: u16,
    url: String,
}

impl ServiceCtl {
    /// Spawn the service once and wrap it in a controller. A spawn failure isn't
    /// fatal — we keep an empty guard so the UI's Start button can retry.
    pub fn new(device: &str, model: &str, port: u16) -> Arc<ServiceCtl> {
        let svc = Service::spawn(device, model, port).unwrap_or_else(|e| {
            eprintln!("[service] spawn failed: {e}");
            Service::none()
        });
        Arc::new(ServiceCtl {
            inner: Mutex::new(svc),
            device: device.to_string(),
            model: model.to_string(),
            port,
            url: format!("http://127.0.0.1:{port}"),
        })
    }

    /// Start the service if we aren't already managing one. (`spawn` itself is a
    /// no-op when a service is already on the port — see its port probe.) This
    /// does blocking work; call it off the UI thread.
    pub fn start(&self) {
        let mut g = self.inner.lock().unwrap();
        if g.child.is_some() {
            return; // already running one we own
        }
        match Service::spawn(&self.device, &self.model, self.port) {
            Ok(s) => *g = s,
            Err(e) => eprintln!("[service] start failed: {e}"),
        }
    }

    /// Human-facing name of the configured ASR backend, for the UI header.
    pub fn model_label(&self) -> &str {
        crate::config::model_label(&self.model)
    }

    /// Stop the ASR service. Asks any server on the port to exit via `/shutdown`
    /// (covers one we reused or that was orphaned), then hard-stops the child we
    /// own — replacing the guard drops its kill-on-close job too. Blocking; call
    /// it off the UI thread.
    pub fn kill(&self) {
        request_shutdown(&self.url);
        let mut g = self.inner.lock().unwrap();
        *g = Service::none();
    }
}

/// Politely ask an ASR server to shut itself down (POST /shutdown).
fn request_shutdown(url: &str) {
    let sent = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .ok()
        .and_then(|c| c.post(format!("{url}/shutdown")).send().ok())
        .is_some();
    if sent {
        eprintln!("[service] sent /shutdown to {url}");
    }
}

/// Background loop: poll the service's `/health` ~every 1.5s and publish a
/// `ServerState` into `Shared` so the UI can show live status without doing any
/// blocking network calls on its own (per-frame) thread.
pub fn monitor(shared: Arc<Shared>, port: u16) {
    loop {
        let st = probe_state(port);
        shared.update(|s| s.server = st);
        std::thread::sleep(Duration::from_millis(1500));
    }
}

/// Classify what's on the port for the status indicator.
fn probe_state(port: u16) -> ServerState {
    let Ok(sa) = format!("127.0.0.1:{port}").parse() else {
        return ServerState::Unknown;
    };
    if TcpStream::connect_timeout(&sa, Duration::from_millis(300)).is_err() {
        return ServerState::Stopped;
    }
    let body = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .ok()
        .and_then(|c| c.get(format!("http://127.0.0.1:{port}/health")).send().ok())
        .map(|r| r.text().unwrap_or_default());
    match body {
        Some(b) if b.contains("reazonspeech") => {
            let ready = serde_json::from_str::<serde_json::Value>(&b)
                .ok()
                .and_then(|v| v["ready"].as_bool())
                .unwrap_or(false);
            if ready {
                ServerState::Running
            } else {
                ServerState::Loading
            }
        }
        // Listening but not our service (or unreadable health) → foreign/unknown.
        Some(_) => ServerState::Foreign,
        None => ServerState::Loading,
    }
}

/// Windows Job Object wrapper. A job created with `KILL_ON_JOB_CLOSE` terminates
/// every process it contains the moment its last handle is closed. We hold that
/// one handle, so when our process exits — cleanly, by panic, or by being killed —
/// the OS closes the handle and the Python child is guaranteed to go with it.
/// Any process the child itself spawns is automatically part of the job too.
#[cfg(windows)]
mod job {
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    type Handle = *mut core::ffi::c_void;

    #[repr(C)]
    struct BasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IoCounters {
        read_op: u64,
        write_op: u64,
        other_op: u64,
        read_xfer: u64,
        write_xfer: u64,
        other_xfer: u64,
    }

    #[repr(C)]
    struct ExtendedLimitInformation {
        basic: BasicLimitInformation,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;

    unsafe extern "system" {
        fn CreateJobObjectW(attrs: *mut core::ffi::c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(
            job: Handle,
            class: i32,
            info: *const core::ffi::c_void,
            len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
        fn CloseHandle(h: Handle) -> i32;
    }

    /// Owns a job handle; closing it kills the contained child.
    pub struct Job(Handle);

    // The handle is an opaque kernel object; closing it is valid from any thread,
    // so the guard can safely live inside the shared `ServiceCtl`.
    unsafe impl Send for Job {}

    impl Job {
        /// Create a kill-on-close job and enclose `child` in it. Returns `None`
        /// (caller falls back to best-effort kill) if any Win32 call fails.
        pub fn enclose(child: &Child) -> Option<Job> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info: ExtendedLimitInformation = std::mem::zeroed();
                info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let set = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    &info as *const _ as *const core::ffi::c_void,
                    std::mem::size_of::<ExtendedLimitInformation>() as u32,
                );
                if set == 0 {
                    CloseHandle(job);
                    return None;
                }
                if AssignProcessToJobObject(job, child.as_raw_handle() as Handle) == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Job(job))
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            // Closing the last handle of a kill-on-close job ends the child.
            unsafe { CloseHandle(self.0) };
        }
    }
}

/// Find `service/.venv/Scripts/python.exe` + `service/server.py` by searching
/// the working directory and the executable's directory (and a few parents, to
/// cover `target/debug/app.exe`).
fn locate() -> Option<(PathBuf, PathBuf, PathBuf)> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut p = exe.parent().map(Path::to_path_buf);
        for _ in 0..4 {
            if let Some(dir) = p {
                roots.push(dir.clone());
                p = dir.parent().map(Path::to_path_buf);
            }
        }
    }

    for root in roots {
        let py = root.join("service").join(".venv").join("Scripts").join("python.exe");
        let script = root.join("service").join("server.py");
        if py.exists() && script.exists() {
            return Some((py, script, root.join("service")));
        }
    }
    None
}
