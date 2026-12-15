#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod dialog;
mod gpu;
mod headless;
mod images;
mod session;
mod sim;
mod record;
mod tiles;
mod video;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let headless = args.iter().any(|a| a == "--headless");
    if headless {
        attach_console();
    }
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("warn,wgpu_hal=off"),
    )
    .init();
    let result = if headless {
        headless::run(&args)
    } else {
        app::run()
    };
    if let Err(e) = result {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

/// Release builds are GUI-subsystem; reattach to the launching console so
/// headless runs can still print.
fn attach_console() {
    #[cfg(windows)]
    // SAFETY: plain Win32 call, failure (no parent console) is harmless.
    unsafe {
        let _ = windows::Win32::System::Console::AttachConsole(
            windows::Win32::System::Console::ATTACH_PARENT_PROCESS,
        );
    }
}
