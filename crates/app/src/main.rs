#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod blocks;
mod dialog;
mod drawing;
mod facing;
mod gpu;
mod headless;
mod images;
mod minecraft;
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
    } else {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            default_hook(info);
            show_error(&info.to_string());
        }));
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
        if !headless {
            show_error(&e);
        }
        std::process::exit(1);
    }
}

/// The window app has no console in release builds, so errors that end it
/// are shown in a message box.
fn show_error(text: &str) {
    #[cfg(windows)]
    // SAFETY: plain Win32 call with valid, NUL-terminated strings.
    unsafe {
        use windows::core::{w, HSTRING};
        use windows::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};
        MessageBoxW(None, &HSTRING::from(text), w!("TeekasPixel"), MB_OK | MB_ICONERROR);
    }
    #[cfg(not(windows))]
    let _ = text;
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
