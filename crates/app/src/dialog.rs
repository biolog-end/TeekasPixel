//! Native "open image" / "pick folder" dialogs on their own STA thread, so
//! rendering keeps going.

use std::path::PathBuf;
use std::sync::mpsc::Receiver;

/// `Ok(None)` means the user cancelled.
pub type Picked = Result<Option<PathBuf>, String>;

#[derive(Clone, Copy)]
enum Kind {
    Image,
    Video,
    Folder,
    Jar,
}

pub fn open_image(owner: usize, title: &'static str) -> Receiver<Picked> {
    spawn(owner, title, Kind::Image)
}

pub fn open_video(owner: usize, title: &'static str) -> Receiver<Picked> {
    spawn(owner, title, Kind::Video)
}

pub fn open_folder(owner: usize, title: &'static str) -> Receiver<Picked> {
    spawn(owner, title, Kind::Folder)
}

pub fn open_jar(owner: usize, title: &'static str) -> Receiver<Picked> {
    spawn(owner, title, Kind::Jar)
}

fn spawn(owner: usize, title: &'static str, kind: Kind) -> Receiver<Picked> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(show(owner, title, kind));
    });
    rx
}

#[cfg(not(windows))]
fn show(_: usize, _: &str, _: Kind) -> Picked {
    Err("File dialogs are only implemented on Windows".into())
}

#[cfg(windows)]
fn show(owner: usize, title: &str, kind: Kind) -> Picked {
    use std::os::windows::ffi::OsStringExt;
    use windows::core::{HSTRING, PCWSTR};
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::UI::Shell::{
        Common::COMDLG_FILTERSPEC, FileOpenDialog, IFileOpenDialog, FOS_FILEMUSTEXIST,
        FOS_FORCEFILESYSTEM, FOS_PICKFOLDERS, SIGDN_FILESYSPATH,
    };

    struct Apartment;
    impl Drop for Apartment {
        fn drop(&mut self) {
            unsafe { CoUninitialize() }
        }
    }

    let run = || -> windows::core::Result<Option<PathBuf>> {
        // SAFETY: every COM object is created, used and released on this thread.
        unsafe {
            CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
            let _apartment = Apartment;
            let dialog: IFileOpenDialog =
                CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
            let mut options = dialog.GetOptions()? | FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST;
            if matches!(kind, Kind::Folder) {
                options |= FOS_PICKFOLDERS;
            }
            dialog.SetOptions(options)?;
            dialog.SetTitle(&HSTRING::from(title))?;
            match kind {
                Kind::Image => {
                    let pattern = HSTRING::from(
                        crate::images::EXTENSIONS
                            .iter()
                            .map(|e| format!("*.{e}"))
                            .collect::<Vec<_>>()
                            .join(";"),
                    );
                    let name = HSTRING::from("Images");
                    dialog.SetFileTypes(&[COMDLG_FILTERSPEC {
                        pszName: PCWSTR(name.as_ptr()),
                        pszSpec: PCWSTR(pattern.as_ptr()),
                    }])?;
                }
                Kind::Video => {
                    let pattern = HSTRING::from(
                        crate::video::VIDEO_EXTENSIONS
                            .iter()
                            .map(|e| format!("*.{e}"))
                            .collect::<Vec<_>>()
                            .join(";"),
                    );
                    let name = HSTRING::from("Videos");
                    let all_name = HSTRING::from("All files");
                    let all_pat = HSTRING::from("*.*");
                    dialog.SetFileTypes(&[
                        COMDLG_FILTERSPEC {
                            pszName: PCWSTR(name.as_ptr()),
                            pszSpec: PCWSTR(pattern.as_ptr()),
                        },
                        COMDLG_FILTERSPEC {
                            pszName: PCWSTR(all_name.as_ptr()),
                            pszSpec: PCWSTR(all_pat.as_ptr()),
                        },
                    ])?;
                }
                Kind::Jar => {
                    let name = HSTRING::from("Minecraft");
                    let pattern = HSTRING::from("*.jar");
                    dialog.SetFileTypes(&[COMDLG_FILTERSPEC {
                        pszName: PCWSTR(name.as_ptr()),
                        pszSpec: PCWSTR(pattern.as_ptr()),
                    }])?;
                }
                Kind::Folder => {}
            }
            match dialog.Show(HWND(owner as *mut std::ffi::c_void)) {
                Ok(()) => {}
                // ERROR_CANCELLED
                Err(e) if e.code().0 as u32 == 0x800704c7 => return Ok(None),
                Err(e) => return Err(e),
            }
            let item = dialog.GetResult()?;
            let name = item.GetDisplayName(SIGDN_FILESYSPATH)?;
            let path = PathBuf::from(std::ffi::OsString::from_wide(name.as_wide()));
            CoTaskMemFree(Some(name.0.cast()));
            Ok(Some(path))
        }
    };
    run().map_err(|e| format!("Windows: {e}"))
}

pub fn window_handle(window: &winit::window::Window) -> usize {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    match window.window_handle().map(|h| h.as_raw()) {
        Ok(RawWindowHandle::Win32(h)) => h.hwnd.get() as usize,
        _ => 0,
    }
}
