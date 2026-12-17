mod workspace;
use serde::Deserialize;
use std::{fs, path::PathBuf, sync::Mutex};
use tauri::{
    menu::{MenuBuilder, MenuItemBuilder, SubmenuBuilder},
    AppHandle, DragDropEvent, Emitter, Manager, State, WindowEvent,
};
use tauri_plugin_dialog::DialogExt;
use workspace::{Result, Workspace};

struct Store {
    _lock: fs::File,
    file: PathBuf,
    workspace: Mutex<Workspace>,
    dropped: Mutex<Vec<PathBuf>>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
enum Action {
    Restore,
    New,
    Wrap,
    Poll,
    Open {
        path: PathBuf,
    },
    Select {
        id: String,
    },
    Duplicate {
        id: String,
    },
    Close {
        id: String,
        delete: bool,
    },
    Move {
        id: String,
        to: usize,
    },
    Flush {
        id: String,
    },
    Edit {
        id: String,
        text: Option<String>,
        head: usize,
        anchor: usize,
        scroll: f64,
    },
    SaveAs {
        id: String,
        name: String,
    },
}

#[tauri::command]
async fn execute(
    app: AppHandle,
    store: State<'_, Store>,
    action: Action,
) -> Result<Option<Workspace>> {
    let destination = if let Action::SaveAs { name, .. } = &action {
        let Some(file) = app
            .dialog()
            .file()
            .set_title("Save As")
            .set_file_name(name)
            .blocking_save_file()
        else {
            return Ok(None);
        };
        let path = file.into_path().map_err(|e| e.to_string())?;
        let parent = path
            .parent()
            .ok_or("Invalid folder.")?
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let path = parent.join(path.file_name().ok_or("Invalid name.")?);
        if path.starts_with(store.file.parent().unwrap()) {
            return Err("Choose a destination outside NoA’s private storage.".into());
        }
        Some(path)
    } else {
        None
    };
    let mut guard = store.workspace.lock().map_err(|e| e.to_string())?;
    let w = &mut *guard;
    if let Action::Edit {
        id,
        text,
        head,
        anchor,
        scroll,
    } = action
    {
        let i = w.index(&id)?;
        let d = &mut w.docs[i];
        if text.is_none() && (d.anchor, d.head, d.scroll) == (anchor, head, scroll) {
            return Ok(None);
        }
        if let Some(s) = text {
            d.text = s;
            d.dirty = d.path.is_some();
        }
        d.head = head;
        d.anchor = anchor;
        d.scroll = scroll;
        w.persist(&store.file)?;
        return Ok(None);
    }
    if matches!(action, Action::Poll | Action::Restore) {
        let mut changed = false;
        for d in &mut w.docs {
            changed |= d.check(matches!(action, Action::Restore));
        }
        if !changed && matches!(action, Action::Poll) {
            return Ok(None);
        }
        if changed {
            w.persist(&store.file)?;
        }
        return Ok(Some(w.clone()));
    }
    let mut next = w.clone();
    match action {
        Action::Open { path } => {
            let mut paths = store.dropped.lock().unwrap();
            let i = paths
                .iter()
                .position(|p| *p == path)
                .ok_or("Drop this file into the window first.")?;
            paths.remove(i);
            let real = path.canonicalize().map_err(|e| e.to_string())?;
            if real.starts_with(store.file.parent().unwrap()) {
                return Err("Cannot edit private workspace files.".into());
            }
            next.open(&real)
                .map_err(|e| format!("Cannot open {}. {e}", path.display()))?;
        }
        Action::New => next.new_doc(),
        Action::Wrap => next.wrap = !next.wrap,
        Action::Select { id } => {
            next.index(&id)?;
            next.active = id;
        }
        Action::Duplicate { id } => next.duplicate(&id)?,
        Action::Close { id, delete } => next.close(&id, delete)?,
        Action::Move { id, to } => {
            let from = next.index(&id)?;
            let d = next.docs.remove(from);
            next.docs.insert(to.min(next.docs.len()), d);
        }
        Action::Flush { id } => {
            let Ok(i) = next.index(&id) else {
                return Ok(None);
            };
            if !next.docs[i].check(true) {
                return Ok(None);
            }
        }
        Action::SaveAs { id, .. } => next.save_as(&id, destination.unwrap())?,
        _ => unreachable!(),
    }
    next.persist(&store.file)?;
    *w = next;
    Ok(Some(w.clone()))
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let dir = app.path().app_data_dir()?;
            fs::create_dir_all(&dir)?;
            // Keep a second launch from overwriting the first process's recovery snapshot.
            let lock = fs::File::options().create(true).truncate(false).write(true)
                .open(dir.join("workspace.lock"))?;
            if lock.try_lock().is_err() {
                app.dialog().message("This workspace is already in use. Close the other instance of Notebook of Alexandria first.").show(|_|std::process::exit(0));
                return Ok(());
            }
            let file = dir.join("workspace.json");
            let workspace = Workspace::load(&file).map_err(std::io::Error::other)?;
            workspace.persist(&file).map_err(std::io::Error::other)?;
            app.manage(Store {
                _lock: lock,
                file,
                workspace: Mutex::new(workspace),
                dropped: Mutex::default(),
            });
            Ok(())
        })
        .menu(|app| {
            let command = |id: &str, label: &str, key: &str| {
                MenuItemBuilder::with_id(id, label)
                    .accelerator(key)
                    .build(app)
            };
            let app_menu = SubmenuBuilder::new(app, "Notebook of Alexandria")
                .about(None)
                .separator()
                .hide()
                .hide_others()
                .show_all()
                .separator()
                .quit()
                .build()?;
            let file = SubmenuBuilder::new(app, "File")
                .item(&command("new", "New", "CmdOrCtrl+N")?)
                .item(&command("save", "Save As…", "CmdOrCtrl+Shift+S")?)
                .build()?;
            let edit = SubmenuBuilder::new(app, "Edit")
                .item(&command("undo", "Undo", "CmdOrCtrl+Z")?)
                .item(&command("redo", "Redo", "CmdOrCtrl+Shift+Z")?)
                .separator()
                .cut()
                .copy()
                .paste()
                .select_all()
                .separator()
                .item(&command("find", "Find and Replace…", "CmdOrCtrl+F")?)
                .build()?;
            MenuBuilder::new(app)
                .items(&[&app_menu, &file, &edit])
                .build()
        })
        .on_menu_event(|app, e| {
            let _ = app.emit("menu", e.id().as_ref());
        })
        .on_window_event(|window, event| {
            if let WindowEvent::DragDrop(drag) = event {
                match drag {
                    DragDropEvent::Drop { paths, .. } => {
                        window
                            .state::<Store>()
                            .dropped
                            .lock()
                            .unwrap()
                            .extend(paths.clone());
                        let _ = window.emit("files", paths);
                    }
                    DragDropEvent::Enter { .. } => {
                        let _ = window.emit("hover", true);
                    }
                    DragDropEvent::Leave => {
                        let _ = window.emit("hover", false);
                    }
                    _ => {}
                }
            }
        })
        .invoke_handler(tauri::generate_handler![execute])
        .build(tauri::generate_context!())
        .expect("Could not start Notebook of Alexandria");
    app.run(|app, event| {
        if matches!(
            event,
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
        ) {
            let Some(store) = app.try_state::<Store>() else {
                return;
            };
            if let Ok(mut w) = store.workspace.lock() {
                for d in &mut w.docs {
                    d.check(true);
                }
                if let Err(e) = w.persist(&store.file) {
                    eprintln!("Workspace save failed: {e}");
                }
            };
        }
    });
}
