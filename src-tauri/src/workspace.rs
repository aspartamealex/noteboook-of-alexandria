use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};
use uuid::Uuid;

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub name: String,
    pub text: String,
    pub path: Option<PathBuf>,
    pub warning: Option<String>,
    pub anchor: usize,
    pub head: usize,
    pub scroll: f64,
    pub dirty: bool,
    hash: String,
    bom: bool,
    newline: String,
    #[serde(skip)]
    stamp: Option<(std::time::SystemTime, u64)>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Workspace {
    pub docs: Vec<Document>,
    pub active: String,
    pub wrap: bool,
}

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn stamp(path: &Path) -> Option<(std::time::SystemTime, u64)> {
    let meta = path.symlink_metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    Some((meta.modified().ok()?, meta.len()))
}

fn filename(path: &Path) -> Result<String> {
    path.file_name()
        .and_then(|s| s.to_str())
        .map(str::to_owned)
        .ok_or_else(|| "The file name is not valid Unicode.".to_owned())
}

fn read(path: &Path) -> io::Result<Vec<u8>> {
    let meta = path.symlink_metadata()?;
    if !meta.is_file() {
        return Err(io::Error::other("Expected a regular file."));
    }
    if meta.len() > 32 * 1024 * 1024 {
        return Err(io::Error::other(
            "This file exceeds the 32 MiB editor limit.",
        ));
    }
    fs::read(path)
}

// Stage beside the destination so a crash cannot leave a half-written file.
// Recheck the original after staging and immediately before the atomic rename.
fn write(path: &Path, bytes: &[u8], expected: Option<&str>) -> io::Result<()> {
    let stage = path.with_file_name(format!(".noa-{}", Uuid::new_v4()));
    let mut opts = fs::OpenOptions::new();
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let mut f = opts.create_new(true).write(true).open(&stage)?;
    let result = (|| {
        f.write_all(bytes)?;
        if let Ok(meta) = path.symlink_metadata() {
            if !meta.is_file() || meta.permissions().readonly() {
                return Err(io::Error::other(
                    "Destination is not a writable regular file.",
                ));
            }
            f.set_permissions(meta.permissions())?;
        }
        f.sync_all()?;
        if let Some(hash) = expected {
            if digest(&read(path)?) != hash {
                return Err(io::Error::other("The file changed outside NoA."));
            }
        }
        fs::rename(&stage, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(stage);
    }
    result
}

impl Document {
    fn temp(name: String, text: String) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            name,
            text,
            path: None,
            warning: None,
            anchor: 0,
            head: 0,
            scroll: 0.,
            dirty: false,
            hash: String::new(),
            bom: false,
            newline: "\n".into(),
            stamp: None,
        }
    }

    fn open(path: PathBuf) -> Result<Self> {
        let bytes = read(&path).map_err(|e| e.to_string())?;
        let text =
            std::str::from_utf8(&bytes).map_err(|_| "Only UTF-8 plaintext can be opened.")?;
        if text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\r' | '\n' | '\t' | '\x0c'))
        {
            return Err("This looks like a binary file.".into());
        }
        let bom = text.starts_with('\u{feff}');
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let newline = if text.contains("\r\n") {
            "\r\n"
        } else if text.contains('\r') {
            "\r"
        } else {
            "\n"
        };
        let mut d = Self::temp(
            filename(&path)?,
            text.replace("\r\n", "\n").replace('\r', "\n"),
        );
        d.path = Some(path);
        d.hash = digest(&bytes);
        d.bom = bom;
        d.newline = newline.into();
        Ok(d)
    }

    fn encoded(&self) -> String {
        let mut s = self.text.replace('\n', &self.newline);
        if self.bom {
            s.insert(0, '\u{feff}');
        }
        s
    }

    fn detach(&mut self, why: String) {
        self.warning = Some(format!(
            "{why} Your edits are in a temporary copy. Use Save As… to keep them elsewhere."
        ));
        self.path = None;
        self.hash.clear();
        self.dirty = false;
    }

    // A persisted dirty snapshot can be replayed after an interrupted write.
    pub fn check(&mut self, flush: bool) -> bool {
        let Some(path) = self.path.clone() else {
            return false;
        };
        // Skip unchanged files when polling. Always hash before saving.
        let current = stamp(&path);
        if !flush && current.is_some() && self.stamp == current {
            return false;
        }
        self.stamp = current;
        let actual = match read(&path) {
            Ok(b) => digest(&b),
            Err(e) => {
                self.detach(if e.kind() == io::ErrorKind::NotFound {
                    "The original file no longer exists.".into()
                } else {
                    format!("Cannot access the original file. {e}")
                });
                return true;
            }
        };
        if actual != self.hash {
            if self.dirty && actual == digest(self.encoded().as_bytes()) {
                self.hash = actual;
                self.dirty = false;
            } else {
                self.detach("The original file changed outside NoA.".into());
            }
            return true;
        }
        if !flush || !self.dirty {
            return false;
        }
        let bytes = self.encoded();
        match write(&path, bytes.as_bytes(), Some(&self.hash)) {
            Ok(()) => {
                self.hash = digest(bytes.as_bytes());
                self.dirty = false;
            }
            Err(e) => self.detach(format!("Could not save the original file. {e}")),
        }
        true
    }
}

impl Workspace {
    pub fn load(file: &Path) -> Result<Self> {
        match fs::read(file) {
            Ok(b) => serde_json::from_slice(&b).map_err(|e| {
                format!("Cannot restore workspace. The original has been preserved. {e}")
            }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let mut w = Self {
                    docs: vec![],
                    active: String::new(),
                    wrap: true,
                };
                w.new_doc();
                Ok(w)
            }
            Err(e) => Err(e.to_string()),
        }
    }
    pub fn persist(&self, file: &Path) -> Result<()> {
        let bytes = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        write(file, &bytes, None).map_err(|e| e.to_string())
    }
    pub fn index(&self, id: &str) -> Result<usize> {
        self.docs
            .iter()
            .position(|d| d.id == id)
            .ok_or_else(|| "Document is no longer open.".into())
    }
    pub fn new_doc(&mut self) {
        let d = Document::temp("temp".into(), String::new());
        self.active = d.id.clone();
        self.docs.push(d);
    }
    pub fn duplicate(&mut self, id: &str) -> Result<()> {
        let i = self.index(id)?;
        let src = &self.docs[i];
        let name = match src.name.rsplit_once('.') {
            Some((base, ext)) if !base.is_empty() => format!("{base} copy.{ext}"),
            _ => format!("{} copy", src.name),
        };
        let mut d = Document::temp(name, src.text.clone());
        d.newline = src.newline.clone();
        d.bom = src.bom;
        self.active = d.id.clone();
        self.docs.insert(i + 1, d);
        Ok(())
    }
    pub fn close(&mut self, id: &str, delete: bool) -> Result<()> {
        let i = self.index(id)?;
        let d = &mut self.docs[i];
        d.check(true);
        // A newly detected conflict must never turn a close into a deletion.
        if d.path.is_none() && !delete {
            return Ok(());
        }
        self.docs.remove(i);
        if self.docs.is_empty() {
            self.new_doc();
        } else if self.active == id {
            self.active = self.docs[i.min(self.docs.len() - 1)].id.clone();
        }
        Ok(())
    }
    pub fn open(&mut self, path: &Path) -> Result<()> {
        let p = path.canonicalize().map_err(|e| e.to_string())?;
        if let Some(d) = self.docs.iter().find(|d| d.path.as_ref() == Some(&p)) {
            self.active = d.id.clone();
            return Ok(());
        }
        let d = Document::open(p)?;
        self.active = d.id.clone();
        self.docs.push(d);
        Ok(())
    }
    pub fn save_as(&mut self, id: &str, path: PathBuf) -> Result<()> {
        let path = path
            .parent()
            .ok_or("Invalid folder.")?
            .canonicalize()
            .map_err(|e| e.to_string())?
            .join(filename(&path)?);
        let existing = path.canonicalize().ok();
        if self
            .docs
            .iter()
            .any(|d| d.path.as_ref() == Some(&path) || (existing.is_some() && d.path == existing))
        {
            return Err("This destination is already open. Choose another name.".into());
        }
        let i = self.index(id)?;
        let d = &mut self.docs[i];
        d.check(true);
        let name = filename(&path)?;
        let bytes = d.encoded();
        write(&path, bytes.as_bytes(), None).map_err(|e| e.to_string())?;
        d.name = name;
        d.path = Some(path);
        d.warning = None;
        d.hash = digest(bytes.as_bytes());
        d.dirty = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Sandbox(PathBuf);
    impl Sandbox {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(Uuid::new_v4().to_string());
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
        fn workspace(&self) -> PathBuf {
            self.0.join("workspace.json")
        }
        fn file(&self) -> PathBuf {
            self.0.join("notes.md")
        }
    }
    impl Drop for Sandbox {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn crash_before_or_after_rename() {
        let s = Sandbox::new();
        fs::write(s.file(), "\u{feff}one\r\ntwo").unwrap();
        let mut w = Workspace::load(&s.workspace()).unwrap();
        w.open(&s.file()).unwrap();
        let d = &mut w.docs[1];
        d.text.push_str("\n漢字🦀");
        d.dirty = true;
        d.head = 4;
        w.persist(&s.workspace()).unwrap();
        for _ in 0..2 {
            let mut recovered = Workspace::load(&s.workspace()).unwrap();
            let d = &mut recovered.docs[1];
            assert_eq!(d.head, 4);
            d.check(true);
            assert!(!d.dirty && d.path.is_some());
            assert_eq!(
                fs::read_to_string(s.file()).unwrap(),
                "\u{feff}one\r\ntwo\r\n漢字🦀"
            );
        }
    }
    #[test]
    fn conflict_during_close_retains_recovery_copy() {
        for delete in [false, true] {
            let s = Sandbox::new();
            fs::write(s.file(), "old").unwrap();
            let mut w = Workspace::load(&s.workspace()).unwrap();
            w.open(&s.file()).unwrap();
            w.docs[1].text = "mine".into();
            w.docs[1].dirty = true;
            if delete {
                fs::remove_file(s.file()).unwrap();
            } else {
                fs::write(s.file(), "new").unwrap();
            }
            w.close(&w.active.clone(), false).unwrap();
            assert_eq!(w.docs[1].text, "mine");
            assert!(w.docs[1].warning.is_some() && w.docs[1].path.is_none());
            if delete {
                assert!(!s.file().exists());
            } else {
                assert_eq!(fs::read_to_string(s.file()).unwrap(), "new");
            }
        }
    }
    #[test]
    fn duplicate_reopen_delete_and_convert() {
        let s = Sandbox::new();
        let mut w = Workspace::load(&s.workspace()).unwrap();
        w.docs[0].text = "one".into();
        let id = w.active.clone();
        w.save_as(&id, s.file()).unwrap();
        w.duplicate(&id).unwrap();
        let copy = w.active.clone();
        w.docs[1].text.push('!');
        w.open(&s.file()).unwrap();
        assert_eq!(w.active, id);
        assert_eq!(w.docs.len(), 2);
        assert!(w.save_as(&copy, s.file()).is_err());
        w.close(&copy, true).unwrap();
        w.persist(&s.workspace()).unwrap();
        assert_eq!(Workspace::load(&s.workspace()).unwrap().docs.len(), 1);
        assert_eq!(fs::read_to_string(s.file()).unwrap(), "one");
    }
    #[test]
    fn invalid_file_is_untouched() {
        let s = Sandbox::new();
        for bytes in [b"text\0".to_vec(), vec![255, 128]] {
            fs::write(s.file(), &bytes).unwrap();
            assert!(Document::open(s.file()).is_err());
            assert_eq!(fs::read(s.file()).unwrap(), bytes);
        }
    }
}
