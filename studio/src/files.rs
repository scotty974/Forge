//! Accès rapide aux fichiers, pour éviter d'ouvrir le sélecteur de Windows,
//! lent à s'afficher (shell, OneDrive, page « Accueil ») :
//! fichiers récents mémorisés (CSV et projets) et CSV du même dossier.

use std::path::{Path, PathBuf};

const MAX_RECENT: usize = 8;
const RECENT_CSV: &str = "recent.txt";
const RECENT_PROJECTS: &str = "recent_projects.txt";

/// Un fichier du dossier de l'application.
pub fn app_file(name: &str) -> Option<PathBuf> {
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("ForgeStudio").join(name))
}

pub fn is_csv(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("csv") || e.eq_ignore_ascii_case("txt"))
}

fn load_list(name: &str) -> Vec<String> {
    let Some(content) = app_file(name).and_then(|p| std::fs::read_to_string(p).ok()) else { return Vec::new() };
    content.lines().filter(|l| Path::new(l).is_file()).take(MAX_RECENT).map(str::to_owned).collect()
}

fn remember_in(name: &str, recent: &mut Vec<String>, path: &str) {
    recent.retain(|p| p != path);
    recent.insert(0, path.to_string());
    recent.truncate(MAX_RECENT);
    // ni les tests ni les captures scriptées ne touchent à la vraie liste de l'utilisateur
    if cfg!(test) || std::env::var_os("FORGE_SHOTS").is_some() {
        return;
    }
    if let Some(file) = app_file(name) {
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(file, recent.join("\n"));
    }
}

/// Les CSV récents qui existent encore.
pub fn load_recent() -> Vec<String> {
    load_list(RECENT_CSV)
}

/// Ajoute un CSV en tête des récents et enregistre la liste.
pub fn remember(recent: &mut Vec<String>, path: &str) {
    remember_in(RECENT_CSV, recent, path);
}

/// Les projets `.forge` récents qui existent encore.
pub fn load_recent_projects() -> Vec<String> {
    load_list(RECENT_PROJECTS)
}

/// Ajoute un projet en tête des récents et enregistre la liste.
pub fn remember_project(recent: &mut Vec<String>, path: &str) {
    remember_in(RECENT_PROJECTS, recent, path);
}

/// Les CSV d'un dossier, triés par nom.
pub fn csv_in_dir(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut files: Vec<String> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_csv(p))
        .map(|p| p.to_string_lossy().to_string())
        .collect();
    files.sort_by_key(|p| p.to_lowercase());
    files.truncate(12);
    files
}

pub fn file_name(path: &str) -> String {
    Path::new(path).file_name().map_or(path.to_string(), |n| n.to_string_lossy().to_string())
}

pub fn folder_name(path: &str) -> String {
    Path::new(path)
        .parent()
        .and_then(|p| p.file_name())
        .map_or(String::new(), |n| n.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_only_csv_files() {
        let dir = std::env::temp_dir().join("forge_studio_files_test");
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("b.csv"), "x\n1\n").unwrap();
        std::fs::write(dir.join("a.CSV"), "x\n1\n").unwrap();
        std::fs::write(dir.join("notes.md"), "#").unwrap();
        let names: Vec<String> = csv_in_dir(&dir).iter().map(|p| file_name(p)).collect();
        assert_eq!(names, vec!["a.CSV", "b.csv"]);
    }
}
