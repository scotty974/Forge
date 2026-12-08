//! Génère l'icône de l'application à partir de `src/icon.rs` et l'intègre à
//! l'exécutable Windows (Explorateur, barre des tâches, Alt-Tab).

#[path = "src/icon.rs"]
mod icon;

fn main() {
    println!("cargo:rerun-if-changed=src/icon.rs");
    println!("cargo:rerun-if-changed=build.rs");

    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let ico = out.join("forge-studio.ico");
    std::fs::write(&ico, icon::ico(&[16, 24, 32, 48, 64, 128, 256])).expect("écriture de l'icône");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon(ico.to_str().unwrap())
            .set("ProductName", "Forge Lab")
            .set("FileDescription", "Forge Lab : vos données, vos décisions, votre ordinateur");
        if let Err(e) = res.compile() {
            // pas de compilateur de ressources : l'app fonctionne, sans icône dans l'Explorateur
            println!("cargo:warning=icône non intégrée à l'exécutable : {e}");
        }
    }
}
