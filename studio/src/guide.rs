//! Le parcours guidé : d'un fichier CSV et d'une colonne à prédire, déduire un pipeline
//! complet et prêt à entraîner, expliqué avant d'être construit.

use std::path::PathBuf;

use iced::Point;
use ml::pipelines::block::{DATASET, MODEL, X, X_TEST, X_TRAIN, Y, Y_TEST, Y_TRAIN};
use ml::preprocessing::one_hot::{OneHotEncoder, distinct_categories};

use crate::graph::{BlockType, Graph, Params};
use crate::{DataInfo, fmt};

/// En dessous, les 20 % de vérification ne veulent plus rien dire.
const MIN_ROWS: usize = 10;

/// Le pipeline proposé pour une colonne à prédire.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub target: String,
    /// Le modèle : oui / non si la cible ne contient que des 0 et des 1.
    pub kind: BlockType,
    /// Cases vides à compléter dans les colonnes numériques utilisées.
    pub empty_cells: usize,
    /// Colonnes de texte à transformer en colonnes 0 / 1.
    pub texts: Vec<String>,
    /// Colonnes cochées qui ne peuvent pas servir, et pourquoi.
    pub ignored: Vec<(String, &'static str)>,
    /// Nombre de colonnes reçues par le modèle, une fois le texte transformé.
    width: usize,
}

/// Ce que contient une colonne numérique : (cases vides, valeur min, valeur max).
fn summary(values: &[f32]) -> (usize, f32, f32) {
    let known = values.iter().copied().filter(|v| v.is_finite());
    let (n, lo, hi) = known.fold((0, f32::INFINITY, f32::NEG_INFINITY), |(n, lo, hi), v| (n + 1, lo.min(v), hi.max(v)));
    (values.len() - n, lo, hi)
}

/// Le pas d'apprentissage le plus grand qui reste stable : il baisse avec le nombre de colonnes.
fn step(choices: &[f32], limit: f32) -> f32 {
    choices.iter().copied().find(|s| *s <= limit).unwrap_or(choices[choices.len() - 1])
}

/// Déduit le pipeline, ou explique pourquoi cette colonne ne peut pas être prédite.
pub fn plan(d: &DataInfo, excluded: &[String], target: &str) -> Result<Plan, String> {
    let data = &d.dataset;
    if data.n_row() < MIN_ROWS {
        return Err(format!("Il faut au moins {MIN_ROWS} lignes pour entraîner et vérifier un modèle : ce fichier en a {}.", data.n_row()));
    }
    let y = data.column(target).map_err(|_| format!("La colonne « {target} » n'est pas une colonne de nombres de ce fichier."))?;
    let (empty, lo, hi) = summary(&y);
    if empty > 0 {
        let s = if empty > 1 { "s" } else { "" };
        return Err(format!(
            "« {target} » a {} case{s} vide{s} : complétez le fichier ou retirez ces lignes, le modèle ne peut pas apprendre sans la réponse.",
            fmt::int(empty)
        ));
    }
    if lo == hi {
        return Err(format!("« {target} » a la même valeur sur toutes les lignes : il n'y a rien à prédire."));
    }
    let yes_no = y.iter().all(|v| *v == 0.0 || *v == 1.0);

    let used = |name: &str| name != target && !excluded.iter().any(|e| e == name);
    let (mut width, mut empty_cells) = (0, 0);
    let (mut texts, mut ignored) = (Vec::new(), Vec::new());
    for name in data.headers().iter().filter(|h| used(h)) {
        let (empty, lo, hi) = summary(&data.column(name).map_err(|e| e.to_string())?);
        if lo < hi {
            width += 1;
            empty_cells += empty;
        } else {
            ignored.push((name.clone(), if empty == data.n_row() { "vide" } else { "toujours la même valeur" }));
        }
    }
    let encoder = OneHotEncoder::new();
    for t in data.text_columns().iter().filter(|t| used(t.name())) {
        let n = distinct_categories(t).len();
        if encoder.produces_columns(t) {
            width += n;
            texts.push(t.name().to_string());
        } else {
            let why = match n {
                0 => "vide",
                1 => "toujours la même valeur",
                _ => "trop de textes différents",
            };
            ignored.push((t.name().to_string(), why));
        }
    }
    if width == 0 {
        return Err("Cochez au moins une colonne utilisable pour prédire.".into());
    }
    let kind = if yes_no { BlockType::LogisticRegression } else { BlockType::MultipleRegression };
    Ok(Plan { target: target.into(), kind, empty_cells, texts, ignored, width })
}

impl Plan {
    /// Ce qui va être fait, dans l'ordre des blocs, en mots simples.
    pub fn steps(&self) -> Vec<String> {
        let mut out = Vec::new();
        match self.texts.len() {
            0 => {}
            1 => out.push(format!("Transformer « {} » en colonnes 0 / 1, une par texte.", self.texts[0])),
            n => out.push(format!("Transformer {n} colonnes de texte en colonnes 0 / 1.")),
        }
        if self.empty_cells > 0 {
            let s = if self.empty_cells > 1 { "s" } else { "" };
            out.push(format!("Compléter {} case{s} vide{s} par la moyenne de la colonne.", fmt::int(self.empty_cells)));
        }
        out.push("Mettre toutes les colonnes à la même échelle.".into());
        out.push("Garder 20 % des lignes de côté pour vérifier le modèle.".into());
        let model = self.kind.title().to_lowercase();
        out.push(if self.kind.is_classifier() {
            format!("Entraîner une {model}, car « {} » vaut 0 ou 1 : non ou oui.", self.target)
        } else {
            format!("Entraîner une {model}, car « {} » est un nombre.", self.target)
        });
        out
    }

    /// Les blocs, réglés et reliés : la préparation sur une ligne, le modèle sur la suivante.
    pub fn build(&self, path: String, mut excluded: Vec<String>) -> Graph {
        excluded.retain(|c| *c != self.target);
        excluded.extend(self.ignored.iter().map(|(name, _)| name.clone()));

        let mut g = Graph::default();
        let mut x = 60.0;
        let mut first_row = |g: &mut Graph, kind, params| {
            let id = g.add_with(kind, Point::new(x, 80.0), params);
            x += 232.0;
            id
        };
        let load = first_row(&mut g, BlockType::LoadCsv, Params { path, excluded, ..Params::default() });
        let encode = (!self.texts.is_empty()).then(|| first_row(&mut g, BlockType::OneHotEncode, Params::default()));
        let select = first_row(&mut g, BlockType::SelectTarget, Params { target: self.target.clone(), ..Params::default() });
        let impute = (self.empty_cells > 0).then(|| first_row(&mut g, BlockType::Impute, Params::default()));
        let norm = first_row(&mut g, BlockType::Normalisation, Params::default());

        let n = self.width as f32;
        let lr = if self.kind.is_classifier() {
            step(&[0.1, 0.05, 0.01, 0.005], 4.0 / n)
        } else {
            step(&[0.05, 0.01, 0.005, 0.001], 0.5 / n)
        };
        let params = Params { lr, epochs: 20_000, early_stop: true, ..Params::for_kind(self.kind) };
        let split = g.add(BlockType::TrainTestSplit, Point::new(60.0, 340.0));
        let model = g.add_with(self.kind, Point::new(292.0, 340.0), params);
        let eval = g.add(BlockType::Evaluate, Point::new(524.0, 340.0));

        let mut links = vec![(load, DATASET, encode.unwrap_or(select), DATASET)];
        if let Some(e) = encode {
            links.push((e, DATASET, select, DATASET));
        }
        links.push((select, X, impute.unwrap_or(norm), X));
        if let Some(i) = impute {
            links.push((i, X, norm, X));
        }
        links.extend([
            (norm, X, split, X),
            (select, Y, split, Y),
            (split, X_TRAIN, model, X),
            (split, Y_TRAIN, model, Y),
            (model, MODEL, eval, MODEL),
            (split, X_TEST, eval, X),
            (split, Y_TEST, eval, Y),
        ]);
        for (a, ap, b, bp) in links {
            let linked = g.connect(a, ap, b, bp);
            debug_assert!(linked.is_ok(), "{linked:?}");
        }
        g
    }
}

/// Un fichier d'exemple inventé, toujours le même, pour essayer l'application sans données.
fn example_csv() -> String {
    let mut seed = 7u32;
    let mut pick = |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) % n
    };
    let mut s = String::from("surface_m2,pieces,etage,annee_construction,quartier,prix_k_euros\n");
    for _ in 0..400 {
        let (surface, etage, year) = (20 + pick(131), pick(9), 1950 + pick(74));
        let rooms = 1 + surface / 30 + pick(2);
        let (area, bonus) = [("Centre", 90), ("Gare", 30), ("Port", 55), ("Campagne", 0)][pick(4) as usize];
        let price = 35 + surface * 3 + rooms * 6 + etage * 2 + (year - 1950) / 2 + bonus + pick(30);
        // quelques étages inconnus, comme dans un vrai fichier
        let etage = if pick(25) == 0 { String::new() } else { etage.to_string() };
        s.push_str(&format!("{surface},{rooms},{etage},{year},{area},{price}\n"));
    }
    s
}

/// Écrit l'exemple à côté des listes de fichiers récents et rend son chemin.
pub fn example_file() -> Result<PathBuf, String> {
    let path = crate::files::app_file("exemple-logements.csv").ok_or("dossier de l'application introuvable")?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(&path, example_csv()).map_err(|e| e.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{self, Metrics, RunEvent};

    fn info(name: &str, content: &str) -> DataInfo {
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, content).unwrap();
        DataInfo::load(&path.to_string_lossy()).unwrap()
    }

    fn rows(header: &str, n: usize, line: impl Fn(usize) -> String) -> String {
        (0..n).fold(format!("{header}\n"), |s, i| s + &line(i) + "\n")
    }

    /// Construit le pipeline proposé, l'entraîne, et rend ses mesures.
    fn train(d: &DataInfo, target: &str) -> (Graph, Metrics) {
        let g = plan(d, &[], target).unwrap().build(d.path.clone(), vec![]);
        assert!(g.unconnected_inputs().is_empty());
        let (tx, mut rx) = iced::futures::channel::mpsc::unbounded();
        runner::run(g.clone(), Default::default(), tx);
        let mut done = None;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                RunEvent::Done(r) => done = Some(r),
                RunEvent::Failed(e) => panic!("{e}"),
                _ => {}
            }
        }
        let eval = g.first(|k| k == BlockType::Evaluate).unwrap();
        let metrics = done.unwrap().eval(eval).unwrap().metrics;
        (g, metrics)
    }

    #[test]
    fn the_example_needs_every_preparation_and_gives_a_good_model() {
        let d = info("forge_guide_example.csv", &example_csv());
        let p = plan(&d, &[], "prix_k_euros").unwrap();
        assert_eq!(p.kind, BlockType::MultipleRegression);
        assert_eq!(p.texts, ["quartier"]);
        assert!(p.empty_cells > 5 && p.ignored.is_empty() && p.steps().len() == 5, "{p:?}");
        let (g, m) = train(&d, "prix_k_euros");
        assert_eq!(g.nodes.len(), 8);
        assert!(matches!(m, Metrics::Regression { r2, .. } if r2 > 0.95), "{m:?}");
    }

    #[test]
    fn a_column_of_0_and_1_gives_a_yes_no_model() {
        let d = info("forge_guide_yes_no.csv", &rows("a,b,achat", 60, |i| format!("{i},{},{}", i % 7, u8::from(i >= 30))));
        let (g, m) = train(&d, "achat");
        assert!(g.first(|k| k == BlockType::LogisticRegression).is_some());
        // ni texte ni case vide : pas de bloc inutile
        assert_eq!(g.nodes.len(), 6);
        assert!(matches!(m, Metrics::Classification { accuracy, .. } if accuracy > 0.8), "{m:?}");
    }

    #[test]
    fn unusable_columns_are_set_aside_instead_of_failing_the_training() {
        // constante, vide, texte constant, un identifiant différent par ligne
        let d = info("forge_guide_ignored.csv", &rows("a,fixe,rien,pays,nom,y", 80, |i| format!("{},3,,FR,client{i},{}", i % 9, 2 * (i % 9) + 1)));
        let p = plan(&d, &[], "y").unwrap();
        let mut names: Vec<_> = p.ignored.iter().map(|(n, _)| n.as_str()).collect();
        names.sort();
        assert_eq!(names, ["fixe", "nom", "pays", "rien"]);
        let (g, m) = train(&d, "y");
        assert_eq!(g.nodes.len(), 6);
        assert!(matches!(m, Metrics::Regression { r2, .. } if r2 > 0.95), "{m:?}");
        // décochées à la main : plus signalées
        let all: Vec<String> = ["fixe", "nom", "pays", "rien"].map(String::from).into();
        assert!(plan(&d, &all, "y").unwrap().ignored.is_empty());
    }

    #[test]
    fn many_columns_stay_stable() {
        let header = (0..60).map(|j| format!("c{j}")).collect::<Vec<_>>().join(",") + ",y";
        // colonnes toutes liées entre elles : le cas le plus exigeant pour la vitesse
        let line = |i: usize| (0..60).map(|j| format!("{},", i * (j + 1))).collect::<String>() + &i.to_string();
        let d = info("forge_guide_wide.csv", &rows(&header, 120, line));
        let (_, m) = train(&d, "y");
        assert!(matches!(m, Metrics::Regression { r2, .. } if r2 > 0.95), "{m:?}");
    }

    #[test]
    fn a_target_that_cannot_be_learned_is_explained() {
        let line = |i: usize| format!("{i},{},5,{}", if i == 3 { String::new() } else { i.to_string() }, ["Paris", "Lyon"][i % 2]);
        let d = info("forge_guide_refused.csv", &rows("a,trou,fixe,ville", 20, line));
        for (target, part) in [("trou", "1 case vide "), ("fixe", "même valeur"), ("ville", "colonne de nombres")] {
            let e = plan(&d, &[], target).unwrap_err();
            assert!(e.contains(part), "{e}");
        }
        let all: Vec<String> = ["trou", "fixe", "ville"].map(String::from).into();
        assert!(plan(&d, &all, "a").unwrap_err().contains("Cochez"));
        let small = info("forge_guide_small.csv", "a,y\n1,2\n2,3\n");
        assert!(plan(&small, &[], "y").unwrap_err().contains("10 lignes"));
    }
}
