//! Les réponses possibles d'un modèle de classification, et comment les nommer. Un numéro
//! de classe ne veut rien dire tout seul : tout l'affichage passe par `Classes::label`.

use ml::metrics::classification::labels::is_binary;
use ml::model_selection::scoring::Scoring;
use ml::preprocessing::label::class_name;

/// Les classes de toute la cible, pas seulement celles des lignes d'apprentissage : une
/// classe garde ainsi sa place, donc sa couleur, d'un graphique et d'un modèle à l'autre.
/// Vide pour une régression.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Classes {
    /// Les numéros, triés ; puis, triés eux aussi, ceux qu'ajoute un fichier d'évaluation
    /// (voir `with_extra`). Quelconques pour une cible numérique (3, 7, 10) : ne jamais s'en
    /// servir comme indice, voir `position`.
    values: Vec<f32>,
    /// Cible texte : la classe `i` s'appelle `names[i]`. Vide pour une cible numérique.
    names: Vec<String>,
}

impl Classes {
    /// `values` : les étiquettes rencontrées, dans n'importe quel ordre.
    pub fn new(mut values: Vec<f32>, names: &[String]) -> Classes {
        if !names.is_empty() {
            values = (0..names.len()).map(|i| i as f32).collect();
        } else if !values.is_empty() && is_binary(&values) {
            values = vec![0.0, 1.0];
        }
        values.sort_by(f32::total_cmp);
        values.dedup();
        Classes { values, names: names.to_vec() }
    }

    /// Les mêmes, plus les classes de `seen` qui n'y sont pas, placées après : une classe
    /// connue garde sa place, donc sa couleur. Une cible nommée n'a pas d'autre classe que
    /// ses noms (le moteur refuse les autres) : elle reste telle quelle.
    pub fn with_extra(&self, seen: &[f32]) -> Classes {
        let mut extra: Vec<f32> = seen.iter().copied().filter(|c| !self.values.contains(c)).collect();
        if !self.names.is_empty() {
            extra.clear();
        }
        extra.sort_by(f32::total_cmp);
        extra.dedup();
        Classes { values: [&self.values[..], &extra].concat(), names: self.names.clone() }
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Une colonne de 0 et de 1 : la seule qui se lit « oui » ou « non ». Deux classes de
    /// texte (Paris, Lyon) n'en sont pas une.
    pub fn yes_no(&self) -> bool {
        self.names.is_empty() && !self.is_empty() && is_binary(&self.values)
    }

    /// Comment écrire cette classe : son nom, « oui » / « non », ou son numéro.
    pub fn label(&self, class: f32) -> String {
        if self.yes_no() {
            return if class > 0.5 { "oui" } else { "non" }.into();
        }
        class_name(&self.names, class).map_or_else(|| class.to_string(), str::to_string)
    }

    /// `label`, seule dans une case ou en grand : « Oui », « Non ».
    pub fn title(&self, class: f32) -> String {
        if self.yes_no() {
            return if class > 0.5 { "Oui" } else { "Non" }.into();
        }
        self.label(class)
    }

    /// Place de la classe dans la liste (couleur, forme, ligne d'un tableau).
    pub fn position(&self, class: f32) -> Option<usize> {
        self.values.iter().position(|c| *c == class)
    }

    /// Nom français d'une mesure. Précision, rappel et F1 sont ceux du « oui » pour un oui /
    /// non, et la moyenne des classes sinon, deux noms compris : aucun n'est le « oui ».
    pub fn scoring_label(&self, scoring: Scoring) -> String {
        if self.is_empty() || self.yes_no() {
            return crate::runner::scoring_label(scoring).into();
        }
        averaged(scoring).into()
    }
}

/// Nom d'une mesure moyennée sur les classes, chacune comptant autant.
pub fn averaged(scoring: Scoring) -> &'static str {
    match scoring {
        Scoring::Precision => "Précision moyenne",
        Scoring::Recall => "Rappel moyen",
        Scoring::F1 => "F1 moyen",
        other => crate::runner::scoring_label(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(names: &[&str]) -> Classes {
        Classes::new(Vec::new(), &names.iter().map(|n| n.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn only_a_numeric_0_1_target_is_read_as_yes_or_no() {
        // une seule des deux valeurs dans le fichier : c'est quand même un oui / non
        for c in [Classes::new(vec![1.0, 0.0, 1.0], &[]), Classes::new(vec![1.0], &[])] {
            assert!(c.yes_no() && c.values() == [0.0, 1.0]);
            assert_eq!((c.label(0.0).as_str(), c.label(1.0).as_str(), c.title(1.0).as_str()), ("non", "oui", "Oui"));
        }
        for c in [Classes::new(vec![0.0, 1.0, 2.0], &[]), named(&["Lyon", "Paris"]), Classes::new(vec![3.0, 7.0], &[])] {
            assert!(!c.yes_no());
            for v in c.values() {
                assert!(!["oui", "non"].contains(&c.label(*v).to_lowercase().as_str()), "{c:?}");
            }
        }
        assert!(!Classes::default().yes_no());
    }

    #[test]
    fn a_class_is_found_by_its_label_not_used_as_an_index() {
        let c = Classes::new(vec![10.0, 3.0, 7.0, 3.0], &[]);
        assert_eq!(c.values(), [3.0, 7.0, 10.0]);
        assert_eq!((c.position(10.0), c.position(0.0), c.label(10.0).as_str()), (Some(2), None, "10"));
        let c = named(&["lys", "rose", "tulipe"]);
        assert_eq!((c.position(2.0), c.label(2.0).as_str(), c.title(0.0).as_str()), (Some(2), "tulipe", "lys"));
    }

    #[test]
    fn extra_classes_come_after_the_known_ones() {
        let known = Classes::new(vec![10.0, 3.0, 7.0], &[]);
        let more = known.with_extra(&[5.0, 3.0, 12.0, 1.0, 5.0]);
        assert_eq!(more.values(), [3.0, 7.0, 10.0, 1.0, 5.0, 12.0]);
        assert_eq!((more.position(7.0), more.position(1.0)), (Some(1), Some(3)));
        assert_eq!(known.with_extra(&[7.0, 3.0]), known);
        // les noms restent : une cible nommée n'a pas d'autre classe que ses noms
        let named = Classes::new(vec![], &["lys".to_string(), "rose".to_string()]);
        assert_eq!(named.with_extra(&[1.0, 0.0]), named);
    }

    #[test]
    fn a_measure_says_which_class_it_is_about() {
        let f1 = |c: Classes| c.scoring_label(Scoring::F1);
        assert_eq!(f1(Classes::new(vec![0.0, 1.0], &[])), "F1");
        // deux noms : aucun n'est le « oui », c'est la moyenne des deux
        assert_eq!(f1(named(&["Lyon", "Paris"])), "F1 moyen");
        assert_eq!(f1(named(&["a", "b", "c"])), "F1 moyen");
        assert_eq!(f1(Classes::new(vec![0.0, 2.0], &[])), "F1 moyen");
        assert_eq!(named(&["a", "b", "c"]).scoring_label(Scoring::Accuracy), "Bonnes réponses");
        assert_eq!(Classes::default().scoring_label(Scoring::R2), "Part expliquée (R²)");
    }
}
