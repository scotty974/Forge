//! Nombres à la française : virgule décimale, espace pour les milliers.

const NBSP: char = '\u{a0}';

fn group(int_part: &str) -> String {
    let (sign, digits) = match int_part.strip_prefix('-') {
        Some(d) => ("−", d),
        None => ("", int_part),
    };
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(NBSP);
        }
        out.push(c);
    }
    format!("{sign}{out}")
}

/// `num(1234.567, 2)` → « 1 234,57 »
pub fn num(x: f32, decimals: usize) -> String {
    if !x.is_finite() {
        return "—".into();
    }
    let s = format!("{x:.decimals$}");
    match s.split_once('.') {
        Some((i, d)) => format!("{},{d}", group(i)),
        None => group(&s),
    }
}

/// `int(2000)` → « 2 000 »
pub fn int(n: usize) -> String {
    group(&n.to_string())
}

/// « 1 combinaison », « 9 combinaisons »
pub fn count(n: usize, noun: &str) -> String {
    format!("{} {noun}{}", int(n), if n > 1 { "s" } else { "" })
}

/// Comme `num`, mais toujours court : moins de décimales pour les grandes
/// valeurs, puis la notation scientifique (« 2,51e9 »).
pub fn compact(x: f32, decimals: usize) -> String {
    match x.abs() {
        a if a >= 1e6 && a.is_finite() => format!("{x:.2e}").replace('.', ","),
        a if a >= 1e4 => num(x, 0),
        _ => num(x, decimals),
    }
}

/// Au plus `max` caractères, la fin remplacée par « … ».
pub fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max.saturating_sub(1)).collect::<String>().trim_end())
    }
}

/// Première lettre en minuscule, pour citer un libellé dans une phrase ; les
/// sigles (« F1 ») ne changent pas.
pub fn lower_first(s: &str) -> String {
    let mut chars = s.chars();
    match (chars.next(), chars.clone().next()) {
        (Some(first), Some(second)) if second.is_lowercase() => first.to_lowercase().chain(chars).collect(),
        _ => s.to_string(),
    }
}

/// Nombre court, sans zéros inutiles : 0.01 → « 0,01 », 1e-6 → « 1e-6 ».
pub fn short(x: f32) -> String {
    if x != 0.0 && x.abs() < 1e-3 {
        let exp = x.abs().log10().floor() as i32;
        let mant = x / 10f32.powi(exp);
        if (mant - mant.round()).abs() < 1e-3 {
            return format!("{}e{exp}", mant.round());
        }
    }
    let s = format!("{x:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.replace('.', ",")
}

/// Comme `short`, mais sans perte : si l'arrondi de `short` changerait la valeur
/// relue, écrit la forme la plus courte qui redonne exactement `x` (« 1,5e-6 »).
pub fn exact(x: f32) -> String {
    let s = short(x);
    if parse(&s) == Some(x) { s } else { format!("{x:e}").replace('.', ",") }
}

/// Lecture tolérante : accepte la virgule décimale et les espaces.
pub fn parse(s: &str) -> Option<f32> {
    let cleaned: String = s.chars().filter(|c| !c.is_whitespace() && *c != NBSP).collect();
    cleaned.replace(',', ".").parse().ok()
}

/// Lit une liste de valeurs à essayer (« Optimiser les paramètres »).
///
/// - Avec au moins un point-virgule, les valeurs sont séparées par `;` et la
///   virgule est décimale : « 0,01 ; 0,1 ; 1 ». Une valeur ne peut alors pas
///   contenir d'espace (« 1 000 » est refusé).
/// - Sans point-virgule, la virgule et les espaces séparent les valeurs et le
///   point est décimal : « 0.01, 0.1, 1 » ou « 0.01 0.1 1 ». « 0,5 » y vaut
///   donc deux valeurs, 0 et 5.
///
/// Les cases vides (« 1 ;; 2 », virgule finale) sont ignorées ; une valeur en
/// double n'est gardée qu'une fois. Erreur : le premier morceau illisible.
pub fn parse_list(s: &str) -> Result<Vec<f32>, String> {
    parse_tokens(s, |t| t.parse::<f32>().ok().filter(|v| v.is_finite()).ok_or("n'est pas un nombre"))
}

/// Comme `parse_list`, pour des nombres entiers positifs (passes, voisins).
/// Lus en `f64`, exact pour tous les entiers acceptés (un `f32` ne l'est que jusqu'à 2^24).
pub fn parse_int_list(s: &str) -> Result<Vec<usize>, String> {
    parse_tokens(s, |t| {
        let v = t.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or("n'est pas un nombre")?;
        if v < 0.0 || v.fract() != 0.0 || v > u32::MAX as f64 {
            return Err("n'est pas un nombre entier");
        }
        Ok(v as usize)
    })
}

/// Découpe une liste (règles de `parse_list`) et lit chaque morceau, le point
/// servant de décimale ; `read` renvoie ce qui ne va pas dans le morceau.
fn parse_tokens<T: PartialEq>(s: &str, read: impl Fn(&str) -> Result<T, &'static str>) -> Result<Vec<T>, String> {
    let s = s.replace(NBSP, " ");
    let tokens: Vec<String> = if s.contains(';') {
        s.split(';').map(|t| t.trim().replace(',', ".")).collect()
    } else {
        s.split(|c: char| c == ',' || c.is_whitespace()).map(str::to_string).collect()
    };
    let mut out = Vec::new();
    for t in tokens.iter().filter(|t| !t.is_empty()) {
        let v = read(t).map_err(|why| format!("« {} » {why}", t.replace('.', ",")))?;
        if !out.contains(&v) {
            out.push(v);
        }
    }
    Ok(out)
}

/// Écrit une liste pour la saisie : « 0,005 ; 0,01 ; 0,05 » (relue par `parse_list`).
/// Une valeur décimale seule garde un point-virgule final (« 1,5 ; ») : sans lui,
/// sa virgule serait relue comme un séparateur.
pub fn list(values: &[f32]) -> String {
    let s = values.iter().map(|v| exact(*v)).collect::<Vec<_>>().join(" ; ");
    if values.len() == 1 && s.contains(',') { s + " ;" } else { s }
}

/// Écrit une liste d'entiers pour la saisie : « 1 ; 3 ; 5 » (sans espace des milliers).
pub fn int_list(values: &[usize]) -> String {
    values.iter().map(usize::to_string).collect::<Vec<_>>().join(" ; ")
}

pub fn duration_ms(d: std::time::Duration) -> String {
    let ms = d.as_secs_f32() * 1000.0;
    if ms >= 1000.0 {
        format!("{} s", num(ms / 1000.0, 2))
    } else if ms >= 100.0 {
        format!("{} ms", num(ms, 0))
    } else {
        format!("{} ms", num(ms, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_like_the_mockups() {
        assert_eq!(num(0.98612, 3), "0,986");
        assert_eq!(int(2000), "2\u{a0}000");
        assert_eq!(int(50_000), "50\u{a0}000");
        assert_eq!(num(-25.81, 1), "−25,8");
        assert_eq!(short(0.01), "0,01");
        assert_eq!(short(1e-6), "1e-6");
        assert_eq!(parse("0,5"), Some(0.5));
        assert_eq!(parse("1e-6"), Some(1e-6));
    }

    #[test]
    fn parse_list_semicolon_mode_uses_decimal_comma() {
        assert_eq!(parse_list("0,01 ; 0,1 ; 1"), Ok(vec![0.01, 0.1, 1.0]));
        assert_eq!(parse_list("0.5;2"), Ok(vec![0.5, 2.0]));
        assert!(parse_list("1 000 ; 2").is_err());
    }

    #[test]
    fn parse_list_comma_mode_uses_decimal_point() {
        assert_eq!(parse_list("0.01, 0.1, 1"), Ok(vec![0.01, 0.1, 1.0]));
        assert_eq!(parse_list("0.01 0.1  1,"), Ok(vec![0.01, 0.1, 1.0]));
        assert_eq!(parse_list("0,5"), Ok(vec![0.0, 5.0]));
        assert_eq!(parse_list(""), Ok(vec![]));
        assert!(parse_list("0.1, abc").is_err());
    }

    #[test]
    fn counts_agree_and_large_values_stay_short() {
        assert_eq!(count(1, "combinaison"), "1 combinaison");
        assert_eq!(count(9, "combinaison"), "9 combinaisons");
        assert_eq!(compact(2.4152, 3), "2,415");
        assert_eq!(compact(12_345.678, 3), "12\u{a0}346");
        assert_eq!(compact(2_512_345_600.0, 3), "2,51e9");
        assert_eq!(compact(-1.5e30, 1), "-1,50e30");
        assert_eq!(compact(f32::INFINITY, 1), "—");
        assert_eq!(lower_first("Part expliquée (R²)"), "part expliquée (R²)");
        assert_eq!(lower_first("Écart moyen (MAE)"), "écart moyen (MAE)");
        assert_eq!(lower_first("F1"), "F1");
    }

    #[test]
    fn list_round_trips() {
        let v = vec![0.005, 0.01, 1e-6, 10.0];
        assert_eq!(list(&v), "0,005 ; 0,01 ; 1e-6 ; 10");
        assert_eq!(parse_list(&list(&v)), Ok(v));
        // plus de 6 décimales : `short` arrondirait 0,0000015 à 0,000002
        let v = vec![0.0000015, 1.5e-7, 0.12345678, 1234.5678];
        assert_eq!(parse_list(&list(&v)), Ok(v));
        assert_eq!(parse_int_list(&int_list(&[1, 3, 1000])), Ok(vec![1, 3, 1000]));
        assert!(parse_int_list("1 ; 2,5").is_err());
        assert_eq!(parse_int_list("3, 3, 5"), Ok(vec![3, 5]));
    }

    // ---------- listes de valeurs : cas limites ----------

    #[test]
    fn parse_list_refuses_non_finite_values() {
        for s in ["NaN", "nan ; 1", "inf", "-inf ; 1", "infinity", "1e39", "0.1, 1e39"] {
            let e = parse_list(s).unwrap_err();
            assert!(e.ends_with("n'est pas un nombre"), "{s} : {e}");
        }
    }

    #[test]
    fn parse_list_ignores_empty_cells_and_reads_negatives() {
        assert_eq!(parse_list("1 ;; 2"), Ok(vec![1.0, 2.0]));
        assert_eq!(parse_list(" ; 1 ; "), Ok(vec![1.0]));
        assert_eq!(parse_list(",, 1 ,"), Ok(vec![1.0]));
        assert_eq!(parse_list(" ;; "), Ok(vec![]));
        // le signe est lu ici ; c'est le réglage qui le refuse ensuite
        assert_eq!(parse_list("-1,5 ; 2"), Ok(vec![-1.5, 2.0]));
        assert!(parse_int_list("-1 ; 2").is_err());
    }

    #[test]
    fn parse_list_treats_tabs_newlines_and_nbsp_as_spaces() {
        let v = Ok(vec![0.01, 0.1, 1.0]);
        assert_eq!(parse_list("0.01\t0.1\n1"), v);
        assert_eq!(parse_list("0.01\u{a0}0.1\u{a0}\u{a0}1"), v);
        assert_eq!(parse_list("0,01\u{a0};\u{a0}0,1\t;\t1"), v);
        // avec un point-virgule, une valeur ne contient pas d'espace, même insécable
        assert!(parse_list("1\u{a0}000 ; 2").is_err());
        assert!(parse_int_list("1\u{a0}000 ; 2").is_err());
    }

    #[test]
    fn parse_list_names_the_unreadable_piece_and_drops_duplicates() {
        assert_eq!(parse_list("0,1 ; abc ; xyz"), Err("« abc » n'est pas un nombre".into()));
        assert_eq!(parse_list("0,1 ; 0.10 ; 1e-1 ; 2"), Ok(vec![0.1, 2.0]));
        assert_eq!(parse_int_list("1 ; 2,5"), Err("« 2,5 » n'est pas un nombre entier".into()));
    }

    #[test]
    fn parse_int_list_keeps_integers_up_to_f32_precision_and_refuses_huge_ones() {
        assert_eq!(parse_int_list("16777215 ; 16777216"), Ok(vec![16_777_215, 16_777_216]));
        assert!(parse_int_list("1e30").is_err());
        assert!(parse_int_list("99999999999").is_err());
    }

    #[test]
    fn parse_int_list_never_silently_changes_an_integer() {
        // accepté tel quel ou refusé, mais jamais remplacé par un autre entier
        if let Ok(v) = parse_int_list("16777217") {
            assert_eq!(v, vec![16_777_217]);
        }
    }

    #[test]
    fn exact_is_read_back_unchanged_over_the_f32_range() {
        for x in [f32::MIN_POSITIVE, 1e-45, f32::MAX, 0.1 + 0.2, 1.0 / 3.0, 9.999e-4, 1e-3, 16_777_216.0, 0.0] {
            assert_eq!(parse(&exact(x)), Some(x), "{x:e} écrit « {} »", exact(x));
            assert_eq!(parse_list(&format!("{} ; ", exact(x))), Ok(vec![x]));
        }
    }
}
