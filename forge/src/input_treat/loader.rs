use crate::{
    error::error::ForgeError,
    input_treat::dataset::{Dataset, TextColumn},
};

// Séparateur le plus fréquent dans la ligne d'en-tête.
// Les caractères entre guillemets doubles ne comptent pas ("prix, en €" est un seul nom).
// Comme le lecteur csv : un guillemet n'ouvre une zone entre guillemets qu'en début
// de champ (début de ligne ou juste après , ; ou tabulation, espaces ignorés).
// Dans la zone, "" est un guillemet échappé et un guillemet seul la referme.
// Un guillemet au milieu d'un nom (pouce";prix) reste un caractère ordinaire.
// Si la ligne se termine dans une zone jamais refermée, on compte tous les
// séparateurs, guillemets compris (filet de sécurité).
fn detect_separator(header: &str) -> u8 {
    let (mut virg, mut point_virg, mut tab) = (0, 0, 0);
    let mut in_quotes = false;
    // vrai tant que le champ courant ne contient que des espaces
    let mut field_start = true;
    let mut chars = header.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                } else {
                    in_quotes = false;
                }
            }
            continue;
        }
        match c {
            '"' if field_start => {
                in_quotes = true;
                field_start = false;
            }
            ',' => {
                virg += 1;
                field_start = true;
            }
            ';' => {
                point_virg += 1;
                field_start = true;
            }
            '\t' => {
                tab += 1;
                field_start = true;
            }
            ' ' => {}
            _ => field_start = false,
        }
    }

    if in_quotes {
        virg = header.matches(',').count();
        point_virg = header.matches(';').count();
        tab = header.matches('\t').count();
    }

    if virg > point_virg && virg > tab {
        b','
    } else if point_virg > virg && point_virg > tab {
        b';'
    } else if tab > point_virg && tab > virg {
        b'\t'
    } else {
        b','
    }
}

// Lit une cellule numérique.
// Dans un fichier séparé par des points-virgules (fichier « à la française »),
// une virgule décimale est acceptée : "300,5" -> 300.5, seulement s'il y a une
// seule virgule et aucun point ("1.5", "2e3" restent lus normalement).
// Conséquences assumées dans un fichier ';' :
// - "1,000" est lu 1.0 (virgule décimale, pas séparateur de milliers) ;
// - une catégorie notée "1,5" est lue 1.5 (la colonne peut devenir numérique).
// "1.000,5" ou "1,2,3" restent du texte.
// Avec la virgule ou la tabulation comme séparateur, la virgule décimale n'est
// pas acceptée : "300,5" ou "1,000" restent du texte.
fn parse_number(field: &str, separator: u8) -> Option<f32> {
    if let Ok(v) = field.parse::<f32>() {
        return Some(v);
    }
    if separator == b';' && field.matches(',').count() == 1 && !field.contains('.') {
        return field.replace(',', ".").parse::<f32>().ok();
    }
    None
}

// Lit un CSV en mémoire.
//
// Chaque colonne est typée à partir de toutes ses cellules :
// - colonne numérique : toutes les cellules non vides se lisent comme des f32
//   (virgule décimale acceptée seulement si le séparateur est le point-virgule,
//   voir parse_number).
//   Une cellule vide devient NaN (l'imputer s'appuie dessus).
// - colonne texte : au moins une cellule non vide ne se lit pas comme un f32.
//   Elle part dans `text_columns`, cellules nettoyées (trim). Une cellule vide
//   devient la chaîne vide "" : c'est la valeur "manquante" d'une colonne texte
//   (voir dataset::MISSING_TEXT). Le OneHotEncoder ne l'apprend jamais comme
//   catégorie, elle donne donc une ligne de zéros.
pub fn parse_csv(content: &str) -> Result<Dataset, ForgeError> {
    let first_line = content.lines().next().ok_or(ForgeError::EmptyData {
        context: "parse_csv",
    })?;
    let separator = detect_separator(first_line);
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(separator)
        .flexible(true)
        .from_reader(content.as_bytes());
    let headers: Vec<String> = rdr
        .headers()?
        .iter()
        .map(|h| h.trim_start_matches('\u{feff}').trim().to_string())
        .collect();

    // 1. Lire toutes les cellules en texte (il faut tout voir pour typer une colonne)
    let mut records: Vec<Vec<String>> = Vec::new();
    for result in rdr.records() {
        let record = result?;
        if record.len() != headers.len() {
            return Err(ForgeError::LengthMismatch {
                context: "parse_csv : row and header are not the same length",
                left: record.len(),
                right: headers.len(),
            });
        }
        records.push(record.iter().map(|field| field.trim().to_string()).collect());
    }

    // 2. Une colonne est texte si une de ses cellules non vides n'est pas un nombre
    let is_text: Vec<bool> = (0..headers.len())
        .map(|column| {
            records.iter().any(|record| {
                let field = &record[column];
                !field.is_empty() && parse_number(field, separator).is_none()
            })
        })
        .collect();

    // 3. Répartir les colonnes : numériques dans rows, texte dans text_columns
    let mut numeric_headers: Vec<String> = Vec::new();
    let mut text_columns: Vec<TextColumn> = Vec::new();
    for (column, name) in headers.iter().enumerate() {
        if is_text[column] {
            let values = records.iter().map(|record| record[column].clone()).collect();
            text_columns.push(TextColumn::new(name.clone(), values));
        } else {
            numeric_headers.push(name.clone());
        }
    }

    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(records.len());
    for record in &records {
        let mut row: Vec<f32> = Vec::with_capacity(numeric_headers.len());
        for (column, field) in record.iter().enumerate() {
            if is_text[column] {
                continue;
            }
            // déjà vérifié à l'étape 2 : la conversion ne peut pas échouer
            let value: f32 = if field.is_empty() {
                f32::NAN
            } else {
                parse_number(field, separator).unwrap_or(f32::NAN)
            };
            row.push(value);
        }
        rows.push(row);
    }

    Dataset::with_text_columns(numeric_headers, rows, text_columns)
}

pub fn load_csv(path: &str) -> Result<Dataset, ForgeError> {
    let content = std::fs::read_to_string(path)?;
    parse_csv(&content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input_treat::dataset::MISSING_TEXT;

    // ---------- detect_separator ----------

    #[test]
    fn detect_separator_comma() {
        assert_eq!(detect_separator("a,b,y"), b',');
    }

    #[test]
    fn detect_separator_semicolon() {
        assert_eq!(detect_separator("a;b;y"), b';');
    }

    #[test]
    fn detect_separator_tab() {
        assert_eq!(detect_separator("a\tb\ty"), b'\t');
    }

    #[test]
    fn detect_separator_single_column_defaults_to_comma() {
        assert_eq!(detect_separator("prix"), b',');
    }

    #[test]
    fn detect_separator_most_frequent_wins() {
        // un nom contient une virgule, mais le séparateur est le point-virgule
        assert_eq!(
            detect_separator("surface (m2, habitable);chambres;prix"),
            b';'
        );
    }

    // ---------- parse_csv : cas valides ----------

    #[test]
    fn parse_csv_comma() {
        let ds = parse_csv("a,b,y\n1,2,3\n4,5,6").unwrap();

        assert_eq!(ds.headers(), &["a", "b", "y"]);
        assert_eq!(ds.n_row(), 2);
        assert_eq!(ds.rows()[1], vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn parse_csv_semicolon_gives_same_result() {
        let ds = parse_csv("a;b;y\n1;2;3\n4;5;6").unwrap();

        assert_eq!(ds.headers(), &["a", "b", "y"]);
        assert_eq!(ds.rows()[1], vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn parse_csv_tab_gives_same_result() {
        let ds = parse_csv("a\tb\ty\n1\t2\t3\n4\t5\t6").unwrap();

        assert_eq!(ds.headers(), &["a", "b", "y"]);
        assert_eq!(ds.rows()[1], vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn parse_csv_trims_spaces() {
        let ds = parse_csv(" a , b \n 1 , 2 ").unwrap();

        assert_eq!(ds.headers(), &["a", "b"]);
        assert_eq!(ds.rows()[0], vec![1.0, 2.0]);
    }

    #[test]
    fn parse_csv_removes_excel_bom() {
        let ds = parse_csv("\u{feff}surface,prix\n50,150").unwrap();

        assert_eq!(ds.headers()[0], "surface");
        assert!(ds.column("surface").is_ok());
    }

    #[test]
    fn parse_csv_reads_decimals_and_negatives() {
        let ds = parse_csv("a,y\n-1.5,2e3").unwrap();

        assert_eq!(ds.rows()[0], vec![-1.5, 2000.0]);
    }

    // ---------- parse_csv : erreurs ----------

    #[test]
    fn parse_csv_empty_text_returns_error() {
        let result = parse_csv("");

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn parse_csv_header_only_returns_error() {
        let result = parse_csv("a,b,y\n");

        assert!(matches!(result, Err(ForgeError::EmptyData { .. })));
    }

    #[test]
    fn parse_csv_non_numeric_value_makes_a_text_column() {
        // "x" n'est pas un nombre : la colonne b devient une colonne texte
        // (avant le one-hot, c'était une erreur de lecture)
        let ds = parse_csv("a,b\n1,2\n3,x").unwrap();

        assert_eq!(ds.headers(), &["a"]);
        assert_eq!(ds.rows(), &[vec![1.0], vec![3.0]]);
        assert_eq!(ds.text_column("b").unwrap().values(), &["2", "x"]);
    }

    #[test]
    fn parse_csv_row_too_short_returns_error() {
        let result = parse_csv("a,b,y\n1,2,3\n4,5");

        assert!(matches!(
            result,
            Err(ForgeError::LengthMismatch {
                left: 2,
                right: 3,
                ..
            })
        ));
    }

    // ---------- parse_csv : colonnes texte ----------

    #[test]
    fn parse_csv_mixed_numeric_and_text_columns() {
        let ds = parse_csv("surface,ville,prix\n50,Paris,300\n80,Lyon,250\n30,Paris,200").unwrap();

        assert_eq!(ds.headers(), &["surface", "prix"]);
        assert_eq!(
            ds.rows(),
            &[vec![50.0, 300.0], vec![80.0, 250.0], vec![30.0, 200.0]]
        );
        assert_eq!(ds.text_columns().len(), 1);
        assert_eq!(
            ds.text_column("ville").unwrap().values(),
            &["Paris", "Lyon", "Paris"]
        );
    }

    #[test]
    fn parse_csv_text_columns_keep_file_order() {
        let ds = parse_csv("couleur,a,ville\nbleu,1,Paris\nrouge,2,Lyon").unwrap();

        let names: Vec<&str> = ds.text_columns().iter().map(|t| t.name()).collect();
        assert_eq!(names, vec!["couleur", "ville"]);
        assert_eq!(ds.headers(), &["a"]);
    }

    #[test]
    fn parse_csv_empty_text_cell_becomes_missing_text() {
        let ds = parse_csv("a,ville\n1,Paris\n2,\n3,Lyon").unwrap();

        assert_eq!(
            ds.text_column("ville").unwrap().values(),
            &["Paris", MISSING_TEXT, "Lyon"]
        );
    }

    #[test]
    fn parse_csv_empty_numeric_cell_is_still_nan_next_to_text() {
        let ds = parse_csv("a,ville\n1,Paris\n,Lyon").unwrap();

        assert_eq!(ds.headers(), &["a"]);
        assert_eq!(ds.rows()[0], vec![1.0]);
        assert!(ds.rows()[1][0].is_nan());
        assert_eq!(ds.text_column("ville").unwrap().values(), &["Paris", "Lyon"]);
    }

    #[test]
    fn parse_csv_only_text_columns() {
        let ds = parse_csv("ville,couleur\nParis,bleu\nLyon,rouge\nNice,vert").unwrap();

        assert_eq!(ds.n_cols(), 0);
        assert!(ds.headers().is_empty());
        assert_eq!(ds.n_row(), 3);
        assert!(ds.rows().iter().all(|r| r.is_empty()));
        assert_eq!(ds.text_columns().len(), 2);
    }

    #[test]
    fn parse_csv_one_text_value_makes_whole_column_text() {
        // une seule valeur non numérique en fin de colonne : tout passe en texte
        let ds = parse_csv("a,b\n1,10\n2,20\n3,20\n4,abc").unwrap();

        assert_eq!(ds.headers(), &["a"]);
        assert_eq!(
            ds.text_column("b").unwrap().values(),
            &["10", "20", "20", "abc"]
        );
    }

    #[test]
    fn parse_csv_text_cells_are_trimmed() {
        let ds = parse_csv("a,ville\n1,  Paris \n2, Lyon").unwrap();

        assert_eq!(ds.text_column("ville").unwrap().values(), &["Paris", "Lyon"]);
    }

    #[test]
    fn parse_csv_semicolon_with_text() {
        let ds = parse_csv("a;ville;y\n1;Paris;3\n4;Lyon;6").unwrap();

        assert_eq!(ds.headers(), &["a", "y"]);
        assert_eq!(ds.rows()[1], vec![4.0, 6.0]);
        assert_eq!(ds.text_column("ville").unwrap().values(), &["Paris", "Lyon"]);
    }

    #[test]
    fn parse_csv_tab_with_text() {
        let ds = parse_csv("a\tville\ty\n1\tParis\t3\n4\tLyon\t6").unwrap();

        assert_eq!(ds.headers(), &["a", "y"]);
        assert_eq!(ds.rows()[1], vec![4.0, 6.0]);
        assert_eq!(ds.text_column("ville").unwrap().values(), &["Paris", "Lyon"]);
    }

    #[test]
    fn parse_csv_bom_on_text_header() {
        let ds = parse_csv("\u{feff}ville,prix\nParis,150\nLyon,120").unwrap();

        assert_eq!(ds.headers(), &["prix"]);
        assert_eq!(ds.text_columns()[0].name(), "ville");
        assert!(ds.text_column("ville").is_ok());
    }

    #[test]
    fn parse_csv_row_too_short_with_text_returns_error() {
        let result = parse_csv("a,ville\n1,Paris\n2");

        assert!(matches!(
            result,
            Err(ForgeError::LengthMismatch {
                left: 1,
                right: 2,
                ..
            })
        ));
    }

    #[test]
    fn parse_csv_row_too_long_returns_error() {
        let result = parse_csv("a,ville\n1,Paris,x");

        assert!(matches!(
            result,
            Err(ForgeError::LengthMismatch {
                left: 3,
                right: 2,
                ..
            })
        ));
    }

    #[test]
    fn parse_csv_duplicate_header_text_and_numeric_returns_error() {
        // même nom pour une colonne numérique et une colonne texte
        let result = parse_csv("a,a\n1,x");

        assert!(matches!(
            result,
            Err(ForgeError::DuplicateColumn { ref name, .. }) if name == "a"
        ));
    }

    // ---------- detect_separator : guillemets ----------

    #[test]
    fn detect_separator_ignores_commas_inside_quotes() {
        assert_eq!(detect_separator("\"a,b\";c;d"), b';');
    }

    #[test]
    fn detect_separator_ignores_semicolons_inside_quotes() {
        assert_eq!(detect_separator("\"a;b;c\",d,e"), b',');
    }

    #[test]
    fn detect_separator_doubled_quote_keeps_state() {
        // "a""b,c" est un seul nom : la virgule interne ne compte pas
        assert_eq!(detect_separator("\"a\"\"b,c\";d;e"), b';');
    }

    // ---------- parse_number ----------

    #[test]
    fn parse_number_decimal_comma_only_with_semicolon() {
        assert_eq!(parse_number("300,5", b';'), Some(300.5));
        assert_eq!(parse_number("-1,25", b';'), Some(-1.25));
        assert_eq!(parse_number("300,5", b'\t'), None);
    }

    #[test]
    fn parse_number_decimal_comma_refused_with_comma_separator() {
        assert_eq!(parse_number("300,5", b','), None);
    }

    #[test]
    fn parse_number_normal_values_still_parse() {
        assert_eq!(parse_number("1.5", b';'), Some(1.5));
        assert_eq!(parse_number("2e3", b';'), Some(2000.0));
        assert_eq!(parse_number("-4", b','), Some(-4.0));
    }

    #[test]
    fn parse_number_several_commas_or_thousand_separator_is_not_a_number() {
        assert_eq!(parse_number("1,2,3", b';'), None);
        assert_eq!(parse_number("1.000,5", b';'), None);
        assert_eq!(parse_number("abc", b';'), None);
    }

    // ---------- parse_csv : virgule décimale ----------

    #[test]
    fn parse_csv_semicolon_reads_decimal_comma() {
        let ds = parse_csv("surface;prix\n50,5;300,5\n-1,25;2e3\n1.5;").unwrap();

        assert_eq!(ds.headers(), &["surface", "prix"]);
        assert!(ds.text_columns().is_empty());
        assert_eq!(ds.rows()[0], vec![50.5, 300.5]);
        assert_eq!(ds.rows()[1], vec![-1.25, 2000.0]);
        assert_eq!(ds.rows()[2][0], 1.5);
        // case vide : toujours NaN
        assert!(ds.rows()[2][1].is_nan());
    }

    #[test]
    fn parse_csv_tab_keeps_decimal_comma_as_text() {
        let ds = parse_csv("a\ty\n300,5\t1\n2\t3").unwrap();

        assert_eq!(ds.headers(), &["y"]);
        assert_eq!(ds.text_column("a").unwrap().values(), &["300,5", "2"]);
    }

    #[test]
    fn parse_csv_comma_separator_quoted_decimal_comma_stays_text() {
        let ds = parse_csv("a,prix\n1,\"300,5\"\n2,\"120,0\"").unwrap();

        assert_eq!(ds.headers(), &["a"]);
        assert_eq!(ds.text_column("prix").unwrap().values(), &["300,5", "120,0"]);
    }

    #[test]
    fn parse_csv_ambiguous_commas_stay_text_with_original_strings() {
        let ds = parse_csv("a;b;c\n1;1,2,3;1.000,5\n2;4;7").unwrap();

        assert_eq!(ds.headers(), &["a"]);
        assert_eq!(ds.text_column("b").unwrap().values(), &["1,2,3", "4"]);
        assert_eq!(ds.text_column("c").unwrap().values(), &["1.000,5", "7"]);
    }

    #[test]
    fn parse_csv_text_column_keeps_decimal_comma_strings() {
        // la colonne est texte à cause de "abc" : "300,5" reste tel quel, pas "300.5"
        let ds = parse_csv("a;b\n1;300,5\n2;abc\n3;").unwrap();

        assert_eq!(
            ds.text_column("b").unwrap().values(),
            &["300,5", "abc", MISSING_TEXT]
        );
    }

    #[test]
    fn parse_csv_quoted_header_with_separator_inside() {
        let ds = parse_csv("\"prix, en €\";surface\n300,5;50\n200;40").unwrap();

        assert_eq!(ds.headers(), &["prix, en €", "surface"]);
        assert_eq!(ds.rows(), &[vec![300.5, 50.0], vec![200.0, 40.0]]);
    }

    // ---------- detect_separator : règle des guillemets du lecteur csv ----------

    #[test]
    fn detect_separator_mid_field_quote_is_literal() {
        // le guillemet n'est pas en début de champ : il n'ouvre rien
        assert_eq!(detect_separator("pouce\";prix;y"), b';');
        assert_eq!(detect_separator("a\"b,c,d;e"), b',');
    }

    #[test]
    fn detect_separator_unclosed_quote_falls_back_to_raw_counts() {
        // jamais refermé : on compte tout (2 ; contre 1 ,), sinon on aurait 0/0/0 -> ','
        assert_eq!(detect_separator("\"a;b;c,d"), b';');
        assert_eq!(detect_separator("x;\"a,b,c"), b',');
    }

    #[test]
    fn detect_separator_escaped_quote_inside_quotes() {
        assert_eq!(detect_separator("\"a\"\"b\",c"), b',');
        // "x"";y;z" est un seul nom : si "" refermait la zone, les ; compteraient
        assert_eq!(detect_separator("\"x\"\";y;z\",a"), b',');
    }

    #[test]
    fn detect_separator_spaces_before_opening_quote() {
        // l'espace est ignoré : le guillemet ouvre bien une zone, ; ne compte pas
        assert_eq!(detect_separator("a, \"b;c;d\""), b',');
        assert_eq!(detect_separator("  \"a,b,c\";d"), b';');
    }

    #[test]
    fn detect_separator_quote_after_tab_opens_a_zone() {
        assert_eq!(detect_separator("a\t\"b,c,d\"\te"), b'\t');
    }

    #[test]
    fn parse_csv_mid_field_quote_in_header_is_kept() {
        let ds = parse_csv("pouce\";prix;y\n1;2;3").unwrap();

        assert_eq!(ds.headers(), &["pouce\"", "prix", "y"]);
        assert_eq!(ds.rows(), &[vec![1.0, 2.0, 3.0]]);
        assert!(ds.text_columns().is_empty());
    }

    // ---------- parse_csv : virgule selon le séparateur ----------

    #[test]
    fn parse_csv_tab_thousands_and_decimal_comma_stay_text() {
        let ds = parse_csv("a\ty\n1,000\t1\n300,5\t2").unwrap();

        assert_eq!(ds.headers(), &["y"]);
        assert_eq!(ds.text_column("a").unwrap().values(), &["1,000", "300,5"]);
    }

    #[test]
    fn parse_csv_comma_quoted_thousands_and_decimal_comma_stay_text() {
        let ds = parse_csv("a,y\n\"1,000\",1\n\"300,5\",2").unwrap();

        assert_eq!(ds.headers(), &["y"]);
        assert_eq!(ds.rows(), &[vec![1.0], vec![2.0]]);
        assert_eq!(ds.text_column("a").unwrap().values(), &["1,000", "300,5"]);
    }

    #[test]
    fn parse_csv_semicolon_reads_one_comma_as_decimal() {
        // "1,000" est lu 1.0 dans un fichier ';' (comportement documenté)
        let ds = parse_csv("a;y\n300,5;1\n1,000;2").unwrap();

        assert_eq!(ds.headers(), &["a", "y"]);
        assert_eq!(ds.rows(), &[vec![300.5, 1.0], vec![1.0, 2.0]]);
        assert!(ds.text_columns().is_empty());
    }

    #[test]
    fn parse_csv_semicolon_thousands_with_decimal_comma_stays_text() {
        let ds = parse_csv("a;y\n1.000,5;1\n1,2,3;2\n4;3").unwrap();

        assert_eq!(ds.headers(), &["y"]);
        assert_eq!(ds.text_column("a").unwrap().values(), &["1.000,5", "1,2,3", "4"]);
    }

    // ---------- load_csv ----------

    #[test]
    fn load_csv_missing_file_returns_io_error() {
        let result = load_csv("ce/fichier/n_existe/pas.csv");

        assert!(matches!(result, Err(ForgeError::Io(_))));
    }
}
