use std::error::Error;

use crate::{error::error::ForgeError, input_treat::dataset::Dataset};

fn detect_separator(header: &str) -> u8 {
    let virg = header.matches(',').count();
    let point_virg = header.matches(";").count();
    let tab = header.matches('\t').count();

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
pub fn parse_csv(content: &str) -> Result<Dataset, ForgeError> {
    let first_line = content.lines().next().ok_or(ForgeError::EmptyData {
        context: "parse_csv",
    })?;
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(detect_separator(first_line))
        .flexible(true)
        .from_reader(content.as_bytes());
    let headers = rdr
        .headers()?
        .iter()
        .map(|h| h.trim_start_matches('\u{feff}').trim().to_string())
        .collect();

    let mut rows: Vec<Vec<f32>> = Vec::new();

    for (i, result) in rdr.records().enumerate() {
        let record = result?;
        let line = i + 2;

        let mut row: Vec<f32> = Vec::with_capacity(record.len());
        for (column, field) in record.iter().enumerate() {
            // Conversion texte -> nombre, avec la position en cas d'erreur
            let value: f32 = if field.trim().is_empty() {
                f32::NAN
            } else {
                field.trim().parse().map_err(|_| ForgeError::Parse {
                    line,
                    column,
                    value: field.to_string(),
                })?
            };
            row.push(value);
        }
        rows.push(row);
    }

    Dataset::new(headers, rows)
}

pub fn load_csv(path: &str) -> Result<Dataset, ForgeError> {
    let content = std::fs::read_to_string(path)?;
    parse_csv(&content)
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn parse_csv_invalid_value_returns_position() {
        // "x" est à la ligne 3 du fichier, colonne 1
        let result = parse_csv("a,b\n1,2\n3,x");

        assert!(matches!(
            result,
            Err(ForgeError::Parse { line: 3, column: 1, ref value }) if value == "x"
        ));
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

    // ---------- load_csv ----------

    #[test]
    fn load_csv_missing_file_returns_io_error() {
        let result = load_csv("ce/fichier/n_existe/pas.csv");

        assert!(matches!(result, Err(ForgeError::Io(_))));
    }
}
