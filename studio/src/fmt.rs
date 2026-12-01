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

/// Lecture tolérante : accepte la virgule décimale et les espaces.
pub fn parse(s: &str) -> Option<f32> {
    let cleaned: String = s.chars().filter(|c| !c.is_whitespace() && *c != NBSP).collect();
    cleaned.replace(',', ".").parse().ok()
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
}
