//! Mesures d'un regroupement (k-means), sans réponse à comparer.

use rand::{SeedableRng, rngs::StdRng, seq::index::sample};

use crate::error::error::ForgeError;

const CONTEXT: &str = "silhouette";

/// Au-delà, `silhouette_sample` calcule sur un échantillon de ce nombre de lignes : le
/// calcul exact compare chaque ligne à toutes les autres (n² distances).
pub const SILHOUETTE_MAX_ROWS: usize = 2_000;

/// Inertie : somme, sur les lignes, du carré de la distance à leur centre.
/// `labels[i]` : numéro du groupe (et donc du centre) de la ligne `i`.
pub fn inertia(x: &[Vec<f32>], labels: &[usize], centers: &[Vec<f32>]) -> Result<f32, ForgeError> {
    const CONTEXT: &str = "inertia";
    if x.len() != labels.len() {
        return Err(ForgeError::LengthMismatch { context: CONTEXT, left: x.len(), right: labels.len() });
    }
    let mut total = 0.0f64;
    for (row, &g) in x.iter().zip(labels) {
        let center = centers.get(g).ok_or(ForgeError::InvalidParameter {
            context: CONTEXT,
            name: "cluster",
            value: g as f32,
            expected: "the number of a centre",
        })?;
        if center.len() != row.len() {
            return Err(ForgeError::LengthMismatch { context: CONTEXT, left: row.len(), right: center.len() });
        }
        total += row.iter().zip(center).map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2)).sum::<f64>();
    }
    Ok(total as f32)
}

/// Coefficient de silhouette moyen, de −1 à 1 : proche de 1, chaque ligne est bien plus
/// près des lignes de son groupe que de celles du groupe voisin ; vers 0, les groupes se
/// chevauchent ; négatif, des lignes sont dans le mauvais groupe.
///
/// Pour la ligne i : a = distance moyenne aux autres lignes de son groupe, b = la plus petite
/// distance moyenne aux lignes d'un autre groupe, s = (b − a) / max(a, b) ; 0 pour une ligne
/// seule dans son groupe. Comme `sklearn.metrics.silhouette_score`.
///
/// Calcul exact : n² distances, en temps (mémoire : une somme par groupe). Erreur
/// `InvalidConfig` s'il n'y a pas entre 2 et n − 1 groupes : la mesure n'a pas de sens.
pub fn silhouette(x: &[Vec<f32>], labels: &[usize]) -> Result<f32, ForgeError> {
    if x.len() != labels.len() {
        return Err(ForgeError::LengthMismatch { context: CONTEXT, left: x.len(), right: labels.len() });
    }
    if x.is_empty() {
        return Err(ForgeError::EmptyData { context: CONTEXT });
    }
    let width = x[0].len();
    if let Some(row) = x.iter().find(|r| r.len() != width) {
        return Err(ForgeError::LengthMismatch { context: CONTEXT, left: row.len(), right: width });
    }
    // numéros de groupe rendus contigus
    let mut seen: Vec<usize> = labels.to_vec();
    seen.sort_unstable();
    seen.dedup();
    let k = seen.len();
    if k < 2 || k > x.len() - 1 {
        return Err(ForgeError::InvalidConfig {
            context: CONTEXT,
            reason: format!("{k} clusters for {} rows : the silhouette needs between 2 and n - 1 clusters", x.len()),
        });
    }
    let group: Vec<usize> = labels.iter().map(|g| seen.binary_search(g).unwrap_or(0)).collect();
    let mut sizes = vec![0usize; k];
    group.iter().for_each(|&g| sizes[g] += 1);
    let rows: Vec<Vec<f64>> = x.iter().map(|r| r.iter().map(|&v| f64::from(v)).collect()).collect();

    let mut total = 0.0f64;
    let mut sums = vec![0.0f64; k];
    for (i, row) in rows.iter().enumerate() {
        let own = group[i];
        if sizes[own] == 1 {
            continue; // seule dans son groupe : 0
        }
        sums.fill(0.0);
        for (j, other) in rows.iter().enumerate() {
            if i != j {
                sums[group[j]] += row.iter().zip(other).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
            }
        }
        let a = sums[own] / (sizes[own] - 1) as f64;
        let b = (0..k).filter(|&g| g != own).map(|g| sums[g] / sizes[g] as f64).fold(f64::INFINITY, f64::min);
        let top = a.max(b);
        if top > 0.0 {
            total += (b - a) / top;
        }
    }
    Ok((total / rows.len() as f64) as f32)
}

/// Comme `silhouette`, mais au-delà de `max_rows` lignes, sur `max_rows` lignes tirées au
/// hasard (sans remise) avec `seed` : même graine, même échantillon.
pub fn silhouette_sample(x: &[Vec<f32>], labels: &[usize], max_rows: usize, seed: u64) -> Result<f32, ForgeError> {
    if x.len() <= max_rows || x.len() != labels.len() {
        return silhouette(x, labels);
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut picked: Vec<usize> = sample(&mut rng, x.len(), max_rows).into_vec();
    picked.sort_unstable();
    let xs: Vec<Vec<f32>> = picked.iter().map(|&i| x[i].clone()).collect();
    let ls: Vec<usize> = picked.iter().map(|&i| labels[i]).collect();
    silhouette(&xs, &ls)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(values: &[[f32; 2]]) -> Vec<Vec<f32>> {
        values.iter().map(|r| r.to_vec()).collect()
    }

    #[test]
    fn silhouette_matches_sklearn() {
        // sklearn.metrics.silhouette_score(x, labels), scikit-learn 1.8
        let x = rows(&[[1.0, 2.0], [1.5, 1.8], [5.0, 8.0], [8.0, 8.0], [1.0, 0.6], [9.0, 11.0], [8.0, 2.0], [10.0, 2.0], [9.0, 3.0]]);
        let labels = [0, 0, 1, 1, 0, 1, 2, 2, 2];
        let s = silhouette(&x, &labels).unwrap();
        assert!((s - 0.7036685).abs() < 1e-5, "{s}");
    }

    #[test]
    fn a_row_alone_in_its_group_counts_zero() {
        // deux lignes ensemble, une seule à part : s = (s0 + s1 + 0) / 3
        let x = rows(&[[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]]);
        let s = silhouette(&x, &[0, 0, 1]).unwrap();
        let (s0, s1) = (1.0 - 1.0 / 10.0, 1.0 - 1.0 / 9.0);
        assert!((s - (s0 + s1) / 3.0).abs() < 1e-6, "{s}");
    }

    #[test]
    fn group_numbers_need_not_follow_each_other() {
        let x = rows(&[[0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [11.0, 0.0]]);
        assert_eq!(silhouette(&x, &[0, 0, 1, 1]).unwrap(), silhouette(&x, &[7, 7, 3, 3]).unwrap());
    }

    #[test]
    fn inertia_is_the_sum_of_squared_distances() {
        let x = rows(&[[0.0, 0.0], [2.0, 0.0], [10.0, 1.0]]);
        let centers = rows(&[[1.0, 0.0], [10.0, 0.0]]);
        assert_eq!(inertia(&x, &[0, 0, 1], &centers).unwrap(), 3.0);
        assert!(inertia(&x, &[0, 0, 2], &centers).is_err());
    }

    #[test]
    fn a_sample_gives_the_exact_value_on_small_data_and_is_reproducible() {
        let x: Vec<Vec<f32>> = (0..60).map(|i| vec![(i % 3) as f32 * 10.0 + (i as f32 * 0.37).sin(), (i as f32 * 0.11).cos()]).collect();
        let labels: Vec<usize> = (0..60).map(|i| i % 3).collect();
        assert_eq!(silhouette_sample(&x, &labels, 100, 1).unwrap(), silhouette(&x, &labels).unwrap());
        let a = silhouette_sample(&x, &labels, 20, 5).unwrap();
        assert_eq!(a, silhouette_sample(&x, &labels, 20, 5).unwrap());
        assert!((a - silhouette(&x, &labels).unwrap()).abs() < 0.1, "{a}");
    }

    #[test]
    fn undefined_cases_are_errors() {
        let x = rows(&[[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]]);
        assert!(matches!(silhouette(&x, &[0, 0, 0]), Err(ForgeError::InvalidConfig { .. })));
        assert!(matches!(silhouette(&x, &[0, 1, 2]), Err(ForgeError::InvalidConfig { .. })));
        assert!(matches!(silhouette(&x, &[0, 1]), Err(ForgeError::LengthMismatch { .. })));
        assert!(matches!(silhouette(&[], &[]), Err(ForgeError::EmptyData { .. })));
    }
}
