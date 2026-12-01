use crate::{error::error::ForgeError, input_treat::dataset::Dataset, utils::calcul_linear::get_mean};

#[derive(Debug, Clone)]
pub struct ColumnStats {
    pub name: String,
    pub count: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std: f32,
}

pub fn describe(dataset: &Dataset) -> Result<Vec<ColumnStats>, ForgeError> {
    let mut result: Vec<ColumnStats> = Vec::new();
    for name in dataset.headers() {
        let col = dataset.column(name)?;
        let mean = get_mean(&col)?;
        result.push(ColumnStats {
            name: name.clone(),
            count: col.len(),
            min: col.iter().copied().fold(f32::INFINITY, f32::min),
            max: col.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            mean: mean,
            std: (col.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / col.len() as f32).sqrt(),
        });
    }
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    fn dataset(headers: &[&str], rows: Vec<Vec<f32>>) -> Dataset {
        let headers = headers.iter().map(|h| h.to_string()).collect();
        Dataset::new(headers, rows).unwrap()
    }

    #[test]
    fn describe_computes_all_statistics() {
        let ds = dataset(&["a"], vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0]]);

        let stats = describe(&ds).unwrap();
        let a = &stats[0];

        assert_eq!(a.name, "a");
        assert_eq!(a.count, 4);
        assert!(close(a.min, 1.0), "min = {}", a.min);
        assert!(close(a.max, 4.0), "max = {}", a.max);
        assert!(close(a.mean, 2.5), "mean = {}", a.mean);
        // écart-type population : racine de 1.25
        assert!(close(a.std, 1.25_f32.sqrt()), "std = {}", a.std);
    }

    #[test]
    fn describe_one_result_per_column_in_order() {
        let ds = dataset(
            &["surface", "chambres", "prix"],
            vec![vec![50.0, 2.0, 150.0], vec![80.0, 3.0, 240.0]],
        );

        let stats = describe(&ds).unwrap();
        let names: Vec<&str> = stats.iter().map(|s| s.name.as_str()).collect();

        assert_eq!(names, vec!["surface", "chambres", "prix"]);
    }

    #[test]
    fn describe_each_column_has_its_own_values() {
        let ds = dataset(
            &["a", "b"],
            vec![vec![1.0, 100.0], vec![3.0, 300.0]],
        );

        let stats = describe(&ds).unwrap();

        assert!(close(stats[0].mean, 2.0));
        assert!(close(stats[1].mean, 200.0));
    }

    #[test]
    fn describe_count_equals_number_of_rows() {
        let ds = dataset(&["a", "b"], vec![vec![1.0, 2.0]; 7]);

        let stats = describe(&ds).unwrap();

        assert!(stats.iter().all(|s| s.count == ds.n_row()));
    }

    #[test]
    fn describe_constant_column_has_zero_std() {
        let ds = dataset(&["c"], vec![vec![5.0], vec![5.0], vec![5.0]]);

        let stats = describe(&ds).unwrap();

        assert!(close(stats[0].std, 0.0));
        assert!(close(stats[0].min, 5.0));
        assert!(close(stats[0].max, 5.0));
    }

    #[test]
    fn describe_handles_negative_values() {
        let ds = dataset(&["t"], vec![vec![-10.0], vec![0.0], vec![4.0]]);

        let stats = describe(&ds).unwrap();

        assert!(close(stats[0].min, -10.0));
        assert!(close(stats[0].max, 4.0));
        assert!(close(stats[0].mean, -2.0));
    }

    #[test]
    fn describe_single_row() {
        let ds = dataset(&["a"], vec![vec![42.0]]);

        let stats = describe(&ds).unwrap();

        assert_eq!(stats[0].count, 1);
        assert!(close(stats[0].min, 42.0));
        assert!(close(stats[0].max, 42.0));
        assert!(close(stats[0].std, 0.0));
    }
}