// Temps des travaux parallèles selon le nombre de threads (1, tous les cœurs moins un,
// tous les cœurs), avec l'allocateur du système : les temps ne sont pas faussés.
//
//   cargo run --release --example bench_parallel
//
// - recherche sur grille : 300 candidats × 5 plis sur 10 000 lignes ;
// - k-means : 10 essais sur 200 000 lignes ;
// - coude : k de 1 à 10, 3 essais chacun, sur 50 000 lignes.
//
// Chaque phase vérifie aussi que le résultat est le même qu'avec un seul thread. Le pic de
// tas (colonne « pic tas ») n'est mesuré que par `bench_parallel_memory`, qui compte chaque
// allocation : ses temps sont plus lents en parallèle, à ne pas comparer.
//
// (Commentaires ordinaires, pas `//!` : `bench_parallel_memory` inclut ce fichier.)

use ml::{
    bench::benchmark::Benchmark,
    cluster::{
        Clusterer,
        kmeans::{KMeans, elbow},
    },
    model_selection::{
        grid_search::GridSearch,
        kfold::{Cv, KFold},
        search_space::SearchSpace,
    },
    parallel::Parallelism,
};

fn noise(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn rows(n: usize, width: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut s = seed;
    (0..n).map(|_| (0..width).map(|_| noise(&mut s) * 4.0).collect()).collect()
}

fn main() {
    let cores = Parallelism::ALL_CORES.threads();
    let settings = [("1 thread", Parallelism::SEQUENTIAL), ("cœurs − 1", Parallelism::leave_one_core()), ("tous les cœurs", Parallelism::ALL_CORES)];
    println!("{cores} cœurs");
    // les threads démarrent une fois par processus et par réglage : mesuré à part
    for (name, parallelism) in &settings[1..] {
        let start = std::time::Instant::now();
        parallelism.start_threads();
        println!("démarrage des threads, {name} : {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
    }

    // 300 candidats : 5 pas × 6 alphas × 10 parts L1, régression linéaire pénalisée
    let x = rows(10_000, 8, 1);
    let mut s = 2;
    let y: Vec<f32> = x.iter().map(|r| r.iter().enumerate().map(|(i, v)| v * (i as f32 - 3.5)).sum::<f32>() + noise(&mut s)).collect();
    let space = SearchSpace::MultipleLinearRegression {
        lr: vec![0.001, 0.003, 0.01, 0.02, 0.03],
        epochs: vec![60],
        alpha: vec![0.0, 0.001, 0.01, 0.05, 0.1, 0.5],
        l1_ratio: Some((0..10).map(|i| i as f32 / 9.0).collect()),
        tol: None,
    };
    let x_km = rows(200_000, 4, 3);
    let x_elbow = rows(50_000, 4, 4);

    let mut reference = None;
    for (name, parallelism) in settings {
        let mut bench = Benchmark::new(&format!("{name} ({} threads)", parallelism.threads()));
        let search = bench.phase("grid search 300 × 5", || {
            GridSearch::new(space.param_grid(), |p| space.build(p))
                .with_cv(Cv::Auto(KFold::new(5).with_shuffle(0)))
                .with_refit(false)
                .with_parallelism(parallelism.clone())
                .fit(&x, &y)
                .unwrap()
                .report
        });
        assert_eq!(search.n_candidates, 300);
        let kmeans = bench.phase("kmeans n_init 10, 200k", || {
            let mut m = KMeans::new(8).with_n_init(10).with_seed(0).with_parallelism(parallelism.clone());
            m.fit(&x_km).unwrap();
            (m.inertia().to_bits(), m.centers().iter().flatten().map(|c| c.to_bits()).collect::<Vec<_>>())
        });
        let curve = bench.phase("elbow k 1..10, 50k", || {
            let template = KMeans::new(1).with_n_init(3).with_seed(0).with_parallelism(parallelism.clone());
            elbow(&template, &x_elbow, &(1..=10).collect::<Vec<_>>()).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        });
        bench.finish();
        bench.print_report();
        let result = (format!("{search:?}"), kmeans, curve);
        match &reference {
            None => reference = Some(result),
            Some(r) => assert!(*r == result, "{name} : résultat différent d'un seul thread"),
        }
    }
    println!("\nRésultats identiques pour 1 thread, cœurs − 1 et tous les cœurs.");
}
