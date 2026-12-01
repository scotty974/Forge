<div align="center">

# ⚒️ Forge

### Machine learning from scratch, written in Rust

*Common ML algorithms built by hand, measured against scikit-learn, and soon trainable without writing a line of code.*

![Rust](https://img.shields.io/badge/Rust-2024_edition-orange?logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-benchmark-3776AB?logo=python&logoColor=white)
![GUI](https://img.shields.io/badge/GUI-in_progress-blueviolet)
![Status](https://img.shields.io/badge/status-work_in_progress-yellow)
![Version](https://img.shields.io/badge/version-0.1.0-blue)

[Why Rust?](#-why-rust) •
[Features](#-features) •
[No-code GUI](#gui) •
[Quick start](#-quick-start) •
[Usage](#-usage) •
[Benchmark](#-rust-vs-python-benchmark) •
[Architecture](#-architecture) •
[Roadmap](#-roadmap)

</div>

---

## 📖 About

**Forge** is a lightweight machine learning library written in Rust. Every algorithm, from the
least-squares formula to gradient descent, scaling and metrics, is implemented from scratch with
no linear-algebra or ML crate behind it.

The project has three goals:

1. **Learn by building.** Understand what `fit` and `predict` actually do under the hood.
2. **Measure Rust in practice.** A twin pipeline in Python / scikit-learn runs the same steps on
   the same data, and both sides export comparable benchmark reports (time, heap, RSS).
3. **Make it usable by anyone.** A graphical interface, currently in development, will let you
   load a dataset, pick a model and train it without writing code.

## 🦀 Why Rust?

Rust brings properties that matter for numerical workloads:

| | |
|---|---|
| 🛡️ **Memory safety** | No garbage collector, no data races |
| ⚡ **Predictable performance** | No GC pauses, no interpreter overhead |
| 🧩 **Zero-cost abstractions** | Iterators and traits compile down to tight loops |
| 📦 **Native compilation** | A single small binary, tiny memory footprint |
| 🎛️ **Explicit control** | Over allocation, memory layout and concurrency |

The question Forge tries to answer: **where do these properties give a practical advantage for
machine learning?**

## ✨ Features

| Module | What's inside |
|---|---|
| 📈 **`linear`** | `LinearRegression` (closed-form least squares) · `MultipleLinearRegression` (batch gradient descent, early stopping, loss history) |
| 🧠 **`model`** | A shared `Model` trait (`fit` / `predict` / `name`) · training callbacks with `Control::Stop` · `evaluate` / `train_evaluate` helpers |
| 🧪 **`preprocessing`** | `StandardScaler` (z-score, fitted on train only) |
| 📂 **`input_treat`** | CSV loader with separator auto-detection (`,` `;` `\t`), BOM stripping, line/column error reporting · `Dataset` with `select_features` and `split_target` |
| 🔀 **`utils`** | `train_test_split` with optional seeded shuffle (Fisher–Yates) · mean, variance, covariance |
| 📏 **`metrics`** | MSE · RMSE · MAE · R² |
| 📊 **`plot`** | Loss curve (log scale) and *true vs predicted* scatter plot, rendered with `plotters` |
| ⏱️ **`bench`** | Per-phase timing, a tracking global allocator for heap peaks, RSS sampling, JSON export |
| 🚨 **`error`** | A single `ForgeError` enum: no panics, every failure comes back as a `Result` |

<a id="gui"></a>

## 🖱️ No-code GUI (in progress)

> [!NOTE]
> The GUI is under active development and isn't in the repository yet. This section describes
> what it's meant to do.

Not everyone wants to write Rust to train a model. The Forge GUI wraps the library in a desktop
interface so the whole workflow becomes point-and-click:

| Step | In the GUI | Library feature behind it |
|---|---|---|
| 1️⃣ **Import** | Open a CSV file and preview its columns | `load_csv` (separator auto-detection, clear parse errors) |
| 2️⃣ **Select** | Pick the target and the features to use | `Dataset::select_features` / `split_target` |
| 3️⃣ **Prepare** | Set the test ratio and seed, toggle scaling | `train_test_split`, `StandardScaler` |
| 4️⃣ **Configure** | Choose a model and its hyperparameters (learning rate, epochs, tolerance) | `Model` trait |
| 5️⃣ **Train** | Watch the loss curve update live, stop training at any time | `fit_with_callback` + `Control::Stop` |
| 6️⃣ **Evaluate** | Read R² / MAE and inspect the *true vs predicted* chart | `evaluate`, `plot` |

Because the library returns a `ForgeError` instead of panicking, the interface can show a readable
message (for example *"Line 12, Column 3: value abc is not a number"*) rather than crashing.

```mermaid
flowchart LR
    U([👤 User]) -->|clicks| G[🖱️ Forge GUI]
    G -->|calls| L[🦀 Forge library]
    L -->|EpochInfo via callback| G
    L -->|metrics & predictions| G
    G -->|Control::Stop| L
```

## 🚀 Quick start

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) with 2024 edition support (1.85+)
- Python 3.9+ (only for the comparison benchmark)

### Run the Rust pipeline

```bash
git clone https://github.com/scotty974/Forge.git
cd Forge/forge
cargo run --release
```

The demo trains a multiple linear regression on `data/immobilier.csv` (a real estate dataset:
surface, bedrooms, distance to the center, year of construction and floor → price in k€) and
writes its plots to `result/`.

> [!NOTE]
> `data/` and `result/` are git-ignored. Put your CSV in `data/` before running. The last
> column is used as the target.

### Run the tests

```bash
cd forge
cargo test
```

## 🛠️ Usage

The crate is named `ml`. A complete pipeline looks like this:

```rust
use ml::{
    input_treat::loader::load_csv,
    linear::multiple_linear::MultipleLinearRegression,
    model::{callback::Control, evaluate::evaluate, model::Model},
    preprocessing::scaler::StandardScaler,
    utils::split::train_test_split,
};

fn main() -> Result<(), ml::error::error::ForgeError> {
    // 1. Load the data and pick the target column
    let dataset = load_csv("../data/immobilier.csv")?;
    let (x, y) = dataset.split_target("prix_k_euros")?;

    // 2. Split 80 / 20 with a fixed seed
    let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.2, Some(42))?;

    // 3. Scale, fitting on the training set only
    let mut scaler = StandardScaler::new();
    scaler.fit(&x_train)?;
    let x_train = scaler.transform(&x_train)?;
    let x_test = scaler.transform(&x_test)?;

    // 4. Train with early stopping and a progress callback
    let mut model = MultipleLinearRegression::new(0.005, 100_000).with_tolerance(1e-6);
    model.fit_with_callback(&x_train, &y_train, &mut |info| {
        if info.epoch % 1000 == 0 {
            println!("epoch {:>6} | loss {:.4}", info.epoch, info.loss);
        }
        Control::Continue
    })?;

    // 5. Evaluate
    let report = evaluate(&model, &x_test, &y_test)?;
    println!("{} → R² = {:.4}, MAE = {:.4}", model.name(), report.r2, report.mae);
    Ok(())
}
```

Since every model implements the `Model` trait, models are interchangeable:

```rust
// LinearRegression takes exactly one feature
let (x, y) = dataset.select_features(&["surface_m2"], "prix_k_euros")?;
let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.2, Some(42))?;

let mut models: Vec<Box<dyn Model>> = vec![
    Box::new(LinearRegression::new()),
    Box::new(MultipleLinearRegression::new(0.01, 10_000)),
];

for model in models.iter_mut() {
    let report = train_evaluate(model.as_mut(), &x_train, &y_train, &x_test, &y_test)?;
    println!("{:<30} R² = {:.4}", model.name(), report.r2);
}
```

## 🏁 Rust vs Python benchmark

`python/main.py` runs the **same pipeline** as Forge with scikit-learn (load → split → scale →
train → predict → metrics). Both sides measure every phase the same way and write a JSON report
to `result/`, which `compare.py` puts side by side.

```bash
# 1. Rust
cd forge && cargo run --release

# 2. Python
cd ../python
pip install -r requirements.txt
python main.py               # LinearRegression (exact least squares)
python main.py --model sgd   # SGDRegressor (gradient descent, closer to Forge)

# 3. Compare
python compare.py
```

### Sample run: real estate dataset, 2,000 rows × 5 features

| | 🦀 Forge (GD, release) | 🐍 sklearn `LinearRegression` | 🐍 sklearn `SGDRegressor` |
|---|---:|---:|---:|
| ⏱️ **Total time** | **12.8 ms** | 22.4 ms | 26.5 ms |
| 🧠 **Peak heap** | **294 KB** | 641 KB | 545 KB |
| 💾 **Peak RSS** | **6.1 MB** | 145 MB | 145 MB |
| 🎯 **R² (test)** | 0.9861 | 0.9873 | 0.9870 |

On this run Forge is about **1.8× faster** and uses **about 24× less resident memory** than the
Python stack, at the same accuracy.

> [!IMPORTANT]
> These figures come from a single run on one machine and only measure the pipeline itself
> (interpreter start-up and imports are excluded). Run the benchmark yourself before drawing
> conclusions.

<details>
<summary><b>How the measurements work</b></summary>

<br>

| Metric | 🦀 Rust | 🐍 Python |
|---|---|---|
| Time | `std::time::Instant` | `time.perf_counter` |
| Heap peak | `TrackingAllocator`, a custom `#[global_allocator]` | `tracemalloc` (includes numpy arrays) |
| RSS | `memory-stats` crate | `psutil` |

To enable heap tracking in a Rust binary:

```rust
#[global_allocator]
static ALLOC: ml::bench::allocator::TrackingAllocator = ml::bench::allocator::TrackingAllocator;

let mut bench = Benchmark::new("my pipeline");
let data = bench.phase("loading", || load_csv("data.csv"))?;
bench.finish();
bench.print_report();
bench.save_json("../result/bench_rust.json", &[("build", "release".into())])?;
```

</details>

## 🏗️ Architecture

```
Forge/
├── forge/                    🦀 Rust library (crate `ml`)
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       ├── main.rs           demo: real estate price regression
│       ├── linear/           simple & multiple linear regression
│       ├── model/            Model trait, callbacks, evaluation
│       ├── preprocessing/    StandardScaler
│       ├── input_treat/      CSV loader & Dataset
│       ├── utils/            split, shuffle, statistics
│       ├── metrics/          MSE, RMSE, MAE, R²
│       ├── plot/             loss & prediction charts
│       ├── bench/            timer, tracking allocator, JSON report
│       └── error/            ForgeError
├── gui/                      🖱️ no-code interface (coming soon)
├── python/                   🐍 scikit-learn twin pipeline
│   ├── main.py
│   ├── compare.py
│   └── bench/                Python port of the benchmark module
├── data/                     datasets (git-ignored)
└── result/                   plots & benchmark JSON (git-ignored)
```

### Pipeline

```mermaid
flowchart LR
    A[📂 CSV] --> B[Dataset]
    B --> C[train_test_split]
    C --> D[StandardScaler]
    D --> E[Model.fit]
    E --> F[Model.predict]
    F --> G[📏 R² / MAE]
    E --> H[📊 Loss curve]
    F --> I[📊 True vs predicted]
```

## 🗺️ Roadmap

- [x] Simple linear regression (closed form)
- [x] Multiple linear regression (gradient descent + early stopping)
- [x] Standard scaler, train/test split, regression metrics
- [x] Training callbacks
- [x] CSV loader with separator detection and a `Dataset` type
- [x] Rust vs Python benchmark
- [ ] 🖱️ **No-code GUI**: import a CSV, pick columns, train and evaluate with clicks
- [ ] Live loss curve and stop button in the GUI
- [ ] Save and load trained models
- [ ] Logistic regression & classification metrics
- [ ] Regularization (Ridge / Lasso)
- [ ] k-Nearest Neighbors
- [ ] k-Means clustering
- [ ] Decision trees
- [ ] Parallel training with `rayon`

## 🤝 Contributing

This is a learning project, but ideas, issues and pull requests are welcome. Before opening a PR:

```bash
cargo fmt
cargo clippy
cargo test
```

---

<div align="center">

Made with 🦀 and ☕ by [scotty974](https://github.com/scotty974)

</div>
