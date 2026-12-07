<div align="center">

# ⚒️ Forge

### Machine learning from scratch, written in Rust

*Common ML algorithms built by hand, measured against scikit-learn, and already trainable without writing a line of code in **Forge Studio**, its desktop app.*

![Rust](https://img.shields.io/badge/Rust-2024_edition-orange?logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-benchmark-3776AB?logo=python&logoColor=white)
![GUI](https://img.shields.io/badge/GUI-Iced_0.14-blueviolet)
![Forge Studio](https://img.shields.io/badge/Forge_Studio-available-brightgreen)
![Status](https://img.shields.io/badge/status-work_in_progress-yellow)
![Version](https://img.shields.io/badge/version-0.1.0-blue)

[Why Rust?](#-why-rust) •
[Features](#-features) •
[Forge Studio](#-forge-studio) •
[Usage](#-usage) •
[Benchmark](#-rust-vs-python-benchmark) •
[Architecture](#-architecture) •
[Roadmap](#-roadmap)

<br>

![Forge Studio: a real estate price pipeline in the block editor](docs/image/Atelier%20%28clair%2C%20%C3%A9pur%C3%A9%29.png)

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
3. **Make it usable by anyone.** **Forge Studio**, a desktop app, lets you build a pipeline by
   wiring blocks together, train it and read the results without writing code.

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
| 📈 **`linear`** | `LinearRegression` (closed-form least squares) · `MultipleLinearRegression` (batch gradient descent in a single allocation-free pass per epoch, early stopping, divergence detection, loss history) |
| 🧠 **`model`** | A shared `Model` trait (`fit` / `predict` / `name`) · training callbacks with `Control::Stop` · `evaluate` / `train_evaluate` helpers |
| 🔗 **`pipelines`** | Typed block graph (`Pipeline`, `BlockKind`, ports and `ValueType`s) · link checking · validation and topological ordering · an executor that streams progress events and can be stopped or cancelled |
| 🧪 **`preprocessing`** | `StandardScaler` (z-score, fitted on train only) |
| 📂 **`input_treat`** | CSV loader with separator auto-detection (`,` `;` `\t`), BOM stripping, line/column error reporting · `Dataset` with `select_features` and `split_target` · per-column statistics with `describe` |
| 🔀 **`utils`** | `train_test_split` with optional seeded shuffle (Fisher–Yates) · mean, variance, covariance |
| 📏 **`metrics`** | MSE · RMSE · MAE · R² |
| 📊 **`plot`** | Loss curve (log scale) and *true vs predicted* scatter plot, rendered with `plotters` |
| ⏱️ **`bench`** | Per-phase timing, a tracking global allocator for heap peaks, RSS sampling, JSON export |
| 🚨 **`error`** | A single `ForgeError` enum: no panics, every failure comes back as a `Result` |

## 🖱️ Forge Studio

**Forge Studio** (`studio/`) is a native desktop app built with [Iced](https://iced.rs) on top of
the `pipelines` module. You draw the pipeline as a graph of blocks; Studio compiles it 1:1 into an
engine `Pipeline` and runs it on a background thread.

> [!NOTE]
> The interface is in French.

![Adding a block from the searchable library](docs/image/Action%20ajouter%20un%20bloc.png)

### Three pages

| Page | What it does |
|---|---|
| 🧩 **Éditeur** | Infinite canvas with pan, zoom, fit-to-view and a minimap. A searchable block library on the left, an inspector on the right for the selected block's settings. |
| 📂 **Données** | Preview of the loaded CSV: detected separator, per-column statistics (min, max, mean, std) and histograms. Pick the target and toggle which features to use. |
| ▶️ **Exécutions** | Results of the last run: R² on test and train (with an overfitting hint), MAE, epochs and stop reason, loss curve, *true vs predicted* plot, per-feature weights, and a history table comparing runs (learning rate, scaling, epochs, R², MAE). |

### Blocks

| Block | Category | Inputs → outputs |
|---|---|---|
| **Charger CSV** | Data | → `dataset` |
| **Choisir la cible** | Data | `dataset` → `x`, `y` |
| **Train / test split** | Preparation | `x`, `y` → `x_train`, `x_test`, `y_train`, `y_test` |
| **Normalisation** | Preparation | `x_train`, `x_test` → scaled `x_train`, `x_test` |
| **Régression simple** | Model | `x`, `y` → `model` |
| **Régression multiple** | Model | `x`, `y` → `model` (learning rate, epochs, optional early stopping) |
| **Évaluer** | Evaluation | `model`, `x`, `y` → `report` |

Ports are read straight from the engine, so the GUI and the library can't drift apart. Wires are
colour-coded by type: while you drag a link, inputs of the wrong type are greyed out, and links
that would create a cycle are refused.

![Wiring two blocks: the inspector checks the link as you drag it](docs/image/Action%20relier%20deux%20blocs.png)

### Validation before running

Nothing runs until the whole graph passes the engine's `validate`: it must not be empty, every
link must join compatible ports, every input must be wired and there must be no cycle. A
pipeline that fails gets a readable message pointing at the problem instead of a half-finished
run.

### Workflow

1. **Load a CSV**: file picker, drag and drop onto the window, a recent file, or another CSV from
   the same folder (one click, no dialog).
2. **Wire the blocks** and tune them in the inspector (test ratio, shuffle, learning rate on a
   log-scale slider, epochs, tolerance).

   ![Tuning the multiple regression block in the inspector](docs/image/Action%20configurer%20un%20bloc.png)

3. **Run** with `Ctrl ↵`. Each block lights up as it runs, the journal logs every step, and the
   loss curve updates live. Training can be **paused**, **stopped** (the rest of the pipeline
   still runs on the model trained so far) or the whole run **cancelled**.

   ![Training in progress: live loss curve, journal, stop and cancel](docs/image/Action%20entra%C3%AEnement%20en%20cours.png)

4. **Read the results**: R², MAE, *true vs predicted* scatter plot, and a form to predict a value
   from your own inputs.

   ![Reading the results: R², MAE, true vs predicted and feature weights](docs/image/Action%20lire%20les%20r%C3%A9sultats.png)

5. **Export** the trained model (`modele.json`: weights, bias, scaler parameters, evaluation) or a
   Markdown report (`rapport.md`), or copy the report to the clipboard.

Because the library returns a `ForgeError` instead of panicking, errors show up as readable
messages (for example *"Line 12, Column 3: value abc is not a number"*) instead of a crash.

### Keyboard shortcuts

| Key | Action |
|---|---|
| `Ctrl ↵` | Run the pipeline |
| `/` | Search the block library |
| `Suppr` / `Delete` | Remove the selected block |
| `↵` | Add the block highlighted in the library |
| `Échap` / `Esc` | Cancel the current link or placement, otherwise deselect |

```mermaid
flowchart LR
    U([👤 User]) -->|draws blocks & wires| S[🖱️ Forge Studio]
    S -->|compiles to Pipeline| E[🔗 pipelines::executor]
    E -->|ExecEvent: started / epoch / finished| S
    E -->|model, report| S
    S -->|pause · stop · cancel| E
```

## 🚀 Quick start

> [!NOTE]
> The datasets and the Studio executables are not published: the code is shared for
> demonstration purposes, to be read rather than run. The [Usage](#-usage) section shows what the
> API looks like, and the [Benchmark](#-rust-vs-python-benchmark) section the measured results.

## 🛠️ Usage

The crate is named `ml`. There are two ways to use it.

### As a block pipeline

This is what Forge Studio runs under the hood. Blocks are connected port to port, and the types
are checked when you connect them:

```rust
use ml::{
    model::callback::Control,
    pipelines::{
        block::{BlockKind, DATASET, MODEL, REPORT, X, X_TEST, X_TRAIN, Y, Y_TEST, Y_TRAIN},
        executor::{execute_with_events, ExecEvent},
        graph::Pipeline,
    },
};

let mut p = Pipeline::new();
let load   = p.add_blocks(BlockKind::LoadCsv { path: "../data/immobilier.csv".into() });
let split  = p.add_blocks(BlockKind::SplitTarget { target: "prix_k_euros".into() });
let tts    = p.add_blocks(BlockKind::TrainTestSplit { test_size: 0.2, seed: Some(42) });
let scaler = p.add_blocks(BlockKind::StandardScale);
let reg    = p.add_blocks(BlockKind::MultipleLinearRegression { lr: 0.005, epochs: 100_000, tol: Some(1e-6) });
let eval   = p.add_blocks(BlockKind::Evaluate);

p.connect(load, DATASET, split, DATASET)?;
p.connect(split, X, tts, X)?;
p.connect(split, Y, tts, Y)?;
p.connect(tts, X_TRAIN, scaler, X_TRAIN)?;
p.connect(tts, X_TEST, scaler, X_TEST)?;
p.connect(scaler, X_TRAIN, reg, X)?;
p.connect(tts, Y_TRAIN, reg, Y)?;
p.connect(reg, MODEL, eval, MODEL)?;
p.connect(scaler, X_TEST, eval, X)?;
p.connect(tts, Y_TEST, eval, Y)?;

// Validates the graph, sorts it topologically, then runs each block in order
let outputs = execute_with_events(&p, &mut |event| {
    if let ExecEvent::Epoch { info, .. } = event {
        if info.epoch % 1000 == 0 {
            println!("epoch {:>6} | loss {:.4}", info.epoch, info.loss);
        }
    }
    Control::Continue // Stop on an Epoch ends training; Stop on BlockStarted cancels the run
})?;

let report = outputs[&(eval, REPORT.to_string())].as_report()?;
println!("R² = {:.4}, MAE = {:.4}", report.r2, report.mae);
```

Use `execute(&p)` when you don't need the events.

### As plain functions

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
> These figures come from a single run on one machine, before the single-pass gradient descent
> rewrite, and only measure the pipeline itself (interpreter start-up and imports are excluded).
> Run the benchmark yourself before drawing conclusions.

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
│   └── src/
│       ├── main.rs           demo: real estate pipeline built from blocks
│       ├── linear/           simple & multiple linear regression
│       ├── model/            Model trait, callbacks, evaluation
│       ├── pipelines/        blocks, values, graph, validation, executor
│       ├── preprocessing/    StandardScaler
│       ├── input_treat/      CSV loader, Dataset, column statistics
│       ├── utils/            split, shuffle, statistics
│       ├── metrics/          MSE, RMSE, MAE, R²
│       ├── plot/             loss & prediction charts
│       ├── bench/            timer, tracking allocator, JSON report
│       └── error/            ForgeError
├── studio/                   🖱️ Forge Studio, desktop app (Iced)
│   ├── build.rs              generates the icon, embeds it in the Windows .exe
│   └── src/
│       ├── main.rs           app state, messages, update loop
│       ├── views.rs          pages, library, inspector, results panels
│       ├── editor.rs         canvas: drag, pan, zoom, wiring
│       ├── graph.rs          visual blocks mapped onto engine blocks
│       ├── runner.rs         compiles the graph and runs it on a thread
│       ├── charts.rs         loss curve, scatter plot, minimap, icons
│       ├── files.rs          recent files & neighbouring CSVs
│       ├── style.rs · fmt.rs · icon.rs
│       └── shots.rs          scripted screenshots (debug only)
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
    A[📂 Charger CSV] -->|dataset| B[Choisir la cible]
    B -->|x, y| C[Train / test split]
    C -->|x_train, x_test| D[Normalisation]
    D -->|x_train| E[Régression]
    C -->|y_train| E
    E -->|model| F[Évaluer]
    D -->|x_test| F
    C -->|y_test| F
    F -->|report| G[📏 R² / MAE]
```

### Pipeline engine

How the `pipelines` module turns a graph of blocks into a run, and how Forge Studio follows it:

```mermaid
flowchart TB
    subgraph G["🔗 Pipeline (graph.rs)"]
        direction LR
        N1[Block] -- "typed port<br/>(ValueType)" --> N2[Block]
        N2 -- "typed port" --> N3[Block]
    end
    G -->|connect: check_link| G
    G --> V{"✅ validate<br/>not empty · links typed ·<br/>every input wired · no cycle"}
    V -->|ForgeError| X[❌ readable error]
    V --> T["🔢 topological_order<br/>(Kahn)"]
    T --> E["▶️ execute_with_events<br/>runs each block in order,<br/>passes Values port to port"]
    E -->|"ExecEvent::BlockStarted<br/>ExecEvent::Epoch<br/>ExecEvent::BlockFinished"| UI[🖱️ Forge Studio]
    UI -->|"Control::Stop on Epoch → stop training<br/>Control::Stop on BlockStarted → cancel"| E
    E -->|"outputs: (NodeId, port) → Value"| UI
```

<details>
<summary><b>Scripted screenshots of Studio</b></summary>

<br>

Debug builds can replay the demo pipeline and save a screenshot of each step, which is handy for
checking the UI without clicking through it:

```bash
cd studio
FORGE_SHOTS=../result/shots cargo run
```

It needs `data/immobilier.csv`. Set `FORGE_SHOTS_FROM=<n>` to start from step *n*.

</details>

## 🗺️ Roadmap

- [x] Simple linear regression (closed form)
- [x] Multiple linear regression (gradient descent + early stopping)
- [x] Standard scaler, train/test split, regression metrics
- [x] Training callbacks
- [x] CSV loader with separator detection, a `Dataset` type and column statistics
- [x] Rust vs Python benchmark
- [x] Block pipeline engine (typed ports, validation, executor with events)
- [x] 🖱️ **Forge Studio**: build, run and evaluate pipelines with clicks
- [x] Live loss curve, pause / stop / cancel, model and report export
- [ ] Save and reopen a Studio project
- [ ] Load an exported model back for prediction
- [ ] Logistic regression & classification metrics
- [ ] Regularization (Ridge / Lasso)
- [ ] k-Nearest Neighbors
- [ ] k-Means clustering
- [ ] Decision trees
- [ ] Parallel training with `rayon`

What comes next is detailed in the [issues](https://github.com/scotty974/Forge/issues) (#7 to #14).

## 💬 Feedback

This is a personal learning project and is not open to contributions. Feedback and ideas are
welcome in the [issues](https://github.com/scotty974/Forge/issues).

## ©️ License

© 2026 Fabien Etheve. All rights reserved. Code published for demonstration purposes only.

---

<div align="center">

Made with 🦀 and ☕ by [scotty974](https://github.com/scotty974)

</div>
