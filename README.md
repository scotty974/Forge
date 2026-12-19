<div align="center">

# ⚒️ Forge

### Machine learning from scratch, written in Rust

*Common ML algorithms built by hand, measured against scikit-learn, and trainable without writing a line of code in Forge Lab.*

![Rust](https://img.shields.io/badge/Rust-2024_edition-orange?logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-benchmark-3776AB?logo=python&logoColor=white)
![GUI](https://img.shields.io/badge/GUI-Iced_0.14-blueviolet)
![Status](https://img.shields.io/badge/status-work_in_progress-yellow)
![Version](https://img.shields.io/badge/version-0.1.0-blue)

[Why Rust?](#-why-rust) •
[Features](#-features) •
[Forge Lab](#-forge-lab) •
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
3. **Make it usable by anyone.** **Forge Lab**, a desktop app, lets you build a pipeline by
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
| 📈 **`linear`** | `LinearRegression` (closed-form least squares) · `MultipleLinearRegression` (batch gradient descent in a single allocation-free pass per epoch, early stopping, divergence detection, loss history, optional L1 / L2 / Elastic Net penalty) |
| 🎯 **`classification`** | Two classes or more: `LogisticRegression` (gradient descent on log loss, early stopping, loss history, optional L1 / L2 / Elastic Net penalty; sigmoid with a 0.5 threshold for a 0/1 target, softmax otherwise) · `KNearestNeighbors` (Euclidean distance, majority vote among the *k* closest training rows) |
| 🫧 **`cluster`** | The `Clusterer` trait (`fit` / `predict` / `transform` / `assign` / `centers`) · `KMeans` (k-means++ start, Lloyd iterations, several seeded restarts keeping the lowest inertia, distances to each centre) · `elbow` (inertia for each *k*) |
| 🌳 **`tree`** | `DecisionTree` (CART) for regression or classification (two classes or more): maximum depth, minimum rows to split, class probabilities, and the path a row follows from the root to its leaf |
| 🧠 **`model`** | A shared `Model` trait (`fit` / `predict` / `predict_proba` / `classes` / `predict_class_proba` / `name` / `task`) · `Penalty` for the linear and logistic models · training callbacks with `Control::Stop` · `evaluate` / `train_evaluate` return an `EvaluationReport` that matches the model's task (regression or classification), `evaluate_clusters` a `ClusteringReport` · `ModelFile` saves a trained model with its preprocessing as JSON and loads it back to predict |
| 🔗 **`pipelines`** | Typed block graph (`Pipeline`, `BlockKind`, ports and `ValueType`s) · link checking · validation and topological ordering · an executor that streams progress events and can be stopped or cancelled |
| 🔁 **`model_selection`** | `cross_validate` (k-fold or stratified, seeded shuffle, per-fold detail) · `GridSearch` over a `ParamGrid` (every candidate is scored on the same folds, the best one is refitted on all the rows) · 8 scoring metrics · progress events and early stop |
| 🧪 **`preprocessing`** | `StandardScaler` (z-score) · `Imputer` (mean or median) · `OneHotEncoder` · `LabelEncoder` (text target to class numbers, and back) · `Prepared` (a model bundled with its preprocessing, refitted on each fold's training rows) |
| 📂 **`input_treat`** | CSV loader with separator auto-detection (`,` `;` `\t`), BOM stripping, line/column error reporting · `Dataset` with `select_features` and `split_target`, or `select_labels` and `split_labels` for a text target · per-column statistics with `describe` |
| 🔀 **`utils`** | `train_test_split` with optional seeded shuffle (Fisher–Yates) · mean, variance, covariance · sigmoid |
| 📏 **`metrics`** | Regression: MSE · RMSE · MAE · R² · Classification: confusion matrix · accuracy · precision · recall · F1 (division by zero guarded) · ROC curve and AUC · N × N confusion matrix with per-class and macro-averaged scores · Clustering: inertia · silhouette · Euclidean distance |
| 📊 **`plot`** | Loss curve (log scale) and *true vs predicted* scatter plot, rendered with `plotters` |
| 🧵 **`parallel`** | `Parallelism`: how many threads independent trainings may use (all cores by default). Results never depend on it |
| ⏱️ **`bench`** | Per-phase timing, a tracking global allocator for heap peaks, RSS sampling, JSON export |
| 🚨 **`error`** | A single `ForgeError` enum: no panics, every failure comes back as a `Result` |

## 🖱️ Forge Lab

**Forge Lab** (in `studio/`, crate `forge-studio`) is a native desktop app built with
[Iced](https://iced.rs) on top of the `pipelines` module. You draw the pipeline as a graph of
blocks. The app compiles it 1:1 into an engine `Pipeline` and runs it on a background thread.

> [!NOTE]
> The interface is in French. Everything is computed locally: your data never leaves your machine.

### Four pages

| Page | What it does |
|---|---|
| 🧩 **Pipeline** | Infinite canvas with pan, zoom, fit-to-view and a minimap. Each block header has the colour of its family, and each wire the colour of the data it carries (dataset, features, target, model). A searchable block library on the left, and an inspector on the right for the selected block's settings. |
| 📊 **Résultats** | The test metrics first, then the details. Regression shows R², MAE and RMSE, a *true vs predicted* plot and per-feature weights. Classification shows accuracy, precision, recall, F1 and a confusion matrix, plus the ROC curve with its AUC when there are two classes. Beyond a 0/1 target, every class keeps its own name, colour and marker shape, with its precision, recall and F1; past 10 classes, the matrix becomes a list of the most frequent confusions. For a decision tree you get the drawing and the score by depth. For kNN you also get a 2D view of the classes on two columns you pick, and an accuracy-vs-*k* curve that suggests a better *k*. The page also includes the loss curve, train vs test scores (with an overfitting hint) and a prediction form. |
| 🧪 **Essais** | Every run of the session in one table: hyperparameters, test scores and how training ended, with the best run of each metric highlighted. |
| 📂 **Données** | Preview of the loaded CSV: detected separator, per-column statistics (min, max, mean, std) and histograms. Pick the target and choose which features to use. |

### Blocks

| Block | Category | Inputs → outputs |
|---|---|---|
| **Charger CSV** | Data | → `dataset` |
| **Choisir la cible** | Data | `dataset` → `x`, `y` |
| **Choisir les colonnes** | Data | `dataset` → `x` (no target, for k-means; an optional known label is left out of `x`) |
| **Séparer** (train / test split) | Preparation | `x`, `y` → `x_train`, `x_test`, `y_train`, `y_test` |
| **Normaliser** (standard scaler) | Preparation | `x_train`, `x_test` → scaled `x_train`, `x_test` |
| **Régression simple** | Model | `x`, `y` → `model` |
| **Régression multiple** | Model | `x`, `y` → `model` (learning rate, epochs, optional early stopping, penalty) |
| **Régression logistique** | Model | `x`, `y` → `model` (category target; learning rate, epochs, optional early stopping, penalty) |
| **Plus proches voisins** | Model | `x`, `y` → `model` (category target; number of neighbours *k*) |
| **Arbre numérique** / **Arbre de catégories** (decision tree) | Model | `x`, `y` → `model` (a number / a category target; maximum depth or no limit, minimum rows to split) |
| **K-moyennes** (k-means) | Model | `x` → `clusterer` (number of groups *k*, restarts, iterations, seed) |
| **Optimiser les paramètres** (grid search) | Model | `x`, `y` → `model`, `search` (model to tune, values to try, folds, split, metric) |
| **Validation croisée** (cross-validation) | Result | `x`, `y` → `validation` (one model with fixed settings, scored fold by fold; no model output) |
| **Évaluer** | Result | `model`, `x`, `y` → `report` |
| **Bilan des groupes** | Result | `clusterer`, `x` → cluster report (inertia, silhouette, sizes) |

A category target is a 0/1 column, a text column, or a column of whole numbers, with up to 100
different values.

Ports are read straight from the engine, so the GUI and the library can't drift apart. Wires are
colour-coded by type. While you drag a link, inputs of the wrong type are greyed out, and links
that would create a cycle are refused.

### Penalties

**Régression multiple** and **Régression logistique** have a **Pénalité** setting: *Aucune*, *L1*
(Lasso), *L2* (Ridge) or *Elastic Net*, with its strength alpha (above 0) and, for Elastic Net only,
the L1 share between 0 and 1. **Ridge** stays an L2 penalty. The results page, the **Essais** page,
the report and the guide say which penalty a model used. In **Optimiser les paramètres**, the alpha
list and the *Parts L1* list tune the penalty too: 0 is L2, 1 is L1, a value in between is Elastic Net,
and an empty list leaves the L1 share out of the search.

### Find groups with k-means

With nothing to predict, the guide on **Données** offers *Chercher des groupes*: it builds
**Charger CSV → Choisir les colonnes → Normaliser → K-moyennes → Bilan des groupes**. A known label,
such as a species name, is left out of training; the results then compare it to the groups.

- **Résultats** shows the inertia, the silhouette and the size of each group, and a curve of the
  inertia and the silhouette for k = 2 to 10 (up to 20 when you ask for more groups, fewer when the data
  has fewer distinct rows), computed in parallel with the same restarts and seed. Your k is highlighted;
  nothing is chosen for you.
- A scatter plot colours each row by its group and marks the centres. Pick the two columns on its axes;
  values are shown in the original units, even after **Normaliser**.
- With a label, a table counts the rows of each label in each group. It needs every row, so it is not
  shown after **Séparer**.
- Progress, pause, stop and cancel work on the restarts and on the curve. Stopping during training
  keeps the best restart already finished; stopping during the curve keeps the model without it.
- **Exporter le modèle** writes a version 3 file that `forge run` and `forge serve` use too.
- k-means has no column to predict, so **Optimiser les paramètres** and **Validation croisée** don't
  offer it.

### Compare models

Add several model blocks to the same pipeline, each with its own **Évaluer** block. They all train
on the same split, and **Résultats** opens with a comparison table: main score, second metric,
train score and training time for each model. Click a row to see that model's details. The **Essais**
page compares your successive runs, with each model's settings and how its training
ended; the Markdown report includes the same table.

### Tune and validate

- **Optimiser les paramètres** tries every combination of the values you list, scores each one by
  cross-validation, then retrains the best on all the rows it received. Wire it to `x_train` /
  `y_train` so the test rows stay unseen for **Évaluer**. Stopping it keeps the best combination
  already scored on all its folds.
- **Validation croisée** gives the mean score and its spread for one model. Stopping it keeps the
  finished folds, as long as there are at least two.

The split is stratified for classifiers and plain k-fold for regression, unless you choose.

> [!NOTE]
> Inside each fold, **Normaliser** and **Compléter les manques** are recomputed from the fold's
> training rows only, even when they sit before **Séparer**: the scored rows never influence the
> preparation. **Encoder le texte** still learns its categories from the whole file.

### Quick start

1. Click **Choisir un fichier CSV** (or **Essayer avec un exemple**, which uses made-up data), or drop
   a file onto the window.
2. Click the column you want to predict. Forge Lab lists what it will do: encode text, fill empty
   cells, scale, keep 20 % of the rows for checking, and train a multiple regression for a number or a
   logistic regression for a 0/1 column, a text column, or a whole-number column with at most 8
   different values. Whole numbers can be either (a rating, a number of rooms), so up to 20 different
   values Forge Lab asks and lets you switch. Columns that can't help (empty, constant, or with too many
   different texts) are set aside and named.
3. **Construire et entraîner** adds the blocks, wires them and trains the model. Every block can then
   be changed, moved or replaced.

### Building it yourself

1. **Load a CSV**: file picker, drag and drop onto the window, a recent file, or another CSV from
   the same folder (one click, no dialog).
2. **Wire the blocks** and tune them in the inspector (test ratio, shuffle, learning rate on a
   log-scale slider, epochs, tolerance, *k*).
3. **Run** with `Ctrl ↵`. Each block lights up as it runs, the journal logs every step, and the
   loss curve updates live. Training can be **paused**, **stopped** (the rest of the pipeline
   still runs on the model trained so far) or the whole run **cancelled**.
4. **Read the results** and try a prediction on your own inputs. For a regression, the panel then
   shows how much each column pushed the result above or below that of an average row. For a
   classifier this gives the probability of *yes*: logistic regression shows which columns push
   towards *yes* or *no*, and *k*-nearest neighbours lists the training rows that voted,
   and a decision tree lists the questions the row went through. A tree is also drawn (its first three
   levels), with the score by depth on training and test rows, to show where it starts to overfit.
   **Expliquer** gives the same explanation for a test row, next to its real answer; **Plus grandes
   erreurs** lists the rows the model got most wrong.
5. **Save the project** (`Ctrl S`) as a `.forge` file: blocks, settings, positions and wires, as
   JSON. CSV paths under the project folder are stored relative to it, so the folder can be moved.
   Run results are not saved.
6. **Export** the trained model (`modele.json`: columns, text categories, imputed values, scaling
   and the model itself, plus training info and evaluation), which the library can
   [load back to predict](#save-a-model-and-load-it-back), or a Markdown report (`rapport.md`), or copy
   the report to the clipboard.

Because the library returns a `ForgeError` instead of panicking, errors show up as readable
messages (for example *"Line 12, Column 3: value abc is not a number"*) instead of a crash.

### Run a pipeline without the window

Save a pipeline in Forge Lab, then train it from a terminal, a scheduler or a CI job:

```bash
cd studio
cargo build --release                       # builds target/release/forge
target/release/forge run prix.forge         # writes prix.modele.json next to the pipeline
target/release/forge run prix.forge --out models/prix.json
target/release/forge run prix.forge --threads 4   # at most 4 threads (default: every core)
```

- The command trains exactly what the **Entraîner** button trains, on the CSV named in the pipeline,
  and prints the test and train scores. The model file is the one Forge Lab exports, so the library can
  [load it back to predict](#save-a-model-and-load-it-back).
- The model is replaced in one step once training has succeeded. If anything fails, the previous file
  is left as it was.
- A pipeline with an unknown block, a missing link or no target is refused, never partly trained. A
  k-means pipeline needs no target: it prints the number of groups, the inertia, the silhouette, the
  sizes, the curve of k and, with a label, how well the groups match it.
- With several model blocks, each one gets its own file, with the block's name added to it.
- Scores go to standard output, progress and errors to standard error. Exit code: `0` success,
  `1` failure, `2` wrong command.
- `--threads N` caps the threads used for independent trainings (folds, grid candidates, k-means
  restarts); `0` or no option means every core, and more than 4 per logical processor is refused. The model and
  the scores are the same for any `N`.

### Serve predictions over HTTP

`forge serve` loads a model file, from `forge run` or from **Exporter le modèle**, and answers other
programs:

```bash
target/release/forge serve prix.modele.json             # http://127.0.0.1:8080

curl http://127.0.0.1:8080/predict -d '{"surface_m2": 70, "chambres": 3, "distance_centre_km": 5,
  "annee_construction": 1990, "etage": 2}'
# {"target":"prix_k_euros","prediction":…}
```

| Route | Answer |
|---|---|
| `POST /predict` | `prediction` for one row, plus `probability` (of class 1) for a 0/1 classifier. With more classes, or a text target: the class (its name for a text target) and `probabilities`, one per class. For k-means: the cluster number and `distances`, from the row to each centre |
| `POST /cluster` | k-means models only: several rows, as a JSON list or `{"rows": [...]}` (at most 10,000), give `clusters`, one number per row, and `distances`, one list per row |
| `GET /model` | the model, its `task` (`regression`, `classification` or `clustering`), its target and the columns to send, with the known values of text columns, the `classes` when there are more than two or they have names, and `k` for k-means |
| `GET /health` | `{"status":"ok"}` while the server runs |

- Send the columns of the original CSV: encoding, filling and scaling are applied by the server. Extra
  columns are ignored. `null` is an empty cell, accepted for a number only if the pipeline fills them.
- Errors are JSON too, `{"error": "missing column « etage »"}`: `400` for invalid JSON, `422` for a row
  that can't be used. On `/cluster` the error names the row, `"row 3 : missing column « largeur »"`, and
  too many rows give `413`.
- A text value never seen in training counts as empty, and the answer says so in `warnings`.
- The model is read once: restart the server after training a new one.

For a k-means model:

```bash
target/release/forge serve fleurs.modele.json      # from: forge run fleurs.forge

curl http://127.0.0.1:8080/cluster -d '[{"longueur": 1.2, "largeur": 0.9},
  {"longueur": 6.1, "largeur": 2.2}]'
# {"clusters":[0,2],"distances":[[0.3,…],[…]]}
```

> [!WARNING]
> By default only this computer can reach the server. `--host 0.0.0.0` opens it to the network, with no
> password and no encryption: put it behind a reverse proxy that adds both.

### Keyboard shortcuts

| Key | Action |
|---|---|
| `Ctrl ↵` | Run the pipeline |
| `Ctrl S` | Save the project |
| `Ctrl Shift S` | Save the project as… |
| `Ctrl O` | Open a project |
| `/` | Search the block library |
| `Suppr` / `Delete` | Remove the selected block |
| `↵` | Add the block highlighted in the library |
| `Échap` / `Esc` | Cancel the current link or placement, otherwise deselect |

```mermaid
flowchart LR
    U([👤 User]) -->|draws blocks & wires| S[🖱️ Forge Lab]
    S -->|compiles to Pipeline| E[🔗 pipelines::executor]
    E -->|ExecEvent: started / epoch / finished| S
    E -->|models, reports| S
    S -->|pause · stop · cancel| E
    S <-->|.forge project| F[(💾 disk)]
```

## 🚀 Quick start

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) with 2024 edition support (1.85+)
- Python 3.9+ (only for the comparison benchmark)

```bash
git clone https://github.com/scotty974/Forge.git
cd Forge
```

### Launch Forge Lab

```bash
cd studio
cargo run --release
```

The app opens on an empty canvas. Drop a CSV on it, add a **Charger CSV** block, or open a saved
`.forge` project (`Ctrl O`) to get started.

> [!TIP]
> In debug builds the dependencies (the `ml` engine, Iced, wgpu) are still compiled with
> optimisations, so `cargo run` stays responsive while only the app itself recompiles quickly.
> On Windows the build embeds the app icon in the executable.

### Run the library demo

```bash
cd forge
cargo run --release
```

The demo builds a block pipeline in code and trains a multiple linear regression on
`data/immobilier.csv` (a real estate dataset: surface, bedrooms, distance to the center, year of
construction and floor → price in k€). It prints the column statistics and metrics, and writes
its plots to `result/`.

> [!NOTE]
> `data/` and `result/` are git-ignored. Put your CSV in `data/` before running. The loader only
> reads numeric columns.

### Run the tests

```bash
cd forge && cargo test
cd ../studio && cargo test
```

## 🛠️ Usage

The crate is named `ml`. There are two ways to use it.

### As a block pipeline

This is what Forge Lab runs under the hood. Blocks are connected port to port, and the types
are checked when you connect them:

```rust
use ml::{
    model::{callback::Control, evaluate::EvaluationReport},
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

// The report matches the model's task
match outputs[&(eval, REPORT.to_string())].as_report()? {
    EvaluationReport::Regression { r2, mae, .. } => println!("R² = {r2:.4}, MAE = {mae:.4}"),
    EvaluationReport::Classification { accuracy, f1, .. } => println!("accuracy = {accuracy:.4}, F1 = {f1:.4}"),
}
```

Use `execute(&p)` when you don't need the events. To train a classifier instead, swap the model
block for `BlockKind::LogisticRegression { lr, epochs, tol }` or `BlockKind::KNearestNeighbors { k }`
and point `SplitTarget` at a column of classes: whole numbers, or text. If other text columns go
through `BlockKind::OneHotEncode { target }`, give it the name of a text target so that it isn't turned
into features. A pipeline can hold several model blocks, each with its
own `Evaluate` block, to compare them on the same split.

### As plain functions

```rust
use ml::{
    input_treat::loader::load_csv,
    linear::multiple_linear::MultipleLinearRegression,
    model::{callback::Control, evaluate::{evaluate, EvaluationReport}, model::Model},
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
    if let EvaluationReport::Regression { r2, mae, .. } = evaluate(&model, &x_test, &y_test)? {
        println!("{} → R² = {r2:.4}, MAE = {mae:.4}", model.name());
    }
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
    if let EvaluationReport::Regression { r2, .. } =
        train_evaluate(model.as_mut(), &x_train, &y_train, &x_test, &y_test)?
    {
        println!("{:<30} R² = {r2:.4}", model.name());
    }
}
```

Classifiers work the same way on a target of whole numbers. `evaluate` reads `model.task()` and returns
classification metrics:

```rust
use ml::classification::{knn::KNearestNeighbors, regression_logistic::LogisticRegression};

// e.g. the Pima diabetes dataset, `Outcome` is 0 or 1 (scale x first, as above)
let mut models: Vec<Box<dyn Model>> = vec![
    Box::new(LogisticRegression::new(0.1, 10_000).with_tolerance(1e-6)),
    Box::new(KNearestNeighbors::new(5)),
];

for model in models.iter_mut() {
    if let EvaluationReport::Classification { accuracy, precision, recall, f1, .. } =
        train_evaluate(model.as_mut(), &x_train, &y_train, &x_test, &y_test)?
    {
        println!("{:<20} acc {accuracy:.3} · P {precision:.3} · R {recall:.3} · F1 {f1:.3}", model.name());
    }
}
```

#### More than two classes

When the training labels are anything other than 0 and 1 (`1, 2, 3`, or `3` to `8`), the same models
learn one class per distinct label. Labels don't have to start at 0 or follow each other, and ties go to
the smallest one. A target with more than 100 distinct values is refused: it looks like a number to predict.

```rust
use ml::{
    input_treat::loader::load_csv,
    model::{evaluate::{EvaluationReport, evaluate_with_names}, model::{Model, Task}, persist::ModelFile},
    tree::decision_tree::DecisionTree,
};

let dataset = load_csv("iris.csv")?;
let features = ["petal_length", "petal_width"];
// the target may also be a text column: class `i` is then called `names[i]`
let (x, y, names) = dataset.select_labels(&features, "species")?;
let mut model = DecisionTree::new(Task::Classification);
model.fit(&x, &y)?;

let classes = model.classes();                        // [0.0, 1.0, 2.0]
let shares = model.predict_class_proba(&x)?;          // one probability per class, for each row
let report = evaluate_with_names(&model, &x, &y, &names)?;
if let EvaluationReport::Classification { f1, matrix, .. } = &report {
    println!("macro F1 {f1:.3}");
    for c in matrix.per_class() {
        // a numeric target has no names: show the number
        let name = report.class_name(c.class).map_or(c.class.to_string(), str::to_string);
        println!("{name} : recall {:.3}", c.recall);
    }
}
let columns = features.map(String::from).to_vec();
ModelFile::new(&model, columns)?.with_class_names(&names).save("model.json")?;
```

**Test rows in a separate file.** `select_labels` numbers the labels it finds in one file, so calling it
on a test file that lacks a class would shift the numbers. Pass the training names instead:

```rust
let file = ModelFile::load("model.json")?;            // or keep `names` from the training file
let test = load_csv("iris_test.csv")?;
let (x_test, y_test) = test.select_labels_with(&features, "species", &file.class_names)?;
let report = evaluate_with_names(&file.build()?, &x_test, &y_test, &file.class_names)?;
```

A label the model never learned is an error that names it. `split_labels` and `split_labels_with` do the
same with every other numeric column as features, in file order. In a pipeline, the `Evaluate` block
matches the names by itself.

- Precision, recall and F1 are those of class 1 for a numeric 0/1 target, and the plain mean over the
  classes (macro average) otherwise. This includes a target with exactly two class names, in
  `evaluate_with_names`, cross-validation and grid search alike: neither name is "class 1" just
  because it comes second alphabetically. Two named classes still get a ROC curve; there is none
  beyond two classes.
- `predict_proba` is the probability of class 1, so it is `None` for other classes.
- A model with more than two classes, or with class names, is saved as a version 2 file, which older
  versions of Forge refuse. Other models are still saved as version 1.

Forge Lab, `forge run` and `forge serve` use the same models. A 0/1 column still reads as *oui / non* in
Forge Lab; any other target shows its class names or numbers everywhere, in the explanations too.

### Penalties: Ridge, Lasso, Elastic Net

`MultipleLinearRegression` and `LogisticRegression` take one `Penalty` on their weights. The bias is
never penalised. With `a` the strength and `r` the L1 share (`l1_ratio`), the loss is:

```
loss = data loss + a · ( r · Σ|w| + (1 − r) · Σ w² )
```

where the data loss is the MSE for the linear model and the mean log loss for the logistic one, for
the 0/1 weights or for each class's weights with softmax.

| `Penalty` | Penalty term | Effect |
|---|---|---|
| `None` (default) | 0 | unchanged results |
| `L2 { alpha }` | `a · Σ w²` | Ridge: shrinks every weight. `with_alpha(a)` is the same, and the last of `with_alpha` / `with_penalty` wins |
| `L1 { alpha }` | `a · Σ\|w\|` | Lasso: sets the weights of unhelpful columns to exactly 0 |
| `ElasticNet { alpha, l1_ratio }` | both, mixed by `r` | `r = 0` is exactly L2, `r = 1` exactly L1 |

```rust
use ml::{linear::multiple_linear::MultipleLinearRegression, model::{model::Model, penalty::Penalty}};

let mut model = MultipleLinearRegression::new(0.05, 5_000).with_penalty(Penalty::L1 { alpha: 0.3 });
model.fit(&x_train, &y_train)?;
println!("{:?}", model.weights());                    // e.g. [1.83, -0.81, 0.0]
```

- The L1 part uses a soft threshold after each gradient step (proximal gradient, ISTA), so weights
  become exactly 0 rather than very small. The loss history includes the penalty.
- Logistic regression applies the whole penalty in proximal form,
  `w ← threshold(w − lr·g, lr·l1) / (1 + 2·lr·l2)`, so it stays stable for any `alpha`. Linear
  regression keeps the explicit L2 gradient `2·l2·w` that Ridge always used (unchanged results), which
  needs `lr · a · (1 − r)` well below 1.
- A negative or non-finite strength, or `l1_ratio` outside [0, 1], is an `InvalidParameter` error
  before any training.
- To compare with scikit-learn, whose losses are scaled differently: `Lasso(alpha = a / 2)`;
  `ElasticNet(alpha = a·r/2 + a·(1 − r), l1_ratio = (a·r/2) / alpha)`; `LogisticRegression` with
  `C = 1 / (a·n)` for L1, `C = 1 / (2·a·n)` for L2, and `C = 1 / (n·a·(2 − r))` with
  `l1_ratio = r / (2 − r)` for Elastic Net, `n` being the number of rows.
- In grid search, `SearchSpace::MultipleLinearRegression` tries every `alpha` as Ridge, or as Elastic
  Net once `l1_ratio: Some(vec![…])` is given. `SearchSpace::LogisticRegression` takes the same two
  lists as options; `None` means no penalty.

### Clustering with k-means

`KMeans` groups rows that look alike, with no target. It is not a `Model` but a `Clusterer`, a model
kind of its own: `fit` takes only the rows, and `predict` returns the cluster of each row as a
`usize`, from `0` to `k − 1`. A clustering model can't be cross-validated, grid-searched or passed to
`evaluate`: the types don't allow it.

```rust
use ml::{cluster::{Clusterer, kmeans::{KMeans, elbow, elbow_curve}}, model::{callback::Control, evaluate::evaluate_clusters}};

let mut model = KMeans::new(3).with_seed(42);         // 10 restarts, 300 iterations at most
model.fit(&x)?;
let clusters = model.predict(&x)?;                    // [0, 2, 1, …]
let distances = model.transform(&x)?;                 // distance from each row to each centre
let (clusters, distances) = model.assign(&x)?;        // both in one pass
println!("{:?} · inertia {}", model.centers(), model.inertia());

let report = evaluate_clusters(&model, &x)?;          // ClusteringReport
println!("inertia {:.1} · silhouette {:?} · sizes {:?}", report.inertia, report.silhouette, report.sizes);
let curve = elbow(&KMeans::new(1).with_seed(42), &x, &[1, 2, 3, 4, 5, 6])?;  // pick k where it flattens

// inertia and silhouette per k, from the same fits, with progress (Control::Stop: Cancelled)
let points = elbow_curve(&KMeans::new(1).with_seed(42), &x, &[2, 3, 4, 5], &mut |done, total| {
    println!("{done}/{total}");
    Control::Continue
})?;                                                  // [ElbowPoint { k, inertia, silhouette }, …]
// one call before each restart; Stop keeps the best finished restart
model.fit_with_progress(&x, &mut |done, total| Control::Continue)?;
```

- It starts with k-means++ and refines with Lloyd's algorithm, like scikit-learn's
  `KMeans(algorithm="lloyd")`, whose rules it follows. It stops when no row changes cluster or when
  the centres move less than `with_tolerance` (1e-4) times the mean variance of the columns. An empty
  cluster takes the row farthest from its centre. `with_n_init` (10) restarts keep the run with the
  lowest inertia, and the same seed gives the same result. `with_init(centres)` starts from given
  centres, with a single run.
- Scale the columns first (`StandardScaler`): distances are Euclidean, so a column in thousands would
  outweigh one in units.
- `k = 0`, `k` above the number of rows or of *different* rows, empty data, rows of unequal width and
  non-finite values are `ForgeError`s.
- The silhouette, from −1 to 1, compares each row's distance to its own cluster with its distance to
  the next one. It compares every pair of rows, so `evaluate` computes it on at most 2,000 rows
  (`SILHOUETTE_MAX_ROWS`) drawn with a fixed seed; `metrics::clustering::silhouette` is always exact.
  It is `None` with one cluster, or one row per cluster.
- `elbow` checks every `k` before fitting any: an impossible one is an error that gives it.
  `elbow_curve` does the same, and adds the silhouette of each `k`'s model, computed like
  `evaluate_clusters` (same 2,000-row sample for every `k`); its inertias are exactly `elbow`'s.
- A pause (`Parallelism::with_pause`) holds every restart at its next Lloyd iteration, and a cancel
  (`with_cancel`) stops them there; neither changes the result of a run that goes to the end.
- In a pipeline, the `KMeans` block takes only `x` and gives a `clusterer` (with a `Progress` event
  before each restart), `SelectFeatures` gives the `x` of a dataset with no target (every numeric
  column, except an optional known label to leave out), and `ClusterReport`
  (`clusterer` and `x`) gives a `ClusteringReport`. These have their own port types: linking k-means
  to `Evaluate`, or a supervised model to `ClusterReport`, is refused when the graph is built.
- Saved k-means models hold the centres and the preprocessing, in a version 3 file that older
  versions of Forge refuse: `ModelFile::new_clusterer` writes one, `build_clusterer` reads it back
  (`build` is for models that predict a target, `build_estimator` accepts both). `forge serve`
  answers with the cluster and the distances on `/predict`, and for several rows at once on `/cluster`.

### Save a model and load it back

A `ModelFile` holds everything needed to predict from a raw row: column order, text categories,
fitted preprocessing and the model. It is also what **Exporter le modèle** writes in Forge Lab.

```rust
use std::collections::HashMap;
use ml::model::{model::Model, persist::ModelFile};

// after training: `scaler` is the fitted StandardScaler, `features` the column names in order
ModelFile::new(&model, features)?.with_target("prix_k_euros").with_step(&scaler).save("modele.json")?;

// later, in another program
let file = ModelFile::load("modele.json")?;
let model = file.build()?;
let record: HashMap<String, String> = [
    ("surface_m2", "70"), ("chambres", "3"), ("distance_centre_km", "5"),
    ("annee_construction", "1990"), ("etage", "2"),
].map(|(k, v)| (k.to_string(), v.to_string())).into();
let prediction = model.predict(&[file.row(&record)?])?; // scaling is applied by the model
```

A loaded model only predicts: calling `fit` on it is an error. Damaged, inconsistent or more recent
files are refused with a `ForgeError`. Files exported before this format (no `"format"` field) can't
be loaded: export the model again.

### Parallel training

Independent trainings run on several cores at once:

- the folds of `cross_validate`;
- every fold of every candidate of a `GridSearch`;
- the `n_init` restarts of `KMeans`, and every restart of every `k` in `elbow`;
- in Forge Lab, the points of the k curve and of the depth curve.

Each training stays on one thread. Results are collected in job order and combined in that order,
so reports, scores, chosen parameters and models are **bit for bit the same on any number of
threads**, and the same as on a single core. Progress and stop callbacks are always called on your
thread, in order, with the same values as on one thread. A job only starts early while it waits for
its turn: if the answer is `Control::Stop`, jobs that started early are cut short and discarded.
The pipeline still runs its blocks one after the other.

All cores are used by default. To use fewer, pass a `Parallelism`:

```rust
use ml::parallel::Parallelism;

let search = GridSearch::new(space.param_grid(), |p| space.build(p))
    .with_parallelism(Parallelism::new(4));                 // at most 4 threads
let mut kmeans = KMeans::new(5).with_parallelism(Parallelism::SEQUENTIAL); // one thread, no pool
// also: cross_validate_with_names(…, parallelism), BlockKind::run_with_parallelism,
// executor::execute_with(&pipeline, parallelism, &mut on_event)
```

`Parallelism::new(0)` and `Parallelism::default()` mean every core (every logical processor, as
`std::thread::available_parallelism` counts them); more than `MAX_THREADS_PER_CORE` (4) threads per
logical processor is brought back to that, and a pool never starts more threads than there are jobs.
Two settings compare equal when they ask for the same thing, not when they happen to use the same
number of threads. `Parallelism::leave_one_core()`
keeps one core free, which is what Forge Lab uses so that the window stays responsive. Threads come
from Forge's own pools (one per setting, started once and kept), never from rayon's global pool. Work
started from inside any rayon thread runs inline on that thread, so nested calls don't oversubscribe
the machine. This includes your own `par_iter`: a `GridSearch` called from it uses one thread. A
factory passed to `cross_validate` or `GridSearch` must be `Sync`: it is called from several threads.
At most as many folds are copied at once as there are threads.

- A panic in a job reaches you only if a one-thread run would have met it, after the same progress
  events; other running jobs are then told to stop.
- `Parallelism::with_pause(check)` pauses running trainings: while `check()` is true, each one waits
  at its next epoch and no new one starts. Forge Lab's **Pause** uses it, so paused trainings leave
  the CPU idle. k-means restarts wait at their next Lloyd iteration. Models without epochs
  (k-nearest neighbours, trees) finish the training they are in. A paused run keeps its threads:
  another run with the same setting waits until the pause ends.
- `Parallelism::with_cancel(check)` cancels: once `check()` is true, running trainings stop at their
  next epoch (Lloyd iteration for k-means), including the one the others wait for, none starts, and
  `cross_validate`, `GridSearch`, `KMeans::fit` and `elbow` return `ForgeError::Cancelled` with no
  result. A `Control::Stop` from a callback, by contrast, keeps what is finished. Forge Lab's
  **Annuler** uses it.

To time it on your machine: `cargo run --release --example bench_parallel` (1 thread, all cores but
one, all cores; system allocator). `--example bench_parallel_memory` runs the same jobs with the
counting allocator to report peak heap per phase; its parallel timings are slower, so don't compare
them.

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
│       ├── classification/   logistic regression, k-nearest neighbors
│       ├── cluster/          k-means
│       ├── tree/             decision tree (regression & classification)
│       ├── model/            Model trait, penalties, callbacks, evaluation, saved models
│       ├── pipelines/        blocks, values, graph, validation, executor
│       ├── model_selection/  k-fold, cross-validation, grid search, scoring
│       ├── parallel.rs       Parallelism: thread pools, jobs collected in order
│       ├── preprocessing/    StandardScaler
│       ├── input_treat/      CSV loader, Dataset, column statistics
│       ├── utils/            split, shuffle, statistics, sigmoid
│       ├── metrics/          MSE, RMSE, MAE, R² · confusion matrix, accuracy,
│       │                     precision, recall, F1, ROC & AUC, inertia,
│       │                     silhouette, distance
│       ├── plot/             loss & prediction charts
│       ├── bench/            timer, tracking allocator, JSON report
│       └── error/            ForgeError
├── studio/                   🖱️ Forge Lab, desktop app (Iced)
│   ├── build.rs              generates the icon, embeds it in the Windows .exe
│   ├── assets/fonts/         Inter (bundled UI font)
│   └── src/
│       ├── bin/forge.rs · cli.rs   `forge run` and `forge serve`, without the window
│       ├── lib.rs            what the app and `forge` share
│       ├── main.rs           app state, messages, update loop
│       ├── views.rs          pages, library, inspector, results panels
│       ├── editor.rs         canvas: drag, pan, zoom, wiring
│       ├── graph.rs          visual blocks mapped onto engine blocks
│       ├── runner.rs         compiles the graph and runs it on a thread
│       ├── project.rs        .forge project files (save / open)
│       ├── charts.rs         loss curve, scatter, confusion matrix, kNN plane
│       │                     & k curve, minimap, logo, icons
│       ├── files.rs          recent CSVs & projects, neighbouring CSVs
│       ├── style.rs · fmt.rs · icon.rs   look & feel, number formatting, app icon
│       └── shots.rs          scripted screenshots (debug only)
├── server/                   🌐 HTTP prediction API (crate `forge-server`, Axum)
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
    B -->|x, y| C[Séparer]
    C -->|x_train, x_test| D[Normaliser]
    D -->|x_train| E[Modèle: régression,<br/>logistique, kNN ou arbre]
    C -->|y_train| E
    E -->|model| F[Évaluer]
    D -->|x_test| F
    C -->|y_test| F
    F -->|report| G[📏 R² / MAE<br/>or accuracy / F1]
```

<details>
<summary><b>Scripted screenshots of Forge Lab</b></summary>

<br>

Debug builds can replay the demo pipeline and save a screenshot of each step, which is handy for
checking the UI without clicking through it:

```bash
cd studio
FORGE_SHOTS=../result/shots cargo run
```

To walk through your own file instead (guided start, results, prediction, explanation), also set
`FORGE_SHOTS_CSV=<file>`, `FORGE_SHOTS_TARGET=<column>` and `FORGE_SHOTS_MODEL=<block key>`, such as
`classification_tree`.

Without them, it needs `data/immobilier.csv`. Set `FORGE_SHOTS_FROM=<n>` to start from step *n*
(`20` replays only grid search and cross-validation), and `FORGE_SHOTS_SIZE=800x700` to check a
narrow window instead of the usual 1440 × 900. A narrow window makes the results page much longer:
`FORGE_SHOTS_PAGES=<n>` (up to 8) adds *n* more captures of it before the bottom of the page.

</details>

## 🗺️ Roadmap

- [x] Simple linear regression (closed form)
- [x] Multiple linear regression (gradient descent + early stopping)
- [x] Standard scaler, train/test split, regression metrics
- [x] Training callbacks
- [x] CSV loader with separator detection, a `Dataset` type and column statistics
- [x] Rust vs Python benchmark
- [x] Block pipeline engine (typed ports, validation, executor with events)
- [x] 🖱️ **Forge Lab**: build, run and evaluate pipelines with clicks
- [x] Live loss curve, pause / stop / cancel, model and report export
- [x] Save and reopen a project (`.forge`)
- [x] Logistic regression & classification metrics (confusion matrix, accuracy, precision, recall, F1)
- [x] k-Nearest Neighbors
- [x] RMSE in reports, ROC curve and AUC
- [x] Compare several models on the same split
- [x] Cross-validation and grid search
- [x] Save a trained model with its preprocessing, and load it back from the library
- [x] Train a `.forge` pipeline from the command line, and serve predictions over HTTP
- [ ] Open an exported model in Forge Lab
- [x] Multi-class classification in the library and the HTTP server, with numeric or text classes
- [x] Multi-class classification in Forge Lab
- [x] Regularization (Ridge / Lasso / Elastic Net) in the library and the HTTP server
- [x] k-Means clustering in the library and the HTTP server
- [x] Penalties and k-means in Forge Lab, `forge run` and `forge serve` (`/cluster`)
- [x] Decision trees
- [x] Parallel training with `rayon` (whole jobs: folds, candidates, k-means restarts, curves)

## 🤝 Contributing

This is a learning project, but ideas, issues and pull requests are welcome. Before opening a PR,
run these in both `forge/` and `studio/`:

```bash
cargo fmt
cargo clippy
cargo test
```

---

<div align="center">

Made with 🦀 and ☕ by [scotty974](https://github.com/scotty974)

</div>
