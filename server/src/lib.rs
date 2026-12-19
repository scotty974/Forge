//! Sert un modèle enregistré par HTTP : une autre application envoie une ligne de
//! données en JSON et reçoit la prédiction.
//!
//! - `GET /health` : le serveur répond ;
//! - `GET /model` : le modèle et les colonnes attendues ;
//! - `POST /predict` : une ligne `{"surface": 70, "ville": "Lyon"}`, avec les colonnes du
//!   fichier d'origine. Un regroupement (k-means) répond par le numéro du groupe et la
//!   distance de la ligne à chaque centre.
//! - `POST /cluster`, pour un regroupement seulement : plusieurs lignes d'un coup, en liste
//!   `[{…}, {…}]` ou `{"rows": [{…}, {…}]}` ; la réponse donne le groupe de chacune
//!   (`clusters`) et ses distances aux centres (`distances`), dans l'ordre envoyé.
//!
//! Les réponses sont en JSON, erreurs comprises : `{"error": "…"}`. Elles sont en anglais,
//! comme celles du moteur : elles s'adressent à un programme.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use ml::error::error::ForgeError;
use ml::metrics::classification::labels::is_binary;
use ml::model::model::{Model, Task};
use ml::cluster::Clusterer;
use ml::model::persist::{LoadedEstimator, ModelFile, SavedStep};
use serde::{Serialize, Serializer};
use serde_json::{Value, json};

/// Un modèle chargé, prêt à répondre.
pub struct Served {
    file: ModelFile,
    // un modèle qui prédit une cible, ou un regroupement (k-means)
    model: LoadedEstimator,
}

#[derive(Debug, Serialize)]
struct Prediction<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<&'a str>,
    prediction: Predicted<'a>,
    /// Oui / non : probabilité de la classe 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    probability: Option<f32>,
    /// Plus de deux classes, ou classes nommées : probabilité de chacune.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "as_object")]
    probabilities: Option<Vec<(String, f32)>>,
    /// Regroupement : distance au centre de chaque groupe (le groupe `j` en position `j`).
    #[serde(skip_serializing_if = "Option::is_none")]
    distances: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Predicted<'a> {
    /// La valeur prédite, ou la classe d'un oui / non (0 ou 1).
    Number(f32),
    /// La classe, d'une liste de nombres entiers ; ou le numéro du groupe d'un regroupement.
    Class(i64),
    /// La classe, d'une cible texte.
    Name(&'a str),
}

/// Un objet JSON qui garde l'ordre des classes.
fn as_object<S: Serializer>(pairs: &Option<Vec<(String, f32)>>, s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(pairs.iter().flatten().map(|(name, p)| (name, p)))
}

/// Réponse de `POST /cluster` : une entrée par ligne envoyée, dans l'ordre.
#[derive(Debug, Serialize)]
struct Clusters {
    clusters: Vec<usize>,
    /// `distances[i][j]` : de la ligne `i` au centre du groupe `j`.
    distances: Vec<Vec<f32>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<String>,
}

/// Au plus autant de lignes par requête `POST /cluster`.
pub const MAX_CLUSTER_ROWS: usize = 10_000;

/// Une réponse HTTP : le code et le corps JSON.
type Answer = (StatusCode, String);

fn refuse(status: StatusCode, message: impl Into<String>) -> Answer {
    (status, json!({ "error": message.into() }).to_string())
}

impl Served {
    pub fn load(path: &Path) -> Result<Served, ForgeError> {
        Served::new(ModelFile::load(path)?)
    }

    pub fn new(file: ModelFile) -> Result<Served, ForgeError> {
        let model = file.build_estimator()?;
        Ok(Served { file, model })
    }

    pub fn name(&self) -> &'static str {
        match &self.model {
            LoadedEstimator::Model(m) => m.name(),
            LoadedEstimator::Clusterer(c) => c.name(),
        }
    }

    /// Un regroupement (k-means) : il répond aussi à `POST /cluster`.
    pub fn is_clusterer(&self) -> bool {
        matches!(self.model, LoadedEstimator::Clusterer(_))
    }

    /// Réponse à `POST /cluster` : le groupe et les distances de chaque ligne envoyée.
    pub fn answer_rows(&self, body: &[u8]) -> Answer {
        match self.cluster(body) {
            Ok(c) => match serde_json::to_string(&c) {
                Ok(json) => (StatusCode::OK, json),
                Err(e) => refuse(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            },
            Err(refused) => refused,
        }
    }

    fn cluster(&self, body: &[u8]) -> Result<Clusters, Answer> {
        let LoadedEstimator::Clusterer(c) = &self.model else {
            return Err(refuse(StatusCode::CONFLICT, "this model predicts a target : use POST /predict"));
        };
        let sent: Value = serde_json::from_slice(body).map_err(|e| refuse(StatusCode::BAD_REQUEST, format!("invalid JSON : {e}")))?;
        let shape = "expected a list of rows [{…}, {…}] or {\"rows\": [{…}, {…}]}, each row an object : column name → value";
        let list = match sent {
            Value::Array(list) => list,
            Value::Object(mut o) if o.len() == 1 && o.contains_key("rows") => match o.remove("rows") {
                Some(Value::Array(list)) => list,
                _ => return Err(refuse(StatusCode::BAD_REQUEST, shape)),
            },
            _ => return Err(refuse(StatusCode::BAD_REQUEST, shape)),
        };
        if list.is_empty() {
            return Err(refuse(StatusCode::UNPROCESSABLE_ENTITY, "no row sent"));
        }
        if list.len() > MAX_CLUSTER_ROWS {
            return Err(refuse(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("{} rows sent : at most {MAX_CLUSTER_ROWS} per request", list.len()),
            ));
        }
        let (mut rows, mut warnings) = (Vec::with_capacity(list.len()), Vec::new());
        for (i, sent) in list.into_iter().enumerate() {
            let prefix = |(status, body): Answer| {
                // « row 3 : missing column « x » » : la ligne fautive, comptée à partir de 0
                let message = serde_json::from_str::<Value>(&body).ok().and_then(|v| v["error"].as_str().map(str::to_string)).unwrap_or(body);
                refuse(status, format!("row {i} : {message}"))
            };
            let Value::Object(sent) = sent else {
                return Err(refuse(StatusCode::BAD_REQUEST, format!("row {i} : expected one JSON object : column name → value")));
            };
            let (row, row_warnings) = self.read_row(sent).map_err(prefix)?;
            rows.push(row);
            warnings.extend(row_warnings.into_iter().map(|w| format!("row {i} : {w}")));
        }
        let (clusters, distances) = c.assign(&rows).map_err(|e| refuse(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        if let Some(i) = distances.iter().position(|d| !d.iter().all(|v| v.is_finite())) {
            return Err(refuse(StatusCode::UNPROCESSABLE_ENTITY, format!("row {i} : the distances are not finite numbers : check the values sent")));
        }
        Ok(Clusters { clusters, distances, warnings })
    }

    /// Réponse à `POST /predict`.
    pub fn answer(&self, body: &[u8]) -> Answer {
        match self.predict(body) {
            Ok(p) => match serde_json::to_string(&p) {
                Ok(json) => (StatusCode::OK, json),
                Err(e) => refuse(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            },
            Err(refused) => refused,
        }
    }

    fn predict(&self, body: &[u8]) -> Result<Prediction<'_>, Answer> {
        let sent: Value = serde_json::from_slice(body).map_err(|e| refuse(StatusCode::BAD_REQUEST, format!("invalid JSON : {e}")))?;
        let Value::Object(sent) = sent else {
            return Err(refuse(StatusCode::BAD_REQUEST, "expected one JSON object : column name → value"));
        };
        let (row, warnings) = self.read_row(sent)?;
        let unusable = |message: String| refuse(StatusCode::UNPROCESSABLE_ENTITY, message);
        let rows = [row];
        let failed = |e: ForgeError| refuse(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        let (mut probability, mut probabilities, mut distances) = (None, None, None);
        let prediction = match &self.model {
            // le groupe et les distances d'un seul passage
            LoadedEstimator::Clusterer(c) => {
                let (groups, d) = c.assign(&rows).map_err(failed)?;
                distances = d.into_iter().next();
                if !distances.iter().flatten().all(|d| d.is_finite()) {
                    return Err(unusable("the distances are not finite numbers : check the values sent".into()));
                }
                Predicted::Class(groups.first().copied().unwrap_or_default() as i64)
            }
            LoadedEstimator::Model(model) => {
                let predicted = model.predict(&rows).map_err(failed)?.first().copied();
                if self.lists_classes() {
                    let shares = model.predict_class_proba(&rows).map_err(failed)?.and_then(|p| p.into_iter().next());
                    probabilities = shares.map(|p| self.class_texts().into_iter().zip(p).collect::<Vec<_>>());
                } else {
                    probability = model.predict_proba(&rows).map_err(failed)?.and_then(|p| p.first().copied());
                }
                // JSON n'a ni infini ni NaN : ils partiraient en `null`, sans erreur
                let finite = probability.is_none_or(f32::is_finite) && probabilities.iter().flatten().all(|(_, p)| p.is_finite());
                let Some(predicted) = predicted.filter(|p| p.is_finite() && finite) else {
                    return Err(unusable("the prediction is not a finite number : check the values sent".into()));
                };
                match self.file.class_name(predicted) {
                    Some(name) => Predicted::Name(name),
                    None if self.lists_classes() => Predicted::Class(predicted as i64),
                    None => Predicted::Number(predicted),
                }
            }
        };
        Ok(Prediction { target: self.file.target.as_deref(), prediction, probability, probabilities, distances, warnings })
    }

    /// Une ligne envoyée, prête pour le modèle (préparation comprise), et ses avertissements.
    fn read_row(&self, sent: serde_json::Map<String, Value>) -> Result<(Vec<f32>, Vec<String>), Answer> {
        let unusable = |message: String| refuse(StatusCode::UNPROCESSABLE_ENTITY, message);

        // les mêmes textes que dans un CSV : c'est ce que `ModelFile::row` relit
        let wanted: HashSet<&str> = self.columns().map(|(name, _)| name).collect();
        let mut record = HashMap::new();
        for (name, value) in sent {
            // une colonne de plus (la cible, un identifiant) ne gêne pas
            if !wanted.contains(name.as_str()) {
                continue;
            }
            let text = match value {
                Value::String(s) => s,
                Value::Number(n) => n.to_string(),
                Value::Null => String::new(),
                Value::Bool(_) | Value::Array(_) | Value::Object(_) => {
                    return Err(unusable(format!("column « {name} » : expected a number or a text")));
                }
            };
            record.insert(name, text);
        }

        let row = self.file.row(&record).map_err(|e| {
            unusable(match e {
                ForgeError::UnknowColumn { name, .. } => format!("missing column « {name} »"),
                ForgeError::InvalidConfig { reason, .. } => reason,
                e => e.to_string(),
            })
        })?;
        // une catégorie inconnue compte comme une case vide : la prédiction reste possible,
        // mais une faute de frappe ne doit pas passer inaperçue
        let warnings = self
            .file
            .text_columns
            .iter()
            .filter_map(|c| {
                let value = record.get(&c.name)?.trim();
                let unknown = !value.is_empty() && !c.categories.iter().any(|k| k == value);
                unknown.then(|| format!("column « {} » : « {value} » was never seen in training, treated as empty", c.name))
            })
            .collect();
        Ok((row, warnings))
    }

    // les classes d'un modèle qui prédit une cible ; aucune pour un regroupement
    fn classes(&self) -> &[f32] {
        match &self.model {
            LoadedEstimator::Model(m) => m.classes(),
            LoadedEstimator::Clusterer(_) => &[],
        }
    }

    /// Classes à nommer dans les réponses. Non pour un oui / non numérique : 0 et 1, et une
    /// seule probabilité, suffisent ; ni pour un regroupement, qui n'a pas de classes.
    fn lists_classes(&self) -> bool {
        matches!(self.model, LoadedEstimator::Model(_)) && (!self.file.class_names.is_empty() || !is_binary(self.classes()))
    }

    /// Les classes du modèle, par leur nom ou leur numéro.
    fn class_texts(&self) -> Vec<String> {
        self.classes().iter().map(|&c| self.file.class_name(c).map_or_else(|| c.to_string(), str::to_string)).collect()
    }

    /// Les colonnes à envoyer, et leurs catégories pour une colonne de texte.
    fn columns(&self) -> impl Iterator<Item = (&str, Option<&[String]>)> {
        let encoded: HashSet<String> =
            self.file.text_columns.iter().flat_map(|t| t.categories.iter().map(|c| format!("{}_{c}", t.name))).collect();
        let numbers = self.file.features.iter().filter(move |f| !encoded.contains(*f)).map(|f| (f.as_str(), None));
        numbers.chain(self.file.text_columns.iter().map(|t| (t.name.as_str(), Some(t.categories.as_slice()))))
    }

    /// Réponse à `GET /model`.
    pub fn describe(&self) -> Value {
        let fills = self.file.prep.iter().any(|s| matches!(s, SavedStep::Impute { .. }));
        let columns: Vec<Value> = self
            .columns()
            .map(|(name, categories)| match categories {
                None => json!({ "name": name, "type": "number", "can_be_empty": fills }),
                Some(c) => json!({ "name": name, "type": "text", "can_be_empty": true, "values": c }),
            })
            .collect();
        let task = match &self.model {
            LoadedEstimator::Model(m) if m.task() == Task::Regression => "regression",
            LoadedEstimator::Model(_) => "classification",
            LoadedEstimator::Clusterer(_) => "clustering",
        };
        let mut about = json!({ "model": self.name(), "task": task, "target": self.file.target, "columns": columns });
        if let LoadedEstimator::Clusterer(c) = &self.model {
            about["k"] = json!(c.centers().len());
        }
        if self.lists_classes() {
            let named = !self.file.class_names.is_empty();
            about["classes"] = self
                .classes()
                .iter()
                .zip(self.class_texts())
                .map(|(&c, text)| if named { json!(text) } else { json!(c as i64) })
                .collect();
        }
        about
    }
}

fn reply((status, body): Answer) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
}

async fn health() -> Response {
    reply((StatusCode::OK, json!({ "status": "ok" }).to_string()))
}

async fn model(State(served): State<Arc<Served>>) -> Response {
    reply((StatusCode::OK, served.describe().to_string()))
}

async fn cluster(State(served): State<Arc<Served>>, body: Result<Bytes, BytesRejection>) -> Response {
    let body = match body {
        Ok(body) => body,
        Err(e) => return reply(refuse(e.status(), e.body_text())),
    };
    // beaucoup de lignes : le calcul ne doit pas bloquer les autres requêtes
    let answer = tokio::task::spawn_blocking(move || served.answer_rows(&body)).await;
    reply(answer.unwrap_or_else(|_| refuse(StatusCode::INTERNAL_SERVER_ERROR, "the clustering failed")))
}

async fn predict(State(served): State<Arc<Served>>, body: Result<Bytes, BytesRejection>) -> Response {
    let body = match body {
        Ok(body) => body,
        Err(e) => return reply(refuse(e.status(), e.body_text())),
    };
    // un gros modèle « plus proches voisins » calcule : /health doit continuer à répondre
    let answer = tokio::task::spawn_blocking(move || served.answer(&body)).await;
    reply(answer.unwrap_or_else(|_| refuse(StatusCode::INTERNAL_SERVER_ERROR, "the prediction failed")))
}

fn router(served: Served) -> Router {
    let routes = Router::new().route("/health", get(health)).route("/model", get(model)).route("/predict", post(predict));
    // `/cluster` n'existe que pour un regroupement : les autres modèles gardent leurs routes
    if served.is_clusterer() {
        return routes
            .route("/cluster", post(cluster))
            .fallback(async || reply(refuse(StatusCode::NOT_FOUND, "unknown path : use /health, /model, /predict or /cluster")))
            .method_not_allowed_fallback(async || {
                reply(refuse(StatusCode::METHOD_NOT_ALLOWED, "use GET for /health and /model, POST for /predict and /cluster"))
            })
            .with_state(Arc::new(served));
    }
    routes
        .fallback(async || reply(refuse(StatusCode::NOT_FOUND, "unknown path : use /health, /model or /predict")))
        .method_not_allowed_fallback(async || {
            reply(refuse(StatusCode::METHOD_NOT_ALLOWED, "use GET for /health and /model, POST for /predict"))
        })
        .with_state(Arc::new(served))
}

/// Répond jusqu'à Ctrl+C (ou SIGTERM), puis termine les requêtes en cours.
/// `ready` reçoit l'adresse réellement ouverte : utile avec le port 0.
pub fn serve(served: Served, address: SocketAddr, ready: impl FnOnce(SocketAddr)) -> std::io::Result<()> {
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(address).await?;
        ready(listener.local_addr()?);
        axum::serve(listener, router(served)).with_graceful_shutdown(stop_requested()).await
    })
}

async fn stop_requested() {
    let ctrl_c = async {
        if tokio::signal::ctrl_c().await.is_err() {
            // sans signal disponible, le serveur tourne jusqu'à la fin du processus
            std::future::pending::<()>().await;
        }
    };
    // l'arrêt demandé par un gestionnaire de services ou de conteneurs
    #[cfg(unix)]
    let terminate = async {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                term.recv().await;
            }
            Err(_) => std::future::pending().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::mpsc;

    fn served(json: Value) -> Served {
        Served::new(ModelFile::from_json(&json.to_string()).unwrap()).unwrap()
    }

    /// prix = 2 × surface + 10 si Lyon, 30 si Paris, + 5
    fn house(prep: Value) -> Served {
        served(json!({
            "format": "forge/model", "version": 1, "target": "prix",
            "features": ["surface", "ville_Lyon", "ville_Paris"],
            "text_columns": [{ "name": "ville", "categories": ["Lyon", "Paris"] }],
            "prep": prep,
            "model": { "type": "multiple_linear_regression", "weights": [2.0, 10.0, 30.0], "bias": 5.0 }
        }))
    }

    fn ask(s: &Served, body: &str) -> (u16, Value) {
        let (status, body) = s.answer(body.as_bytes());
        (status.as_u16(), serde_json::from_str(&body).unwrap())
    }

    #[test]
    fn a_row_gives_a_prediction() {
        let s = house(json!([]));
        assert_eq!(ask(&s, r#"{"surface": 70, "ville": "Lyon"}"#), (200, json!({ "target": "prix", "prediction": 155.0 })));
        // nombre écrit en texte, colonnes en plus, case de texte vide
        assert_eq!(ask(&s, r#"{"surface": " 70 ", "ville": null, "prix": true, "id": [1]}"#).1["prediction"], 145.0);
    }

    #[test]
    fn a_classifier_adds_the_probability_of_one() {
        let s = served(json!({
            "format": "forge/model", "version": 1, "features": ["x"],
            "model": { "type": "logistic_regression", "weights": [1.0], "bias": 0.0 }
        }));
        let (status, low) = ask(&s, r#"{"x": -2}"#);
        assert_eq!((status, &low["prediction"]), (200, &json!(0.0)));
        assert!((low["probability"].as_f64().unwrap() - 0.1192).abs() < 1e-3, "{low}");
        assert_eq!(ask(&s, r#"{"x": 2}"#).1["prediction"], 1.0);
        assert_eq!(s.describe()["task"], "classification");
        // rien de plus que pour un fichier d'avant les classes nommées
        assert!(low.get("probabilities").is_none() && s.describe().get("classes").is_none());
        assert!(s.answer(br#"{"x": 2}"#).1.starts_with(r#"{"prediction":1.0,"probability":0.88"#));
    }

    /// Trois classes : x grand et positif → la dernière, négatif → la première.
    fn three_classes(classes: Value, names: Value) -> Served {
        served(json!({
            "format": "forge/model", "version": 2, "features": ["x"], "class_names": names,
            "model": { "type": "softmax_regression", "classes": classes, "weights": [[-1.0], [0.0], [1.0]], "biases": [0.0, 0.0, 0.0] }
        }))
    }

    #[test]
    fn several_classes_give_one_probability_each() {
        let s = three_classes(json!([2, 10, 30]), json!([]));
        let (status, body) = s.answer(br#"{"x": 2}"#);
        assert_eq!(status, 200);
        // dans l'ordre des classes, pas celui des textes
        assert!(body.starts_with(r#"{"prediction":30,"probabilities":{"2":0.0"#), "{body}");
        let answer: Value = serde_json::from_str(&body).unwrap();
        let p = |class: &str| answer["probabilities"][class].as_f64().unwrap();
        assert!((p("2") + p("10") + p("30") - 1.0).abs() < 1e-5 && (p("30") - 0.8668).abs() < 1e-3, "{answer}");
        assert!(answer.get("probability").is_none());
        assert_eq!(s.describe()["classes"], json!([2, 10, 30]));
        assert_eq!(ask(&s, r#"{"x": 1e39}"#).0, 422);
    }

    #[test]
    fn every_kind_of_model_answers_with_its_own_classes() {
        let file = |model: Value| served(json!({ "format": "forge/model", "version": 2, "features": ["x"], "model": model }));
        let knn = file(json!({ "type": "k_nearest_neighbors", "k": 2, "x": [[0.0], [1.0], [9.0]], "y": [7.0, -4.0, 10.0] }));
        // une voix chacune : la plus petite étiquette
        assert_eq!(
            knn.answer(br#"{"x": 0}"#).1,
            r#"{"prediction":-4,"probabilities":{"-4":0.5,"7":0.5,"10":0.0}}"#
        );
        assert_eq!(knn.describe()["classes"], json!([-4, 7, 10]));
        let tree = file(json!({ "type": "decision_tree", "task": "classification", "n_features": 1, "classes": [3.0, 7.0, 10.0],
            "nodes": [{ "value": 7.0, "n_samples": 4, "shares": [0.25, 0.5, 0.25] }] }));
        assert_eq!(tree.answer(br#"{"x": 0}"#).1, r#"{"prediction":7,"probabilities":{"3":0.25,"7":0.5,"10":0.25}}"#);
    }

    #[test]
    fn a_clustering_model_gives_the_group_and_the_distances() {
        let s = served(json!({
            "format": "forge/model", "version": 3, "features": ["x", "y"],
            "model": { "type": "k_means", "centers": [[0.0, 0.0], [3.0, 4.0]] }
        }));
        assert_eq!(ask(&s, r#"{"x": 3, "y": 0}"#), (200, json!({ "prediction": 0, "distances": [3.0, 4.0] })));
        assert_eq!(ask(&s, r#"{"x": 3, "y": 4}"#).1["prediction"], 1);
        let about = s.describe();
        assert_eq!((&about["task"], &about["k"], about.get("classes")), (&json!("clustering"), &json!(2), None));
        // un programme d'avant le k-means ne le lirait pas : version 3 obligatoire
        let old = json!({
            "format": "forge/model", "version": 2, "features": ["x"],
            "model": { "type": "k_means", "centers": [[0.0]] }
        });
        assert!(ModelFile::from_json(&old.to_string()).unwrap_err().to_string().contains("k-means version 3"));
    }

    #[test]
    fn a_text_target_is_answered_by_name() {
        let s = three_classes(json!([0, 1, 2]), json!(["lys", "rose", "tulipe"]));
        let (_, answer) = ask(&s, r#"{"x": -3}"#);
        assert_eq!(answer["prediction"], "lys");
        assert!(answer["probabilities"]["lys"].as_f64().unwrap() > 0.9);
        assert_eq!(s.describe()["classes"], json!(["lys", "rose", "tulipe"]));
        // deux classes nommées : « la classe 1 » ne dirait rien au client
        let s = served(json!({
            "format": "forge/model", "version": 2, "features": ["x"], "class_names": ["non", "oui"],
            "model": { "type": "logistic_regression", "weights": [1.0], "bias": 0.0 }
        }));
        let (_, answer) = ask(&s, r#"{"x": 2}"#);
        assert_eq!(answer["prediction"], "oui");
        assert!((answer["probabilities"]["non"].as_f64().unwrap() - 0.1192).abs() < 1e-3 && answer.get("probability").is_none());
    }

    #[test]
    fn unusable_rows_are_refused_with_the_reason() {
        let s = house(json!([]));
        for (body, status, says) in [
            (r#"{"ville": "Lyon"}"#, 422, "missing column « surface »"),
            (r#"{"surface": 70}"#, 422, "missing column « ville »"),
            (r#"{"surface": "grand", "ville": "Lyon"}"#, 422, "« grand » is not a number"),
            (r#"{"surface": null, "ville": "Lyon"}"#, 422, "surface"),
            (r#"{"surface": true, "ville": "Lyon"}"#, 422, "surface"),
            (r#"{"surface": [70], "ville": "Lyon"}"#, 422, "surface"),
            (r#"{"surface": "NaN", "ville": "Lyon"}"#, 422, "surface"),
            (r#"{"surface": 3e38, "ville": "Lyon"}"#, 422, "finite"),
            (r#"{"surface": 70"#, 400, "invalid JSON"),
            ("", 400, "invalid JSON"),
            (r#"[{"surface": 70}]"#, 400, "one JSON object"),
        ] {
            let (got, answer) = ask(&s, body);
            assert!(got == status && answer["error"].as_str().unwrap().contains(says), "{body} : {got} {answer}");
        }
    }

    #[test]
    fn an_empty_number_is_filled_only_when_the_model_learned_how() {
        let s = house(json!([{ "step": "impute", "values": [50.0, 0.0, 0.0] }]));
        assert_eq!(ask(&s, r#"{"surface": null, "ville": "Lyon"}"#).1["prediction"], 115.0);
        // absente n'est pas vide : c'est plus probablement une erreur de nom
        assert_eq!(ask(&s, r#"{"Surface": 70, "ville": "Lyon"}"#).0, 422);
        assert_eq!(s.describe()["columns"][0]["can_be_empty"], true);
    }

    #[test]
    fn an_unknown_category_is_predicted_with_a_warning() {
        let s = house(json!([]));
        let (status, answer) = ask(&s, r#"{"surface": 70, "ville": "lyon"}"#);
        assert_eq!((status, &answer["prediction"]), (200, &json!(145.0)));
        assert!(answer["warnings"][0].as_str().unwrap().contains("« lyon »"), "{answer}");
    }

    #[test]
    fn the_model_lists_the_columns_of_the_original_file() {
        assert_eq!(
            house(json!([])).describe()["columns"],
            json!([
                { "name": "surface", "type": "number", "can_be_empty": false },
                { "name": "ville", "type": "text", "can_be_empty": true, "values": ["Lyon", "Paris"] },
            ])
        );
    }

    /// Une vraie requête : le code et le corps de la réponse.
    fn http(address: SocketAddr, method: &str, path: &str, body: &str) -> (u16, Value) {
        let mut c = TcpStream::connect(address).unwrap();
        write!(c, "{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
        // un corps refusé peut fermer la connexion avant la fin de l'envoi
        let _ = c.write_all(body.as_bytes());
        let mut text = String::new();
        let _ = c.read_to_string(&mut text);
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        assert!(head.to_lowercase().contains("content-type: application/json"), "{head}");
        (head[9..12].parse().unwrap(), serde_json::from_str(body).unwrap())
    }

    /// Un regroupement à deux groupes, après une normalisation : x et y en entrée.
    fn two_groups() -> Served {
        served(json!({
            "format": "forge/model", "version": 3, "features": ["x", "y"],
            "prep": [{ "step": "scale", "mean": [1.0, 2.0], "std": [2.0, 2.0] }],
            "model": { "type": "k_means", "centers": [[0.0, 0.0], [1.5, 2.0]] }
        }))
    }

    fn ask_rows(s: &Served, body: &str) -> (u16, Value) {
        let (status, json) = s.answer_rows(body.as_bytes());
        (status.as_u16(), serde_json::from_str(&json).unwrap())
    }

    #[test]
    fn cluster_takes_several_rows_in_order_and_gives_groups_and_distances() {
        let s = two_groups();
        assert!(s.is_clusterer());
        // (1, 2) devient (0, 0) ; (4, 6) devient (1,5 ; 2) : la préparation est appliquée
        let (status, answer) = ask_rows(&s, r#"[{"x": 4, "y": 6}, {"x": 1, "y": 2, "espece": "lys"}, {"x": "1", "y": 2}]"#);
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["clusters"], json!([1, 0, 0]));
        assert_eq!(answer["distances"], json!([[2.5, 0.0], [0.0, 2.5], [0.0, 2.5]]));
        assert!(answer.get("warnings").is_none());
        // la même chose sous « rows », et une ligne seule comme /predict
        assert_eq!(ask_rows(&s, r#"{"rows": [{"x": 4, "y": 6}, {"x": 1, "y": 2}]}"#).1["clusters"], json!([1, 0]));
        assert_eq!(ask(&s, r#"{"x": 4, "y": 6}"#).1["prediction"], 1);
    }

    #[test]
    fn cluster_names_the_row_that_cannot_be_read() {
        let s = two_groups();
        for (body, status, says) in [
            ("[", 400, "invalid JSON"),
            (r#"{"x": 1, "y": 2}"#, 400, "expected a list of rows"),
            (r#"{"rows": 3}"#, 400, "expected a list of rows"),
            ("[]", 422, "no row sent"),
            (r#"[{"x": 1, "y": 2}, 5]"#, 400, "row 1 : expected one JSON object"),
            (r#"[{"x": 1, "y": 2}, {"x": 1}]"#, 422, "row 1 : missing column « y »"),
            (r#"[{"x": "grand", "y": 2}]"#, 422, "row 0 : column « x » : « grand » is not a number"),
            (r#"[{"x": 1, "y": [2]}]"#, 422, "row 0 : column « y » : expected a number or a text"),
        ] {
            let (got, answer) = ask_rows(&s, body);
            let error = answer["error"].as_str().unwrap_or_default();
            assert!(got == status && error.contains(says), "{body} : {got} {answer}");
        }
        let many = format!("[{}]", vec![r#"{"x": 1, "y": 2}"#; MAX_CLUSTER_ROWS + 1].join(","));
        assert_eq!(ask_rows(&s, &many).0, 413);
        // un modèle qui prédit une cible n'a pas de groupes
        let house = house(json!([]));
        assert!(!house.is_clusterer());
        let (status, answer) = ask_rows(&house, r#"[{"surface": 70, "ville": "Paris"}]"#);
        assert_eq!((status, answer["error"].as_str().unwrap().contains("/predict")), (409, true));
    }

    #[test]
    fn the_cluster_route_exists_only_for_a_clustering_model() {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || serve(two_groups(), ([127, 0, 0, 1], 0).into(), move |a| tx.send(a).unwrap()).unwrap());
        let address = rx.recv().unwrap();
        let (status, answer) = http(address, "POST", "/cluster", r#"[{"x": 4, "y": 6}, {"x": 1, "y": 2}]"#);
        assert_eq!((status, &answer["clusters"]), (200, &json!([1, 0])));
        assert_eq!(http(address, "POST", "/cluster", r#"[{"x": 4}]"#).0, 422);
        assert_eq!(http(address, "POST", "/predict", r#"{"x": 4, "y": 6}"#).1["prediction"], 1);
        let (status, answer) = http(address, "GET", "/cluster", "");
        assert_eq!((status, answer["error"].as_str().unwrap()), (405, "use GET for /health and /model, POST for /predict and /cluster"));
        assert_eq!(http(address, "GET", "/nope", "").1["error"], "unknown path : use /health, /model, /predict or /cluster");

        // un modèle qui prédit une cible : routes et messages d'avant
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || serve(house(json!([])), ([127, 0, 0, 1], 0).into(), move |a| tx.send(a).unwrap()).unwrap());
        let address = rx.recv().unwrap();
        let (status, answer) = http(address, "POST", "/cluster", "[]");
        assert_eq!((status, answer["error"].as_str().unwrap()), (404, "unknown path : use /health, /model or /predict"));
        assert_eq!(http(address, "GET", "/predict", "").1["error"], "use GET for /health and /model, POST for /predict");
    }

    #[test]
    fn every_route_answers_in_json_over_http() {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || serve(house(json!([])), ([127, 0, 0, 1], 0).into(), move |a| tx.send(a).unwrap()).unwrap());
        let address = rx.recv().unwrap();
        assert_eq!(http(address, "GET", "/health", ""), (200, json!({ "status": "ok" })));
        assert_eq!(http(address, "GET", "/model", "").1["target"], "prix");
        assert_eq!(http(address, "POST", "/predict", r#"{"surface": 70, "ville": "Paris"}"#).1["prediction"], 175.0);
        assert_eq!(http(address, "POST", "/predict", "{}").0, 422);
        assert_eq!(http(address, "GET", "/predict", "").0, 405);
        assert_eq!(http(address, "GET", "/", "").0, 404);
        // déjà pris : une erreur, pas un serveur muet
        assert!(serve(house(json!([])), address, |_| panic!("port ouvert deux fois")).is_err());
    }
}
