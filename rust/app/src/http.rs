//! The HTTP surface of `server.py`: `/health`, `/predict`, `/outputs/{name}`, with the
//! statuses and JSON bodies FastAPI gives.

use std::sync::{Arc, OnceLock};

use axum::body::Body;
use axum::extract::{FromRequest, Multipart, Request};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::config::Config;
use crate::pipeline::{self, Models};

pub struct App {
    pub config: Config,
    pub models: Models,
}

static APP: OnceLock<Arc<App>> = OnceLock::new();

/// Makes the loaded models and settings the ones every request uses.
pub fn install(app: App) {
    let _ = APP.set(Arc::new(app));
}

fn json_response(status: StatusCode, body: &Value) -> Response {
    let mut response = (status, body.to_string()).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

fn detail(status: StatusCode, message: &str) -> Response {
    json_response(status, &json!({ "detail": message }))
}

fn method_not_allowed(allow: &'static str) -> Response {
    let mut response = detail(StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed");
    response
        .headers_mut()
        .insert(header::ALLOW, HeaderValue::from_static(allow));
    response
}

fn server_error() -> Response {
    (StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error").into_response()
}

/// `require_key`: the 401 FastAPI answers without a valid `X-API-Key`.
fn check_key(app: &App, req: &Request) -> Result<(), Response> {
    let key = req.headers().get("x-api-key").and_then(|v| v.to_str().ok());
    if key.is_some_and(|key| !key.is_empty() && app.config.key_is_valid(key)) {
        return Ok(());
    }
    let mut response = detail(StatusCode::UNAUTHORIZED, "invalid or missing API key");
    response
        .headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("ApiKey"));
    Err(response)
}

/// The query parameters of `/predict`, or the validation errors FastAPI lists.
#[derive(Debug, PartialEq)]
struct PredictQuery {
    conf: f64,
    rows: i64,
    save_image: bool,
}

fn query_error(kind: &str, name: &str, message: &str, input: &str) -> Value {
    json!({ "type": kind, "loc": ["query", name], "msg": message, "input": input })
}

/// An integer as pydantic reads it from a string: digits, or a float with no fraction.
fn parse_int(text: &str) -> Option<i64> {
    let text = text.trim();
    text.parse::<i64>().ok().or_else(|| {
        let float = text.parse::<f64>().ok()?;
        (float.is_finite() && float.fract() == 0.0 && float.abs() < 9e18).then_some(float as i64)
    })
}

/// A boolean as pydantic reads it from a string.
fn parse_bool(text: &str) -> Option<bool> {
    match text.to_ascii_lowercase().as_str() {
        "1" | "true" | "t" | "yes" | "y" | "on" => Some(true),
        "0" | "false" | "f" | "no" | "n" | "off" => Some(false),
        _ => None,
    }
}

fn parse_query(query: &str, config: &Config) -> Result<PredictQuery, Vec<Value>> {
    let mut parsed = PredictQuery {
        conf: config.conf,
        rows: config.max_rows,
        save_image: false,
    };
    // The last value of a repeated parameter wins; errors come in the order of the
    // handler's parameters.
    let last = |name: &str| {
        form_urlencoded::parse(query.as_bytes())
            .filter(|(key, _)| key == name)
            .last()
            .map(|(_, value)| value.into_owned())
    };
    let mut errors = Vec::new();
    if let Some(text) = last("conf") {
        match text.trim().parse::<f64>() {
            Ok(conf) => parsed.conf = conf,
            Err(_) => errors.push(query_error(
                "float_parsing",
                "conf",
                "Input should be a valid number, unable to parse string as a number",
                &text,
            )),
        }
    }
    if let Some(text) = last("rows") {
        match parse_int(&text) {
            Some(rows) => parsed.rows = rows,
            None => errors.push(query_error(
                "int_parsing",
                "rows",
                "Input should be a valid integer, unable to parse string as an integer",
                &text,
            )),
        }
    }
    if let Some(text) = last("save_image") {
        match parse_bool(&text) {
            Some(save) => parsed.save_image = save,
            None => errors.push(query_error(
                "bool_parsing",
                "save_image",
                "Input should be a valid boolean, unable to interpret input",
                &text,
            )),
        }
    }
    if errors.is_empty() {
        Ok(parsed)
    } else {
        Err(errors)
    }
}

/// What the body holds under `file`.
enum Upload {
    /// A file part: its name and bytes.
    File(String, Vec<u8>),
    /// A plain form value, which FastAPI refuses.
    Text(String),
}

/// The last `file` field of a multipart body. `None` when the body has none.
async fn read_upload(req: Request) -> Option<Upload> {
    let mut form = Multipart::from_request(req, &()).await.ok()?;
    let mut upload = None;
    while let Ok(Some(field)) = form.next_field().await {
        if field.name() != Some("file") {
            continue;
        }
        upload = Some(match field.file_name().map(str::to_owned) {
            Some(filename) => Upload::File(filename, field.bytes().await.ok()?.to_vec()),
            None => Upload::Text(field.text().await.ok()?),
        });
    }
    upload
}

async fn predict(app: Arc<App>, req: Request) -> Response {
    if let Err(response) = check_key(&app, &req) {
        return response;
    }
    let query = parse_query(req.uri().query().unwrap_or(""), &app.config);
    let upload = read_upload(req).await;
    let (query, filename, data) = match (query, upload) {
        (Ok(query), Some(Upload::File(filename, data))) => (query, filename, data),
        (query, upload) => {
            let mut errors = query.err().unwrap_or_default();
            match upload {
                Some(Upload::Text(text)) => errors.push(json!({
                    "type": "value_error", "loc": ["body", "file"],
                    "msg": "Value error, Expected UploadFile, received: <class 'str'>",
                    "input": text, "ctx": { "error": {} },
                })),
                Some(Upload::File(..)) => {}
                None => errors.push(json!({
                    "type": "missing", "loc": ["body", "file"],
                    "msg": "Field required", "input": null,
                })),
            }
            return json_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                &json!({ "detail": errors }),
            );
        }
    };
    let Some(img) = pipeline::decode_image(&data) else {
        return detail(StatusCode::BAD_REQUEST, "invalid image");
    };

    let worker = Arc::clone(&app);
    let (conf, rows) = (query.conf, query.rows);
    let predicted =
        tokio::task::spawn_blocking(move || worker.models.predict(&img, conf, rows)).await;
    let (results, canvas) = match predicted {
        Ok(Ok(done)) => done,
        Ok(Err(error)) => {
            eprintln!("predict failed: {error:#}");
            return server_error();
        }
        Err(_) => return server_error(),
    };

    println!("\n=== {filename} (rows={rows}) ===");
    for row in &results {
        let dob = row.tanggal_lahir.as_deref().unwrap_or("None");
        println!("Row {}: NIK={} | TGL={dob}", row.row, row.nik);
    }
    if results.is_empty() {
        println!("tidak ada nik terdeteksi");
    }

    let mut body = serde_json::Map::new();
    if query.save_image {
        let dir = app.config.output_dir.clone();
        let saved = tokio::task::spawn_blocking(move || {
            pipeline::save_image(&canvas, &filename, &dir).map(|name| (dir, name))
        })
        .await;
        let Ok(Ok((dir, name))) = saved else {
            return server_error();
        };
        body.insert(
            "image_path".into(),
            json!(dir.join(&name).to_string_lossy()),
        );
        body.insert("image_url".into(), json!(format!("/outputs/{name}")));
    }
    body.insert("results".into(), json!(results));
    json_response(StatusCode::OK, &Value::Object(body))
}

/// The content type FastAPI's `FileResponse` guesses from the file name.
fn content_type(name: &str) -> &'static str {
    match name
        .rsplit('.')
        .next()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("png") => "image/png",
        _ => "application/octet-stream",
    }
}

async fn get_output(app: Arc<App>, name: String) -> Response {
    // Only the last component of the name is used, so it cannot leave the folder.
    let name = name.rsplit('/').next().unwrap_or("");
    let path = app.config.output_dir.join(name);
    if name.is_empty() || name == "." || name == ".." || !path.is_file() {
        return detail(StatusCode::NOT_FOUND, "not found");
    }
    let kind = content_type(name);
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let mut response = Response::new(Body::from(bytes));
            response
                .headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static(kind));
            response
        }
        Err(_) => server_error(),
    }
}

/// Which route a decoded path belongs to, as Starlette matches it.
#[derive(Debug, PartialEq)]
enum Route<'a> {
    Health,
    Predict,
    /// `/outputs/{name}`: `name` is one path segment.
    Output(&'a str),
}

fn route(path: &str) -> Option<Route<'_>> {
    match path {
        "/health" => Some(Route::Health),
        "/predict" => Some(Route::Predict),
        _ => path
            .strip_prefix("/outputs/")
            .filter(|name| !name.is_empty() && !name.contains('/'))
            .map(Route::Output),
    }
}

/// Starlette's answer to a path with a trailing slash whose route has none: a 307 to it.
fn redirect_without_slash(req: &Request, path: &str) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .unwrap_or("");
    let query = req
        .uri()
        .query()
        .map(|q| format!("?{q}"))
        .unwrap_or_default();
    let target = format!("http://{host}{path}{query}");
    let mut response = StatusCode::TEMPORARY_REDIRECT.into_response();
    if let Ok(location) = HeaderValue::from_str(&target) {
        response.headers_mut().insert(header::LOCATION, location);
    }
    response
}

/// Answers one request as the original does.
pub async fn handle(req: Request) -> Response {
    let Some(app) = APP.get().cloned() else {
        return server_error();
    };
    let raw = req.uri().path().to_owned();
    let path = percent_encoding::percent_decode_str(&raw)
        .decode_utf8_lossy()
        .into_owned();
    let method = req.method().clone();
    let Some(found) = route(&path) else {
        return match path.strip_suffix('/') {
            Some(without) if route(without).is_some() => {
                redirect_without_slash(&req, raw.strip_suffix('/').unwrap_or(&raw))
            }
            _ => detail(StatusCode::NOT_FOUND, "Not Found"),
        };
    };
    match found {
        Route::Health if method == Method::GET => {
            json_response(StatusCode::OK, &json!({ "status": "ok" }))
        }
        Route::Health => method_not_allowed("GET"),
        Route::Predict if method == Method::POST => predict(app, req).await,
        Route::Predict => method_not_allowed("POST"),
        Route::Output(_) if method != Method::GET => method_not_allowed("GET"),
        Route::Output(name) => {
            if let Err(response) = check_key(&app, &req) {
                return response;
            }
            get_output(app, name.to_owned()).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config {
            model_dir: "m".into(),
            conf: 0.25,
            max_rows: 2,
            output_dir: "o".into(),
            api_keys: vec!["k".into()],
        }
    }

    #[test]
    fn query_defaults_come_from_the_settings() {
        let parsed = parse_query("", &config()).unwrap();
        assert_eq!(
            parsed,
            PredictQuery {
                conf: 0.25,
                rows: 2,
                save_image: false
            }
        );
    }

    #[test]
    fn query_values_are_read_leniently() {
        let parsed = parse_query("rows=5.0&conf=%200.3&save_image=Yes&rows=7", &config()).unwrap();
        assert_eq!(
            parsed,
            PredictQuery {
                conf: 0.3,
                rows: 7,
                save_image: true
            }
        );
        assert_eq!(parse_int("-1"), Some(-1));
        assert_eq!(parse_int("1.5"), None);
        assert_eq!(parse_bool("OFF"), Some(false));
        assert_eq!(parse_bool("2"), None);
    }

    #[test]
    fn bad_query_values_are_listed_in_parameter_order() {
        let errors = parse_query("save_image=maybe&rows=x&conf=abc", &config()).unwrap_err();
        let kinds: Vec<&str> = errors.iter().filter_map(|e| e["type"].as_str()).collect();
        assert_eq!(kinds, ["float_parsing", "int_parsing", "bool_parsing"]);
        assert_eq!(errors[1]["loc"], json!(["query", "rows"]));
        assert_eq!(errors[1]["input"], json!("x"));
    }

    #[test]
    fn error_fields_keep_fastapi_order() {
        let error = query_error("int_parsing", "rows", "bad", "x");
        let keys: Vec<&String> = error.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["type", "loc", "msg", "input"]);
    }

    #[test]
    fn routes_match_whole_segments() {
        assert_eq!(route("/health"), Some(Route::Health));
        assert_eq!(route("/predict"), Some(Route::Predict));
        assert_eq!(route("/outputs/a.jpg"), Some(Route::Output("a.jpg")));
        assert_eq!(route("/outputs/"), None);
        assert_eq!(route("/outputs/../.env"), None);
        assert_eq!(route("/health/"), None);
        assert_eq!(route("/"), None);
    }

    #[test]
    fn content_type_follows_the_extension() {
        assert_eq!(content_type("kk_ab12cd34.jpg"), "image/jpeg");
        assert_eq!(content_type("x.PNG"), "image/png");
        assert_eq!(content_type("x"), "application/octet-stream");
    }
}
