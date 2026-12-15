//! `kk-ocr`: reads NIK and birth date from photos of a Kartu Keluarga, over HTTP.

mod config;
mod draw;
mod geometry;
mod http;
mod image_ops;
mod ocr;
mod pipeline;
mod yolo;

use std::net::SocketAddr;

use axum::Router;
use axum::serve::ListenerExt;

#[tokio::main]
async fn main() {
    let app = match load() {
        Ok(app) => app,
        Err(error) => {
            eprintln!("kk-ocr: {error:#}");
            std::process::exit(1);
        }
    };
    http::install(app);
    // FastAPI, which this replaces, put no limit on an upload; neither does this.
    let app = Router::new()
        .fallback(http::handle)
        .layer(axum::extract::DefaultBodyLimit::disable());
    let port = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8000);
    let listener = match tokio::net::TcpListener::bind(SocketAddr::from(([0, 0, 0, 0], port))).await
    {
        Ok(listener) => listener,
        Err(error) => {
            eprintln!("kk-ocr: binding port {port}: {error}");
            std::process::exit(1);
        }
    };
    let listener = listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    let serving = axum::serve(listener, app).with_graceful_shutdown(shutdown_signal());
    if let Err(error) = serving.await {
        eprintln!("kk-ocr: {error}");
        std::process::exit(1);
    }
}

/// The settings and the three models, read once at start.
fn load() -> anyhow::Result<http::App> {
    let config = config::Config::load()?;
    std::fs::create_dir_all(&config.output_dir)?;
    let models = pipeline::Models::load(&config)?;
    Ok(http::App { config, models })
}

/// Ends when the process is asked to stop (Ctrl-C, or SIGTERM from Docker).
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let Ok(mut term) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        else {
            let _ = tokio::signal::ctrl_c().await;
            return;
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
