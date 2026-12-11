pub mod backend;
pub mod cli;
pub mod download;
pub mod engine_backend;
pub mod extract;
pub mod paths;
pub mod protocol;
pub mod pyjson;
pub mod registry;
pub mod server;
pub mod settings;
pub mod store;
pub mod tooling;
pub mod validate;

#[cfg(test)]
mod fake;
#[cfg(test)]
mod server_tests;
#[cfg(test)]
mod cli_tests;
#[cfg(test)]
mod extract_tests;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
