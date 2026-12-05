use serde::Serialize;
use serde_json::ser::Formatter;
use serde_json::Value;
use std::io;

struct PythonFormatter;

impl Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

pub fn dumps<T: Serialize + ?Sized>(value: &T) -> String {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, PythonFormatter);
    if value.serialize(&mut serializer).is_err() {
        return "null".to_string();
    }
    String::from_utf8(out).unwrap_or_default()
}

pub fn sse(payload: &Value) -> String {
    format!("data: {}\n\n", dumps(payload))
}

pub fn float(value: f32) -> Value {
    let shown = format!("{value}");
    let parsed: f64 = shown.parse().unwrap_or(value as f64);
    serde_json::Number::from_f64(parsed).map(Value::Number).unwrap_or(Value::Null)
}

pub fn rounded(value: f64, digits: i32) -> Value {
    let scale = 10f64.powi(digits);
    let shown = (value * scale).round() / scale;
    serde_json::Number::from_f64(shown).map(Value::Number).unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dumps_matches_python_separators() {
        assert_eq!(dumps(&json!({"a": [1, 2], "b": "ü"})), "{\"a\": [1, 2], \"b\": \"ü\"}");
        assert_eq!(sse(&json!({"delta": "x"})), "data: {\"delta\": \"x\"}\n\n");
    }

    #[test]
    fn floats_keep_their_short_form() {
        assert_eq!(float(0.7).to_string(), "0.7");
        assert_eq!(float(1.15).to_string(), "1.15");
        assert_eq!(float(1.0).to_string(), "1.0");
        assert_eq!(rounded(2.34567, 2).to_string(), "2.35");
    }
}
