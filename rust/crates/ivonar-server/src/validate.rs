use serde_json::{json, Map, Value};

#[derive(Debug, Default, Clone)]
pub struct Errors(pub Vec<Value>);

pub type Loc = Vec<Value>;

pub fn loc(parts: &[&str]) -> Loc {
    let mut out = vec![Value::from("body")];
    out.extend(parts.iter().map(|part| Value::from(*part)));
    out
}

pub fn at(base: &Loc, part: impl Into<Value>) -> Loc {
    let mut out = base.clone();
    out.push(part.into());
    out
}

impl Errors {
    pub fn add(&mut self, kind: &str, place: Loc, msg: &str, input: &Value) {
        self.0.push(json!({"type": kind, "loc": place, "msg": msg, "input": input}));
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn detail(&self) -> Value {
        Value::Array(self.0.clone())
    }
}

pub fn object<'a>(body: &'a Value, errors: &mut Errors) -> Option<&'a Map<String, Value>> {
    match body {
        Value::Object(map) => Some(map),
        other => {
            errors.add("model_attributes_type", vec![Value::from("body")], "Input should be a valid dictionary or object to extract fields from", other);
            None
        }
    }
}

fn present<'a>(map: &'a Map<String, Value>, key: &str, nullable: bool) -> Option<&'a Value> {
    match map.get(key) {
        None => None,
        Some(Value::Null) if nullable => None,
        Some(value) => Some(value),
    }
}

pub fn string(map: &Map<String, Value>, key: &str, place: Loc, nullable: bool, errors: &mut Errors) -> Option<String> {
    let value = present(map, key, nullable)?;
    match value {
        Value::String(text) => Some(text.clone()),
        other => {
            errors.add("string_type", place, "Input should be a valid string", other);
            None
        }
    }
}

pub fn float(map: &Map<String, Value>, key: &str, place: Loc, nullable: bool, errors: &mut Errors) -> Option<f64> {
    let value = present(map, key, nullable)?;
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => match text.trim().parse::<f64>() {
            Ok(parsed) => Some(parsed),
            Err(_) => {
                errors.add("float_parsing", place, "Input should be a valid number, unable to parse string as a number", value);
                None
            }
        },
        other => {
            errors.add("float_type", place, "Input should be a valid number", other);
            None
        }
    }
}

pub fn integer(map: &Map<String, Value>, key: &str, place: Loc, nullable: bool, errors: &mut Errors) -> Option<i64> {
    let value = present(map, key, nullable)?;
    match value {
        Value::Number(number) => {
            if let Some(whole) = number.as_i64() {
                return Some(whole);
            }
            if let Some(big) = number.as_u64() {
                return Some(big.min(i64::MAX as u64) as i64);
            }
            let real = number.as_f64().unwrap_or(f64::NAN);
            if real.fract() == 0.0 && real.is_finite() {
                Some(real as i64)
            } else {
                errors.add("int_from_float", place, "Input should be a valid integer, got a number with a fractional part", value);
                None
            }
        }
        Value::String(text) => match text.trim().parse::<i64>() {
            Ok(parsed) => Some(parsed),
            Err(_) => {
                errors.add("int_parsing", place, "Input should be a valid integer, unable to parse string as an integer", value);
                None
            }
        },
        other => {
            errors.add("int_type", place, "Input should be a valid integer", other);
            None
        }
    }
}

pub fn boolean(map: &Map<String, Value>, key: &str, place: Loc, nullable: bool, errors: &mut Errors) -> Option<bool> {
    let value = present(map, key, nullable)?;
    match value {
        Value::Bool(flag) => Some(*flag),
        Value::Number(number) if number.as_i64() == Some(0) => Some(false),
        Value::Number(number) if number.as_i64() == Some(1) => Some(true),
        Value::String(text) => match text.trim().to_lowercase().as_str() {
            "true" | "1" | "yes" | "on" | "t" | "y" => Some(true),
            "false" | "0" | "no" | "off" | "f" | "n" => Some(false),
            _ => {
                errors.add("bool_parsing", place, "Input should be a valid boolean, unable to interpret input", value);
                None
            }
        },
        other => {
            errors.add("bool_type", place, "Input should be a valid boolean", other);
            None
        }
    }
}

pub fn greater_than(value: Option<f64>, limit: f64, place: Loc, errors: &mut Errors) -> Option<f64> {
    let real = value?;
    if real > limit {
        return Some(real);
    }
    errors.add("greater_than", place, &format!("Input should be greater than {}", show(limit)), &number(real));
    None
}

pub fn at_least(value: Option<f64>, limit: f64, place: Loc, errors: &mut Errors) -> Option<f64> {
    let real = value?;
    if real >= limit {
        return Some(real);
    }
    errors.add("greater_than_equal", place, &format!("Input should be greater than or equal to {}", show(limit)), &number(real));
    None
}

pub fn at_most(value: Option<f64>, limit: f64, place: Loc, errors: &mut Errors) -> Option<f64> {
    let real = value?;
    if real <= limit {
        return Some(real);
    }
    errors.add("less_than_equal", place, &format!("Input should be less than or equal to {}", show(limit)), &number(real));
    None
}

pub fn length(value: Option<String>, min: usize, max: Option<usize>, place: Loc, errors: &mut Errors) -> Option<String> {
    let text = value?;
    let count = text.chars().count();
    if count < min {
        let unit = if min == 1 { "character" } else { "characters" };
        errors.add("string_too_short", place, &format!("String should have at least {min} {unit}"), &Value::from(text));
        return None;
    }
    if let Some(max) = max {
        if count > max {
            errors.add("string_too_long", place, &format!("String should have at most {max} characters"), &Value::from(text));
            return None;
        }
    }
    Some(text)
}

fn show(limit: f64) -> String {
    if limit.fract() == 0.0 {
        format!("{}", limit as i64)
    } else {
        format!("{limit}")
    }
}

fn number(value: f64) -> Value {
    if value.fract() == 0.0 && value.abs() < 9e15 {
        Value::from(value as i64)
    } else {
        serde_json::Number::from_f64(value).map(Value::Number).unwrap_or(Value::Null)
    }
}
