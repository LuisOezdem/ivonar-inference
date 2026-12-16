use std::cmp::Ordering;
use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::clock::{days_from_civil, Now};
use crate::repair;
use crate::zones::{self, Place};

pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const TOOLS_HEADER: &str = "XML tools:";
pub const FINAL_ANSWER: &str = "final_answer";
pub const CALCULATOR: &str = "calculator";
pub const DATETIME_TOOL: &str = "get_current_datetime";
const FOLLOWING: usize = 5;
pub const DIFFERENCE: &str = "compared with the user";
pub const BUILTIN_TOOLS: [&str; 2] = [CALCULATOR, DATETIME_TOOL];
pub const DATE_USAGE: &str =
    "dates only work as a difference: days_between(2026-12-03, 2026-12-25) or 2026-12-25 - 2026-12-03";

const CALCULATOR_DESCRIPTION: &str = "Evaluates an arithmetic expression and returns the numeric result. Supports + - * / // % ** and \
parentheses, the constants pi and e, and the functions sqrt, log, log10, exp, sin, cos, tan, abs, \
round, floor and ceil. Days between two dates: days_between(2026-12-03, 2026-12-25) or \
2026-12-25 - 2026-12-03.";
const MAX_BODY: usize = 20_000;
const MAX_EXPRESSION: usize = 500;
const MAX_EXPONENT: f64 = 10_000.0;
const MAX_INT_BITS: u64 = 4_000;
const MAX_DEPTH: usize = 60;
const MAX_PARENS: usize = 200;
const MAX_STEPS: usize = 10;
const MAX_STEP_LENGTH: usize = 80;
const MAX_JSON_DEPTH: usize = 1000;
const MAX_INT_DIGITS: usize = 4300;
const TOO_LARGE: &str = "the result is too large";
const DOMAIN: &str = "math domain error";

static DECIMAL_RANGES: OnceLock<Vec<(u32, u32)>> = OnceLock::new();
static ALNUM_RANGES: OnceLock<Vec<(u32, u32)>> = OnceLock::new();
static NONPRINTABLE_RANGES: OnceLock<Vec<(u32, u32)>> = OnceLock::new();

fn ranges(data: &'static str, cell: &'static OnceLock<Vec<(u32, u32)>>) -> &'static [(u32, u32)] {
    cell.get_or_init(|| {
        let numbers: Vec<u32> = data.split_ascii_whitespace().filter_map(|n| n.parse().ok()).collect();
        let mut cursor = 0u32;
        numbers
            .chunks(2)
            .map(|pair| {
                let start = cursor + pair[0];
                let end = start + pair.get(1).copied().unwrap_or(0);
                cursor = end;
                (start, end)
            })
            .collect()
    })
}

fn range_of(table: &[(u32, u32)], code: u32) -> Option<(u32, u32)> {
    let index = table.partition_point(|&(_, end)| end <= code);
    table.get(index).copied().filter(|&(start, _)| start <= code)
}

fn is_space(c: char) -> bool {
    matches!(
        c,
        '\t'..='\r'
            | '\u{1c}'..='\u{1f}'
            | ' '
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

fn decimal_value(c: char) -> Option<u32> {
    if c.is_ascii() {
        return if c.is_ascii_digit() { Some(c as u32 - '0' as u32) } else { None };
    }
    range_of(ranges(DECIMAL_TABLE, &DECIMAL_RANGES), c as u32).map(|(start, _)| (c as u32 - start) % 10)
}

fn is_decimal(c: char) -> bool {
    decimal_value(c).is_some()
}

fn is_alnum(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphanumeric()
    } else {
        range_of(ranges(ALNUM_TABLE, &ALNUM_RANGES), c as u32).is_some()
    }
}

fn is_alpha(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        is_alnum(c) && !c.is_numeric()
    }
}

fn is_word(c: char) -> bool {
    c == '_' || is_alnum(c)
}

fn is_printable(c: char) -> bool {
    if c.is_ascii() {
        (' '..='~').contains(&c)
    } else {
        range_of(ranges(NONPRINTABLE_TABLE, &NONPRINTABLE_RANGES), c as u32).is_none()
    }
}

fn py_strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

fn py_lstrip(text: &str) -> &str {
    text.trim_start_matches(is_space)
}

fn py_rstrip(text: &str) -> &str {
    text.trim_end_matches(is_space)
}

fn chars_of(text: &str) -> Vec<char> {
    text.chars().collect()
}

fn skip_space(chars: &[char], mut index: usize) -> usize {
    while index < chars.len() && is_space(chars[index]) {
        index += 1;
    }
    index
}

fn trim(mut digits: Vec<u32>) -> Vec<u32> {
    while digits.last() == Some(&0) {
        digits.pop();
    }
    digits
}

fn mag_cmp(a: &[u32], b: &[u32]) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn mag_add(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out = Vec::with_capacity(long.len() + 1);
    let mut carry = 0u64;
    for (index, &digit) in long.iter().enumerate() {
        let sum = digit as u64 + short.get(index).copied().unwrap_or(0) as u64 + carry;
        out.push(sum as u32);
        carry = sum >> 32;
    }
    if carry > 0 {
        out.push(carry as u32);
    }
    out
}

fn mag_sub(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = a.to_vec();
    sub_in_place(&mut out, b);
    out
}

fn sub_in_place(a: &mut Vec<u32>, b: &[u32]) {
    let mut borrow = 0i64;
    for (index, slot) in a.iter_mut().enumerate() {
        let mut digit = *slot as i64 - b.get(index).copied().unwrap_or(0) as i64 - borrow;
        if digit < 0 {
            digit += 1 << 32;
            borrow = 1;
        } else {
            borrow = 0;
        }
        *slot = digit as u32;
    }
    while a.last() == Some(&0) {
        a.pop();
    }
}

fn mag_mul(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u32; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u64;
        for (j, &y) in b.iter().enumerate() {
            let value = x as u64 * y as u64 + out[i + j] as u64 + carry;
            out[i + j] = value as u32;
            carry = value >> 32;
        }
        let mut k = i + b.len();
        while carry > 0 {
            let value = out[k] as u64 + carry;
            out[k] = value as u32;
            carry = value >> 32;
            k += 1;
        }
    }
    trim(out)
}

fn mag_mul_small_add(a: &[u32], factor: u32, add: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + 1);
    let mut carry = add as u64;
    for &digit in a {
        let value = digit as u64 * factor as u64 + carry;
        out.push(value as u32);
        carry = value >> 32;
    }
    if carry > 0 {
        out.push(carry as u32);
    }
    trim(out)
}

fn mag_small_divmod(a: &[u32], divisor: u32) -> (Vec<u32>, u32) {
    let mut out = vec![0u32; a.len()];
    let mut rest = 0u64;
    for index in (0..a.len()).rev() {
        let current = (rest << 32) | a[index] as u64;
        out[index] = (current / divisor as u64) as u32;
        rest = current % divisor as u64;
    }
    (trim(out), rest as u32)
}

fn mag_bits(a: &[u32]) -> u64 {
    match a.last() {
        None => 0,
        Some(&top) => (a.len() as u64 - 1) * 32 + (32 - top.leading_zeros()) as u64,
    }
}

fn mag_bit(a: &[u32], index: u64) -> bool {
    let limb = (index / 32) as usize;
    limb < a.len() && (a[limb] >> (index % 32)) & 1 == 1
}

fn mag_low_nonzero(a: &[u32], bits: u64) -> bool {
    let limbs = (bits / 32) as usize;
    let shift = bits % 32;
    if a.iter().take(limbs).any(|&digit| digit != 0) {
        return true;
    }
    shift > 0 && limbs < a.len() && a[limbs] & ((1u32 << shift) - 1) != 0
}

fn mag_shl(a: &[u32], bits: u64) -> Vec<u32> {
    if a.is_empty() {
        return Vec::new();
    }
    let limbs = (bits / 32) as usize;
    let shift = (bits % 32) as u32;
    let mut out = vec![0u32; limbs];
    if shift == 0 {
        out.extend_from_slice(a);
    } else {
        let mut carry = 0u32;
        for &digit in a {
            out.push((digit << shift) | carry);
            carry = digit >> (32 - shift);
        }
        out.push(carry);
    }
    trim(out)
}

fn mag_shr(a: &[u32], bits: u64) -> Vec<u32> {
    let limbs = (bits / 32) as usize;
    if limbs >= a.len() {
        return Vec::new();
    }
    let shift = (bits % 32) as u32;
    let source = &a[limbs..];
    if shift == 0 {
        return source.to_vec();
    }
    let mut out = Vec::with_capacity(source.len());
    for index in 0..source.len() {
        let high = source.get(index + 1).copied().unwrap_or(0);
        out.push((source[index] >> shift) | (high << (32 - shift)));
    }
    trim(out)
}

fn shift_left_one(value: &mut Vec<u32>, bit: bool) {
    let mut carry = bit as u32;
    for digit in value.iter_mut() {
        let next = *digit >> 31;
        *digit = (*digit << 1) | carry;
        carry = next;
    }
    if carry != 0 {
        value.push(carry);
    }
}

fn mag_divmod(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
    if b.is_empty() || mag_cmp(a, b) == Ordering::Less {
        return (Vec::new(), a.to_vec());
    }
    if b.len() == 1 {
        let (quotient, rest) = mag_small_divmod(a, b[0]);
        return (quotient, if rest == 0 { Vec::new() } else { vec![rest] });
    }
    let mut quotient = vec![0u32; a.len()];
    let mut rest: Vec<u32> = Vec::with_capacity(b.len() + 1);
    for index in (0..mag_bits(a)).rev() {
        shift_left_one(&mut rest, mag_bit(a, index));
        if mag_cmp(&rest, b) != Ordering::Less {
            sub_in_place(&mut rest, b);
            quotient[(index / 32) as usize] |= 1 << (index % 32);
        }
    }
    (trim(quotient), rest)
}

fn mag_to_u64(a: &[u32]) -> u64 {
    a.first().copied().unwrap_or(0) as u64 | (a.get(1).copied().unwrap_or(0) as u64) << 32
}

fn mag_pow10(exponent: u64) -> Vec<u32> {
    let mut result = vec![1u32];
    let mut base = vec![10u32];
    let mut rest = exponent;
    while rest > 0 {
        if rest & 1 == 1 {
            result = mag_mul(&result, &base);
        }
        rest >>= 1;
        if rest > 0 {
            base = mag_mul(&base, &base);
        }
    }
    result
}

fn pow2(exponent: i64) -> f64 {
    if exponent >= -1022 {
        f64::from_bits(((exponent + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (exponent + 1074))
    }
}

fn round_to_f64(magnitude: &[u32], exponent: i64, sticky: bool) -> Option<f64> {
    if magnitude.is_empty() {
        return Some(0.0);
    }
    let top = mag_bits(magnitude) as i64 - 1 + exponent;
    if top > 1023 {
        return None;
    }
    let mut unit = if top >= -1022 { top - 52 } else { -1074 };
    let drop = unit - exponent;
    let mut mantissa;
    if drop <= 0 {
        mantissa = mag_to_u64(&mag_shl(magnitude, (-drop) as u64));
    } else {
        mantissa = mag_to_u64(&mag_shr(magnitude, drop as u64));
        let half = mag_bit(magnitude, (drop - 1) as u64);
        let below = sticky || mag_low_nonzero(magnitude, (drop - 1) as u64);
        if half && (below || mantissa & 1 == 1) {
            mantissa += 1;
        }
        if mantissa == 1u64 << 53 {
            mantissa >>= 1;
            unit += 1;
            if unit + 52 > 1023 {
                return None;
            }
        }
    }
    Some(mantissa as f64 * pow2(unit))
}

fn decompose(value: f64) -> (u64, i64) {
    let bits = value.abs().to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & ((1u64 << 52) - 1);
    if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1u64 << 52), exponent - 1075)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Default, Hash)]
pub struct BigInt {
    negative: bool,
    magnitude: Vec<u32>,
}

impl BigInt {
    fn from_parts(negative: bool, magnitude: Vec<u32>) -> BigInt {
        let magnitude = trim(magnitude);
        let negative = negative && !magnitude.is_empty();
        BigInt { negative, magnitude }
    }

    pub fn zero() -> BigInt {
        BigInt::default()
    }

    pub fn from_u64(value: u64) -> BigInt {
        BigInt::from_parts(false, vec![value as u32, (value >> 32) as u32])
    }

    pub fn from_i64(value: i64) -> BigInt {
        BigInt::from_parts(value < 0, BigInt::from_u64(value.unsigned_abs()).magnitude)
    }

    pub fn parse(text: &str) -> Option<BigInt> {
        let (negative, digits) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut magnitude: Vec<u32> = Vec::new();
        for chunk in digits.as_bytes().chunks(9) {
            let value = chunk.iter().fold(0u32, |acc, &b| acc * 10 + (b - b'0') as u32);
            magnitude = mag_mul_small_add(&magnitude, 10u32.pow(chunk.len() as u32), value);
        }
        Some(BigInt::from_parts(negative, magnitude))
    }

    pub fn from_f64(value: f64) -> BigInt {
        if !value.is_finite() || value == 0.0 {
            return BigInt::zero();
        }
        let (mantissa, exponent) = decompose(value);
        let base = vec![mantissa as u32, (mantissa >> 32) as u32];
        let magnitude = if exponent >= 0 {
            mag_shl(&trim(base), exponent as u64)
        } else {
            mag_shr(&trim(base), (-exponent) as u64)
        };
        BigInt::from_parts(value < 0.0, magnitude)
    }

    pub fn is_zero(&self) -> bool {
        self.magnitude.is_empty()
    }

    pub fn is_negative(&self) -> bool {
        self.negative
    }

    pub fn is_odd(&self) -> bool {
        self.magnitude.first().is_some_and(|digit| digit & 1 == 1)
    }

    pub fn bit_length(&self) -> u64 {
        mag_bits(&self.magnitude)
    }

    pub fn negated(&self) -> BigInt {
        BigInt::from_parts(!self.negative, self.magnitude.clone())
    }

    pub fn abs(&self) -> BigInt {
        BigInt::from_parts(false, self.magnitude.clone())
    }

    pub fn add(&self, other: &BigInt) -> BigInt {
        if self.negative == other.negative {
            return BigInt::from_parts(self.negative, mag_add(&self.magnitude, &other.magnitude));
        }
        match mag_cmp(&self.magnitude, &other.magnitude) {
            Ordering::Less => BigInt::from_parts(other.negative, mag_sub(&other.magnitude, &self.magnitude)),
            _ => BigInt::from_parts(self.negative, mag_sub(&self.magnitude, &other.magnitude)),
        }
    }

    pub fn sub(&self, other: &BigInt) -> BigInt {
        self.add(&other.negated())
    }

    pub fn mul(&self, other: &BigInt) -> BigInt {
        BigInt::from_parts(self.negative != other.negative, mag_mul(&self.magnitude, &other.magnitude))
    }

    pub fn div_mod_floor(&self, other: &BigInt) -> (BigInt, BigInt) {
        let (quotient, rest) = mag_divmod(&self.magnitude, &other.magnitude);
        let mut quotient = BigInt::from_parts(self.negative != other.negative, quotient);
        let mut rest = BigInt::from_parts(self.negative, rest);
        if !rest.is_zero() && rest.negative != other.negative {
            quotient = quotient.sub(&BigInt::from_u64(1));
            rest = rest.add(other);
        }
        (quotient, rest)
    }

    pub fn pow(&self, exponent: u32) -> BigInt {
        let mut result = BigInt::from_u64(1);
        let mut base = self.clone();
        let mut rest = exponent;
        while rest > 0 {
            if rest & 1 == 1 {
                result = result.mul(&base);
            }
            rest >>= 1;
            if rest > 0 {
                base = base.mul(&base);
            }
        }
        result
    }

    pub fn to_f64(&self) -> Option<f64> {
        round_to_f64(&self.magnitude, 0, false).map(|value| if self.negative { -value } else { value })
    }

    pub fn to_i64(&self) -> Option<i64> {
        if self.magnitude.len() > 2 {
            return None;
        }
        let value = mag_to_u64(&self.magnitude);
        if self.negative {
            if value <= i64::MAX as u64 + 1 {
                Some((value as i128).wrapping_neg() as i64)
            } else {
                None
            }
        } else {
            i64::try_from(value).ok()
        }
    }

    pub fn to_u64(&self) -> Option<u64> {
        if self.negative || self.magnitude.len() > 2 {
            None
        } else {
            Some(mag_to_u64(&self.magnitude))
        }
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &BigInt) -> Ordering {
        match (self.negative, other.negative) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => mag_cmp(&self.magnitude, &other.magnitude),
            (true, true) => mag_cmp(&other.magnitude, &self.magnitude),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &BigInt) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }
        let mut chunks = Vec::new();
        let mut current = self.magnitude.clone();
        while !current.is_empty() {
            let (quotient, rest) = mag_small_divmod(&current, 1_000_000_000);
            chunks.push(rest);
            current = quotient;
        }
        let mut text = String::new();
        if self.negative {
            text.push('-');
        }
        if let Some(first) = chunks.last() {
            text.push_str(&first.to_string());
        }
        for chunk in chunks.iter().rev().skip(1) {
            text.push_str(&format!("{chunk:09}"));
        }
        f.write_str(&text)
    }
}

fn int_true_divide(a: &BigInt, b: &BigInt) -> Option<f64> {
    let negative = a.negative != b.negative;
    let sign = |value: f64| if negative { -value } else { value };
    if a.is_zero() {
        return Some(sign(0.0));
    }
    let shift = 55 - (a.bit_length() as i64 - b.bit_length() as i64);
    let (numerator, denominator) = if shift >= 0 {
        (mag_shl(&a.magnitude, shift as u64), b.magnitude.clone())
    } else {
        (a.magnitude.clone(), mag_shl(&b.magnitude, (-shift) as u64))
    };
    let (quotient, rest) = mag_divmod(&numerator, &denominator);
    round_to_f64(&quotient, -shift, !rest.is_empty()).map(sign)
}

fn shortest_digits(value: f64) -> (String, i64) {
    let text = format!("{:e}", value.abs());
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text.as_str(), "0"));
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let point = exponent.parse::<i64>().unwrap_or(0) + 1;
    let (closest, first) = exact_digits_from(value.abs(), digits.len(), point - 1);
    let trimmed = closest.trim_end_matches('0');
    let candidate = format!("{trimmed}e{}", first + 1 - trimmed.len() as i64);
    if candidate.parse::<f64>().ok() == Some(value.abs()) {
        (trimmed.to_string(), first + 1)
    } else {
        (digits, point)
    }
}

fn exact_digits(value: f64, count: usize) -> (String, i64) {
    let text = format!("{:e}", value.abs());
    let estimate = text.split_once('e').and_then(|(_, exponent)| exponent.parse::<i64>().ok()).unwrap_or(0);
    exact_digits_from(value, count, estimate)
}

fn exact_digits_from(value: f64, count: usize, estimate: i64) -> (String, i64) {
    let (mantissa, exponent) = decompose(value);
    let base = trim(vec![mantissa as u32, (mantissa >> 32) as u32]);
    let low = mag_pow10(count as u64 - 1);
    let high = mag_pow10(count as u64);
    let mut first = estimate;
    loop {
        let scale = count as i64 - 1 - first;
        let mut numerator = base.clone();
        let mut denominator = vec![1u32];
        if exponent >= 0 {
            numerator = mag_shl(&numerator, exponent as u64);
        } else {
            denominator = mag_shl(&denominator, (-exponent) as u64);
        }
        if scale >= 0 {
            numerator = mag_mul(&numerator, &mag_pow10(scale as u64));
        } else {
            denominator = mag_mul(&denominator, &mag_pow10((-scale) as u64));
        }
        let (mut quotient, rest) = mag_divmod(&numerator, &denominator);
        if mag_cmp(&quotient, &high) != Ordering::Less {
            first += 1;
            continue;
        }
        if mag_cmp(&quotient, &low) == Ordering::Less {
            first -= 1;
            continue;
        }
        let twice = mag_shl(&rest, 1);
        let up = match mag_cmp(&twice, &denominator) {
            Ordering::Greater => true,
            Ordering::Equal => quotient.first().is_some_and(|d| d & 1 == 1),
            Ordering::Less => false,
        };
        if up {
            quotient = mag_add(&quotient, &[1]);
            if mag_cmp(&quotient, &high) == Ordering::Equal {
                quotient = low.clone();
                first += 1;
            }
        }
        return (BigInt::from_parts(false, quotient).to_string(), first);
    }
}

fn layout_digits(digits: &str, point: i64, exponential: bool, dot_zero: bool) -> String {
    if exponential {
        let mut text = digits[..1].to_string();
        if digits.len() > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
        }
        let exponent = point - 1;
        text.push_str(&format!("e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs()));
        return text;
    }
    if point <= 0 {
        return format!("0.{}{}", "0".repeat((-point) as usize), digits);
    }
    let point = point as usize;
    if point >= digits.len() {
        let mut text = format!("{}{}", digits, "0".repeat(point - digits.len()));
        if dot_zero {
            text.push_str(".0");
        }
        return text;
    }
    format!("{}.{}", &digits[..point], &digits[point..])
}

pub fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    let (digits, point) = shortest_digits(value);
    format!("{sign}{}", layout_digits(&digits, point, point <= -4 || point > 16, true))
}

pub fn format_general(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0");
    }
    let precision = precision.max(1);
    let (digits, first) = exact_digits(value.abs(), precision);
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    let point = first + 1;
    format!("{sign}{}", layout_digits(digits, point, point <= -4 || point > precision as i64, false))
}

const DECIMAL_TABLE: &str = "1632 10 134 10 198 10 412 10 118 10 118 10 118 10 118 10 118 10 118 10 118 10 118 10 118 10 96 \
    10 118 10 70 10 278 10 70 10 1862 10 38 10 300 10 128 10 166 10 6 10 182 10 86 10 134 10 6 10 \
    35270 10 678 10 38 10 198 10 22 10 86 10 406 10 21270 10 1414 10 2182 10 812 10 128 10 60 10 \
    144 10 278 10 342 10 118 10 374 10 102 10 102 10 422 10 102 10 758 10 246 10 70 10 422 10 19206 \
    10 86 10 134 10 27764 50 2368 10 422 10 502 10 1110 10 4758 10";

const ALNUM_TABLE: &str = "170 1 7 2 1 1 3 2 1 3 1 23 1 31 1 458 4 12 14 5 7 1 1 1 129 5 1 2 2 4 1 1 6 1 1 3 1 1 1 20 1 83 \
    1 139 8 166 1 38 2 1 6 41 71 27 4 4 45 43 21 10 4 2 1 99 1 1 15 2 7 15 2 1 16 1 1 30 29 89 11 1 \
    14 43 9 2 4 1 5 22 4 1 9 1 3 1 23 25 7 11 5 24 1 6 17 42 58 54 3 1 18 1 7 10 4 10 1 16 4 8 2 2 \
    2 22 1 7 1 1 3 4 3 1 16 1 13 2 1 3 4 12 2 6 2 1 8 6 4 2 2 22 1 7 1 2 1 2 1 2 31 4 1 1 7 10 2 3 \
    16 9 1 3 1 22 1 7 1 2 1 5 3 1 18 1 15 2 4 10 9 1 11 8 2 2 2 22 1 7 1 2 1 5 3 1 30 2 1 3 4 10 1 \
    7 11 1 1 6 3 3 1 4 3 2 1 1 1 2 3 2 3 3 3 12 22 1 21 13 18 8 1 3 1 23 1 16 3 1 26 3 2 1 2 2 4 10 \
    8 7 1 1 4 8 1 3 1 23 1 10 1 5 3 1 31 2 1 2 4 10 1 2 17 9 1 3 1 41 2 1 16 1 5 3 1 10 4 19 1 6 5 \
    18 3 24 1 9 1 1 2 7 31 10 17 48 1 2 12 7 9 10 39 2 1 1 1 5 1 24 1 1 1 10 1 2 9 1 2 5 1 1 9 10 2 \
    4 32 1 31 20 12 8 1 36 27 5 115 43 20 11 6 6 4 4 3 1 3 2 7 3 4 13 12 1 1 10 6 38 1 1 5 1 2 43 1 \
    333 1 4 2 7 1 1 1 4 2 41 1 4 2 33 1 4 2 7 1 1 1 4 2 15 1 57 1 4 2 67 14 20 3 16 16 86 2 6 3 620 \
    2 17 1 26 5 75 3 11 7 18 13 19 14 18 14 13 1 3 15 52 35 1 4 1 3 10 6 10 22 10 6 89 7 5 2 34 1 1 \
    5 70 10 31 39 40 2 5 11 44 4 26 6 11 37 23 9 53 43 10 6 10 13 1 93 47 17 8 3 10 41 30 13 56 26 \
    36 28 10 3 49 2 9 7 43 2 3 41 4 1 6 1 2 3 1 5 192 64 278 2 6 2 38 2 6 2 8 1 1 1 1 1 1 1 31 2 53 \
    1 7 1 1 3 3 1 7 3 4 2 6 4 13 5 3 1 7 115 2 2 6 5 11 6 13 101 1 4 1 2 10 1 1 3 5 6 1 1 1 1 1 1 4 \
    1 11 2 4 5 5 4 1 1 58 726 60 78 22 630 30 1132 229 6 4 3 2 9 1 2 38 1 1 5 1 2 56 7 1 16 23 9 7 \
    1 7 1 7 1 7 1 7 1 7 1 7 1 7 80 1 469 3 25 9 7 5 2 5 4 86 6 3 1 90 1 4 5 43 1 94 3 4 10 32 48 16 \
    32 10 30 8 1 15 32 10 39 15 320 6592 64 22157 67 46 2 269 3 28 20 47 16 31 2 80 39 9 2 103 2 64 \
    5 2 1 1 1 5 24 16 1 3 1 4 1 23 13 6 10 52 14 50 28 10 24 6 3 1 1 2 1 38 10 23 25 29 7 47 28 11 \
    6 5 1 25 1 41 23 3 1 8 4 10 6 23 3 1 3 50 1 1 3 2 2 5 2 1 1 1 24 3 2 11 7 3 12 6 2 6 2 6 9 7 1 \
    7 1 43 1 14 6 115 13 10 6 11172 12 23 4 49 8452 366 2 106 38 7 12 5 5 1 1 10 1 13 1 5 1 1 1 2 1 \
    2 1 108 33 363 18 64 2 54 40 12 116 5 1 135 19 10 7 26 6 26 11 89 3 6 2 6 2 6 2 3 35 12 1 26 1 \
    19 1 2 1 15 2 14 34 123 12 45 12 57 17 2 244 29 3 49 16 27 4 36 9 30 5 38 10 30 2 36 4 8 1 5 42 \
    158 2 10 6 36 4 36 4 40 8 52 12 11 1 15 1 7 1 2 1 11 1 15 1 7 1 2 67 311 9 22 10 8 24 6 1 42 1 \
    9 69 6 2 1 1 44 1 2 3 1 2 23 2 31 2 38 8 9 48 19 1 2 5 33 4 26 70 56 4 20 2 47 15 4 1 3 1 29 10 \
    9 23 31 1 32 32 8 1 28 6 5 16 54 10 22 2 27 5 26 23 7 80 73 55 51 13 51 7 42 12 10 294 31 1 42 \
    6 2 78 40 8 22 11 4 27 18 46 28 20 23 12 53 26 30 1 2 2 1 13 45 32 25 7 10 9 36 15 10 4 1 2 1 8 \
    35 3 1 12 48 14 4 11 11 1 1 4 20 11 18 1 25 19 2 63 7 1 1 1 4 1 15 1 10 7 47 17 10 11 8 2 2 2 \
    22 1 7 1 2 1 5 3 1 18 1 12 5 158 53 18 4 5 10 5 3 30 48 20 2 1 1 8 10 166 47 41 4 36 48 20 1 11 \
    10 38 43 13 1 7 10 54 27 21 12 4 7 185 44 116 83 12 8 2 1 2 8 1 2 1 24 15 1 1 1 14 10 70 8 2 39 \
    16 1 1 1 28 1 10 40 7 1 21 1 11 46 19 1 18 73 263 9 1 37 17 1 15 29 5 30 112 7 1 2 1 38 21 1 9 \
    10 6 6 1 2 1 32 14 1 7 10 310 19 15 1 1 13 1 34 28 10 86 1 15 21 43 922 102 111 17 196 2636 97 \
    15 1072 17 6 4025 583 8633 569 7 31 1 10 6 79 1 10 6 30 18 48 16 4 12 10 1 7 1 21 5 19 688 87 \
    105 75 5 1 66 13 64 2 1 1 28 6136 8 1238 42 9 8935 4 1 7 1 2 1 291 15 1 29 3 2 1 14 4 8 396 \
    2308 107 5 13 3 9 7 10 5670 20 12 20 108 25 135 85 1 71 1 2 2 1 2 2 2 4 1 12 1 1 1 7 1 65 1 4 2 \
    8 1 7 1 28 1 4 1 5 1 1 3 7 1 340 2 25 1 25 1 31 1 25 1 31 1 25 1 31 1 25 1 31 1 25 1 8 2 50 \
    1792 31 6 6 261 62 146 45 10 7 2 10 4 1 321 30 18 44 4 10 470 28 4 10 742 7 1 4 1 2 1 15 1 197 \
    2 9 48 68 7 1 4 10 791 59 1 3 1 4 76 45 1 15 194 4 1 27 1 2 1 1 2 1 1 10 1 4 1 1 1 1 6 1 4 1 1 \
    1 1 1 1 3 1 2 1 1 2 1 1 1 1 1 1 1 1 1 1 2 1 1 2 4 1 7 1 4 1 4 1 1 1 10 1 17 5 3 1 5 1 17 580 13 \
    2787 10 1030 42720 32 4154 6 222 2 5762 14 7473 3103 542 1506 4939 5 4192";

const NONPRINTABLE_TABLE: &str = "128 33 12 1 714 2 6 4 7 1 1 1 20 1 397 1 38 2 50 2 3 1 55 8 27 4 6 17 22 1 192 1 48 2 59 2 101 \
    14 59 2 49 2 15 1 28 2 1 1 11 5 31 9 74 1 161 1 8 2 2 2 22 1 7 1 1 3 4 2 9 2 2 2 4 8 1 4 2 1 5 \
    2 25 2 3 1 6 4 2 2 22 1 7 1 2 1 2 1 2 2 1 1 5 4 2 2 3 3 1 7 4 1 1 7 17 10 3 1 9 1 3 1 22 1 7 1 \
    2 1 5 2 10 1 3 1 3 2 1 15 4 2 12 7 7 1 3 1 8 2 2 2 22 1 7 1 2 1 5 2 9 2 2 2 3 7 3 4 2 1 5 2 18 \
    10 2 1 6 3 3 1 4 3 2 1 1 1 2 3 2 3 3 3 12 4 5 3 3 1 4 2 1 6 1 14 21 5 13 1 3 1 23 1 16 2 9 1 3 \
    1 4 7 2 1 3 2 1 2 4 2 10 7 22 1 3 1 23 1 10 1 5 2 9 1 3 1 4 7 2 6 2 1 4 2 10 1 3 12 13 1 3 1 51 \
    1 3 1 6 4 16 2 26 1 3 1 18 3 24 1 9 1 1 2 7 3 1 4 6 1 1 1 8 6 10 2 3 12 58 4 29 37 2 1 1 1 5 1 \
    24 1 1 1 23 2 5 1 1 1 7 1 10 2 4 32 72 1 36 4 39 1 36 1 15 1 13 37 198 1 1 5 1 2 377 1 4 2 7 1 \
    1 1 4 2 41 1 4 2 33 1 4 2 7 1 1 1 4 2 15 1 57 1 4 2 67 2 32 3 26 6 86 2 6 2 640 1 28 3 89 7 22 \
    9 24 9 20 12 13 1 3 1 2 12 94 2 10 6 10 6 14 1 11 6 89 7 43 5 70 10 31 1 12 4 12 4 1 3 42 2 5 \
    11 44 4 26 6 11 3 62 2 65 1 29 2 11 6 10 6 14 2 31 49 77 3 47 1 116 8 60 3 15 3 60 7 43 2 11 8 \
    43 5 534 2 6 2 38 2 6 2 8 1 1 1 1 1 1 1 31 2 53 1 15 1 14 2 6 1 19 2 3 1 9 17 24 8 47 17 2 2 27 \
    1 13 3 33 15 33 15 140 4 663 25 11 21 1812 2 32 1 349 5 45 1 1 5 1 2 56 7 2 14 24 9 7 1 7 1 7 1 \
    7 1 7 1 7 1 7 1 7 1 126 34 26 1 89 12 214 26 12 5 63 1 86 2 103 5 43 1 94 1 84 12 47 1 29293 3 \
    55 9 348 20 184 8 203 5 2 1 1 1 5 24 59 3 10 6 56 8 70 8 12 6 116 11 30 3 78 1 11 4 33 1 55 9 \
    14 2 10 2 103 24 28 10 6 2 6 2 6 9 7 1 7 1 60 4 126 2 10 6 11172 12 23 4 49 4 2048 6400 366 2 \
    106 38 7 12 5 5 26 1 5 1 1 1 2 1 2 1 125 16 445 2 54 7 1 32 42 6 51 1 19 1 4 4 5 1 135 4 190 3 \
    6 2 6 2 6 2 3 3 7 1 7 13 2 2 12 1 26 1 19 1 2 1 15 2 14 34 123 5 3 4 45 3 88 1 13 3 1 47 46 130 \
    29 3 49 15 28 4 36 9 30 5 43 5 30 1 37 4 14 42 158 2 10 6 36 4 36 4 40 8 52 11 12 1 15 1 7 1 2 \
    1 11 1 15 1 7 1 2 67 311 9 22 10 8 24 6 1 42 1 9 69 6 2 1 1 44 1 2 3 1 2 23 1 72 8 9 48 19 1 2 \
    5 33 3 27 5 1 64 56 4 20 2 50 1 2 5 8 1 3 1 29 2 3 4 10 7 9 7 64 32 39 4 12 9 54 3 29 2 27 5 26 \
    7 4 12 7 80 73 55 51 13 51 7 46 8 10 294 31 1 42 1 3 2 2 75 43 8 42 22 26 38 28 20 23 9 78 4 36 \
    9 62 1 5 13 25 7 10 6 53 1 18 8 39 9 96 1 20 11 18 1 47 62 7 1 1 1 4 1 15 1 11 6 59 5 10 6 4 1 \
    8 2 2 2 22 1 7 1 2 1 5 1 10 2 2 2 3 2 1 6 1 5 7 2 7 3 5 139 92 1 5 30 72 8 10 166 54 2 38 34 69 \
    11 10 6 13 19 58 6 10 54 27 2 15 4 23 185 60 100 83 12 8 2 1 2 8 1 2 1 30 1 2 2 12 9 10 70 8 2 \
    46 2 11 27 72 8 83 13 73 7 10 246 9 1 45 1 14 10 29 3 32 2 22 1 14 73 7 1 2 1 44 3 1 1 2 1 9 8 \
    10 6 6 1 2 1 37 1 2 1 6 7 10 310 25 7 17 1 41 3 28 86 1 15 50 13 923 102 111 1 5 11 196 2636 99 \
    13 1072 16 22 4010 583 8633 569 7 31 1 10 4 81 1 10 6 30 2 6 10 70 10 10 1 7 1 21 5 19 688 91 \
    101 75 4 57 7 17 64 5 11 2 14 6136 8 1238 42 9 8935 4 1 7 1 2 1 291 15 1 29 3 2 1 14 4 8 396 \
    2308 107 5 13 3 9 7 10 2 4 4704 46 2 23 9 116 60 246 10 39 2 74 8 112 21 70 122 20 12 20 12 87 \
    9 25 135 85 1 71 1 2 2 1 2 2 2 4 1 12 1 1 1 7 1 65 1 4 2 8 1 7 1 28 1 4 1 5 1 1 3 7 1 340 2 292 \
    2 702 15 5 1 15 1104 31 6 6 213 7 1 17 2 7 1 2 1 5 5 62 33 1 112 45 3 14 2 10 4 2 320 31 17 58 \
    5 1 464 42 742 7 1 4 1 2 1 15 1 197 2 16 41 76 4 10 4 2 785 68 76 61 194 4 1 27 1 2 1 1 2 1 1 \
    10 1 4 1 1 1 1 6 1 4 1 1 1 1 1 1 3 1 2 1 1 2 1 1 1 1 1 1 1 1 1 1 2 1 1 2 4 1 7 1 4 1 4 1 1 1 10 \
    1 17 5 3 1 5 1 17 52 2 270 44 4 100 12 15 2 15 1 15 1 37 10 174 56 29 13 44 4 9 7 2 14 6 154 \
    984 4 17 3 13 3 119 4 95 6 12 4 1 15 12 4 56 8 10 6 40 8 30 2 2 78 340 12 14 2 13 3 9 7 46 1 7 \
    8 14 4 9 7 9 7 147 1 55 37 10 1030 42720 32 4154 6 222 2 5762 14 7473 3103 542 1506 4939 5 4192 \
    712016 240 196112";

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(BigInt),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

pub type JsonMap = Vec<(String, Json)>;

pub fn lookup<'a>(entries: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    entries.iter().find(|(name, _)| name == key).map(|(_, value)| value)
}

fn has_key(entries: &[(String, Json)], key: &str) -> bool {
    entries.iter().any(|(name, _)| name == key)
}

fn insert_entry(entries: &mut Vec<(String, Json)>, key: String, value: Json) {
    match entries.iter_mut().find(|(name, _)| *name == key) {
        Some(entry) => entry.1 = value,
        None => entries.push((key, value)),
    }
}

impl Json {
    pub fn str(value: impl Into<String>) -> Json {
        Json::Str(value.into())
    }

    pub fn int(value: i64) -> Json {
        Json::Int(BigInt::from_i64(value))
    }

    pub fn object(entries: Vec<(&str, Json)>) -> Json {
        Json::Object(entries.into_iter().map(|(key, value)| (key.to_string(), value)).collect())
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(entries) => lookup(entries, key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(text) => Some(text),
            _ => None,
        }
    }

    pub fn from_serde(value: &serde_json::Value) -> Json {
        match value {
            serde_json::Value::Null => Json::Null,
            serde_json::Value::Bool(flag) => Json::Bool(*flag),
            serde_json::Value::Number(number) => {
                if let Some(value) = number.as_i64() {
                    Json::Int(BigInt::from_i64(value))
                } else if let Some(value) = number.as_u64() {
                    Json::Int(BigInt::from_u64(value))
                } else {
                    Json::Float(number.as_f64().unwrap_or(f64::NAN))
                }
            }
            serde_json::Value::String(text) => Json::Str(text.clone()),
            serde_json::Value::Array(items) => Json::Array(items.iter().map(Json::from_serde).collect()),
            serde_json::Value::Object(map) => {
                Json::Object(map.iter().map(|(key, value)| (key.clone(), Json::from_serde(value))).collect())
            }
        }
    }

    pub fn to_serde(&self) -> serde_json::Value {
        match self {
            Json::Null => serde_json::Value::Null,
            Json::Bool(flag) => serde_json::Value::Bool(*flag),
            Json::Int(value) => {
                if let Some(small) = value.to_i64() {
                    serde_json::Value::from(small)
                } else if let Some(small) = value.to_u64() {
                    serde_json::Value::from(small)
                } else {
                    value
                        .to_f64()
                        .and_then(serde_json::Number::from_f64)
                        .map_or(serde_json::Value::Null, serde_json::Value::Number)
                }
            }
            Json::Float(value) => {
                serde_json::Number::from_f64(*value).map_or(serde_json::Value::Null, serde_json::Value::Number)
            }
            Json::Str(text) => serde_json::Value::String(text.clone()),
            Json::Array(items) => serde_json::Value::Array(items.iter().map(Json::to_serde).collect()),
            Json::Object(entries) => {
                let mut map = serde_json::Map::new();
                for (key, value) in entries {
                    map.insert(key.clone(), value.to_serde());
                }
                serde_json::Value::Object(map)
            }
        }
    }
}

fn type_name(value: &Json) -> &'static str {
    match value {
        Json::Null => "NoneType",
        Json::Bool(_) => "bool",
        Json::Int(_) => "int",
        Json::Float(_) => "float",
        Json::Str(_) => "str",
        Json::Array(_) => "list",
        Json::Object(_) => "dict",
    }
}

fn numeric_value(value: &Json) -> Option<Number> {
    match value {
        Json::Bool(flag) => Some(Number::Int(BigInt::from_u64(*flag as u64))),
        Json::Int(number) => Some(Number::Int(number.clone())),
        Json::Float(number) => Some(Number::Float(*number)),
        _ => None,
    }
}

pub fn py_eq(a: &Json, b: &Json) -> bool {
    if let (Some(x), Some(y)) = (numeric_value(a), numeric_value(b)) {
        return match (&x, &y) {
            (Number::Float(f), _) if f.is_nan() => false,
            (_, Number::Float(f)) if f.is_nan() => false,
            (Number::Float(f), Number::Float(g)) => f == g,
            _ => compare_numbers(&x, &y) == Ordering::Equal,
        };
    }
    match (a, b) {
        (Json::Null, Json::Null) => true,
        (Json::Str(x), Json::Str(y)) => x == y,
        (Json::Array(x), Json::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q)),
        (Json::Object(x), Json::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(key, value)| lookup(y, key).is_some_and(|other| py_eq(value, other)))
        }
        _ => false,
    }
}

fn quote_json(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(value: &Json, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Int(number) => out.push_str(&number.to_string()),
        Json::Float(number) => {
            if number.is_nan() {
                out.push_str("NaN");
            } else if number.is_infinite() {
                out.push_str(if *number > 0.0 { "Infinity" } else { "-Infinity" });
            } else {
                out.push_str(&float_repr(*number));
            }
        }
        Json::Str(text) => quote_json(text, out),
        Json::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Json::Object(entries) => {
            out.push('{');
            for (index, (key, item)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                quote_json(key, out);
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

pub fn dumps(value: &Json) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

pub fn repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in text.chars() {
        let code = c as u32;
        if c == quote || c == '\\' {
            out.push('\\');
            out.push(c);
        } else if c == '\t' {
            out.push_str("\\t");
        } else if c == '\n' {
            out.push_str("\\n");
        } else if c == '\r' {
            out.push_str("\\r");
        } else if code < 0x20 || code == 0x7f {
            out.push_str(&format!("\\x{code:02x}"));
        } else if code < 0x7f || is_printable(c) {
            out.push(c);
        } else if code <= 0xff {
            out.push_str(&format!("\\x{code:02x}"));
        } else if code <= 0xffff {
            out.push_str(&format!("\\u{code:04x}"));
        } else {
            out.push_str(&format!("\\U{code:08x}"));
        }
    }
    out.push(quote);
    out
}

pub fn py_repr(value: &Json) -> String {
    match value {
        Json::Null => "None".to_string(),
        Json::Bool(true) => "True".to_string(),
        Json::Bool(false) => "False".to_string(),
        Json::Int(number) => number.to_string(),
        Json::Float(number) => float_repr(*number),
        Json::Str(text) => repr_str(text),
        Json::Array(items) => format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Json::Object(entries) => format!(
            "{{{}}}",
            entries
                .iter()
                .map(|(key, item)| format!("{}: {}", repr_str(key), py_repr(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

pub fn py_str(value: &Json) -> String {
    match value {
        Json::Str(text) => text.clone(),
        other => py_repr(other),
    }
}

fn is_json_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

struct Scanner<'a> {
    text: &'a [char],
    strict: bool,
}

impl Scanner<'_> {
    fn skip(&self, mut index: usize) -> usize {
        while index < self.text.len() && is_json_space(self.text[index]) {
            index += 1;
        }
        index
    }

    fn starts(&self, index: usize, word: &str) -> bool {
        let mut position = index;
        for expected in word.chars() {
            if self.text.get(position) != Some(&expected) {
                return false;
            }
            position += 1;
        }
        true
    }

    fn key(&self, index: usize) -> Option<(String, usize)> {
        if self.text.get(index) != Some(&'"') {
            return None;
        }
        let (key, next) = self.string(index + 1)?;
        let colon = self.skip(next);
        if self.text.get(colon) != Some(&':') {
            return None;
        }
        Some((key, self.skip(colon + 1)))
    }

    fn value(&self, start: usize) -> Option<(Json, usize)> {
        let mut stack: Vec<Frame> = Vec::new();
        let mut index = start;
        loop {
            let open = *self.text.get(index)?;
            let (mut current, mut next) = if open == '{' || open == '[' {
                if stack.len() >= MAX_JSON_DEPTH {
                    return None;
                }
                let inner = self.skip(index + 1);
                if open == '{' {
                    if self.text.get(inner) == Some(&'}') {
                        (Json::Object(Vec::new()), inner + 1)
                    } else {
                        let (key, after) = self.key(inner)?;
                        stack.push(Frame::Object(Vec::new(), key));
                        index = after;
                        continue;
                    }
                } else if self.text.get(inner) == Some(&']') {
                    (Json::Array(Vec::new()), inner + 1)
                } else {
                    stack.push(Frame::Array(Vec::new()));
                    index = inner;
                    continue;
                }
            } else {
                self.scalar(index)?
            };
            loop {
                let closing = match stack.last_mut() {
                    None => return Some((current, next)),
                    Some(Frame::Array(items)) => {
                        items.push(current);
                        ']'
                    }
                    Some(Frame::Object(entries, key)) => {
                        insert_entry(entries, std::mem::take(key), current);
                        '}'
                    }
                };
                let after = self.skip(next);
                match self.text.get(after) {
                    Some(&found) if found == closing => {
                        current = match stack.pop()? {
                            Frame::Array(items) => Json::Array(items),
                            Frame::Object(entries, _) => Json::Object(entries),
                        };
                        next = after + 1;
                    }
                    Some(',') => {
                        let position = self.skip(after + 1);
                        index = position;
                        if let Some(Frame::Object(_, key)) = stack.last_mut() {
                            let (name, value_start) = self.key(position)?;
                            *key = name;
                            index = value_start;
                        }
                        break;
                    }
                    _ => return None,
                }
            }
        }
    }

    fn scalar(&self, index: usize) -> Option<(Json, usize)> {
        let first = *self.text.get(index)?;
        match first {
            '"' => self.string(index + 1).map(|(text, end)| (Json::Str(text), end)),
            'n' if self.starts(index, "null") => Some((Json::Null, index + 4)),
            't' if self.starts(index, "true") => Some((Json::Bool(true), index + 4)),
            'f' if self.starts(index, "false") => Some((Json::Bool(false), index + 5)),
            'N' if self.starts(index, "NaN") => Some((Json::Float(f64::NAN), index + 3)),
            'I' if self.starts(index, "Infinity") => Some((Json::Float(f64::INFINITY), index + 8)),
            '-' if self.starts(index, "-Infinity") => Some((Json::Float(f64::NEG_INFINITY), index + 9)),
            _ => self.number(index),
        }
    }

    fn hex4(&self, index: usize) -> Option<u32> {
        let mut code = 0u32;
        for offset in 0..4 {
            code = code * 16 + self.text.get(index + offset)?.to_digit(16)?;
        }
        Some(code)
    }

    fn string(&self, start: usize) -> Option<(String, usize)> {
        let length = self.text.len();
        let mut out = String::new();
        let mut index = start;
        loop {
            let c = *self.text.get(index)?;
            if c == '"' {
                return Some((out, index + 1));
            }
            if c != '\\' {
                if self.strict && (c as u32) < 0x20 {
                    return None;
                }
                out.push(c);
                index += 1;
                continue;
            }
            let escape = *self.text.get(index + 1)?;
            match escape {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let begin = index + 2;
                    if begin + 4 >= length {
                        return None;
                    }
                    let mut code = self.hex4(begin)?;
                    let mut end = begin + 4;
                    if (0xd800..0xdc00).contains(&code)
                        && end + 6 < length
                        && self.text[end] == '\\'
                        && self.text[end + 1] == 'u'
                    {
                        let low = self.hex4(end + 2)?;
                        if (0xdc00..0xe000).contains(&low) {
                            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                            end += 6;
                        }
                    }
                    out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                    index = end;
                    continue;
                }
                _ => return None,
            }
            index += 2;
        }
    }

    fn number(&self, start: usize) -> Option<(Json, usize)> {
        let text = self.text;
        let length = text.len();
        let digit = |index: usize| index < length && text[index].is_ascii_digit();
        let mut index = start;
        if text.get(index) == Some(&'-') {
            index += 1;
            if index >= length {
                return None;
            }
        }
        match text.get(index) {
            Some('1'..='9') => {
                index += 1;
                while digit(index) {
                    index += 1;
                }
            }
            Some('0') => index += 1,
            _ => return None,
        }
        let mut is_float = false;
        if index + 1 < length && text[index] == '.' && digit(index + 1) {
            is_float = true;
            index += 2;
            while digit(index) {
                index += 1;
            }
        }
        if index + 1 < length && (text[index] == 'e' || text[index] == 'E') {
            let mark = index;
            index += 1;
            if index + 1 < length && (text[index] == '-' || text[index] == '+') {
                index += 1;
            }
            while digit(index) {
                index += 1;
            }
            if digit(index - 1) {
                is_float = true;
            } else {
                index = mark;
            }
        }
        let literal: String = text[start..index].iter().collect();
        if is_float {
            return literal.parse::<f64>().ok().map(|value| (Json::Float(value), index));
        }
        if literal.trim_start_matches('-').len() > MAX_INT_DIGITS {
            return None;
        }
        BigInt::parse(&literal).map(|value| (Json::Int(value), index))
    }
}

enum Frame {
    Array(Vec<Json>),
    Object(Vec<(String, Json)>, String),
}

fn raw_decode(text: &[char], index: usize, strict: bool) -> Option<(Json, usize)> {
    Scanner { text, strict }.value(index)
}

pub fn loads(text: &str) -> Option<Json> {
    if text.starts_with('\u{feff}') {
        return None;
    }
    let chars = chars_of(text);
    let scanner = Scanner { text: &chars, strict: true };
    let start = scanner.skip(0);
    let (value, end) = scanner.value(start)?;
    if scanner.skip(end) == chars.len() {
        Some(value)
    } else {
        None
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Number {
    Int(BigInt),
    Float(f64),
}

fn number_type(value: &Number) -> &'static str {
    match value {
        Number::Int(_) => "int",
        Number::Float(_) => "float",
    }
}

fn compare_int_float(int: &BigInt, float: f64) -> Ordering {
    let floor = float.floor();
    match int.cmp(&BigInt::from_f64(floor)) {
        Ordering::Equal if float > floor => Ordering::Less,
        other => other,
    }
}

fn compare_numbers(a: &Number, b: &Number) -> Ordering {
    match (a, b) {
        (Number::Int(x), Number::Int(y)) => x.cmp(y),
        (Number::Float(x), Number::Float(y)) => x.partial_cmp(y).unwrap_or(Ordering::Equal),
        (Number::Int(x), Number::Float(y)) => compare_int_float(x, *y),
        (Number::Float(x), Number::Int(y)) => compare_int_float(y, *x).reverse(),
    }
}

fn compare_with(value: &Number, other: i64) -> Ordering {
    compare_numbers(value, &Number::Int(BigInt::from_i64(other)))
}

fn is_zero_number(value: &Number) -> bool {
    match value {
        Number::Int(number) => number.is_zero(),
        Number::Float(number) => *number == 0.0,
    }
}

fn absolute(value: &Number) -> Number {
    match value {
        Number::Int(number) => Number::Int(number.abs()),
        Number::Float(number) => Number::Float(number.abs()),
    }
}

fn to_float(value: &Number) -> Result<f64, String> {
    match value {
        Number::Int(number) => number.to_f64().ok_or_else(|| TOO_LARGE.to_string()),
        Number::Float(number) => Ok(*number),
    }
}

pub fn format_number(value: &Number) -> String {
    match value {
        Number::Int(number) => number.to_string(),
        Number::Float(number) => {
            if number.is_finite() && number.fract() == 0.0 && number.abs() < 1e15 {
                BigInt::from_f64(*number).to_string()
            } else {
                format_general(*number, 10)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum CalcKind {
    Number,
    Name,
    Op,
}

const CONSTANTS: [(&str, f64); 3] =
    [("pi", std::f64::consts::PI), ("e", std::f64::consts::E), ("tau", std::f64::consts::TAU)];

fn constant(name: &str) -> Option<f64> {
    CONSTANTS.iter().find(|(key, _)| *key == name).map(|(_, value)| *value)
}

fn decimals_at(chars: &[char], start: usize, count: usize) -> bool {
    start + count <= chars.len() && chars[start..start + count].iter().all(|&c| is_decimal(c))
}

fn skip_decimals(chars: &[char], mut index: usize) -> usize {
    while index < chars.len() && is_decimal(chars[index]) {
        index += 1;
    }
    index
}

fn skip_exponent(chars: &[char], index: usize) -> usize {
    if index < chars.len() && (chars[index] == 'e' || chars[index] == 'E') {
        let mut next = index + 1;
        if next < chars.len() && (chars[next] == '+' || chars[next] == '-') {
            next += 1;
        }
        if next < chars.len() && is_decimal(chars[next]) {
            return skip_decimals(chars, next);
        }
    }
    index
}

fn calc_token_at(chars: &[char], start: usize) -> Option<(CalcKind, usize)> {
    let c = *chars.get(start)?;
    if is_decimal(c) {
        let mut index = skip_decimals(chars, start);
        if index < chars.len() && chars[index] == '.' {
            index = skip_decimals(chars, index + 1);
        }
        return Some((CalcKind::Number, skip_exponent(chars, index)));
    }
    if c == '.' && chars.get(start + 1).is_some_and(|&d| is_decimal(d)) {
        let index = skip_decimals(chars, start + 1);
        return Some((CalcKind::Number, skip_exponent(chars, index)));
    }
    if c.is_ascii_alphabetic() || c == '_' {
        let mut index = start + 1;
        while index < chars.len() && (chars[index].is_ascii_alphanumeric() || chars[index] == '_') {
            index += 1;
        }
        return Some((CalcKind::Name, index));
    }
    let next = chars.get(start + 1).copied();
    if (c == '*' && next == Some('*')) || (c == '/' && next == Some('/')) {
        return Some((CalcKind::Op, start + 2));
    }
    if "-+*/%(),".contains(c) {
        return Some((CalcKind::Op, start + 1));
    }
    None
}

fn calc_tokens(text: &str) -> Result<Vec<(CalcKind, String)>, String> {
    let chars = chars_of(py_rstrip(text));
    let mut tokens = Vec::new();
    let mut position = 0;
    while position < chars.len() {
        let start = skip_space(&chars, position);
        match calc_token_at(&chars, start) {
            Some((kind, end)) => {
                tokens.push((kind, chars[start..end].iter().collect()));
                position = end;
            }
            None => {
                let rest: String = chars[position..].iter().collect();
                let first: String = py_strip(&rest).chars().take(1).collect();
                return Err(format!("unexpected character {}", repr_str(&first)));
            }
        }
    }
    Ok(tokens)
}

fn translate_symbol(c: char) -> char {
    match c {
        '\u{d7}' | '\u{22c5}' | '\u{b7}' | '\u{2217}' | '\u{2715}' => '*',
        '\u{f7}' | '\u{2236}' => '/',
        '\u{2212}' | '\u{2013}' | '\u{2014}' | '\u{2012}' => '-',
        '\u{a0}' | '\u{202f}' | '\u{2009}' => ' ',
        '[' | '{' => '(',
        ']' | '}' => ')',
        '$' | '\u{20ac}' | '\u{a3}' | '\u{a5}' => ' ',
        other => other,
    }
}

fn is_quote(c: char) -> bool {
    c == '"' || c == '\''
}

fn is_word_or_dot(c: char) -> bool {
    c == '.' || is_word(c)
}

fn free_before(chars: &[char], index: usize) -> bool {
    index == 0 || !is_word_or_dot(chars[index - 1])
}

fn free_after(chars: &[char], index: usize) -> bool {
    index >= chars.len() || !is_word_or_dot(chars[index])
}

fn date_core_ends(chars: &[char], start: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    if !decimals_at(chars, start, 4) || chars.get(start + 4) != Some(&'-') {
        return ends;
    }
    let month = start + 5;
    for month_len in [2, 1] {
        if decimals_at(chars, month, month_len) && chars.get(month + month_len) == Some(&'-') {
            let day = month + month_len + 1;
            for day_len in [2, 1] {
                if decimals_at(chars, day, day_len) {
                    ends.push(day + day_len);
                }
            }
        }
    }
    ends
}

fn date_text_ends(chars: &[char], start: usize) -> Vec<usize> {
    let core = if chars.get(start).is_some_and(|&c| is_quote(c)) { start + 1 } else { start };
    let mut ends = Vec::new();
    for end in date_core_ends(chars, core) {
        if chars.get(end).is_some_and(|&c| is_quote(c)) {
            ends.push(end + 1);
        }
        ends.push(end);
    }
    ends
}

pub(crate) fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
    }
}

fn day_number(text: &[char]) -> Result<i64, String> {
    let full: String = text.iter().collect();
    let bare = full.trim_matches(is_quote);
    let parts: Vec<i64> = bare
        .split('-')
        .map(|part| part.chars().fold(0i64, |acc, c| acc * 10 + decimal_value(c).unwrap_or(0) as i64))
        .collect();
    let (year, month, day) = match parts.as_slice() {
        [year, month, day] => (*year, *month, *day),
        _ => return Err(format!("{bare} is not a valid date")),
    };
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return Err(format!("{bare} is not a valid date"));
    }
    Ok(days_from_civil(year, month, day))
}

fn word_at(chars: &[char], index: usize, word: &str) -> bool {
    let mut position = index;
    for expected in word.chars() {
        if chars.get(position) != Some(&expected) {
            return false;
        }
        position += 1;
    }
    true
}

type Span = (usize, usize);

fn days_between_at(chars: &[char], start: usize) -> Option<(usize, Span, Span)> {
    if (start > 0 && is_word(chars[start - 1])) || !word_at(chars, start, "days_between") {
        return None;
    }
    let open = skip_space(chars, start + 12);
    if chars.get(open) != Some(&'(') {
        return None;
    }
    let first = skip_space(chars, open + 1);
    for first_end in date_text_ends(chars, first) {
        let comma = skip_space(chars, first_end);
        if chars.get(comma) != Some(&',') {
            continue;
        }
        let second = skip_space(chars, comma + 1);
        for second_end in date_text_ends(chars, second) {
            let close = skip_space(chars, second_end);
            if chars.get(close) == Some(&')') {
                return Some((close + 1, (first, first_end), (second, second_end)));
            }
        }
    }
    None
}

fn assignment_end(chars: &[char], start: usize) -> Option<usize> {
    let first = *chars.get(start)?;
    if !(first.is_ascii_alphabetic() || first == '_') {
        return None;
    }
    let mut index = start + 1;
    while index < chars.len() && (chars[index].is_ascii_alphanumeric() || chars[index] == '_') {
        index += 1;
    }
    let equals = skip_space(chars, index);
    if chars.get(equals) == Some(&'=') && chars.get(equals + 1) != Some(&'=') {
        Some(equals + 1)
    } else {
        None
    }
}

fn difference_follows(chars: &[char], end: usize) -> bool {
    let next = skip_space(chars, end);
    matches!(chars.get(next), Some(')') | Some(','))
        || chars[end..].iter().all(|&c| c == '=' || c == '?' || is_space(c))
}

fn difference_from(chars: &[char], start: usize) -> Option<(usize, Span, Span)> {
    if !free_before(chars, start) {
        return None;
    }
    for first_end in date_text_ends(chars, start) {
        let minus = skip_space(chars, first_end);
        if chars.get(minus) != Some(&'-') {
            continue;
        }
        let second = skip_space(chars, minus + 1);
        for second_end in date_text_ends(chars, second) {
            if free_after(chars, second_end) && difference_follows(chars, second_end) {
                return Some((second_end, (start, first_end), (second, second_end)));
            }
        }
    }
    None
}

fn difference_at(chars: &[char], position: usize) -> Option<(usize, usize, Span, Span)> {
    let mut starts = Vec::new();
    if position == 0 {
        let after = skip_space(chars, 0);
        if let Some(equals) = assignment_end(chars, after) {
            starts.push(skip_space(chars, equals));
        }
        starts.push(after);
    }
    if matches!(chars.get(position), Some('(') | Some(',')) {
        starts.push(skip_space(chars, position + 1));
    }
    for start in starts {
        if let Some((end, first, second)) = difference_from(chars, start) {
            return Some((end, start, first, second));
        }
    }
    None
}

fn has_word(chars: &[char], word: &str) -> bool {
    let length = word.chars().count();
    (0..chars.len()).any(|index| {
        word_at(chars, index, word)
            && (index == 0 || !is_word(chars[index - 1]))
            && (index + length >= chars.len() || !is_word(chars[index + length]))
    })
}

fn dates_to_days(text: &str) -> Result<String, String> {
    let chars = chars_of(text);
    let mut out: Vec<char> = Vec::new();
    let mut position = 0;
    while position < chars.len() {
        if let Some((end, first, second)) = days_between_at(&chars, position) {
            let later = day_number(&chars[second.0..second.1])?;
            let earlier = day_number(&chars[first.0..first.1])?;
            out.extend(format!("({})", later - earlier).chars());
            position = end;
            continue;
        }
        out.push(chars[position]);
        position += 1;
    }
    let chars = out;
    if has_word(&chars, "days_between") {
        return Err("days_between takes exactly two dates, like days_between(2026-12-03, 2026-12-25)".to_string());
    }
    let mut out: Vec<char> = Vec::new();
    let mut position = 0;
    while position < chars.len() {
        if let Some((end, start, first, second)) = difference_at(&chars, position) {
            let earlier = day_number(&chars[first.0..first.1])?;
            let later = day_number(&chars[second.0..second.1])?;
            out.extend(chars[position..start].iter());
            out.extend(format!("({})", earlier - later).chars());
            position = end;
            continue;
        }
        out.push(chars[position]);
        position += 1;
    }
    let chars = out;
    let mut position = 0;
    while position < chars.len() {
        if free_before(&chars, position) {
            if let Some(end) = date_text_ends(&chars, position).into_iter().find(|&end| free_after(&chars, end)) {
                if day_number(&chars[position..end]).is_ok() {
                    return Err(DATE_USAGE.to_string());
                }
                position = end;
                continue;
            }
        }
        position += 1;
    }
    Ok(chars.into_iter().collect())
}

fn replace_root(text: &str) -> String {
    let chars = chars_of(text);
    let mut out = String::new();
    let mut position = 0;
    while position < chars.len() {
        if chars[position] == '\u{221a}' {
            let start = skip_space(&chars, position + 1);
            let end = if start < chars.len() && is_decimal(chars[start]) {
                let mut index = skip_decimals(&chars, start);
                if index + 1 < chars.len() && chars[index] == '.' && is_decimal(chars[index + 1]) {
                    index = skip_decimals(&chars, index + 1);
                }
                Some(index)
            } else if word_at(&chars, start, "pi") && (start + 2 >= chars.len() || !is_word(chars[start + 2])) {
                Some(start + 2)
            } else if chars.get(start) == Some(&'e') && (start + 1 >= chars.len() || !is_word(chars[start + 1])) {
                Some(start + 1)
            } else {
                None
            };
            if let Some(end) = end {
                out.push_str("sqrt(");
                out.extend(chars[start..end].iter());
                out.push(')');
                position = end;
                continue;
            }
        }
        out.push(chars[position]);
        position += 1;
    }
    out
}

pub fn plain_number(number: &str) -> String {
    let grouped = |text: &str| text.split('.').skip(1).all(|group| group.len() == 3);
    match number.split_once(',') {
        Some((whole, rest)) if !rest.contains([',', '.']) && grouped(whole) && (rest.len() != 3 || whole.contains('.')) => format!("{}.{rest}", whole.replace('.', "")),
        None if number.matches('.').count() > 1 && grouped(number) => number.replace('.', ""),
        _ => number.to_string(),
    }
}

pub fn decimal_commas(text: &str) -> String {
    let chars = chars_of(text);
    let letter = |index: usize| chars[index].is_ascii_alphabetic();
    let names = |index: usize| letter(index) && (!matches!(chars[index], 'x' | 'X') || (index > 0 && letter(index - 1)));
    if (1..chars.len()).any(|index| chars[index] == '(' && names(index - 1)) {
        return text.to_string();
    }
    each_number(text, |number, _| plain_number(number))
}

pub fn each_number(text: &str, mut read: impl FnMut(&str, &str) -> String) -> String {
    let chars = chars_of(text);
    let mut out = String::new();
    let mut position = 0;
    while position < chars.len() {
        let inside = |index: usize| is_decimal(chars[index]) || (index > position && matches!(chars[index], '.' | ',') && decimals_at(&chars, index + 1, 1));
        let end = (position..chars.len()).find(|index| !inside(*index)).unwrap_or(chars.len());
        if end == position {
            out.push(chars[position]);
            position += 1;
        } else {
            let (number, rest): (String, String) = (chars[position..end].iter().collect(), chars[end..].iter().take(FOLLOWING).collect());
            out.push_str(&read(&number, &rest));
            position = end;
        }
    }
    out
}

fn remove_thousands(text: &str) -> String {
    let chars = chars_of(text);
    let mut out = String::new();
    for (index, &c) in chars.iter().enumerate() {
        if c == ','
            && index > 0
            && is_decimal(chars[index - 1])
            && decimals_at(&chars, index + 1, 3)
            && (index + 4 >= chars.len() || !is_decimal(chars[index + 4]))
        {
            continue;
        }
        out.push(c);
    }
    out
}

fn replace_times(text: &str) -> String {
    let chars = chars_of(text);
    let mut out = String::new();
    let mut position = 0;
    while position < chars.len() {
        if position > 0 && (is_decimal(chars[position - 1]) || chars[position - 1] == ')') {
            let mark = skip_space(&chars, position);
            if mark < chars.len() && (chars[mark] == 'x' || chars[mark] == 'X') {
                let next = skip_space(&chars, mark + 1);
                if next < chars.len() && (is_decimal(chars[next]) || chars[next] == '(' || chars[next] == '.') {
                    out.push('*');
                    position = next;
                    continue;
                }
            }
        }
        out.push(chars[position]);
        position += 1;
    }
    out
}

fn replace_percent_of(text: &str) -> String {
    let chars = chars_of(text);
    let mut out = String::new();
    let mut position = 0;
    while position < chars.len() {
        if chars[position] == '%' {
            let start = skip_space(&chars, position + 1);
            let word: String = chars[start..].iter().take_while(|c| is_word(**c)).map(char::to_ascii_lowercase).collect();
            if word == "of" || word == "von" {
                out.push_str("% *");
                position = start + word.len();
                continue;
            }
        }
        out.push(chars[position]);
        position += 1;
    }
    out
}

fn remove_assignment(text: &str) -> String {
    let chars = chars_of(text);
    match assignment_end(&chars, skip_space(&chars, 0)) {
        Some(end) => chars[end..].iter().collect(),
        None => text.to_string(),
    }
}

fn equals_tail(chars: &[char], start: usize) -> bool {
    let mut index = start;
    while index < chars.len() {
        if chars[index] != '=' {
            return false;
        }
        index = skip_space(chars, index + 1);
        if index < chars.len() && chars[index] == '?' {
            index += 1;
        }
        index = skip_space(chars, index);
    }
    true
}

fn remove_trailing_equals(text: &str) -> String {
    let chars = chars_of(text);
    match (0..chars.len()).find(|&index| chars[index] == '=' && equals_tail(&chars, index)) {
        Some(index) => chars[..index].iter().collect(),
        None => text.to_string(),
    }
}

fn implied_product(previous: &(CalcKind, String), current: &(CalcKind, String)) -> bool {
    let before = previous.0 == CalcKind::Number
        || previous.1 == ")"
        || (previous.0 == CalcKind::Name && constant(&previous.1).is_some());
    let after = current.0 == CalcKind::Number || current.0 == CalcKind::Name || current.1 == "(";
    before && after && !(previous.0 == CalcKind::Number && current.0 == CalcKind::Number)
}

pub fn normalize_expression(expression: &str) -> Result<String, String> {
    let translated: String = expression.chars().map(translate_symbol).collect();
    let mut text = replace_root(&dates_to_days(&translated)?);
    for (symbol, spelled) in [("\u{3c0}", " pi "), ("\u{221a}", " sqrt "), ("\u{b2}", "**2"), ("\u{b3}", "**3"), ("^", "**")] {
        text = text.replace(symbol, spelled);
    }
    let text = remove_assignment(&replace_percent_of(&replace_times(&remove_thousands(&decimal_commas(&text)))));
    let text = remove_trailing_equals(py_strip(&text));
    let text = py_strip(py_strip(&text).trim_end_matches('?')).to_string();
    let tokens = calc_tokens(&text)?;
    let mut out: Vec<String> = Vec::new();
    for index in 0..tokens.len() {
        let (kind, value) = &tokens[index];
        let following = tokens.get(index + 1).map(|token| token.1.as_str());
        let follows = match following {
            None => true,
            Some(next) => ["+", "-", "*", "/", "//", "**", ")", ","].contains(&next),
        };
        if *kind == CalcKind::Op && value == "%" && !out.is_empty() && follows {
            let previous = &tokens[index - 1];
            if previous.0 == CalcKind::Number {
                if let Some(last) = out.last_mut() {
                    *last = format!("({last}/100)");
                }
                continue;
            }
            if previous.1 == ")" {
                let mut depth = 0i64;
                let mut start = 0;
                for position in (0..out.len()).rev() {
                    start = position;
                    depth += match out[position].as_str() {
                        ")" => 1,
                        "(" => -1,
                        _ => 0,
                    };
                    if depth == 0 {
                        break;
                    }
                }
                let tail = out.split_off(start);
                out.push("(".to_string());
                out.extend(tail);
                out.push("/100".to_string());
                out.push(")".to_string());
                continue;
            }
        }
        if !out.is_empty() && implied_product(&tokens[index - 1], &tokens[index]) {
            out.push("*".to_string());
        }
        out.push(value.clone());
    }
    Ok(out.join(" "))
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Int(BigInt),
    Float(f64),
    Name(String),
    Op(&'static str),
    End,
}

const KEYWORDS: [&str; 35] = [
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
    "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
];

const OPERATORS: [&str; 10] = ["**", "//", "+", "-", "*", "/", "%", "(", ")", ","];

fn number_token(text: &str) -> Option<Token> {
    if !text.is_ascii() {
        return None;
    }
    if text.contains(['.', 'e', 'E']) {
        let mut literal = text.to_string();
        if literal.starts_with('.') {
            literal.insert(0, '0');
        }
        if let Some(point) = literal.find('.') {
            if !literal[point + 1..].starts_with(|c: char| c.is_ascii_digit()) {
                literal.insert(point + 1, '0');
            }
        }
        return literal.parse::<f64>().ok().map(Token::Float);
    }
    if text.len() > 1 && text.starts_with('0') && text.bytes().any(|b| b != b'0') {
        return None;
    }
    BigInt::parse(text).map(Token::Int)
}

fn lex(text: &str) -> Option<Vec<Token>> {
    let chars = chars_of(text);
    let mut tokens = Vec::new();
    let mut level = 0usize;
    let mut position = 0;
    while position < chars.len() {
        let c = chars[position];
        if c == ' ' {
            position += 1;
            continue;
        }
        match calc_token_at(&chars, position) {
            Some((CalcKind::Number, end)) => {
                let literal: String = chars[position..end].iter().collect();
                tokens.push(number_token(&literal)?);
                position = end;
            }
            Some((CalcKind::Name, end)) => {
                tokens.push(Token::Name(chars[position..end].iter().collect()));
                position = end;
            }
            Some((CalcKind::Op, end)) => {
                let literal: String = chars[position..end].iter().collect();
                let op = OPERATORS.iter().find(|op| **op == literal)?;
                if *op == "(" {
                    if level >= MAX_PARENS {
                        return None;
                    }
                    level += 1;
                } else if *op == ")" {
                    level = level.checked_sub(1)?;
                }
                tokens.push(Token::Op(op));
                position = end;
            }
            None => return None,
        }
    }
    if level != 0 {
        return None;
    }
    tokens.push(Token::End);
    Some(tokens)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
}

#[derive(Clone, Debug)]
enum Node {
    Int(BigInt),
    Float(f64),
    Keyword,
    Name(String),
    Unary(bool, Box<Node>),
    Binary(BinaryOp, Box<Node>, Box<Node>),
    Call(Box<Node>, Vec<Node>, bool),
    Other(&'static str),
}

impl BinaryOp {
    fn symbol(self) -> &'static str {
        match self {
            BinaryOp::Add => "+",
            BinaryOp::Sub => "-",
            BinaryOp::Mul => "*",
            BinaryOp::Div => "/",
            BinaryOp::FloorDiv => "//",
            BinaryOp::Mod => "%",
            BinaryOp::Pow => "**",
        }
    }
}

type Rule = fn(&mut Parser) -> Option<Node>;

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    memo: HashMap<(u8, usize), Option<(Node, usize)>>,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn is_op(&self, op: &str) -> bool {
        matches!(self.peek(), Token::Op(found) if *found == op)
    }

    fn eat_op(&mut self, op: &str) -> bool {
        let found = self.is_op(op);
        if found {
            self.pos += 1;
        }
        found
    }

    fn eat_keyword(&mut self, word: &str) -> bool {
        let found = matches!(self.peek(), Token::Name(name) if name == word);
        if found {
            self.pos += 1;
        }
        found
    }

    fn memoized(&mut self, rule: u8, parse: Rule) -> Option<Node> {
        let key = (rule, self.pos);
        if let Some(entry) = self.memo.get(&key).cloned() {
            return entry.map(|(node, end)| {
                self.pos = end;
                node
            });
        }
        let start = self.pos;
        let result = parse(self);
        if result.is_none() {
            self.pos = start;
        }
        let stored = result.clone().map(|node| (node, self.pos));
        self.memo.insert(key, stored);
        result
    }

    fn parse(mut self) -> Option<Node> {
        let first = self.expression()?;
        let node = if self.is_op(",") {
            while self.eat_op(",") {
                if self.expression().is_none() {
                    break;
                }
            }
            Node::Other("Tuple")
        } else {
            first
        };
        if *self.peek() == Token::End {
            Some(node)
        } else {
            None
        }
    }

    fn expression(&mut self) -> Option<Node> {
        self.memoized(0, Parser::expression_rule)
    }

    fn expression_rule(&mut self) -> Option<Node> {
        let body = self.disjunction()?;
        let after = self.pos;
        if self.eat_keyword("if")
            && self.disjunction().is_some()
            && self.eat_keyword("else")
            && self.expression().is_some()
        {
            return Some(Node::Other("IfExp"));
        }
        self.pos = after;
        Some(body)
    }

    fn disjunction(&mut self) -> Option<Node> {
        self.memoized(1, |parser| parser.chain("or", Parser::conjunction))
    }

    fn conjunction(&mut self) -> Option<Node> {
        self.chain("and", Parser::inversion)
    }

    fn chain(&mut self, word: &str, part: Rule) -> Option<Node> {
        let first = part(self)?;
        let mut joined = false;
        loop {
            let save = self.pos;
            if self.eat_keyword(word) && part(self).is_some() {
                joined = true;
            } else {
                self.pos = save;
                break;
            }
        }
        Some(if joined { Node::Other("BoolOp") } else { first })
    }

    fn inversion(&mut self) -> Option<Node> {
        let start = self.pos;
        if self.eat_keyword("not") {
            if self.inversion().is_some() {
                return Some(Node::Other("UnaryOp"));
            }
            self.pos = start;
        }
        self.comparison()
    }

    fn comparison(&mut self) -> Option<Node> {
        let first = self.sum()?;
        let mut compared = false;
        loop {
            let save = self.pos;
            let mut matched = false;
            for words in [&["not", "in"][..], &["in"], &["is", "not"], &["is"]] {
                self.pos = save;
                if words.iter().all(|word| self.eat_keyword(word)) && self.sum().is_some() {
                    matched = true;
                    break;
                }
            }
            if !matched {
                self.pos = save;
                break;
            }
            compared = true;
        }
        Some(if compared { Node::Other("Compare") } else { first })
    }

    fn sum(&mut self) -> Option<Node> {
        let mut left = self.term()?;
        loop {
            let save = self.pos;
            let op = if self.eat_op("+") {
                BinaryOp::Add
            } else if self.eat_op("-") {
                BinaryOp::Sub
            } else {
                break;
            };
            match self.term() {
                Some(right) => left = Node::Binary(op, Box::new(left), Box::new(right)),
                None => {
                    self.pos = save;
                    break;
                }
            }
        }
        Some(left)
    }

    fn term(&mut self) -> Option<Node> {
        let mut left = self.factor()?;
        loop {
            let save = self.pos;
            let op = if self.eat_op("*") {
                BinaryOp::Mul
            } else if self.eat_op("/") {
                BinaryOp::Div
            } else if self.eat_op("//") {
                BinaryOp::FloorDiv
            } else if self.eat_op("%") {
                BinaryOp::Mod
            } else {
                break;
            };
            match self.factor() {
                Some(right) => left = Node::Binary(op, Box::new(left), Box::new(right)),
                None => {
                    self.pos = save;
                    break;
                }
            }
        }
        Some(left)
    }

    fn factor(&mut self) -> Option<Node> {
        let start = self.pos;
        for (op, minus) in [("+", false), ("-", true)] {
            if self.eat_op(op) {
                if let Some(inner) = self.factor() {
                    return Some(Node::Unary(minus, Box::new(inner)));
                }
                self.pos = start;
            }
        }
        self.power()
    }

    fn power(&mut self) -> Option<Node> {
        let base = self.await_primary()?;
        let save = self.pos;
        if self.eat_op("**") {
            if let Some(exponent) = self.factor() {
                return Some(Node::Binary(BinaryOp::Pow, Box::new(base), Box::new(exponent)));
            }
        }
        self.pos = save;
        Some(base)
    }

    fn await_primary(&mut self) -> Option<Node> {
        let start = self.pos;
        if self.eat_keyword("await") {
            if self.primary().is_some() {
                return Some(Node::Other("Await"));
            }
            self.pos = start;
        }
        self.primary()
    }

    fn primary(&mut self) -> Option<Node> {
        let mut node = self.atom()?;
        while self.is_op("(") {
            let save = self.pos;
            if let Some(generator) = self.genexp() {
                node = Node::Call(Box::new(node), vec![generator], false);
                continue;
            }
            self.pos = save + 1;
            let arguments = self.arguments();
            if self.eat_op(")") {
                let (args, keywords) = arguments.unwrap_or_default();
                node = Node::Call(Box::new(node), args, keywords);
                continue;
            }
            self.pos = save;
            break;
        }
        Some(node)
    }

    fn atom(&mut self) -> Option<Node> {
        let node = match self.peek().clone() {
            Token::Int(value) => Node::Int(value),
            Token::Float(value) => Node::Float(value),
            Token::Name(name) => {
                if name == "True" || name == "False" || name == "None" {
                    Node::Keyword
                } else if KEYWORDS.contains(&name.as_str()) {
                    return None;
                } else {
                    Node::Name(name)
                }
            }
            Token::Op("(") => {
                let start = self.pos;
                for rule in [Parser::tuple as Rule, Parser::group, Parser::genexp] {
                    if let Some(node) = rule(self) {
                        return Some(node);
                    }
                    self.pos = start;
                }
                return None;
            }
            _ => return None,
        };
        self.pos += 1;
        Some(node)
    }

    fn tuple(&mut self) -> Option<Node> {
        let start = self.pos;
        if !self.eat_op("(") {
            return None;
        }
        if self.eat_op(")") {
            return Some(Node::Other("Tuple"));
        }
        if self.star_named_expression().is_some() && self.eat_op(",") {
            if self.star_named_expression().is_some() {
                loop {
                    let save = self.pos;
                    if self.eat_op(",") && self.star_named_expression().is_some() {
                        continue;
                    }
                    self.pos = save;
                    break;
                }
                self.eat_op(",");
            }
            if self.eat_op(")") {
                return Some(Node::Other("Tuple"));
            }
        }
        self.pos = start;
        None
    }

    fn star_named_expression(&mut self) -> Option<Node> {
        let start = self.pos;
        if self.eat_op("*") {
            if self.sum().is_some() {
                return Some(Node::Other("Starred"));
            }
            self.pos = start;
            return None;
        }
        self.expression()
    }

    fn group(&mut self) -> Option<Node> {
        let start = self.pos;
        if !self.eat_op("(") {
            return None;
        }
        let inner = match self.yield_expr() {
            Some(node) => Some(node),
            None => self.expression(),
        };
        if let Some(node) = inner {
            if self.eat_op(")") {
                return Some(node);
            }
        }
        self.pos = start;
        None
    }

    fn yield_expr(&mut self) -> Option<Node> {
        if !self.eat_keyword("yield") {
            return None;
        }
        let save = self.pos;
        if self.eat_keyword("from") && self.expression().is_some() {
            return Some(Node::Other("YieldFrom"));
        }
        self.pos = save;
        if self.star_expression() {
            loop {
                let mark = self.pos;
                if self.eat_op(",") && self.star_expression() {
                    continue;
                }
                self.pos = mark;
                break;
            }
            self.eat_op(",");
        }
        Some(Node::Other("Yield"))
    }

    fn star_expression(&mut self) -> bool {
        let start = self.pos;
        if self.eat_op("*") {
            if self.sum().is_some() {
                return true;
            }
            self.pos = start;
        }
        self.expression().is_some()
    }

    fn genexp(&mut self) -> Option<Node> {
        let start = self.pos;
        if self.eat_op("(") && self.expression().is_some() && self.for_if_clause() {
            while self.for_if_clause() {}
            if self.eat_op(")") {
                return Some(Node::Other("GeneratorExp"));
            }
        }
        self.pos = start;
        None
    }

    fn for_if_clause(&mut self) -> bool {
        let start = self.pos;
        self.eat_keyword("async");
        if self.eat_keyword("for") && self.star_targets() && self.eat_keyword("in") && self.disjunction().is_some() {
            loop {
                let save = self.pos;
                if self.eat_keyword("if") && self.disjunction().is_some() {
                    continue;
                }
                self.pos = save;
                break;
            }
            return true;
        }
        self.pos = start;
        false
    }

    fn star_targets(&mut self) -> bool {
        if self.star_target().is_none() {
            return false;
        }
        if !self.is_op(",") {
            return true;
        }
        loop {
            let save = self.pos;
            if self.eat_op(",") && self.star_target().is_some() {
                continue;
            }
            self.pos = save;
            break;
        }
        self.eat_op(",");
        true
    }

    fn star_target(&mut self) -> Option<Node> {
        self.memoized(2, |parser| {
            let start = parser.pos;
            if parser.eat_op("*") {
                if !parser.is_op("*") && parser.star_target().is_some() {
                    return Some(Node::Other("Starred"));
                }
                parser.pos = start;
            }
            parser.star_atom()
        })
    }

    fn star_atom(&mut self) -> Option<Node> {
        self.memoized(3, |parser| {
            if let Token::Name(name) = parser.peek() {
                if KEYWORDS.contains(&name.as_str()) {
                    return None;
                }
                parser.pos += 1;
                return Some(Node::Other("Name"));
            }
            let start = parser.pos;
            if parser.eat_op("(") && parser.star_atom().is_some() && parser.eat_op(")") {
                return Some(Node::Other("Name"));
            }
            parser.pos = start;
            if parser.eat_op("(") {
                parser.star_targets_tuple_seq();
                if parser.eat_op(")") {
                    return Some(Node::Other("Tuple"));
                }
            }
            parser.pos = start;
            None
        })
    }

    fn star_targets_tuple_seq(&mut self) -> bool {
        let start = self.pos;
        if self.star_target().is_none() || !self.eat_op(",") {
            self.pos = start;
            return false;
        }
        loop {
            let save = self.pos;
            if self.star_target().is_some() {
                if self.eat_op(",") {
                    continue;
                }
                break;
            }
            self.pos = save;
            break;
        }
        true
    }

    fn arguments(&mut self) -> Option<(Vec<Node>, bool)> {
        let start = self.pos;
        if let Some(found) = self.args() {
            self.eat_op(",");
            if self.is_op(")") {
                return Some(found);
            }
        }
        self.pos = start;
        None
    }

    fn args(&mut self) -> Option<(Vec<Node>, bool)> {
        let start = self.pos;
        if let Some(first) = self.argument_item() {
            let mut items = vec![first];
            loop {
                let save = self.pos;
                if self.eat_op(",") {
                    if let Some(item) = self.argument_item() {
                        items.push(item);
                        continue;
                    }
                }
                self.pos = save;
                break;
            }
            let save = self.pos;
            if self.eat_op(",") {
                if let Some((more, keywords)) = self.kwargs() {
                    items.extend(more);
                    return Some((items, keywords));
                }
            }
            self.pos = save;
            return Some((items, false));
        }
        self.pos = start;
        self.kwargs()
    }

    fn argument_item(&mut self) -> Option<Node> {
        self.starred_expression().or_else(|| self.expression())
    }

    fn starred_expression(&mut self) -> Option<Node> {
        let start = self.pos;
        if self.eat_op("*") && self.expression().is_some() {
            return Some(Node::Other("Starred"));
        }
        self.pos = start;
        None
    }

    fn double_starred(&mut self) -> bool {
        let start = self.pos;
        if self.eat_op("**") && self.expression().is_some() {
            return true;
        }
        self.pos = start;
        false
    }

    fn double_starred_list(&mut self) -> bool {
        if !self.double_starred() {
            return false;
        }
        loop {
            let save = self.pos;
            if self.eat_op(",") && self.double_starred() {
                continue;
            }
            self.pos = save;
            break;
        }
        true
    }

    fn kwargs(&mut self) -> Option<(Vec<Node>, bool)> {
        let start = self.pos;
        if let Some(first) = self.starred_expression() {
            let mut items = vec![first];
            loop {
                let save = self.pos;
                if self.eat_op(",") {
                    if let Some(item) = self.starred_expression() {
                        items.push(item);
                        continue;
                    }
                }
                self.pos = save;
                break;
            }
            let save = self.pos;
            if self.eat_op(",") && self.double_starred_list() {
                return Some((items, true));
            }
            self.pos = save;
            return Some((items, false));
        }
        self.pos = start;
        if self.double_starred_list() {
            return Some((Vec::new(), true));
        }
        None
    }
}

fn check_size(value: Number) -> Result<Number, String> {
    match &value {
        Number::Int(number) if number.bit_length() > MAX_INT_BITS => Err(TOO_LARGE.to_string()),
        Number::Float(number) if !number.is_finite() => Err("the result is not a finite number".to_string()),
        _ => Ok(value),
    }
}

fn frexp_int(value: &BigInt) -> (f64, i64) {
    let bits = value.bit_length() as i64;
    let fraction = round_to_f64(&value.magnitude, -bits, false).unwrap_or(0.5);
    if fraction == 1.0 {
        (0.5, bits + 1)
    } else {
        (fraction, bits)
    }
}

fn log_helper(value: &Number, function: fn(f64) -> f64) -> Result<f64, String> {
    match value {
        Number::Int(number) => {
            if number.is_negative() || number.is_zero() {
                return Err(DOMAIN.to_string());
            }
            match number.to_f64() {
                Some(converted) => Ok(function(converted)),
                None => {
                    let (fraction, exponent) = frexp_int(number);
                    Ok(function(fraction) + function(2.0) * exponent as f64)
                }
            }
        }
        Number::Float(number) => {
            if *number > 0.0 {
                Ok(function(*number))
            } else {
                Err(DOMAIN.to_string())
            }
        }
    }
}

fn math_one(value: &Number, function: fn(f64) -> f64, can_overflow: bool) -> Result<Number, String> {
    let x = to_float(value)?;
    let result = function(x);
    if result.is_nan() && !x.is_nan() {
        return Err(DOMAIN.to_string());
    }
    if result.is_infinite() && x.is_finite() {
        return Err(if can_overflow { TOO_LARGE } else { DOMAIN }.to_string());
    }
    Ok(Number::Float(result))
}

fn is_odd_float(value: f64) -> bool {
    value.abs() % 2.0 == 1.0
}

fn float_pow(base: f64, exponent: f64) -> Result<f64, String> {
    if exponent == 0.0 {
        return Ok(1.0);
    }
    if base.is_nan() {
        return Ok(base);
    }
    if exponent.is_nan() {
        return Ok(if base == 1.0 { 1.0 } else { exponent });
    }
    if base == 0.0 {
        if exponent < 0.0 {
            return Err("division by zero".to_string());
        }
        return Ok(if is_odd_float(exponent) { base } else { 0.0 });
    }
    let mut base = base;
    let mut negate = false;
    if base < 0.0 {
        if exponent != exponent.floor() {
            if (-base).powf(exponent).is_infinite() {
                return Err(TOO_LARGE.to_string());
            }
            return Err("the result is not a real number".to_string());
        }
        base = -base;
        negate = is_odd_float(exponent);
    }
    if base == 1.0 {
        return Ok(if negate { -1.0 } else { 1.0 });
    }
    let result = base.powf(exponent);
    if result.is_infinite() {
        return Err(TOO_LARGE.to_string());
    }
    Ok(if negate { -result } else { result })
}

fn power(base: &Number, exponent: &Number) -> Result<Number, String> {
    if compare_numbers(&absolute(exponent), &Number::Float(MAX_EXPONENT)) == Ordering::Greater {
        return Err("the exponent is too large".to_string());
    }
    if let (Number::Int(b), Number::Int(e)) = (base, exponent) {
        if !e.is_negative() && !e.is_zero() && b.abs() > BigInt::from_u64(1) {
            let bits = log_helper(&Number::Int(b.abs()), f64::log2)?;
            if e.to_f64().unwrap_or(0.0) * bits > MAX_INT_BITS as f64 {
                return Err(TOO_LARGE.to_string());
            }
        }
    }
    if is_zero_number(base) && compare_with(exponent, 0) == Ordering::Less {
        return Err("division by zero".to_string());
    }
    if let (Number::Int(b), Number::Int(e)) = (base, exponent) {
        if !e.is_negative() {
            return Ok(Number::Int(b.pow(e.to_u64().unwrap_or(0) as u32)));
        }
    }
    let x = to_float(base)?;
    let y = to_float(exponent)?;
    float_pow(x, y).map(Number::Float)
}

fn float_floor_div(x: f64, y: f64) -> f64 {
    let modulo = x % y;
    let mut quotient = (x - modulo) / y;
    if modulo != 0.0 && ((y < 0.0) != (modulo < 0.0)) {
        quotient -= 1.0;
    }
    if quotient != 0.0 {
        let mut floor = quotient.floor();
        if quotient - floor > 0.5 {
            floor += 1.0;
        }
        floor
    } else {
        0.0f64.copysign(x / y)
    }
}

fn float_mod(x: f64, y: f64) -> f64 {
    let modulo = x % y;
    if modulo != 0.0 {
        if (y < 0.0) != (modulo < 0.0) {
            modulo + y
        } else {
            modulo
        }
    } else {
        0.0f64.copysign(y)
    }
}

fn binary(op: BinaryOp, left: &Number, right: &Number) -> Result<Number, String> {
    if matches!(op, BinaryOp::Div | BinaryOp::FloorDiv | BinaryOp::Mod) && is_zero_number(right) {
        return Err("division by zero".to_string());
    }
    if let (BinaryOp::Mul, Number::Int(a), Number::Int(b)) = (op, left, right) {
        if a.bit_length() + b.bit_length() > MAX_INT_BITS + 1 {
            return Err(TOO_LARGE.to_string());
        }
    }
    let value = match (left, right) {
        (Number::Int(a), Number::Int(b)) => match op {
            BinaryOp::Add => Number::Int(a.add(b)),
            BinaryOp::Sub => Number::Int(a.sub(b)),
            BinaryOp::Mul => Number::Int(a.mul(b)),
            BinaryOp::Div => Number::Float(int_true_divide(a, b).ok_or_else(|| TOO_LARGE.to_string())?),
            BinaryOp::FloorDiv => Number::Int(a.div_mod_floor(b).0),
            BinaryOp::Mod => Number::Int(a.div_mod_floor(b).1),
            BinaryOp::Pow => power(left, right)?,
        },
        _ => {
            if op == BinaryOp::Pow {
                power(left, right)?
            } else {
                let x = to_float(left)?;
                let y = to_float(right)?;
                Number::Float(match op {
                    BinaryOp::Add => x + y,
                    BinaryOp::Sub => x - y,
                    BinaryOp::Mul => x * y,
                    BinaryOp::Div => x / y,
                    BinaryOp::FloorDiv => float_floor_div(x, y),
                    _ => float_mod(x, y),
                })
            }
        }
    };
    check_size(value)
}

fn round_float_digits(value: f64, digits: i64) -> Result<f64, String> {
    if !value.is_finite() || value == 0.0 || digits > 323 {
        return Ok(value);
    }
    if digits < -308 {
        return Ok(0.0 * value);
    }
    let (mantissa, exponent) = decompose(value);
    let base = trim(vec![mantissa as u32, (mantissa >> 32) as u32]);
    let (numerator, denominator) = if digits >= 0 {
        if exponent >= 0 {
            return Ok(value);
        }
        (mag_mul(&base, &mag_pow10(digits as u64)), mag_shl(&[1], (-exponent) as u64))
    } else {
        let scale = mag_pow10((-digits) as u64);
        if exponent >= 0 {
            (mag_shl(&base, exponent as u64), scale)
        } else {
            (base, mag_shl(&scale, (-exponent) as u64))
        }
    };
    let (mut quotient, rest) = mag_divmod(&numerator, &denominator);
    let twice = mag_shl(&rest, 1);
    let up = match mag_cmp(&twice, &denominator) {
        Ordering::Greater => true,
        Ordering::Equal => quotient.first().is_some_and(|d| d & 1 == 1),
        Ordering::Less => false,
    };
    if up {
        quotient = mag_add(&quotient, &[1]);
    }
    let rounded = BigInt::from_parts(false, quotient);
    let magnitude = if digits >= 0 {
        int_true_divide(&rounded, &BigInt::from_parts(false, mag_pow10(digits as u64)))
    } else {
        rounded.mul(&BigInt::from_parts(false, mag_pow10((-digits) as u64))).to_f64()
    };
    let magnitude = magnitude.ok_or_else(|| TOO_LARGE.to_string())?;
    Ok(if value < 0.0 { -magnitude } else { magnitude })
}

fn round_value(value: &Number, digits: Option<&Number>) -> Result<Number, String> {
    let digits = match digits {
        None => {
            return Ok(match value {
                Number::Int(number) => Number::Int(number.clone()),
                Number::Float(number) => {
                    let mut rounded = number.round();
                    if (number - rounded).abs() == 0.5 {
                        rounded = 2.0 * (number / 2.0).round();
                    }
                    Number::Int(BigInt::from_f64(rounded))
                }
            })
        }
        Some(Number::Int(digits)) if digits.abs() <= BigInt::from_u64(100) => digits.to_i64().unwrap_or(0),
        Some(_) => return Err("round takes a whole number of digits".to_string()),
    };
    match value {
        Number::Int(number) => {
            if digits >= 0 {
                return Ok(Number::Int(number.clone()));
            }
            let scale = BigInt::from_parts(false, mag_pow10((-digits) as u64));
            let (mut quotient, rest) = number.div_mod_floor(&scale);
            let twice = rest.add(&rest);
            if twice > scale || (twice == scale && quotient.is_odd()) {
                quotient = quotient.add(&BigInt::from_u64(1));
            }
            Ok(Number::Int(quotient.mul(&scale)))
        }
        Number::Float(number) => round_float_digits(*number, digits).map(Number::Float),
    }
}

fn dl_mul(x: f64, y: f64) -> (f64, f64) {
    let product = x * y;
    (product, x.mul_add(y, -product))
}

fn dl_fast_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let lost = b - (sum - a);
    (sum, lost)
}

fn frexp_exponent(value: f64) -> i64 {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    if exponent == 0 {
        let fraction = bits & ((1u64 << 52) - 1);
        (64 - fraction.leading_zeros() as i64) - 1074
    } else {
        exponent - 1022
    }
}

fn vector_norm(mut values: Vec<f64>, max: f64) -> f64 {
    if max.is_infinite() {
        return max;
    }
    if max == 0.0 || values.len() <= 1 {
        return max;
    }
    let max_exponent = frexp_exponent(max);
    if max_exponent < -1023 {
        for value in values.iter_mut() {
            *value /= f64::MIN_POSITIVE;
        }
        return f64::MIN_POSITIVE * vector_norm(values, max / f64::MIN_POSITIVE);
    }
    let scale = pow2(-max_exponent);
    let mut total = 1.0;
    let mut first = 0.0;
    let mut second = 0.0;
    for value in &values {
        let x = value * scale;
        let (high, low) = dl_mul(x, x);
        let (sum, lost) = dl_fast_sum(total, high);
        total = sum;
        first += low;
        second += lost;
    }
    let mut root = (total - 1.0 + (first + second)).sqrt();
    let (high, low) = dl_mul(-root, root);
    let (sum, lost) = dl_fast_sum(total, high);
    total = sum;
    first += low;
    second += lost;
    let correction = total - 1.0 + (first + second);
    root += correction / (2.0 * root);
    root / scale
}

fn one_argument<'a>(name: &str, arguments: &'a [Number]) -> Result<&'a Number, String> {
    if arguments.len() == 1 {
        Ok(&arguments[0])
    } else {
        Err(format!("{name}() takes exactly one argument ({} given)", arguments.len()))
    }
}

const FUNCTIONS: [&str; 26] = [
    "sqrt", "log", "ln", "log10", "log2", "exp", "sin", "cos", "tan", "abs", "round", "floor", "ceil", "asin", "acos",
    "atan", "sinh", "cosh", "tanh", "degrees", "radians", "hypot", "factorial", "pow", "min", "max",
];

fn call_function(name: &str, arguments: &[Number]) -> Result<Number, String> {
    let qualified = format!("math.{name}");
    match name {
        "sqrt" | "exp" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" => {
            let value = one_argument(&qualified, arguments)?;
            let (function, can_overflow): (fn(f64) -> f64, bool) = match name {
                "sqrt" => (f64::sqrt, false),
                "exp" => (f64::exp, true),
                "sin" => (f64::sin, false),
                "cos" => (f64::cos, false),
                "tan" => (f64::tan, false),
                "asin" => (f64::asin, false),
                "acos" => (f64::acos, false),
                "atan" => (f64::atan, false),
                "sinh" => (f64::sinh, true),
                "cosh" => (f64::cosh, true),
                _ => (f64::tanh, false),
            };
            math_one(value, function, can_overflow)
        }
        "log" | "ln" => {
            let number = log_helper(&arguments[0], f64::ln)?;
            match arguments.get(1) {
                None => Ok(Number::Float(number)),
                Some(base) => {
                    let denominator = log_helper(base, f64::ln)?;
                    if denominator == 0.0 {
                        return Err("division by zero".to_string());
                    }
                    Ok(Number::Float(number / denominator))
                }
            }
        }
        "log10" => Ok(Number::Float(log_helper(one_argument(&qualified, arguments)?, f64::log10)?)),
        "log2" => Ok(Number::Float(log_helper(one_argument(&qualified, arguments)?, f64::log2)?)),
        "abs" => Ok(absolute(one_argument("abs", arguments)?)),
        "round" => round_value(&arguments[0], arguments.get(1)),
        "floor" | "ceil" => {
            let value = one_argument(&qualified, arguments)?;
            Ok(match value {
                Number::Int(number) => Number::Int(number.clone()),
                Number::Float(number) => {
                    Number::Int(BigInt::from_f64(if name == "floor" { number.floor() } else { number.ceil() }))
                }
            })
        }
        "degrees" | "radians" => {
            let value = to_float(one_argument(&qualified, arguments)?)?;
            let factor = if name == "degrees" { 180.0 / std::f64::consts::PI } else { std::f64::consts::PI / 180.0 };
            Ok(Number::Float(value * factor))
        }
        "hypot" => {
            let mut values = Vec::new();
            let mut max = 0.0f64;
            for argument in arguments {
                let value = to_float(argument)?.abs();
                if value > max {
                    max = value;
                }
                values.push(value);
            }
            Ok(Number::Float(vector_norm(values, max)))
        }
        "factorial" => {
            if arguments.len() != 1 {
                return Err(format!(
                    "_factorial() takes 1 positional argument but {} were given",
                    arguments.len()
                ));
            }
            let value = &arguments[0];
            let whole = match value {
                Number::Int(_) => true,
                Number::Float(number) => number.fract() == 0.0,
            };
            if !whole || compare_with(value, 0) == Ordering::Less || compare_with(value, 500) == Ordering::Greater {
                return Err("factorial takes a whole number from 0 to 500".to_string());
            }
            let count = match value {
                Number::Int(number) => number.to_u64().unwrap_or(0),
                Number::Float(number) => *number as u64,
            };
            let mut product = BigInt::from_u64(1);
            for factor in 2..=count {
                product = product.mul(&BigInt::from_u64(factor));
            }
            Ok(Number::Int(product))
        }
        "pow" => {
            if arguments.len() < 2 {
                return Err("<lambda>() missing 1 required positional argument: 'exponent'".to_string());
            }
            power(&arguments[0], &arguments[1])
        }
        _ => {
            if arguments.len() == 1 {
                return Err(format!("'{}' object is not iterable", number_type(&arguments[0])));
            }
            let mut best = arguments[0].clone();
            for item in &arguments[1..] {
                let order = compare_numbers(item, &best);
                if (name == "min" && order == Ordering::Less) || (name == "max" && order == Ordering::Greater) {
                    best = item.clone();
                }
            }
            Ok(best)
        }
    }
}

fn evaluate(node: &Node, depth: usize, steps: &mut Vec<String>) -> Result<Number, String> {
    if depth > MAX_DEPTH {
        return Err("the expression is nested too deeply".to_string());
    }
    match node {
        Node::Int(value) => check_size(Number::Int(value.clone())),
        Node::Float(value) => check_size(Number::Float(*value)),
        Node::Keyword => Err("only numbers are allowed".to_string()),
        Node::Name(name) => constant(name).map(Number::Float).ok_or_else(|| format!("unknown name: {name}")),
        Node::Unary(minus, operand) => {
            let value = evaluate(operand, depth + 1, steps)?;
            Ok(match (minus, value) {
                (false, value) => value,
                (true, Number::Int(number)) => Number::Int(number.negated()),
                (true, Number::Float(number)) => Number::Float(-number),
            })
        }
        Node::Binary(op, left, right) => {
            let left = evaluate(left, depth + 1, steps)?;
            let right = evaluate(right, depth + 1, steps)?;
            let value = binary(*op, &left, &right)?;
            steps.push(format!("{} {} {} = {}", format_number(&left), op.symbol(), format_number(&right), format_number(&value)));
            Ok(value)
        }
        Node::Call(function, arguments, keywords) => {
            let name = match function.as_ref() {
                Node::Name(name) if FUNCTIONS.contains(&name.as_str()) => name.as_str(),
                _ => return Err("only the listed functions can be called".to_string()),
            };
            let most = if name == "min" || name == "max" { 20 } else { 2 };
            if *keywords || arguments.is_empty() || arguments.len() > most {
                return Err(format!("{name} takes one or two plain arguments"));
            }
            let values =
                arguments.iter().map(|argument| evaluate(argument, depth + 1, steps)).collect::<Result<Vec<_>, _>>()?;
            let value = check_size(call_function(name, &values)?)?;
            let shown: Vec<String> = values.iter().map(format_number).collect();
            steps.push(format!("{name}({}) = {}", shown.join(", "), format_number(&value)));
            Ok(value)
        }
        Node::Other(kind) => Err(format!("unsupported syntax: {kind}")),
    }
}

pub fn evaluate_expression(expression: &str) -> Result<Number, String> {
    worked(expression).map(|(value, _)| value)
}

fn worked(expression: &str) -> Result<(Number, Vec<String>), String> {
    if py_strip(expression).is_empty() {
        return Err("the expression is empty".to_string());
    }
    if expression.chars().count() > MAX_EXPRESSION {
        return Err(format!("the expression is longer than {MAX_EXPRESSION} characters"));
    }
    let text = normalize_expression(expression).map_err(|error| format!("the expression is not valid arithmetic: {error}"))?;
    if text.is_empty() {
        return Err("the expression is empty".to_string());
    }
    let tree = lex(&text)
        .and_then(|tokens| Parser { tokens, pos: 0, memo: HashMap::new() }.parse())
        .ok_or_else(|| "the expression is not valid arithmetic".to_string())?;
    let mut steps = Vec::new();
    let value = evaluate(&tree, 1, &mut steps)?;
    Ok((value, steps))
}

fn time_difference(expression: &str) -> Option<String> {
    let inside = expression.trim().strip_prefix("time_between(").and_then(|rest| rest.strip_suffix(')'));
    let plain = |text: &str| text.chars().all(|c| c.is_ascii_digit() || " :,-\u{2212}\u{2013}amp.AMP".contains(c));
    let &[first, second] = repair::times(inside.unwrap_or(expression)).as_slice() else { return None };
    let minutes = if inside.is_some() { second - first } else { first - second };
    plain(inside.unwrap_or(expression)).then(|| repair::length(minutes.rem_euclid(24 * 60)))
}

pub fn calculator(expression: &str) -> String {
    if let Some(length) = time_difference(expression) {
        return dumps(&Json::object(vec![("result", Json::Str(length))]));
    }
    match worked(expression) {
        Ok((value, steps)) => {
            let mut fields = vec![("result", Json::Str(format_number(&value)))];
            if (2..=MAX_STEPS).contains(&steps.len()) && steps.iter().all(|step| step.len() <= MAX_STEP_LENGTH) {
                fields.push(("steps", Json::Array(steps.into_iter().map(Json::Str).collect())));
            }
            dumps(&Json::object(fields))
        }
        Err(error) => error_result(&error),
    }
}

pub fn calculator_value(expression: &Json) -> String {
    calculator(&py_str(expression))
}

pub fn calculator_definition() -> Json {
    Json::object(vec![
        ("type", Json::str("function")),
        (
            "function",
            Json::object(vec![
                ("name", Json::str(CALCULATOR)),
                ("description", Json::str(CALCULATOR_DESCRIPTION)),
                (
                    "parameters",
                    Json::object(vec![
                        ("type", Json::str("object")),
                        (
                            "properties",
                            Json::object(vec![(
                                "expression",
                                Json::object(vec![
                                    ("type", Json::str("string")),
                                    (
                                        "description",
                                        Json::str("The expression to evaluate, for example \"(12.5 * 4) / 3\"."),
                                    ),
                                ]),
                            )]),
                        ),
                        ("required", Json::Array(vec![Json::str("expression")])),
                    ]),
                ),
            ]),
        ),
    ])
}

pub fn datetime_definition() -> Json {
    Json::object(vec![
        ("type", Json::str("function")),
        (
            "function",
            Json::object(vec![
                ("name", Json::str(DATETIME_TOOL)),
                ("description", Json::str("Returns the current date, the weekday and the current local time, for the user or for another place.")),
                (
                    "parameters",
                    Json::object(vec![
                        ("type", Json::str("object")),
                        (
                            "properties",
                            Json::object(vec![(
                                "place",
                                Json::object(vec![
                                    ("type", Json::str("string")),
                                    ("description", Json::str("A city or country, only when the user asks about one")),
                                ]),
                            )]),
                        ),
                        ("required", Json::Array(Vec::new())),
                    ]),
                ),
            ]),
        ),
    ])
}

pub fn final_answer_definition() -> Json {
    Json::object(vec![
        ("type", Json::str("function")),
        (
            "function",
            Json::object(vec![
                ("name", Json::str(FINAL_ANSWER)),
                ("description", Json::str("Provides a final answer to the given problem.")),
                (
                    "parameters",
                    Json::object(vec![
                        ("type", Json::str("object")),
                        (
                            "properties",
                            Json::object(vec![(
                                "answer",
                                Json::object(vec![
                                    ("type", Json::str("string")),
                                    ("description", Json::str("The final answer to the problem")),
                                ]),
                            )]),
                        ),
                        ("required", Json::Array(vec![Json::str("answer")])),
                    ]),
                ),
            ]),
        ),
    ])
}

pub fn tool_line(definition: &Json) -> String {
    dumps(definition)
}

pub fn tools_block(lines: &[String]) -> String {
    if lines.is_empty() {
        String::new()
    } else {
        format!("{TOOLS_HEADER}\n{}", lines.join("\n"))
    }
}

pub fn error_result(message: &str) -> String {
    dumps(&Json::object(vec![("error", Json::str(message))]))
}

pub fn is_failed_result(content: &str) -> bool {
    if !py_lstrip(content).starts_with('{') {
        return false;
    }
    matches!(loads(content), Some(Json::Object(entries)) if has_key(&entries, "error"))
}

fn valid_tool_name(name: &str) -> bool {
    let core = name.strip_suffix('\n').unwrap_or(name);
    let mut chars = core.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    let rest: Vec<char> = chars.collect();
    rest.len() <= 63 && rest.iter().all(|&c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

pub fn definition_name(definition: &Json) -> Result<String, String> {
    let function = match definition.get("function") {
        Some(Json::Object(function)) => function,
        _ => return Err("a tool needs a function object".to_string()),
    };
    match lookup(function, "name") {
        Some(Json::Str(name)) if valid_tool_name(name) => Ok(name.clone()),
        other => Err(format!("invalid tool name: {}", py_repr(other.unwrap_or(&Json::Null)))),
    }
}

pub fn normalized_definition(tool: &Json) -> Result<Json, String> {
    let entries = match tool {
        Json::Object(entries) => entries,
        other => return Err(format!("'{}' object has no attribute 'get'", type_name(other))),
    };
    let kind = lookup(entries, "type").cloned().unwrap_or_else(|| Json::str("function"));
    if !py_eq(&kind, &Json::str("function")) {
        return Err("only function tools are supported".to_string());
    }
    let function = match lookup(entries, "function") {
        Some(Json::Object(function)) => function,
        _ => return Err("a tool needs a function object".to_string()),
    };
    let name = definition_name(&Json::object(vec![("function", Json::Object(function.clone()))]))?;
    let mut entry = vec![("name".to_string(), Json::Str(name.clone()))];
    if let Some(description) = lookup(function, "description") {
        if *description != Json::Null {
            entry.push(("description".to_string(), Json::Str(py_str(description))));
        }
    }
    if let Some(parameters) = lookup(function, "parameters") {
        if *parameters != Json::Null {
            if !matches!(parameters, Json::Object(_)) {
                return Err(format!("the parameters of {name} must be a JSON schema object"));
            }
            entry.push(("parameters".to_string(), parameters.clone()));
        }
    }
    Ok(Json::object(vec![("type", Json::str("function")), ("function", Json::Object(entry))]))
}

pub fn new_call_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let state = RandomState::new();
    let mut first = state.build_hasher();
    first.write_u64(count);
    first.write_u128(nanos);
    let high = first.finish();
    let mut second = state.build_hasher();
    second.write_u64(high);
    second.write_u64(count.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let low = second.finish();
    format!("call_{high:016x}{:08x}", low >> 32)
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub name: String,
    pub arguments: JsonMap,
    pub id: String,
    pub error: Option<String>,
    pub raw_arguments: Option<String>,
    pub argument_list: Option<Vec<Json>>,
}

impl PartialEq for ToolCall {
    fn eq(&self, other: &ToolCall) -> bool {
        self.name == other.name
            && self.arguments == other.arguments
            && self.id == other.id
            && self.error == other.error
            && self.raw_arguments == other.raw_arguments
    }
}

impl ToolCall {
    pub fn new(name: impl Into<String>, arguments: JsonMap) -> ToolCall {
        ToolCall {
            name: name.into(),
            arguments,
            id: new_call_id(),
            error: None,
            raw_arguments: None,
            argument_list: None,
        }
    }

    fn failed(name: String, error: &str) -> ToolCall {
        let mut call = ToolCall::new(name, Vec::new());
        call.error = Some(error.to_string());
        call
    }

    pub fn arguments_json(&self) -> String {
        dumps(&Json::Object(self.arguments.clone()))
    }

    pub fn as_openai(&self) -> Json {
        Json::object(vec![
            ("id", Json::str(self.id.clone())),
            ("type", Json::str("function")),
            (
                "function",
                Json::object(vec![("name", Json::str(self.name.clone())), ("arguments", Json::Str(self.arguments_json()))]),
            ),
        ])
    }
}

fn tag_at(text: &str, index: usize, tag: &str) -> bool {
    text.as_bytes().get(index..index + tag.len()).is_some_and(|found| found.eq_ignore_ascii_case(tag.as_bytes()))
}

fn open_tag_end(text: &str, index: usize) -> Option<usize> {
    if !tag_at(text, index, "<tool_call") {
        return None;
    }
    let after = index + "<tool_call".len();
    if text[after..].chars().next().is_some_and(is_word) {
        return None;
    }
    text[after..].find('>').map(|offset| after + offset + 1)
}

fn close_tag_end(text: &str, index: usize) -> Option<usize> {
    if !tag_at(text, index, "</tool_call") {
        return None;
    }
    let after = index + "</tool_call".len();
    let rest = &text[after..];
    let trimmed = rest.trim_start_matches(is_space);
    let position = after + rest.len() - trimmed.len();
    if trimmed.starts_with('>') {
        Some(position + 1)
    } else {
        None
    }
}

fn find_open_tag(text: &str, from: usize) -> Option<usize> {
    text[from..].match_indices('<').find_map(|(offset, _)| open_tag_end(text, from + offset))
}

fn call_blocks(text: &str) -> Vec<(usize, usize, usize)> {
    let mut blocks = Vec::new();
    let mut from = 0;
    while let Some(body) = find_open_tag(text, from) {
        let close = text[body..]
            .match_indices('<')
            .find_map(|(offset, _)| close_tag_end(text, body + offset).map(|end| (body + offset, end)));
        match close {
            Some((body_end, end)) => {
                blocks.push((body, body_end, end));
                from = end;
            }
            None => break,
        }
    }
    blocks
}

pub fn parse_tool_calls(text: &str, allow_unclosed: bool) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut end = 0;
    for (body_start, body_end, block_end) in call_blocks(text) {
        calls.extend(parse_block(&text[body_start..body_end]));
        end = block_end;
    }
    if allow_unclosed {
        if let Some(body) = find_open_tag(text, end) {
            calls.extend(parse_block(&text[body..]));
        }
    }
    calls
}

pub fn has_open_call(text: &str) -> bool {
    let lowered = text.to_ascii_lowercase();
    match lowered.rfind("<tool_call") {
        Some(opened) => !lowered[opened..].contains(TOOL_CALL_CLOSE),
        None => false,
    }
}

fn strip_fence(text: &str) -> String {
    let chars = chars_of(text);
    let length = chars.len();
    let fence = |index: usize| index + 3 <= length && chars[index..index + 3].iter().all(|&c| c == '`');
    let mut start = 0;
    if fence(0) {
        start = 3;
        while start < length && chars[start].is_ascii_alphabetic() {
            start += 1;
        }
        start = skip_space(&chars, start);
    }
    let mut end = length;
    if length >= 3 && fence(length - 3) && length - 3 >= start {
        let mut position = length - 3;
        while position > start && is_space(chars[position - 1]) {
            position -= 1;
        }
        end = position;
    }
    chars[start..end.max(start)].iter().collect()
}

fn parse_block(body: &str) -> Vec<ToolCall> {
    let raw = strip_fence(py_strip(body));
    match load_objects(&raw) {
        None => vec![ToolCall::failed(String::new(), "the tool call is not a JSON object")],
        Some(payloads) => payloads.iter().map(|payload| call_from_payload(payload)).collect(),
    }
}

fn call_from_payload(payload: &[(String, Json)]) -> ToolCall {
    let function = lookup(payload, "function");
    let mut payload = payload;
    if let Some(Json::Object(inner)) = function {
        if matches!(lookup(inner, "name"), Some(Json::Str(_))) {
            payload = inner;
        }
    }
    let mut name = match lookup(payload, "name") {
        Some(Json::Str(name)) => Some(name.clone()),
        _ => None,
    };
    if name.is_none() {
        if let Some(Json::Str(text)) = function {
            name = Some(text.clone());
        }
    }
    let name = match name {
        Some(name) if !py_strip(&name).is_empty() => py_strip(&name).to_string(),
        _ => return ToolCall::failed(String::new(), "the tool call has no \"name\""),
    };
    let mut arguments = ["arguments", "parameters", "args", "input"]
        .iter()
        .find_map(|key| lookup(payload, key))
        .cloned()
        .unwrap_or(Json::Object(Vec::new()));
    if let Json::Str(text) = &arguments {
        if py_strip(text).is_empty() {
            arguments = Json::Object(Vec::new());
        } else {
            match load_objects(text) {
                Some(mut loaded) if loaded.len() == 1 => arguments = Json::Object(loaded.remove(0)),
                _ => {
                    let mut call = ToolCall::failed(name, "\"arguments\" must be a JSON object");
                    call.raw_arguments = Some(text.clone());
                    return call;
                }
            }
        }
    }
    match arguments {
        Json::Null => ToolCall::new(name, Vec::new()),
        Json::Object(entries) => ToolCall::new(name, entries),
        other => {
            let mut call = ToolCall::failed(name, "\"arguments\" must be a JSON object");
            if let Json::Array(items) = other {
                call.argument_list = Some(items);
            }
            call
        }
    }
}

fn load_objects(text: &str) -> Option<Vec<JsonMap>> {
    let text = py_strip(text);
    let chars = chars_of(text);
    if chars.is_empty() || chars.len() > MAX_BODY {
        return None;
    }
    match loads(text) {
        Some(Json::Object(entries)) => return Some(vec![entries]),
        Some(Json::Array(items)) if !items.is_empty() && items.iter().all(|item| matches!(item, Json::Object(_))) => {
            return Some(
                items
                    .into_iter()
                    .filter_map(|item| match item {
                        Json::Object(entries) => Some(entries),
                        _ => None,
                    })
                    .collect(),
            );
        }
        _ => {}
    }
    let mut objects = Vec::new();
    let mut position = chars.iter().position(|&c| c == '{');
    while let Some(start) = position {
        match raw_decode(&chars, start, false) {
            None => {
                if let Some(repaired) = repair_json(&chars[start..]) {
                    if let Some((Json::Object(entries), _)) = raw_decode(&chars_of(&repaired), 0, false) {
                        objects.push(entries);
                    }
                }
                break;
            }
            Some((value, end)) => {
                if let Json::Object(entries) = value {
                    objects.push(entries);
                }
                let mut next = end;
                while next < chars.len() && matches!(chars[next], ' ' | '\t' | '\r' | '\n' | ',' | ';') {
                    next += 1;
                }
                position = if chars.get(next) == Some(&'{') { Some(next) } else { None };
            }
        }
    }
    if objects.is_empty() {
        None
    } else {
        Some(objects)
    }
}

fn is_space_piece(piece: &str) -> bool {
    !piece.is_empty() && piece.chars().all(is_space)
}

fn repair_json(text: &[char]) -> Option<String> {
    let mut out: Vec<String> = Vec::new();
    let mut stack: Vec<char> = Vec::new();
    let mut quote: Option<char> = None;
    let mut index = 0;
    while index < text.len() {
        let c = text[index];
        if let Some(open) = quote {
            if c == '\\' && index + 1 < text.len() {
                let following = text[index + 1];
                out.push(if open == '\'' && following == '\'' { "'".to_string() } else { format!("{c}{following}") });
                index += 2;
                continue;
            }
            if c == open {
                out.push("\"".to_string());
                quote = None;
            } else if c == '"' {
                out.push("\\\"".to_string());
            } else if c == '\n' {
                out.push("\\n".to_string());
            } else {
                out.push(c.to_string());
            }
            index += 1;
            continue;
        }
        if c == '"' || c == '\'' {
            quote = Some(c);
            out.push("\"".to_string());
        } else if c == '{' || c == '[' {
            stack.push(if c == '{' { '}' } else { ']' });
            out.push(c.to_string());
        } else if c == '}' || c == ']' {
            if stack.last() != Some(&c) {
                return None;
            }
            while out.last().is_some_and(|piece| is_space_piece(piece)) {
                out.pop();
            }
            if out.last().is_some_and(|piece| piece == ",") {
                out.pop();
            }
            stack.pop();
            out.push(c.to_string());
            if stack.is_empty() {
                return Some(out.concat());
            }
        } else if is_alpha(c) || c == '_' {
            let mut end = index;
            while end < text.len() && (is_alnum(text[end]) || text[end] == '_') {
                end += 1;
            }
            let word: String = text[index..end].iter().collect();
            out.push(
                match word.as_str() {
                    "True" => "true",
                    "False" => "false",
                    "None" => "null",
                    other => other,
                }
                .to_string(),
            );
            index = end;
            continue;
        } else {
            out.push(c.to_string());
        }
        index += 1;
    }
    if quote.is_some() || stack.is_empty() {
        return None;
    }
    while out.last().is_some_and(|piece| is_space_piece(piece) || piece == ",") {
        out.pop();
    }
    let mut repaired = out.concat();
    repaired.extend(stack.iter().rev());
    Some(repaired)
}

pub fn tool_call_text(name: &str, arguments: &Json) -> String {
    let mut arguments = arguments.clone();
    if let Json::Str(text) = &arguments {
        let loaded = if py_strip(text).is_empty() { Some(vec![Vec::new()]) } else { load_objects(text) };
        if let Some(mut loaded) = loaded {
            if loaded.len() == 1 {
                arguments = Json::Object(loaded.remove(0));
            }
        }
    }
    let body = dumps(&Json::object(vec![("name", Json::str(name)), ("arguments", arguments)]));
    format!("{TOOL_CALL_OPEN}\n{body}\n{TOOL_CALL_CLOSE}")
}

fn tail_start(text: &str, count: usize) -> usize {
    if count == 0 {
        return text.len();
    }
    text.char_indices().rev().nth(count - 1).map_or(0, |(index, _)| index)
}

fn partial_suffix(text: &str, token: &str) -> usize {
    let limit = text.chars().count().min(token.chars().count() - 1);
    (1..=limit).rev().find(|&size| token.starts_with(&text[tail_start(text, size)..])).unwrap_or(0)
}

#[derive(Clone, Debug)]
pub struct VisibleText {
    pub shown: String,
    buffer: String,
    hidden: bool,
    round_start: bool,
}

impl Default for VisibleText {
    fn default() -> VisibleText {
        VisibleText::new()
    }
}

impl VisibleText {
    pub fn new() -> VisibleText {
        VisibleText { shown: String::new(), buffer: String::new(), hidden: false, round_start: true }
    }

    pub fn feed(&mut self, delta: &str) -> String {
        self.buffer.push_str(delta);
        let mut out = String::new();
        while !self.buffer.is_empty() {
            if self.hidden {
                match self.buffer.find(TOOL_CALL_CLOSE) {
                    None => {
                        let start = tail_start(&self.buffer, TOOL_CALL_CLOSE.len() - 1);
                        self.buffer = self.buffer[start..].to_string();
                        break;
                    }
                    Some(close) => {
                        self.buffer = self.buffer[close + TOOL_CALL_CLOSE.len()..].to_string();
                        self.hidden = false;
                        continue;
                    }
                }
            }
            if let Some(opened) = self.buffer.find(TOOL_CALL_OPEN) {
                out.push_str(&self.buffer[..opened]);
                self.buffer = self.buffer[opened + TOOL_CALL_OPEN.len()..].to_string();
                self.hidden = true;
                continue;
            }
            let keep = partial_suffix(&self.buffer, TOOL_CALL_OPEN);
            let split = tail_start(&self.buffer, keep);
            out.push_str(&self.buffer[..split]);
            self.buffer = self.buffer[split..].to_string();
            break;
        }
        self.emit(out)
    }

    pub fn add(&mut self, text: &str) -> String {
        self.emit(text.to_string())
    }

    pub fn next_round(&mut self) -> String {
        let out = if self.hidden { String::new() } else { std::mem::take(&mut self.buffer) };
        self.buffer.clear();
        self.hidden = false;
        let shown = self.emit(out);
        self.round_start = true;
        shown
    }

    fn emit(&mut self, text: String) -> String {
        let mut text = text;
        if self.round_start {
            text = py_lstrip(&text).to_string();
            if text.is_empty() {
                return String::new();
            }
            if !py_strip(&self.shown).is_empty() {
                text = format!("\n\n{text}");
            }
            self.round_start = false;
            self.shown = py_rstrip(&self.shown).to_string();
        }
        self.shown.push_str(&text);
        text
    }
}

pub type Clock = Arc<dyn Fn() -> Now + Send + Sync>;

pub fn system_clock() -> Clock {
    Arc::new(Now::read)
}

fn local_fields(seconds: i64, offset: i64) -> JsonMap {
    let moment = Now { seconds, offset }.moment();
    vec![
        ("date".to_string(), Json::Str(moment.date())),
        ("weekday".to_string(), Json::str(moment.weekday_name())),
        ("time".to_string(), Json::Str(moment.time())),
    ]
}

fn compared(ahead: i64) -> String {
    match ahead {
        0 => "same time".to_string(),
        _ => format!("{} {}", repair::hours_and_minutes(ahead.abs()), if ahead > 0 { "ahead" } else { "behind" }),
    }
}

pub fn current_datetime(now: Now, place: &str) -> String {
    let place = place.trim();
    if place.is_empty() {
        return dumps(&Json::Object(local_fields(now.seconds, now.offset)));
    }
    let mut fields = vec![("place".to_string(), Json::str(place))];
    match zones::find(place) {
        Some(Place::One(zone)) => {
            let offset = zone.offset(now.seconds);
            fields.extend(local_fields(now.seconds, offset));
            fields.push((DIFFERENCE.to_string(), Json::Str(compared(offset - now.offset))));
        }
        Some(Place::Several(cities)) => {
            let moments: Vec<_> = cities.iter().map(|(city, zone)| (city, Now { seconds: now.seconds, offset: zone.offset(now.seconds) }.moment())).collect();
            if let Some((_, first)) = moments.first() {
                fields.push(("date".to_string(), Json::Str(first.date())));
                fields.push(("weekday".to_string(), Json::str(first.weekday_name())));
            }
            let times = moments.iter().map(|(city, moment)| (city.to_string(), Json::Str(moment.time()))).collect();
            fields.push(("times".to_string(), Json::Object(times)));
        }
        None => {
            fields = vec![("error".to_string(), Json::Str(format!("the time zone of {place} is not known")))];
            fields.extend(local_fields(now.seconds, now.offset).into_iter().map(|(key, value)| (format!("{key} of the user"), value)));
        }
    }
    dumps(&Json::Object(fields))
}

#[derive(Clone, Debug, PartialEq)]
pub enum HandlerError {
    Tool(String),
    Failure(String),
}

pub type Handler = Arc<dyn Fn(&[(String, Json)]) -> Result<String, HandlerError> + Send + Sync>;

#[derive(Clone)]
pub struct ToolConfig {
    pub calculator: bool,
    pub max_rounds: usize,
    pub clock: bool,
    pub now: Clock,
}

impl Default for ToolConfig {
    fn default() -> ToolConfig {
        ToolConfig { calculator: true, max_rounds: 5, clock: true, now: system_clock() }
    }
}

impl ToolConfig {
    pub fn new(calculator: bool, max_rounds: i64, clock: bool) -> Result<ToolConfig, String> {
        if max_rounds < 0 {
            return Err("tool limits must be positive".to_string());
        }
        Ok(ToolConfig { calculator, max_rounds: max_rounds as usize, clock, now: system_clock() })
    }

    pub fn with_clock(mut self, now: Clock) -> ToolConfig {
        self.now = now;
        self
    }

    pub fn enabled(&self) -> Vec<String> {
        let mut names = Vec::new();
        if self.calculator {
            names.push(CALCULATOR.to_string());
        }
        if self.clock {
            names.push(DATETIME_TOOL.to_string());
        }
        names
    }

    pub fn handlers(&self, names: &[String]) -> Vec<(String, Handler)> {
        let mut table: Vec<(String, Handler)> = Vec::new();
        for name in names {
            if table.iter().any(|(known, _)| known == name) {
                continue;
            }
            let handler: Handler = match name.as_str() {
                CALCULATOR => Arc::new(|arguments: &[(String, Json)]| {
                    Ok(calculator_value(&argument(arguments, "expression")))
                }),
                DATETIME_TOOL => {
                    let now = self.now.clone();
                    Arc::new(move |arguments: &[(String, Json)]| {
                        let place = arguments.iter().find_map(|(_, value)| value.as_str()).unwrap_or_default();
                        Ok(current_datetime(now(), place))
                    })
                }
                _ => continue,
            };
            table.push((name.clone(), handler));
        }
        table
    }

    pub fn toolbox(&self, builtin: Option<&[String]>, client: &[Json], prefix: &str) -> Result<Toolbox, String> {
        let enabled = self.enabled();
        let requested: Vec<String> = builtin.map_or_else(|| enabled.clone(), |names| names.to_vec());
        let mut wanted: Vec<String> =
            BUILTIN_TOOLS.iter().filter(|name| requested.iter().any(|item| item == *name)).map(|name| name.to_string()).collect();
        wanted.extend(requested.iter().filter(|name| !BUILTIN_TOOLS.contains(&name.as_str())).cloned());
        for name in &wanted {
            if !BUILTIN_TOOLS.contains(&name.as_str()) {
                return Err(format!("unknown built-in tool: {name}"));
            }
            if !enabled.contains(name) {
                return Err(format!("the {name} tool is unavailable because it is turned off"));
            }
        }
        let client_definitions = client.iter().map(normalized_definition).collect::<Result<Vec<_>, _>>()?;
        let mut client_names: Vec<String> = Vec::new();
        for definition in &client_definitions {
            let name = definition_name(definition)?;
            if !client_names.contains(&name) {
                client_names.push(name);
            }
        }
        let server_names: Vec<String> = wanted.into_iter().filter(|name| !client_names.contains(name)).collect();
        let mut definitions: Vec<Json> = server_names
            .iter()
            .map(|name| if name == CALCULATOR { calculator_definition() } else { datetime_definition() })
            .collect();
        definitions.extend(client_definitions);
        Ok(Toolbox {
            definitions,
            handlers: self.handlers(&server_names),
            client_names,
            max_rounds: self.max_rounds,
            prefix: prefix.to_string(),
        })
    }
}

#[derive(Clone)]
pub struct Toolbox {
    pub definitions: Vec<Json>,
    pub handlers: Vec<(String, Handler)>,
    pub client_names: Vec<String>,
    pub max_rounds: usize,
    pub prefix: String,
}

impl Default for Toolbox {
    fn default() -> Toolbox {
        Toolbox {
            definitions: Vec::new(),
            handlers: Vec::new(),
            client_names: Vec::new(),
            max_rounds: 5,
            prefix: String::new(),
        }
    }
}

fn required_names(value: Option<&Json>) -> Result<Vec<String>, String> {
    let value = match value {
        None => return Ok(Vec::new()),
        Some(value) => value,
    };
    match value {
        Json::Null | Json::Bool(false) => Ok(Vec::new()),
        Json::Int(number) if number.is_zero() => Ok(Vec::new()),
        Json::Float(number) if *number == 0.0 => Ok(Vec::new()),
        Json::Array(items) => Ok(items.iter().filter_map(|item| item.as_str().map(str::to_string)).collect()),
        Json::Object(entries) => Ok(entries.iter().map(|(key, _)| key.clone()).collect()),
        Json::Str(text) => Ok(text.chars().map(String::from).collect()),
        other => Err(format!("'{}' object is not iterable", type_name(other))),
    }
}

impl Toolbox {
    pub fn lines(&self) -> Vec<String> {
        self.definitions.iter().map(tool_line).collect()
    }

    pub fn active(&self) -> bool {
        !self.definitions.is_empty() || !self.prefix.is_empty()
    }

    pub fn names(&self) -> Vec<String> {
        self.definitions.iter().filter_map(|definition| definition_name(definition).ok()).collect()
    }

    fn checked_names(&self) -> Result<Vec<String>, String> {
        self.definitions.iter().map(definition_name).collect()
    }

    pub fn is_client(&self, name: &str) -> bool {
        self.client_names.iter().any(|known| known == name)
    }

    pub fn is_final(&self, name: &str) -> bool {
        name == FINAL_ANSWER && !self.is_client(name)
    }

    pub fn handler(&self, name: &str) -> Option<&Handler> {
        self.handlers.iter().find(|(known, _)| known == name).map(|(_, handler)| handler)
    }

    pub fn prepare(&self, call: &ToolCall) -> Result<ToolCall, String> {
        if call.name.is_empty() {
            return Ok(call.clone());
        }
        let names = self.checked_names()?;
        let name = match declared_name(&call.name, &names) {
            Some(name) => name,
            None => {
                if let Some(routed) = self.days_between_call(call, &names) {
                    return self.prepare(&routed);
                }
                let listed = if names.is_empty() { "none".to_string() } else { names.join(", ") };
                let mut unknown = call.clone();
                unknown.error = Some(format!("unknown tool \"{}\"; the available tools are: {listed}", call.name));
                return Ok(unknown);
            }
        };
        let mut call = call.clone();
        call.name = name.clone();
        let definition = match self.definitions.iter().find(|item| definition_name(item).ok().as_deref() == Some(&name)) {
            Some(definition) => definition,
            None => return Ok(call),
        };
        let parameters = match definition.get("function").and_then(|function| function.get("parameters")) {
            Some(Json::Object(parameters)) => parameters,
            _ => return Ok(call),
        };
        let empty: JsonMap = Vec::new();
        let properties = match lookup(parameters, "properties") {
            Some(Json::Object(properties)) => properties,
            _ => &empty,
        };
        let required = required_names(lookup(parameters, "required"))?;
        let mut arguments = call.arguments.clone();
        if call.error.is_some() {
            let raw = match &call.raw_arguments {
                None => return Ok(call),
                Some(raw) => raw.clone(),
            };
            let single: Vec<String> = if required.len() == 1 {
                required.clone()
            } else if properties.len() == 1 {
                vec![properties[0].0.clone()]
            } else {
                Vec::new()
            };
            if single.len() != 1 {
                return Ok(call);
            }
            arguments = vec![(single[0].clone(), Json::Str(raw))];
            call.error = None;
        }
        if arguments.len() == 1
            && required.len() == 1
            && !has_key(&arguments, &required[0])
            && !arguments.iter().any(|(key, _)| has_key(properties, key))
        {
            let value = arguments[0].1.clone();
            arguments = vec![(required[0].clone(), value)];
        }
        for entry in arguments.iter_mut() {
            if let Some(Json::Object(spec)) = lookup(properties, &entry.0) {
                entry.1 = coerced(&entry.1, lookup(spec, "type"));
            }
        }
        if let Some(missing) = required.iter().find(|item| !has_key(&arguments, item)) {
            let problem = format!("missing the required argument \"{missing}\"");
            call.arguments = arguments;
            call.error = Some(usage(&name, &problem, properties, &required));
            return Ok(call);
        }
        for (key, value) in &arguments {
            if let Some(Json::Object(spec)) = lookup(properties, key) {
                if let Some(Json::Array(choices)) = lookup(spec, "enum") {
                    if !choices.iter().any(|choice| py_eq(value, choice)) {
                        let listed = choices.iter().map(dumps).collect::<Vec<_>>().join(", ");
                        let error = format!("\"{key}\" must be one of {listed}");
                        call.arguments = arguments.clone();
                        call.error = Some(error);
                        return Ok(call);
                    }
                }
            }
        }
        if lookup(parameters, "additionalProperties") == Some(&Json::Bool(false)) {
            if let Some((unknown, _)) = arguments.iter().find(|(key, _)| !has_key(properties, key)) {
                let problem = format!("unknown argument \"{unknown}\"");
                let error = usage(&name, &problem, properties, &required);
                call.arguments = arguments.clone();
                call.error = Some(error);
                return Ok(call);
            }
        }
        call.arguments = arguments;
        Ok(call)
    }

    fn days_between_call(&self, call: &ToolCall, names: &[String]) -> Option<ToolCall> {
        if !is_days_between(&call.name) || !names.iter().any(|name| name == CALCULATOR) || self.is_client(CALCULATOR) {
            return None;
        }
        let dates = if let Some(items) = &call.argument_list {
            iso_dates(&dumps(&Json::Array(items.clone())))
        } else if let Some(raw) = &call.raw_arguments {
            iso_dates(raw)
        } else {
            named_dates(&call.arguments)
        };
        let expression = match (dates.as_slice(), lookup(&call.arguments, "expression").and_then(Json::as_str)) {
            ([start, end], _) => format!("days_between({start}, {end})"),
            (_, Some(expression)) => expression.to_string(),
            _ => return None,
        };
        let mut routed = call.clone();
        routed.name = CALCULATOR.to_string();
        routed.arguments = vec![("expression".to_string(), Json::Str(expression))];
        routed.error = None;
        routed.raw_arguments = None;
        routed.argument_list = None;
        Some(routed)
    }

    pub fn execute(&self, call: &ToolCall) -> Result<String, String> {
        let call = self.prepare(call)?;
        if let Some(error) = &call.error {
            return Ok(error_result(error));
        }
        let handler = match self.handler(&call.name) {
            Some(handler) => handler,
            None => return Ok(error_result(&format!("the tool {} cannot run here", call.name))),
        };
        Ok(match handler(&call.arguments) {
            Ok(text) => text,
            Err(HandlerError::Tool(message)) => error_result(&message),
            Err(HandlerError::Failure(kind)) => error_result(&format!("{} failed: {kind}", call.name)),
        })
    }
}

fn iso_date_end(chars: &[char], start: usize) -> Option<usize> {
    if !free_before(chars, start) {
        return None;
    }
    date_core_ends(chars, start).into_iter().find(|&end| free_after(chars, end))
}

fn iso_dates(text: &str) -> Vec<String> {
    let chars = chars_of(text);
    let mut found = Vec::new();
    let mut position = 0;
    while position < chars.len() {
        if let Some(end) = iso_date_end(&chars, position) {
            found.push(chars[position..end].iter().collect());
            position = end;
            continue;
        }
        position += 1;
    }
    found
}

fn is_iso_date(text: &str) -> bool {
    let chars = chars_of(text);
    date_core_ends(&chars, 0).contains(&chars.len())
}

fn is_days_between(name: &str) -> bool {
    let last = py_strip(name).rsplit('.').next().unwrap_or("");
    ["days_between", "time_between"].contains(&last.replace(['-', ' '], "_").to_lowercase().as_str())
}

fn date_role(key: &str) -> Option<&'static str> {
    let chars = chars_of(key);
    let mut split = String::new();
    let mut index = 0;
    while index < chars.len() {
        if index + 1 < chars.len() && chars[index].is_ascii_lowercase() && chars[index + 1].is_ascii_uppercase() {
            split.push(chars[index]);
            split.push('_');
            split.push(chars[index + 1]);
            index += 2;
            continue;
        }
        split.push(chars[index]);
        index += 1;
    }
    let lowered = chars_of(&split.to_lowercase());
    let mut words: Vec<String> = Vec::new();
    let mut index = 0;
    while index < lowered.len() {
        let c = lowered[index];
        let mut end = index;
        if c.is_ascii_lowercase() {
            while end < lowered.len() && lowered[end].is_ascii_lowercase() {
                end += 1;
            }
        } else if is_decimal(c) {
            while end < lowered.len() && is_decimal(lowered[end]) {
                end += 1;
            }
        } else {
            index += 1;
            continue;
        }
        words.push(lowered[index..end].iter().collect());
        index = end;
    }
    let mut roles: Vec<&'static str> = Vec::new();
    for word in words {
        let word = if word != "date" && word.starts_with("date") {
            word[4..].to_string()
        } else if word != "date" && word.ends_with("date") {
            word[..word.len() - 4].to_string()
        } else {
            word
        };
        let role = if ["start", "from", "begin", "since", "first", "1"].contains(&word.as_str()) {
            Some("start")
        } else if ["end", "to", "until", "till", "second", "2"].contains(&word.as_str()) {
            Some("end")
        } else {
            None
        };
        if let Some(role) = role {
            if !roles.contains(&role) {
                roles.push(role);
            }
        }
    }
    if roles.len() == 1 {
        Some(roles[0])
    } else {
        None
    }
}

fn named_dates(arguments: &[(String, Json)]) -> Vec<String> {
    let mut found: Vec<(Option<&'static str>, String)> = Vec::new();
    for (key, value) in arguments {
        let (role, items): (Option<&'static str>, Vec<&Json>) = match value {
            Json::Array(items) => (None, items.iter().collect()),
            other => (date_role(key), vec![other]),
        };
        for item in items {
            if let Json::Str(text) = item {
                let text = py_strip(text).trim_matches(is_quote);
                if is_iso_date(text) {
                    found.push((role, text.to_string()));
                }
            }
        }
    }
    if found.len() == 2 && found[0].0 != found[1].0 && (found[0].0 == Some("end") || found[1].0 == Some("start")) {
        found.reverse();
    }
    found.into_iter().map(|(_, text)| text).collect()
}

fn declared_name(name: &str, names: &[String]) -> Option<String> {
    if names.iter().any(|known| known == name) {
        return Some(name.to_string());
    }
    let stripped = py_strip(name);
    let mut candidates: Vec<String> = Vec::new();
    for candidate in [
        stripped.to_string(),
        stripped.rsplit('.').next().unwrap_or("").to_string(),
        stripped.replace(['-', ' '], "_"),
    ] {
        if !candidates.contains(&candidate) {
            candidates.push(candidate);
        }
    }
    for candidate in candidates {
        let lowered = candidate.to_lowercase();
        let matches: Vec<&String> = names.iter().filter(|known| known.to_lowercase() == lowered).collect();
        if matches.len() == 1 {
            return Some(matches[0].clone());
        }
    }
    None
}

fn python_float(text: &str) -> Option<f64> {
    let mut ascii = String::new();
    for c in py_strip(text).chars() {
        if let Some(digit) = decimal_value(c) {
            ascii.push(char::from_digit(digit, 10)?);
        } else if c.is_ascii() && !c.is_ascii_whitespace() {
            ascii.push(c);
        } else {
            return None;
        }
    }
    let chars = chars_of(&ascii);
    let mut cleaned = String::new();
    for (index, &c) in chars.iter().enumerate() {
        if c == '_' {
            let before = index > 0 && chars[index - 1].is_ascii_digit();
            let after = chars.get(index + 1).is_some_and(|d| d.is_ascii_digit());
            if !before || !after {
                return None;
            }
            continue;
        }
        cleaned.push(c);
    }
    let unsigned = cleaned.trim_start_matches(['+', '-']);
    if cleaned.len() - unsigned.len() > 1 {
        return None;
    }
    let negative = cleaned.starts_with('-');
    let lowered = unsigned.to_ascii_lowercase();
    if lowered == "inf" || lowered == "infinity" {
        return Some(if negative { f64::NEG_INFINITY } else { f64::INFINITY });
    }
    if lowered == "nan" {
        return Some(if negative { -f64::NAN } else { f64::NAN });
    }
    let bytes = unsigned.as_bytes();
    let mut index = 0;
    let mut digits = 0;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        index += 1;
        digits += 1;
    }
    if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if index < bytes.len() && (bytes[index] == b'e' || bytes[index] == b'E') {
        index += 1;
        if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
            index += 1;
        }
        let start = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index == start {
            return None;
        }
    }
    if index != bytes.len() {
        return None;
    }
    let mut literal = unsigned.to_string();
    if literal.starts_with('.') {
        literal.insert(0, '0');
    }
    if let Some(point) = literal.find('.') {
        if !literal[point + 1..].starts_with(|c: char| c.is_ascii_digit()) {
            literal.insert(point + 1, '0');
        }
    }
    let value = literal.parse::<f64>().ok()?;
    Some(if negative { -value } else { value })
}

fn coerced(value: &Json, declared: Option<&Json>) -> Json {
    let kinds: Vec<&Json> = match declared {
        Some(Json::Array(items)) => items.iter().collect(),
        Some(other) => vec![other],
        None => vec![&Json::Null],
    };
    let wants = |kind: &str| kinds.iter().any(|item| item.as_str() == Some(kind));
    match value {
        Json::Int(number) if wants("string") => return Json::Str(number.to_string()),
        Json::Float(number) if wants("string") => return Json::Str(format_number(&Number::Float(*number))),
        Json::Str(text) if wants("number") || wants("integer") => {
            let cleaned = py_strip(text).replace(',', "");
            let number = match python_float(&cleaned) {
                Some(number) => number,
                None => return value.clone(),
            };
            if wants("integer") && number.is_finite() && number.fract() == 0.0 {
                return Json::Int(BigInt::from_f64(number));
            }
            return if wants("number") { Json::Float(number) } else { value.clone() };
        }
        Json::Str(text) if wants("boolean") => {
            let lowered = py_strip(text).to_lowercase();
            if lowered == "true" || lowered == "false" {
                return Json::Bool(lowered == "true");
            }
        }
        _ => {}
    }
    value.clone()
}

fn usage(name: &str, problem: &str, properties: &[(String, Json)], required: &[String]) -> String {
    let shown = properties
        .iter()
        .map(|(key, _)| format!("\"{key}\"{}", if required.contains(key) { "" } else { " (optional)" }))
        .collect::<Vec<_>>()
        .join(", ");
    let shown = if shown.is_empty() { "none".to_string() } else { shown };
    format!("{problem}; {name} takes the arguments {shown}")
}

pub fn argument(arguments: &[(String, Json)], key: &str) -> Json {
    if let Some(value) = lookup(arguments, key) {
        return value.clone();
    }
    if arguments.len() == 1 {
        return arguments[0].1.clone();
    }
    Json::str("")
}

pub fn final_answer_text(call: &ToolCall) -> String {
    let value = lookup(&call.arguments, "answer")
        .or_else(|| lookup(&call.arguments, "text"))
        .cloned()
        .unwrap_or_else(|| Json::str(""));
    match value {
        Json::Str(text) => text,
        other => dumps(&other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::seconds_at;

    const CALCULATOR_LINE: &str = r#"{"type": "function", "function": {"name": "calculator", "description": "Evaluates an arithmetic expression and returns the numeric result. Supports + - * / // % ** and parentheses, the constants pi and e, and the functions sqrt, log, log10, exp, sin, cos, tan, abs, round, floor and ceil. Days between two dates: days_between(2026-12-03, 2026-12-25) or 2026-12-25 - 2026-12-03.", "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "The expression to evaluate, for example \"(12.5 * 4) / 3\"."}}, "required": ["expression"]}}}"#;

    fn s(text: &str) -> Json {
        Json::str(text)
    }

    fn map(entries: &[(&str, Json)]) -> JsonMap {
        entries.iter().map(|(key, value)| (key.to_string(), value.clone())).collect()
    }

    fn strings(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn result_of(expression: &str) -> Json {
        match loads(&calculator(expression)).expect("calculator output is JSON") {
            Json::Object(fields) => Json::Object(fields.into_iter().filter(|(key, _)| key != "steps").collect()),
            other => other,
        }
    }

    fn ok(value: &str) -> Json {
        Json::object(vec![("result", s(value))])
    }

    fn error_of(expression: &str) -> String {
        match result_of(expression) {
            Json::Object(entries) if entries.len() == 1 && entries[0].0 == "error" => {
                entries[0].1.as_str().unwrap_or_default().to_string()
            }
            other => panic!("{expression} gave {other:?}"),
        }
    }

    fn calls(text: &str) -> Vec<ToolCall> {
        parse_tool_calls(text, false)
    }

    fn quiet() -> ToolConfig {
        ToolConfig { clock: false, ..ToolConfig::default() }
    }

    fn box_of(config: &ToolConfig, client: &[Json]) -> Toolbox {
        config.toolbox(None, client, "").expect("toolbox")
    }

    fn executed(toolbox: &Toolbox, call: &ToolCall) -> Json {
        loads(&toolbox.execute(call).expect("execute")).expect("JSON result")
    }

    fn now() -> Now {
        Now { seconds: seconds_at(2026, 12, 2, 13, 5), offset: 60 }
    }

    fn fixed_clock() -> Clock {
        Arc::new(now)
    }

    fn weather() -> Json {
        loads(
            r#"{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}, "days": {"type": "integer"}}, "required": ["city"]}}}"#,
        )
        .expect("weather definition")
    }

    #[test]
    fn the_calculator_definition_matches_the_training_line() {
        assert_eq!(tool_line(&calculator_definition()), CALCULATOR_LINE);
        assert!(dumps(&calculator_definition()).contains("days_between(2026-12-03, 2026-12-25)"));
    }

    #[test]
    fn the_calculator_evaluates_arithmetic() {
        let cases = [
            ("2 + 3 * 4", "14"),
            ("7 / 2", "3.5"),
            ("8 / 2", "4"),
            ("2^10", "1024"),
            ("3 \u{d7} 4 \u{f7} 2", "6"),
            ("1,234,567 + 1", "1234568"),
            ("-(3 - 5) ** 2", "-4"),
            ("17 // 5 + 17 % 5", "5"),
            ("sqrt(16)", "4"),
            ("10 / 3", "3.333333333"),
            ("pi", "3.141592654"),
            ("log(100, 10)", "2"),
            ("log10(1000) + floor(2.7) + ceil(2.1) + abs(-1)", "9"),
            ("round(2.567, 2)", "2.57"),
            ("1e20", "1e+20"),
            ("2 ** 100", "1267650600228229401496703205376"),
            ("cos(0) + sin(0) + exp(0)", "2"),
        ];
        for (expression, expected) in cases {
            assert_eq!(result_of(expression), ok(expected), "{expression}");
        }
    }

    #[test]
    fn the_calculator_refuses_unsafe_or_unbounded_input() {
        let long = format!("{}1", "1 + ".repeat(200));
        let cases = [
            "__import__('os').system('echo hi')",
            "(1).__class__",
            "().__class__.__bases__[0].__subclasses__()",
            "open('x')",
            "eval('1')",
            "x + 1",
            "'a' * 3",
            "True + 1",
            "[1, 2]",
            "lambda: 1",
            "9 ** 9 ** 9",
            "10 ** 100000",
            "2 ** 5000",
            "(10 ** 900) * (10 ** 900)",
            "1e308 * 10",
            "1 / 0",
            "5 % 0",
            "sqrt(-1)",
            "(-8) ** 0.5",
            "sqrt(x=4)",
            "1 +",
            "",
            long.as_str(),
        ];
        for expression in cases {
            assert!(!error_of(expression).is_empty(), "{expression}");
        }
    }

    #[test]
    fn numbers_are_formatted_like_the_training_results() {
        assert_eq!(format_number(&Number::Int(BigInt::from_i64(7))), "7");
        assert_eq!(format_number(&Number::Float(4.0)), "4");
        assert_eq!(format_number(&Number::Float(1e15)), "1e+15");
        assert_eq!(format_number(&Number::Float(0.1 + 0.2)), "0.3");
        assert_eq!(format_number(&Number::Float(-2.5)), "-2.5");
        assert_eq!(calculator("2 + 2"), r#"{"result": "4"}"#);
        assert_eq!(calculator("1 / 0"), r#"{"error": "division by zero"}"#);
        assert_eq!(calculator("(17 * 23 + 4) / 5"), r#"{"result": "79", "steps": ["17 * 23 = 391", "391 + 4 = 395", "395 / 5 = 79"]}"#);
        assert_eq!(calculator("sqrt(144) + 5^3"), r#"{"result": "137", "steps": ["sqrt(144) = 12", "5 ** 3 = 125", "12 + 125 = 137"]}"#);
    }

    #[test]
    fn tool_calls_parse_with_whitespace_and_several_blocks() {
        let text = concat!(
            "I will compute both.\n<tool_call>\n",
            "{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1+1\"}}\n</tool_call>\n",
            r#"<tool_call>  {"name":"web_search","arguments":"{\"query\": \"Ivonar\"}"}  </tool_call>"#,
            "<TOOL_CALL>\n```json\n{'name': 'visit_webpage', 'arguments': {'url': 'https://example.org'}}\n```\n</tool_call>"
        );
        let found = calls(text);
        assert_eq!(found.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(), ["calculator", "web_search", "visit_webpage"]);
        assert_eq!(found[0].arguments, map(&[("expression", s("1+1"))]));
        assert_eq!(found[1].arguments, map(&[("query", s("Ivonar"))]));
        assert_eq!(found[2].arguments, map(&[("url", s("https://example.org"))]));
        assert!(found.iter().all(|call| call.error.is_none()));
        assert!(found[0].id != found[1].id && found[1].id != found[2].id && found[0].id != found[2].id);
        assert!(found.iter().all(|call| call.id.len() == 29 && call.id.starts_with("call_")));
    }

    #[test]
    fn unreadable_tool_calls_carry_an_error() {
        let found = calls(concat!(
            "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": </tool_call>",
            "<tool_call>{\"arguments\": {}}</tool_call>",
            "<tool_call>{\"name\": \"calculator\", \"arguments\": [1, 2]}</tool_call>",
            "<tool_call>not json at all</tool_call>"
        ));
        assert_eq!(found.len(), 4);
        assert!(found.iter().all(|call| call.error.as_deref().is_some_and(|error| !error.is_empty())));
        assert!(calls("no call here").is_empty());
        assert!(calls("<tool_call>{\"name\": \"calculator\"").is_empty());
        assert!(has_open_call("text <tool_call>{\"name\""));
        assert!(!has_open_call("text <tool_call>{}</tool_call>"));
    }

    #[test]
    fn calls_render_in_the_training_layout() {
        assert_eq!(
            tool_call_text("calculator", &s(r#"{"expression": "2+2"}"#)),
            "<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2+2\"}}\n</tool_call>"
        );
        let mut call = ToolCall::new("calculator", map(&[("expression", s("2+2"))]));
        call.id = "call_1".to_string();
        assert_eq!(
            call.as_openai(),
            Json::object(vec![
                ("id", s("call_1")),
                ("type", s("function")),
                ("function", Json::object(vec![("name", s("calculator")), ("arguments", s(r#"{"expression": "2+2"}"#))])),
            ])
        );
    }

    #[test]
    fn visible_text_holds_back_tool_calls_across_deltas() {
        let mut visible = VisibleText::new();
        let raw: Vec<char> = "Let me check. <tool_call>\n{\"name\": \"calculator\"}\n</tool_call> done".chars().collect();
        let mut shown = String::new();
        for chunk in raw.chunks(3) {
            shown.push_str(&visible.feed(&chunk.iter().collect::<String>()));
        }
        shown.push_str(&visible.next_round());
        assert_eq!(shown, "Let me check.  done");
        shown.push_str(&visible.feed("It is 4."));
        shown.push_str(&visible.next_round());
        assert_eq!(visible.shown, "Let me check.  done\n\nIt is 4.");
        let mut tail = VisibleText::new();
        assert_eq!(tail.feed("a <tool_"), "a ");
        assert_eq!(tail.next_round(), "<tool_");
    }

    #[test]
    fn toolboxes_declare_and_route_tools() {
        let config = quiet();
        let toolbox = box_of(&config, &[]);
        assert_eq!(toolbox.lines(), vec![CALCULATOR_LINE.to_string()]);
        assert_eq!(executed(&toolbox, &ToolCall::new("calculator", map(&[("expression", s("6*7"))]))), ok("42"));
        let missing = executed(&toolbox, &ToolCall::new("missing", Vec::new()));
        assert!(missing.get("error").and_then(Json::as_str).unwrap_or_default().contains("unknown tool"));
        let error = config.toolbox(Some(&strings(&["web_search"])), &[], "").err().unwrap_or_default();
        assert!(error.contains("unknown built-in tool"));
        let error = config.toolbox(Some(&strings(&["get_current_datetime"])), &[], "").err().unwrap_or_default();
        assert!(error.contains("turned off"));
        let full = box_of(&ToolConfig::default(), &[]);
        assert!(full.is_final("final_answer"));
        assert_eq!(full.handlers.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>(), strings(&["calculator", "get_current_datetime"]));
        let client_tool = loads(r#"{"type": "function", "function": {"name": "calculator", "description": "Client math", "parameters": {"type": "object"}}}"#).unwrap();
        let mixed = box_of(&quiet(), &[client_tool]);
        assert_eq!(mixed.definitions.iter().map(|d| definition_name(d).unwrap()).collect::<Vec<_>>(), strings(&["calculator"]));
        assert!(mixed.is_client("calculator") && mixed.handler("calculator").is_none());
        assert!(!box_of(&ToolConfig { calculator: false, clock: false, ..ToolConfig::default() }, &[]).active());
        assert_eq!(ToolConfig::new(true, -1, true).err().unwrap_or_default(), "tool limits must be positive");
    }

    #[test]
    fn an_undeclared_days_between_call_goes_to_the_calculator() {
        let blocks = [
            r#"{"name": "days_between", "arguments": {"start": "2026-12-03", "end": "2026-12-25"}}"#,
            r#"{"name": "days_between", "arguments": {"date1": "2026-12-03", "date2": "2026-12-25"}}"#,
            r#"{"name": "days_between", "arguments": ["2026-12-03", "2026-12-25"]}"#,
            r#"{"name": "days_between", "arguments": {"dates": ["2026-12-03", "2026-12-25"]}}"#,
            r#"{"name": "days_between", "arguments": "2026-12-03, 2026-12-25"}"#,
            r#"{"name": "Days-Between", "arguments": {"a": "'2026-12-03'", "b": "2026-12-25"}}"#,
        ];
        let toolbox = box_of(&quiet(), &[]);
        for block in blocks {
            let found = calls(&format!("<tool_call>\n{block}\n</tool_call>"));
            assert_eq!(found.len(), 1);
            let prepared = toolbox.prepare(&found[0]).unwrap();
            assert_eq!(prepared.error, None, "{block}");
            assert_eq!(prepared.name, "calculator");
            assert_eq!(prepared.arguments, map(&[("expression", s("days_between(2026-12-03, 2026-12-25)"))]));
            assert_eq!(prepared.id, found[0].id);
            assert_eq!(executed(&toolbox, &found[0]), ok("22"));
        }
        let times = ToolCall::new("days_between", map(&[("expression", s("17:15 - 08:30"))]));
        assert_eq!(executed(&toolbox, &times), ok("525 minutes (8 hours 45 minutes)"));
    }

    #[test]
    fn days_between_stays_unknown_without_the_calculator_or_two_dates() {
        let call = ToolCall::new("days_between", map(&[("start", s("2026-12-03")), ("end", s("2026-12-25"))]));
        let client_calculator = loads(r#"{"type": "function", "function": {"name": "calculator", "parameters": {"type": "object"}}}"#).unwrap();
        for toolbox in [
            box_of(&ToolConfig { calculator: false, ..ToolConfig::default() }, &[]),
            box_of(&quiet(), &[client_calculator]),
        ] {
            assert!(toolbox.prepare(&call).unwrap().error.unwrap_or_default().starts_with("unknown tool \"days_between\""));
        }
        let toolbox = box_of(&quiet(), &[]);
        for arguments in [
            map(&[("start", s("2026-12-03"))]),
            map(&[("start", s("today")), ("end", s("2026-12-25"))]),
            map(&[("a", s("2026-12-03")), ("b", s("2026-12-04")), ("c", s("2026-12-05"))]),
        ] {
            let prepared = toolbox.prepare(&ToolCall::new("days_between", arguments)).unwrap();
            assert!(prepared.error.unwrap_or_default().starts_with("unknown tool \"days_between\""));
        }
        let client = loads(r#"{"type": "function", "function": {"name": "days_between", "parameters": {"type": "object"}}}"#).unwrap();
        let declared = box_of(&quiet(), &[client]).prepare(&call).unwrap();
        assert!(declared.name == "days_between" && declared.error.is_none());
    }

    #[test]
    fn a_declared_days_between_keeps_list_arguments_an_error() {
        let client = loads(r#"{"type": "function", "function": {"name": "days_between", "parameters": {"type": "object", "properties": {"dates": {"type": "array", "items": {"type": "string"}}}, "required": ["dates"]}}}"#).unwrap();
        for calculator_on in [true, false] {
            let config = ToolConfig { calculator: calculator_on, clock: false, ..ToolConfig::default() };
            let toolbox = box_of(&config, std::slice::from_ref(&client));
            let found = calls("<tool_call>\n{\"name\": \"days_between\", \"arguments\": [\"2026-12-03\", \"2026-12-25\"]}\n</tool_call>");
            assert!(found[0].raw_arguments.is_none());
            assert_eq!(found[0].argument_list, Some(vec![s("2026-12-03"), s("2026-12-25")]));
            let prepared = toolbox.prepare(&found[0]).unwrap();
            assert!(prepared.name == "days_between" && prepared.arguments.is_empty());
            assert_eq!(prepared.error.as_deref(), Some("\"arguments\" must be a JSON object"));
        }
    }

    #[test]
    fn named_dates_reach_days_between_in_start_end_order() {
        let cases = [
            [("end", "2026-12-25"), ("start", "2026-12-03")],
            [("to", "2026-12-25"), ("from", "2026-12-03")],
            [("end_date", "2026-12-25"), ("start_date", "2026-12-03")],
            [("endDate", "2026-12-25"), ("startDate", "2026-12-03")],
            [("date2", "2026-12-25"), ("date1", "2026-12-03")],
            [("until", "2026-12-25"), ("since", "2026-12-03")],
            [("to_date", "2026-12-25"), ("date", "2026-12-03")],
            [("date", "2026-12-25"), ("from_date", "2026-12-03")],
            [("start", "2026-12-03"), ("end", "2026-12-25")],
        ];
        let toolbox = box_of(&quiet(), &[]);
        for pairs in cases {
            let arguments = map(&[(pairs[0].0, s(pairs[0].1)), (pairs[1].0, s(pairs[1].1))]);
            let prepared = toolbox.prepare(&ToolCall::new("days_between", arguments.clone())).unwrap();
            assert_eq!(prepared.arguments, map(&[("expression", s("days_between(2026-12-03, 2026-12-25)"))]), "{pairs:?}");
            assert_eq!(executed(&toolbox, &ToolCall::new("days_between", arguments)), ok("22"));
        }
    }

    #[test]
    fn unnamed_dates_keep_the_order_they_were_given_in() {
        let toolbox = box_of(&quiet(), &[]);
        for arguments in [
            map(&[("b", s("2026-12-25")), ("a", s("2026-12-03"))]),
            map(&[("start", s("2026-12-25")), ("begin", s("2026-12-03"))]),
        ] {
            let prepared = toolbox.prepare(&ToolCall::new("days_between", arguments)).unwrap();
            assert_eq!(prepared.arguments, map(&[("expression", s("days_between(2026-12-25, 2026-12-03)"))]));
        }
    }

    #[test]
    fn lenient_parsing_reads_what_small_models_write() {
        let cases: Vec<(&str, &str, JsonMap)> = vec![
            ("<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"17.5%*2480\"}}\n</tool_call>", "calculator", map(&[("expression", s("17.5%*2480"))])),
            ("<tool_call>{'name': 'get_weather', 'arguments': {'city': 'Paris',}}</tool_call>", "get_weather", map(&[("city", s("Paris"))])),
            ("<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"metric\": True}}</tool_call>", "get_weather", map(&[("city", s("Paris")), ("metric", Json::Bool(true))])),
            ("<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"},}</tool_call>", "get_weather", map(&[("city", s("Paris"))])),
            ("<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}</tool_call>", "get_weather", map(&[("city", s("Paris"))])),
            (r#"<tool_call>{"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}</tool_call>"#, "get_weather", map(&[("city", s("Rome"))])),
            ("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}} I will wait.\n</tool_call>", "get_weather", map(&[("city", s("Rome"))])),
            (r#"<tool_call>{"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}</tool_call>"#, "get_weather", map(&[("city", s("Oslo"))])),
            (r#"<tool_call>{'name': 'search', 'arguments': {'query': 'it\'s "quoted"'}}</tool_call>"#, "search", map(&[("query", s("it's \"quoted\""))])),
        ];
        for (text, name, arguments) in cases {
            let found = calls(text);
            assert_eq!(found.len(), 1, "{text}");
            assert_eq!(found[0].error, None, "{text}");
            assert_eq!((found[0].name.as_str(), &found[0].arguments), (name, &arguments), "{text}");
        }
    }

    #[test]
    fn several_objects_in_one_block_and_lists_become_several_calls() {
        let found = calls("<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n{\"name\": \"b\", \"arguments\": {\"x\": 1}}\n</tool_call>");
        assert_eq!(found.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        let listed = calls("<tool_call>[{\"name\": \"a\", \"arguments\": {}}, {\"name\": \"b\", \"arguments\": {}}]</tool_call>");
        assert_eq!(listed.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
    }

    #[test]
    fn unclosed_calls_count_only_when_asked() {
        let text = "Sure.\n<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2+2\"}}\n";
        assert!(parse_tool_calls(text, false).is_empty());
        let found = parse_tool_calls(text, true);
        assert_eq!(found.iter().map(|call| (call.name.as_str(), call.error.clone())).collect::<Vec<_>>(), [("calculator", None)]);
        let broken = parse_tool_calls("<tool_call>{\"name\": \"calculator\", \"argum", true);
        assert!(broken[0].error.is_some());
    }

    #[test]
    fn ambiguous_bodies_are_refused_not_guessed() {
        for body in ["{\"name\": \"x\", \"arguments\": {\"a\": }}", "{\"name\": \"x\", \"arguments\": {\"a\": \"open", "name: x", "{\"name\": \"x\"]"] {
            let found = calls(&format!("<tool_call>{body}</tool_call>"));
            assert!(found[0].error.is_some(), "{body}");
        }
    }

    #[test]
    fn the_calculator_reads_what_the_model_writes() {
        let cases = [
            ("17.5%*2480", "434"),
            ("2480 * 17.5%", "434"),
            ("15% of 80", "12"),
            ("(5+5)% of 50", "5"),
            ("200 + 10%", "200.1"),
            ("17 % 5", "2"),
            ("3 x 4", "12"),
            ("$1,200 \u{d7} 3", "3600"),
            ("17,5 * (3 + 4)", "122.5"),
            ("1.250,50 * 2", "2501"),
            ("1.250.000 / 2", "625000"),
            ("19 % von 2.480,00", "471.2"),
            ("max(17,5)", "17"),
            ("\u{2212}5 + 2", "-3"),
            ("10 \u{2013} 4", "6"),
            ("2(3+4)", "14"),
            ("2pi", "6.283185307"),
            ("x = 5*3", "15"),
            ("12*7=", "84"),
            ("\u{221a}16 + 5\u{b2}", "29"),
            ("[2 + 3] * 4", "20"),
            ("max(3, 9, 4) - min(2, 8)", "7"),
            ("factorial(5)", "120"),
            ("1,234,567 + 1", "1234568"),
            ("log(100, 10)", "2"),
        ];
        for (expression, expected) in cases {
            assert_eq!(result_of(expression), ok(expected), "{expression}");
        }
    }

    #[test]
    fn the_calculator_stays_safe_after_normalisation() {
        for expression in ["__import__(\"os\")", "(1).__class__", "9 ** 9 ** 9", "factorial(10000)", "open('x')", "a.b", "1 +", "lambda: 1", "2 ** 5000"] {
            assert!(!error_of(expression).is_empty(), "{expression}");
        }
    }

    #[test]
    fn percent_normalisation_keeps_precedence() {
        assert_eq!(normalize_expression("5%**2").unwrap(), "(5/100) ** 2");
        assert_eq!(normalize_expression("(1+2)%").unwrap(), "( ( 1 + 2 ) /100 )");
    }

    #[test]
    fn prepare_repairs_what_can_be_read_and_explains_the_rest() {
        let toolbox = box_of(&ToolConfig::default(), &[weather()]);
        let prepared = |name: &str, arguments: JsonMap| toolbox.prepare(&ToolCall::new(name, arguments)).unwrap();
        assert_eq!(prepared("Get_Weather", map(&[("city", s("Paris"))])).name, "get_weather");
        assert_eq!(prepared("functions.get_weather", map(&[("city", s("Paris"))])).name, "get_weather");
        assert_eq!(prepared("get_weather", map(&[("city", s("Paris")), ("days", s("3"))])).arguments, map(&[("city", s("Paris")), ("days", Json::int(3))]));
        assert_eq!(prepared("calculator", map(&[("expr", s("2+2"))])).arguments, map(&[("expression", s("2+2"))]));
        assert_eq!(prepared("calculator", map(&[("expression", Json::int(12))])).arguments, map(&[("expression", s("12"))]));
        let text_arguments = calls("<tool_call>{\"name\": \"calculator\", \"arguments\": \"17.5%*2480\"}</tool_call>").remove(0);
        assert!(text_arguments.error.is_some() && text_arguments.raw_arguments.as_deref() == Some("17.5%*2480"));
        let repaired = toolbox.prepare(&text_arguments).unwrap();
        assert!(repaired.error.is_none() && repaired.arguments == map(&[("expression", s("17.5%*2480"))]));
        assert_eq!(
            prepared("get_time", Vec::new()).error.as_deref(),
            Some("unknown tool \"get_time\"; the available tools are: calculator, get_current_datetime, get_weather")
        );
        let missing = prepared("get_weather", map(&[("unit", s("celsius"))])).error.unwrap_or_default();
        assert!(missing.starts_with("missing the required argument \"city\"") && missing.contains("\"unit\" (optional)"));
        assert_eq!(
            prepared("get_weather", map(&[("city", s("Rome")), ("unit", s("kelvin"))])).error.as_deref(),
            Some("\"unit\" must be one of \"celsius\", \"fahrenheit\"")
        );
        assert_eq!(executed(&toolbox, &ToolCall::new("calculator", map(&[("input", s("6*7"))]))), ok("42"));
        let unknown = executed(&toolbox, &ToolCall::new("rm", Vec::new()));
        assert!(unknown.get("error").and_then(Json::as_str).unwrap_or_default().contains("unknown tool"));
    }

    #[test]
    fn the_datetime_tool_is_on_by_default_and_answers_in_local_time() {
        let config = ToolConfig::default().with_clock(fixed_clock());
        assert_eq!(config.enabled(), strings(&["calculator", "get_current_datetime"]));
        let toolbox = box_of(&config, &[]);
        let line = tool_line(&datetime_definition());
        assert!(toolbox.lines().contains(&line));
        assert_eq!(
            line,
            r#"{"type": "function", "function": {"name": "get_current_datetime", "description": "Returns the current date, the weekday and the current local time, for the user or for another place.", "parameters": {"type": "object", "properties": {"place": {"type": "string", "description": "A city or country, only when the user asks about one"}}, "required": []}}}"#
        );
        let result = toolbox.execute(&ToolCall::new(DATETIME_TOOL, Vec::new())).unwrap();
        assert_eq!(result, r#"{"date": "2026-12-02", "weekday": "Wednesday", "time": "14:05"}"#);
        assert_eq!(quiet().enabled(), strings(&["calculator"]));
    }

    #[test]
    fn the_datetime_tool_answers_for_other_places() {
        let toolbox = box_of(&ToolConfig::default().with_clock(fixed_clock()), &[]);
        let ask = |key: &str, place: &str| toolbox.execute(&ToolCall::new(DATETIME_TOOL, map(&[(key, s(place))]))).unwrap();
        assert_eq!(ask("place", "Tokyo"), r#"{"place": "Tokyo", "date": "2026-12-02", "weekday": "Wednesday", "time": "22:05", "compared with the user": "8 hours ahead"}"#);
        assert!(ask("place", "Mumbai").contains(r#""time": "18:35", "compared with the user": "4 hours 30 minutes ahead"}"#));
        assert!(ask("place", "Paris").contains(r#""time": "14:05", "compared with the user": "same time"}"#));
        assert_eq!(ask("city", "New York"), r#"{"place": "New York", "date": "2026-12-02", "weekday": "Wednesday", "time": "08:05", "compared with the user": "6 hours behind"}"#);
        assert_eq!(ask("place", "USA"), r#"{"place": "USA", "date": "2026-12-02", "weekday": "Wednesday", "times": {"New York": "08:05", "Chicago": "07:05", "Denver": "06:05", "Los Angeles": "05:05"}}"#);
        let unknown = ask("place", "Atlantis");
        assert!(is_failed_result(&unknown) && unknown.contains("\"time of the user\": \"14:05\""));
        assert_eq!(ask("place", " "), ask("place", ""));
        let midnight = Now { seconds: seconds_at(2026, 12, 31, 23, 30), offset: 60 };
        assert_eq!(current_datetime(midnight, ""), r#"{"date": "2027-01-01", "weekday": "Friday", "time": "00:30"}"#);
    }

    #[test]
    fn failed_results_are_recognised() {
        assert!(is_failed_result(r#"{"error": "x"}"#));
        assert!(!is_failed_result(r#"{"result": "2"}"#) && !is_failed_result("plain text"));
        assert!(!is_failed_result("{not json"));
    }

    #[test]
    fn the_datetime_result_leaves_out_calendar_trivia() {
        let text = current_datetime(now(), "");
        assert!(!["day_of_year", "days_left", "days_in_year", "iso_week"].iter().any(|word| text.contains(word)));
        assert_eq!(result_of("days_between(2026-12-03, 2026-12-25)"), ok("22"));
    }

    #[test]
    fn the_calculator_counts_days_between_iso_dates() {
        for expression in [
            "days_between(2026-12-03, 2026-12-25)",
            "days_between('2026-12-03','2026-12-25')",
            "days_between(\"2026-12-03\", \"2026-12-25\")",
            "2026-12-25 - 2026-12-03",
            "'2026-12-25' - '2026-12-03'",
        ] {
            assert_eq!(result_of(expression), ok("22"), "{expression}");
        }
    }

    #[test]
    fn the_calculator_subtracts_clock_times() {
        assert_eq!(result_of("17:10 - 14:35"), ok("155 minutes (2 hours 35 minutes)"));
        assert_eq!(result_of("06:30 - 23:00"), ok("450 minutes (7 hours 30 minutes)"));
        assert_eq!(result_of("4:15 PM - 7:30 AM"), ok("525 minutes (8 hours 45 minutes)"));
        assert_eq!(result_of("time_between(13:05, 13:50)"), ok("45 minutes"));
        assert!(is_failed_result(&calculator("17:10 - 14:35 * 2")) && is_failed_result(&calculator("17:10")));
    }

    #[test]
    fn date_differences_cross_years_and_reject_impossible_dates() {
        assert_eq!(result_of("days_between(2026-12-25, 2026-12-03)"), ok("-22"));
        assert_eq!(result_of("days_between(2028-02-28, 2028-03-01)"), ok("2"));
        assert_eq!(result_of("2027-01-01 - 2026-01-01"), ok("365"));
        assert_eq!(result_of("(2026-12-25 - 2026-12-03) / 7"), ok("3.142857143"));
        assert!(error_of("2026-02-30 - 2026-01-01").contains("not a valid date"));
        assert!(error_of("days_between(2026-12-03)").contains("days_between takes exactly two dates"));
        assert!(error_of("days_between(1, 2, 3)").contains("days_between takes exactly two dates"));
    }

    #[test]
    fn dates_without_leading_zeros_and_in_written_forms_still_count_days() {
        for expression in [
            "days_between(2026-12-3, 2026-12-25)",
            "2026-12-25 - 2026-12-3",
            "2026-12-25 - 2026-12-03 =",
            "days = 2026-12-25 - 2026-12-03",
            "max(0, 2026-12-25 - 2026-12-03)",
        ] {
            assert_eq!(result_of(expression), ok("22"), "{expression}");
        }
    }

    #[test]
    fn a_date_outside_a_difference_is_an_error_not_a_day_number() {
        for expression in ["2026-12-3", "2026-12-25 + 1", "2026-12-25 - 2026-12-03 / 7", "1 - 2026-12-25 - 2026-12-03", "2000-10-20"] {
            assert!(error_of(expression).contains(DATE_USAGE), "{expression}");
        }
    }

    #[test]
    fn arithmetic_that_only_looks_like_a_date_stays_arithmetic() {
        assert_eq!(result_of("1000-20-30"), ok("950"));
        assert_eq!(result_of("1234-56-78"), ok("1100"));
        assert!(error_of("days_between(2026-13-01, 2026-12-25)").contains("not a valid date"));
    }

    #[test]
    fn calculator_outputs_match_python_byte_for_byte() {
        let deep = |open: &str, depth: usize| format!("{}1{}", open.repeat(depth), ")".repeat(depth));
        let cases: Vec<(String, &str)> = vec![
            (deep("(", 200), r#"{"result": "1"}"#),
            (deep("(", 201), r#"{"error": "the expression is not valid arithmetic"}"#),
            (deep("-(", 166), r#"{"error": "the expression is nested too deeply"}"#),
            (format!("{}1", "-".repeat(60)), r#"{"error": "the expression is nested too deeply"}"#),
            (format!("{}1", "-".repeat(59)), r#"{"result": "-1"}"#),
            ("sqrt(1, 2)".into(), r#"{"error": "math.sqrt() takes exactly one argument (2 given)"}"#),
            ("pow(2)".into(), r#"{"error": "<lambda>() missing 1 required positional argument: 'exponent'"}"#),
            ("min(5)".into(), r#"{"error": "'int' object is not iterable"}"#),
            ("factorial(5.5)".into(), r#"{"error": "factorial takes a whole number from 0 to 500"}"#),
            ("round(2.675, 2)".into(), r#"{"result": "2.67"}"#),
            ("round(25, -1)".into(), r#"{"result": "20"}"#),
            ("round(-2.5)".into(), r#"{"result": "-2"}"#),
            ("round(1.5, 1.0)".into(), r#"{"error": "round takes a whole number of digits"}"#),
            ("(x for x in y)".into(), r#"{"error": "unsupported syntax: GeneratorExp"}"#),
            ("1 if 2 else 3".into(), r#"{"error": "the expression is not valid arithmetic"}"#),
            ("not 1".into(), r#"{"error": "unsupported syntax: UnaryOp"}"#),
            ("await x".into(), r#"{"error": "unsupported syntax: Await"}"#),
            ("(yield)".into(), r#"{"error": "unsupported syntax: Yield"}"#),
            ("1, 2".into(), r#"{"error": "unsupported syntax: Tuple"}"#),
            ("True + 1".into(), r#"{"error": "only numbers are allowed"}"#),
            ("pi(2)".into(), r#"{"result": "6.283185307"}"#),
            ("sqrt()".into(), r#"{"error": "sqrt takes one or two plain arguments"}"#),
            ("max(*x)".into(), r#"{"error": "unsupported syntax: Starred"}"#),
            ("sqrt(**x)".into(), r#"{"error": "sqrt takes one or two plain arguments"}"#),
            ("0123".into(), r#"{"error": "the expression is not valid arithmetic"}"#),
            ("\u{e9}".into(), "{\"error\": \"the expression is not valid arithmetic: unexpected character '\u{e9}'\"}"),
            ("\u{200b}1".into(), r#"{"error": "the expression is not valid arithmetic: unexpected character '\\u200b'"}"#),
            ("'".into(), r#"{"error": "the expression is not valid arithmetic: unexpected character \"'\""}"#),
            ("(2 ** 1024) / 3".into(), r#"{"result": "5.99231045e+307"}"#),
            ("2 ** 4000".into(), r#"{"error": "the result is too large"}"#),
            ("3 ** 2524".into(), r#"{"error": "the result is too large"}"#),
            ("(-8) ** (1/3)".into(), r#"{"error": "the result is not a real number"}"#),
            ("(-1e300) ** 1.5".into(), r#"{"error": "the result is too large"}"#),
            ("1e16".into(), r#"{"result": "1e+16"}"#),
            ("1e15 + 0.3".into(), r#"{"result": "1e+15"}"#),
            ("2 ** 0.5".into(), r#"{"result": "1.414213562"}"#),
            ("hypot(0.1, 0.2)".into(), r#"{"result": "0.2236067977"}"#),
            ("log(10**400)".into(), r#"{"result": "921.0340372"}"#),
            ("log(8, 1)".into(), r#"{"error": "division by zero"}"#),
            ("exp(1000)".into(), r#"{"error": "the result is too large"}"#),
            ("asin(2)".into(), r#"{"error": "math domain error"}"#),
            ("7.5 % -2".into(), r#"{"result": "-1.925"}"#),
            ("-7 // 2".into(), r#"{"result": "-4"}"#),
            ("1 / 3".into(), r#"{"result": "0.3333333333"}"#),
            ("5 %of20".into(), r#"{"error": "unknown name: of20"}"#),
            ("\u{221a} 16.5".into(), r#"{"result": "4.062019202"}"#),
            ("12*7 = ?".into(), r#"{"result": "84"}"#),
            ("x == 5".into(), r#"{"error": "the expression is not valid arithmetic: unexpected character '='"}"#),
            ("\u{662}\u{660}\u{662}\u{666}-\u{661}\u{662}-\u{662}\u{665} - \u{662}\u{660}\u{662}\u{666}-\u{661}\u{662}-\u{660}\u{663}".into(), r#"{"result": "22"}"#),
            ("0000-01-01 - 0001-01-01".into(), r#"{"error": "the expression is not valid arithmetic: 0000-01-01 is not a valid date"}"#),
        ];
        for (expression, expected) in cases {
            assert_eq!(dumps(&result_of(&expression)), expected, "{expression}");
        }
        assert_eq!(calculator_value(&Json::Float(12.5)), r#"{"result": "12.5"}"#);
        let listed = Json::Array(vec![Json::int(1), s("2+2")]);
        assert_eq!(calculator_value(&listed), r#"{"error": "the expression is not valid arithmetic: unexpected character \"'\""}"#);
    }

    #[test]
    fn json_follows_the_python_decoder_and_encoder() {
        assert_eq!(dumps(&loads(r#"{"a": 1, "a": 2, "b": 3}"#).unwrap()), r#"{"a": 2, "b": 3}"#);
        assert_eq!(
            dumps(&loads("[1, 2.0, -0, -0.0, 1e400, NaN, 1e16, 1e-05, 123456789012345678901234567890]").unwrap()),
            "[1, 2.0, 0, -0.0, Infinity, NaN, 1e+16, 1e-05, 123456789012345678901234567890]"
        );
        assert_eq!(dumps(&loads(r#""😀é\n\u0001""#).unwrap()), "\"\u{1f600}\u{e9}\\n\\u0001\"");
        assert!(loads("{\"x\": \"\u{1}\"}").is_none() && loads("[1,]").is_none() && loads("01").is_none());
        assert_eq!(py_repr(&loads(r#"{"k": ["it's", 1.5, null, true]}"#).unwrap()), r#"{'k': ["it's", 1.5, None, True]}"#);
        let nested = |depth: usize| format!("<tool_call>{{\"name\": \"a\", \"arguments\": {{\"x\": {}{}}}}}</tool_call>", "[".repeat(depth), "]".repeat(depth));
        assert_eq!(calls(&nested(998))[0].error, None);
        assert!(calls(&nested(999))[0].error.is_some());
    }
}
