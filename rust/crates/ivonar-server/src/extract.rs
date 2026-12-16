use lopdf::content::Content;
use lopdf::{Dictionary, Document, Encoding, LoadOptions, Object};
use std::collections::HashMap;
use std::io::Read;
use std::rc::Rc;
use std::time::{Duration, Instant};

pub const MAX_BYTES: usize = 20 * 1024 * 1024;
pub const MAX_CHARS: usize = 1_000_000;
const MAX_NAME_CHARS: usize = 120;
const MAX_UNPACKED: usize = 32 * 1024 * 1024;
const MAX_OPERATIONS: usize = 20_000_000;
const MAX_FORM_DEPTH: usize = 8;
const TIME_BUDGET: Duration = Duration::from_secs(20);

#[derive(Debug, PartialEq)]
pub struct Extracted {
    pub name: String,
    pub text: String,
    pub chars: usize,
    pub truncated: bool,
}

#[derive(Debug, PartialEq)]
pub struct Failure {
    pub status: u16,
    pub message: String,
}

fn failure(status: u16, message: &str) -> Failure {
    Failure { status, message: message.to_string() }
}

pub fn file_name(header: &str) -> String {
    let raw = header.as_bytes();
    let mut bytes = Vec::with_capacity(raw.len());
    let mut at = 0;
    while at < raw.len() {
        let hex = raw.get(at + 1..at + 3).and_then(|pair| std::str::from_utf8(pair).ok()).and_then(|pair| u8::from_str_radix(pair, 16).ok());
        match (raw[at], hex) {
            (b'%', Some(value)) => {
                bytes.push(value);
                at += 3;
            }
            (other, _) => {
                bytes.push(other);
                at += 1;
            }
        }
    }
    let decoded = String::from_utf8_lossy(&bytes);
    let base = decoded.rsplit(['/', '\\']).next().unwrap_or("");
    let clean: String = base.chars().filter(|c| !c.is_control()).collect();
    let name: String = clean.trim().chars().take(MAX_NAME_CHARS).collect();
    if name.is_empty() {
        "file".into()
    } else {
        name
    }
}

pub fn extract(name: &str, bytes: &[u8]) -> Result<Extracted, Failure> {
    if bytes.len() > MAX_BYTES {
        return Err(failure(413, "The file is larger than 20 MB."));
    }
    if bytes.is_empty() {
        return Err(failure(422, "The file is empty."));
    }
    let lower = name.to_lowercase();
    let (text, cut) = if lower.ends_with(".pdf") || bytes.starts_with(b"%PDF-") {
        pdf_text(bytes)?
    } else if lower.ends_with(".docx") {
        (docx_text(bytes)?, false)
    } else {
        (plain_text(bytes)?, false)
    };
    let (text, shortened) = tidy(&text);
    if text.is_empty() {
        return Err(failure(422, "The file contains no text."));
    }
    let chars = text.chars().count();
    Ok(Extracted { name: name.to_string(), text, chars, truncated: cut || shortened })
}

fn tidy(raw: &str) -> (String, bool) {
    let mut out = String::with_capacity(raw.len().min(MAX_CHARS * 2));
    let mut chars = 0;
    let mut blank = 0;
    let mut shortened = false;
    for line in raw.lines() {
        let line: String = line.chars().filter(|c| *c == '\t' || !c.is_control()).collect();
        let line = line.trim_end();
        if line.trim_start().is_empty() {
            blank += 1;
            continue;
        }
        let gap = if out.is_empty() { 0 } else { 1 + blank.min(1) };
        blank = 0;
        let length = line.chars().count();
        if chars + gap + length > MAX_CHARS {
            let room = MAX_CHARS.saturating_sub(chars + gap);
            if room > 0 {
                out.extend(std::iter::repeat_n('\n', gap));
                out.extend(line.chars().take(room));
            }
            shortened = true;
            break;
        }
        out.extend(std::iter::repeat_n('\n', gap));
        out.push_str(line);
        chars += gap + length;
    }
    (out, shortened)
}

fn plain_text(bytes: &[u8]) -> Result<String, Failure> {
    let wide = |order: fn([u8; 2]) -> u16| {
        let units: Vec<u16> = bytes[2..].chunks_exact(2).map(|pair| order([pair[0], pair[1]])).collect();
        String::from_utf16_lossy(&units)
    };
    if bytes.starts_with(&[0xFF, 0xFE]) {
        return Ok(wide(u16::from_le_bytes));
    }
    if bytes.starts_with(&[0xFE, 0xFF]) {
        return Ok(wide(u16::from_be_bytes));
    }
    if bytes.iter().take(8192).any(|b| *b == 0) {
        return Err(failure(415, "This file type is not supported. Attach a PDF, a DOCX or a text file."));
    }
    Ok(String::from_utf8_lossy(bytes).trim_start_matches('\u{feff}').to_string())
}

fn docx_text(bytes: &[u8]) -> Result<String, Failure> {
    let broken = || failure(422, "The DOCX file could not be read.");
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|_| broken())?;
    let entry = archive.by_name("word/document.xml").map_err(|_| broken())?;
    let mut xml = Vec::new();
    entry.take(MAX_UNPACKED as u64).read_to_end(&mut xml).map_err(|_| broken())?;
    Ok(document_xml_text(&String::from_utf8_lossy(&xml)))
}

fn document_xml_text(xml: &str) -> String {
    let mut out = String::new();
    let mut rest = xml;
    let mut in_text = false;
    let mut fallback = 0usize;
    while let Some(open) = rest.find('<') {
        if in_text && fallback == 0 {
            push_unescaped(&mut out, &rest[..open]);
        }
        let Some(close) = rest[open..].find('>') else {
            return out;
        };
        let tag = &rest[open + 1..open + close];
        rest = &rest[open + close + 1..];
        let closing = tag.starts_with('/');
        let empty = tag.ends_with('/');
        let name = tag.trim_start_matches('/').split([' ', '/', '\t', '\r', '\n']).next().unwrap_or("");
        if name == "mc:Fallback" && !empty {
            fallback = if closing { fallback.saturating_sub(1) } else { fallback + 1 };
            continue;
        }
        if fallback > 0 {
            continue;
        }
        match (name, closing) {
            ("w:t", _) => in_text = !closing && !empty,
            ("w:tab", false) => out.push('\t'),
            ("w:br", false) | ("w:cr", false) | ("w:p", true) => out.push('\n'),
            ("w:p", false) if empty => out.push('\n'),
            ("w:noBreakHyphen", false) => out.push('-'),
            ("w:tc", true) => {
                out.truncate(out.trim_end_matches('\n').len());
                out.push('\t');
            }
            ("w:tr", true) => {
                out.truncate(out.trim_end_matches(['\t', '\n']).len());
                out.push('\n');
            }
            _ => {}
        }
    }
    out
}

fn push_unescaped(out: &mut String, text: &str) {
    let mut rest = text;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let entity = rest.find(';').filter(|end| *end <= 10).map(|end| &rest[1..end]);
        let decoded = entity.and_then(|entity| match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => {
                let digits = entity.strip_prefix('#')?;
                let code = match digits.strip_prefix(['x', 'X']) {
                    Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                    None => digits.parse().ok()?,
                };
                char::from_u32(code)
            }
        });
        match (decoded, entity) {
            (Some(c), Some(entity)) => {
                out.push(c);
                rest = &rest[entity.len() + 2..];
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
}

type Matrix = [f32; 6];
const IDENTITY: Matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    ]
}

fn number(operands: &[Object], index: usize) -> f32 {
    operands.get(index).and_then(|value| value.as_float().ok()).filter(|value| value.is_finite()).unwrap_or(0.0)
}

fn matrix(operands: &[Object]) -> Matrix {
    std::array::from_fn(|index| number(operands, index))
}

struct Font<'a> {
    encoding: Option<Encoding<'a>>,
    widths: HashMap<u32, f32>,
    default_width: f32,
    wide: bool,
}

#[derive(Clone)]
struct Scope<'a> {
    fonts: HashMap<Vec<u8>, &'a Dictionary>,
    forms: HashMap<Vec<u8>, &'a Object>,
}

#[derive(Clone)]
struct TextState<'a> {
    font: Option<Rc<Font<'a>>>,
    size: f32,
    char_space: f32,
    word_space: f32,
    stretch: f32,
    leading: f32,
}

struct Walker<'a> {
    doc: &'a Document,
    fonts: HashMap<*const Dictionary, Rc<Font<'a>>>,
    out: String,
    last: Option<([f32; 2], f32)>,
    operations: usize,
    deadline: Instant,
    cut: bool,
}

fn dictionary<'a>(doc: &'a Document, object: &'a Object) -> Option<&'a Dictionary> {
    match doc.dereference(object).ok()?.1 {
        Object::Dictionary(dict) => Some(dict),
        Object::Stream(stream) => Some(&stream.dict),
        _ => None,
    }
}

fn scope_of<'a>(doc: &'a Document, resources: &[&'a Dictionary]) -> Scope<'a> {
    let mut scope = Scope { fonts: HashMap::new(), forms: HashMap::new() };
    for resource in resources {
        if let Some(fonts) = resource.get(b"Font").ok().and_then(|fonts| dictionary(doc, fonts)) {
            for (name, value) in fonts.iter() {
                if let Some(font) = dictionary(doc, value) {
                    scope.fonts.entry(name.clone()).or_insert(font);
                }
            }
        }
        if let Some(forms) = resource.get(b"XObject").ok().and_then(|forms| dictionary(doc, forms)) {
            for (name, value) in forms.iter() {
                scope.forms.entry(name.clone()).or_insert(value);
            }
        }
    }
    scope
}

fn load_font<'a>(doc: &'a Document, dict: &'a Dictionary) -> Font<'a> {
    let encoding = dict.get_font_encoding_with_limit(doc, MAX_UNPACKED).ok();
    let mut widths = HashMap::new();
    let mut default_width = 500.0;
    let wide = dict.get(b"Subtype").and_then(Object::as_name).is_ok_and(|kind| kind == b"Type0");
    let array = |dict: &'a Dictionary, key: &[u8]| dict.get_deref(key, doc).and_then(Object::as_array).ok();
    if wide {
        default_width = 1000.0;
        let descendant = array(dict, b"DescendantFonts").and_then(|fonts| fonts.first()).and_then(|font| dictionary(doc, font));
        if let Some(descendant) = descendant {
            if let Ok(value) = descendant.get_deref(b"DW", doc).and_then(Object::as_float) {
                default_width = value;
            }
            let entries = array(descendant, b"W").map(Vec::as_slice).unwrap_or(&[]);
            let mut at = 0;
            while at + 1 < entries.len() && widths.len() < 70_000 {
                let first = entries[at].as_i64().unwrap_or(0).clamp(0, 0xFFFF) as u32;
                if let Ok((_, Object::Array(list))) = doc.dereference(&entries[at + 1]) {
                    for (offset, width) in list.iter().take(0x10000).enumerate() {
                        widths.insert(first + offset as u32, width.as_float().unwrap_or(default_width));
                    }
                    at += 2;
                } else {
                    let last = entries[at + 1].as_i64().unwrap_or(0).clamp(0, 0xFFFF) as u32;
                    let width = entries.get(at + 2).and_then(|width| width.as_float().ok()).unwrap_or(default_width);
                    for code in first..=last {
                        widths.insert(code, width);
                    }
                    at += 3;
                }
            }
        }
    } else if let Some(list) = array(dict, b"Widths") {
        let first = dict.get_deref(b"FirstChar", doc).and_then(Object::as_i64).unwrap_or(0).clamp(0, 255) as u32;
        for (offset, width) in list.iter().take(256).enumerate() {
            widths.insert(first + offset as u32, width.as_float().unwrap_or(default_width));
        }
    }
    Font { encoding, widths, default_width, wide }
}

impl<'a> Walker<'a> {
    fn spent(&mut self) -> bool {
        self.operations += 1;
        if self.operations > MAX_OPERATIONS || self.out.len() > MAX_CHARS * 8 || (self.operations % 2048 == 0 && Instant::now() > self.deadline) {
            self.cut = true;
        }
        self.cut
    }

    fn font(&mut self, scope: &Scope<'a>, name: &[u8]) -> Option<Rc<Font<'a>>> {
        let dict = *scope.fonts.get(name)?;
        let doc = self.doc;
        Some(self.fonts.entry(dict as *const Dictionary).or_insert_with(|| Rc::new(load_font(doc, dict))).clone())
    }

    fn show(&mut self, bytes: &[u8], state: &TextState<'a>, tm: &mut Matrix, ctm: &Matrix) {
        let Some(font) = state.font.as_deref() else {
            return;
        };
        let placed = mul(tm, ctm);
        let scale = placed[0].hypot(placed[1]).max(1e-6);
        let size = (state.size.abs() * scale).max(1e-3);
        let text = font.encoding.as_ref().and_then(|encoding| encoding.bytes_to_string(bytes).ok()).unwrap_or_default();
        if !text.is_empty() {
            if let Some((end, previous)) = self.last {
                let (dx, dy) = (placed[4] - end[0], placed[5] - end[1]);
                let along = (dx * placed[0] + dy * placed[1]) / scale;
                let across = (dy * placed[0] - dx * placed[1]) / scale;
                let reference = size.max(previous);
                if across.abs() > 0.5 * reference {
                    self.out.push('\n');
                    if across.abs() > 1.7 * reference {
                        self.out.push('\n');
                    }
                } else if (along > 0.2 * size || along < -0.5 * size) && !self.out.ends_with(char::is_whitespace) && !text.starts_with(' ') {
                    self.out.push(' ');
                }
            }
            self.out.push_str(&text);
        }
        let step = if font.wide { 2 } else { 1 };
        let mut advance = 0.0;
        for code in bytes.chunks(step) {
            let code = code.iter().fold(0u32, |sum, byte| sum * 256 + *byte as u32);
            let width = font.widths.get(&code).copied().unwrap_or(font.default_width);
            let word = if !font.wide && code == 32 { state.word_space } else { 0.0 };
            advance += (width / 1000.0 * state.size + state.char_space + word) * state.stretch;
        }
        tm[4] += advance * tm[0];
        tm[5] += advance * tm[1];
        if !text.is_empty() {
            let moved = mul(tm, ctm);
            self.last = Some(([moved[4], moved[5]], size));
        }
    }

    fn run(&mut self, data: &[u8], scope: &Scope<'a>, base: Matrix, depth: usize) {
        let Ok(content) = Content::decode(data) else {
            return;
        };
        let mut ctm = base;
        let mut saved: Vec<(Matrix, TextState<'a>)> = Vec::new();
        let mut state = TextState { font: None, size: 0.0, char_space: 0.0, word_space: 0.0, stretch: 1.0, leading: 0.0 };
        let mut tm = IDENTITY;
        let mut line = IDENTITY;
        for operation in &content.operations {
            if self.spent() {
                return;
            }
            let operands = operation.operands.as_slice();
            let mut next_line = |tm: &mut Matrix, x: f32, y: f32| {
                line = mul(&[1.0, 0.0, 0.0, 1.0, x, y], &line);
                *tm = line;
            };
            match operation.operator.as_str() {
                "q" if saved.len() < 256 => saved.push((ctm, state.clone())),
                "Q" => {
                    if let Some((matrix, text)) = saved.pop() {
                        ctm = matrix;
                        state = text;
                    }
                }
                "cm" => ctm = mul(&matrix(operands), &ctm),
                "BT" => next_line(&mut tm, 0.0, 0.0),
                "Tf" => {
                    state.font = operands.first().and_then(|name| name.as_name().ok()).and_then(|name| self.font(scope, name));
                    state.size = number(operands, 1);
                }
                "Tc" => state.char_space = number(operands, 0),
                "Tw" => state.word_space = number(operands, 0),
                "Tz" => state.stretch = number(operands, 0) / 100.0,
                "TL" => state.leading = number(operands, 0),
                "Td" => next_line(&mut tm, number(operands, 0), number(operands, 1)),
                "TD" => {
                    state.leading = -number(operands, 1);
                    next_line(&mut tm, number(operands, 0), number(operands, 1));
                }
                "T*" => next_line(&mut tm, 0.0, -state.leading),
                "Tm" => {
                    line = matrix(operands);
                    tm = line;
                }
                "Tj" | "'" | "\"" => {
                    if operation.operator != "Tj" {
                        if operation.operator == "\"" {
                            state.word_space = number(operands, 0);
                            state.char_space = number(operands, 1);
                        }
                        next_line(&mut tm, 0.0, -state.leading);
                    }
                    if let Some(Object::String(bytes, _)) = operands.last() {
                        self.show(bytes, &state, &mut tm, &ctm);
                    }
                }
                "TJ" => {
                    for item in operands.first().and_then(|list| list.as_array().ok()).map(Vec::as_slice).unwrap_or(&[]) {
                        match item {
                            Object::String(bytes, _) => self.show(bytes, &state, &mut tm, &ctm),
                            other => {
                                let shift = -other.as_float().unwrap_or(0.0) / 1000.0 * state.size * state.stretch;
                                tm[4] += shift * tm[0];
                                tm[5] += shift * tm[1];
                            }
                        }
                    }
                }
                "Do" if depth < MAX_FORM_DEPTH => {
                    let form = operands.first().and_then(|name| name.as_name().ok()).and_then(|name| scope.forms.get(name));
                    let stream = form.and_then(|form| self.doc.dereference(form).ok()).and_then(|(_, form)| form.as_stream().ok());
                    if let Some(stream) = stream.filter(|stream| stream.dict.get(b"Subtype").and_then(Object::as_name).is_ok_and(|kind| kind == b"Form")) {
                        let inner = match stream.dict.get(b"Resources").ok().and_then(|resources| dictionary(self.doc, resources)) {
                            Some(resources) => scope_of(self.doc, &[resources]),
                            None => scope.clone(),
                        };
                        let placed = match stream.dict.get_deref(b"Matrix", self.doc).and_then(Object::as_array) {
                            Ok(values) => mul(&matrix(values), &ctm),
                            Err(_) => ctm,
                        };
                        if let Ok(data) = stream.get_plain_content_with_limit(MAX_UNPACKED) {
                            self.run(&data, &inner, placed, depth + 1);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn pdf_text(bytes: &[u8]) -> Result<(String, bool), Failure> {
    let options = LoadOptions { max_decompressed_size: Some(MAX_UNPACKED), ..Default::default() };
    let doc = Document::load_mem_with_options(bytes, options).map_err(|_| failure(422, "The PDF file could not be read."))?;
    if doc.is_encrypted() {
        return Err(failure(422, "The PDF is password protected."));
    }
    let mut walker = Walker { doc: &doc, fonts: HashMap::new(), out: String::new(), last: None, operations: 0, deadline: Instant::now() + TIME_BUDGET, cut: false };
    for page in doc.get_pages().into_values() {
        if walker.cut {
            break;
        }
        let (direct, ids) = doc.get_page_resources(page).unwrap_or((None, Vec::new()));
        let resources: Vec<&Dictionary> = direct.into_iter().chain(ids.into_iter().filter_map(|id| doc.get_dictionary(id).ok())).collect();
        let scope = scope_of(&doc, &resources);
        if let Ok(data) = doc.get_page_content_with_limit(page, MAX_UNPACKED) {
            walker.last = None;
            walker.run(&data, &scope, IDENTITY, 0);
            walker.out.push_str("\n\n");
        }
    }
    if walker.out.trim().is_empty() {
        return Err(failure(422, "No text was found in this PDF. It may contain only scanned images."));
    }
    Ok((walker.out, walker.cut))
}
