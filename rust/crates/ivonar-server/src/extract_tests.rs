use crate::extract::{extract, file_name, Failure, MAX_BYTES, MAX_CHARS};
use crate::server::{create_app, AppConfig};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use lopdf::{dictionary, Document, Object, ObjectId, Stream};
use serde_json::Value;
use std::io::Write;
use tower::ServiceExt;

fn text_of(name: &str, bytes: &[u8]) -> String {
    extract(name, bytes).unwrap().text
}

fn error_of(name: &str, bytes: &[u8]) -> Failure {
    extract(name, bytes).unwrap_err()
}

fn docx(document: &str) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    writer.start_file("[Content_Types].xml", options).unwrap();
    writer.write_all(b"<Types/>").unwrap();
    writer.start_file("word/document.xml", options).unwrap();
    writer.write_all(document.as_bytes()).unwrap();
    writer.finish().unwrap().into_inner()
}

fn body(inner: &str) -> String {
    format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?><w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body>{inner}<w:sectPr/></w:body></w:document>")
}

struct Pdf {
    doc: Document,
    pages: ObjectId,
    resources: ObjectId,
    kids: Vec<Object>,
}

impl Pdf {
    fn new() -> Self {
        let mut doc = Document::with_version("1.5");
        let pages = doc.new_object_id();
        let widths: Vec<Object> = (32..256).map(|_| 600.into()).collect();
        let font = doc.add_object(dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Courier", "Encoding" => "WinAnsiEncoding", "FirstChar" => 32, "LastChar" => 255, "Widths" => widths });
        let resources = doc.add_object(dictionary! { "Font" => dictionary! { "F1" => font } });
        Self { doc, pages, resources, kids: Vec::new() }
    }

    fn page(mut self, content: &[u8]) -> Self {
        let stream = self.doc.add_object(Stream::new(dictionary! {}, content.to_vec()));
        let page = self.doc.add_object(dictionary! { "Type" => "Page", "Parent" => self.pages, "Contents" => stream });
        self.kids.push(page.into());
        self
    }

    fn bytes(mut self, compress: bool) -> Vec<u8> {
        let count = self.kids.len() as i64;
        let media: Vec<Object> = vec![0.into(), 0.into(), 595.into(), 842.into()];
        self.doc.objects.insert(self.pages, Object::Dictionary(dictionary! { "Type" => "Pages", "Kids" => self.kids, "Count" => count, "Resources" => self.resources, "MediaBox" => media }));
        let catalog = self.doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => self.pages });
        self.doc.trailer.set("Root", catalog);
        if compress {
            self.doc.compress();
        }
        let mut out = Vec::new();
        self.doc.save_to(&mut out).unwrap();
        out
    }
}

fn simple_pdf() -> Vec<u8> {
    Pdf::new().page(b"BT /F1 12 Tf 72 700 Td (Hello Ivonar) Tj 0 -14 Td (Second line) Tj ET").bytes(false)
}

#[test]
fn file_names_are_decoded_and_reduced_to_a_safe_base_name() {
    assert_eq!(file_name("Bericht%20M%C3%A4rz.pdf"), "Bericht März.pdf");
    assert_eq!(file_name("..%2F..%2Fetc%2Fpasswd"), "passwd");
    assert_eq!(file_name("C%3A%5CUsers%5Cme%5Cnotes.txt"), "notes.txt");
    assert_eq!(file_name("a%0Ab%00c.txt"), "abc.txt");
    assert_eq!(file_name("100%.txt"), "100%.txt");
    assert_eq!(file_name("%zz%4"), "%zz%4");
    assert_eq!(file_name(""), "file");
    assert_eq!(file_name("folder%2F"), "file");
    assert_eq!(file_name(&"x".repeat(500)).chars().count(), 120);
}

#[test]
fn plain_text_is_decoded_and_normalised() {
    let done = extract("notes.md", b"# Title\r\n\r\n\r\n\r\nline one   \r\nline\x07 two\n\n").unwrap();
    assert_eq!(done.text, "# Title\n\nline one\nline two");
    assert_eq!(done.chars, done.text.chars().count());
    assert!(!done.truncated);
    assert_eq!(done.name, "notes.md");
    assert_eq!(text_of("a.txt", b"gr\xC3\xBC\xC3\x9Fe \xFF end"), "grüße \u{fffd} end");
    assert_eq!(text_of("bom.csv", b"\xEF\xBB\xBFa,b\n1,2"), "a,b\n1,2");
    let wide: Vec<u8> = [0xFF, 0xFE].into_iter().chain("Grüße\r\nWelt".encode_utf16().flat_map(u16::to_le_bytes)).collect();
    assert_eq!(text_of("wide.txt", &wide), "Grüße\nWelt");
    assert_eq!(text_of("main.rs", b"fn main() {\n\tprintln!(\"hi\");\n}\n"), "fn main() {\n\tprintln!(\"hi\");\n}");
}

#[test]
fn unsupported_empty_and_oversized_files_are_refused() {
    assert_eq!(error_of("photo.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").status, 415);
    assert_eq!(error_of("old.doc", b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1\x00\x00\x00\x00").status, 415);
    assert_eq!(error_of("empty.txt", b"").status, 422);
    assert_eq!(error_of("blank.txt", b" \n\n\t\n").status, 422);
    assert_eq!(error_of("big.txt", &vec![b'a'; MAX_BYTES + 1]).status, 413);
}

#[test]
fn long_text_is_cut_at_the_character_limit() {
    let line = "äbcdefg\n".repeat(MAX_CHARS / 8 + 50).replacen('\n', "", 3);
    let done = extract("long.txt", line.as_bytes()).unwrap();
    assert!(done.truncated);
    assert_eq!(done.chars, MAX_CHARS);
    assert_eq!(done.text.chars().count(), MAX_CHARS);
    let exact = "a".repeat(MAX_CHARS);
    let done = extract("exact.txt", exact.as_bytes()).unwrap();
    assert!(!done.truncated);
    assert_eq!(done.chars, MAX_CHARS);
}

#[test]
fn docx_paragraphs_tabs_breaks_and_entities_become_plain_text() {
    let xml = body(concat!(
        "<w:p><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr><w:r><w:t>Titel &amp; Gr\u{fc}\u{df}e</w:t></w:r></w:p>",
        "<w:p><w:r><w:t xml:space=\"preserve\">one </w:t></w:r><w:r><w:rPr><w:b/></w:rPr><w:t>two</w:t><w:tab/><w:t>three</w:t><w:br/><w:t>four &lt;5&gt; &#228;&#x20AC; &quot;q&quot; &apos;a&apos; &unknown; &</w:t></w:r></w:p>",
        "<w:p/>",
        "<w:p><w:r><w:t/></w:r><w:r><w:delText>removed</w:delText><w:instrText>PAGE</w:instrText><w:t>kept</w:t><w:noBreakHyphen/><w:t>word</w:t></w:r></w:p>",
    ));
    assert_eq!(text_of("a.docx", &docx(&xml)), "Titel & Grüße\none two\tthree\nfour <5> ä€ \"q\" 'a' &unknown; &\n\nkept-word");
}

#[test]
fn docx_tables_become_tab_separated_rows_and_fallback_copies_are_skipped() {
    let cell = |text: &str| format!("<w:tc><w:tcPr/><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:tc>");
    let row = |a: &str, b: &str| format!("<w:tr>{}{}</w:tr>", cell(a), cell(b));
    let xml = body(&format!(
        "<w:p><w:r><w:t>before</w:t></w:r></w:p><w:tbl><w:tblPr/>{}{}</w:tbl><w:p><w:r><mc:AlternateContent><mc:Choice><w:t>box</w:t></mc:Choice><mc:Fallback><w:p><w:r><w:t>box</w:t></w:r></w:p></mc:Fallback></mc:AlternateContent></w:r></w:p>",
        row("Name", "Wert"),
        row("alpha", "1")
    ));
    assert_eq!(text_of("t.DOCX", &docx(&xml)), "before\nName\tWert\nalpha\t1\nbox");
}

#[test]
fn broken_docx_files_are_refused() {
    assert_eq!(error_of("a.docx", b"PK\x03\x04 not a zip at all").status, 422);
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    writer.start_file("other.xml", zip::write::SimpleFileOptions::default()).unwrap();
    writer.write_all(b"<a/>").unwrap();
    let other = writer.finish().unwrap().into_inner();
    assert_eq!(error_of("a.docx", &other).status, 422);
    let whole = docx(&body("<w:p><w:r><w:t>text</w:t></w:r></w:p>"));
    for cut in 0..whole.len() {
        let _ = extract("a.docx", &whole[..cut]);
    }
    assert_eq!(error_of("a.docx", &docx("<w:document><w:body><w:p><w:r><w:t>open")).status, 422);
    assert_eq!(text_of("a.docx", &docx("<w:document><w:body><w:p><w:r><w:t>open</w:t><w:t")), "open");
    assert_eq!(error_of("a.docx", &docx(&body("<w:p/>"))).status, 422);
}

#[test]
fn pdf_lines_pages_and_umlauts_are_extracted() {
    assert_eq!(text_of("a.pdf", &simple_pdf()), "Hello Ivonar\nSecond line");
    let pages = Pdf::new()
        .page(b"BT /F1 12 Tf 72 700 Td (Seite eins: Gr\xFC\xDFe aus M\xFCnchen, \xC4pfel \x80 5) Tj ET")
        .page(b"BT /F1 12 Tf 72 700 Td (Seite zwei) Tj ET")
        .page(b"BT /F1 12 Tf 72 700 Td (Seite drei) Tj ET")
        .bytes(true);
    let done = extract("seiten.pdf", &pages).unwrap();
    assert_eq!(done.text, "Seite eins: Grüße aus München, Äpfel € 5\n\nSeite zwei\n\nSeite drei");
    assert!(!done.truncated);
    assert_eq!(text_of("renamed.bin", &simple_pdf()), "Hello Ivonar\nSecond line");
}

#[test]
fn pdf_word_gaps_paragraphs_and_forms_are_reconstructed() {
    let spaced = Pdf::new().page(b"BT /F1 10 Tf 72 700 Td [(Hel) -20 (lo) -400 (wor) 15 (ld)] TJ 1 0 0 1 72 688 Tm (next) Tj 30 0 Td (word) Tj 1 0 0 1 72 640 Tm (far) ' ET").bytes(false);
    assert_eq!(text_of("a.pdf", &spaced), "Hello world\nnext word\n\nfar");
    let glyphs = Pdf::new().page(b"BT /F1 10 Tf 72 700 Td (a) Tj 6 0 Td (b) Tj 6 0 Td (c) Tj 12 0 Td (d) Tj ET").bytes(false);
    assert_eq!(text_of("a.pdf", &glyphs), "abc d");
    let mut pdf = Pdf::new();
    let form = pdf.doc.add_object(Stream::new(dictionary! { "Type" => "XObject", "Subtype" => "Form", "Resources" => pdf.resources }, b"BT /F1 12 Tf (inside form) Tj ET".to_vec()));
    pdf.doc.get_dictionary_mut(pdf.resources).unwrap().set("XObject", dictionary! { "Fm1" => form });
    let nested = pdf.page(b"BT /F1 12 Tf 72 700 Td (on page) Tj ET q 1 0 0 1 72 600 cm /Fm1 Do Q").bytes(true);
    assert_eq!(text_of("a.pdf", &nested), "on page\n\ninside form");
}

#[test]
fn pdf_without_text_or_with_damage_is_refused_without_crashing() {
    let empty = Pdf::new().page(b"0 0 100 100 re f").bytes(false);
    let failure = error_of("scan.pdf", &empty);
    assert_eq!(failure.status, 422);
    assert!(failure.message.contains("scanned"));
    assert_eq!(error_of("a.pdf", b"%PDF-1.7\n").status, 422);
    assert_eq!(error_of("a.pdf", b"this is not a pdf").status, 422);
    assert_eq!(error_of("a.pdf", &vec![0u8; 4096]).status, 422);
    let inflated = Pdf::new().page(&[b"BT /F1 12 Tf (hidden) Tj ET ".as_slice(), &vec![b' '; 40 * 1024 * 1024]].concat()).bytes(true);
    assert!(inflated.len() < 200_000);
    assert_eq!(error_of("a.pdf", &inflated).status, 422);
    for whole in [simple_pdf(), Pdf::new().page(b"BT /F1 12 Tf 72 700 Td (Hello Ivonar) Tj ET").bytes(true)] {
        for cut in 0..whole.len() {
            let _ = extract("a.pdf", &whole[..cut]);
        }
        let mut seed = 0x9E3779B9u32;
        for _ in 0..600 {
            let mut bytes = whole.clone();
            for _ in 0..3 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let at = (seed >> 8) as usize % bytes.len();
                bytes[at] = (seed >> 24) as u8;
            }
            let _ = extract("a.pdf", &bytes);
        }
    }
}

#[test]
fn pdf_reference_loops_end() {
    let mut pdf = Pdf::new();
    let form = pdf.doc.new_object_id();
    pdf.doc.objects.insert(form, Object::Stream(Stream::new(dictionary! { "Type" => "XObject", "Subtype" => "Form" }, b"BT /F1 12 Tf (again) Tj ET /Fm1 Do /Fm1 Do".to_vec())));
    pdf.doc.get_dictionary_mut(pdf.resources).unwrap().set("XObject", dictionary! { "Fm1" => form });
    let looping = pdf.page(b"/Fm1 Do").bytes(false);
    assert!(text_of("a.pdf", &looping).starts_with("again"));
    let mut pdf = Pdf::new().page(b"BT /F1 12 Tf (page) Tj ET");
    pdf.kids.push(pdf.pages.into());
    let _ = extract("a.pdf", &pdf.bytes(false));
    let mut pdf = Pdf::new();
    let own = pdf.resources;
    pdf.doc.get_dictionary_mut(own).unwrap().set("Font", dictionary! { "F1" => own });
    let _ = extract("a.pdf", &pdf.page(b"BT /F1 12 Tf (page) Tj ET").bytes(false));
}

async fn upload(name: Option<&str>, origin: Option<&str>, bytes: Vec<u8>) -> (StatusCode, Value) {
    let router = create_app(AppConfig::default());
    let mut request = Request::builder().method("POST").uri("/api/extract").header("host", "127.0.0.1:8080");
    if let Some(name) = name {
        request = request.header("x-filename", name);
    }
    if let Some(origin) = origin {
        request = request.header("origin", origin);
    }
    let response = router.oneshot(request.body(Body::from(bytes)).unwrap()).await.unwrap();
    let status = response.status();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
}

#[tokio::test]
async fn extract_route_returns_text_without_a_model() {
    let (status, reply) = upload(Some("Bericht%20M%C3%A4rz.pdf"), Some("http://127.0.0.1:8080"), simple_pdf()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply, serde_json::json!({"name": "Bericht März.pdf", "text": "Hello Ivonar\nSecond line", "chars": 24, "truncated": false}));
    let (status, reply) = upload(Some("a.docx"), None, docx(&body("<w:p><w:r><w:t>Hallo Welt</w:t></w:r></w:p>"))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["text"], "Hallo Welt");
    let (status, reply) = upload(None, None, b"plain".to_vec()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["name"], "file");
}

#[tokio::test]
async fn extract_route_reports_failures_as_json_errors() {
    let (status, reply) = upload(Some("photo.png"), None, b"\x89PNG\x00\x00".to_vec()).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert!(reply["error"].as_str().unwrap().contains("not supported"));
    let (status, reply) = upload(Some("a.pdf"), None, b"%PDF-1.4 broken".to_vec()).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(reply["error"], "The PDF file could not be read.");
    let (status, reply) = upload(Some("a.txt"), None, Vec::new()).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(reply["error"], "The file is empty.");
}

#[tokio::test]
async fn extract_route_accepts_up_to_twenty_megabytes() {
    let (status, reply) = upload(Some("big.txt"), None, "0123456789abcde\n".repeat(5 * 1024 * 1024 / 16).into_bytes()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(reply["truncated"], true);
    assert_eq!(reply["text"].as_str().unwrap().chars().count() as u64, reply["chars"].as_u64().unwrap());
    assert!(reply["chars"].as_u64().unwrap() as usize <= MAX_CHARS);
    let (status, reply) = upload(Some("huge.txt"), None, vec![b'a'; MAX_BYTES + 1]).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(reply["error"], "The file is larger than 20 MB.");
}

#[tokio::test]
async fn extract_route_refuses_other_origins() {
    let (status, reply) = upload(Some("a.txt"), Some("https://evil.example"), b"text".to_vec()).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert!(reply["detail"].as_str().unwrap().contains("other websites"));
}
