use crate::engine::ChatMessage;
use crate::zones::{fold, fold_letters, mentioned};
use std::collections::{BTreeMap, HashMap};

const FILE_OPEN: &str = "[File: ";
const FILE_CLOSE: &str = "[End of file]";
const SMALL: usize = 3_000;
const OUTLINE: usize = 1_500;
const BROAD: usize = 6_000;
const PASSAGE: usize = 500;
const MOST_PASSAGES: usize = 8;
const LEAST_SHARE: f32 = 0.6;
const LEAST_EVIDENCE: f32 = 3.3;
const LEAST_COVERAGE: f32 = 0.3;
const REPEATED_QUESTION: usize = 400;
const LANGUAGE_SAMPLE: usize = 10_000;
const GRAM: usize = 4;
const NUMBER_WEIGHT: f32 = 3.0;
const SATURATION: f32 = 0.6;
const LENGTH_WEIGHT: f32 = 0.3;
const PIECE_STEPS: [usize; 8] = [400, 300, 220, 160, 110, 80, 50, 30];

const SUMMARY: [&str; 37] = [
    " summar", " overview", " tldr ", " tl dr ", " key points", " key takeaways", " main points", " main idea", " this about ", " it about ", " file about ", " document about ",
    " text about ", "zusammenfass", " fasse ", " fass ", " uberblick", " ubersicht", " inhaltsangabe", " worum geht", " wovon handelt", " kernaussage", " hauptaussage", " hauptpunkt",
    " wichtigsten punkte", " stichpunkt", " points cles", " de quoi parle", " de quoi s agit", " de que trata", " puntos clave", " puntos principales", " riassu", " di cosa parla",
    " di cosa tratta", " punti chiave", " pontos principais",
];
const REWORK: [&str; 12] = [" translat", " proofread", " rewrite", " paraphras", " ubersetz", " korrigier", " umschreib", " traduc", " tradui", " traduz", " corrig", " correg"];
const EXTENT: [&str; 13] = ["entire", "whole", "full", "complete", "gesamt", "ganze", "komplett", "vollstandig", "entier", "entero", "completo", "intero", "inteiro"];
const DOCUMENT: [&str; 13] = ["file", "document", "dokument", "datei", "pdf", "text", "fichier", "archivo", "arquivo", "testo", "attach", "anhang", "unterlagen"];
const REQUEST_WORDS: &str = "please thank thanks more again sure mean means tell give show make list table email mail short long brief help helped word words sentence sentences answer reply write continue \
    bitte danke dank vielen mehr noch nochmal sicher gib gibt zeig zeige sag sage mach mache nenn nenne kurz kurze kurzen kurzer lang lange langer satz satze satzen tabelle liste hilf geholfen weiter \
    merci plus encore court courte bref phrase phrases donne montre gracias mas dame frase frases corto corta breve grazie piu dammi mostra obrigado obrigada mais mostre curto";
const LANGUAGE_STEMS: [&str; 10] = ["german", "english", "french", "spanish", "italian", "portugu", "deutsch", "englisch", "franzosisch", "spanisch"];
const INTO: [&str; 9] = ["in", "into", "to", "auf", "ins", "en", "em", "al", "ao"];
const REQUEST_STEMS: [&str; 42] = [
    "expla", "detail", "exampl", "translat", "describ", "elaborat", "clarif", "rephras", "repeat", "erklar", "genau", "beispiel", "ubersetz",
    "antwort", "schreib", "stichpunkt", "wiederhol", "beschreib", "formulier", "einfach", "expliqu", "exemple", "tradui", "repond", "explic", "detall",
    "ejemplo", "traduc", "respond", "escrib", "spieg", "dettagl", "esempio", "rispond", "scriv", "detalh", "exemplo", "traduz", "escrev", "summar", "zusammenfass", "bedeut",
];
const CALCULATION: [&str; 12] = ["calcul", "berechn", "rechne", "ausrechn", "summe", "addier", "multipl", "subtra", "divid", "percent", "prozent", "pourcent"];
const NOW: [&str; 12] = [" time is it", " current time", " time now", " spat ist es", " uhrzeit", " viel uhr", " uhr ist es", " heure est il", " hora es", " ore sono", " ora e ", " horas sao"];
const CLOCK: [&str; 8] = ["time", "clock", "uhr", "spat", "heure", "hora", "ora", "ore"];
const DAYS: [&str; 8] = ["days", "weeks", "tage", "wochen", "jours", "dias", "giorni", "semanas"];
const UNTIL: [&str; 10] = ["until", "till", "left", "remain", "bis", "noch", "jusqu", "hasta", "faltan", "mancano"];
const COMMON_WORDS: [(&str, &str); 6] = [
    ("English", "the of and to is in what how who where when which does are for with this that can do many much my it from on at be"),
    ("German", "der die das und ist wie wer wo wann was welche welcher welches viele ich nicht ein eine einen fur mit den dem im wird werden hat sind gibt es warum muss von zu auf bei berechne rechne"),
    ("French", "le la les des est et quel quelle quels quelles combien ou qui quand comment pourquoi dans pour une du que sur avec je il sont"),
    ("Spanish", "el la los las es y que cual cuales cuantos cuantas donde quien cuando como por para una del en cuanto con se su"),
    ("Italian", "il lo la gli e che qual quale quali quanti quante quanto dove chi quando come perche per una del della nel sono di con si"),
    ("Portuguese", "o a os as e que qual quais quantos quantas quanto onde quem quando como por para uma do da no na em dos com se"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attachment<'a> {
    pub name: &'a str,
    pub text: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    Everything,
    Excerpt,
    Passages,
    Nothing,
}

pub struct Turn<'a> {
    pub role: &'a str,
    pub content: &'a str,
    pub search: Option<&'a str>,
}

pub struct Prompted {
    pub messages: Vec<ChatMessage>,
    pub reading: Option<Reading>,
    pub foreign: Option<&'static str>,
}

pub fn attachments(content: &str) -> (Vec<Attachment<'_>>, &str) {
    let mut files = Vec::new();
    let mut rest = content;
    while let Some((name, body)) = rest.strip_prefix(FILE_OPEN).and_then(|body| body.split_once("]\n")) {
        let Some((text, after)) = body.split_once(FILE_CLOSE) else { break };
        if name.contains('\n') {
            break;
        }
        files.push(Attachment { name, text: text.trim_end_matches('\n') });
        rest = after.trim_start();
    }
    (files, rest)
}

pub fn question(content: &str) -> &str {
    content.rsplit_once(FILE_CLOSE).filter(|(before, _)| before.contains(FILE_OPEN)).map_or(content, |(_, after)| after).trim()
}

pub fn tools_may_help(question: &str) -> bool {
    let words = fold_letters(question);
    let any = |stems: &[&str]| words.split(' ').any(|word| starts(word, stems));
    let numbers = question.split(|c: char| !c.is_ascii_digit() && !".,:".contains(c)).filter(|part| part.contains(|c: char| c.is_ascii_digit())).count();
    numbers > 1
        || (numbers == 1 && question.contains('%'))
        || (numbers == 1 || !any(&["percent", "prozent", "pourcent"])) && any(&CALCULATION)
        || any(&CLOCK) && mentioned(&fold(question)).is_some()
        || NOW.iter().any(|phrase| format!(" {words} ").contains(phrase))
        || any(&DAYS) && any(&UNTIL)
}

fn wants_everything(question: &str, attached: bool) -> bool {
    let folded = fold_letters(question);
    let padded = format!(" {folded} ");
    let words: Vec<&str> = folded.split(' ').filter(|word| !word.is_empty()).collect();
    let says = |phrases: &[&str]| phrases.iter().any(|phrase| padded.contains(phrase));
    (attached && words.is_empty())
        || says(&SUMMARY)
        || (padded.contains(" resum") && language([question].into_iter()) != Some("English"))
        || (says(&REWORK) && (attached || words.iter().any(|word| starts(word, &DOCUMENT))))
        || words.windows(2).any(|pair| starts(pair[0], &EXTENT) && starts(pair[1], &DOCUMENT))
}

pub fn language<'a>(texts: impl Iterator<Item = &'a str>) -> Option<&'static str> {
    let mut counts = [(0, ""); COMMON_WORDS.len()];
    for text in texts {
        for word in fold_letters(text).split(' ').filter(|word| !word.is_empty()) {
            for (count, (name, common)) in counts.iter_mut().zip(COMMON_WORDS) {
                *count = (count.0 + usize::from(common.split(' ').any(|known| known == word)), name);
            }
        }
    }
    counts.sort_unstable_by(|a, b| b.cmp(a));
    (counts[0].0 > counts[1].0).then_some(counts[0].1)
}

fn boundary(text: &str, at: usize) -> usize {
    (0..=at.min(text.len())).rev().find(|index| text.is_char_boundary(*index)).unwrap_or(0)
}

fn cut(block: &str) -> usize {
    if block.len() <= PASSAGE {
        return block.len();
    }
    let window = &block[..boundary(block, PASSAGE)];
    let after = |found: Option<usize>, extra: usize| found.map(|index| index + extra).filter(|index| *index > PASSAGE / 3);
    after(window.rfind('\n'), 0).or_else(|| after(window.rfind(". "), 1)).or_else(|| after(window.rfind(' '), 0)).unwrap_or(window.len())
}

fn pieces(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for block in text.split("\n\n").map(str::trim) {
        let mut rest = block;
        while !rest.is_empty() {
            let (piece, after) = rest.split_at(cut(rest));
            out.push(piece.trim());
            rest = after.trim();
        }
    }
    out
}

fn passages(text: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    for piece in pieces(text) {
        match parts.last_mut().filter(|open| open.len() + 2 + piece.len() <= PASSAGE) {
            Some(open) => {
                open.push_str("\n\n");
                open.push_str(piece);
            }
            None => parts.push(piece.to_string()),
        }
    }
    parts
}

fn shorten(piece: &str, limit: usize) -> String {
    if piece.len() <= limit {
        return piece.to_string();
    }
    let window = &piece[..boundary(piece, limit)];
    format!("{} ...", window.rsplit_once(' ').map_or(window, |(kept, _)| kept))
}

fn excerpt(text: &str, budget: usize) -> String {
    let pieces = pieces(text);
    let length = |kept: &[String]| kept.iter().map(|piece| piece.len() + 2).sum::<usize>();
    let mut kept = Vec::new();
    for limit in PIECE_STEPS {
        kept = pieces.iter().map(|piece| shorten(piece, limit)).collect();
        if length(&kept) <= budget {
            return kept.join("\n\n");
        }
    }
    let step = length(&kept).div_ceil(budget);
    let joined = kept.into_iter().step_by(step).collect::<Vec<_>>().join("\n\n");
    joined[..boundary(&joined, budget)].to_string()
}

type Gram = [char; GRAM];

fn grams(text: &str) -> HashMap<Gram, f32> {
    let mut counts = HashMap::new();
    for word in fold_letters(text).split(' ').filter(|word| !word.is_empty()) {
        let padded: Vec<char> = std::iter::once(' ').chain(word.chars()).chain([' ', ' ']).collect();
        let last = (padded.len() - 1).max(GRAM);
        for window in padded[..last].windows(GRAM) {
            *counts.entry([window[0], window[1], window[2], window[3]]).or_default() += 1.0;
        }
    }
    counts
}

struct Part {
    file: usize,
    text: String,
    grams: HashMap<Gram, f32>,
    length: f32,
}

struct Found {
    parts: Vec<usize>,
    sure: bool,
}

struct Index {
    parts: Vec<Part>,
    spread: HashMap<Gram, f32>,
    average: f32,
}

impl Index {
    fn new(files: &[Attachment]) -> Self {
        let mut parts = Vec::new();
        for (file, attachment) in files.iter().enumerate() {
            parts.extend(passages(attachment.text).into_iter().map(|text| {
                let grams = grams(&text);
                let length = grams.values().sum();
                Part { file, text, grams, length }
            }));
        }
        let mut spread = HashMap::new();
        for gram in parts.iter().flat_map(|part| part.grams.keys()) {
            *spread.entry(*gram).or_default() += 1.0;
        }
        let average = parts.iter().map(|part| part.length).sum::<f32>() / parts.len().max(1) as f32;
        Self { parts, spread, average: average.max(1.0) }
    }

    fn wanted(&self, question: &str) -> BTreeMap<Gram, f32> {
        let count = self.parts.len() as f32;
        let weight = |gram: &Gram| {
            let found = self.spread.get(gram).copied().unwrap_or(0.0);
            (1.0 + (count - found + 0.5) / (found + 0.5)).ln() / (2.0 * count + 2.0).ln()
        };
        let emphasis = |gram: &Gram| if gram.iter().any(|c| c.is_numeric()) { NUMBER_WEIGHT } else { 1.0 };
        grams(question).into_keys().map(|gram| (gram, emphasis(&gram) * weight(&gram))).collect()
    }

    fn ranked(&self, wanted: &BTreeMap<Gram, f32>) -> Vec<(f32, usize)> {
        let score = |part: &Part| {
            let damping = SATURATION * (1.0 - LENGTH_WEIGHT + LENGTH_WEIGHT * part.length / self.average);
            wanted.iter().filter_map(|(gram, weight)| part.grams.get(gram).map(|seen| weight * seen * (SATURATION + 1.0) / (seen + damping))).sum::<f32>()
        };
        let mut scored: Vec<(f32, usize)> = self.parts.iter().enumerate().map(|(index, part)| (score(part), index)).filter(|(score, _)| *score > 0.0).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored
    }

    fn search(&self, question: &str) -> Found {
        let mut wanted = self.wanted(question);
        let all: f32 = wanted.values().sum();
        let mut parts: Vec<usize> = Vec::new();
        let mut evidence = 0.0;
        while parts.len() < MOST_PASSAGES {
            let ranked: Vec<(f32, usize)> = self.ranked(&wanted).into_iter().filter(|(_, part)| !parts.contains(part)).collect();
            let Some(&(best, _)) = ranked.first() else { break };
            if parts.is_empty() {
                evidence = best;
            } else if best < LEAST_EVIDENCE {
                break;
            }
            let room = MOST_PASSAGES - parts.len();
            let fresh: Vec<usize> = ranked.into_iter().take(room).take_while(|(score, _)| *score >= LEAST_SHARE * best).map(|(_, part)| part).collect();
            wanted.retain(|gram, _| !fresh.iter().any(|part| self.parts[*part].grams.contains_key(gram)));
            parts.extend(fresh);
        }
        parts.sort_unstable();
        let covered = all - wanted.values().sum::<f32>();
        Found { parts, sure: evidence >= LEAST_EVIDENCE && covered >= LEAST_COVERAGE * all }
    }

    fn best(&self, question: &str) -> Vec<usize> {
        self.ranked(&self.wanted(question)).into_iter().take(MOST_PASSAGES).map(|(_, part)| part).collect()
    }
}

fn block(name: &str, text: &str) -> String {
    format!("{FILE_OPEN}{name}]\n{text}\n{FILE_CLOSE}\n\n")
}

fn size(files: &[Attachment]) -> usize {
    files.iter().map(|file| file.text.len()).sum()
}

fn shortened<'a>(files: &'a [Attachment], budget: usize) -> impl Iterator<Item = (&'a str, String)> {
    let total = size(files);
    files.iter().map(move |file| {
        let share = budget as f64 * file.text.len() as f64 / total.max(1) as f64;
        (file.name, if total <= budget { file.text.to_string() } else { excerpt(file.text, (share as usize).max(1)) })
    })
}

fn starts(word: &str, stems: &[&str]) -> bool {
    stems.iter().any(|stem| word.starts_with(stem))
}

fn topic(question: &str, files: &[Attachment], spread: &HashMap<Gram, f32>) -> String {
    let names: Vec<String> = files.iter().map(|file| fold_letters(file.name)).collect();
    let written = |word: &str| grams(word).keys().all(|gram| spread.contains_key(gram));
    let known = |word: &str| names.iter().any(|name| name.split(' ').any(|part| part == word)) && !written(word) || REQUEST_WORDS.split_whitespace().any(|known| known == word);
    let folded = fold_letters(question);
    let words: Vec<&str> = folded.split(' ').collect();
    let language = |place: usize| place > 0 && INTO.contains(&words[place - 1]) && starts(words[place], &LANGUAGE_STEMS);
    let kept = words.iter().enumerate().filter(|(place, word)| !starts(word, &DOCUMENT) && !starts(word, &REQUEST_STEMS) && !known(word) && !language(*place));
    kept.map(|(_, word)| *word).collect::<Vec<_>>().join(" ")
}

#[derive(Default)]
struct Library<'a> {
    files: Vec<Attachment<'a>>,
    index: Option<Index>,
    plain: bool,
    unsure: bool,
}

impl<'a> Library<'a> {
    fn add(&mut self, files: &[Attachment<'a>]) {
        for file in files {
            if !self.files.contains(file) {
                self.files.push(*file);
                self.index = None;
            }
        }
    }

    fn index(&mut self) -> &Index {
        self.index.get_or_insert_with(|| Index::new(&self.files))
    }

    fn asked(&self, question: &str, files: &str) -> String {
        if self.plain || question.len() > REPEATED_QUESTION {
            format!("{files}{question}")
        } else {
            format!("{question}\n\n{files}{question}")
        }
    }

    fn whole(&mut self, files: &[Attachment<'a>], budget: usize, question: &str) -> (String, Reading) {
        self.plain = true;
        let files = if files.is_empty() { &self.files } else { files };
        let content: String = shortened(files, budget).map(|(name, text)| block(name, &text)).collect();
        (content + question, if size(files) <= budget { Reading::Everything } else { Reading::Excerpt })
    }

    fn answer(&mut self, files: &[Attachment<'a>], question: &str, search: &str, budget: usize) -> (String, Reading) {
        let names = self.files.clone();
        let index = self.index();
        let topic = topic(search, &names, &index.spread);
        let found = index.search(&topic);
        self.unsure = !found.sure;
        if self.unsure && files.is_empty() {
            return (question.to_string(), Reading::Nothing);
        }
        let mut texts = vec![String::new(); self.files.len()];
        let index = self.index();
        let parts = if found.sure { found.parts } else { index.best(&topic) };
        for part in parts.iter().map(|part| &index.parts[*part]) {
            texts[part.file].push_str(&part.text);
            texts[part.file].push_str("\n\n");
        }
        let mut quoted = String::new();
        for (file, text) in self.files.iter().zip(&texts).filter(|(_, text)| !text.is_empty()) {
            quoted.push_str(&block(file.name, text.trim_end()));
        }
        if found.sure {
            return (self.asked(question, &quoted), Reading::Passages);
        }
        let budget = budget.min(BROAD);
        let complete = size(files) <= budget;
        if complete {
            quoted.clear();
        }
        let overview: String = shortened(files, budget).map(|(name, text)| block(name, &text)).collect();
        (self.asked(question, &(overview + &quoted)), if complete { Reading::Everything } else { Reading::Excerpt })
    }
}

pub fn prompted(turns: &[Turn], whole: bool, budget: usize) -> Prompted {
    let latest = turns.iter().rposition(|turn| turn.role == "user");
    let mut library = Library::default();
    let mut reading = None;
    let mut foreign = None;
    let mut messages = Vec::with_capacity(turns.len());
    for (place, turn) in turns.iter().enumerate() {
        let mut content = None;
        if turn.role == "user" {
            let current = Some(place) == latest;
            let (files, question) = attachments(turn.content);
            let large = size(&files) > SMALL;
            if large {
                library.add(&files);
            }
            reading = (!files.is_empty()).then_some(Reading::Everything);
            if large || (files.is_empty() && !library.files.is_empty()) {
                let (text, read) = if (current && whole) || wants_everything(question, large) {
                    library.whole(&files, if current { budget } else { OUTLINE }, question)
                } else {
                    let answer = library.answer(&files, question, turn.search.unwrap_or(question), budget);
                    if current && library.unsure && turn.search.is_none() && question.len() <= REPEATED_QUESTION {
                        let sample = library.files.iter().map(|file| &file.text[..boundary(file.text, LANGUAGE_SAMPLE)]);
                        foreign = language(sample).filter(|known| language([question].into_iter()).is_some_and(|spoken| spoken != *known));
                    }
                    answer
                };
                content = Some(text);
                reading = Some(read);
            } else if !files.is_empty() {
                if question.contains('?') && !wants_everything(question, true) {
                    content = Some(library.asked(question, &turn.content[..turn.content.len() - question.len()]));
                } else {
                    library.plain = true;
                }
            }
        }
        messages.push(ChatMessage { role: turn.role.to_string(), content: content.unwrap_or_else(|| turn.content.to_string()) });
    }
    Prompted { messages, reading, foreign }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: usize = usize::MAX;

    fn turn<'a>(role: &'a str, content: &'a str) -> Turn<'a> {
        Turn { role, content, search: None }
    }

    fn handbook() -> String {
        let filler = |index: usize| format!("Section {index} describes the general safety rules and how machines are cleaned after use.");
        let mut parts: Vec<String> = (0..200).map(filler).collect();
        parts[60] = "The spare key for the boiler room is kept in the blue cabinet on the third floor.".into();
        parts[140] = "All employees receive 28 days of paid vacation per year.".into();
        parts.join("\n\n")
    }

    fn with_file(text: &str, question: &str) -> String {
        format!("{}{question}", block("handbook.pdf", text))
    }

    fn asked(content: &str, budget: usize) -> (String, Option<Reading>) {
        let mut prompted = prompted(&[turn("user", content)], false, budget);
        (prompted.messages.remove(0).content, prompted.reading)
    }

    #[test]
    fn attachments_are_read_the_way_the_page_writes_them() {
        let content = "[File: a b.pdf]\nfirst\n\nline\n[End of file]\n\n[File: b.txt]\nsecond\n[End of file]\n\nCompare them";
        let (files, typed) = attachments(content);
        assert_eq!(files, [Attachment { name: "a b.pdf", text: "first\n\nline" }, Attachment { name: "b.txt", text: "second" }]);
        assert_eq!(typed, "Compare them");
        assert_eq!(question(content), "Compare them");
        assert_eq!(question("Where?\n\n[File: a]\nx\n[End of file]\n\nWhere?"), "Where?");
        assert_eq!(question(" no file "), "no file");
        for plain in ["no file", "see [File: a]\nx\n[End of file]", "[File: open]\nno end", "[File: two\nlines]\nx\n[End of file]"] {
            assert_eq!(attachments(plain), (Vec::new(), plain));
        }
    }

    #[test]
    fn a_question_gets_the_passages_that_answer_it() {
        let table: String = (0..900).map(|row| format!("machine {row};hall {};cleaned\n", row % 7)).collect();
        let (content, reading) = asked(&with_file(&format!("name;place;state\n{table}"), "What is the state of machine 777?"), ALL);
        assert_eq!((reading, content.contains("machine 777;hall 0")), (Some(Reading::Passages), true));
        for (question, facts) in [
            ("Where can I find the spare boiler room key?", vec!["blue cabinet"]),
            ("How many vacation days do employees get?", vec!["28 days"]),
            ("Where is the spare key for the boiler room? And how many vacation days do employees get?", vec!["blue cabinet", "28 days"]),
        ] {
            let (content, reading) = asked(&with_file(&handbook(), question), ALL);
            assert_eq!(reading, Some(Reading::Passages), "{question}");
            assert!(facts.iter().all(|fact| content.contains(fact)) && content.len() < 4 * PASSAGE, "{content}");
            assert!(content.starts_with(question) && content.ends_with(question));
        }
    }

    #[test]
    fn small_files_are_read_completely() {
        let note = block("note.txt", "A short note.");
        assert_eq!(asked(&format!("{note}What does it say?"), ALL), (format!("What does it say?\n\n{note}What does it say?"), Some(Reading::Everything)));
        assert_eq!(asked(&format!("{note}Write a reply"), ALL), (format!("{note}Write a reply"), Some(Reading::Everything)));
        assert_eq!(asked("Hi", ALL), ("Hi".to_string(), None));
        let first = format!("{note}What does it say?");
        let later = prompted(&[turn("user", &first), turn("assistant", "Not much."), turn("user", "Where is the spare key?")], false, ALL);
        assert_eq!((later.messages[2].content.as_str(), later.reading), ("Where is the spare key?", None));
    }

    #[test]
    fn a_request_for_the_whole_file_reads_it_within_the_budget() {
        for question in ["Summarize this file in two sentences.", "Fasse die Datei zusammen.", "Worum geht es?", "Resume este archivo", "Translate this into German.", "Lies die ganze Datei", ""] {
            let content = with_file(&handbook(), question);
            assert_eq!(asked(&content, ALL), (content.clone(), Some(Reading::Everything)), "{question}");
            let (part, reading) = asked(&content, 4_000);
            assert_eq!(reading, Some(Reading::Excerpt));
            assert!(part.len() < 4_200 && part.contains("Section 198"));
        }
        let content = with_file(&handbook(), "Where is the spare key for the boiler room?");
        let forced = prompted(&[turn("user", &content)], true, ALL);
        assert_eq!((forced.messages[0].content.as_str(), forced.reading), (content.as_str(), Some(Reading::Everything)));
    }

    #[test]
    fn a_question_without_clear_matches_gets_an_overview() {
        let (content, reading) = asked(&with_file(&handbook(), "Is any of this risky, and would you sign it?"), ALL);
        assert_eq!(reading, Some(Reading::Excerpt));
        assert!(content.contains("Section 198") && content.len() < BROAD + 10 * PASSAGE, "{}", content.len());
        let short: String = handbook().chars().take(5_000).collect();
        assert_eq!(asked(&with_file(&short, "Is any of this risky, and would you sign it?"), ALL).1, Some(Reading::Everything));
        assert_eq!(asked(&with_file(&handbook(), "Please explain."), ALL).1, Some(Reading::Excerpt));
    }

    #[test]
    fn a_question_in_another_language_asks_for_a_translation() {
        let question = "Wie viele Tage Urlaub gibt es im Jahr?";
        let content = with_file(&handbook(), question);
        let first = prompted(&[turn("user", &content)], false, ALL);
        assert_eq!(first.foreign, Some("English"));
        let translated = Turn { search: Some("How many vacation days do employees get per year?"), ..turn("user", &content) };
        let second = prompted(&[translated], false, ALL);
        assert_eq!((second.reading, second.foreign), (Some(Reading::Passages), None));
        assert!(second.messages[0].content.contains("28 days") && second.messages[0].content.ends_with(question));
        assert_eq!(prompted(&[turn("user", &with_file(&handbook(), "Is any of this risky, and would you sign it?"))], false, ALL).foreign, None);
        assert_eq!(language(["Quelle est la date du contrat ?"].into_iter()), Some("French"));
        assert_eq!(language(["¿Cuántos días de vacaciones hay?", "Dónde está la llave"].into_iter()), Some("Spanish"));
        assert_eq!(language(["IBAN"].into_iter()), None);
    }

    #[test]
    fn earlier_turns_keep_their_text_while_a_chat_grows() {
        let content = with_file(&handbook(), "Where is the spare key for the boiler room?");
        let mut chat = vec![turn("user", &content), turn("assistant", "In the blue cabinet."), turn("user", "How many vacation days do employees get?")];
        let first = prompted(&chat, false, ALL);
        assert_eq!(first.reading, Some(Reading::Passages));
        assert!(first.messages[2].content.contains("28 days"));
        chat.push(turn("assistant", "28"));
        chat.push(turn("user", "Thanks!"));
        let second = prompted(&chat, false, ALL);
        assert_eq!((second.messages[4].content.as_str(), second.reading), ("Thanks!", Some(Reading::Nothing)));
        for remark in ["Can you explain that in more detail?", "Translate that into German.", "Give me an example.", "Schreib das als kurze E-Mail.", "Bist du sicher?"] {
            chat[4] = turn("user", remark);
            assert_eq!(prompted(&chat, false, ALL).reading, Some(Reading::Nothing), "{remark}");
        }
        for (a, b) in first.messages.iter().zip(&second.messages) {
            assert_eq!(a.content, b.content);
        }
    }

    #[test]
    fn a_summary_shrinks_to_an_outline_in_later_turns() {
        let content = with_file(&handbook(), "Summarize this.");
        let chat = [turn("user", &content), turn("assistant", "It is about safety."), turn("user", "How many vacation days do employees get?")];
        let later = prompted(&chat, false, ALL);
        assert!(later.messages[0].content.len() < OUTLINE + 100 && later.messages[0].content.ends_with("Summarize this."));
        assert!(later.messages[2].content.starts_with(FILE_OPEN) && later.messages[2].content.contains("28 days"));
        let again = prompted(&[turn("user", &content), turn("assistant", "It is about safety."), turn("user", "Give me an overview in German")], false, ALL);
        assert_eq!(again.reading, Some(Reading::Everything));
        assert!(again.messages[2].content.contains("blue cabinet"));
    }

    #[test]
    fn passages_cover_the_text_and_respect_characters() {
        let text = "Über Größe und Maße. ".repeat(200) + "\n\n" + &"ü".repeat(1_300) + "\n\nEnd.";
        let parts = passages(&text);
        assert!(parts.iter().all(|part| part.len() <= PASSAGE && !part.is_empty()));
        let letters = |text: &str| text.chars().filter(|c| !c.is_whitespace()).collect::<String>();
        assert_eq!(letters(&parts.concat()), letters(&text));
        assert!(excerpt(&text, 300).len() <= 300);
        assert!(passages("").is_empty() && pieces(" \n\n ").is_empty());
        let table: String = (0..900).map(|row| format!("{row};machine {row};cleaned\n")).collect();
        let short = excerpt(&table, 4_000);
        assert!(short.len() <= 4_000 && short.starts_with("0;machine 0;"));
        assert!(short.split("\n\n").count() > 20 && short.split("\n\n").last().is_some_and(|last| last.starts_with('8')), "{short}");
    }

    #[test]
    fn words_about_the_file_itself_do_not_count() {
        let files = [Attachment { name: "Vacation handbook.pdf", text: "" }];
        let spread: HashMap<Gram, f32> = grams("the german vacation");
        let topic = |question: &str, files: &[Attachment]| topic(question, files, &spread);
        assert_eq!(topic("How many vacation days does the German office get?", &files), "how many vacation days does the german office get");
        assert_eq!(topic("Translate that into German", &files), "that into");
        assert_eq!(topic("What does the handbook.pdf file say about the boiler room?", &files), "what does the say about the boiler room");
        assert_eq!(topic("Please explain the PDF in more detail, with examples!", &files), "the in with");
        assert!(!wants_everything("What languages are listed on the resume?", true));
        assert!(wants_everything("Résume le document", true) && wants_everything("Resume este archivo", true));
    }

    #[test]
    fn tools_stay_open_where_they_help() {
        for question in ["What is 15 % of the budget?", "Wie viel sind 15 Prozent vom Budget?", "Berechne die Summe", "What time is it in Tokyo?", "What time is it?", "Wie spät ist es?", "How many days are left until the deadline?", "What is 12 * 4?"] {
            assert!(tools_may_help(question), "{question}");
        }
        for question in ["Who approves invoices?", "What time does the backup run?", "Wie viele Tage Urlaub gibt es?", "How long is the warranty of the P200 pump?", "What percent is the reject rate?"] {
            assert!(!tools_may_help(question), "{question}");
        }
    }
}
