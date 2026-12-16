use crate::clock::days_from_civil;
use crate::documents::language;
use crate::tools::{self, decimal_commas, dumps, each_number, evaluate_expression, plain_number, loads, Json, ToolCall, CALCULATOR, DATETIME_TOOL, DIFFERENCE};
use crate::zones;

const COMMON_NAMES: [&str; 9] = ["I", "Uhr", "Uhrzeit", "Zeit", "Tag", "Datum", "Wochentag", "Moment", "Ivonar"];
const NO_PLACES: [&str; 10] = ["now", "today", "here", "there", "time", "day", "jetzt", "heute", "hier", "dort"];
const COMPARING: [&str; 10] = ["ahead", "behind", "differ", "unterschied", "voraus", "hinterher", "decalage", "diferen", "avance", "adelant"];
const UNTIL: [&str; 6] = [" to ", " until ", " till ", " bis ", " hasta ", " ate "];
const SHORT_PLACES: [&str; 6] = ["nyc", "sf", "uk", "usa", "uae", "vae"];
const DAY: i64 = 24 * 60;

fn padded(text: &str) -> String {
    format!(" {} ", zones::fold(text))
}

fn names_something(question: &str) -> bool {
    let words: Vec<&str> = question.split_whitespace().collect();
    words.windows(2).any(|pair| {
        let word = pair[1].trim_matches(|c: char| !c.is_alphanumeric());
        !pair[0].ends_with(['.', '!', '?', ':']) && word.chars().next().is_some_and(char::is_uppercase) && !COMMON_NAMES.contains(&word)
    })
}

fn asked_about(place: &str, asked: &[String]) -> bool {
    let wanted = zones::fold(place);
    if !wanted.contains(|c: char| c.is_ascii_alphabetic()) || NO_PLACES.contains(&wanted.as_str()) {
        return false;
    }
    let said = |question: &String| {
        let question = padded(question);
        zones::mentioned(question.trim()).is_some() || SHORT_PLACES.iter().any(|short| question.contains(&padded(short))) || place.split(',').map(padded).any(|part| part.len() > 2 && question.contains(&part))
    };
    asked.iter().any(said) || asked.last().is_some_and(|question| names_something(question))
}

fn digits(number: &str) -> String {
    number.chars().filter(char::is_ascii_digit).collect()
}

fn readable(question: &str) -> (String, Vec<(String, String)>) {
    let dotted = language([question].into_iter()).is_some_and(|name| name != "English");
    let mut figures = Vec::new();
    let text = each_number(question, |number, rest| {
        let unit = rest.trim_start().to_lowercase();
        let whole = number.contains('.') && !number.contains(',') && !number.starts_with('0') && number.split('.').skip(1).all(|group| group.len() == 3);
        let plain = if whole && (dotted || unit.starts_with('\u{20ac}') || unit.starts_with("eur")) { number.replace('.', "") } else { plain_number(number) };
        figures.push((number.to_string(), plain.clone()));
        plain
    });
    (text, figures)
}

fn with_figures(expression: &str, figures: &[(String, String)]) -> String {
    let value = |number: &str| plain_number(number).replace(',', "").parse::<f64>().ok();
    each_number(expression, |number, _| {
        let written = digits(number);
        if figures.iter().any(|(typed, plain)| digits(typed) == written && value(plain) == value(number)) {
            return number.to_string();
        }
        let copied = |typed: &str| match typed.split_once(',') {
            Some((whole, cents)) => written == digits(typed) || written == digits(whole) + cents.trim_end_matches('0'),
            None => written == digits(typed),
        };
        figures.iter().find(|(typed, plain)| typed.contains('.') && typed != plain && copied(typed)).map_or(number.to_string(), |(_, plain)| plain.clone())
    })
}

fn is_formula_part(c: char) -> bool {
    c.is_ascii_digit() || " .,+-*/%^()x\u{d7}\u{b7}\u{f7}\u{2212}\u{2013}".contains(c)
}

fn formulas(question: &str) -> Vec<&str> {
    question
        .split(|c: char| !is_formula_part(c))
        .map(|part| part.trim_matches(|c: char| !c.is_ascii_digit() && !"()-".contains(c)))
        .filter(|part| part.contains('(') && part.contains(')') && evaluate_expression(part).is_ok())
        .collect()
}

fn skeleton(expression: &str) -> String {
    let mut flat = String::new();
    let mut number = String::new();
    for c in decimal_commas(expression).chars().filter(|c| *c != ',').chain([' ']) {
        if c.is_ascii_digit() || c == '.' {
            number.push(c);
            continue;
        }
        let value = std::mem::take(&mut number);
        flat.push_str(&value.parse::<f64>().map_or(value, |value| value.to_string()));
        match c {
            ' ' | '(' | ')' => {}
            'x' | '\u{d7}' | '\u{b7}' => flat.push('*'),
            '\u{f7}' => flat.push('/'),
            '\u{2212}' | '\u{2013}' => flat.push('-'),
            '^' => flat.push_str("**"),
            other => flat.push(other),
        }
    }
    flat
}

fn part_of(part: &str, whole: &str) -> bool {
    let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit() || c == '.');
    part.len() > 2
        && whole.match_indices(part).any(|(start, _)| !digit(whole[..start].chars().last()) && !digit(whole[start + part.len()..].chars().next()))
}

fn with_brackets(expression: &str, question: &str) -> Option<String> {
    let given = skeleton(expression);
    let found = formulas(question);
    let same = found.iter().find(|formula| skeleton(formula) == given);
    let formula = same.or_else(|| found.first().filter(|formula| found.len() == 1 && part_of(&given, &skeleton(formula))))?;
    (evaluate_expression(expression).ok() != evaluate_expression(formula).ok()).then(|| formula.to_string())
}

fn half_of_day(chars: &[char]) -> Option<i64> {
    let mut rest = chars.iter().skip_while(|c| matches!(c, ' ' | '\u{a0}' | '\u{202f}')).map(char::to_ascii_lowercase).peekable();
    let half = match rest.next()? {
        'a' => 0,
        'p' => 1,
        _ => return None,
    };
    rest.next_if_eq(&'.');
    (rest.next()? == 'm' && !rest.next().is_some_and(char::is_alphanumeric)).then_some(half)
}

pub fn times(text: &str) -> Vec<i64> {
    let chars: Vec<char> = text.chars().collect();
    let digits = |from: usize| chars[from..].iter().take_while(|c| c.is_ascii_digit()).count();
    let number = |from: usize, count: usize| chars[from..from + count].iter().collect::<String>().parse::<i64>().unwrap_or(0);
    let mut found = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        let count = digits(index);
        if count == 0 {
            index += 1;
            continue;
        }
        let mut end = index + count;
        let fresh = index == 0 || !matches!(chars[index - 1], ':' | '.' | ',' | '-' | '/');
        let hour = if count <= 2 { number(index, count) } else { DAY };
        let mut minute = None;
        if chars.get(end) == Some(&':') && digits(end + 1) == 2 && chars.get(end + 3) != Some(&':') {
            minute = Some(number(end + 1, 2));
            end += 3;
        }
        let half = half_of_day(&chars[end..]);
        let hour = match half {
            Some(half) if (1..=12).contains(&hour) => hour % 12 + 12 * half,
            _ => hour,
        };
        if fresh && hour < 24 && minute.unwrap_or(0) < 60 && (minute.is_some() || half.is_some()) {
            found.push(60 * hour + minute.unwrap_or(0));
        }
        index = end;
    }
    found
}

fn dates(text: &str) -> Vec<(String, i64)> {
    text.split(|c: char| c.is_whitespace() || "?!,;()".contains(c))
        .filter_map(|word| {
            let word = word.trim_matches('.');
            let parts: Vec<i64> = word.split(['-', '.']).map(|part| part.parse().unwrap_or(-1)).collect();
            let &[first, month, last] = parts.as_slice() else { return None };
            let (year, day) = if word.contains('-') { (first, last) } else { (last, first) };
            let real = (1..=9999).contains(&year) && (1..=12).contains(&month) && day >= 1 && day <= tools::days_in_month(year, month);
            real.then(|| (word.to_string(), days_from_civil(year, month, day)))
        })
        .collect()
}

pub fn hours_and_minutes(minutes: i64) -> String {
    let unit = |count: i64, name: &str| format!("{count} {name}{}", if count == 1 { "" } else { "s" });
    match (minutes / 60, minutes % 60) {
        (0, rest) => unit(rest, "minute"),
        (hours, 0) => unit(hours, "hour"),
        (hours, rest) => format!("{} {}", unit(hours, "hour"), unit(rest, "minute")),
    }
}

pub fn length(minutes: i64) -> String {
    let spoken = hours_and_minutes(minutes);
    if minutes < 60 {
        return spoken;
    }
    format!("{minutes} minutes ({spoken})")
}

fn half_day(minutes: i64) -> String {
    format!("{}:{:02} {}", (minutes / 60 + 11) % 12 + 1, minutes % 60, if minutes < DAY / 2 { "AM" } else { "PM" })
}

fn clock(minutes: i64) -> String {
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}

fn span(question: &str) -> Option<(String, String)> {
    if let [(first, start), (second, end)] = dates(question).as_slice() {
        return Some((format!("from {first} to {second}"), format!("{} days", (end - start).abs())));
    }
    let (start, end) = period(question)?;
    Some((format!("from {} to {}", clock(start), clock(end)), length((end - start).rem_euclid(DAY))))
}

fn period(question: &str) -> Option<(i64, i64)> {
    let &[start, end] = times(question).as_slice() else { return None };
    let between = || question.trim_matches(|c: char| !c.is_ascii_digit()).split(|c: char| c.is_ascii_digit() || c == ':');
    if start < end || between().any(|words| UNTIL.iter().any(|word| padded(words).contains(word))) {
        return Some((start, end));
    }
    let subtracted = between().any(|words| ["-", "\u{2212}", "\u{2013}", "minus"].contains(&words.trim()));
    (!subtracted).then_some(if (end - start).rem_euclid(DAY) > DAY / 2 { (end, start) } else { (start, end) })
}

fn in_order(expression: &str, question: &str) -> Option<String> {
    let given = times(&expression.replace('.', ":"));
    let (start, end) = period(question)?;
    let known = |minutes: &i64| [start, end].iter().any(|time| (time - minutes) % (DAY / 2) == 0);
    (given.len() == 2 && given.iter().all(known)).then(|| format!("time_between({}, {})", clock(start), clock(end)))
}

pub fn corrected(call: &ToolCall, asked: &[String]) -> Option<ToolCall> {
    let question = asked.last()?;
    let mut better = call.clone();
    match call.name.as_str() {
        DATETIME_TOOL => {
            let place = call.arguments.iter().find_map(|(_, value)| value.as_str())?;
            if asked_about(place, asked) {
                return None;
            }
            better.arguments.clear();
        }
        CALCULATOR => {
            let expression = call.arguments.iter().find_map(|(_, value)| value.as_str())?;
            let (question, figures) = readable(question);
            let copied = with_figures(expression, &figures);
            let fixed = in_order(&copied, &question).or_else(|| with_brackets(&copied, &question)).or_else(|| (copied != expression).then_some(copied))?;
            better.arguments = vec![("expression".to_string(), Json::Str(fixed))];
        }
        _ => return None,
    }
    better.error = None;
    better.raw_arguments = None;
    Some(better)
}

pub fn completed(content: String, question: &str) -> String {
    let Some(Json::Object(mut fields)) = loads(&content) else { return content };
    let compares = padded(question);
    if !COMPARING.iter().any(|stem| compares.contains(stem)) {
        fields.retain(|(key, _)| key != DIFFERENCE);
    }
    let english = language([question].into_iter()) == Some("English");
    if let Some(place) = fields.iter().position(|(key, _)| english && key == "time") {
        if let Some(minutes) = fields[place].1.as_str().and_then(|time| times(time).first().copied()) {
            fields.insert(place + 1, ("time_12h".to_string(), Json::Str(half_day(minutes))));
        }
    }
    if let Some((label, length)) = span(question) {
        fields.push((label, Json::Str(length)));
    }
    dumps(&Json::Object(fields))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, key: &str, value: &str) -> ToolCall {
        ToolCall::new(name, vec![(key.to_string(), Json::str(value))])
    }

    fn fixed(name: &str, key: &str, value: &str, question: &str) -> Option<String> {
        corrected(&call(name, key, value), &[question.to_string()]).map(|call| call.arguments_json())
    }

    #[test]
    fn a_place_nobody_asked_about_is_dropped() {
        for question in ["What time is it?", "How late is it now?", "Wie viel Uhr haben wir?", "Welcher Tag ist heute?", "Quelle heure est-il ?", "¿Qué hora es?", "time?"] {
            for place in ["New York", "your_city", "Berlin", "now", "13:05", ""] {
                assert_eq!(fixed(DATETIME_TOOL, "place", place, question).as_deref(), Some("{}"), "{question} {place}");
            }
        }
        for (question, place) in [
            ("What time is it in New York?", "New York"),
            ("Wie spät ist es in Deutschland?", "Germany"),
            ("what time is it in bochum", "Bochum"),
            ("What time is it at the Eiffel Tower?", "Paris"),
            ("What time is it in Austin, Texas?", "Austin, Texas"),
            ("Hello. What time is it at the Statue of Liberty?", "New York"),
        ] {
            assert_eq!(fixed(DATETIME_TOOL, "place", place, question), None, "{question}");
        }
        assert_eq!(fixed(DATETIME_TOOL, "place", "you", "I sleep until 06:30. How long do I sleep?").as_deref(), Some("{}"));
        let chat = ["I fly to Japan tomorrow.".to_string(), "What time is it there?".to_string()];
        assert_eq!(corrected(&call(DATETIME_TOOL, "place", "Japan"), &chat), None);
    }

    #[test]
    fn lost_brackets_come_back_from_the_question() {
        for (question, expression, whole) in [
            ("Calculate (125 + 375) * 12 / 5 - 250", "125 + 375 * 12 / 5 - 250", "(125 + 375) * 12 / 5 - 250"),
            ("What is (17 * 23 + 4) / 5?", "17 * 23 + 4", "(17 * 23 + 4) / 5"),
            ("Was ist 3 × (4 + 5)?", "3 * 4 + 5", "3 × (4 + 5)"),
        ] {
            let wanted = tools::dumps(&Json::object(vec![("expression", Json::str(whole))]));
            assert_eq!(fixed(CALCULATOR, "expression", expression, question), Some(wanted), "{question}");
        }
        for (question, expression) in [
            ("Calculate (125 + 375) * 12", "(125 + 375) * 12"),
            ("What is 3 + 4 * 2?", "3 + 4"),
            ("What is (1 + 2) * 3 and (4 + 5) * 6?", "4 + 5"),
            ("What is (17 + 3) * 2?", "7 + 3"),
            ("I have 3 (three) apples", "3 * 2"),
        ] {
            assert_eq!(fixed(CALCULATOR, "expression", expression, question), None, "{question}");
        }
        assert_eq!(fixed(CALCULATOR, "expression", "3 + 4 * 17.5", "Was ist (3 + 4) * 17,5?").as_deref(), Some(r#"{"expression": "(3 + 4) * 17.5"}"#));
        assert_eq!(fixed(CALCULATOR, "expression", "1250.5 - 250 * 2", "Berechne (1.250,50 - 250) * 2").as_deref(), Some(r#"{"expression": "(1250.50 - 250) * 2"}"#));
        for (given, question, wanted) in [
            ("5.09450 - 104 / 3", "Berechne (5.094,50 - 104) / 3", Some("(5094.50 - 104) / 3")),
            ("19% * 3.636", "Wie viel sind 19 % von 3.636,00 Euro?", Some("19% * 3636.00")),
            ("7.817.90 * 0.07", "Wie viel sind 7 % von 7.817,90 Euro?", Some("7817.90 * 0.07")),
            ("7.000 * 0.07", "Was sind 7 % von 7.000 Euro?", Some("7000 * 0.07")),
            ("1.250 * 2", "What is 1.250 * 2?", None),
            ("0.125 * 8", "Was ist 0.125 * 8?", None),
            ("12.50 * 2 + 1250", "Was ist 12,50 * 2 + 1.250 €?", None),
            ("0.035 * 900", "Was sind 3,5 % von 900 Euro?", None),
        ] {
            let wanted = wanted.map(|text| format!("{{\"expression\": \"{text}\"}}"));
            assert_eq!(fixed(CALCULATOR, "expression", given, question), wanted, "{question}");
        }
    }

    #[test]
    fn clock_times_are_read_in_every_usual_form() {
        assert_eq!(times("from 14:35 to 17:10"), [875, 1030]);
        assert_eq!(times("7:30 am until 4:15 p.m."), [450, 975]);
        assert_eq!(times("It ends at 4:15 pm. How long? Or at 4:15pm, 5 PM"), [975, 975, 1020]);
        assert_eq!(times("12 am, 12 pm, 12:05 AM"), [0, 720, 5]);
        assert_eq!(times("um 8:05 Uhr"), [485]);
        assert!(times("I am 12, at 25:00 or 3:5, 10:20:30, 2026-12-01 and 7 amps").is_empty());
    }

    #[test]
    fn times_are_put_in_the_order_of_the_question() {
        let between = |start: &str, end: &str| Some(format!("{{\"expression\": \"time_between({start}, {end})\"}}"));
        assert_eq!(fixed(CALCULATOR, "expression", "17:10 - 14:35", "It leaves at 14:35 and arrives at 17:10."), between("14:35", "17:10"));
        assert_eq!(fixed(CALCULATOR, "expression", "7:30 - 4:15", "From 7:30 am to 4:15 pm?"), between("07:30", "16:15"));
        assert_eq!(fixed(CALCULATOR, "expression", "23:00 - 06:30", "I sleep from 23:00 to 06:30."), between("23:00", "06:30"));
        assert_eq!(fixed(CALCULATOR, "expression", "4.10 - 2.45", "From 2:45 PM to 4:10 PM."), between("14:45", "16:10"));
        assert_eq!(fixed(CALCULATOR, "expression", "9:00 - 8:00", "It leaves at 14:35 and arrives at 17:10."), None);
        assert_eq!(fixed(CALCULATOR, "expression", "17:10 - 14:35", "What is 17:10 - 14:35?"), None);
        assert_eq!(fixed(CALCULATOR, "expression", "9:00 - 17:00", "Open 9:00 - 17:00, how long?"), between("09:00", "17:00"));
    }

    #[test]
    fn spans_between_two_dates_or_times_are_counted() {
        let pair = |label: &str, value: &str| Some((label.to_string(), value.to_string()));
        assert_eq!(span("How many days are between 2026-03-01 and 2026-12-24?"), pair("from 2026-03-01 to 2026-12-24", "298 days"));
        assert_eq!(span("Tage vom 16.12.2026 bis 01.01.2027."), pair("from 16.12.2026 to 01.01.2027", "16 days"));
        assert_eq!(span("How long is it from 23:15 to 06:30?"), pair("from 23:15 to 06:30", "435 minutes (7 hours 15 minutes)"));
        assert_eq!(span("from 13:05 to 13:50"), pair("from 13:05 to 13:50", "45 minutes"));
        assert_eq!(span("What day is 2026-12-24?"), None);
        assert_eq!(span("2026-13-01 and 2026-02-30"), None);
    }
    #[test]
    fn the_later_time_may_come_first() {
        let length = |question: &str| span(question).map(|(_, length)| length);
        for question in ["My meeting ended at 16:30 and started at 15:45. How long was it?", "Das Treffen endete um 16:30 und begann um 15:45."] {
            assert_eq!(length(question).as_deref(), Some("45 minutes"), "{question}");
        }
        assert_eq!(length("Wie lange dauert eine Schicht von 22:00 bis 06:00?").as_deref(), Some("480 minutes (8 hours)"));
        assert_eq!(length("How long is it from 10:00 to 09:00?").as_deref(), Some("1380 minutes (23 hours)"));
        assert!(asked_about("New York, NY", &["what time is it in nyc?".to_string()]));
    }

    #[test]
    fn clock_results_fit_the_question() {
        let result = r#"{"date": "2026-12-17", "time": "02:46", "compared with the user": "8 hours ahead"}"#;
        let shown = |question: &str| completed(result.to_string(), question);
        assert_eq!(shown("What time is it in Tokyo?"), r#"{"date": "2026-12-17", "time": "02:46", "time_12h": "2:46 AM"}"#);
        assert_eq!(shown("Wie spät ist es in Tokio?"), r#"{"date": "2026-12-17", "time": "02:46"}"#);
        assert_eq!(shown("Wie groß ist der Zeitunterschied zu Tokio?"), result);
        assert_eq!(shown("Wie lange von 08:30 bis 17:15?"), r#"{"date": "2026-12-17", "time": "02:46", "from 08:30 to 17:15": "525 minutes (8 hours 45 minutes)"}"#);
        assert_eq!(completed("plain text".into(), "What time is it?"), "plain text");
        assert_eq!([0, 59, 720, 721, 1439].map(half_day), ["12:00 AM", "12:59 AM", "12:00 PM", "12:01 PM", "11:59 PM"]);
    }
}
