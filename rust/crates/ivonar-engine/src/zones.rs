use crate::clock::{days_from_civil, Moment};

const TABLE: &str = include_str!("zones.txt");
const SHORTEST_PART: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Switch {
    month: i64,
    week: i64,
    day: i64,
    minutes: i64,
}

impl Switch {
    fn parse(text: &str) -> Option<Self> {
        let mut parts = text.split('.').map(|part| part.parse::<i64>().ok());
        Some(Self { month: parts.next()??, week: parts.next()??, day: parts.next()??, minutes: parts.next()?? })
    }

    fn seconds(&self, year: i64, offset: i64) -> i64 {
        let first = days_from_civil(year, self.month, 1);
        let following = if self.month == 12 { days_from_civil(year + 1, 1, 1) } else { days_from_civil(year, self.month + 1, 1) };
        let mut day = first + (self.day - (first + 4)).rem_euclid(7) + 7 * (self.week - 1);
        while day >= following {
            day -= 7;
        }
        day * 86_400 + 60 * (self.minutes - offset)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zone {
    standard: i64,
    summer: Option<(i64, Switch, Switch)>,
}

impl Zone {
    fn parse(text: &str) -> Option<Self> {
        let mut parts = text.split(' ');
        let standard = parts.next()?.parse().ok()?;
        let summer = match parts.next() {
            Some(offset) => Some((offset.parse().ok()?, Switch::parse(parts.next()?)?, Switch::parse(parts.next()?)?)),
            None => None,
        };
        Some(Self { standard, summer })
    }

    pub fn offset(&self, seconds: i64) -> i64 {
        let Some((summer, start, end)) = self.summer else { return self.standard };
        let year = Moment::from_unix(seconds + 60 * self.standard).year;
        let (start, end) = (start.seconds(year, self.standard), end.seconds(year, summer));
        let inside = if start < end { start <= seconds && seconds < end } else { start <= seconds || seconds < end };
        if inside {
            summer
        } else {
            self.standard
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Place {
    One(Zone),
    Several(Vec<(&'static str, Zone)>),
}

fn folded(text: &str, other: impl Fn(char) -> char) -> String {
    let mut plain = String::with_capacity(text.len());
    for c in text.chars().flat_map(char::to_lowercase) {
        match c {
            'a'..='z' | '0'..='9' | '+' => plain.push(c),
            'à'..='å' | 'ā' | 'ă' | 'ą' => plain.push('a'),
            'ç' | 'ć' | 'č' => plain.push('c'),
            'è'..='ë' | 'ē' | 'ę' | 'ě' => plain.push('e'),
            'ì'..='ï' | 'ī' | 'ı' => plain.push('i'),
            'ł' => plain.push('l'),
            'ñ' | 'ń' => plain.push('n'),
            'ò'..='ö' | 'ø' | 'ō' | 'ő' => plain.push('o'),
            'ś' | 'š' | 'ş' => plain.push('s'),
            'ù'..='ü' | 'ū' | 'ű' => plain.push('u'),
            'ý' | 'ÿ' => plain.push('y'),
            'ź' | 'ż' | 'ž' => plain.push('z'),
            'ß' => plain.push_str("ss"),
            'æ' => plain.push_str("ae"),
            'œ' => plain.push_str("oe"),
            '\u{300}'..='\u{36f}' => {}
            _ => plain.push(other(c)),
        }
    }
    plain.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) fn fold(text: &str) -> String {
    folded(text, |_| ' ')
}

pub(crate) fn fold_letters(text: &str) -> String {
    folded(text, |c| if c.is_alphanumeric() { c } else { ' ' })
}

fn entries() -> impl Iterator<Item = (&'static str, &'static str)> {
    TABLE.lines().filter_map(|line| line.split_once('\t'))
}

fn place(head: &'static str) -> Option<Place> {
    match head.strip_prefix('*') {
        None => Zone::parse(head).map(Place::One),
        Some(cities) => {
            let zones = cities.split('|').filter_map(|city| match named(&fold(city)) {
                Some(Place::One(zone)) => Some((city, zone)),
                _ => None,
            });
            Some(Place::Several(zones.collect()))
        }
    }
}

fn named(name: &str) -> Option<Place> {
    entries().find(|(_, names)| names.split(',').any(|known| known == name)).and_then(|(head, _)| place(head))
}

pub(crate) fn mentioned(text: &str) -> Option<Place> {
    let padded = format!(" {text} ");
    entries()
        .flat_map(|(head, names)| names.split(',').map(move |name| (head, name)))
        .filter(|(_, name)| name.len() >= SHORTEST_PART && padded.contains(&format!(" {name} ")))
        .max_by_key(|(_, name)| name.len())
        .and_then(|(head, _)| place(head))
}

pub fn find(text: &str) -> Option<Place> {
    let whole = fold(text);
    let parts: Vec<Place> = text.split([',', '/', '(']).rev().filter_map(|part| named(&fold(part))).collect();
    let single = parts.iter().find(|place| matches!(place, Place::One(_))).or(parts.first());
    named(&whole).or_else(|| single.cloned()).or_else(|| mentioned(&whole))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::seconds_at;

    fn offset(name: &str, seconds: i64) -> i64 {
        match find(name) {
            Some(Place::One(zone)) => zone.offset(seconds),
            other => panic!("{name}: {other:?}"),
        }
    }

    #[test]
    fn every_line_of_the_table_is_readable() {
        for (head, names) in entries() {
            assert!(place(head).is_some(), "{head}");
            for name in names.split(',') {
                assert_eq!(fold(name), name);
                assert!(named(name).is_some(), "{name}");
            }
        }
        let count = entries().flat_map(|(_, names)| names.split(',')).count();
        let distinct: std::collections::HashSet<&str> = entries().flat_map(|(_, names)| names.split(',')).collect();
        assert_eq!(count, distinct.len());
    }

    #[test]
    fn offsets_follow_winter_and_summer_time() {
        let winter = seconds_at(2026, 12, 16, 13, 23);
        let summer = seconds_at(2026, 7, 1, 12, 0);
        for (name, cold, warm) in [
            ("Berlin", 60, 120),
            ("New York", -300, -240),
            ("London", 0, 60),
            ("Dublin", 0, 60),
            ("Sydney", 660, 600),
            ("Santiago", -180, -240),
            ("Tokyo", 540, 540),
            ("India", 330, 330),
            ("Nepal", 345, 345),
            ("Vancouver", -420, -420),
            ("Calgary", -360, -360),
            ("Winnipeg", -300, -300),
            ("Havana", -240, -240),
            ("Casablanca", 0, 0),
            ("UTC", 0, 0),
        ] {
            assert_eq!((offset(name, winter), offset(name, summer)), (cold, warm), "{name}");
        }
    }

    #[test]
    fn offsets_change_at_the_exact_minute() {
        let spring = seconds_at(2026, 3, 29, 1, 0);
        assert_eq!((offset("Berlin", spring - 1), offset("Berlin", spring)), (60, 120));
        let autumn = seconds_at(2026, 10, 25, 1, 0);
        assert_eq!((offset("Berlin", autumn - 1), offset("Berlin", autumn)), (120, 60));
        let april = seconds_at(2027, 4, 3, 16, 0);
        assert_eq!((offset("Sydney", april - 1), offset("Sydney", april)), (660, 600));
    }

    #[test]
    fn places_are_found_in_several_languages_and_spellings() {
        let berlin = find("Berlin");
        assert!(berlin.is_some());
        for name in ["Deutschland", "Germany", "Allemagne", "Alemania", "Germania", "Alemanha", "München", "muenchen", "Munich, Germany", "Europe/Berlin", "Frankfurt am Main", "Köln"] {
            assert_eq!(find(name), berlin, "{name}");
        }
        assert_eq!(find("São Paulo"), find("sao paulo"));
        assert_eq!(find("America/New_York"), find("NYC"));
        assert_eq!(find("Atlantis"), None);
        assert_eq!(find(""), None);
    }

    #[test]
    fn wide_countries_list_several_cities() {
        let Some(Place::Several(cities)) = find("USA") else { panic!("the USA span several zones") };
        assert_eq!(cities.iter().map(|(city, _)| *city).collect::<Vec<_>>(), ["New York", "Chicago", "Denver", "Los Angeles"]);
        assert_eq!(find("Vereinigte Staaten"), find("United States"));
    }
}
