use std::time::{SystemTime, UNIX_EPOCH};

pub const BASE_SYSTEM: &str = "You are a friendly, helpful assistant. Answer the user's question directly and keep small talk short.";
pub const DATE_NOTE: &str = "The date below is only for reference.";
pub const DATE_LINE: &str = "Current date: {date} ({weekday}), time {time} UTC";
pub const FILLED_PREFIX: &str = "Current date: ";
pub const WEEKDAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

pub fn default_system() -> String {
    format!("{BASE_SYSTEM} {DATE_NOTE}\n{DATE_LINE}")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moment {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub weekday: usize,
}

pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

impl Moment {
    pub fn from_unix(seconds: i64) -> Self {
        let days = seconds.div_euclid(86_400);
        let rest = seconds.rem_euclid(86_400);
        let (year, month, day) = civil_from_days(days);
        Self {
            year,
            month,
            day,
            hour: (rest / 3600) as u32,
            minute: ((rest % 3600) / 60) as u32,
            weekday: (days + 3).rem_euclid(7) as usize,
        }
    }

    pub fn now() -> Self {
        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
        Self::from_unix(seconds)
    }

    pub fn date(&self) -> String {
        format!("{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }

    pub fn time(&self) -> String {
        format!("{:02}:{:02}", self.hour, self.minute)
    }

    pub fn weekday_name(&self) -> &'static str {
        WEEKDAYS[self.weekday]
    }
}

pub fn date_line(now: &Moment) -> String {
    DATE_LINE
        .replace("{date}", &now.date())
        .replace("{weekday}", now.weekday_name())
        .replace("{time}", &now.time())
}

pub fn fill_date(text: &str, now: &Moment) -> String {
    if !text.contains(DATE_LINE) {
        return text.to_string();
    }
    if text.split('\n').any(|line| line.starts_with(FILLED_PREFIX) && line != DATE_LINE) {
        return text.split('\n').filter(|line| *line != DATE_LINE).collect::<Vec<_>>().join("\n");
    }
    text.replace(DATE_LINE, &date_line(now))
}

pub fn without_date(text: &str) -> String {
    text.replace(&format!(" {DATE_NOTE}\n{DATE_LINE}"), "").replace(&format!("\n{DATE_LINE}"), "").replace(DATE_LINE, "").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moments_match_known_dates() {
        let moment = Moment::from_unix(1_796_472_648);
        assert_eq!(moment.date(), "2026-12-05");
        assert_eq!(moment.weekday_name(), "Saturday");
        let epoch = Moment::from_unix(0);
        assert_eq!((epoch.date(), epoch.weekday_name()), ("1970-01-01".to_string(), "Thursday"));
    }

    #[test]
    fn the_date_line_is_filled_once() {
        let now = Moment { year: 2026, month: 12, day: 2, hour: 14, minute: 5, weekday: 2 };
        let filled = fill_date(&default_system(), &now);
        assert_eq!(filled, format!("{BASE_SYSTEM} {DATE_NOTE}\nCurrent date: 2026-12-02 (Wednesday), time 14:05 UTC"));
        let own = format!("{}\nCurrent date: 2026-12-03 (Thursday), time 09:30 UTC", default_system());
        assert!(!fill_date(&own, &now).contains("{date}"));
        assert_eq!(without_date(&default_system()), BASE_SYSTEM);
        assert_eq!(without_date(&format!("Be brief.\n{DATE_LINE}")), "Be brief.");
    }
}
