use std::time::{SystemTime, UNIX_EPOCH};

pub const BASE_SYSTEM: &str = "You are a friendly, helpful assistant. Answer the user's question and explain the important details.";
pub const DATE_NOTE: &str = "The date below is only for reference.";
pub const DATE_LINE: &str = "Current date: {date} ({weekday}), time {time}";
pub const FILLED_PREFIX: &str = "Current date: ";
pub const WEEKDAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

pub fn default_system() -> String {
    format!("{BASE_SYSTEM} {DATE_NOTE}\n{DATE_LINE}")
}

pub fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let month_index = (month + 9) % 12;
    let day_of_year = (153 * month_index + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Now {
    pub seconds: i64,
    pub offset: i64,
}

impl Now {
    pub fn read() -> Self {
        let seconds = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
        Self { seconds, offset: local_offset(seconds) }
    }

    pub fn local_seconds(&self) -> i64 {
        self.seconds + 60 * self.offset
    }

    pub fn moment(&self) -> Moment {
        Moment::from_unix(self.local_seconds())
    }
}

#[cfg(windows)]
fn local_offset(_seconds: i64) -> i64 {
    #[repr(C)]
    struct TimeZone {
        bias: i32,
        standard_name: [u16; 32],
        standard_date: [u16; 8],
        standard_bias: i32,
        daylight_name: [u16; 32],
        daylight_date: [u16; 8],
        daylight_bias: i32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetTimeZoneInformation(zone: *mut TimeZone) -> u32;
    }
    const STANDARD: u32 = 1;
    const DAYLIGHT: u32 = 2;
    const INVALID: u32 = u32::MAX;
    let mut zone: TimeZone = unsafe { std::mem::zeroed() };
    let extra = match unsafe { GetTimeZoneInformation(&mut zone) } {
        INVALID => return 0,
        DAYLIGHT => zone.daylight_bias,
        STANDARD => zone.standard_bias,
        _ => 0,
    };
    -i64::from(zone.bias + extra)
}

#[cfg(unix)]
fn local_offset(seconds: i64) -> i64 {
    let mut fields: libc::tm = unsafe { std::mem::zeroed() };
    let time = seconds as libc::time_t;
    if unsafe { libc::localtime_r(&time, &mut fields) }.is_null() {
        return 0;
    }
    fields.tm_gmtoff as i64 / 60
}

#[cfg(not(any(windows, unix)))]
fn local_offset(_seconds: i64) -> i64 {
    0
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
pub(crate) fn seconds_at(year: i64, month: i64, day: i64, hour: i64, minute: i64) -> i64 {
    days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60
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
        assert_eq!(filled, format!("{BASE_SYSTEM} {DATE_NOTE}\nCurrent date: 2026-12-02 (Wednesday), time 14:05"));
        let own = format!("{}\nCurrent date: 2026-12-03 (Thursday), time 09:30", default_system());
        assert!(!fill_date(&own, &now).contains("{date}"));
        assert_eq!(without_date(&default_system()), BASE_SYSTEM);
        assert_eq!(without_date(&format!("Be brief.\n{DATE_LINE}")), "Be brief.");
    }

    #[test]
    fn the_local_time_is_the_shifted_utc_time() {
        let now = Now { seconds: 1_796_472_648, offset: -90 };
        assert_eq!(now.moment(), Moment::from_unix(1_796_472_648 - 5_400));
        let real = Now::read();
        assert!(real.seconds > 1_700_000_000 && real.offset.abs() <= 14 * 60);
    }
}
