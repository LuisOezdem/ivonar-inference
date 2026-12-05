from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

BASE_SYSTEM = "Your name is Ivonar. Give a helpful answer to what the user writes."
DATE_LINE = "Current date: {date} ({weekday}), time {time} UTC"
DEFAULT_SYSTEM = BASE_SYSTEM + "\n" + DATE_LINE
FILLED_PREFIX = "Current date: "
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(now: datetime | None) -> datetime:
    moment = utc_now() if now is None else now
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def date_fields(now: datetime | None = None) -> dict[str, str]:
    moment = _utc(now)
    return {
        "date": moment.strftime("%Y-%m-%d"),
        "weekday": WEEKDAYS[moment.weekday()],
        "time_utc": moment.strftime("%H:%M"),
    }


def date_line(now: datetime | None = None) -> str:
    fields = date_fields(now)
    return DATE_LINE.format(date=fields["date"], weekday=fields["weekday"], time=fields["time_utc"])


def fill_date(text: str, now: datetime | None = None) -> str:
    if DATE_LINE not in text:
        return text
    lines = text.split("\n")
    if any(line.startswith(FILLED_PREFIX) and line != DATE_LINE for line in lines):
        return "\n".join(line for line in lines if line != DATE_LINE)
    return text.replace(DATE_LINE, date_line(now))


def without_date(text: str) -> str:
    return text.replace("\n" + DATE_LINE, "").replace(DATE_LINE, "").strip()
