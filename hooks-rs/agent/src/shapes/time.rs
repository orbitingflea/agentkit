use std::time::{SystemTime, UNIX_EPOCH};

pub fn epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub fn iso_time(ms: i64) -> String {
    let secs = ms.div_euclid(1000);
    let millis = ms.rem_euclid(1000);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hour = sod / 3600;
    let minute = (sod % 3600) / 60;
    let second = sod % 60;

    let z = days + 719_468;
    let quad_century = z.div_euclid(146_097);
    let doe = (z - quad_century * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + quad_century * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

fn is_leap_year(year: i64) -> bool {
    (year.rem_euclid(4) == 0 && year.rem_euclid(100) != 0) || year.rem_euclid(400) == 0
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let quad_century = y.div_euclid(400);
    let yoe = (y - quad_century * 400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    quad_century * 146_097 + (doe as i64) - 719_468
}

fn parse_ascii_digits_u32(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(bytes).ok()?.parse::<u32>().ok()
}

/// Parses ISO 8601 date/time strings into signed UTC epoch milliseconds (matching ECMAScript `Date.parse`
/// for ISO timestamps, including pre-1970 dates).
pub fn parse_iso_date_ms(raw: &str) -> Option<i64> {
    let b = raw.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut pos: usize;
    let year: i64 = if b[0] == b'+' || b[0] == b'-' {
        if b.len() < 7 {
            return None;
        }
        let sign = if b[0] == b'-' { -1i64 } else { 1i64 };
        let mag = parse_ascii_digits_u32(&b[1..7])? as i64;
        if sign < 0 && mag == 0 {
            return None;
        }
        pos = 7;
        sign * mag
    } else {
        if b.len() < 4 {
            return None;
        }
        pos = 4;
        parse_ascii_digits_u32(&b[0..4])? as i64
    };

    let mut month = 1u32;
    let mut day = 1u32;
    if pos < b.len() && b[pos] == b'-' {
        if pos + 3 > b.len() {
            return None;
        }
        month = parse_ascii_digits_u32(&b[pos + 1..pos + 3])?;
        if !(1..=12).contains(&month) {
            return None;
        }
        pos += 3;
        if pos < b.len() && b[pos] == b'-' {
            if pos + 3 > b.len() {
                return None;
            }
            day = parse_ascii_digits_u32(&b[pos + 1..pos + 3])?;
            let max_day = days_in_month(year, month);
            if day < 1 || day > max_day {
                return None;
            }
            pos += 3;
        }
    }

    if pos == b.len() {
        // Date-only ISO strings are UTC in ECMAScript.
        let days = days_from_civil(year, month, day);
        return days.checked_mul(86_400_000);
    }

    if !matches!(b[pos], b'T' | b't' | b' ') {
        return None;
    }
    pos += 1;
    // HH:mm
    if pos + 5 > b.len() || b[pos + 2] != b':' {
        return None;
    }
    let hour = parse_ascii_digits_u32(&b[pos..pos + 2])?;
    let minute = parse_ascii_digits_u32(&b[pos + 3..pos + 5])?;
    if hour > 24 || minute > 59 {
        return None;
    }
    pos += 5;

    let mut second = 0u32;
    let mut millis = 0u32;
    let mut frac_nonzero = false;
    if pos < b.len() && b[pos] == b':' {
        if pos + 3 > b.len() {
            return None;
        }
        second = parse_ascii_digits_u32(&b[pos + 1..pos + 3])?;
        if second > 59 {
            return None;
        }
        pos += 3;
        if pos < b.len() && b[pos] == b'.' {
            pos += 1;
            let frac_start = pos;
            while pos < b.len() && b[pos].is_ascii_digit() {
                pos += 1;
            }
            if pos == frac_start {
                return None;
            }
            let frac = &b[frac_start..pos];
            frac_nonzero = frac.iter().any(|&d| d != b'0');
            let mut m = 0u32;
            for idx in 0..3 {
                let digit = frac.get(idx).map_or(0, |&d| (d - b'0') as u32);
                m = m * 10 + digit;
            }
            millis = m;
        }
    }

    if hour == 24 && (minute != 0 || second != 0 || millis != 0 || frac_nonzero) {
        return None;
    }

    let tz_offset_ms: Option<i64> = if pos == b.len() {
        None
    } else if matches!(b[pos], b'Z' | b'z') {
        pos += 1;
        if pos != b.len() {
            return None;
        }
        Some(0)
    } else if b[pos] == b'+' || b[pos] == b'-' {
        let sign = if b[pos] == b'-' { -1i64 } else { 1i64 };
        pos += 1;
        let (tz_h, tz_m) = if pos + 5 == b.len() && b[pos + 2] == b':' {
            (
                parse_ascii_digits_u32(&b[pos..pos + 2])?,
                parse_ascii_digits_u32(&b[pos + 3..pos + 5])?,
            )
        } else if pos + 4 == b.len() {
            (
                parse_ascii_digits_u32(&b[pos..pos + 2])?,
                parse_ascii_digits_u32(&b[pos + 2..pos + 4])?,
            )
        } else {
            return None;
        };
        if tz_h > 23 || tz_m > 59 {
            return None;
        }
        Some(sign * ((tz_h as i64) * 60 + (tz_m as i64)) * 60_000)
    } else {
        return None;
    };

    if let Some(offset_ms) = tz_offset_ms {
        let days = days_from_civil(year, month, day);
        let sod_ms = (hour as i64) * 3_600_000
            + (minute as i64) * 60_000
            + (second as i64) * 1_000
            + (millis as i64);
        days.checked_mul(86_400_000)?
            .checked_add(sod_ms)?
            .checked_sub(offset_ms)
    } else {
        // Date-time without timezone is local time in ECMAScript.
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        tm.tm_year = i32::try_from(year - 1900).ok()?;
        tm.tm_mon = (month as i32) - 1;
        tm.tm_mday = day as i32;
        tm.tm_hour = hour as i32;
        tm.tm_min = minute as i32;
        tm.tm_sec = second as i32;
        tm.tm_wday = -1;
        tm.tm_isdst = -1;
        let secs = unsafe { libc::mktime(&mut tm) };
        if secs == -1 && tm.tm_wday == -1 {
            return None;
        }
        (secs as i64).checked_mul(1000)?.checked_add(millis as i64)
    }
}
