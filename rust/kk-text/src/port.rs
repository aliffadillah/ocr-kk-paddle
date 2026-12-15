//! The Rust port of the text functions of `server.py`: cleaning and validating the NIK and
//! birth-date strings the OCR returns.
//!
//! Strings are handled by code point, as Python does. `\d` and `\D` are Unicode-aware in both
//! Python's `re` (on `str`) and the `regex` crate.

#![forbid(unsafe_code)]

use std::sync::LazyLock;

use regex::Regex;

static NON_DIGIT: LazyLock<Regex> = LazyLock::new(|| compile(r"\D"));
static DOB: LazyLock<Regex> = LazyLock::new(|| compile(r"(\d{2})\D?(\d{2})\D?(\d{4})"));
static ONE_DIGIT: LazyLock<Regex> = LazyLock::new(|| compile(r"^\d$"));

fn compile(pattern: &str) -> Regex {
    // INFALLIBLE: the patterns are literals in this file, checked by the tests below.
    Regex::new(pattern).expect("literal pattern")
}

/// `FIX` in `server.py`: letters the OCR confuses with digits, and the digit for each.
const FIX_FROM: &str = "OoQDIl|iZSsBGT";
const FIX_TO: &[u8] = b"00001111255867";

/// `text.translate(FIX)`.
fn translate(text: &str) -> String {
    let fix = |c| {
        FIX_FROM
            .chars()
            .position(|from| from == c)
            .map(|i| char::from(FIX_TO[i]))
    };
    text.chars().map(|c| fix(c).unwrap_or(c)).collect()
}

/// `str.isspace` for one character: Rust's `White_Space` plus the four separators
/// U+001C to U+001F, which Python counts and Rust does not.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn is_digit(c: char) -> bool {
    let mut buf = [0u8; 4];
    ONE_DIGIT.is_match(c.encode_utf8(&mut buf))
}

/// The value of a Unicode decimal digit (category Nd). Such digits come in runs of ten
/// starting at zero, so the value is the distance from the start of the run, modulo ten.
fn digit_value(c: char) -> Option<i64> {
    if !is_digit(c) {
        return None;
    }
    let run = (0..u32::from(c))
        .rev()
        .map_while(char::from_u32)
        .take_while(|&p| is_digit(p));
    Some(i64::try_from(run.count() % 10).unwrap_or(0))
}

/// `int(text)` for a `str` of at most two characters, which is all the callers pass:
/// surrounding whitespace, an optional sign, then decimal digits (an underscore is never
/// valid in so short a string). `None` where Python raises `ValueError`.
fn py_int(text: &str) -> Option<i64> {
    // `int()` skips `White_Space` only: unlike `str.strip()`, not U+001C to U+001F.
    let body = text.trim();
    let (negative, digits) = match body.chars().next()? {
        '-' => (true, &body[1..]),
        '+' => (false, &body[1..]),
        _ => (false, body),
    };
    let value = digits
        .chars()
        .try_fold(0i64, |acc, c| Some(acc * 10 + digit_value(c)?))?;
    (!digits.is_empty()).then_some(if negative { -value } else { value })
}

/// `text[start:end]` by code point, for non-negative bounds.
fn slice(text: &str, start: usize, end: usize) -> String {
    text.chars()
        .skip(start)
        .take(end.saturating_sub(start))
        .collect()
}

/// `text[-n:]` by code point.
fn tail(text: &str, n: usize) -> String {
    let len = text.chars().count();
    text.chars().skip(len.saturating_sub(n)).collect()
}

/// Port of `clean_nik` (`server.py:143`): the digits of the text, and whether there are
/// exactly sixteen.
pub fn clean_nik(text: String) -> Result<(String, bool), String> {
    let translated = translate(&text);
    let digits = NON_DIGIT.replace_all(&translated, "").into_owned();
    let valid = digits.chars().count() == 16;
    Ok((digits, valid))
}

/// Port of `clean_dob` (`server.py:149`): the date as `DD-MM-YYYY`, and whether day and
/// month are in range. Without a date in the text: the stripped text and `false`.
pub fn clean_dob(text: String) -> Result<(String, bool), String> {
    let translated = translate(&text);
    let Some(found) = DOB.captures(&translated) else {
        return Ok((translated.trim_matches(is_py_space).to_owned(), false));
    };
    let (day, month, year) = (&found[1], &found[2], &found[3]);
    let in_range = |text: &str, max: i64| py_int(text).is_some_and(|v| (1..=max).contains(&v));
    let valid = in_range(day, 31) && in_range(month, 12);
    Ok((format!("{day}-{month}-{year}"), valid))
}

/// Port of `dob_matches_nik` (`server.py:159`): NIK digits 7 to 12 are `DDMMYY`, with 40
/// added to the day for women. Anything that does not parse is `false`.
pub fn dob_matches_nik(nik: String, dob: String) -> Result<bool, String> {
    let (Some(mut day), Some(month)) = (py_int(&slice(&nik, 6, 8)), py_int(&slice(&nik, 8, 10)))
    else {
        return Ok(false);
    };
    let year = slice(&nik, 10, 12);
    if day > 40 {
        day -= 40;
    }
    let expected = format!("{day:02}-{month:02}-{}", tail(&dob, 4));
    Ok(dob == expected && tail(&dob, 2) == year)
}

/// Port of `parse_nik` (`server.py:212`): the digits when there are at least fourteen.
pub fn parse_nik(text: String) -> Result<Option<String>, String> {
    let (digits, _) = clean_nik(text)?;
    Ok((digits.chars().count() >= 14).then_some(digits))
}

/// Port of `parse_dob` (`server.py:217`): the cleaned date when the text holds one.
pub fn parse_dob(text: String) -> Result<Option<String>, String> {
    if !DOB.is_match(&translate(&text)) {
        return Ok(None);
    }
    Ok(Some(clean_dob(text)?.0))
}

#[cfg(test)]
#[path = "port_tests.rs"]
mod tests;
