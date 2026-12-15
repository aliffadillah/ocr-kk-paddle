//! Tests of `port.rs`.

use super::*;

fn nik(text: &str) -> (String, bool) {
    clean_nik(text.into()).unwrap()
}

fn dob(text: &str) -> (String, bool) {
    clean_dob(text.into()).unwrap()
}

fn matches(nik: &str, dob: &str) -> bool {
    dob_matches_nik(nik.into(), dob.into()).unwrap()
}

#[test]
fn patterns_compile() {
    assert!(NON_DIGIT.is_match("a"));
    assert!(DOB.is_match("01-02-1990"));
    assert!(ONE_DIGIT.is_match("7"));
}

#[test]
fn nik_is_cleaned_and_counted() {
    assert_eq!(nik("33O3O527O684OOO1"), ("3303052706840001".into(), true));
    assert_eq!(nik("12 34"), ("1234".into(), false));
    assert_eq!(parse_nik("1234".into()), Ok(None));
    let fifteen = Some("133030527068400".to_owned());
    assert_eq!(parse_nik("NIK 33030527068400".into()), Ok(fifteen));
}

#[test]
fn dob_is_formatted_and_checked() {
    assert_eq!(dob("27/06/1984"), ("27-06-1984".into(), true));
    assert_eq!(dob("27061984"), ("27-06-1984".into(), true));
    assert_eq!(dob("32-13-1984"), ("32-13-1984".into(), false));
    assert_eq!(dob("  abc \u{1f}"), ("abc".into(), false));
    assert_eq!(parse_dob("abc".into()), Ok(None));
    let found = Some("13-04-1984".to_owned());
    assert_eq!(parse_dob("lahir 13.04.1984".into()), Ok(found));
}

#[test]
fn dob_is_matched_against_nik() {
    assert!(matches("3303052706840001", "27-06-1984"));
    // A woman: day + 40.
    assert!(matches("3404085304840001", "13-04-1984"));
    assert!(!matches("3303052706840001", "27-06-1985"));
    assert!(!matches("short", "27-06-1984"));
}

#[test]
fn int_follows_python() {
    assert_eq!(py_int(" 5"), Some(5));
    assert_eq!(py_int("-5"), Some(-5));
    assert_eq!(py_int("+7"), Some(7));
    assert_eq!(py_int("1_"), None);
    assert_eq!(py_int(""), None);
    assert_eq!(py_int("\u{1c}1"), None);
    assert_eq!(py_int("\u{0663}\u{0661}"), Some(31));
    assert_eq!(py_int("\u{1d7d9}"), Some(1));
}
