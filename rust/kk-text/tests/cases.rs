//! `cases.jsonl` holds what the Python original returned for 3,560 inputs, recorded
//! before it was removed. Every one must still give the same answer.

use kk_text::port::{clean_dob, clean_nik, dob_matches_nik, parse_dob, parse_nik};
use serde_json::{Value, json};

fn pair((text, valid): (String, bool)) -> Value {
    json!({ "$tuple": [text, valid] })
}

#[test]
fn recorded_cases_still_match() {
    let recorded = include_str!("../cases.jsonl");
    let mut checked = 0;
    for line in recorded.lines() {
        let case: Value = serde_json::from_str(line).expect("a JSON line");
        let arg = |i: usize| {
            case["args"][i]
                .as_str()
                .expect("a string argument")
                .to_owned()
        };
        let actual = match case["fn"].as_str().expect("a function name") {
            "clean_nik" => pair(clean_nik(arg(0)).unwrap()),
            "clean_dob" => pair(clean_dob(arg(0)).unwrap()),
            "parse_nik" => json!(parse_nik(arg(0)).unwrap()),
            "parse_dob" => json!(parse_dob(arg(0)).unwrap()),
            "dob_matches_nik" => json!(dob_matches_nik(arg(0), arg(1)).unwrap()),
            other => panic!("unknown function {other}"),
        };
        assert_eq!(actual, case["ok"], "{line}");
        checked += 1;
    }
    assert_eq!(checked, 3560);
}
