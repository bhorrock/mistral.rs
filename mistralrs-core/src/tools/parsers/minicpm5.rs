//! MiniCPM5 XML function calls (no outer tool_call wrapper).
//! Keep argument values as strings: ToolCallMatcher applies the tool schema.
use crate::tools::xml_schema::{without_value_limits, XmlSchemaGrammars};
use candle_core::Result;
use llguidance::api::TopLevelGrammar;
use serde_json::{json, Map, Value};

use super::{ToolCallFormat, ToolFormatParser};
use crate::Tool;

pub(super) const PREFIX: &str = "<function";
pub(super) const OPEN: &str = "<function name=\"";
const CLOSE: &str = "</function>";
const PARAM: &str = "<param name=\"";
const PARAM_CLOSE: &str = "</param>";
const CDATA_OPEN: &str = "<![CDATA[";
/// Width of the llguidance rule parameter that records which arguments were written.
const MAX_ANY_ORDER_ARGS: usize = 64;

pub struct MiniCpm5Parser;

impl ToolFormatParser for MiniCpm5Parser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains(OPEN)
            || text
                .rfind(PREFIX)
                .is_some_and(|pos| OPEN.starts_with(&text[pos..]))
    }

    fn format(&self) -> ToolCallFormat {
        ToolCallFormat::MiniCpm5
    }

    fn parse(&self, message: &str) -> Result<Option<String>> {
        Ok(extract(message).map(|(calls, _)| Value::Array(calls).to_string()))
    }

    fn tool_call_grammar(&self, tools: &[Tool], text: &str) -> TopLevelGrammar {
        grammar(tools, if text.ends_with(PREFIX) { 1 } else { 0 })
    }

    fn required_tool_call_grammar(&self, tools: &[Tool]) -> TopLevelGrammar {
        grammar(tools, 2)
    }
}

// Strictly scan one attribute and closing tag; do not interpret XML entities
// or nested tags as executable calls. CDATA is consumed before looking for tags.
fn attribute(text: &str) -> Option<(&str, &str)> {
    let (name, rest) = text.split_once("\">")?;
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return None;
    }
    Some((name, rest))
}

fn is_container(schema: &Value) -> bool {
    matches!(
        schema.get("type").and_then(Value::as_str),
        Some("array" | "object")
    )
}

fn function(text: &str) -> Option<(Value, &str)> {
    let (name, mut rest) = attribute(text.strip_prefix(OPEN)?)?;
    let mut args = Map::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix(CLOSE) {
            return Some((json!({"name": name, "arguments": args}), after));
        }
        let (key, value) = attribute(rest.strip_prefix(PARAM)?)?;
        let (value, after) = if let Some(cdata) = value.strip_prefix(CDATA_OPEN) {
            let (value, next) = cdata.split_once("]]>")?;
            (value, next.strip_prefix(PARAM_CLOSE)?)
        } else {
            let (value, next) = value.split_once(PARAM_CLOSE)?;
            // Raw code may hold `<`, but one of our own tags means that a closing tag is missing.
            if [PARAM, OPEN, CLOSE].iter().any(|tag| value.contains(tag)) {
                return None;
            }
            (value, next)
        };
        if args
            .insert(key.into(), Value::String(value.into()))
            .is_some()
        {
            return None;
        }
        rest = after;
    }
}

/// Extract all complete calls and preserve surrounding assistant content.
/// An incomplete or malformed call invalidates the batch, rather than
/// executing an earlier subset or interpreting tags inside a CDATA value.
pub(in crate::tools) fn extract(message: &str) -> Option<(Vec<Value>, String)> {
    let mut rest = message;
    let mut calls = Vec::new();
    let mut content = String::new();
    while let Some(pos) = rest.find(OPEN) {
        content.push_str(&rest[..pos]);
        let (call, after) = function(&rest[pos..])?;
        calls.push(call);
        rest = after;
    }
    if calls.is_empty()
        || rest
            .rfind(PREFIX)
            .is_some_and(|pos| OPEN.starts_with(&rest[pos..]))
    {
        return None;
    }
    content.push_str(rest);
    Some((calls, content))
}

pub(in crate::tools) fn more_calls_possible(text: &str) -> bool {
    let Some(pos) = text.rfind(CLOSE) else {
        return false;
    };
    let tail = text[pos + CLOSE.len()..].trim_start();
    tail.is_empty() || OPEN.starts_with(tail) || tail.starts_with(OPEN)
}

fn literal(value: &str) -> String {
    serde_json::to_string(value).expect("JSON string")
}

/// Accept each argument at most once in any order, closing only once every required one is present.
fn args_rule(name: &str, required: &[String], optional: &[String]) -> String {
    let mut rule = format!("{name}::_: \"\"");
    if !required.is_empty() {
        rule.push_str(&format!(" %if is_ones([0:{}])", required.len()));
    }
    for (bit, param) in required.iter().chain(optional).enumerate() {
        rule.push_str(&format!(
            "\n  | {param} {name}::set_bit({bit}) %if bit_clear({bit})"
        ));
    }
    rule
}

/// Any `<` that does not start one of `reserved`, spelled out because the lexer cannot backtrack.
fn raw_lt_rule(reserved: &[&str]) -> String {
    let escape = |ch: char| match ch {
        '/' | '[' => format!("\\{ch}"),
        _ => ch.to_string(),
    };
    let first = reserved
        .iter()
        .filter_map(|tag| tag.chars().nth(1))
        .map(escape)
        .collect::<String>();
    let mut alternatives = vec![format!(r#""<" /[^{first}]/"#)];
    for tag in reserved {
        for (idx, next) in tag.char_indices().skip(2) {
            alternatives.push(format!(r#""{}" /[^{}]/"#, &tag[..idx], escape(next)));
        }
    }
    alternatives.join(" | ")
}

fn grammar(tools: &[Tool], prefix_mode: u8) -> TopLevelGrammar {
    let mut values = XmlSchemaGrammars::default();
    let mut rules = Vec::new();
    let mut branches = Vec::new();
    for (i, tool) in tools.iter().enumerate() {
        let branch = format!("minicpm5_call_{i}");
        let name = literal(&format!("{}\">", tool.function.name));
        let value_function = without_value_limits(&tool.function);
        let mut required = Vec::new();
        let mut optional = Vec::new();
        let schema = tool.function.parameters.as_ref();
        let required_keys = schema
            .and_then(|s| s.get("required"))
            .and_then(Value::as_array);
        if let Some(properties) = schema
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object)
        {
            for (j, (key, property)) in properties.iter().enumerate() {
                let rule = format!("param_{i}_{j}");
                let value = values.value_rule(
                    &format!("xml_value_{i}_{j}"),
                    key,
                    &value_function,
                    "value?",
                );
                let value = if value.starts_with('@') && is_container(property) {
                    format!(r#"({value} | "<![CDATA[" {value} "]]>")"#)
                } else {
                    value
                };
                rules.push(format!(
                    "{rule}: WS? \"<param\" {} {value} \"</param>\"",
                    literal(&format!(" name=\"{key}\">"))
                ));
                if required_keys.is_some_and(|keys| keys.iter().any(|k| k.as_str() == Some(key))) {
                    required.push(rule);
                } else {
                    optional.push(rule);
                }
            }
        }
        let count = required.len() + optional.len();
        let args = if schema.is_none_or(|s| !s.get("properties").is_some_and(Value::is_object)) {
            // Schema-less tools can accept arbitrary named arguments.
            "generic_param*".to_owned()
        } else if count == 0 {
            String::new()
        } else if count <= MAX_ANY_ORDER_ARGS {
            let args = format!("args_{i}");
            rules.push(args_rule(&args, &required, &optional));
            format!("{args}::0x0")
        } else {
            required.extend(optional.iter().map(|rule| format!("{rule}?")));
            required.join(" ")
        };
        rules.push(format!("{branch}: {name} {args} WS? \"</function>\""));
        branches.push(branch);
    }
    if branches.is_empty() {
        branches.push("generic_call".into());
    }
    let prefix = literal(PREFIX);
    let attr = literal(" name=\"");
    let initial = match prefix_mode {
        2 => format!("{prefix} {attr} "),
        1 => format!("{attr} "),
        _ => String::new(),
    };
    let lark = format!(
        r#"start: {initial}minicpm5_call (WS? {prefix} {attr} minicpm5_call)*
minicpm5_call: {}
{}
generic_call: NAME "\">" generic_param* WS? "</function>"
generic_param: WS? "<param" " name=\"" NAME "\">" value? "</param>"
NAME: /[a-zA-Z0-9_.-]+/
value: CDATA | (TEXT | raw_lt_first) (TEXT | raw_lt)*
raw_lt_first: {}
raw_lt: {}
TEXT: /[^<]+/
CDATA: /<!\[CDATA\[(?:[^\]]|\]>|\]+[^\]>])*\]*\]\]>/
WS: /[ \t\r\n]+/
"#,
        branches.join(" | "),
        rules.join("\n"),
        raw_lt_rule(&[PARAM_CLOSE, CDATA_OPEN]),
        raw_lt_rule(&[PARAM_CLOSE]),
    );
    values.finish(lark)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct GreedyEnv {
        trie: toktrie::TokTrie,
    }
    impl toktrie::TokenizerEnv for GreedyEnv {
        fn tok_trie(&self) -> &toktrie::TokTrie {
            &self.trie
        }
        fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<toktrie::TokenId> {
            self.trie.greedy_tokenize(bytes)
        }
        fn tokenize_is_canonical(&self) -> bool {
            false
        }
    }

    #[test]
    fn grammar_accepts_native_special_tokens_and_parallel_calls() {
        use mistralrs_mcp::{Function, ToolType};
        use std::sync::Arc;
        let tools = vec![crate::Tool {
            tp: ToolType::Function,
            function: Function {
                name: "lookup".into(),
                description: None,
                strict: Some(true),
                parameters: Some(
                    serde_json::from_value(json!({
                        "type": "object", "properties": {"channel": {"type": "integer","minimum":1,"maximum":8}},
                        "required": ["channel"]
                    }))
                    .unwrap(),
                ),
            },
        }];
        let mut bytes = (0u8..=127).map(|b| vec![b]).collect::<Vec<_>>();
        let eos = u32::try_from(bytes.len()).unwrap();
        for tag in ["<eos>", "<function", "</function>", "<param", "</param>"] {
            let mut marked = vec![toktrie::TokTrie::SPECIAL_TOKEN_MARKER];
            marked.extend_from_slice(tag.as_bytes());
            bytes.push(marked);
        }
        let trie = toktrie::TokTrie::from(
            &toktrie::TokRxInfo::new(u32::try_from(bytes.len()).unwrap(), eos),
            &bytes,
        );
        let env: toktrie::TokEnv = Arc::new(GreedyEnv { trie: trie.clone() });
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let mut grammar = MiniCpm5Parser.required_tool_call_grammar(&tools);
        super::super::specialize_tool_call_grammar(&mut grammar, &trie);
        let mut matcher = llguidance::Matcher::new(factory.create_parser(grammar));
        for _ in 0..2 {
            for segment in [
                "<function",
                " name=\"lookup\">",
                "<param",
                " name=\"channel\">7",
                "</param>",
                "</function>",
            ] {
                let tokens = match trie.get_special_token(segment) {
                    Some(id) => vec![id],
                    None => trie.greedy_tokenize(segment.as_bytes()),
                };
                for token in tokens {
                    assert!(
                        matcher.compute_mask().unwrap().is_allowed(token),
                        "rejected {segment}: {token}"
                    );
                    matcher.consume_token(token).unwrap();
                }
            }
            assert!(matcher.compute_mask().unwrap().is_allowed(eos));
        }
        let mut continuation = MiniCpm5Parser.tool_call_grammar(&tools, PREFIX);
        super::super::specialize_tool_call_grammar(&mut continuation, &trie);
        factory.create_parser(continuation).unwrap();
    }

    fn accepts(tool: &crate::Tool, call: &str) -> bool {
        let mut bytes = (0u8..=127).map(|b| vec![b]).collect::<Vec<_>>();
        let eos = u32::try_from(bytes.len()).unwrap();
        bytes.push(Vec::new());
        let trie = toktrie::TokTrie::from(&toktrie::TokRxInfo::new(eos + 1, eos), &bytes);
        let env: toktrie::TokEnv = std::sync::Arc::new(GreedyEnv { trie: trie.clone() });
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let grammar = MiniCpm5Parser.required_tool_call_grammar(std::slice::from_ref(tool));
        let mut matcher = llguidance::Matcher::new(factory.create_parser(grammar));
        for token in trie.greedy_tokenize(call.as_bytes()) {
            if !matcher.compute_mask().unwrap().is_allowed(token) {
                return false;
            }
            matcher.consume_token(token).unwrap();
        }
        matcher.is_accepting().unwrap()
    }

    fn tool_with(properties: Value, required: Value, strict: bool) -> crate::Tool {
        serde_json::from_value(json!({
            "type": "function",
            "function": {
                "name": "drive",
                "strict": strict,
                "parameters": {"type": "object", "properties": properties, "required": required}
            }
        }))
        .unwrap()
    }

    fn call_with(names: &[&str]) -> String {
        let params = names
            .iter()
            .map(|name| format!("<param name=\"{name}\">1</param>"))
            .collect::<String>();
        format!("<function name=\"drive\">{params}</function>")
    }

    #[test]
    fn grammar_accepts_arguments_in_any_order() {
        let integer = json!({"type": "integer"});
        for strict in [false, true] {
            let tool = tool_with(
                json!({"speed": integer, "a": integer, "b": integer, "mode": integer}),
                json!(["a", "b"]),
                strict,
            );
            for names in [
                &["a", "b"][..],
                &["b", "a"],
                &["speed", "a", "b"],
                &["mode", "b", "speed", "a"],
                &["a", "b", "mode", "speed"],
            ] {
                assert!(accepts(&tool, &call_with(names)), "{strict} {names:?}");
            }
            for names in [
                &[][..],
                &["a"],
                &["mode", "speed", "b"],
                &["a", "b", "a"],
                &["a", "b", "mode", "mode"],
                &["a", "b", "other"],
            ] {
                assert!(!accepts(&tool, &call_with(names)), "{strict} {names:?}");
            }
        }
    }

    #[test]
    fn grammar_allows_raw_code_values() {
        for strict in [false, true] {
            let tool = tool_with(json!({"code": {"type": "string"}}), json!([]), strict);
            for code in [
                "if 1 < 2 and True:\n    print('a & b')",
                "x << 2",
                "a<b></b></p></pre> &amp;",
                "<!DOCTYPE html><!-- c -->",
                "<![if x]> <![CDATA[ y ]]>",
            ] {
                let call = format!(
                    r#"<function name="drive"><param name="code">{code}</param></function>"#
                );
                assert!(accepts(&tool, &call), "{strict} {code}");
                assert_eq!(extract(&call).unwrap().0[0]["arguments"]["code"], code);
            }
        }
    }

    #[test]
    fn strict_grammar_guides_lists_and_objects() {
        let coordinate = json!({"type": "number", "minimum": -1, "maximum": 1});
        let properties = json!({
            "sensors": {"type": "array", "minItems": 1, "uniqueItems": true,
                "items": {"type": "string", "enum": ["light", "R&D <x>"]}},
            "position": {"type": "object", "required": ["x", "y"], "additionalProperties": false,
                "properties": {"x": coordinate, "y": coordinate}}
        });
        let strict = tool_with(properties.clone(), json!([]), true);
        let call = |name: &str, value: &str| {
            format!("<function name=\"drive\"><param name=\"{name}\">{value}</param></function>")
        };
        for (name, value) in [
            ("sensors", r#"["light"]"#),
            ("sensors", r#"["light", "R&D <x>"]"#),
            ("sensors", r#"<![CDATA[["light"]]]>"#),
            ("position", r#"{"x": 0.0, "y": -0.5}"#),
            ("position", r#"{"x":0,"y":1}"#),
        ] {
            let text = call(name, value);
            assert!(accepts(&strict, &text), "{value}");
            let (calls, _) = extract(&text).unwrap();
            let raw = calls[0]["arguments"][name].as_str().unwrap();
            let parsed = serde_json::from_str::<Value>(raw).unwrap();
            assert!(parsed.is_array() || parsed.is_object(), "{raw}");
        }
        for (name, value) in [
            ("sensors", "['light']"),
            ("sensors", "light"),
            ("position", "{'x': 0.0, 'y': 0.0}"),
            ("position", r#"{"x": 0.0}"#),
            ("position", r#"{"x": 0, "y": "far"}"#),
        ] {
            assert!(!accepts(&strict, &call(name, value)), "{value}");
        }
        let relaxed = tool_with(properties, json!([]), false);
        assert!(accepts(&relaxed, &call("sensors", "['light']")));
    }

    #[test]
    fn strict_mode_rejects_out_of_range_values_instead_of_changing_them() {
        let tool = tool_with(
            json!({
                "distance": {"type": "number", "exclusiveMinimum": 0, "maximum": 5},
                "level": {"type": "integer", "minimum": 1, "maximum": 5},
                "direction": {"type": "string", "enum": ["forward", "back"]},
                "position": {"type": "object", "required": ["x"],
                    "properties": {"x": {"type": "number", "maximum": 1}}},
                "sensors": {"type": "array", "minItems": 1,
                    "items": {"type": "string", "enum": ["light"]}}
            }),
            json!([]),
            true,
        );
        for (name, value, valid) in [
            ("distance", "2.5", true),
            ("distance", "50", false),
            ("distance", "0", false),
            ("level", "3", true),
            ("level", "2.5", false),
            ("direction", "back", true),
            ("direction", "up", false),
            ("position", r#"{"x": 0.5}"#, true),
            ("position", r#"{"x": 5}"#, false),
            ("sensors", r#"["light"]"#, true),
            ("sensors", r#"["sound"]"#, false),
            ("sensors", "[]", false),
        ] {
            let text = format!(
                "<function name=\"drive\"><param name=\"{name}\">{value}</param></function>"
            );
            assert!(accepts(&tool, &text), "{name} {value}");
            let (calls, _) = extract(&text).unwrap();
            let raw = calls[0]["arguments"][name].as_str().unwrap();
            let argument =
                crate::tools::xml_schema::coerce_strict_xml_value(raw, name, &tool.function);
            let arguments = json!({ name: argument }).to_string();
            let result = tool.function.validate_strict_arguments(&arguments);
            assert_eq!(result.is_ok(), valid, "{arguments} {result:?}");
        }
    }

    #[test]
    fn grammar_handles_optional_only_empty_and_very_wide_tools() {
        let integer = json!({"type": "integer"});
        let optional = tool_with(json!({"x": integer, "y": integer}), json!([]), true);
        for names in [&[][..], &["y"], &["y", "x"]] {
            assert!(accepts(&optional, &call_with(names)), "{names:?}");
        }
        let empty = tool_with(json!({}), json!([]), true);
        assert!(accepts(&empty, &call_with(&[])));
        assert!(!accepts(&empty, &call_with(&["x"])));

        for count in [MAX_ANY_ORDER_ARGS, MAX_ANY_ORDER_ARGS + 1] {
            let names = (0..count).map(|i| format!("p{i}")).collect::<Vec<_>>();
            let properties = names
                .iter()
                .map(|name| (name.clone(), integer.clone()))
                .collect::<Map<_, _>>();
            let wide = tool_with(properties.into(), json!(names), false);
            let mut names = names.iter().map(String::as_str).collect::<Vec<_>>();
            assert!(accepts(&wide, &call_with(&names)), "{count}");
            names.reverse();
            assert_eq!(
                accepts(&wide, &call_with(&names)),
                count <= MAX_ANY_ORDER_ARGS
            );
        }
    }

    #[test]
    fn calls_and_cdata() {
        let message = r#"Before <function name="search"><param name="q"><![CDATA[a </function> <function name="fake"> & b]]></param></function>
<function name="battery"></function> after"#;
        let (calls, content) = extract(message).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[0]["arguments"]["q"],
            r#"a </function> <function name="fake"> & b"#
        );
        assert_eq!(calls[1]["arguments"], json!({}));
        assert_eq!(content, "Before \n after");
    }

    #[test]
    fn incomplete_and_duplicate_are_not_calls() {
        assert!(extract(r#"<function name="battery"></function><function name="x">"#).is_none());
        assert!(extract(
            r#"<function name="x"><param name="a">1</param><param name="a">2</param></function>"#
        )
        .is_none());
        assert!(extract(
            r#"<function name="x"><param name="a"><![CDATA[unfinished</param></function>"#
        )
        .is_none());
    }

    #[test]
    fn no_call_and_empty_argument() {
        assert!(extract("ordinary assistant answer").is_none());
        assert_eq!(
            extract(r#"<function name="x"><param name="a"></param></function>"#)
                .unwrap()
                .0[0]["arguments"]["a"],
            ""
        );
    }

    #[test]
    fn continuation_prefix_and_required_format() {
        assert!(MiniCpm5Parser.could_be_tool_call(OPEN));
        assert!(more_calls_possible(r#"<function name="x"></function>"#));
        assert!(!more_calls_possible(
            r#"<function name="x"></function>Done"#
        ));
        assert!(MiniCpm5Parser.required_tool_call_grammar(&[]).grammars[0]
            .lark_grammar
            .as_ref()
            .unwrap()
            .starts_with("start: \"<function"));
        assert!(MiniCpm5Parser.tool_call_grammar(&[], OPEN).grammars[0]
            .lark_grammar
            .as_ref()
            .unwrap()
            .starts_with("start: minicpm5_call"));
    }
}
