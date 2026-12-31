use axum::response::{IntoResponse, Sse};
use futures::StreamExt;
use mistralrs_core::{
    streaming_test_utils::{empty_state, fixtures, for_each_chunking, Fixture},
    ChatCompletionChunkResponse, ChunkChoice, Delta, Response,
};
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::mpsc;

use crate::{
    anthropic, chat_completion, responses::OpenResponsesStreamer, streaming::StreamOutcomeHandle,
    types::SharedMistralRsState,
};

mod termination;

#[derive(Clone, Copy, Debug)]
enum Api {
    Completions,
    Chat,
    Responses,
    Messages,
}

fn chunk(api: Api, delta: Delta, finish: Option<&str>) -> Response {
    use mistralrs_core::{CompletionChunkChoice, CompletionChunkResponse};
    let finish_reason = finish.map(str::to_owned);
    if matches!(api, Api::Completions) {
        return Response::CompletionChunk(CompletionChunkResponse {
            id: "cmpl-test".into(),
            model: "test".into(),
            created: 0,
            object: "text_completion".into(),
            system_fingerprint: "local".into(),
            usage: None,
            adapter_generation: None,
            choices: vec![CompletionChunkChoice {
                text: delta.content.unwrap_or_default(),
                logprobs: None,
                index: 0,
                finish_reason,
            }],
        });
    }
    Response::Chunk(ChatCompletionChunkResponse {
        id: "chatcmpl-test".into(),
        choices: vec![ChunkChoice {
            index: 0,
            delta,
            finish_reason,
            stop_sequence: None,
            logprobs: None,
        }],
        created: 0,
        model: "test".into(),
        object: "chat.completion.chunk".into(),
        system_fingerprint: "local".into(),
        usage: None,
        adapter_generation: None,
        session_id: None,
    })
}

fn streamer(
    api: Api,
    rx: mpsc::Receiver<Response>,
    state: SharedMistralRsState,
    outcome: Option<StreamOutcomeHandle>,
) -> axum::response::Response {
    match api {
        Api::Completions => {
            crate::completions::create_streamer_with_outcome(rx, state, None, None, outcome)
                .into_response()
        }
        Api::Chat => chat_completion::create_streamer_with_outcome(rx, state, None, None, outcome)
            .into_response(),
        Api::Messages => anthropic::create_streamer(rx, state, outcome, false).into_response(),
        Api::Responses => Sse::new(OpenResponsesStreamer::new(
            rx,
            state,
            "resp_test".into(),
            "test".into(),
            None,
            false,
            None,
            Default::default(),
            outcome,
        ))
        .into_response(),
    }
}

async fn wire(api: Api, case: &Fixture) -> Vec<Vec<u8>> {
    let (tx, rx) = mpsc::channel(case.deltas.len());
    let reason = if case.calls.is_empty() {
        "stop"
    } else {
        "tool_calls"
    };
    for (index, delta) in case.deltas.iter().enumerate() {
        let last = index + 1 == case.deltas.len();
        tx.try_send(chunk(api, delta.clone(), last.then_some(reason)))
            .unwrap();
    }
    drop(tx);
    body_frames(streamer(api, rx, Arc::new(empty_state()), None)).await
}

async fn body_frames(response: axum::response::Response) -> Vec<Vec<u8>> {
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    let mut body = response.into_body().into_data_stream();
    let mut frames = Vec::new();
    while let Some(bytes) = body.next().await {
        frames.push(bytes.unwrap().to_vec());
    }
    frames
}

// A transport read can end inside a UTF-8 code point or either newline of the SSE separator.
fn read_prefix(chunks: &[&[u8]], context: &str, mut emit: impl FnMut(&str, &str)) -> bool {
    let mut pending = Vec::new();
    let mut event = String::new();
    let mut data = String::new();
    for chunk in chunks {
        for part in chunk.split_inclusive(|b| *b == b'\n') {
            pending.extend_from_slice(part);
            if !pending.ends_with(b"\n") {
                continue;
            }
            let line = std::str::from_utf8(&pending).unwrap_or_else(|e| panic!("{context}: {e}"));
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if let Some(payload) = data.strip_suffix('\n') {
                    emit(&event, payload);
                }
                data.clear();
                event.clear();
            } else if let Some((key, value)) = line.split_once(':') {
                let value = value.strip_prefix(' ').unwrap_or(value);
                match key {
                    "event" => event = value.to_owned(),
                    "data" => {
                        data.push_str(value);
                        data.push('\n');
                    }
                    _ => {}
                }
            }
            pending.clear();
        }
    }
    pending.is_empty() && data.is_empty() && event.is_empty()
}

fn read_events(chunks: &[&[u8]], context: &str, emit: impl FnMut(&str, &str)) {
    assert!(
        read_prefix(chunks, context, emit),
        "{context}: truncated SSE"
    );
}

fn events(frames: &[Vec<u8>], label: &str) -> Vec<(String, String)> {
    // Check the entire event sequence before decoding identical JSON payloads once.
    let mut expected = Vec::new();
    let native: Vec<_> = frames.iter().map(Vec::as_slice).collect();
    read_events(&native, label, |name, data| {
        expected.push((name.to_owned(), data.to_owned()))
    });
    let bytes = frames.concat();
    for_each_chunking(
        &bytes,
        |_| true,
        |chunks, schedule| {
            let context = format!("{label} wire {schedule}");
            let mut index = 0;
            read_events(chunks, &context, |name, data| {
                let Some((event, payload)) = expected.get(index) else {
                    panic!("{context}: unexpected event {index}")
                };
                assert_eq!(name, event, "{context}: event {index}");
                assert_eq!(data, payload, "{context}: data {index}");
                index += 1;
            });
            assert_eq!(index, expected.len(), "{context}: missing events");
        },
    );
    expected
}

#[derive(Debug, Default)]
struct Output {
    text: String,
    reasoning: String,
    calls: Vec<(String, Value)>,
}

fn string<'a>(v: &'a Value, key: &str, context: &str) -> &'a str {
    v[key]
        .as_str()
        .unwrap_or_else(|| panic!("{context}: missing {key} in {v}"))
}

fn arguments(raw: &str, context: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|e| panic!("{context}: {e} in {raw}"))
}

fn chat(events: &[Value], context: &str) -> Output {
    let mut out = Output::default();
    let mut calls: Vec<(String, String, String)> = Vec::new();
    for (i, event) in events.iter().enumerate() {
        assert_eq!(
            event["choices"].as_array().expect(context).len(),
            1,
            "{context}"
        );
        let choice = &event["choices"][0];
        assert_eq!(choice["index"], 0, "{context}");
        let delta = &choice["delta"];
        out.text
            .push_str(delta["content"].as_str().unwrap_or_default());
        out.reasoning
            .push_str(delta["reasoning_content"].as_str().unwrap_or_default());
        if let Some(parts) = delta["tool_calls"].as_array() {
            for call in parts {
                let index = call["index"].as_u64().expect(context) as usize;
                if index == calls.len() {
                    calls.push((
                        string(call, "id", context).into(),
                        string(&call["function"], "name", context).into(),
                        String::new(),
                    ));
                }
                let (id, _, raw) = calls.get_mut(index).expect(context);
                if let Some(next) = call["id"].as_str() {
                    assert_eq!(next, id, "{context}");
                }
                raw.push_str(string(&call["function"], "arguments", context));
            }
        }
        if i + 1 == events.len() {
            assert_eq!(
                choice["finish_reason"],
                if calls.is_empty() {
                    "stop"
                } else {
                    "tool_calls"
                },
                "{context}"
            );
        } else {
            assert!(choice["finish_reason"].is_null(), "{context}");
        }
    }
    for (_, name, raw) in calls {
        out.calls.push((name, arguments(&raw, context)));
    }
    out
}

fn messages(events: &[Value], context: &str) -> Output {
    let mut out = Output::default();
    let mut index = 0;
    let mut tool = None;
    let mut raw = String::new();
    assert_eq!(events[0]["type"], "message_start", "{context}");
    assert_eq!(events.last().unwrap()["type"], "message_stop", "{context}");
    assert_eq!(
        events[events.len() - 2]["type"],
        "message_delta",
        "{context}"
    );
    for event in &events[1..events.len() - 1] {
        if event["type"] == "message_delta" {
            let reason = if out.calls.is_empty() {
                "end_turn"
            } else {
                "tool_use"
            };
            assert_eq!(event["delta"]["stop_reason"], reason, "{context}");
            continue;
        }
        assert_eq!(event["index"], index, "{context}");
        match string(event, "type", context) {
            "content_block_start" => {
                let block = &event["content_block"];
                if block["type"] == "tool_use" {
                    tool = Some(string(block, "name", context).to_owned());
                }
            }
            "content_block_delta" => {
                let delta = &event["delta"];
                match string(delta, "type", context) {
                    "thinking_delta" => out.reasoning.push_str(string(delta, "thinking", context)),
                    "text_delta" => out.text.push_str(string(delta, "text", context)),
                    "input_json_delta" => raw.push_str(string(delta, "partial_json", context)),
                    "signature_delta" => {}
                    _ => panic!("{context}: {delta}"),
                }
            }
            "content_block_stop" => {
                if let Some(name) = tool.take() {
                    out.calls.push((name, arguments(&raw, context)));
                    raw.clear();
                }
                index += 1;
            }
            _ => panic!("{context}: {event}"),
        }
    }
    assert!(tool.is_none() && raw.is_empty(), "{context}");
    out
}

fn responses(events: &[Value], context: &str) -> Output {
    let mut out = Output::default();
    let mut calls = std::collections::BTreeMap::new();
    let mut done = std::collections::HashSet::new();
    assert_eq!(events[0]["type"], "response.created", "{context}");
    let last = events.last().unwrap();
    assert_eq!(last["type"], "response.completed", "{context}");
    for (n, event) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], n, "{context}");
        let index = || event["output_index"].as_u64().expect(context);
        match string(event, "type", context) {
            "response.reasoning_text.delta" => {
                out.reasoning.push_str(string(event, "delta", context))
            }
            "response.reasoning_text.done" => assert_eq!(event["text"], out.reasoning, "{context}"),
            "response.output_text.delta" => out.text.push_str(string(event, "delta", context)),
            "response.content_part.done" => {
                assert_eq!(event["part"]["text"], out.text, "{context}")
            }
            "response.output_item.added" if event["item"]["type"] == "function_call" => {
                let item = &event["item"];
                let call = (
                    string(item, "call_id", context),
                    string(item, "name", context),
                    String::new(),
                );
                assert!(calls.insert(index(), call).is_none(), "{context}");
            }
            "response.function_call_arguments.delta" => {
                let (id, _, raw) = calls.get_mut(&index()).expect(context);
                assert_eq!(event["call_id"], *id, "{context}");
                raw.push_str(string(event, "delta", context));
            }
            "response.function_call_arguments.done" => {
                let (id, _, raw) = calls.get(&index()).expect(context);
                assert_eq!(event["call_id"], *id, "{context}");
                assert_eq!(&event["arguments"], raw, "{context}");
                assert!(done.insert(index()), "{context}: duplicate call completion");
            }
            "response.output_item.done" => {
                let items = last["response"]["output"].as_array().expect(context);
                assert!(
                    items.contains(&event["item"]),
                    "{context}: completed item missing or changed"
                );
            }
            _ => {}
        }
    }
    assert_eq!(done.len(), calls.len(), "{context}: incomplete calls");
    for (_, name, raw) in calls.into_values() {
        out.calls.push((name.to_owned(), arguments(&raw, context)));
    }
    let response = &last["response"];
    assert_eq!(
        response["output_text"].as_str().unwrap_or_default(),
        out.text,
        "{context}"
    );
    assert_eq!(
        response["reasoning"].as_str().unwrap_or_default(),
        out.reasoning,
        "{context}"
    );
    let completed: Vec<_> = response["output"]
        .as_array()
        .expect(context)
        .iter()
        .filter(|item| item["type"] == "function_call")
        .map(|item| {
            (
                string(item, "name", context).to_owned(),
                arguments(string(item, "arguments", context), context),
            )
        })
        .collect();
    assert_eq!(completed, out.calls, "{context}");
    out
}

async fn collect(api: Api, fixture: &Fixture) -> Vec<Value> {
    let context = format!("{api:?} {}", fixture.label);
    let frames = wire(api, fixture).await;
    decode(api, &frames, &context)
}

fn decode(api: Api, frames: &[Vec<u8>], context: &str) -> Vec<Value> {
    let mut records = events(frames, context);
    if !matches!(api, Api::Messages) {
        assert_eq!(
            records.pop(),
            Some((String::new(), "[DONE]".to_owned())),
            "{context}"
        );
    }
    records
        .iter()
        .map(|(name, data)| {
            let value: Value =
                serde_json::from_str(data).unwrap_or_else(|e| panic!("{context}: {data} {e}"));
            if matches!(api, Api::Chat | Api::Completions) {
                assert!(name.is_empty(), "{context}");
            } else {
                assert_eq!(&value["type"], name, "{context}");
            }
            value
        })
        .collect()
}

async fn check(api: Api, fixture: &Fixture) {
    let context = format!("{api:?} {}", fixture.label);
    let parsed = collect(api, fixture).await;
    let output = match api {
        Api::Completions => {
            let mut output = Output::default();
            for (i, event) in parsed.iter().enumerate() {
                let choice = &event["choices"][0];
                let reason = (i + 1 == parsed.len()).then_some("stop");
                assert_eq!(choice["finish_reason"].as_str(), reason, "{context}");
                output.text.push_str(string(choice, "text", &context));
            }
            output
        }
        Api::Chat => chat(&parsed, &context),
        Api::Messages => messages(&parsed, &context),
        Api::Responses => responses(&parsed, &context),
    };
    assert_eq!(output.text, fixture.content, "{context}: text");
    assert_eq!(output.reasoning, fixture.reasoning, "{context}: reasoning");
    assert_eq!(output.calls, fixture.calls, "{context}: calls");
}

#[tokio::test]
async fn parser_to_client() {
    for case in fixtures() {
        for api in [Api::Chat, Api::Messages, Api::Responses] {
            check(api, &case).await;
        }
    }
}

fn tagged(input: &str, content: &str, reasoning: &str) -> Fixture {
    let mut parser = mistralrs_core::reasoning_parsers::TagReasoningContext::new_think_tags();
    let mut deltas = Vec::new();
    for part in input.as_bytes().chunks(1).map(Some).chain([None]) {
        if let Some(bytes) = part {
            parser.process_bytes(bytes);
        } else {
            parser.finalize();
        }
        let content = parser.get_content_delta();
        let reasoning_content = parser.get_reasoning_delta();
        if content.is_some() || reasoning_content.is_some() {
            deltas.push(Delta {
                role: "assistant".into(),
                content,
                reasoning_content,
                tool_calls: None,
                audio: None,
            });
        }
    }
    Fixture {
        label: format!("think tags {input:?}"),
        deltas,
        content: content.into(),
        reasoning: reasoning.into(),
        calls: vec![],
    }
}

#[tokio::test]
async fn sse_syntax_inside_text() {
    let text = "a\r\n\r\ndata: [DONE]\n\nevent: error\0\"\\\u{2028}\u{feff}\u{1f600}\u{fffd}";
    let case = tagged(text, text, "");
    for api in [Api::Chat, Api::Messages, Api::Responses] {
        check(api, &case).await;
    }
}

fn tools_only() -> Fixture {
    let mut case = fixtures()
        .into_iter()
        .find(|case| case.calls.len() == 2)
        .unwrap();
    case.label.push_str(" tools only");
    case.content.clear();
    case.reasoning.clear();
    case.deltas.retain(|d| d.tool_calls.is_some());
    for delta in &mut case.deltas {
        delta.content = None;
        delta.reasoning_content = None;
    }
    case
}

#[tokio::test]
async fn tool_calls_without_visible_text() {
    let case = tools_only();
    for api in [Api::Chat, Api::Messages, Api::Responses] {
        check(api, &case).await;
    }
}

#[tokio::test]
async fn interleaved_reasoning_and_text() {
    let case = tagged(
        "<think>\u{639}</think>a<think>\u{4e2d}</think>b",
        "ab",
        "\u{639}\u{4e2d}",
    );
    for api in [Api::Chat, Api::Messages] {
        check(api, &case).await;
    }
}

#[tokio::test]
async fn completion_text() {
    let parts = [
        "e",
        "\u{301}\n",
        "\u{1f469}",
        "\u{200d}",
        "\u{1f4bb}",
        "\r\n\r\ndata: [DONE]",
    ];
    let case = Fixture {
        label: "completion text".into(),
        deltas: parts.into_iter().map(text_delta).collect(),
        content: parts.concat(),
        reasoning: String::new(),
        calls: vec![],
    };
    check(Api::Completions, &case).await;
}

fn text_delta(text: &str) -> Delta {
    Delta {
        role: "assistant".into(),
        content: Some(text.into()),
        audio: None,
        reasoning_content: None,
        tool_calls: None,
    }
}
