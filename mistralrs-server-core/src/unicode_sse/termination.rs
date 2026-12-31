use super::*;

const APIS: [Api; 4] = [Api::Chat, Api::Completions, Api::Messages, Api::Responses];
const FIRST: &str = "e\u{301}\u{1f469}\u{200d}\u{1f4bb}";
const RETRY: &str = "\u{4e2d}\u{639}\u{fffd}";
const LATE: &str = "unexpected-late-chunk";

async fn run(
    api: Api,
    state: &SharedMistralRsState,
    input: Vec<Response>,
    label: &str,
) -> (Vec<Value>, StreamOutcomeHandle) {
    let (tx, rx) = mpsc::channel(input.len().max(1));
    for response in input {
        tx.try_send(response).unwrap();
    }
    drop(tx);
    let outcome = StreamOutcomeHandle::default();
    let frames = body_frames(streamer(api, rx, state.clone(), Some(outcome.clone()))).await;
    let values = decode(api, &frames, label);
    assert!(
        !values.iter().any(|v| v.to_string().contains(LATE)),
        "{label}: data after termination"
    );
    (values, outcome)
}

fn text(api: Api, events: &[Value]) -> String {
    events
        .iter()
        .filter_map(|e| match api {
            Api::Chat => e["choices"][0]["delta"]["content"].as_str(),
            Api::Completions => e["choices"][0]["text"].as_str(),
            Api::Messages => e["delta"]["text"].as_str(),
            Api::Responses if e["type"] == "response.output_text.delta" => e["delta"].as_str(),
            _ => None,
        })
        .collect()
}

fn late(api: Api) -> Response {
    chunk(api, text_delta(LATE), Some("stop"))
}

async fn retry(api: Api, state: &SharedMistralRsState) {
    let label = format!("{api:?} retry");
    let (events, outcome) = run(
        api,
        state,
        vec![chunk(api, text_delta(RETRY), Some("stop")), late(api)],
        &label,
    )
    .await;
    assert!(outcome.snapshot().error.is_none(), "{label}");
    assert_eq!(text(api, &events), RETRY, "{label}");
    assert!(
        !events.iter().any(|e| e.to_string().contains(FIRST)),
        "{label}: previous request leaked"
    );
    let last = events.last().expect(&label);
    match api {
        Api::Chat | Api::Completions => {
            assert_eq!(last["choices"][0]["finish_reason"], "stop", "{label}")
        }
        Api::Messages => assert_eq!(last["type"], "message_stop", "{label}"),
        Api::Responses => assert_eq!(last["type"], "response.completed", "{label}"),
    }
}

#[tokio::test]
async fn producer_failure_and_retry() {
    let state = Arc::new(empty_state());
    for api in APIS {
        for explicit in [false, true] {
            for prefix in ["", FIRST] {
                let label = format!("{api:?} explicit={explicit} prefix={prefix:?}");
                let mut input = Vec::new();
                if !prefix.is_empty() {
                    input.push(chunk(api, text_delta(prefix), None));
                }
                if explicit {
                    input.push(Response::InternalError(
                        std::io::Error::other("interrupted").into(),
                    ));
                    input.push(late(api));
                }
                let (events, outcome) = run(api, &state, input, &label).await;
                assert_eq!(text(api, &events), prefix, "{label}");
                let (last, prior) = events.split_last().expect(&label);
                assert!(
                    prior.iter().all(|e| e["error"].is_null()
                        && e["type"] != "error"
                        && e["type"] != "message_stop"
                        && e["type"] != "response.completed"
                        && e["choices"][0]["finish_reason"].is_null()),
                    "{label}"
                );
                if matches!(api, Api::Responses) {
                    assert_eq!(last["type"], "error", "{label}");
                    assert!(last["message"].is_string(), "{label}");
                } else {
                    assert!(last["error"]["message"].is_string(), "{label}: {last}");
                }
                if explicit {
                    assert!(outcome.snapshot().error.is_some(), "{label}");
                }
                retry(api, &state).await;
            }
        }
    }
}

#[tokio::test]
async fn client_disconnect_and_retry() {
    let state = Arc::new(empty_state());
    for api in APIS {
        let (tx, rx) = mpsc::channel(1);
        tx.try_send(chunk(api, text_delta(FIRST), None)).unwrap();
        let mut body = streamer(api, rx, state.clone(), None)
            .into_body()
            .into_data_stream();
        loop {
            let bytes = futures::FutureExt::now_or_never(body.next())
                .expect("queued chunk")
                .unwrap()
                .unwrap();
            if std::str::from_utf8(&bytes).unwrap().contains(FIRST) {
                break;
            }
        }
        drop(body);
        assert!(tx.is_closed(), "{api:?}");
        retry(api, &state).await;
    }
}

#[tokio::test]
async fn token_limit() {
    let state = Arc::new(empty_state());
    for api in APIS {
        for tail in ["", RETRY] {
            let label = format!("{api:?} length tail={tail:?}");
            let input = vec![
                chunk(api, text_delta(FIRST), None),
                chunk(api, text_delta(tail), Some("length")),
                late(api),
            ];
            let (events, outcome) = run(api, &state, input, &label).await;
            assert!(outcome.snapshot().error.is_none(), "{label}");
            assert_eq!(text(api, &events), format!("{FIRST}{tail}"), "{label}");
            let (last, prior) = events.split_last().expect(&label);
            if matches!(api, Api::Responses) {
                assert_eq!(last["type"], "response.incomplete", "{label}");
                assert_eq!(last["response"]["status"], "incomplete", "{label}");
                assert_eq!(
                    last["response"]["incomplete_details"]["reason"], "max_output_tokens",
                    "{label}"
                );
                assert!(
                    prior.iter().all(|e| e["type"] != "response.completed"),
                    "{label}"
                );
            } else if matches!(api, Api::Messages) {
                assert_eq!(last["type"], "message_stop", "{label}");
                assert_eq!(
                    prior.last().unwrap()["delta"]["stop_reason"],
                    "max_tokens",
                    "{label}"
                );
            } else {
                assert_eq!(last["choices"][0]["finish_reason"], "length", "{label}");
                assert!(
                    prior
                        .iter()
                        .all(|e| e["choices"][0]["finish_reason"].is_null()),
                    "{label}"
                );
            }
        }
    }
}

#[tokio::test]
async fn interrupted_wire_delivers_only_complete_events() {
    let case = fixtures().into_iter().find(|c| c.calls.len() == 2).unwrap();
    for api in APIS {
        let frames = if matches!(api, Api::Completions) {
            wire(api, &tagged(FIRST, FIRST, "")).await
        } else {
            wire(api, &case).await
        };
        let bytes = frames.concat();
        let label = format!("{api:?} interrupted wire");
        let expected = events(&frames, &label);
        let mut complete = 0;
        for end in 0..=bytes.len() {
            let prefix = &bytes[..end];
            let boundary = prefix.ends_with(b"\n\n");
            if boundary {
                complete += 1;
            }
            let mut seen = 0;
            let clean = read_prefix(&[prefix], &label, |name, data| {
                let (event, payload) = &expected[seen];
                assert_eq!(name, event, "{label} byte {end}");
                assert_eq!(data, payload, "{label} byte {end}");
                seen += 1;
            });
            assert_eq!(seen, complete, "{label} byte {end}");
            assert_eq!(clean, end == 0 || boundary, "{label} byte {end}");
        }
        assert_eq!(complete, expected.len(), "{label}");
    }
}
#[tokio::test]
async fn unfinished_reasoning_does_not_leak_into_retry() {
    let state = Arc::new(empty_state());
    let hidden = format!("{FIRST}</thi");
    let case = tagged(&format!("<think>{hidden}"), "", &hidden);
    for api in [Api::Chat, Api::Messages, Api::Responses] {
        let label = format!("{api:?} unfinished reasoning");
        let input = case
            .deltas
            .iter()
            .cloned()
            .map(|d| chunk(api, d, None))
            .collect();
        let (events, _) = run(api, &state, input, &label).await;
        assert_eq!(text(api, &events), "", "{label}");
        let reasoning: String = events
            .iter()
            .filter_map(|e| match api {
                Api::Chat => e["choices"][0]["delta"]["reasoning_content"].as_str(),
                Api::Messages => e["delta"]["thinking"].as_str(),
                Api::Responses if e["type"] == "response.reasoning_text.delta" => {
                    e["delta"].as_str()
                }
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, hidden, "{label}");
        retry(api, &state).await;
    }
}

#[tokio::test]
async fn length_stop_with_a_complete_tool() {
    let state = Arc::new(empty_state());
    let mut call = tools_only().deltas.into_iter().next().unwrap();
    call.tool_calls.as_mut().unwrap().truncate(1);
    for api in [Api::Chat, Api::Messages, Api::Responses] {
        let label = format!("{api:?} length with tool");
        let input = vec![
            chunk(api, text_delta(FIRST), None),
            chunk(api, call.clone(), Some("length")),
        ];
        let (events, _) = run(api, &state, input, &label).await;
        let last = events.last().unwrap();
        assert_eq!(text(api, &events), FIRST);
        match api {
            Api::Chat => {
                assert_eq!(last["choices"][0]["finish_reason"], "length");
                assert_eq!(
                    last["choices"][0]["delta"]["tool_calls"]
                        .as_array()
                        .unwrap()
                        .len(),
                    1
                );
            }
            Api::Messages => {
                assert_eq!(
                    events[events.len() - 2]["delta"]["stop_reason"],
                    "max_tokens"
                );
                assert_eq!(
                    events
                        .iter()
                        .filter(|e| e["content_block"]["type"] == "tool_use")
                        .count(),
                    1
                );
            }
            Api::Responses => {
                assert_eq!(last["type"], "response.incomplete");
                let items = last["response"]["output"].as_array().unwrap();
                assert_eq!(items.len(), 2);
                assert_eq!(items[0]["status"], "incomplete");
                assert_eq!(items[1]["type"], "function_call");
                assert_eq!(items[1]["status"], "completed");
                for event in events
                    .iter()
                    .filter(|e| e["type"] == "response.output_item.done")
                {
                    let index = event["output_index"].as_u64().unwrap() as usize;
                    assert_eq!(event["item"], items[index]);
                }
            }
            Api::Completions => unreachable!(),
        }
    }
}
