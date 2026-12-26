//! Stage 1 checks: generation, history, context growth and reference logits.
use anyhow::Result;
use mistralrs::{Model, RequestBuilder, TextMessageRole};
use serde_json::{json, Value};
use std::time::Instant;

const REPLY_TOKENS: usize = 96;
const SECRET: &str = "CEDAR-4821";
const FILLER: &str = "The pond was calm and the ducks rested near the reeds. ";
const LOGIT_PROMPTS: [&str; 5] = [
    "Hello",
    "What is the capital of France?",
    "Write a haiku about rain.",
    "def fibonacci(n):",
    "Translate to French: the duck walks to the pond.",
];

async fn ask(model: &Model, request: RequestBuilder) -> Result<Value> {
    let request = request
        .enable_thinking(false)
        .set_sampler_max_len(REPLY_TOKENS);
    let start = Instant::now();
    let response = model.send_chat_request(request).await?;
    let choice = &response.choices[0];
    Ok(json!({
        "text": choice.message.content,
        "finish_reason": choice.finish_reason,
        "usage": response.usage,
        "seconds": start.elapsed().as_secs_f64(),
    }))
}

fn has(reply: &Value, needle: &str) -> bool {
    reply["text"]
        .as_str()
        .is_some_and(|text| text.to_lowercase().contains(&needle.to_lowercase()))
}

fn user(text: &str) -> RequestBuilder {
    RequestBuilder::new().add_message(TextMessageRole::User, text)
}

pub async fn run(model: &Model, context_lengths: &[usize]) -> Result<(Value, bool)> {
    let mut checks = Vec::new();
    let mut record = |name: String, passed: bool, detail: Value| {
        println!("{} {name}", if passed { "PASS" } else { "FAIL" });
        checks.push(json!({"check": name, "passed": passed, "detail": detail}));
    };

    let reply = ask(
        model,
        user("What is the capital of France? Answer in one sentence."),
    )
    .await?;
    let passed = has(&reply, "Paris") && reply["finish_reason"] == "stop";
    record("single_prompt".into(), passed, reply);

    let history = user("My name is Robin and my favourite colour is green.")
        .add_message(TextMessageRole::Assistant, "Nice to meet you, Robin.")
        .add_message(
            TextMessageRole::User,
            "What is my name and favourite colour?",
        );
    let reply = ask(model, history).await?;
    let passed = has(&reply, "Robin") && has(&reply, "green");
    record("multi_turn".into(), passed, reply);

    let unit = ask(model, user(&FILLER.repeat(100))).await?;
    let tokens = unit["usage"]["prompt_tokens"].as_u64().unwrap_or(1).max(1) as usize;
    for &length in context_lengths {
        let repeats = (length * 100 / tokens).max(1);
        let prompt = format!(
            "The access code is {SECRET}. {}\nWhat is the access code? Reply with the code only.",
            FILLER.repeat(repeats)
        );
        let reply = ask(model, user(&prompt)).await?;
        record(format!("context_{length}"), has(&reply, SECRET), reply);
    }

    let passed = checks.iter().all(|check| check["passed"] == true);
    Ok((json!(checks), passed))
}

/// Token ids and first-token logits for scripts/compare_logits.py.
pub async fn dump_logits(model: &Model) -> Result<Value> {
    let long = FILLER.repeat(80);
    let mut rows = Vec::new();
    for prompt in LOGIT_PROMPTS.into_iter().chain([long.as_str()]) {
        let request = user(prompt).enable_thinking(false);
        let (chunks, tokens) = model.send_raw_chat_request(request).await?;
        let last = chunks.last().expect("one chunk");
        let logits = last
            .to_dtype(mistralrs::DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        rows.push(
            json!({"prompt": prompt, "tokens": tokens, "shape": last.dims(), "logits": logits}),
        );
    }
    Ok(json!(rows))
}
