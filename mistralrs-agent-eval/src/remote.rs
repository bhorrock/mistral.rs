//! The same agent loop as `mistralrs::Agent`, against an OpenAI-compatible server.
use anyhow::{bail, Context, Result};
use mistralrs::{CalledFunction, Tool, ToolCallbackType};
use serde_json::{json, Value};

use crate::score::Observed;

pub struct Server {
    client: reqwest::Client,
    /// API root, normally ending in `/v1`.
    base_url: String,
    api_key: Option<String>,
    pub model: String,
    pub details: Value,
}

impl Server {
    pub async fn connect(
        base_url: &str,
        model: Option<String>,
        api_key: Option<String>,
    ) -> Result<Self> {
        let mut server = Self {
            client: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
            model: String::new(),
            details: Value::Null,
        };
        let models = server
            .send(server.client.get(server.url("/models")))
            .await
            .context("listing the server's models")?;
        let models = models["data"].as_array().cloned().unwrap_or_default();
        let chosen = match &model {
            Some(name) => models.iter().find(|entry| entry["id"] == name.as_str()),
            None if models.len() == 1 => models.first(),
            None => None,
        };
        let Some(chosen) = chosen else {
            let names = models.iter().map(|m| m["id"].clone()).collect::<Vec<_>>();
            bail!(
                "choose a model with --server-model; the server lists {}",
                json!(names)
            );
        };
        server.model = chosen["id"].as_str().unwrap_or_default().to_owned();
        // vLLM reports its version outside the API root; other servers may not.
        let root = server.base_url.trim_end_matches("/v1");
        let version = server
            .send(server.client.get(format!("{root}/version")))
            .await
            .unwrap_or_default();
        server.details = json!({
            "model": server.model,
            "root": chosen["root"],
            "max_model_len": chosen["max_model_len"],
            "version": version["version"],
        });
        Ok(server)
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base_url)
    }

    async fn send(&self, request: reqwest::RequestBuilder) -> Result<Value> {
        let request = match &self.api_key {
            Some(key) => request.bearer_auth(key),
            None => request,
        };
        let response = request.send().await?;
        let status = response.status();
        let body = response.text().await?;
        if !status.is_success() {
            bail!("server returned {status}: {body}");
        }
        serde_json::from_str(&body).context("server did not return JSON")
    }

    async fn chat(&self, body: &Value) -> Result<Value> {
        let request = self
            .client
            .post(self.url("/chat/completions"))
            .header("content-type", "application/json")
            .body(body.to_string());
        self.send(request).await
    }
}

pub struct Answer {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

pub struct RemoteAgent {
    pub server: Server,
    pub system_prompt: String,
    pub tools: Vec<(Tool, ToolCallbackType)>,
    pub thinking: bool,
    /// Pass the strict flag on; a server may then swap an out-of-range value for an allowed one.
    pub server_strict: bool,
    pub max_iterations: usize,
    pub max_tokens_per_step: Option<usize>,
}

impl RemoteAgent {
    pub fn definitions(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|(tool, _)| tool_definition(tool, self.server_strict))
            .collect()
    }

    /// One question without tools.
    pub async fn ask(&self, system: &str, question: &str) -> Result<Answer> {
        let mut body = json!({
            "model": self.server.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": self.thinking},
        });
        if let Some(max_tokens) = self.max_tokens_per_step {
            body["max_tokens"] = json!(max_tokens);
        }
        let response = self.server.chat(&body).await?;
        let message = &response["choices"][0]["message"];
        let tokens = |name: &str| response["usage"][name].as_u64().unwrap_or(0) as usize;
        Ok(Answer {
            text: message["content"].as_str().unwrap_or_default().to_owned(),
            prompt_tokens: tokens("prompt_tokens"),
            completion_tokens: tokens("completion_tokens"),
        })
    }

    async fn run_tool(&self, call: &CalledFunction) -> Result<String, String> {
        let Some((tool, callback)) = self
            .tools
            .iter()
            .find(|(t, _)| t.function.name == call.name)
        else {
            return Err(format!("Unknown tool: {}", call.name));
        };
        tool.function
            .validate_strict_arguments(&call.arguments)
            .map_err(|error| error.to_string())?;
        match callback {
            ToolCallbackType::Sync(run) => {
                run(call, &Default::default()).map_err(|error| error.to_string())
            }
            ToolCallbackType::Async(run) => {
                run(call.clone()).await.map_err(|error| error.to_string())
            }
        }
    }

    /// Everything seen so far stays in `observed` if a later step fails or is cancelled.
    pub async fn run(&self, prompt: &str, observed: &mut Observed) -> Result<()> {
        let mut messages = vec![
            json!({"role": "system", "content": self.system_prompt}),
            json!({"role": "user", "content": prompt}),
        ];
        let tools = self.definitions();
        for step in 0..self.max_iterations {
            let mut body = json!({
                "model": self.server.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": self.thinking},
            });
            if let Some(max_tokens) = self.max_tokens_per_step {
                body["max_tokens"] = json!(max_tokens);
            }
            let response = self.server.chat(&body).await?;
            let choice = response["choices"]
                .get(0)
                .context("no choices in response")?;
            let message = &choice["message"];
            let text = message["content"].as_str().map(str::to_owned);
            let reasoning = message["reasoning_content"]
                .as_str()
                .or(message["reasoning"].as_str())
                .map(str::to_owned);
            observed.record_reply(
                text.clone(),
                reasoning,
                choice["finish_reason"].as_str().unwrap_or_default(),
                response["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as usize,
                response["usage"]["completion_tokens"].as_u64().unwrap_or(0) as usize,
            );
            observed.iterations = step + 1;

            let calls = message["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            if calls.is_empty() {
                observed.finished = text.is_some() && !observed.truncated;
                observed.final_text = text;
                return Ok(());
            }
            let mut history = Vec::new();
            let mut results = Vec::new();
            for call in &calls {
                let field = |name: &str| call["function"][name].as_str().unwrap_or_default();
                let function = CalledFunction {
                    name: field("name").to_owned(),
                    arguments: field("arguments").to_owned(),
                };
                let result = self.run_tool(&function).await;
                results.push(json!({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": match &result {
                        Ok(content) => content.clone(),
                        Err(error) => format!("Error: {error}"),
                    },
                }));
                // Servers parse earlier arguments when rendering the prompt and reject malformed ones.
                let parsed = serde_json::from_str::<Value>(&function.arguments);
                let replayed = match parsed {
                    Ok(Value::Object(_)) => function.arguments.as_str(),
                    _ => "{}",
                };
                history.push(json!({
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": function.name, "arguments": replayed},
                }));
                observed.record_call(step, &function, result);
            }
            messages.push(json!({
                "role": "assistant",
                "content": text.unwrap_or_default(),
                "tool_calls": history,
            }));
            messages.extend(results);
        }
        Ok(())
    }
}

/// Fixed key order, the one mistral.rs uses for local prompts, so repeated runs send the same request.
fn tool_definition(tool: &Tool, strict: bool) -> Value {
    let mut parameters = serde_json::Map::new();
    let schema = tool.function.parameters.as_ref();
    for key in ["type", "properties", "required", "additionalProperties"] {
        if let Some(value) = schema.and_then(|schema| schema.get(key)) {
            parameters.insert(key.to_owned(), value.clone());
        }
    }
    let mut function = json!({
        "name": tool.function.name,
        "description": tool.function.description,
        "parameters": parameters,
    });
    if strict {
        function["strict"] = json!(tool.function.strict);
    }
    json!({"type": "function", "function": function})
}

#[cfg(test)]
pub mod stub {
    //! A server that answers with prepared replies, in order.
    use axum::extract::State;
    use axum::routing::{get, post};
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};

    pub type Requests = Arc<Mutex<Vec<Value>>>;

    pub fn text(text: &str) -> Value {
        reply(json!({"content": text}), "stop")
    }

    pub fn calls(calls: &[(&str, &str)]) -> Value {
        let calls = calls
            .iter()
            .enumerate()
            .map(|(id, (name, arguments))| {
                json!({"id": format!("call-{id}"), "type": "function",
                    "function": {"name": name, "arguments": arguments}})
            })
            .collect::<Vec<_>>();
        let message = json!({"content": null, "reasoning": "thinking", "tool_calls": calls});
        reply(message, "tool_calls")
    }

    fn reply(message: Value, finish_reason: &str) -> Value {
        json!({
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })
    }

    pub async fn serve(replies: Vec<Value>) -> (String, Requests) {
        let requests = Requests::default();
        let chat = |State((replies, requests)): State<(Arc<Vec<Value>>, Requests)>,
                    body: String| async move {
            let mut requests = requests.lock().unwrap();
            requests.push(serde_json::from_str(&body).unwrap());
            replies[requests.len() - 1].to_string()
        };
        let models = || async { json!({"data": [{"id": "stub"}]}).to_string() };
        let app = axum::Router::new()
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", post(chat))
            .with_state((Arc::new(replies), Arc::clone(&requests)));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        (url, requests)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{register, Aids, SharedState};

    #[tokio::test]
    async fn remote_loop_validates_runs_and_replays_calls() {
        let (url, requests) = stub::serve(vec![
            stub::calls(&[
                ("move", r#"{"direction":"left","distance":50}"#),
                ("get_battery_level", "{}"),
                ("set_led", "{oops"),
            ]),
            stub::text("It is at 73%."),
        ])
        .await;
        assert!(Server::connect(&url, Some("other".into()), None)
            .await
            .is_err());
        let state = SharedState::default();
        let agent = RemoteAgent {
            server: Server::connect(&url, None, None).await.unwrap(),
            system_prompt: "Be brief.".into(),
            tools: register(&state, Some(true), Aids::default()),
            thinking: true,
            server_strict: false,
            max_iterations: 4,
            max_tokens_per_step: Some(64),
        };
        let mut observed = Observed::default();
        agent.run("Battery?", &mut observed).await.unwrap();

        assert!(observed.finished);
        assert_eq!(observed.final_text.as_deref(), Some("It is at 73%."));
        assert_eq!(observed.reasoning, ["thinking"]);
        assert_eq!((observed.iterations, observed.completion_tokens), (2, 10));
        let failed = observed.emitted.iter().map(|call| call.result.is_err());
        assert_eq!(failed.collect::<Vec<_>>(), [true, false, true]);
        let executions = &state.lock().unwrap().executions;
        assert_eq!(executions.len(), 1);
        assert_eq!(executions[0].name, "get_battery_level");

        let requests = requests.lock().unwrap();
        assert_eq!(requests[0]["chat_template_kwargs"]["enable_thinking"], true);
        let sent = &requests[0]["tools"][1]["function"];
        assert!(sent.get("strict").is_none());
        let keys = sent["parameters"].as_object().unwrap().keys();
        assert_eq!(
            keys.collect::<Vec<_>>(),
            ["type", "properties", "required", "additionalProperties"]
        );
        let messages = requests[1]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 6);
        assert_eq!(messages[2]["tool_calls"][2]["function"]["arguments"], "{}");
        assert!(messages[3]["content"]
            .as_str()
            .unwrap()
            .starts_with("Error: "));
        assert_eq!(messages[4]["tool_call_id"], "call-1");
    }
}
