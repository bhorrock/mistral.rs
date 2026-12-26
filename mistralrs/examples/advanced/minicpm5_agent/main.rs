//! Local MiniCPM5 GGUF agent-loop acceptance test.
//! Run with model directory and filename, optionally a chat-template path.
use anyhow::{ensure, Result};
use mistralrs::{tool, AgentBuilder, AgentStopReason, GgufModelBuilder};
use std::sync::atomic::{AtomicUsize, Ordering};

static CALLS: AtomicUsize = AtomicUsize::new(0);

#[tool(description = "Return the calibration code for a requested integer channel")]
fn get_calibration_code(
    #[description = "Channel number (must be 7)"] channel: i64,
) -> Result<String> {
    ensure!(channel == 7, "wrong channel: {channel}");
    CALLS.fetch_add(1, Ordering::SeqCst);
    Ok("CEDAR-4821".to_owned())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 2 || args.len() == 3,
        "usage: minicpm5_agent MODEL_DIR GGUF_FILE [CHAT_TEMPLATE]"
    );
    let mut builder = GgufModelBuilder::new(&args[0], vec![&args[1]])
        .with_force_cpu()
        .with_max_num_seqs(1)
        .with_max_model_len(4096)
        .with_logging();
    if let Some(template) = args.get(2) {
        builder = builder.with_chat_template(template);
    }
    let model = builder.build().await?;
    let mut tool = get_calibration_code_tool_with_callback();
    tool.0.function.strict = Some(true);
    if let Some(parameters) = tool.0.function.parameters.as_mut() {
        parameters.insert("additionalProperties".into(), serde_json::json!(false));
        if let Some(channel) = parameters
            .get_mut("properties")
            .and_then(|p| p.get_mut("channel"))
        {
            channel["minimum"] = serde_json::json!(7);
            channel["maximum"] = serde_json::json!(7);
        }
    }
    let agent = AgentBuilder::new(model)
        .with_enable_thinking(false)
        .with_max_iterations(4)
        .with_system_prompt("Use the registered tool to obtain the actual calibration code. After receiving the tool result, answer with the code and do not call the tool again.")
        .register_tool(tool)
        .build();
    let response = agent
        .run("Call get_calibration_code with channel 7, then report its exact calibration code.")
        .await?;
    println!(
        "steps={} stop={:?} text={:?}",
        response.steps.len(),
        response.stop_reason,
        response.final_response
    );
    ensure!(
        CALLS.load(Ordering::SeqCst) == 1,
        "expected exactly one successful callback"
    );
    ensure!(
        response.stop_reason == AgentStopReason::TextResponse,
        "agent did not finish with text"
    );
    ensure!(response.steps.len() >= 2, "tool result was not fed back");
    ensure!(
        response
            .final_response
            .as_deref()
            .is_some_and(|text| text.contains("CEDAR-4821")),
        "final answer did not contain the tool result"
    );
    println!("PASS: complete MiniCPM5 agent loop");
    Ok(())
}
