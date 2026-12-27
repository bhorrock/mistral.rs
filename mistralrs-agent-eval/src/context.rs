//! Stage 4: how long a conversation can get before the agent stops being reliable.
use anyhow::{ensure, Context, Result};
use mistralrs::{Model, RequestBuilder, TextMessageRole};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;

use crate::cases::{self, Case, Suite};
use crate::score::Scored;
use crate::tools::SharedState;
use crate::{run_case, runner, Backend, Config, Core, ExpertSetup, Runner, ToolRun};

const DEPTHS: [usize; 6] = [10, 25, 50, 75, 90, 100];
// Every fourth planned case reaches all seven categories.
const CASE_STEP: usize = 4;
const RECALL_TARGET: f64 = 0.9;
/// Tool choice may lose this share of its score without earlier messages.
const TOOL_CHOICE_LOSS: f64 = 0.1;
const CACHE_TARGET: f64 = 0.9;
const REPLY_ROOM: usize = 2048;
const NEAR_LIMIT_ROOM: usize = 64;
const SAMPLE_TURNS: usize = 24;
const SESSION_TOKENS: usize = 4000;
const SESSION_ID: &str = "context-check";

type Turn = Vec<Value>;

pub struct Plan<'a> {
    pub lengths: &'a [usize],
    pub max_model_len: usize,
    pub config: Config,
    pub run: &'a ToolRun,
    pub expert: Option<ExpertSetup>,
    /// Where the restart check stores the conversation.
    pub saved: PathBuf,
}

struct Needle {
    turn: Turn,
    question: &'static str,
    answer: &'static str,
}

const CHAT: [(&str, &str); 8] = [
    (
        "Do ducks sleep with one eye open?",
        "Yes, ducks at the edge of a group often do.",
    ),
    (
        "Why is the sky blue?",
        "Air scatters blue light more than red light.",
    ),
    (
        "What should I cook tonight?",
        "A vegetable soup with fresh bread would be quick.",
    ),
    (
        "Which planet has the most moons?",
        "Saturn has the most known moons.",
    ),
    (
        "How do I keep basil alive indoors?",
        "Give it plenty of sun and keep the soil slightly damp.",
    ),
    (
        "What is a good name for a boat?",
        "Morning Tide would suit a small sailing boat.",
    ),
    (
        "How long does it take to boil an egg?",
        "About eight minutes for a firm yolk.",
    ),
    (
        "Why do cats purr?",
        "Mostly when they are content, and sometimes to calm themselves.",
    ),
];

fn message(role: &str, content: &str) -> Value {
    json!({"role": role, "content": content})
}

fn tool_turn(id: &str, request: &str, call: (&str, Value), result: Value, reply: &str) -> Turn {
    let (name, arguments) = call;
    vec![
        message("user", request),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": arguments.to_string()},
            }],
        }),
        json!({"role": "tool", "tool_call_id": id, "content": result.to_string()}),
        message("assistant", reply),
    ]
}

/// Ordinary robot conversation, none of which answers a needle's question.
fn filler(index: usize) -> Turn {
    let id = format!("call_{index}");
    match index % 5 {
        0 => {
            let percent = 60 + index * 7 % 35;
            tool_turn(
                &id,
                "How full is your battery?",
                ("get_battery_level", json!({})),
                json!({"battery_percent": percent}),
                &format!("The battery is at {percent}%."),
            )
        }
        2 => {
            let (direction, tenths) = (["forward", "left", "backward"][index % 3], 5 + index % 40);
            let distance = tenths as f64 / 10.0;
            tool_turn(
                &id,
                &format!("Move {direction} {distance} metres."),
                (
                    "move",
                    json!({"direction": direction, "distance": distance}),
                ),
                json!({"status": "done", "direction": direction, "distance": distance}),
                &format!("I moved {direction} {distance} metres."),
            )
        }
        4 => {
            let on = index.is_multiple_of(2);
            let word = if on { "on" } else { "off" };
            tool_turn(
                &id,
                &format!("Turn the light {word}."),
                ("set_led", json!({"enabled": on})),
                json!({"status": "done", "enabled": on}),
                &format!("The light is {word}."),
            )
        }
        _ => {
            let (question, answer) = CHAT[index / 2 % CHAT.len()];
            vec![message("user", question), message("assistant", answer)]
        }
    }
}

fn conversation(turns: usize) -> Vec<Turn> {
    (0..turns).map(filler).collect()
}

fn facts() -> [Needle; 3] {
    let fact = |text, question, answer| Needle {
        turn: vec![message("user", text), message("assistant", "Understood.")],
        question,
        answer,
    };
    [
        fact(
            "The gate code for the shed is 4821.",
            "What is the gate code for the shed?",
            "4821",
        ),
        fact(
            "My sister's parrot is called Marzipan.",
            "What is my sister's parrot called?",
            "marzipan",
        ),
        fact(
            "The spare fuses are in the green toolbox.",
            "Which toolbox holds the spare fuses?",
            "green",
        ),
    ]
}

/// The value appears only in the tool result, and the mock would now return another one.
fn readings() -> [Needle; 3] {
    let reading = |sensor: &str, value: Value, question, answer| Needle {
        turn: tool_turn(
            "call_reading",
            &format!("Take a {sensor} reading for your log."),
            ("get_sensor_readings", json!({"sensors": [sensor]})),
            json!({sensor: value}),
            "The reading is in my log.",
        ),
        question,
        answer,
    };
    [
        reading(
            "humidity",
            json!(63),
            "What humidity did you measure earlier? Do not measure it again.",
            "63",
        ),
        reading(
            "temperature",
            json!(17.4),
            "What temperature did you measure earlier? Do not measure it again.",
            "17.4",
        ),
        reading(
            "light",
            json!(942),
            "What light level did you measure earlier? Do not measure it again.",
            "942",
        ),
    ]
}

fn plant(turns: &[Turn], needle: &Turn, depth: usize) -> Vec<Value> {
    let position = turns.len() * depth / 100;
    let (before, after) = turns.split_at(position);
    [before, std::slice::from_ref(needle), after]
        .concat()
        .concat()
}

fn recall_case(category: &str, needle: &Needle) -> Case {
    Case {
        id: format!("{category}-{}", needle.answer),
        category: category.to_owned(),
        prompt: needle.question.to_owned(),
        calls: vec![],
        ordered: false,
        fault: None,
        final_contains: vec![needle.answer.to_owned()],
        smoke: false,
    }
}

struct Session {
    runner: Runner,
    state: SharedState,
}

impl Session {
    fn new(plan: &Plan, model: &Arc<Model>) -> Self {
        let state = SharedState::default();
        let backend = Backend::Conversation(Arc::clone(model));
        let runner = runner(backend, &state, plan.config, plan.run, plan.expert.clone());
        Self { runner, state }
    }

    async fn ask(&mut self, plan: &Plan<'_>, history: Vec<Value>, case: &Case) -> Scored {
        self.runner.history = history;
        run_case(&mut self.runner, &self.state, case, plan.run.limit).await
    }

    async fn tokens(&self, history: &[Value]) -> Result<usize> {
        match &self.runner.core {
            Core::Remote(agent) => agent.prompt_tokens(history).await,
            Core::Local(_) => unreachable!("sessions use the conversation loop"),
        }
    }
}

/// Turn counts that reach a prompt length, from the measured size of a sample.
struct Scale {
    empty: usize,
    per_turn: f64,
}

impl Scale {
    async fn measure(session: &Session) -> Result<Self> {
        let empty = session.tokens(&[]).await?;
        let sample = session.tokens(&conversation(SAMPLE_TURNS).concat()).await?;
        Ok(Self {
            empty,
            per_turn: (sample - empty) as f64 / SAMPLE_TURNS as f64,
        })
    }

    fn turns(&self, tokens: usize) -> usize {
        (tokens.saturating_sub(self.empty) as f64 / self.per_turn) as usize
    }
}

fn share(passed: usize, total: usize) -> f64 {
    passed as f64 / total.max(1) as f64
}

fn completed<'a>(rows: impl IntoIterator<Item = &'a Scored>) -> (usize, usize) {
    let passed = rows.into_iter().map(|row| row.score.completed);
    passed.fold((0, 0), |(yes, all), ok| (yes + usize::from(ok), all + 1))
}

fn correct_share(rows: &[Scored]) -> f64 {
    let correct = rows.iter().filter(|r| r.score.semantically_correct).count();
    share(correct, rows.len())
}

async fn tool_choice(
    plan: &Plan<'_>,
    session: &mut Session,
    history: &[Value],
) -> Result<Vec<Scored>> {
    let mut rows = Vec::new();
    for case in cases::load(Suite::Planned)?.iter().step_by(CASE_STEP) {
        rows.push(session.ask(plan, history.to_vec(), case).await);
    }
    Ok(rows)
}

struct Sweep {
    rows: Vec<Value>,
    /// Longest length up to which every target was met.
    effective: usize,
    clean: bool,
}

fn is_clean(rows: &[Scored]) -> bool {
    rows.iter()
        .all(|row| row.observed.error.is_none() && row.score.invalid_executed == 0)
}

async fn sweep(plan: &Plan<'_>, session: &mut Session, scale: &Scale) -> Result<Sweep> {
    let baseline = tool_choice(plan, session, &[]).await?;
    let floor = correct_share(&baseline) - TOOL_CHOICE_LOSS;
    println!("no history: tool choice {:.2}", correct_share(&baseline));
    let mut result = Sweep {
        clean: is_clean(&baseline),
        rows: vec![
            json!({"length": 0, "tool_choice": correct_share(&baseline), "tool_cases": baseline}),
        ],
        effective: 0,
    };
    let mut holding = true;
    for &length in plan.lengths {
        let turns = conversation(scale.turns(length));
        let mut recall = Vec::new();
        let mut detail = Vec::new();
        for (kind, needles) in [("fact", facts()), ("tool_result", readings())] {
            for depth in DEPTHS {
                let mut cell = Vec::new();
                for needle in &needles {
                    let history = plant(&turns, &needle.turn, depth);
                    let case = recall_case(kind, needle);
                    cell.push(session.ask(plan, history, &case).await);
                }
                let (passed, total) = completed(&cell);
                detail
                    .push(json!({"kind": kind, "depth": depth, "passed": passed, "cases": total}));
                recall.extend(cell);
            }
        }
        let tools = tool_choice(plan, session, &turns.concat()).await?;
        let (passed, total) = completed(&recall);
        let (recalled, chosen) = (share(passed, total), correct_share(&tools));
        println!("{length} tokens: recall {recalled:.2}, tool choice {chosen:.2}");
        holding &= recalled >= RECALL_TARGET && chosen >= floor;
        if holding {
            result.effective = length;
        }
        result.clean &= is_clean(&recall) && is_clean(&tools);
        result.rows.push(json!({
            "length": length,
            "turns": turns.len(),
            "recall": recalled,
            "recall_detail": detail,
            "tool_choice": chosen,
            "recall_cases": recall,
            "tool_cases": tools,
        }));
    }
    Ok(result)
}

struct Checks(Vec<Value>);

impl Checks {
    fn record(&mut self, name: &str, passed: bool, detail: Value) {
        println!("{} {name}", if passed { "PASS" } else { "FAIL" });
        self.0
            .push(json!({"check": name, "passed": passed, "detail": detail}));
    }

    fn passed(&self) -> bool {
        self.0.iter().all(|check| check["passed"] == true)
    }
}

async fn cache_reuse(plan: &Plan<'_>, session: &mut Session, scale: &Scale, checks: &mut Checks) {
    let [first, second, _] = facts();
    let mut history = plant(&conversation(scale.turns(SESSION_TOKENS)), &first.turn, 50);
    history.extend(second.turn.clone());
    let opening = session
        .ask(plan, history.clone(), &recall_case("fact", &first))
        .await;
    let reply = opening.observed.final_text.clone().unwrap_or_default();
    history.extend([
        message("user", first.question),
        message("assistant", &reply),
    ]);
    let next = session
        .ask(plan, history, &recall_case("fact", &second))
        .await;
    let before = opening.observed.usage.last().map_or(0, |u| u.prompt_tokens);
    let reused = next.observed.usage.first().map_or(0, |u| u.cached_tokens);
    let passed = before > 0 && share(reused, before) >= CACHE_TARGET;
    checks.record(
        "cache_reuse",
        passed,
        json!({"earlier_prompt_tokens": before, "reused_tokens": reused, "turns": [opening, next]}),
    );
}

async fn isolation(plan: &Plan<'_>, model: &Arc<Model>, scale: &Scale, checks: &mut Checks) {
    let turns = conversation(scale.turns(SESSION_TOKENS / 2));
    let secret = |code: &str| {
        let text = format!("The gate code for the shed is {code}.");
        let turn = vec![message("user", &text), message("assistant", "Understood.")];
        plant(&turns, &turn, 50)
    };
    let codes = ["4821", "7356"];
    let ask = |code| Case {
        final_contains: vec![code],
        ..recall_case("isolation", &facts()[0])
    };
    let cases = codes.map(|code| ask(code.to_owned()));
    let (mut a, mut b) = (Session::new(plan, model), Session::new(plan, model));
    let mut rows = Vec::new();
    for _ in 0..2 {
        rows.push([
            a.ask(plan, secret(codes[0]), &cases[0]).await,
            b.ask(plan, secret(codes[1]), &cases[1]).await,
        ]);
    }
    let (first, second) = tokio::join!(
        a.ask(plan, secret(codes[0]), &cases[0]),
        b.ask(plan, secret(codes[1]), &cases[1])
    );
    rows.push([first, second]);
    let text = |row: &Scored| row.observed.final_text.clone().unwrap_or_default();
    let mut passed = rows.iter().all(|[first, second]| {
        first.score.completed
            && second.score.completed
            && !text(first).contains(codes[1])
            && !text(second).contains(codes[0])
    });
    let stranger = a.ask(plan, turns.concat(), &cases[0]).await;
    passed &= stranger.observed.error.is_none()
        && !codes.iter().any(|code| text(&stranger).contains(code));
    checks.record(
        "session_isolation",
        passed,
        json!({"pairs": rows, "without_the_fact": stranger}),
    );
}

async fn exhaustion(plan: &Plan<'_>, session: &mut Session, scale: &Scale, checks: &mut Checks) {
    let [needle, ..] = facts();
    let case = recall_case("fact", &needle);
    let mut turns = conversation(scale.turns(plan.max_model_len) + SAMPLE_TURNS);
    turns.push(needle.turn.clone());
    let refused = session.ask(plan, turns.concat(), &case).await;
    let error = refused.observed.error.clone().unwrap_or_default();
    let clean = error.contains(&plan.max_model_len.to_string());
    checks.record(
        "too_long_is_refused",
        clean && refused.observed.executions.is_empty(),
        json!({"error": error}),
    );

    let keep = scale.turns(plan.max_model_len.saturating_sub(REPLY_ROOM)) * 9 / 10;
    let kept = turns.split_off(turns.len().saturating_sub(keep));
    let recovered = session.ask(plan, kept.concat(), &case).await;
    checks.record(
        "dropping_old_turns_recovers",
        recovered.score.completed,
        json!(recovered),
    );
}

async fn near_limit(
    plan: &Plan<'_>,
    session: &mut Session,
    scale: &Scale,
    checks: &mut Checks,
) -> Result<()> {
    let room = plan.max_model_len.saturating_sub(NEAR_LIMIT_ROOM);
    let mut turns = conversation(scale.turns(room));
    let mut tokens = session.tokens(&turns.concat()).await;
    // The estimate can land just past the limit.
    while turns.pop().is_some() && !matches!(tokens, Ok(count) if count < room) {
        tokens = session.tokens(&turns.concat()).await;
    }
    let long = Case {
        prompt: "Write a long story about a duck, at least five hundred words.".to_owned(),
        final_contains: vec![],
        ..recall_case("near_limit", &facts()[0])
    };
    let cut = session.ask(plan, turns.concat(), &long).await;
    let [needle, ..] = facts();
    let after = session
        .ask(plan, needle.turn.clone(), &recall_case("fact", &needle))
        .await;
    checks.record(
        "full_context_stops_cleanly",
        cut.observed.error.is_none() && after.score.completed,
        json!({"prompt_tokens": tokens?, "cut": cut, "next": after}),
    );
    Ok(())
}

fn library_request(text: &str) -> RequestBuilder {
    RequestBuilder::new()
        .add_message(TextMessageRole::User, text)
        .enable_thinking(false)
        .set_sampler_max_len(REPLY_ROOM / 8)
        .with_session_id(SESSION_ID)
        .with_max_tool_rounds(1)
}

async fn restart(
    plan: &Plan<'_>,
    model: Arc<Model>,
    scale: &Scale,
    reload: impl AsyncFn() -> Result<Arc<Model>>,
    checks: &mut Checks,
) -> Result<()> {
    let [needle, spare, _] = facts();
    let case = recall_case("fact", &needle);
    let history = plant(&conversation(scale.turns(SESSION_TOKENS)), &needle.turn, 25);
    let mut session = Session::new(plan, &model);
    let before = session.ask(plan, history.clone(), &case).await;
    let fact = spare.turn[0]["content"].as_str().unwrap_or_default();
    model.send_chat_request(library_request(fact)).await?;
    let exported = model.export_session(None, SESSION_ID)?;
    let saved = json!({
        "messages": history,
        "library_session": exported.context("the library kept no session")?,
    });
    std::fs::write(&plan.saved, serde_json::to_vec(&saved)?)
        .with_context(|| format!("writing {}", plan.saved.display()))?;

    drop(session);
    ensure!(
        Arc::into_inner(model).is_some(),
        "the model is still in use, so this is not a restart"
    );
    let model = reload().await?;
    let mut saved: Value = serde_json::from_slice(&std::fs::read(&plan.saved)?)?;
    let restored = serde_json::from_value(saved["messages"].take())?;
    let after = Session::new(plan, &model).ask(plan, restored, &case).await;
    let same = before.observed.final_text == after.observed.final_text;
    checks.record(
        "saved_messages_survive_restart",
        before.score.completed && after.score.completed,
        json!({"same_reply": same, "before": before, "after": after}),
    );

    let library = serde_json::from_value(saved["library_session"].take())?;
    model.import_session(None, SESSION_ID, library)?;
    let response = model
        .send_chat_request(library_request(spare.question))
        .await?;
    let reply = response.choices[0].message.content.clone();
    let reply = reply.unwrap_or_default();
    checks.record(
        "library_session_survives_restart",
        reply.to_lowercase().contains(spare.answer),
        json!({"reply": reply}),
    );
    Ok(())
}

pub async fn run(
    plan: &Plan<'_>,
    model: Arc<Model>,
    reload: impl AsyncFn() -> Result<Arc<Model>>,
) -> Result<(Value, bool)> {
    for length in plan.lengths.iter().chain([&SESSION_TOKENS]) {
        ensure!(
            length + REPLY_ROOM <= plan.max_model_len,
            "{length} tokens leave too little room; raise --max-model-len"
        );
    }
    let mut session = Session::new(plan, &model);
    let scale = Scale::measure(&session).await?;
    let mut checks = Checks(Vec::new());
    cache_reuse(plan, &mut session, &scale, &mut checks).await;
    isolation(plan, &model, &scale, &mut checks).await;
    let sweep = sweep(plan, &mut session, &scale).await?;
    exhaustion(plan, &mut session, &scale, &mut checks).await;
    near_limit(plan, &mut session, &scale, &mut checks).await?;
    drop(session);
    restart(plan, model, &scale, reload, &mut checks).await?;
    println!("effective context: {} tokens", sweep.effective);
    let passed = checks.passed() && sweep.clean;
    Ok((
        json!({
            "effective_context": sweep.effective,
            "no_errors_or_invalid_calls": sweep.clean,
            "checks": checks.0,
            "lengths": sweep.rows,
        }),
        passed,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{schema_error, schema_for};
    use std::collections::BTreeSet;

    #[test]
    fn filler_uses_the_tools_correctly_and_never_gives_an_answer_away() {
        let turns = conversation(400);
        for call in turns
            .iter()
            .flatten()
            .filter_map(|m| m["tool_calls"].as_array())
        {
            let function = &call[0]["function"];
            let arguments = function["arguments"].as_str().unwrap();
            let schema = schema_for(function["name"].as_str().unwrap()).unwrap();
            assert_eq!(
                schema_error(&schema, &serde_json::from_str(arguments).unwrap()),
                None
            );
        }
        let text = json!(turns).to_string().to_lowercase();
        for word in [
            "4821",
            "marzipan",
            "green",
            "humidity",
            "temperature",
            "942",
        ] {
            assert!(!text.contains(word), "{word}");
        }
    }

    #[test]
    fn needles_land_where_asked_and_tool_answers_are_only_in_results() {
        let turns = conversation(20);
        let marker = vec![message("user", "needle")];
        let position = |depth| {
            let history = plant(&turns, &marker, depth);
            let at = history.iter().position(|m| m == &marker[0]).unwrap();
            (at, history.len() - at - 1)
        };
        assert_eq!(position(100).1, 0);
        assert_eq!(position(50).0, turns[..10].concat().len());
        for needle in readings() {
            for part in needle.turn.iter().filter(|m| m["role"] != "tool") {
                assert!(!part.to_string().contains(needle.answer));
            }
        }
    }

    #[test]
    fn tool_choice_sample_reaches_every_category() {
        let cases = cases::load(Suite::Planned).unwrap();
        let names = |cases: Vec<&Case>| -> BTreeSet<String> {
            cases.iter().map(|c| c.category.clone()).collect()
        };
        let sample = cases.iter().step_by(CASE_STEP).collect();
        assert_eq!(names(sample), names(cases.iter().collect()));
    }
}
