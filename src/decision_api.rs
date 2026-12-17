//! HTTP server for NVIDIA Nemotron Decision models (`POST /v1/systemone`, `POST /v1/decisions`,
//! `GET /v1/models`, `GET /health`).

use anyhow::Result;
use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::arch::decision::{
    build_question_body, format_shared_question_block, format_shared_state_prefix,
    format_single_read_prompt, format_state_value, DecisionModel, DecisionTokenizer,
};

pub struct DecisionAppState {
    pub model: Mutex<DecisionModel>,
    pub tokenizer: DecisionTokenizer,
    pub model_name: String,
    pub default_layout: String,
    pub max_input_tokens: usize,
    pub max_questions: usize,
}

#[derive(Debug, Deserialize)]
pub struct DecisionReadKwargs {
    pub decision_attention_layout: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct DecisionQuestionReq {
    #[serde(rename = "type")]
    pub q_type: String,
    pub instructions: String,
    #[serde(default)]
    pub criteria: Option<Map<String, Value>>,
    #[serde(default)]
    pub options: Option<Map<String, Value>>,
    #[serde(default)]
    pub labels: Option<Vec<String>>,
    #[serde(default)]
    pub temperature: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub struct DecisionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub state: Value,
    pub questions: Map<String, Value>,
    #[serde(default)]
    pub read_kwargs: Option<DecisionReadKwargs>,
}

#[derive(Debug, Serialize)]
struct DecisionUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

pub fn build_decision_router(state: Arc<DecisionAppState>) -> Router {
    Router::new()
        .route("/v1/systemone", post(handle_decision))
        .route("/v1/decisions", post(handle_decision))
        .route("/v1/models", get(handle_models))
        .route("/health", get(handle_health))
        .with_state(state)
}

async fn handle_health() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

async fn handle_models(State(state): State<Arc<DecisionAppState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_name,
            "object": "model",
            "owned_by": "tortoise",
            "capabilities": ["decision", "systemone"]
        }]
    }))
}

async fn handle_decision(
    State(state): State<Arc<DecisionAppState>>,
    Json(req): Json<DecisionRequest>,
) -> impl IntoResponse {
    match execute_decision(&state, req).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": e.to_string(), "type": "invalid_request_error" } })),
        )
            .into_response(),
    }
}

struct ParsedQuestion {
    name: String,
    q_type: String,
    body: String,
    option_keys: Vec<String>,
    temperature: f32,
}

async fn execute_decision(state: &Arc<DecisionAppState>, req: DecisionRequest) -> Result<Value> {
    if req.questions.is_empty() {
        anyhow::bail!("'questions' must contain at least one entry");
    }
    if req.questions.len() > state.max_questions {
        anyhow::bail!(
            "Too many questions: {} (max {})",
            req.questions.len(),
            state.max_questions
        );
    }

    let layout = req
        .read_kwargs
        .as_ref()
        .and_then(|rk| rk.decision_attention_layout.clone())
        .unwrap_or_else(|| state.default_layout.clone());

    let state_text = format_state_value(&req.state);

    let model = state.model.lock().await;
    let spec = &model.config.spec;

    let mut parsed_questions = Vec::with_capacity(req.questions.len());
    for (q_name, q_val) in &req.questions {
        let q_req: DecisionQuestionReq = serde_json::from_value(q_val.clone())
            .map_err(|e| anyhow::anyhow!("Invalid question '{}': {}", q_name, e))?;

        // Accept `criteria`, `options`, or `labels: ["a", "b"]`
        let owned_map: Option<Map<String, Value>> = if let Some(ref c) = q_req.criteria {
            Some(c.clone())
        } else if let Some(ref o) = q_req.options {
            Some(o.clone())
        } else if let Some(ref l) = q_req.labels {
            let mut m = Map::new();
            for item in l {
                m.insert(item.clone(), Value::String(String::new()));
            }
            Some(m)
        } else {
            None
        };

        let (body, option_keys, _codes) = build_question_body(
            &q_req.q_type,
            &q_req.instructions,
            owned_map.as_ref(),
            &spec.labels,
            &spec.noul_options,
        )?;
        let temp = q_req.temperature.unwrap_or(match q_req.q_type.as_str() {
            "noul" => spec.temperature.noul,
            "score" => spec.temperature.score,
            _ => spec.temperature.choice,
        });
        parsed_questions.push(ParsedQuestion {
            name: q_name.clone(),
            q_type: q_req.q_type,
            body,
            option_keys,
            temperature: temp,
        });
    }

    let mut answers = Map::new();
    let mut total_prompt_tokens = 0usize;

    if layout == "state_sees_no_questions" && parsed_questions.len() > 1 {
        // Throughput mode: encode shared state once (block 0), then each question as block 1..=Q
        let state_prefix = format_shared_state_prefix(&state_text);
        let mut token_ids = state.tokenizer.encode(&state_prefix);
        token_ids.push(model.config.state_end_token_id);
        let mut block_ids = vec![0i32; token_ids.len()];
        let mut readout_positions = Vec::with_capacity(parsed_questions.len());

        for (qi, pq) in parsed_questions.iter().enumerate() {
            let q_text = format_shared_question_block(&pq.body);
            let q_toks = state.tokenizer.encode(&q_text);
            let q_blk = (qi + 1) as i32;
            token_ids.extend_from_slice(&q_toks);
            block_ids.extend(std::iter::repeat(q_blk).take(q_toks.len()));
            readout_positions.push(token_ids.len() - 1);
        }

        total_prompt_tokens = token_ids.len();
        if total_prompt_tokens > state.max_input_tokens {
            anyhow::bail!(
                "Shared-state read length {} exceeds max_input_tokens {}",
                total_prompt_tokens,
                state.max_input_tokens
            );
        }

        let logits_list = model.forward_read(&token_ids, Some(&block_ids), &readout_positions)?;
        for (pq, logits) in parsed_questions.iter().zip(logits_list.iter()) {
            let ans = format_answer(&model, pq, logits);
            answers.insert(pq.name.clone(), ans);
        }
    } else {
        // Accuracy mode (default: `state_sees_own_question`): independent bidirectional read per question
        for pq in &parsed_questions {
            let prompt = format_single_read_prompt(&state_text, &pq.body);
            let token_ids = state.tokenizer.encode(&prompt);
            if token_ids.len() > state.max_input_tokens {
                anyhow::bail!(
                    "Question '{}' read length {} exceeds max_input_tokens {}",
                    pq.name,
                    token_ids.len(),
                    state.max_input_tokens
                );
            }
            total_prompt_tokens += token_ids.len();
            let readout_pos = token_ids.len() - 1;
            let logits_list = model.forward_read(&token_ids, None, &[readout_pos])?;
            let ans = format_answer(&model, pq, &logits_list[0]);
            answers.insert(pq.name.clone(), ans);
        }
    }

    Ok(json!({
        "model": req.model.unwrap_or_else(|| state.model_name.clone()),
        "answers": answers,
        "usage": DecisionUsage {
            prompt_tokens: total_prompt_tokens,
            total_tokens: total_prompt_tokens,
        }
    }))
}

fn format_answer(model: &DecisionModel, pq: &ParsedQuestion, logits: &[f32]) -> Value {
    match pq.q_type.as_str() {
        "noul" => {
            let probs = model.score_candidates(logits, &model.noul_label_ids, pq.temperature);
            let p_false = probs.first().copied().unwrap_or(0.5);
            let p_true = probs.get(1).copied().unwrap_or(0.5);
            let conf = p_false.max(p_true);
            json!({
                "noul": p_true,
                "probabilities": { "false": p_false, "true": p_true },
                "confidence": conf
            })
        }
        "score" => {
            let n = pq.option_keys.len();
            let probs = model.score_candidates(logits, &model.choice_label_ids[..n], pq.temperature);
            let mut prob_map = Map::new();
            let mut expected = 0.0f64;
            let mut best_p = 0.0f64;
            let mut best_idx = 0usize;
            for (i, (k, &p)) in pq.option_keys.iter().zip(probs.iter()).enumerate() {
                prob_map.insert(k.clone(), json!(p));
                expected += (i as f64) * p;
                if p > best_p {
                    best_p = p;
                    best_idx = i;
                }
            }
            json!({
                "score": expected,
                "expected_index": expected,
                "choice": pq.option_keys[best_idx],
                "probabilities": prob_map,
                "confidence": best_p
            })
        }
        _ => {
            // "choice"
            let n = pq.option_keys.len();
            let probs = model.score_candidates(logits, &model.choice_label_ids[..n], pq.temperature);
            let mut prob_map = Map::new();
            let mut best_p = -1.0f64;
            let mut best_idx = 0usize;
            for (i, (k, &p)) in pq.option_keys.iter().zip(probs.iter()).enumerate() {
                prob_map.insert(k.clone(), json!(p));
                if p > best_p {
                    best_p = p;
                    best_idx = i;
                }
            }
            json!({
                "choice": pq.option_keys[best_idx],
                "probabilities": prob_map,
                "confidence": best_p
            })
        }
    }
}
