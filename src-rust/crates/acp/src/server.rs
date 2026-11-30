//! Top-level ACP request / notification dispatcher.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use agent_client_protocol_schema as acp;
use claurst_core::config::Settings;
use claurst_core::permissions::PermissionManager;
use serde_json::Value;
use tracing::{debug, info, warn};

use crate::connection::{Connection, Inbound};
use crate::extensions::ClientExtensions;
use crate::runtime::AgentRuntime;
use crate::sessions::{valid_session_id, SessionRegistry, SessionState};

/// The ACP agent: owns the connection, the per-directory runtimes, and the
/// session registry.
pub struct AgentServer {
    pub connection: Arc<Connection>,
    /// One runtime per session working directory, built on first use.
    pub runtimes: tokio::sync::Mutex<HashMap<PathBuf, Arc<AgentRuntime>>>,
    pub sessions: Arc<SessionRegistry>,
    pub client_capabilities: parking_lot::RwLock<acp::ClientCapabilities>,
}

impl AgentServer {
    pub fn new(connection: Arc<Connection>) -> Arc<Self> {
        Arc::new(Self {
            connection,
            runtimes: tokio::sync::Mutex::new(HashMap::new()),
            sessions: Arc::new(SessionRegistry::new()),
            client_capabilities: parking_lot::RwLock::new(acp::ClientCapabilities::default()),
        })
    }

    /// The runtime for `cwd`, building it (settings, context, MCP servers
    /// for that directory) the first time a session opens there.
    async fn runtime_for(&self, cwd: &std::path::Path) -> Result<Arc<AgentRuntime>, acp::Error> {
        let mut runtimes = self.runtimes.lock().await;
        if let Some(runtime) = runtimes.get(cwd) {
            return Ok(runtime.clone());
        }
        let cwd = cwd.to_path_buf();
        let runtime = AgentRuntime::build(cwd.clone()).await.map_err(|e| {
            acp::Error::new(
                i32::from(acp::ErrorCode::InternalError),
                format!("Failed to start the agent for {}: {e}", cwd.display()),
            )
        })?;
        let runtime = Arc::new(runtime);
        runtimes.insert(cwd, runtime.clone());
        Ok(runtime)
    }

    /// Dispatch a single inbound message. Spawns the actual handler on a
    /// background task so the reader loop stays responsive while a prompt
    /// is in flight. Returns the join handle so the caller can wait for
    /// in-flight work to finish before shutting down.
    pub fn dispatch(self: &Arc<Self>, msg: Inbound) -> tokio::task::JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            match msg {
                Inbound::Request { id, method, params } => {
                    let response = this.handle_request(&method, params).await;
                    let result = match response {
                        Ok(value) => this.connection.send_response(id, value).await,
                        Err(err) => this.connection.send_error_response(id, err).await,
                    };
                    if let Err(e) = result {
                        warn!(?e, method = %method, "ACP: failed to send response");
                    }
                }
                Inbound::Notification { method, params } => {
                    this.handle_notification(&method, params).await;
                }
            }
        })
    }

    async fn handle_request(
        self: &Arc<Self>,
        method: &str,
        params: Option<Value>,
    ) -> Result<Value, acp::Error> {
        debug!(method, "ACP: dispatch request");
        match method {
            "initialize" => {
                let req: acp::InitializeRequest = parse_params(params)?;
                let result = self.on_initialize(req).await?;
                serde_json::to_value(result).map_err(|_| acp::Error::internal_error())
            }
            "authenticate" => {
                let _req: acp::AuthenticateRequest = parse_params(params)?;
                // Claurst uses local credentials; clients don't need to authenticate.
                serde_json::to_value(acp::AuthenticateResponse::default())
                    .map_err(|_| acp::Error::internal_error())
            }
            "session/new" => {
                let req: acp::NewSessionRequest = parse_params(params)?;
                let result = self.on_new_session(req).await?;
                serde_json::to_value(result).map_err(|_| acp::Error::internal_error())
            }
            "session/load" => {
                let req: acp::LoadSessionRequest = parse_params(params)?;
                let result = self.on_load_session(req).await?;
                serde_json::to_value(result).map_err(|_| acp::Error::internal_error())
            }
            "session/prompt" => {
                let req: acp::PromptRequest = parse_params(params)?;
                let result = self.on_prompt(req).await?;
                serde_json::to_value(result).map_err(|_| acp::Error::internal_error())
            }
            crate::extensions::QUEUE_MESSAGE => {
                let req: QueueMessage = parse_params(params)?;
                let session = self.session_for(&req.session_id)?;
                Ok(match session.queue_message(req.text) {
                    Some(id) => serde_json::json!({ "queued": true, "id": id }),
                    None => serde_json::json!({ "queued": false }),
                })
            }
            crate::extensions::WARM => {
                let req: WarmRequest = parse_params(params)?;
                let session = self.session_for(&req.session_id)?;
                Ok(serde_json::json!({ "warming": crate::prompt::warm(session) }))
            }
            crate::extensions::UNQUEUE_MESSAGE => {
                let req: UnqueueMessage = parse_params(params)?;
                let session = self.session_for(&req.session_id)?;
                Ok(serde_json::json!({ "removed": session.unqueue_message(req.id) }))
            }
            other => {
                warn!(method = other, "ACP: method not found");
                Err(acp::Error::method_not_found())
            }
        }
    }

    async fn handle_notification(self: &Arc<Self>, method: &str, params: Option<Value>) {
        debug!(method, "ACP: dispatch notification");
        match method {
            "session/cancel" => {
                let parsed: Result<acp::CancelNotification, _> =
                    params.map(serde_json::from_value).unwrap_or(Err(serde::de::Error::custom(
                        "missing params",
                    )));
                match parsed {
                    Ok(notif) => {
                        if let Some(session) = self.sessions.get(&notif.session_id) {
                            // Only the running prompt is cancelled; the next
                            // prompt starts with a fresh token.
                            if session.cancel_turn() {
                                info!(session_id = %notif.session_id, "ACP: cancelling prompt");
                            } else {
                                debug!(session_id = %notif.session_id, "ACP: cancel with no prompt running");
                            }
                        }
                    }
                    Err(e) => warn!(?e, "ACP: malformed session/cancel notification"),
                }
            }
            other => {
                warn!(method = other, "ACP: ignoring unknown notification");
            }
        }
    }

    async fn on_initialize(
        self: &Arc<Self>,
        req: acp::InitializeRequest,
    ) -> Result<acp::InitializeResponse, acp::Error> {
        info!(
            client_version = ?req.client_info.as_ref().map(|i| (&i.name, &i.version)),
            "ACP: initialize"
        );
        *self.client_capabilities.write() = req.client_capabilities.clone();

        let agent_info = acp::Implementation::new("claurst", env!("CARGO_PKG_VERSION"))
            .title(Some("Claurst".to_string()));

        let mut response = acp::InitializeResponse::new(acp::ProtocolVersion::V1)
            .agent_capabilities(
                acp::AgentCapabilities::new()
                    // Sessions are saved in ~/.claurst/sessions like the
                    // CLI's, and `session/load` replays them.
                    .load_session(true)
                    // Images pass through when the session's provider accepts
                    // them and are replaced by a short note otherwise.
                    .prompt_capabilities(acp::PromptCapabilities::new().image(true))
                    .mcp_capabilities(acp::McpCapabilities::new())
                    // Input can be queued into a running prompt (extensions.rs).
                    .meta(
                        serde_json::json!({ "claurst": { "queueMessages": true, "sessionModel": true, "sessionAgents": true, "warmCache": true } })
                            .as_object()
                            .cloned(),
                    ),
            );
        response = response.agent_info(Some(agent_info));
        Ok(response)
    }

    async fn on_new_session(
        self: &Arc<Self>,
        req: acp::NewSessionRequest,
    ) -> Result<acp::NewSessionResponse, acp::Error> {
        if !req.cwd.is_absolute() {
            return Err(acp::Error::invalid_params()
                .data(Some(serde_json::json!({ "reason": "cwd must be absolute" }))));
        }
        let options = crate::options::SessionOptions::from_meta(req.meta.as_ref()).map_err(|reason| {
            acp::Error::invalid_params().data(Some(serde_json::json!({ "reason": reason })))
        })?;
        let runtime = self.runtime_for(&req.cwd).await?;
        options.check_agent(&runtime.config).map_err(|reason| {
            acp::Error::invalid_params().data(Some(serde_json::json!({ "reason": reason })))
        })?;
        let session_id = acp::SessionId::new(format!("acp-{}", uuid::Uuid::new_v4()));
        let permission_manager = self.permission_manager_for(&runtime, &req.cwd, &options);
        let state = SessionState::new(session_id.clone(), runtime, permission_manager);
        *state.append_system_prompt.lock() =
            crate::extensions::session_system_prompt(req.meta.as_ref());
        *state.options.lock() = options;
        info!(session_id = %session_id, cwd = %req.cwd.display(), "ACP: new session");

        // v1: ignore req.mcp_servers — agent uses settings.json MCP roster.
        if !req.mcp_servers.is_empty() {
            warn!(
                count = req.mcp_servers.len(),
                "ACP: session-specific MCP servers are not yet routed (v1) — using the configured servers for this directory"
            );
        }

        self.sessions.insert(state);
        Ok(acp::NewSessionResponse::new(session_id))
    }

    /// Reopen a session saved by this or an earlier process and replay its
    /// history to the client.
    async fn on_load_session(
        self: &Arc<Self>,
        req: acp::LoadSessionRequest,
    ) -> Result<acp::LoadSessionResponse, acp::Error> {
        if !req.cwd.is_absolute() {
            return Err(acp::Error::invalid_params()
                .data(Some(serde_json::json!({ "reason": "cwd must be absolute" }))));
        }
        let id = req.session_id.0.to_string();
        if !valid_session_id(&id) {
            return Err(acp::Error::invalid_params()
                .data(Some(serde_json::json!({ "reason": "invalid session id" }))));
        }
        let options = crate::options::SessionOptions::from_meta(req.meta.as_ref()).map_err(|reason| {
            acp::Error::invalid_params().data(Some(serde_json::json!({ "reason": reason })))
        })?;

        let state = match self.sessions.get(&req.session_id) {
            Some(state) => {
                if state.is_busy() {
                    return Err(acp::Error::new(
                        i32::from(acp::ErrorCode::InvalidRequest),
                        format!("Session {id} has a prompt running"),
                    ));
                }
                state
            }
            None => {
                let loaded = claurst_core::session_journal::load(
                    &claurst_core::history::sessions_dir(),
                    &id,
                )
                .map_err(|e| {
                    acp::Error::resource_not_found(Some(id.clone()))
                        .data(Some(serde_json::json!({ "reason": e.to_string() })))
                })?;
                let mut record = loaded.session;
                record.working_dir = Some(req.cwd.display().to_string());
                let runtime = self.runtime_for(&req.cwd).await?;
                options.check_agent(&runtime.config).map_err(|reason| {
                    acp::Error::invalid_params().data(Some(serde_json::json!({ "reason": reason })))
                })?;
                let permission_manager = self.permission_manager_for(&runtime, &req.cwd, &options);
                let state = SessionState::from_record(
                    req.session_id.clone(),
                    runtime,
                    permission_manager,
                    record,
                );
                // Take the session's lock now, so a session still open in
                // another claurst process is refused instead of losing the
                // turns saved here.
                state.journal.acquire().map_err(|e| {
                    acp::Error::new(i32::from(acp::ErrorCode::InvalidRequest), e.to_string())
                })?;
                self.sessions.insert(state.clone());
                info!(session_id = %id, cwd = %req.cwd.display(), "ACP: session loaded");
                state
            }
        };
        // The client restates its instructions on every load; none clears them.
        *state.append_system_prompt.lock() =
            crate::extensions::session_system_prompt(req.meta.as_ref());
        *state.options.lock() = options;

        let messages = state.messages.lock().clone();
        crate::replay::replay(&self.connection, &state.session_id, &messages).await;
        Ok(acp::LoadSessionResponse::new())
    }

    /// Permission rules for a session in `cwd`: the global rules (re-read so
    /// approvals saved by earlier sessions apply), the project's approvals,
    /// and the runtime's allow/deny lists.
    fn permission_manager_for(
        &self,
        runtime: &AgentRuntime,
        cwd: &std::path::Path,
        options: &crate::options::SessionOptions,
    ) -> PermissionManager {
        // Read the global rules fresh so approvals saved by earlier sessions
        // apply here too.
        let mode = runtime.config.permission_mode.clone();
        let permission_manager = match Settings::load_sync() {
            Ok(settings) => PermissionManager::new(mode, &settings),
            Err(e) => {
                warn!(error = %e, "ACP: could not reload settings, using the runtime's permission rules");
                PermissionManager::new(mode, &runtime.settings)
            }
        };
        // Project approvals for this cwd, and the configured allow/deny lists.
        let mut permission_manager = permission_manager.with_project_store(
            claurst_core::permissions::project_approvals_path(
                &Settings::config_dir(),
                &claurst_core::permissions::approvals_project_root(cwd),
            ),
        );
        // The session's own allow/deny rules come on top of the configured ones.
        let mut config = runtime.config.clone();
        options.apply_config(&mut config);
        permission_manager.sync_config(&config);
        permission_manager
    }

    fn session_for(&self, id: &acp::SessionId) -> Result<Arc<SessionState>, acp::Error> {
        self.sessions.get(id).ok_or_else(|| {
            acp::Error::invalid_params().data(Some(serde_json::json!({
                "reason": "unknown session",
                "sessionId": id,
            })))
        })
    }

    async fn on_prompt(
        self: &Arc<Self>,
        req: acp::PromptRequest,
    ) -> Result<acp::PromptResponse, acp::Error> {
        let session = match self.sessions.get(&req.session_id) {
            Some(s) => s,
            None => {
                return Err(acp::Error::invalid_params().data(Some(serde_json::json!({
                    "reason": "unknown session",
                    "sessionId": req.session_id,
                }))));
            }
        };
        let ext = ClientExtensions::from_capabilities(&self.client_capabilities.read());
        crate::prompt::handle(self.connection.clone(), session, req, ext).await
    }
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct WarmRequest {
    session_id: acp::SessionId,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct QueueMessage {
    session_id: acp::SessionId,
    text: String,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct UnqueueMessage {
    session_id: acp::SessionId,
    id: u64,
}

fn parse_params<T: serde::de::DeserializeOwned>(params: Option<Value>) -> Result<T, acp::Error> {
    let value = params.ok_or_else(acp::Error::invalid_params)?;
    serde_json::from_value(value).map_err(|e| {
        acp::Error::invalid_params().data(Some(serde_json::json!({ "deserialize_error": e.to_string() })))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Deserialize, PartialEq, Debug)]
    struct Params {
        name: String,
    }

    #[test]
    fn parse_params_missing_returns_invalid_params_error() {
        let result: Result<Params, acp::Error> = parse_params(None);
        let err = result.expect_err("None params should be rejected");
        assert_eq!(err.code, acp::ErrorCode::InvalidParams);
    }

    #[test]
    fn parse_params_deserializes_matching_shape() {
        let value = serde_json::json!({ "name": "claurst" });
        let result: Params = parse_params(Some(value)).expect("valid params should parse");
        assert_eq!(result, Params { name: "claurst".to_string() });
    }

    #[test]
    fn parse_params_mismatched_shape_returns_invalid_params_error_with_detail() {
        let value = serde_json::json!({ "wrong_field": 1 });
        let result: Result<Params, acp::Error> = parse_params(Some(value));
        let err = result.expect_err("mismatched shape should be rejected");
        assert_eq!(err.code, acp::ErrorCode::InvalidParams);
        assert!(err.data.is_some());
    }
}
