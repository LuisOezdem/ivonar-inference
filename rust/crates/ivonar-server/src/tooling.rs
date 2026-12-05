use ivonar_engine::tools::{self, Json};
use serde_json::Value;

pub use ivonar_engine::tools::{ToolCall, ToolConfig, Toolbox, VisibleText};

pub fn config(calculator: bool, clock: bool, max_rounds: usize) -> ToolConfig {
    ToolConfig { calculator, clock, max_rounds, ..ToolConfig::default() }
}

pub fn disabled_config() -> ToolConfig {
    config(false, false, ToolConfig::default().max_rounds)
}

pub fn enabled(config: &ToolConfig) -> Vec<String> {
    config.enabled()
}

pub fn calculator_on(config: &ToolConfig) -> bool {
    config.calculator
}

pub fn clock_on(config: &ToolConfig) -> bool {
    config.clock
}

pub fn max_rounds(config: &ToolConfig) -> usize {
    config.max_rounds
}

pub fn set_calculator(config: &mut ToolConfig, flag: bool) {
    config.calculator = flag;
}

pub fn set_clock(config: &mut ToolConfig, flag: bool) {
    config.clock = flag;
}

pub fn toolbox(config: &ToolConfig, builtin: Option<&[String]>, client: &[Value], prefix: &str) -> Result<Toolbox, String> {
    let client: Vec<Json> = client.iter().map(Json::from_serde).collect();
    config.toolbox(builtin, &client, prefix)
}

pub fn active(toolbox: &Toolbox) -> bool {
    toolbox.active()
}

pub fn lines(toolbox: &Toolbox) -> Vec<String> {
    toolbox.lines()
}

pub fn prefix(toolbox: &Toolbox) -> String {
    toolbox.prefix.clone()
}

pub fn max_rounds_of(toolbox: &Toolbox) -> usize {
    toolbox.max_rounds
}

pub fn is_final(toolbox: &Toolbox, name: &str) -> bool {
    toolbox.is_final(name)
}

pub fn is_client(toolbox: &Toolbox, name: &str) -> bool {
    toolbox.is_client(name)
}

pub fn prepare(toolbox: &Toolbox, call: ToolCall) -> ToolCall {
    match toolbox.prepare(&call) {
        Ok(prepared) => prepared,
        Err(error) => {
            let mut failed = call;
            failed.error = Some(error);
            failed
        }
    }
}

pub fn execute(toolbox: &Toolbox, call: &ToolCall) -> String {
    toolbox.execute(call).unwrap_or_else(|error| tools::error_result(&error))
}

pub fn final_only() -> Toolbox {
    Toolbox { definitions: vec![tools::final_answer_definition()], ..Toolbox::default() }
}

pub fn final_answer_text(call: &ToolCall) -> String {
    tools::final_answer_text(call)
}

pub fn parse_tool_calls(text: &str) -> Vec<ToolCall> {
    tools::parse_tool_calls(text, false)
}

pub fn broken_call(error: &str) -> ToolCall {
    let mut call = ToolCall::new("", Vec::new());
    call.error = Some(error.to_string());
    call
}

pub fn arguments_value(call: &ToolCall) -> Value {
    Json::Object(call.arguments.clone()).to_serde()
}

pub fn openai(call: &ToolCall) -> Value {
    call.as_openai().to_serde()
}

pub fn definition_name(definition: &Value) -> Result<String, String> {
    tools::definition_name(&Json::from_serde(definition))
}

pub fn normalized_definition(tool: &Value) -> Result<Value, String> {
    tools::normalized_definition(&Json::from_serde(tool)).map(|definition| definition.to_serde())
}

pub fn tool_call_text(name: &str, arguments: &Value) -> String {
    tools::tool_call_text(name, &Json::from_serde(arguments))
}
