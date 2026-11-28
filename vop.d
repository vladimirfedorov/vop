// V Operator
import std.stdio;
import std.net.curl;
import std.conv;
import std.json;
import std.string;
import core.stdc.stdlib;
import std.algorithm;
import std.array;
import std.file : readText, FileException;
import std.path : extension;
import std.utf : UTFException;

struct Model {
	string name;
	string model;
	this(JSONValue json) {
		this.name = json["name"].str;
		this.model = json["model"].str;
	}
}

struct Models {
	Model[] models;
	this(JSONValue json) {
		foreach(model; json["models"].array) models ~= Model(model);
	}
}

struct Chunk {
	string model;
	string createdAt;
	string thinking;
	string response;
	bool done;
	this(JSONValue json) {
		this.model = json["model"].str;
		this.createdAt = json["created_at"].str;
		// Only thinking models send this field
		if (auto thinking = "thinking" in json) this.thinking = thinking.str;
		this.response = json["response"].str;
		this.done = json["done"].boolean;
	}
}

struct FinalStats {
	string doneReason;
	long[] context;
    long   totalDuration;
    long   loadDuration;
    long   promptEvalCount;
    long   promptEvalCachedCount;
    long   promptEvalDuration;
    long   evalCount;
    long   evalDuration;
    this(JSONValue json) {
    	this.doneReason = json["done_reason"].str;
    	this.context = json["context"].array.map!(v => v.integer).array;
    	this.totalDuration = json["total_duration"].integer;
    	this.loadDuration = json["load_duration"].integer;
    	this.promptEvalCount = json["prompt_eval_count"].integer;
    	this.promptEvalCachedCount = json["prompt_eval_cached_count"].integer;
    	this.promptEvalDuration = json["prompt_eval_duration"].integer;
    	this.evalCount = json["eval_count"].integer;
    	this.evalDuration = json["eval_duration"].integer;
    }
}

struct ToolCall {
	string id;
	string name;
	JSONValue arguments;
	this(JSONValue json) {
		if (auto id = "id" in json) this.id = id.str;
		this.name = json["function"]["name"].str;
		this.arguments = json["function"]["arguments"];
	}
	JSONValue toJSON() {
		JSONValue fn = ["name": name];
		fn["arguments"] = arguments;
		JSONValue json = ["function": fn];
		if (id.length) json["id"] = id;
		return json;
	}
}

struct Message {
	string role;
	string content;
	string thinking;
	ToolCall[] toolCalls;
	string toolName;
	string toolCallId;
	JSONValue toJSON() {
		JSONValue json = ["role": role, "content": content];
		if (thinking.length) json["thinking"] = thinking;
		if (toolCalls.length) json["tool_calls"] = toolCalls.map!(c => c.toJSON).array;
		if (toolName.length) json["tool_name"] = toolName;
		if (toolCallId.length) json["tool_call_id"] = toolCallId;
		return json;
	}
}

struct ChatChunk {
	string content;
	string thinking;
	ToolCall[] toolCalls;
	bool done;
	this(JSONValue json) {
		if (auto message = "message" in json) {
			this.content = (*message)["content"].str;
			if (auto thinking = "thinking" in *message) this.thinking = thinking.str;
			if (auto calls = "tool_calls" in *message) this.toolCalls = calls.array.map!(c => ToolCall(c)).array;
		}
		this.done = json["done"].boolean;
	}
}

enum providerUrl = "http://localhost:11434";

enum toolsJson = `[
	{"type": "function", "function": {
		"name": "run_shell",
		"description": "Run a shell command in the current directory and return its combined stdout and stderr",
		"parameters": {"type": "object", "required": ["command"], "properties": {
			"command": {"type": "string", "description": "The command to run"}}}}},
	{"type": "function", "function": {
		"name": "read_file",
		"description": "Read a text file",
		"parameters": {"type": "object", "required": ["path"], "properties": {
			"path": {"type": "string", "description": "Path to the file"}}}}},
	{"type": "function", "function": {
		"name": "write_file",
		"description": "Create or overwrite a file with the given content",
		"parameters": {"type": "object", "required": ["path", "content"], "properties": {
			"path": {"type": "string", "description": "Path to the file"},
			"content": {"type": "string", "description": "The full new content of the file"}}}}},
	{"type": "function", "function": {
		"name": "edit_file",
		"description": "Replace an exact piece of text in a file. old_string must appear exactly once; include surrounding lines to make it unique.",
		"parameters": {"type": "object", "required": ["path", "old_string", "new_string"], "properties": {
			"path": {"type": "string", "description": "Path to the file"},
			"old_string": {"type": "string", "description": "The exact text to replace"},
			"new_string": {"type": "string", "description": "The replacement text"}}}}}
]`;

string selectedModel;
string systemPrompt;
Message[] history;

Message[] buildMessages(Message[] turns) {
	if (!systemPrompt.length) return turns;
	return Message("system", systemPrompt) ~ turns;
}

Models getModels() {
	string body = get(providerUrl ~ "/api/tags").to!string;
	return Models(parseJSON(body));
}

void writePrompt() {
	write("> ");
	stdout.flush;
}

void writeModels(Models models) {
	foreach(model; models.models) {
		write(model.model.strip("\""), "  ");
		stdout.flush;
	}
	writeln;
}

void selectModel(string model) {
	selectedModel = model;
	writeln("Selected model: ", model);
}

enum dimColor = "\x1b[2m";
enum resetColor = "\x1b[0m";

// `inThinking` tracks whether thinking output is in progress
// the color switches when the stream switches between thinking and response.
struct StreamPrinter {
	bool inThinking;

	void print(string thinking, string text) {
		if (thinking.length) {
			if (!inThinking) {
				write(dimColor);
				inThinking = true;
			}
			write(thinking);
		}
		if (text.length) {
			if (inThinking) {
				write(resetColor, "\n");
				inThinking = false;
			}
			write(text);
		}
		stdout.flush;
	}

	void finish() {
		if (inThinking) {
			write(resetColor);
			inThinking = false;
		}
		stdout.flush;
	}
}

void streamPost(string url, JSONValue body, void delegate(JSONValue) onJson) {
	HTTP http = HTTP(url);
	http.method = HTTP.Method.post;
	http.addRequestHeader("User-Agent", "v-op/1.0");
	http.addRequestHeader("Accept", "application/json");
	http.setPostData(body.toString, "application/json");

	void handleLine(string line) {
		JSONValue json = parseJSON(line);
		// Ollama reports failures as {"error": "..."} instead of a chunk
		if (auto err = "error" in json) throw new Exception("Ollama error: " ~ err.str);
		onJson(json);
	}

	string buffer;
	Exception failure;
	http.onReceive = delegate size_t(ubyte[] data) {
		// libcurl calls this from C, so exceptions must not propagate out of it
		try {
			buffer ~= cast(string) data;
			while (true) {
				long idx = buffer.indexOf('\n');
				if (idx < 0) break;
				string line = buffer[0 .. idx];
				buffer = buffer[idx + 1 .. $];
				if (line.length) handleLine(line);
			}
		} catch (Exception e) {
			failure = e;
			return 0;   // aborts the transfer
		}
		return data.length;   // bytes consumed
	};

	try http.perform();
	catch (CurlException e) {
		if (failure is null) throw e;
	}
	if (failure !is null) throw failure;
	if (buffer.length) handleLine(buffer);
}

void generate(string prompt) {
	JSONValue body = ["model": selectedModel, "prompt": prompt];
	StreamPrinter printer;
	scope(exit) printer.finish();   // resets color in case the stream/connection fails
	streamPost(providerUrl ~ "/api/generate", body, (JSONValue json) {
		Chunk chunk = Chunk(json);
		printer.print(chunk.thinking, chunk.response);
	});
	writeln;
}

Message chat(Message[] messages) {
	JSONValue body;
	body["model"] = selectedModel;
	body["messages"] = messages.map!(m => m.toJSON).array;
	body["tools"] = parseJSON(toolsJson);
	Message reply = Message("assistant");
	StreamPrinter printer;
	scope(exit) printer.finish();
	streamPost(providerUrl ~ "/api/chat", body, (JSONValue json) {
		ChatChunk chunk = ChatChunk(json);
		reply.content ~= chunk.content;
		reply.thinking ~= chunk.thinking;
		reply.toolCalls ~= chunk.toolCalls;
		printer.print(chunk.thinking, chunk.content);
	});
	writeln;
	return reply;
}

bool checkModel() {
	if (selectedModel.length) return true;
	writeln("No model selected. Use /models and /model <name>.");
	return false;
}

void setSystemPrompt(string text) {
	if (!text.length) {
		writeln("System prompt: ", systemPrompt.length ? systemPrompt : "(none)");
	} else if (text == "clear") {
		systemPrompt = null;
		writeln("System prompt cleared.");
	} else {
		systemPrompt = text;
		writeln("System prompt set.");
	}
}

void clearHistory() {
	history = null;
	writeln("Conversation cleared.");
}

void writeHistory() {
	Message[] messages = buildMessages(history);
	if (!messages.length) writeln("(empty)");
	foreach (message; messages) writeln(message.role, ": ", message.content);
}

void generateCommand(string prompt) {
	if (!prompt.length) {
		writeln("Usage: /generate <prompt>");
		return;
	}
	if (checkModel) generate(attachFiles(prompt));
}

enum helpText = 
`/help               Show this help
/models             List available models
/model <name>       Select a model
/system [text]      Show or set the system prompt
/system clear       Remove the system prompt
/history            Show the conversation
/clear              Start a new conversation
/generate <prompt>  One-shot prompt, not added to the conversation
/exit               Quit

@<file>             Attach a file to a message or /generate prompt`;

void execCommand(string command, string tail, string[] p) {
	switch (command) {
		case "/help": writeln(helpText); break;
		case "/exit": exit(0); break;
		case "/models": writeModels(getModels); break;
		case "/model": selectModel(tail.strip); break;
		case "/system": setSystemPrompt(tail.strip); break;
		case "/clear": clearHistory; break;
		case "/history": writeHistory; break;
		case "/generate": generateCommand(tail.strip); break;
		default: writeln("Unknown command: ", command, " (type /help for a list)");
	}
}

string[] fileReferences(string text) {
	string[] paths;
	foreach (word; text.split) {
		if (!word.startsWith("@")) continue;
		// Drop sentence punctuation, as in "Explain @a.ext."
		string path = word[1 .. $].stripRight(".,;:!?)");
		if (path.length && !paths.canFind(path)) paths ~= path;
	}
	return paths;
}

string fileBlock(string path) {
	string contents = readText(path);
	if (contents.length && !contents.endsWith("\n")) contents ~= "\n";
	string lang = path.extension.stripLeft(".");
	return "File: " ~ path ~ "\n```" ~ lang ~ "\n" ~ contents ~ "```";
}

string attachFiles(string text) {
	string[] blocks;
	foreach (path; fileReferences(text)) {
		try blocks ~= fileBlock(path);
		catch (FileException e) writeln("Warning: ", e.msg);
		catch (UTFException) writeln("Warning: ", path, " is not a UTF-8 text file");
	}
	if (!blocks.length) return text;
	return text ~ "\n\n" ~ blocks.join("\n\n");
}

void addUserText(string text) {
	if (!checkModel) return;
	Message[] pending = history ~ Message("user", attachFiles(text));
	Message reply = chat(buildMessages(pending));
	foreach (call; reply.toolCalls) writeln("Tool call: ", call.name, " ", call.arguments.toString);
	history = pending ~ reply;
}

int main(string[] args) {
	string s;
	writeln("vop v.0.0.1");
	writePrompt;
	while ((s = readln().strip) !is null) {
		if (s.length == 0) {
			writePrompt;
			continue;
		}
		try {
			if (s[0] == '/') {
				string[] p = s.split(" ");
				string command = p[0];
				string tail = s[command.length .. $];
				execCommand(command, tail, p);
			} else {
				addUserText(s);
			}
		} catch (Exception e) {
			writeln(e.msg);
		}
		writePrompt;
	}
	return 0;
}
