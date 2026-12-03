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
static import std.file;
import std.path : extension;
import std.utf : UTFException;
import std.process : spawnShell, pipe, wait, Pid, Config;
import std.encoding : sanitize;
import core.stdc.signal : signal, SIGINT;
import core.sys.posix.poll : poll, pollfd, POLLIN;
import core.sys.posix.termios;
import core.sys.posix.unistd : isatty, read, _exit, setpgid;
static import core.sys.posix.unistd;
static import core.sys.posix.signal;
import std.range : walkLength;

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
		"description": "Read a text file, or only lines start_line to end_line of it. For an overview, use describe_file first.",
		"parameters": {"type": "object", "required": ["path"], "properties": {
			"path": {"type": "string", "description": "Path to the file"},
			"start_line": {"type": "integer", "description": "First line to read, counted from 1. Use the line numbers from describe_file."},
			"end_line": {"type": "integer", "description": "Last line to read, inclusive"}}}}},
	{"type": "function", "function": {
		"name": "describe_file",
		"description": "Get an overview of a file: its size and its top-level lines (declarations) with line numbers and a one-line description of each. Use it before read_file to understand a file without reading it whole.",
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
	// libcurl also calls this about once a second while it waits for the model
	http.onProgress = delegate int(size_t dlTotal, size_t dlNow, size_t ulTotal, size_t ulNow) {
		if (!escapePressed) return 0;
		failure = new Interrupted;
		return 1;   // aborts the transfer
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
	string[] entries = buildMessages(history)
		.filter!(m => m.role != "tool" && !m.toolCalls.length)
		.map!(m => m.role ~ ": " ~ m.content)
		.array;
	writeln(entries.length ? entries.join("\n\n") : "(empty)");
}

void generateCommand(string prompt) {
	if (!prompt.length) {
		writeln("Usage: /generate <prompt>");
		return;
	}
	if (!checkModel) return;
	enterKeyMode;
	scope(exit) leaveKeyMode;
	try generate(attachFiles(prompt));
	catch (Interrupted e) writeln("\n", e.msg);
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

enum maxToolOutput = 20_000;
enum maxDescribeInput = 64_000;

__gshared int shellGroup;

void killShellGroup() nothrow @nogc {
	core.sys.posix.signal.kill(-shellGroup, core.sys.posix.signal.SIGKILL);
}

void waitForOutput(int fd) {
	pollfd[2] fds = [pollfd(fd, POLLIN), pollfd(0, POLLIN)];
	uint count = interactive ? 2 : 1;
	while (true) {
		if (poll(fds.ptr, count, -1) < 0) return;
		if (fds[0].revents) return;
		if (fds[1].revents & POLLIN) checkEscape;
		else count = 1;
	}
}

string runShell(string command) {
	auto output = pipe();
	// A process group of its own lets Esc stop everything the command started, not only the shell
	Config config = { preExecFunction: () @trusted @nogc nothrow => setpgid(0, 0) == 0 };
	// The command must not read from the terminal, which vop is reading prompts from
	Pid pid = spawnShell(command, File("/dev/null"), output.writeEnd, output.writeEnd, null, config);
	shellGroup = pid.osHandle;
	scope(exit) shellGroup = 0;
	scope(failure) {
		killShellGroup;
		wait(pid);
	}
	int fd = output.readEnd.fileno;
	ubyte[4096] chunk;
	ubyte[] bytes;
	bool truncated;
	while (true) {
		waitForOutput(fd);
		auto count = read(fd, chunk.ptr, chunk.length);
		if (count <= 0) break;
		bytes ~= chunk[0 .. count];
		if (bytes.length > maxToolOutput) {
			truncated = true;
			killShellGroup;
			break;
		}
	}
	int status = wait(pid);
	// Shell output may be binary or cut mid-character, and JSON needs valid UTF-8
	string result = sanitize(cast(string) bytes[0 .. min($, maxToolOutput)]);
	if (truncated) result ~= "\n[truncated]";
	else if (status != 0) result ~= "\n(exit code " ~ status.to!string ~ ")";
	return result;
}

string stringArg(JSONValue args, string key) {
	auto value = key in args;
	if (value is null || value.type != JSONType.string) throw new Exception("missing string argument: " ~ key);
	return value.str;
}

long intArg(JSONValue args, string key, long fallback) {
	auto value = key in args;
	if (value is null || value.type == JSONType.null_) return fallback;
	if (value.type == JSONType.integer) return value.integer;
	// Small models sometimes send numbers as strings
	if (value.type == JSONType.string) {
		try return value.str.strip.to!long;
		catch (ConvException) {}
	}
	throw new Exception("argument " ~ key ~ " must be an integer");
}

string truncateOutput(string text, size_t limit = maxToolOutput) {
	if (text.length <= limit) return text;
	return sanitize(text[0 .. limit]) ~ "\n[truncated]";
}

string readFile(string path, long start = 1, long end = long.max) {
	string text = readText(path);
	if (start <= 1 && end == long.max) return truncateOutput(text);
	string[] lines = text.splitLines(KeepTerminator.yes);
	long total = lines.length;
	long first = max(start, 1);
	long last = min(end, total);
	if (first > last) throw new Exception("no lines in that range, " ~ path ~ " has " ~ total.to!string ~ " lines");
	return truncateOutput("Lines " ~ first.to!string ~ "-" ~ last.to!string ~ " of " ~ total.to!string ~ ":\n"
		~ lines[first - 1 .. last].join);
}

struct OutlineEntry {
	long line;
	string text;
	string description;
	string toString() const {
		string entry = line.to!string ~ ": " ~ text;
		return description.length ? entry ~ "  -- " ~ description : entry;
	}
}

OutlineEntry[] outline(string text) {
	OutlineEntry[] entries;
	foreach (i, line; text.splitLines) {
		if (!line.length || line[0] == ' ' || line[0] == '\t') continue;
		if (line.strip.all!(c => "})];,`".canFind(c))) continue;
		entries ~= OutlineEntry(i + 1, line.stripRight);
	}
	return entries;
}

enum descriptionsSchema = `{"type": "object", "required": ["descriptions"], "properties": {
	"descriptions": {"type": "array", "items": {"type": "object", "required": ["line", "description"], "properties": {
		"line": {"type": "integer"},
		"description": {"type": "string"}}}}}}`;

void addDescriptions(string path, OutlineEntry[] entries) {
	if (!entries.length) return;
	string prompt = "Below are a file and a list of its top-level lines with their line numbers. "
		~ "For each listed line that declares something, write a short one-line description of what it does, "
		~ "without repeating its name, e.g. \"fetches the installed models from the server\". "
		~ "Skip imports, comments, and lines that are not declarations.\n\n"
		~ truncateOutput(fileBlock(path), maxDescribeInput) ~ "\n\nLines:\n" ~ entries.map!(e => e.toString).join("\n");
	JSONValue body = ["model": selectedModel, "prompt": prompt];
	body["format"] = parseJSON(descriptionsSchema);
	// Thinking made this call take minutes, and models without thinking accept false too
	body["think"] = false;
	string response;
	streamPost(providerUrl ~ "/api/generate", body, (JSONValue json) {
		response ~= Chunk(json).response;
	});
	string[long] descriptions;
	foreach (item; parseJSON(response)["descriptions"].array)
		descriptions[item["line"].integer] = item["description"].str;
	foreach (ref entry; entries)
		if (auto description = entry.line in descriptions) entry.description = *description;
}

string describeFile(string path) {
	string text = readText(path);
	OutlineEntry[] entries = outline(text);
	string result = path ~ ": " ~ text.splitLines.length.to!string ~ " lines, " ~ text.length.to!string ~ " bytes\n";
	try addDescriptions(path, entries);
	catch (Interrupted e) throw e;
	catch (Exception e) result ~= "(descriptions unavailable: " ~ e.msg ~ ")\n";
	return truncateOutput(result ~ entries.map!(e => e.toString).join("\n"));
}

string writeFile(string path, string content) {
	std.file.write(path, content);
	return "Wrote " ~ content.length.to!string ~ " bytes to " ~ path;
}

string editFile(string path, string oldString, string newString) {
	if (!oldString.length) throw new Exception("old_string must not be empty");
	string text = readText(path);
	size_t matches = text.count(oldString);
	if (matches == 0) throw new Exception("old_string not found in " ~ path);
	if (matches > 1) throw new Exception("old_string found " ~ matches.to!string ~ " times in " ~ path
		~ ", include more surrounding lines to make it unique");
	std.file.write(path, text.replace(oldString, newString));
	return "Edited " ~ path;
}

string runTool(ToolCall call) {
	JSONValue args = call.arguments;
	try {
		switch (call.name) {
			case "run_shell": return runShell(stringArg(args, "command"));
			case "read_file":
				return readFile(stringArg(args, "path"), intArg(args, "start_line", 1), intArg(args, "end_line", long.max));
			case "describe_file": return describeFile(stringArg(args, "path"));
			case "write_file": return writeFile(stringArg(args, "path"), stringArg(args, "content"));
			case "edit_file":
				return editFile(stringArg(args, "path"), stringArg(args, "old_string"), stringArg(args, "new_string"));
			default: return "Error: unknown tool " ~ call.name;
		}
	} catch (Interrupted e) {
		throw e;
	} catch (Exception e) {
		return "Error: " ~ e.msg;
	}
}

void describeCall(ToolCall call) {
	string arg(string key) {
		try return stringArg(call.arguments, key);
		catch (Exception) return "(missing " ~ key ~ ")";
	}
	string range() {
		try {
			long start = intArg(call.arguments, "start_line", 1);
			long end = intArg(call.arguments, "end_line", long.max);
			if (start <= 1 && end == long.max) return "";
			return " (lines " ~ start.to!string ~ "-" ~ (end == long.max ? "end" : end.to!string) ~ ")";
		} catch (Exception) return " (invalid line range)";
	}
	switch (call.name) {
		case "run_shell": writeln("Run: ", arg("command")); break;
		case "read_file": writeln("Read: ", arg("path"), range); break;
		case "describe_file": writeln("Describe: ", arg("path")); break;
		case "write_file": writeln("Write: ", arg("path"), "\n", arg("content")); break;
		case "edit_file":
			writeln("Edit: ", arg("path"), "\nReplace:\n", arg("old_string"), "\nWith:\n", arg("new_string"));
			break;
		default: writeln(call.name, " ", call.arguments.toString);
	}
}

class Interrupted : Exception {
	this() { super("Interrupted."); }
}

__gshared bool interactive;
__gshared termios savedTerminal;

// Ctrl+C would otherwise leave the terminal without echo while keys are read without Enter
extern(C) void restoreTerminalAndExit(int) nothrow @nogc {
	tcsetattr(0, TCSANOW, &savedTerminal);
	core.sys.posix.unistd.write(1, bracketedPasteOff.ptr, bracketedPasteOff.length);
	if (shellGroup) killShellGroup;
	_exit(130);
}

void enterKeyMode() {
	if (!interactive) return;
	termios mode = savedTerminal;
	mode.c_lflag &= ~(ICANON | ECHO);
	// Keeps the \r of pasted \r\n line ends from turning into a second newline
	mode.c_iflag &= ~ICRNL;
	mode.c_cc[VMIN] = 1;
	mode.c_cc[VTIME] = 0;
	tcsetattr(0, TCSANOW, &mode);
}

void leaveKeyMode() {
	if (interactive) tcsetattr(0, TCSANOW, &savedTerminal);
}

bool keyWaiting(int timeoutMs) {
	pollfd input = pollfd(0, POLLIN);
	return poll(&input, 1, timeoutMs) > 0;
}

bool escapePressed() {
	if (!interactive) return false;
	bool pressed;
	ubyte[64] keys;
	while (keyWaiting(0)) {
		auto count = read(0, keys.ptr, keys.length);
		if (count <= 0) break;
		// Arrows and other special keys send ESC with more bytes in the same read
		foreach (i; 0 .. count)
			if (keys[i] == 0x1b && (i + 1 == count || keys[i + 1] == 0x1b)) pressed = true;
	}
	return pressed;
}

void checkEscape() {
	if (escapePressed) throw new Interrupted;
}

enum Approval { once, decline, all }

Approval askApproval() {
	write("Allow? y: yes, n: no, Enter: yes to all, Esc: stop ");
	stdout.flush;
	if (!interactive) {
		string answer = readln();
		if (answer is null) throw new Interrupted;
		switch (answer.strip.toLower) {
			case "y", "yes": return Approval.once;
			case "": return Approval.all;
			default: return Approval.decline;
		}
	}
	while (true) {
		char key;
		if (read(0, &key, 1) != 1) throw new Interrupted;
		switch (key) {
			case 'y', 'Y': writeln("yes"); return Approval.once;
			case 'n', 'N': writeln("no"); return Approval.decline;
			case '\n', '\r': writeln("yes to all"); return Approval.all;
			case '\x1b':
				// A special key sends more bytes right after ESC, the Esc key alone sends none
				if (!keyWaiting(50)) throw new Interrupted;
				escapePressed;
				break;
			default: break;
		}
	}
}

string handleCall(ToolCall call, ref bool approveAll) {
	// Also drops keys typed while the model was answering, so they cannot answer the prompt
	checkEscape;
	describeCall(call);
	if (approveAll) return runTool(call);
	final switch (askApproval) {
		case Approval.once: return runTool(call);
		case Approval.decline: return "The user declined this tool call.";
		case Approval.all:
			approveAll = true;
			return runTool(call);
	}
}

void addUserText(string text) {
	if (!checkModel) return;
	Message[] pending = history ~ Message("user", attachFiles(text));
	enterKeyMode;
	scope(exit) leaveKeyMode;
	bool approveAll;
	try {
		while (true) {
			checkEscape;
			Message reply = chat(buildMessages(pending));
			pending ~= reply;
			if (!reply.toolCalls.length) break;
			foreach (i, call; reply.toolCalls) {
				string result;
				try result = handleCall(call, approveAll);
				catch (Interrupted e) {
					foreach (stopped; reply.toolCalls[i .. $])
						pending ~= Message("tool", "The user stopped the turn before this tool call finished.",
							toolName: stopped.name, toolCallId: stopped.id);
					throw e;
				}
				pending ~= Message("tool", result, toolName: call.name, toolCallId: call.id);
			}
		}
	} catch (Interrupted e) {
		writeln("\n", e.msg);
	}
	history = pending;
}

// Bracketed paste makes the terminal wrap pasted text in ESC[200~ and ESC[201~, so its newlines do not submit it
enum bracketedPasteOn = "\x1b[?2004h";
enum bracketedPasteOff = "\x1b[?2004l";

struct KeyReader {
	ubyte[4096] buffer;
	size_t start, end;

	bool waiting(int timeoutMs) {
		return start < end || keyWaiting(timeoutMs);
	}

	bool next(ref ubyte key) {
		if (start == end) {
			auto count = read(0, buffer.ptr, buffer.length);
			if (count <= 0) return false;
			start = 0;
			end = count;
		}
		key = buffer[start++];
		return true;
	}
}

string escapeSequence(ref KeyReader keys) {
	ubyte key;
	// The Esc key alone sends nothing after ESC
	if (!keys.waiting(50) || !keys.next(key)) return "";
	string sequence = "" ~ cast(char) key;
	if (key != '[' && key != 'O') return sequence;
	while (keys.next(key)) {
		sequence ~= cast(char) key;
		if (key >= 0x40 && key <= 0x7e) break;
	}
	return sequence;
}

string readPaste(ref KeyReader keys) {
	enum pasteEnd = "\x1b[201~";
	char[] text;
	ubyte key;
	while (!text.endsWith(pasteEnd) && keys.next(key)) text ~= cast(char) key;
	if (text.endsWith(pasteEnd)) text = text[0 .. $ - pasteEnd.length];
	return text.idup.replace("\r\n", "\n").replace("\r", "\n").stripRight("\n");
}

struct Piece {
	string text;
	string shown;
}

string readInput() {
	if (!interactive) return readln();
	enterKeyMode;
	scope(exit) leaveKeyMode;
	write(bracketedPasteOn);
	scope(exit) write(bracketedPasteOff);
	stdout.flush;
	KeyReader keys;
	Piece[] pieces;
	void add(Piece piece) {
		pieces ~= piece;
		write(piece.shown);
	}
	void removeLast() {
		write("\b \b".replicate(pieces[$ - 1].shown.walkLength));
		pieces = pieces[0 .. $ - 1];
	}
	while (true) {
		stdout.flush;
		ubyte key;
		if (!keys.next(key)) return null;
		switch (key) {
			case '\r', '\n':
				writeln;
				string text = sanitize(pieces.map!(p => p.text).join);
				return text.length ? text : "";
			case 0x7f, '\b':
				if (pieces.length) removeLast;
				break;
			case 0x15:
				while (pieces.length) removeLast;
				break;
			case 0x04:
				if (!pieces.length) {
					writeln;
					return null;
				}
				break;
			case 0x1b:
				if (escapeSequence(keys) != "[200~") break;
				string paste = readPaste(keys);
				if (paste.canFind('\n'))
					add(Piece(paste, "[pasted " ~ (paste.count('\n') + 1).to!string ~ " lines]"));
				else
					foreach (dchar c; paste) add(Piece(c.to!string, c.to!string));
				break;
			default:
				if (key < 0x20) break;
				char[] bytes = [cast(char) key];
				size_t more = key >= 0xf0 ? 3 : key >= 0xe0 ? 2 : key >= 0xc0 ? 1 : 0;
				foreach (n; 0 .. more) {
					ubyte next;
					if (keys.next(next)) bytes ~= cast(char) next;
				}
				add(Piece(bytes.idup, bytes.idup));
		}
	}
}

int main(string[] args) {
	string s;
	writeln("vop v.0.0.1");
	interactive = isatty(0) == 1;
	if (interactive) {
		tcgetattr(0, &savedTerminal);
		signal(SIGINT, &restoreTerminalAndExit);
	}
	writePrompt;
	while ((s = readInput()) !is null) {
		s = s.strip;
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
