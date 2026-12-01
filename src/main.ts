import { FileSystemAdapter, MarkdownView, Notice, Plugin, setIcon, TFile } from "obsidian";
import * as fs from "fs";
import * as path from "path";
import { Backend, JobInput, TranscriptResult } from "./backend";
import { askMeetingInfo, MediaPickerModal, MeetingInfo, RenameSpeakersModal } from "./modals";
import { hms, insertAfterLine, notesFromNote, plainTranscript, transcriptFromNote, writeResult } from "./noteWriter";
import { Recorder, RecordingMode } from "./recorder";
import { dataDir, DEFAULT_SETTINGS, MTSettings, MTSettingTab, resolveBinary } from "./settings";
import { summarize } from "./summarizer";
import { VoiceStore } from "./voices";

/** The note the user was in when a recording started, and where its cursor was. */
interface Origin {
	file: TFile;
	/** Line to put the link after (the cursor's line, or the closest non-blank line above it); -1 = end of note. */
	line: number;
	/** That line's text, to find it again if the note was edited meanwhile. */
	anchor: string;
}

export default class MeetingTranscriberPlugin extends Plugin {
	settings!: MTSettings;
	backend!: Backend;
	voices = new VoiceStore(() => path.join(dataDir(), "voices"));
	private recorder!: Recorder;
	private statusEl!: HTMLElement;
	private ribbonEl!: HTMLElement;
	private timer: number | null = null;
	private recordTarget: TFile | null = null;
	private recordOrigin: Origin | null = null;

	async onload(): Promise<void> {
		await this.loadSettings();
		const vaultBase = this.vaultBase();
		this.backend = new Backend(() => this.settings);
		this.recorder = new Recorder(() => this.settings.ffmpegPath);

		this.statusEl = this.addStatusBarItem();
		this.statusEl.addClass("mod-clickable");
		this.statusEl.onClickEvent(() => { if (this.recorder.isRecording) void this.stopRecording(); });
		this.ribbonEl = this.addRibbonIcon("mic", "Start/stop meeting recording (online)", () => void this.toggle("online"));

		this.addCommand({ id: "toggle-online", name: "Start/stop recording — online meeting (mic + system audio)", callback: () => void this.toggle("online") });
		this.addCommand({ id: "toggle-in-person", name: "Start/stop recording — in-person meeting (mic only)", callback: () => void this.toggle("in-person") });
		this.addCommand({
			id: "transcribe-file", name: "Transcribe an audio/video file",
			callback: () => new MediaPickerModal(this.app, vaultBase, (p) => void this.transcribeFile(p)).open(),
		});
		this.addCommand({
			id: "rename-speakers", name: "Rename speakers in current note",
			checkCallback: (checking) => {
				const file = this.app.workspace.getActiveFile();
				if (!file || file.extension !== "md") return false;
				if (!checking) void this.renameSpeakers(file);
				return true;
			},
		});
		this.addCommand({
			id: "resummarize", name: "Re-generate summary from transcript in current note",
			checkCallback: (checking) => {
				const file = this.app.workspace.getActiveFile();
				if (!file || file.extension !== "md") return false;
				if (!checking) void this.resummarize(file);
				return true;
			},
		});

		this.addSettingTab(new MTSettingTab(this.app, this));
		this.updateUi();
	}

	onunload(): void {
		this.stopTimer();
		this.backend.stop();
		if (this.recorder.isRecording) {
			this.recorder.stop()
				.then((rec) => new Notice(`Meeting recording stopped because the plugin was unloaded. Audio kept in ${rec.dir}`))
				.catch(() => { /* already gone */ });
		}
	}

	private vaultBase(): string {
		const a = this.app.vault.adapter;
		if (!(a instanceof FileSystemAdapter)) throw new Error("Meeting Transcriber needs a desktop vault");
		return a.getBasePath();
	}

	async loadSettings(): Promise<void> {
		const saved = (await this.loadData()) as (Partial<MTSettings> & { hfToken?: string; liveTranscript?: boolean }) | null;
		const stale = saved?.hfToken !== undefined || saved?.liveTranscript !== undefined;
		if (saved) {
			delete saved.hfToken; // no longer needed (speaker models need no account): don't keep the secret
			delete saved.liveTranscript; // feature removed
		}
		this.settings = Object.assign({}, DEFAULT_SETTINGS, saved);
		if (stale) await this.saveSettings();
		// Saved settings may point at a binary that no longer exists (or a bare name that the GUI PATH cannot find).
		const uv = resolveBinary(this.settings.uvPath, "uv");
		const ffmpeg = resolveBinary(this.settings.ffmpegPath, "ffmpeg");
		if (uv !== this.settings.uvPath || ffmpeg !== this.settings.ffmpegPath) {
			this.settings.uvPath = uv;
			this.settings.ffmpegPath = ffmpeg;
			await this.saveSettings();
		}
	}

	async saveSettings(): Promise<void> {
		await this.saveData(this.settings);
	}

	// ------------------------------------------------------------------ recording

	private async toggle(mode: RecordingMode): Promise<void> {
		if (this.recorder.isRecording) return this.stopRecording();
		if (process.platform !== "linux" && process.platform !== "darwin") {
			new Notice("Recording is supported on Linux and macOS. You can still use “Transcribe an audio/video file”.", 8000);
			return;
		}
		try {
			await this.recorder.start(mode, this.settings.audioDir, this.settings.micSource, this.settings.monitorSource);
		} catch (e) {
			new Notice(`Could not start recording: ${(e as Error).message}`, 15000);
			return;
		}
		this.recordTarget = this.settings.outputMode === "cursor" ? this.app.workspace.getActiveFile() : null;
		this.recordOrigin = this.origin();
		new Notice(mode === "online" ? "Recording mic + system audio…" : "Recording microphone…");
		this.startTimer();
		this.updateUi();
		// Warm up the backend while the meeting runs.
		this.backend.ensureRunning().catch(() => { /* reported later */ });
	}

	private async stopRecording(): Promise<void> {
		let rec;
		try {
			rec = await this.recorder.stop();
		} catch (e) {
			new Notice(`Stop failed: ${(e as Error).message}`);
			return;
		} finally {
			this.stopTimer();
			this.updateUi();
		}
		// Ask for the title and notes while the end of the meeting is being transcribed.
		const info = this.askInfo();
		await this.process(
			{ mic: rec.mic, system: rec.system, me: this.settings.myName },
			rec.startedAt, info, rec.dir, this.recordTarget, this.recordOrigin,
		);
	}

	private async transcribeFile(absPath: string): Promise<void> {
		const target = this.settings.outputMode === "cursor" ? this.app.workspace.getActiveFile() : null;
		const origin = this.origin();
		const info = this.askInfo();
		const mtime = fs.statSync(absPath).mtime;
		await this.process({ mic: absPath, me: this.settings.myName }, mtime,
			info.then((i) => ({ ...i, title: i.title || path.parse(absPath).name })), null, target, origin);
	}

	private askInfo(): Promise<MeetingInfo> {
		return askMeetingInfo(this.app, { title: this.settings.outputMode === "new-note", notes: this.settings.summarize });
	}

	/** The active note and its cursor line (the link to the meeting note goes there). */
	private origin(): Origin | null {
		const view = this.app.workspace.getActiveViewOfType(MarkdownView);
		const file = view?.file ?? this.app.workspace.getActiveFile();
		if (!file || file.extension !== "md") return null;
		if (!view || view.file !== file) return { file, line: -1, anchor: "" };
		const ed = view.editor;
		let line = ed.getCursor().line;
		while (line > 0 && !ed.getLine(line).trim()) line--;
		return ed.getLine(line).trim() ? { file, line, anchor: ed.getLine(line) } : { file, line: -1, anchor: "" };
	}

	/**
	 * Adds a link to the meeting note in the note the meeting was started from: on its own line
	 * after the line the cursor was on (found again by its text), or at the end of the note.
	 */
	private async linkFromOrigin(origin: Origin, meeting: TFile): Promise<void> {
		if (!(this.app.vault.getAbstractFileByPath(origin.file.path) instanceof TFile)) return; // deleted meanwhile
		const link = this.app.fileManager.generateMarkdownLink(meeting, origin.file.path);
		await this.app.vault.process(origin.file, (c) => insertAfterLine(c, origin.line, origin.anchor, link));
	}

	/** Shared pipeline: transcribe → summarize → write → cleanup. */
	private async process(
		input: JobInput, date: Date, infoP: Promise<MeetingInfo>,
		audioDir: string | null, target: TFile | null, origin: Origin | null,
	): Promise<void> {
		const notice = new Notice("Meeting Transcriber: starting backend…", 0);
		const status = (message: string) => notice.setMessage(`Meeting Transcriber: ${message}`);
		const fail = (message: string) => {
			notice.hide();
			new Notice(message, 0);
		};
		let res: TranscriptResult;
		try {
			res = await this.backend.transcribe(input, (stage, frac) =>
				status(`${stage}${frac > 0 && frac < 1 ? ` ${Math.round(frac * 100)}%` : "…"}`));
		} catch (e) {
			fail(`Transcription failed: ${(e as Error).message}${audioDir ? `\nAudio kept in ${audioDir}` : ""}`);
			return;
		}
		if (!res.segments.length) {
			fail(`No speech detected.${audioDir ? ` Audio kept in ${audioDir}` : ""}`);
			return;
		}

		const meetingId = this.recognizeSpeakers(res);

		status("waiting for the meeting details…");
		const info = await infoP;

		let summary: string | null = null;
		if (this.settings.summarize) {
			try {
				summary = await summarize(this.settings, plainTranscript(res.segments), res.language, info.notes, status);
			} catch (e) {
				res.warnings = [...(res.warnings ?? []), `Summary failed (is Ollama running?): ${(e as Error).message}`];
			}
		}

		const file = await writeResult(this.app, this.settings, res, summary, date, info.title, info.notes,
			target ? { file: target, mode: "cursor" } : undefined);
		if (meetingId) {
			await this.app.fileManager.processFrontMatter(file, (fm: Record<string, unknown>) => { fm["meeting-id"] = meetingId; });
		}
		if (origin && origin.file !== file && this.settings.linkFromOrigin) {
			try {
				await this.linkFromOrigin(origin, file);
			} catch (e) {
				new Notice(`Could not add the link in ${origin.file.basename}: ${(e as Error).message}`);
			}
		}
		notice.hide();
		new Notice(`Transcript written to ${file.basename} (${hms(res.duration)})`);
		if (!target) await this.app.workspace.getLeaf(false).openFile(file);

		if (audioDir && !this.settings.keepAudio) fs.rmSync(audioDir, { recursive: true, force: true });
	}

	/**
	 * Names speakers whose voice is known, and keeps this meeting's voices so that renaming
	 * a speaker later teaches the plugin their voice. Returns the meeting id (null if no voices).
	 */
	private recognizeSpeakers(res: TranscriptResult): string | null {
		const speakers = res.speakers ?? {};
		if (!this.settings.recognizeVoices || !Object.keys(speakers).length) return null;
		try {
			const names = this.voices.match(speakers, this.settings.voiceThreshold);
			if (Object.keys(names).length) {
				for (const seg of res.segments) seg.speaker = names[seg.speaker] ?? seg.speaker;
				for (const [label, name] of Object.entries(names)) {
					speakers[name] = speakers[label];
					delete speakers[label];
				}
			}
			const id = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
			this.voices.saveMeeting(id, speakers);
			return id;
		} catch (e) {
			res.warnings = [...(res.warnings ?? []), `Voice recognition skipped: ${(e as Error).message}`];
			return null;
		}
	}

	// ------------------------------------------------------------------ note tools

	private async renameSpeakers(file: TFile): Promise<void> {
		const speakers = RenameSpeakersModal.speakersIn(await this.app.vault.read(file));
		if (!speakers.length) { new Notice("No transcript found in this note"); return; }
		new RenameSpeakersModal(this.app, file, speakers, (map) => {
			const id = this.app.metadataCache.getFileCache(file)?.frontmatter?.["meeting-id"] as string | undefined;
			const learned = id && this.settings.recognizeVoices ? this.voices.renamed(id, map) : [];
			new Notice(`Renamed ${map.length} speaker(s)${learned.length ? `. Voice remembered for ${learned.join(", ")}` : ""}`);
		}).open();
	}

	private async resummarize(file: TFile): Promise<void> {
		const content = await this.app.vault.read(file);
		const transcript = transcriptFromNote(content);
		if (!transcript) { new Notice("No transcript found in this note"); return; }
		const lang = this.app.metadataCache.getFileCache(file)?.frontmatter?.language as string | undefined;
		const notice = new Notice("Summarizing…", 0);
		try {
			const summary = await summarize(this.settings, transcript, lang, notesFromNote(content), (m) => notice.setMessage(m));
			await this.app.vault.process(file, (c) => {
				const block = `## Summary\n\n${summary.trim()}\n\n`;
				const existing = /## Summary\n[\s\S]*?(?=\n## |$)/;
				if (existing.test(c)) return c.replace(existing, block.trimEnd() + "\n");
				const idx = c.indexOf("## Transcript");
				return idx >= 0 ? c.slice(0, idx) + block + c.slice(idx) : `${c.trimEnd()}\n\n${block}`;
			});
			new Notice("Summary updated");
		} catch (e) {
			new Notice(`Summary failed: ${(e as Error).message}`, 10000);
		} finally {
			notice.hide();
		}
	}

	// ------------------------------------------------------------------ UI

	private startTimer(): void {
		this.stopTimer();
		this.timer = window.setInterval(() => this.updateUi(), 1000);
		this.registerInterval(this.timer);
	}

	private stopTimer(): void {
		if (this.timer !== null) window.clearInterval(this.timer);
		this.timer = null;
	}

	private updateUi(): void {
		const start = this.recorder.startedAt;
		if (this.recorder.isRecording && start) {
			const label = this.recorder.mode === "online" ? "REC online" : "REC";
			this.statusEl.setText(`🔴 ${label} ${hms((Date.now() - start.getTime()) / 1000)}`);
			this.statusEl.setAttr("aria-label", "Click to stop recording");
			this.statusEl.show();
			setIcon(this.ribbonEl, "square");
			this.ribbonEl.setAttr("aria-label", "Stop meeting recording");
		} else {
			this.statusEl.hide();
			setIcon(this.ribbonEl, "mic");
			this.ribbonEl.setAttr("aria-label", "Start/stop meeting recording (online)");
		}
	}
}

