import { App, FuzzySuggestModal, Modal, Setting, TFile } from "obsidian";
import * as fs from "fs";
import * as path from "path";
import { TRANSCRIPT_LINE } from "./noteWriter";

export interface MeetingInfo {
	title: string;
	/** Context and instructions for the summary, written by the user. */
	notes: string;
}

/** Asks for an optional title and notes for the summary. Resolves empty fields if skipped. */
export class MeetingInfoModal extends Modal {
	private info: MeetingInfo = { title: "", notes: "" };
	private done = false;

	constructor(app: App, private fields: { title: boolean; notes: boolean }, private resolve: (info: MeetingInfo) => void) {
		super(app);
	}

	onOpen(): void {
		this.titleEl.setText("Meeting details");
		const submitOn = (el: HTMLElement, needsMod: boolean) => el.addEventListener("keydown", (e: KeyboardEvent) => {
			if (e.key === "Enter" && (!needsMod || e.ctrlKey || e.metaKey)) { e.preventDefault(); this.submit(); }
		});
		let first: HTMLElement | null = null;
		if (this.fields.title) {
			new Setting(this.contentEl).setName("Title").setDesc("Optional.").addText((t) => {
				t.setPlaceholder("e.g. Weekly sync").onChange((v) => (this.info.title = v));
				submitOn(t.inputEl, false);
				first = t.inputEl;
			});
		}
		if (this.fields.notes) {
			new Setting(this.contentEl)
				.setName("Notes for the summary")
				.setDesc("Optional. Context or instructions the summary should take into account: who the speakers are, what to focus on, terms to spell right…")
				.setClass("mt-notes-setting")
				.addTextArea((t) => {
					t.setPlaceholder("e.g. SPEAKER_00 is Camille from the agency. Focus on the website feedback; list every requested change.")
						.onChange((v) => (this.info.notes = v));
					t.inputEl.rows = 5;
					submitOn(t.inputEl, true);
					first ??= t.inputEl;
				});
		}
		new Setting(this.contentEl).addButton((b) => b.setButtonText("Transcribe").setCta().onClick(() => this.submit()));
		window.setTimeout(() => first?.focus(), 50);
	}

	private submit(): void {
		this.done = true;
		this.resolve({ title: this.info.title.trim(), notes: this.info.notes.trim() });
		this.close();
	}

	onClose(): void {
		if (!this.done) this.resolve({ title: "", notes: "" });
		this.contentEl.empty();
	}
}

/** Shows the modal with the fields that apply; resolves immediately if there are none. */
export function askMeetingInfo(app: App, fields: { title: boolean; notes: boolean }): Promise<MeetingInfo> {
	if (!fields.title && !fields.notes) return Promise.resolve({ title: "", notes: "" });
	return new Promise((resolve) => new MeetingInfoModal(app, fields, resolve).open());
}

const MEDIA_EXT = ["wav", "mp3", "m4a", "ogg", "opus", "flac", "webm", "mp4", "mov", "mkv", "aac"];

type MediaItem = { label: string; absPath: string };

/** Pick an audio/video file from the vault, or type an absolute path. */
export class MediaPickerModal extends FuzzySuggestModal<MediaItem> {
	constructor(app: App, private vaultBase: string, private onPick: (absPath: string) => void) {
		super(app);
		this.setPlaceholder("Pick an audio/video file in the vault, or type an absolute path (/home/…)");
	}

	getItems(): MediaItem[] {
		const items = this.app.vault.getFiles()
			.filter((f: TFile) => MEDIA_EXT.includes(f.extension.toLowerCase()))
			.map((f) => ({ label: f.path, absPath: path.join(this.vaultBase, f.path) }));
		const q = this.inputEl.value.trim().replace(/^~(?=\/)/, process.env.HOME ?? "~");
		if (q.startsWith("/") && fs.existsSync(q) && fs.statSync(q).isFile()) {
			items.unshift({ label: `📂 ${q}`, absPath: q });
		}
		return items;
	}

	getItemText(item: MediaItem): string {
		return item.label;
	}

	onChooseItem(item: MediaItem): void {
		this.onPick(item.absPath);
	}
}

/** Rename speaker labels in a note's transcript (and SPEAKER_xx mentions elsewhere). */
export class RenameSpeakersModal extends Modal {
	private names = new Map<string, string>();

	constructor(
		app: App, private file: TFile, private speakers: string[],
		private onRenamed: (map: [string, string][]) => void = () => {},
	) {
		super(app);
	}

	static speakersIn(content: string): string[] {
		const set = new Set<string>();
		for (const line of content.split("\n")) {
			const m = line.replace(/^>\s?/, "").match(TRANSCRIPT_LINE);
			if (m) set.add(m[2]);
		}
		return [...set];
	}

	onOpen(): void {
		this.titleEl.setText("Rename speakers");
		for (const sp of this.speakers) {
			new Setting(this.contentEl).setName(sp).addText((t) =>
				t.setPlaceholder(sp).onChange((v) => this.names.set(sp, v.trim())));
		}
		new Setting(this.contentEl).addButton((b) => b.setButtonText("Apply").setCta().onClick(() => this.apply()));
	}

	private async apply(): Promise<void> {
		const map = [...this.names.entries()].filter(([from, to]) => to && to !== from);
		if (!map.length) { this.close(); return; }
		const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
		await this.app.vault.process(this.file, (c) => {
			for (const [from, to] of map) {
				// transcript labels
				c = c.replace(new RegExp(`(\\*\\*\\[\\d\\d:\\d\\d:\\d\\d\\] )${esc(from)}(:\\*\\*)`, "g"), `$1${to}$2`);
				// generic SPEAKER_xx labels anywhere (summary, frontmatter)
				if (/^SPEAKER_\d+$/.test(from)) c = c.replace(new RegExp(`\\b${esc(from)}\\b`, "g"), to);
			}
			return c;
		});
		// frontmatter participants for non-generic names
		await this.app.fileManager.processFrontMatter(this.file, (fm) => {
			const f = fm as { participants?: unknown };
			if (Array.isArray(f.participants)) {
				f.participants = f.participants.map((p: unknown) => map.find(([from]) => from === p)?.[1] ?? p);
			}
		});
		this.onRenamed(map);
		this.close();
	}

	onClose(): void {
		this.contentEl.empty();
	}
}
