// Fails if the plugin uses an Obsidian API newer than manifest.json's minAppVersion
// (the review bot's obsidianmd/no-unsupported-api error, which the local ESLint rule can miss).
import fs from "node:fs";
import ts from "typescript";

const minApp = JSON.parse(fs.readFileSync("manifest.json", "utf8")).minAppVersion;
const newer = (a, b) => {
	const x = a.split(".").map(Number), y = b.split(".").map(Number);
	for (let i = 0; i < 3; i++) if ((x[i] || 0) !== (y[i] || 0)) return (x[i] || 0) > (y[i] || 0);
	return false;
};

const cfg = ts.parseJsonConfigFileContent(ts.readConfigFile("tsconfig.json", ts.sys.readFile).config, ts.sys, ".");
const program = ts.createProgram(cfg.fileNames, cfg.options);
const checker = program.getTypeChecker();
const problems = new Set();

for (const sf of program.getSourceFiles()) {
	if (sf.isDeclarationFile || sf.fileName.includes("node_modules")) continue;
	const visit = (node) => {
		if (ts.isIdentifier(node)) {
			let sym = checker.getSymbolAtLocation(node);
			if (sym && sym.flags & ts.SymbolFlags.Alias) sym = checker.getAliasedSymbol(sym);
			for (const d of sym?.declarations ?? []) {
				if (!d.getSourceFile().fileName.endsWith("obsidian.d.ts")) continue;
				for (const tag of ts.getJSDocTags(d)) {
					const since = String(tag.comment ?? "").trim();
					if (tag.tagName.text !== "since" || !newer(since, minApp)) continue;
					const owner = d.parent?.name ? `${d.parent.name.text}.` : "";
					const { line } = sf.getLineAndCharacterOfPosition(node.getStart());
					problems.add(`${sf.fileName.replace(`${process.cwd()}/`, "")}:${line + 1}  ${owner}${node.text} needs Obsidian ${since} (minAppVersion is ${minApp})`);
				}
			}
		}
		ts.forEachChild(node, visit);
	};
	visit(sf);
}

if (problems.size) {
	console.error([...problems].join("\n"));
	process.exit(1);
}
console.log(`Obsidian API check: nothing newer than minAppVersion ${minApp}.`);
