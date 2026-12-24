"""Build a standalone offline shot card picker from the native film library."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from film_school import EPISODE_STAGES, FIELDS, UNSAFE, library


def render() -> str:
    """Use the compiler's validated library and action syntax, without loading an engine."""
    book = library()
    for key, source in book["sources"].items():
        url = urlsplit(source["url"])
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError(f"Invalid external link for {key}")
    payload = {"book": book, "fields": FIELDS, "unsafe": UNSAFE.pattern, "stageLabels": EPISODE_STAGES}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    digest = base64.b64encode(hashlib.sha256(SCRIPT.encode()).digest()).decode("ascii")
    return PAGE.replace("__HASH__", digest).replace("__SCRIPT__", SCRIPT).replace("__DATA__", data)


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-__HASH__'; base-uri 'none'; form-action 'none'">
<title>分镜选卡器 · AI 影视制作知识库 V2</title>
<style>
*{box-sizing:border-box}
:root{--ink:#192e30;--faint:#54686a;--line:#d8e0dd;--accent:#08665c;--tint:#e3f3ed}
body{margin:0;background:#f4f6f3;color:var(--ink);font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:auto;padding:22px 28px 60px}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{font-size:13px;color:var(--faint);padding-bottom:14px;border-bottom:1px solid var(--line)}
header strong{color:var(--accent);letter-spacing:.06em}
h1,h2,p,ul{margin:0}
h1{font-size:clamp(27px,4vw,36px);letter-spacing:.04em;line-height:1.35;margin:22px 0 5px}
h2{font-size:18px;font-weight:650}
h2 b{font:600 13px ui-monospace,monospace;color:var(--accent);padding-right:10px}
p,small,header span{color:var(--faint)}
small{font-size:13px;font-weight:400}
.grid,.fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:16px}
section{background:white;border:1px solid var(--line);border-radius:14px;padding:20px 22px;min-width:0}
label{display:block;font-weight:600;font-size:14px;min-width:0}
button,select,textarea{font:inherit;color:inherit}
button,select{cursor:pointer}
button{border:none;border-radius:8px;padding:7px 13px;background:var(--tint);color:var(--accent);font-weight:600;font-size:14px}
button:hover{background:#d1ebe1}
button:disabled{opacity:.55;cursor:default}
:focus-visible{outline:3px solid #bd691b;outline-offset:3px}
select,textarea{display:block;width:100%;border:1px solid #becdc9;border-radius:8px;background:#fcfdfc;margin-top:5px;padding:9px}
select{height:44px;text-overflow:ellipsis}
textarea{resize:vertical;line-height:1.5;font-weight:400}
#steps,.full{grid-column:1/-1}
#steps{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;font-size:13px;color:var(--faint)}
#steps strong{background:var(--tint);border-radius:5px;color:var(--accent);padding:3px 7px}
#error{font-size:14px;color:#a32f21;font-weight:600}
[aria-invalid=true]{border-color:#a32f21}
ul{list-style:none;padding:0}
#checks li{padding:10px 0;border-bottom:1px solid #e7ecea;font-size:14px}
#checks li:last-child{border-bottom:0}
#checks strong{margin-right:10px}
#checks .stage{margin-top:5px}
#checks .stage strong{color:var(--accent);white-space:nowrap}
a{color:var(--accent);text-underline-offset:3px;overflow-wrap:anywhere}
#checks a{font:600 12px ui-monospace,monospace;margin-right:7px}
.output{background:var(--ink);border:none;color:#fff}
.output p{font-size:13px;color:#d3e0dd;margin:7px 0}
.output textarea{background:#122426;border-color:#365051;color:#e4f4ef;font:14px/1.55 ui-monospace,Consolas,monospace;overflow-wrap:anywhere;min-height:110px}
#status{min-height:24px;font-size:14px;color:var(--accent);margin:6px 0}
#sources li{padding:11px 0;display:grid;grid-template-columns:48px minmax(0,1fr);border-top:1px solid #e7ecea;scroll-margin:12px}
#sources li:target{background:var(--tint)}
#sources b{font:600 14px/1.8 ui-monospace,monospace;color:var(--accent)}
#sources small{display:block;margin-top:3px}
#sources{margin-top:12px}
@media(max-width:780px){.grid{grid-template-columns:1fr}main{padding:16px}section{padding:16px}select,textarea{font-size:16px}.fields{gap:14px 10px}header{gap:4px}button{min-height:40px}}
@media(max-width:370px){.fields{grid-template-columns:1fr}}
</style>
</head>
<body>
<main>
<header><strong>AI 影视制作知识库　V2</strong><span id="date"></span></header>
<h1>分镜选卡器</h1>
<p>为一镜选节拍、动作和拍法。所有选择都在本页完成，不会上传内容或启动生成。</p>
<noscript>请允许本地 JavaScript 运行，才能生成分镜卡。</noscript>
<div class="grid">
  <section>
    <div class="row"><h2><b>01</b>本镜设计</h2><button id="reset" type="button">恢复默认</button></div>
    <div id="controls" class="fields">
      <label>故事结构<select id="structure"></select></label>
      <label>当前节拍<select id="beat"></select></label>
      <div id="steps" aria-label="结构节拍顺序"></div>
      <label>开场 <small>可选</small><select id="opening"></select></label>
      <label>场面调度<select id="staging"></select></label>
      <label>摄影<select id="camera"></select></label>
      <label>红果对照 <small>可选</small><select id="benchmark"></select></label>
      <label class="full">镜内动作 <small>英文，可留空</small>
        <textarea id="action" rows="2" lang="en" aria-describedby="error" placeholder="She turns the stool toward her daughter."></textarea>
      </label>
    </div>
    <div role="alert" id="error"></div>
  </section>
  <section>
    <div class="row"><h2><b>02</b>复核问题</h2><small>点击编号查来源</small></div>
    <ul id="checks"></ul>
    <small>红果对照仅供本地复核。片名、问题和出处不会写进生成提示词。</small>
  </section>
</div>
<div class="grid">
  <section class="output">
    <div class="row"><h2>H3</h2><button id="copy-h3" type="button">复制 @film 行</button></div>
    <p>放在可选的 @knowledge 后、@performance 和三段提示词前。</p>
    <textarea id="h3" aria-label="H3 指令行" rows="4" readonly spellcheck="false"></textarea>
  </section>
  <section class="output">
    <div class="row"><h2>Google Flow</h2><button id="copy-flow" type="button">复制 JSON</button></div>
    <p>把 film 字段合入镜头对象，保留 prompt。未填字段会沿用上层默认值。</p>
    <textarea id="flow" aria-label="Google Flow 分镜片段" rows="4" readonly spellcheck="false"></textarea>
  </section>
</div>
<p id="status" role="status"></p>
<section>
  <div class="row"><h2><b>03</b>本镜依据</h2><small>打开外链需要联网</small></div>
  <ul id="sources"></ul>
</section>
</main>
<script type="application/json" id="catalog">__DATA__</script>
<script>__SCRIPT__</script>
</body>
</html>
"""


SCRIPT = r"""
"use strict";
const el = id => document.getElementById(id);
const {book, fields, unsafe, stageLabels} = JSON.parse(el("catalog").textContent);
const blocked = new RegExp(unsafe, "i");
const preset = {structure:"subtext", beat:"want", opening:"protect",
                staging:"prop", camera:"pair", benchmark:"vertical"};
const preferred = Object.entries(fields).every(([f, group]) => Object.hasOwn(book[group], preset[f]))
                  && book.structures[preset.structure].beats.includes(preset.beat);
const outputs = ["h3", "flow"];

function node(tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
}
function fill(field, keys, initial) {
  const select = el(field);
  select.replaceChildren();
  if (field === "opening" || field === "benchmark") select.add(new Option("不选", ""));
  for (const key of keys) select.add(new Option(book[fields[field]][key].label, key));
  select.value = initial && keys.includes(initial) ? initial : keys[0];
}
function beats() {
  return book.structures[el("structure").value].beats;
}
function reset() {
  for (const [field, group] of Object.entries(fields)) {
    if (field !== "beat") fill(field, Object.keys(book[group]), preferred && preset[field]);
  }
  fill("beat", beats(), preferred && preset.beat);
  el("action").value = "";
  update();
}
function openEpisode() {
  const key = window.location.hash.slice(1);
  // Only indexed episodes can change the selection. Leave source anchors (#ref-…) alone.
  if (!Object.hasOwn(book.benchmarks, key) || !book.benchmarks[key].checks_by_stage) return;
  el("benchmark").value = key;
  update();
}
function references(ids) {
  const list = el("sources");
  list.replaceChildren();
  for (const id of ids) {
    const source = book.sources[id];
    const item = document.createElement("li");
    item.id = "ref-" + id;
    const link = node("a", source.title + " ↗");
    link.href = source.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const detail = document.createElement("div");
    detail.append(link, node("small", source.author + " · " + source.kind + "　" + source.lesson));
    item.append(node("b", id), detail);
    list.append(item);
  }
}
function update() {
  const card = {};
  const ids = new Set();
  el("status").textContent = "";
  el("steps").replaceChildren();
  for (const [i, key] of beats().entries()) {
    if (i) el("steps").append("→");
    const tag = key === el("beat").value ? "strong" : "span";
    el("steps").append(node(tag, book.beats[key].label));
  }
  el("checks").replaceChildren();
  for (const [field, group] of Object.entries(fields)) {
    const key = el(field).value;
    if (!key) continue;
    card[field] = key;
    const rule = book[group][key];
    const line = document.createElement("li");
    line.append(node("strong", rule.label));
    for (const id of rule.sources) {
      ids.add(id);
      const link = node("a", id);
      link.href = "#ref-" + id;
      link.title = book.sources[id].title;
      line.append(link);
    }
    if (field === "benchmark" && rule.checks_by_stage) {
      for (const [stage, label] of Object.entries(stageLabels)) {
        const row = document.createElement("div");
        row.className = "stage";
        row.append(node("strong", label), rule.checks_by_stage[stage].trim());
        line.append(row);
      }
    }
    line.append(node("div", rule.check));
    el("checks").append(line);
  }
  references(ids);
  const action = el("action").value;
  const invalid = blocked.test(action);
  el("action").setAttribute("aria-invalid", String(invalid));
  el("error").textContent = invalid
    ? "请只写一行可见动作，删去双引号、尖括号、方括号、@、换行和 H3 段落标签。" : "";
  if (action.trim()) card.action = action.trim();
  for (const id of outputs) el("copy-" + id).disabled = invalid;
  el("h3").value = invalid ? "" : "@film " + JSON.stringify(card);
  el("flow").value = invalid ? "" : JSON.stringify({film:card});
}
async function copy(id) {
  const box = el(id);
  if (!box.value) return;
  const name = id === "h3" ? "H3 指令行" : "Flow 片段";
  try {
    await navigator.clipboard.writeText(box.value);
    el("status").textContent = name + "已复制。";
  } catch {
    box.focus();
    box.select();
    el("status").textContent = "浏览器未允许自动复制，已选中" + name + "。请按 Ctrl+C、⌘C 或长按复制。";
  }
}
el("date").textContent = "离线版　·　资料复核 " + book.reviewed;
el("controls").addEventListener("input", event => {
  if (event.target.id === "structure") fill("beat", beats());
  update();
});
el("reset").addEventListener("click", reset);
for (const id of outputs) el("copy-" + id).addEventListener("click", () => copy(id));
reset();
openEpisode();
window.addEventListener("hashchange", openEpisode);
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 AI 影视制作知识库 V2 的离线分镜选卡器")
    parser.add_argument("--out", type=Path, required=True, help="输出的独立 HTML 文件")
    args = parser.parse_args()
    if args.out.suffix.lower() not in {".html", ".htm"}:
        parser.error("--out 需要指定 .html 或 .htm 文件")
    page = render()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(page.encode("utf-8"))
    print(args.out)


if __name__ == "__main__":
    main()
