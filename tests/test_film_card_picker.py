"""Check the standalone page and replay its snippets through both native compilers."""
import base64
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import film_card_picker
from film_school import flow_direction, h3_direction, library


class FilmCardPickerTests(unittest.TestCase):
    def test_standalone_html(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "镜头" / "选卡.html"
            subprocess.run([sys.executable, "-B", "-X", "utf8", film_card_picker.__file__,
                            "--out", str(out)], cwd=temp, capture_output=True, check=True)
            html = out.read_bytes().decode("utf-8")
            self.assertEqual(html, film_card_picker.render())
            self.assertEqual(list(out.parent.iterdir()), [out])
        scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.S)
        data, script = scripts
        self.assertEqual(json.loads(data)["book"], library())
        digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        self.assertIn(f"script-src 'sha256-{digest}'", html)
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("<", data)

    @unittest.skipUnless(shutil.which("node"), "Node is optional for the offline JS smoke test")
    def test_cards_in_javascript(self):
        page = film_card_picker.render()
        data, script = re.findall(r"<script\b[^>]*>(.*?)</script>", page, re.S)
        ids = re.findall(r' id="([^"]+)"', page)
        prefix = r"""
const assert = require("node:assert/strict");
class Element {
  constructor() { this.children=[]; this.value=""; }
  replaceChildren(){ this.children=[]; }
  add(item){ this.children.push(item); }
  append(...items){ this.children.push(...items); }
  setAttribute(key,val){ this[key]=val; }
  addEventListener(event, fn){ this[event]=fn; }
  focus(){}
  select(){ this.selected=true; }
}
class Option { constructor(label, value){ this.value=value; } }
const dom = Object.fromEntries(IDS.map(id => [id, new Element()]));
dom.catalog.textContent = DATA;
const document = {getElementById:id=>dom[id], createElement:()=>new Element()};
const window = {location:{hash:""}, addEventListener(event, fn){ this[event]=fn; }};
Object.defineProperty(globalThis,"navigator",{value:{}});
""".replace("IDS", json.dumps(ids)).replace("DATA", json.dumps(data))
        cases = {f"#{key}": key for key, rule in library()["benchmarks"].items() if "checks_by_stage" in rule}
        self.assertGreaterEqual(len(cases), 9)
        for fragment in ("", "#", "#family", "#family00", "#ref-HJF1", "#__proto__", "#constructor",
                         "#%ZZ", "#family01&action=outside", '#family01"><img src=x>'):
            cases[fragment] = "vertical"
        fragments = '"use strict";\nfor (const [hash, expected] of Object.entries(' + json.dumps(cases) + ")) {\n"
        fragments += prefix + "window.location.hash = hash;\n" + script + r"""
  assert.equal(dom.benchmark.value, expected, hash);
  assert.equal(JSON.parse(dom.flow.value).film.benchmark, expected);
  assert.equal(JSON.parse(dom.h3.value.slice(6)).benchmark, expected);
  assert.equal(dom.action.value, "");
  const rows = dom.checks.children.at(-1).children;
  assert.equal(rows.filter(x => x.className === "stage").length, expected === "vertical" ? 0 : 5);
  dom.action.value = "She turns.";
  window.location.hash = "#viewpoint03";
  window.hashchange();
  assert.equal(dom.benchmark.value, "viewpoint03");
  assert.equal(dom.action.value, "She turns.");
  window.location.hash = "#ref-HBW3";
  window.hashchange();
  assert.equal(dom.benchmark.value, "viewpoint03");
  assert.equal(JSON.parse(dom.flow.value).film.action, "She turns.");
  dom.reset.click();
  assert.equal(dom.benchmark.value, "vertical");
}
"""
        smoke = r"""
const capture = () => console.log(JSON.stringify([dom.h3.value, dom.flow.value]));
capture();
for (const [id, rule] of Object.entries(book.benchmarks)) {
  dom.benchmark.value = id;
  update();
  const lines = dom.checks.children.at(-1).children;
  assert.equal(lines[0].textContent, rule.label);
  const stages = lines.filter(x => x.className === "stage");
  const expected = rule.checks_by_stage
    ? Object.entries(stageLabels).map(([key, label]) => [label, rule.checks_by_stage[key].trim()]) : [];
  assert.deepEqual(stages.map(x => [x.children[0].textContent, x.children[1]]), expected);
  assert.equal(lines.at(-1).textContent, rule.check);
  assert.equal(JSON.parse(dom.flow.value).film.benchmark, id);
  assert.ok(!dom.h3.value.includes(rule.label) && !dom.flow.value.includes(rule.check));
}
reset();
for (const [id, row] of Object.entries(book.structures)) {
  dom.structure.value = id;
  dom.controls.input({target:{id:"structure"}});
  assert.deepEqual(dom.beat.children.map(x => x.value), row.beats);
  for (const beat of row.beats) {
    dom.beat.value = beat;
    update();
    capture();
  }
}
dom.opening.value = dom.benchmark.value = "";
dom.action.value = " She pauses. ";
update();
capture();
for (const value of ["[Shot 2]", "<d>", "x\ny", "@film", "overall_soundscape:", '"text"']) {
  dom.action.value = value;
  update();
  assert.ok(!dom.h3.value && !dom.flow.value && dom["copy-flow"].disabled);
}
dom.reset.click();
dom["copy-h3"].click();
assert.ok(dom.h3.selected);
navigator.clipboard = {writeText: text => assert.equal(text, dom.flow.value)};
dom["copy-flow"].click();
"""
        result = subprocess.run(["node", "-"], input=fragments + prefix + script + smoke,
                                text=True, encoding="utf-8", capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(lines), 2 + sum(len(s["beats"]) for s in library()["structures"].values()))
        self.assertEqual(json.loads(lines[0][1])["film"], dict(structure="subtext", beat="want",
                         opening="protect", staging="prop", camera="pair", benchmark="vertical"))
        last = json.loads(lines[-1][1])["film"]
        self.assertEqual(last["action"], "She pauses.")
        self.assertFalse({"opening", "benchmark"} & last.keys())
        for h3, flow in lines:
            scene = "integrated_multimodal_description: A room.\noverall_soundscape: Quiet.\nnon_diegetic_music: None."
            _, review = h3_direction(h3 + "\n" + scene)
            compiled = flow_direction({"prompt": "A room.", **json.loads(flow)})
            self.assertEqual(compiled["film_review"], review)


if __name__ == "__main__":
    unittest.main()
