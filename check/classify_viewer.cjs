// SPDX-License-Identifier: Apache-2.0
// Optional integration test. Use a full examples/classify/demo.py output directory.
"use strict";
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright-core");

async function checkDrawingTools(page) {
  for (const id of ["erase", "paint"]) {
    const tool = page.locator("#" + id);
    await tool.click();
    assert.equal(await tool.getAttribute("aria-pressed"), "true");
    await tool.hover();
    const contrast = await tool.evaluate(async button => {
      await Promise.all(button.getAnimations().map(animation => animation.finished));
      const luminance = rgb => {
        const [r, g, b] = rgb.match(/\d+/g).map(n => Number(n) / 255)
          .map(x => x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4);
        return .2126 * r + .7152 * g + .0722 * b;
      };
      const style = getComputedStyle(button);
      const a = luminance(style.color), b = luminance(style.backgroundColor);
      return (Math.max(a, b) + .05) / (Math.min(a, b) + .05);
    });
    assert.ok(contrast >= 4.5, id + " selected hover contrast was " + contrast);
  }
}

async function check(browser, demo, temp) {
  const model = path.join(demo, "digits.bin");
  const test = path.join(demo, "test.csv");
  const rows = fs.readFileSync(test, "utf8").trimEnd().split(/\r?\n/);
  const pixels = path.join(temp, "pixels.csv");
  const withoutLabels = rows.map(row => row.slice(0, row.lastIndexOf(",")));
  fs.writeFileSync(pixels, withoutLabels.join("\n") + "\n");
  const predict = file => execFileSync(path.join(demo, "classify"), ["predict", model, file],
    {encoding: "utf8", timeout: 30000}).trim().split("\n").map(Number);
  const expected = predict(pixels);
  assert.equal(expected.length, 1797);

  const page = await browser.newPage({viewport: {width: 1240, height: 850}});
  const problems = [];
  page.on("pageerror", e => problems.push(e.message));
  page.on("console", e => { if (e.type() === "error") problems.push(e.text()); });
  page.on("request", req => { if (!req.url().startsWith("file:")) problems.push(req.url()); });
  await page.context().setOffline(true);
  const viewer = path.join(__dirname, "../examples/classify/viewer.html");
  await page.goto(pathToFileURL(viewer).href);
  const text = selector => page.locator(selector).textContent();
  assert.equal(await text("#guess"), "");
  await checkDrawingTools(page);
  await page.locator("#csvFile").setInputFiles(test);
  await page.locator("#pager").waitFor();
  await page.locator("#modelFile").setInputFiles(model);
  await page.locator("#miss").waitFor();
  assert.match(await text("#datasetText"), /1732\/1797 correct/);
  assert.deepEqual(await page.evaluate(() => rows.map(row => infer(model, row.pixels).guess)), expected);
  assert.equal(await text("#guess"), String(expected[0]));

  const wrong = expected.findIndex((n, i) => n !== Number(rows[i].split(",").at(-1)));
  await page.locator("#miss").click();
  assert.equal(await page.locator("#rowNumber").inputValue(), String(wrong + 1));
  assert.equal(await text("#guess"), String(expected[wrong]));
  await page.locator("#clear").click();
  await page.locator("#pad button").first().focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Space");
  await page.keyboard.press("-");
  assert.equal(await page.evaluate(() => pixels[1]), 15);
  const pad = await page.locator("#pad").boundingBox();
  await page.mouse.move(pad.x + pad.width / 16, pad.y + pad.height / 2);
  await page.mouse.down();
  await page.mouse.move(pad.x + pad.width * 15 / 16, pad.y + pad.height / 2);
  await page.mouse.up();
  assert.equal(await page.evaluate(() => pixels.filter(v => v === 16).length), 8);
  const downloaded = page.waitForEvent("download");
  await page.locator("#save").click();
  const image = path.join(temp, "edited.csv");
  await (await downloaded).saveAs(image);
  assert.deepEqual(predict(image), [Number(await text("#guess"))]);
  await page.locator("#restore").click();
  assert.equal(await text("#guess"), String(expected[wrong]));
  await page.locator("#csvFile").setInputFiles(pixels);
  await page.locator("#miss").waitFor({state: "hidden"});
  assert.equal(await text("#truth"), "");

  const invalid = fs.readFileSync(model);
  invalid.writeDoubleLE(NaN, 22);
  await page.locator("#modelFile").setInputFiles({
    name: "invalid.bin", mimeType: "application/octet-stream", buffer: invalid,
  });
  await page.locator("#alert").waitFor();
  assert.match(await text("#alert"), /finite/);
  await page.locator("#csvFile").setInputFiles({
    name: "invalid.csv", mimeType: "text/csv", buffer: Buffer.from("1,2,3"),
  });
  await page.locator("#alert").waitFor();
  assert.match(await text("#alert"), /64 pixels/);
  assert.equal(await text("#guess"), String(expected[0]));
  for (const width of [320, 390, 768, 900, 1280]) {
    await page.setViewportSize({width, height: 840});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      "horizontal overflow at " + width + "px");
  }
  // The single-file export must also run offline, with no file picker.
  const exporter = path.join(__dirname, "../examples/classify/export.py");
  const standalone = path.join(temp, "digits.html");
  execFileSync("python3", ["-B", exporter, demo, standalone], {timeout: 10000});
  // Reject existing destinations and same-length edits to either payload.
  const original = fs.readFileSync(standalone);
  const exportDemo = (source, destination) => execFileSync("python3",
    ["-B", exporter, source, destination], {timeout: 10000, stdio: "pipe"});
  assert.throws(() => exportDemo(demo, standalone), /export failed/);
  assert.deepEqual(fs.readFileSync(standalone), original);
  const rejected = path.join(temp, "rejected.html");
  for (const input of [model, test]) fs.copyFileSync(input, path.join(temp, path.basename(input)));
  for (const input of [model, test]) {
    const copy = path.join(temp, path.basename(input));
    const changed = fs.readFileSync(input);
    changed.write("</script>", 0);
    fs.writeFileSync(copy, changed);
    assert.throws(() => exportDemo(temp, rejected), /differs from the published/);
    assert.equal(fs.existsSync(rejected), false);
    fs.copyFileSync(input, copy);
  }
  await page.goto(pathToFileURL(standalone).href);
  assert.match(await text("#bundle"), /CC BY 4.0/);
  assert.match(await text("#datasetText"), /1732\/1797 correct/);
  assert.deepEqual(await page.evaluate(() => rows.map(row => infer(model, row.pixels).guess)), expected);
  await page.locator("#miss").click();
  assert.equal(await text("#guess"), String(expected[wrong]));
  assert.deepEqual(problems, []);
  console.log("Both offline viewers matched all 1,797 Rattle predictions. The edited CSV round trip passed.");
}

async function main() {
  if (process.argv.length !== 3) throw Error("Usage: node check/classify_viewer.cjs DEMO_DIR");
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM, headless: true});
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), "boros-viewer-"));
  try {
    await check(browser, path.resolve(process.argv[2]), temp);
  } finally {
    await browser.close();
    fs.rmSync(temp, {recursive: true, force: true});
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
