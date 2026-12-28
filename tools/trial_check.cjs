// Uses an existing Y4M fixture in a virtual camera. No physical webcam or microphone.
const {chromium} = require("playwright-core");
const path = require("node:path");
const assert = require("node:assert/strict");
const fs = require("node:fs");
(async () => {
  const fixture = path.resolve(process.argv[2] || "runs/browser/input.y4m");
  assert(fs.existsSync(fixture));
  const browser = await chromium.launch({channel:"chrome",headless:true,args:[
    "--use-fake-device-for-media-stream","--use-fake-ui-for-media-stream",
    "--use-file-for-fake-video-capture="+fixture]});
  try {
    const page = await browser.newPage({acceptDownloads:true});
    page.setDefaultTimeout(15000);
    page.on("pageerror",e=>console.log(e.message));
    await page.goto("http://127.0.0.1:5173/",{waitUntil:"domcontentloaded"});
    const button=name=>page.getByRole("button",{name,exact:true});
    await button("Start camera").click();
    await page.waitForFunction(()=>document.querySelector(".camera-container video")?.readyState>=2);
    await page.locator(".trial-panel summary").click();
    const panel=page.locator(".trial-panel");
    await panel.locator("input[pattern]").fill("Fixture01");
    const expected=panel.locator("select[name=expected]");
    const label=await expected.locator("option").evaluateAll(a=>a.find(o=>o.value.toLowerCase()==="hello")?.value);
    assert(label);
    await expected.selectOption(label);
    for(const s of await panel.locator("select:not([name=expected]):not([name=profile])").all()) await s.selectOption({index:1});
    assert(await button("Record trial").isDisabled());
    await panel.locator("input[type=checkbox]").check();
    await button("Record trial").click();
    await button("Finish trial").waitFor();
    await page.waitForTimeout(3600);
    await button("Finish trial").click();
    const zip=page.waitForEvent("download");
    await button("Download ZIP").click();
    await (await zip).saveAs("runs/trial-smoke.zip");
    await button("Clear trials").click();
    assert(await button("Download ZIP").isDisabled());
    await button("Stop camera").click();
    console.log("Virtual camera ZIP smoke passed.");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
