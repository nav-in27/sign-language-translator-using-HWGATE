// Requires playwright-core, a running local studio and Chrome. No real microphone or camera.
const {chromium}=require('playwright-core');
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
(async()=>{
  const flags=['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'];
  if(process.argv[2]) flags.push('--use-file-for-fake-video-capture='+path.resolve(process.argv[2]));
  const browser=await chromium.launch({channel:'chrome',headless:true,args:flags});
  const page=await browser.newPage({viewport:{width:1366,height:820}});
  const errors=[],stats={};
  page.on('pageerror',e=>errors.push(e.message));
  const click=text=>page.getByText(text,{exact:true}).click();
  const box=page.locator('textarea');
  try {
    await page.goto('http://127.0.0.1:5173/',{waitUntil:'domcontentloaded'});
    const info=await (await page.request.get('http://127.0.0.1:8000/model/status')).json();
    await page.locator('.vocab-trigger').filter({hasText:String(info.profiles.default.count)}).waitFor();
    await page.evaluate(()=>{
      window.spoken=[];
      speechSynthesis.speak=message=>window.spoken.push(message.text);
    });
    const speech=()=>page.evaluate(()=>window.spoken);
    for(const [profile,m] of Object.entries(info.profiles)){
      await page.getByLabel('Isolated model').selectOption(profile);
      await click(m.count+' signs');
      const search=page.getByLabel('Search vocabulary');
      const term=info.catalog[profile][0].gloss;
      await search.fill(term);
      await page.locator('.vocabulary-list').getByText(term,{exact:true}).first().waitFor({timeout:2500});
      await page.getByLabel('Close vocabulary').click();
    }
    await page.getByLabel('Isolated model').selectOption('default');
    await page.screenshot({path:'runs/browser/studio.png',fullPage:true});
    if(info.profiles.extended) {
      await page.locator('.switch-study').click();
      assert.equal(await page.getByLabel('Isolated model').inputValue(),'extended');
      await click('Return to base model');
    }
    await page.getByLabel('Capture whole sign').check();
    assert(await page.getByText('Begin sign',{exact:true}).isDisabled());
    await page.getByLabel('Capture whole sign').uncheck();
    if(process.argv[2]){
      const outputs=[];
      await page.evaluate(()=>{
        window.results=[];
        const original=WebSocket.prototype.send;
        const watch=new WeakSet();
        WebSocket.prototype.send=function(message){
          if(!watch.has(this)){
            watch.add(this);
            this.addEventListener('message',({data})=>{
              const d=JSON.parse(data);
              if(d.timestamp) window.results.push({latency:performance.timeOrigin+performance.now()-1000*d.timestamp,
                timestamp:d.timestamp,sign:d.confirmed_sign,seq:d.seq_id});
            });
          }
          return original.call(this,message);
        };
      });
      await click('Start camera');
      await page.waitForTimeout(26000);
      outputs.push(...await page.evaluate(()=>window.results));
      stats.frames=outputs.length;
      stats.signs=outputs.filter(r=>r.sign);
      stats.draft=await box.inputValue();
      if(outputs.length>1){
        stats.fps=(outputs.length-1)/(outputs.at(-1).timestamp-outputs[0].timestamp);
        const latency=outputs.map(o=>o.latency).sort((a,b)=>a-b);
        stats.capture_response_p50=latency[Math.floor(.5*latency.length)];
        stats.capture_response_p95=latency[Math.floor(.95*latency.length)];
      }
      assert.deepEqual(await speech(),[]);
      if(stats.draft){
        await click('Confirm & speak');
        assert.deepEqual(await speech(),[stats.draft]);
      }
      await click('Stop camera');
      await page.evaluate(()=>window.spoken=[]);
    }
    await click('Sentence draft');
    await box.fill('Testing');
    await click('Confirm & speak');
    await click('Replay');
    assert.deepEqual(await speech(),['Testing','Testing']);
    await box.fill('Edited');
    await click('Audio ON');
    await click('Confirm');
    await page.getByText('Confirmed',{exact:true}).waitFor();
    await click('Fingerspelling');
    await page.locator('#review-gloss').fill('review');
    await click('Use reviewed spelling');
    assert.equal(await box.inputValue(),'review');
    await click('Continuous (lab)');
    await page.locator('#review-gloss').fill('WHO YOU');
    await click('Use reviewed glosses');
    await page.waitForFunction(()=>document.querySelector('textarea').value==='Who are you?');
    assert.deepEqual(await speech(),['Testing','Testing']);
    stats.widths=[];
    for(const width of [1366,390]){
      await page.setViewportSize({width,height:820});
      await page.waitForTimeout(350);
      const w=await page.evaluate(()=>document.body.scrollWidth);
      stats.widths.push(w);
      await page.screenshot({path:'runs/browser/verified-'+width+'.png',fullPage:true});
      assert(w<=width);
    }
    stats.profiles=Object.keys(info.profiles);
    assert.deepEqual(errors,[]);
    stats.checksPassed=true;
  } finally {
    stats.errors=errors;
    console.log(stats);
    fs.writeFileSync('runs/browser/metrics.json',JSON.stringify(stats,null,2));
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
