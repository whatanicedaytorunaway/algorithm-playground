// Optional development test. No dependencies are served by this harness.
const {chromium}=require('playwright');
const fs=require('node:fs'), path=require('node:path'), http=require('node:http');
const assert=require('node:assert/strict');
const mount='/algorithm-playground/';
const allowed=['index.html','ui.mjs','catalog.mjs','worker.mjs','engine.mjs'];
const rejected=[];
const server=http.createServer((req,res)=>{
  const name=req.url.slice(req.url.startsWith(mount)?mount.length:1)||'index.html';
  if(req.method!=='GET'||!allowed.includes(name)){
    rejected.push([req.method,req.url]);res.writeHead(404);res.end();return;
  }
  res.setHeader('Content-Type',name.endsWith('.html')?'text/html; charset=utf-8':'text/javascript');
  res.end(fs.readFileSync(path.join(__dirname,'../docs',name)));
});
async function check(){
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  const origin='http://127.0.0.1:'+server.address().port;
  const browser=await chromium.launch({args:['--disable-background-networking']});
  const {run}=await import('../docs/engine.mjs');
  console.log('Chromium',browser.version());
  try {
    for(const width of [1366,390]){
      const mobile=width<700;
      const ctx=await browser.newContext({viewport:{width,height:mobile?844:900},isMobile:mobile,hasTouch:mobile});
      const page=await ctx.newPage(),errors=[];
      page.setDefaultTimeout(6000);
      page.on('pageerror',e=>errors.push(e.message));
      page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
      let base;
      ctx.on('request',r=>{
        if(r.method()!=='GET'||(![base,...allowed.map(f=>base+f)].includes(r.url())))errors.push(r.url());
      });
      const wait=async()=>{
        await page.waitForSelector('#view:not([hidden])');
        await page.waitForSelector('#run:enabled');
        assert.equal(await page.isVisible('#error'),false);
      };
      const click=async s=>mobile?page.tap(s):page.click(s);
      const select=async k=>{
        if(mobile)await page.selectOption('#menu',k);
        else await click('[data-k="'+k+'"]');
        await wait();
      };
      for(const route of ['/',mount]){
        base=origin+route;
        await page.goto(base);await wait();
        assert.equal(await page.inputValue('#notes'),'');
        assert.equal(await page.inputValue('#menu'),'attention');
        if(route==='/')await page.evaluate(()=>localStorage.setItem('ap-v1','untouched'));
        const keys=await page.locator('nav button').evaluateAll(a=>a.map(el=>el.dataset.k));
        assert.equal(keys.length,8);
        for(const k of keys){
          await select(k);
          assert.equal(await page.inputValue('#menu'),k);
          assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
          if(k==='attention')await click('#flow button:nth-child(3)');
          if(process.argv[2] && route===mount && ['attention','agent','embedding'].includes(k)){
            await page.screenshot({path:path.join(process.argv[2],width+k+'.png'),fullPage:true});
          }
          await click('#challenge');await wait();
          assert.match(await page.innerText('#read'),/对照/);
          await page.locator('#fields input').first().press('Home');
          await click('#run');await wait();
          await page.selectOption('#maps','1');await page.locator('td').last().click();
          if(k!=='attention'){
            await page.press('#scrub','Home');
            await click('#play');
            await page.waitForFunction(()=>Number(document.querySelector('#scrub').value)>0);
            if(await page.innerText('#play')==='暂停')await click('#play');
          }
          await click('summary');
          assert(await page.isVisible('#a'));
          const note='test <b>text</b> '+k+route;
          await page.fill('#notes',note);await click('#done');
          const download=page.waitForEvent('download');await click('#export');
          const obj=JSON.parse(fs.readFileSync(await (await download).path()));
          assert.equal(obj.key,k);assert.equal(obj.notes,note);assert(obj.done);
          const expected=run(k,obj.params);
          function compare(x,y){
            if(typeof x==='number')return assert(Math.abs(x-y)<1e-10);
            if(!x||typeof x!=='object')return assert.equal(x,y);
            assert.deepEqual(Object.keys(x).sort(),Object.keys(y).sort());
            for(const name in x)compare(x[name],y[name]);
          }
          compare(obj.frames,expected.frames);
          await page.reload();await wait();
          assert.equal(await page.inputValue('#notes'),note);
          assert.match(await page.innerText('#done'),/撤销/);
          await click('#reset');await wait();
          await page.setInputFiles('#file',{name:'config.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(obj))});
          await page.waitForFunction(()=>document.querySelector('#status').innerText.includes('已复跑'));
          assert.equal(await page.locator('#hint pre').textContent(),note);
          assert.equal(await page.locator('#hint pre b').count(),0);
          assert.equal(await page.locator('#fields input').first().inputValue(),String(Object.values(obj.params)[0]));
        }
        await ctx.setOffline(true);
        for(const k of keys){await select(k);await click('#reset');await wait()}
        await ctx.setOffline(false);
        assert.equal(await page.evaluate(()=>localStorage.getItem('ap-v1')),'untouched');
        assert.deepEqual(errors,[]);
        console.log(width,route,'8 passed, including warm offline rerun');
      }
      await ctx.close();
    }
    assert.deepEqual(rejected,[]);
  } finally {await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1}).finally(()=>server.close());
