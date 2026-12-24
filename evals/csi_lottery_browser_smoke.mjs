import {spawn} from 'node:child_process';
import {mkdirSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
const root=process.cwd(), out=resolve(root,'artifacts/csi_lottery_revision/browser');
mkdirSync(out,{recursive:true});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const python=spawn('D:/gpt/timeseries_repo_review/.venv/Scripts/python.exe',
 ['run_web.py','--port','18767','--no-prompt','--no-open'],
 {cwd:root,windowsHide:true,stdio:'ignore',env:{...process.env,MTSA_API_DB:resolve(out,'state.sqlite3'),MTSA_LLM_API_KEY:''}});
const chrome=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',
 ['--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check',
 '--remote-debugging-port=19337','--user-data-dir='+resolve(out,'profile'),'about:blank'],
 {windowsHide:true,stdio:'ignore'});
let ws;
try{
 let targets;
 for(let i=0;i<160;i++){try{
  await fetch('http://127.0.0.1:18767/');
  targets=await (await fetch('http://127.0.0.1:19337/json')).json(); break;
 }catch{await sleep(250)}}
 if(!targets)throw Error('preview or Chrome did not start');
 ws=new WebSocket(targets.find(t=>t.type==='page').webSocketDebuggerUrl);
 await new Promise((r,j)=>{ws.addEventListener('open',r,{once:true});ws.addEventListener('error',j,{once:true})});
 let sequence=0;const pending=new Map();
 ws.addEventListener('message',event=>{const m=JSON.parse(event.data);if(m.id&&pending.has(m.id)){
  const {r,j}=pending.get(m.id);pending.delete(m.id);m.error?j(Error(JSON.stringify(m.error))):r(m.result)}});
 async function command(method,params={}){const id=++sequence;const p=new Promise((r,j)=>pending.set(id,{r,j}));ws.send(JSON.stringify({id,method,params}));return p}
 async function evaluate(expression){const r=await command('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
  if(r.exceptionDetails)throw Error(r.exceptionDetails.text);return r.result.value;}
 await command('Page.navigate',{url:'http://127.0.0.1:18767/'});
 for(let i=0;i<100;i++){if(await evaluate("Boolean(document.getElementById('scene')) && !document.getElementById('connection').textContent.includes('正在')"))break;await sleep(100)}
 const results=[];
 for(const scene of ['csi','lottery']){
  const result=await evaluate(`(async()=>{
   document.getElementById('mode').value='research';const scene=document.getElementById('scene');scene.value='${scene}';scene.onchange();
   document.getElementById('sample').click();
   for(let i=0;i<100;i++){if(document.getElementById('filename').textContent.includes('${scene}_demo.csv'))break;await new Promise(r=>setTimeout(r,100))}
   return {scene:scene.value,filename:document.getElementById('filename').textContent,
    toolModeDisabled:document.querySelector('#mode option[value="agent"]').disabled,
    mode:document.getElementById('mode').value,error:document.getElementById('formError').hidden?null:document.getElementById('formError').textContent};
  })()`);
  if(result.error||!result.filename.includes(scene+'_demo.csv')||!result.toolModeDisabled||result.mode!=='research')throw Error(JSON.stringify(result));
  results.push(result);
 }
 for(const scene of ['csi','lottery']){
  const file='file:///'+resolve(root,'artifacts/csi_lottery_revision',scene,'report.html').replaceAll('\\','/');
  await command('Page.navigate',{url:file});
  let ready=false;
  for(let i=0;i<150;i++){ready=await evaluate("Boolean(document.querySelector('.plotly .main-svg'))");if(ready)break;await sleep(100)}
  if(!ready)throw Error('chart failed: '+scene);
  results.push({scene,reportChartRendered:true});
 }
 writeFileSync(resolve(out,'summary.json'),JSON.stringify(results,null,2));
 console.log(JSON.stringify(results,null,2));
}finally{
 if(ws)ws.close();
 python.kill();
 chrome.kill();
}
