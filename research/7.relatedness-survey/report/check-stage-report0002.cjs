// Local presentation checks: owned browser only; no research model execution.
const fs=require('fs'),path=require('path'),crypto=require('crypto');
const {pathToFileURL,fileURLToPath}=require('url');
const base=path.resolve(__dirname,'..');
const owned=path.resolve(base,'../../.cache/relatedness-survey');
process.env.TMPDIR=path.join(owned,'report-tools/tmp');
process.env.XDG_CACHE_HOME=path.join(owned,'report-tools/cache');
process.env.LD_LIBRARY_PATH=path.join(owned,'report-tools/browser-libs/extracted/usr/lib/x86_64-linux-gnu');
process.env.FONTCONFIG_FILE=path.join(owned,'report-tools/report-fonts.conf');
const {chromium}=require(path.join(owned,'report-tools/playwright-core'));
let activeBrowser;
(async()=>{
 const target=path.join(__dirname,'0002-阶段工作汇报-20261202.html');
 const out=path.join(__dirname,'0002-report-checks.json');
 if(fs.existsSync(out))throw Error('Preserve completed checks');
 const cache=path.join(owned,'report-review/0002/final');fs.mkdirSync(cache,{recursive:true});
 const result={checked_at:new Date().toISOString(),scope:'Local progress-report presentation, links and counts; no research execution',viewports:[],screenshots:[],errors:[]};
 const browser=await chromium.launch({executablePath:path.join(owned,'report-tools/chromium_headless_shell-1194/chrome-linux/headless_shell'),headless:true,args:['--no-sandbox','--disable-gpu']});
 activeBrowser=browser;
 for(const [name,width,height] of [['desktop',1440,1000],['mobile',390,844]]){
  const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
  page.on('pageerror',e=>result.errors.push(e.message));
  await page.goto(pathToFileURL(target).href);await page.evaluate(()=>document.fonts.ready);
  const state=await page.evaluate(()=>({document_width:document.documentElement.scrollWidth,headings:document.querySelectorAll('h2').length,tables:document.querySelectorAll('table').length,closed_rows:document.querySelectorAll('table')[1].querySelectorAll('tr').length-1,links:[...document.querySelectorAll('a[href]')].map(a=>a.getAttribute('href')),external_requests:performance.getEntriesByType('resource').map(r=>r.name).filter(u=>/^https?:/.test(u))}));
  if(state.document_width>width+1||state.headings!==5||state.tables!==2||state.closed_rows!==31)throw Error('Incomplete content or overflow '+JSON.stringify(state));
  for(const link of state.links){if(/^https?:/.test(link))continue;if(!fs.existsSync(fileURLToPath(new URL(link,pathToFileURL(target)))))throw Error('Missing link '+link);}
  if(state.external_requests.length)throw Error('Unexpected network dependency');
  result.viewports.push({name,width,height,...state});
  for(const [label,heading] of [['hero',null],['closures','已结项资源：逐项入口']]){
   if(heading)await page.getByRole('heading',{name:heading,exact:true}).scrollIntoViewIfNeeded();else await page.evaluate(()=>scrollTo(0,0));
   const output=path.join(cache,`${name}-${label}.png`);await page.screenshot({path:output});
   result.screenshots.push({path:output,sha256:crypto.createHash('sha256').update(fs.readFileSync(output)).digest('hex')});
  }
  await page.close();
 }
 await browser.close();
 if(result.errors.length)throw Error(result.errors.join('\n'));
 for(const ext of ['md','html'])result[ext+'_sha256']=crypto.createHash('sha256').update(fs.readFileSync(target.replace(/html$/,ext))).digest('hex');
 result.actual_visual_review='Pending separate actual screenshot inspection; mechanical checks do not constitute visual approval';
 fs.writeFileSync(out,JSON.stringify(result,null,2)+'\n');
 console.log(JSON.stringify(result.viewports.map(x=>({name:x.name,width:x.width,document_width:x.document_width,closed_rows:x.closed_rows,headings:x.headings,links:x.links.length}))));
})().catch(async e=>{console.error(e);if(activeBrowser)await activeBrowser.close();process.exitCode=1;});
