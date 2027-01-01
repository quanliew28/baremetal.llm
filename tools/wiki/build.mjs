// Run from tools/wiki. Only the pages listed here and the named assets ship.
import fs from 'node:fs';
import path from 'node:path';
import {Marked} from 'marked';
import GithubSlugger from 'github-slugger';

const repo = 'https://github.com/quanliew28/baremetal.llm';
const out = '../../target/wiki';
const pages = [
  ['Start here','index','Documentation','README'],
  ['Start here','quickstart','Quick start','QUICKSTART'],
  ['Start here','faq','Common questions','FAQ'],
  ['Start here','support','Compatibility','COMPATIBILITY'],
  ['Platforms','hardware','Hardware & porting','PORTING'],
  ['Platforms','android','Android app','android'],
  ['Platforms','alioth','POCO F3 RAM boot','deployment'],
  ['Platforms','recovery','Recovery','RECOVERY'],
  ['Platforms','joyeuse','Joyeuse validation','M3B3-VALIDATOR'],
  ['Inference','engine','Engine architecture','ARCHITECTURE'],
  ['Inference','performance','CPU & GPU tuning','PERFORMANCE'],
  ['Inference','distributed','Distributed inference','DISTRIBUTED'],
  ['Inference','peers','Worker setup','phase41/README'],
  ['Inference','scheduling','Thermal scheduling','phase42/README'],
  ['Inference','shards','Model partitions','phase43/README'],
  ['Inference','cache','KV cache','phase44/README'],
  ['Inference','apps','Tap programs','phase39/README'],
  ['Project','audit','Candidate audit','phase59/README'],
  ['Project','validation','Phases 51–54','phase54/README'],
  ['Project','evidence','Device results','phase50/README'],
  ['Project','troubleshooting','Troubleshooting','TROUBLESHOOTING'],
  ['Project','roadmap','Roadmap','ROADMAP'],
  ['Project','release','Release guide','RELEASE'],
].map(([group,id,label,file])=>({group,id,label,file:'docs/'+file+'.md'}));
const escape = s => s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const version = escape(fs.readFileSync('../../VERSION','utf8').trim());
fs.rmSync(out,{recursive:true,force:true});
fs.mkdirSync(out,{recursive:true});
const write = (file,text)=>fs.writeFileSync(out+'/'+file,text);
for (const file of ['style.css','wiki.js','node_modules/mermaid/dist/mermaid.min.js','node_modules/mermaid/LICENSE'])
  fs.copyFileSync(file,out+'/'+path.basename(file));
fs.copyFileSync('../../docs/hardware/alioth-stage1-first-boot.jpg',out+'/alioth.jpg');
const search = [];
const links = [];
for (const page of pages) {
  const slugger = new GithubSlugger();
  const sections = [];
  const ids = new Set();
  page.ids = ids;
  let diagrams = false;
  const md = new Marked({renderer:{
    html(token) { return escape(token.text); },
    heading(token) {
      const text = token.text.replace(/[\[\]`*_]/g,'').replace(/\([^)]*\.md\)/g,'');
      const id = slugger.slug(text);
      ids.add(id);
      if (token.depth === 2) sections.push(`<a href="#${id}">${escape(text)}</a>`);
      return `<h${token.depth} id="${id}">${this.parser.parseInline(token.tokens)}</h${token.depth}>`;
    },
    code(token) {
      if (token.lang !== 'mermaid') return false;
      diagrams = true;
      return `<pre class="mermaid">${escape(token.text)}</pre>`;
    },
    table(token) { return '<div class="table">'+this.parser.renderer.constructor.prototype.table.call(this,token)+'</div>'; }
  },walkTokens(token) {
    if (!['image','link'].includes(token.type)) return;
    const href = token.href;
    if (/^(https?:|mailto:)/i.test(href)) return;
    if (/^[a-z]+:/i.test(href)) throw Error(href);
    const [relative,anchor] = href.split('#');
    const file = relative ? path.posix.join(path.dirname(page.file),relative) : page.file;
    const target = pages.find(p=>p.file===file);
    if (target) {
      token.href = target.id+'.html'+(anchor ? '#'+anchor : '');
      if (anchor) links.push([target,anchor,page.file]);
    } else {
      if (!fs.existsSync('../../'+file)) throw Error(page.file+' links to '+file);
      token.href = repo+'/'+(token.type==='image'?'raw':'blob')+'/main/'+file+(anchor?'#'+anchor:'');
    }
  }});
  const src = fs.readFileSync('../../'+page.file,'utf8');
  const body = md.parse(src);
  search.push({id:page.id,title:page.label,content:src.replace(/\s+/g,' ')});
  const nav = pages.map((p,i)=>(p.group!==pages[i-1]?.group?`<h3>${p.group}</h3>`:'')+
    `<a href="${p.id}.html" ${p===page?'aria-current="page"':''}>${escape(p.label)}</a>`).join('');
  write(page.id+'.html',`<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>${escape(page.label)} · baremetal.llm</title>
<link rel="stylesheet" href="style.css"><script defer src="search.js"></script>
${diagrams?'<script defer src="mermaid.min.js"></script>':''}<script defer src="wiki.js"></script></head>
<body><a class="skip" href="#content">Skip navigation</a><header><button id="menu" aria-expanded="false" aria-controls="nav">Menu</button>
<a class="brand" href="index.html"><b>▰</b> baremetal.llm</a><span>${version}</span>
<div class="find"><input type="search" placeholder="Search guides  /" aria-label="Search guides"><div id="results" aria-live="polite"></div></div>
<a class="github" href="${repo}">GitHub ↗</a></header>
<div class="layout"><nav id="nav">${nav}</nav><main id="content">
${page.id==='index'?`<section class="hero"><div><small>ARM64   /   RUST</small><h1>From a GGUF file to a running phone.</h1><a href="quickstart.html">Quick start →</a> <a href="evidence.html">Device results</a></div><img src="alioth.jpg" alt="POCO F3 diagnostic screen during RAM boot"></section>`:''}
<article>${body}</article><footer><a href="${repo}/blob/main/${page.file}">View Markdown ↗</a> · <a href="${repo}/issues">Report an issue ↗</a></footer>
</main><aside>${sections.length?'<h3>On this page</h3>'+sections.join(''):''}</aside></div></body></html>`);
}
for (const [target,id,from] of links)
  if (!target.ids.has(id)) throw Error(from+' links to missing '+target.file+'#'+id);
write('search.js','const guides = '+JSON.stringify(search)+';');
console.log('Built',pages.length,'guides');
