const menu = document.querySelector('#menu');
const nav = document.querySelector('nav');
const query = document.querySelector('input');
const results = document.querySelector('#results');
menu.onclick = () => menu.setAttribute('aria-expanded', String(nav.classList.toggle('open')));
query.oninput = () => {
  results.replaceChildren();
  const words = query.value.trim().toLowerCase().split(/\s+/);
  if (!words[0]) return;
  const matches = guides.filter(g => words.every(w => (g.title+' '+g.content).toLowerCase().includes(w)));
  const rank = g => words.filter(w => g.title.toLowerCase().includes(w)).length;
  for (const g of matches.sort((a,b)=>rank(b)-rank(a)).slice(0,8)) {
    const link = document.createElement('a');
    link.href = g.id+'.html';
    link.textContent = g.title;
    results.append(link);
  }
  if (!matches.length) results.textContent = 'No matching guides';
};
document.addEventListener('keydown', e => {
  if (e.key === '/' && e.target !== query) { e.preventDefault(); query.focus(); }
  if (e.key === 'Escape') { query.value = ''; results.replaceChildren(); query.blur(); }
  if (e.target === query && e.key === 'Enter') results.querySelector('a')?.click();
});
document.addEventListener('click', e => {
  if (!e.target.closest('.find')) results.replaceChildren();
});
query.onfocus = query.oninput;
if (window.mermaid) mermaid.initialize({startOnLoad:true,securityLevel:'strict',theme:'neutral'});
