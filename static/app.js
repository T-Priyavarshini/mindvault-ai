const $ = (s) => document.querySelector(s);
const chatForm = $('#chatForm'), input = $('#messageInput'), messages = $('#messages');
let knowledge = [], editingId = null, busy = false;

function toast(text) { const el=$('#toast'); el.textContent=text; el.classList.add('show'); setTimeout(()=>el.classList.remove('show'),2300); }
function setCount() { $('#knowledgeCount').textContent=knowledge.length; $('#knowledgeSummary').textContent=`${knowledge.length} saved ${knowledge.length===1?'item':'items'}`; }
function escapeHTML(s) { return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function formatAnswer(text) { return escapeHTML(text).split(/\n\n+/).map(p=>`<p>${p.replace(/\*\*(.+?):\*\*/g,'<strong>$1:</strong>').replace(/\*(.+?)\*/g,'<em>$1</em>')}</p>`).join(''); }
function appendMessage(role, text, source) {
  const row=document.createElement('div'); row.className=`message ${role}`;
  row.innerHTML=`<div class="message-avatar">${role==='user'?'PV':'✳'}</div><div class="bubble-wrap"><div class="message-name">${role==='user'?'You':'MindVault'}</div><div class="bubble">${role==='user'?escapeHTML(text):formatAnswer(text)}</div>${source?`<div class="source-tag">${source==='retrieval'?'▧  FROM SAVED KNOWLEDGE':source==='model'?'✳  EXPERIMENTAL SLM OUTPUT':'↳  NO MATCH FOUND'}</div>`:''}</div>`;
  messages.appendChild(row); messages.scrollTop=messages.scrollHeight; return row;
}
function showConversation() { $('#welcome').classList.add('hidden'); messages.classList.add('visible'); }
async function sendMessage(text) {
  text=text.trim(); if(!text||busy)return; busy=true; $('#sendButton').disabled=true; showConversation(); appendMessage('user',text);
  const pending=appendMessage('assistant',''); pending.querySelector('.bubble').innerHTML='<div class="typing"><span></span><span></span><span></span></div>';
  try { const res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text})}); const data=await res.json(); if(!res.ok)throw Error(data.error||'Could not get a response.'); pending.querySelector('.bubble').innerHTML=formatAnswer(data.answer); const wrap=pending.querySelector('.bubble-wrap'); const tag=document.createElement('div'); tag.className='source-tag'; tag.textContent=data.source==='retrieval'?'▧  FROM SAVED KNOWLEDGE':data.source==='model'?'✳  EXPERIMENTAL SLM OUTPUT':'↳  NO MATCH FOUND'; wrap.appendChild(tag); if(data.model_output?.trim()){const draft=document.createElement('div');draft.className='model-draft';draft.innerHTML=`<div>✳ &nbsp; SLM DRAFT <span>UNVERIFIED · MAY BE INACCURATE</span></div><p>${escapeHTML(data.model_output)}</p>`;wrap.appendChild(draft);} }
  catch(e){pending.querySelector('.bubble').textContent=e.message;}
  finally {busy=false;$('#sendButton').disabled=false;input.focus();messages.scrollTop=messages.scrollHeight;}
}
chatForm.addEventListener('submit',e=>{e.preventDefault();const text=input.value;input.value='';input.style.height='auto';sendMessage(text);});
input.addEventListener('input',()=>{input.style.height='auto';input.style.height=Math.min(input.scrollHeight,120)+'px';});
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();chatForm.requestSubmit();}});
document.querySelectorAll('.suggestion').forEach(b=>b.addEventListener('click',()=>sendMessage(b.dataset.prompt)));
$('#newChat').addEventListener('click',()=>{messages.innerHTML='';messages.classList.remove('visible');$('#welcome').classList.remove('hidden');input.value='';input.focus();});
$('#clearChat').addEventListener('click',()=>{$('#newChat').click();toast('Conversation cleared');});

async function fetchKnowledge(){try{const r=await fetch('/api/knowledge');knowledge=await r.json();setCount();renderKnowledge();}catch{toast('Could not load knowledge.');}}
function renderKnowledge(){const q=$('#knowledgeSearch').value.trim().toLowerCase();const rows=knowledge.filter(x=>(x.category+' '+x.content).toLowerCase().includes(q));$('#knowledgeList').innerHTML=rows.length?rows.map(x=>`<article class="knowledge-card"><div class="card-top"><span class="category-pill">${escapeHTML(x.category)}</span><div class="card-actions"><button data-edit="${escapeHTML(x.id)}" title="Edit">Edit</button><button data-delete="${escapeHTML(x.id)}" title="Delete">Delete</button></div></div><p>${escapeHTML(x.content)}</p></article>`).join(''):`<div class="empty-state">${q?'No matching knowledge found.':'Your memory is ready for its first detail.'}</div>`;
  document.querySelectorAll('[data-edit]').forEach(b=>b.addEventListener('click',()=>openModal(knowledge.find(x=>x.id===b.dataset.edit))));
  document.querySelectorAll('[data-delete]').forEach(b=>b.addEventListener('click',()=>deleteKnowledge(b.dataset.delete)));}
$('#knowledgeSearch').addEventListener('input',renderKnowledge);
$('#exportKnowledge').addEventListener('click',()=>{const data=new Blob([JSON.stringify(knowledge,null,2)],{type:'application/json'});const url=URL.createObjectURL(data);const link=document.createElement('a');link.href=url;link.download='mindvault-knowledge.json';document.body.appendChild(link);link.click();link.remove();URL.revokeObjectURL(url);toast('Knowledge exported as JSON');});
$('#importKnowledge').addEventListener('click',()=>$('#knowledgeFile').click());
$('#knowledgeFile').addEventListener('change',async e=>{const file=e.target.files[0];if(!file)return;try{const items=JSON.parse(await file.text());if(!Array.isArray(items)||!items.length)throw Error('Choose a non-empty JSON array.');const r=await fetch('/api/knowledge/import',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({items})});const result=await r.json();if(!r.ok)throw Error(result.error||'Import failed.');await fetchKnowledge();toast(`Imported ${result.imported} ${result.imported===1?'item':'items'}`);}catch(err){toast(err.message||'Could not read that JSON file.');}finally{e.target.value='';}});
function showView(view){const isKnowledge=view==='knowledge';$('#chatView').classList.toggle('hidden',isKnowledge);$('#knowledgeView').classList.toggle('hidden',!isKnowledge);document.querySelectorAll('.nav-item').forEach(b=>b.classList.toggle('active',b.dataset.view===view));$('#pageName').textContent=isKnowledge?'Knowledge base':'Ask MindVault';if(isKnowledge)fetchKnowledge();}
document.querySelectorAll('.nav-item').forEach(b=>b.addEventListener('click',()=>showView(b.dataset.view)));
function openModal(item=null){editingId=item?.id||null;$('#knowledgeForm').reset();$('#categoryInput').value=item?.category||'';$('#contentInput').value=item?.content||'';$('.modal-card h2').textContent=item?'Edit saved detail':'Save a new detail';$('.modal-card .eyebrow').lastChild.textContent=item?' EDIT YOUR MEMORY':' ADD TO YOUR MEMORY';$('#modal').classList.remove('hidden');setTimeout(()=>$('#categoryInput').focus(),50);}
function closeModal(){$('#modal').classList.add('hidden');editingId=null;}
$('#addKnowledge').addEventListener('click',()=>openModal());$('#closeModal').addEventListener('click',closeModal);$('#cancelModal').addEventListener('click',closeModal);$('.modal-backdrop').addEventListener('click',closeModal);
$('#knowledgeForm').addEventListener('submit',async e=>{e.preventDefault();const wasEditing=Boolean(editingId);const payload={category:$('#categoryInput').value.trim(),content:$('#contentInput').value.trim()};const path=editingId?`/api/knowledge/${encodeURIComponent(editingId)}`:'/api/knowledge';try{const r=await fetch(path,{method:wasEditing?'PUT':'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});if(!r.ok)throw Error('Save failed');closeModal();await fetchKnowledge();toast(wasEditing?'Knowledge updated':'Added to your memory');}catch(err){toast(err.message);}});
async function deleteKnowledge(id){if(!confirm('Delete this saved detail?'))return;try{const r=await fetch(`/api/knowledge/${encodeURIComponent(id)}`,{method:'DELETE'});if(!r.ok)throw Error();await fetchKnowledge();toast('Knowledge deleted');}catch{toast('Could not delete that detail.');}}
async function checkStatus(){try{const r=await fetch('/api/status');const s=await r.json();$('#statusDot').classList.toggle('online',s.model_loaded);$('#modelStatus').textContent=s.model_loaded?'Local SLM ready':'Knowledge mode ready';$('#modelStatus').title=s.model_note||'';knowledge=await (await fetch('/api/knowledge')).json();setCount();}catch{$('#modelStatus').textContent='Server unavailable';}}
checkStatus();
