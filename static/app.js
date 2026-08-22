const API = {
  async request(path, options = {}) {
    const response = await fetch(path, { ...options, signal: AbortSignal.timeout(30000) });
    let data = null;
    try { data = await response.json(); } catch { data = { detail: await response.text() }; }
    if (!response.ok) throw new Error(data.detail || data.message || `Request failed (${response.status})`);
    return data;
  },
  ask(query, k = 5) { return this.request('/ask', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ query, k }) }); },
  voice(file, k = 5) { const body = new FormData(); body.append('file', file, file.name || 'voice.webm'); return this.request(`/ask/voice?k=${k}`, { method: 'POST', body }); },
  health() { return this.request('/health'); },
  latency() { return this.request('/latency/report?as_json=true'); },
};
const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem(`hhg:${key}`)) ?? fallback; } catch { return fallback; } },
  set(key, value) { localStorage.setItem(`hhg:${key}`, JSON.stringify(value)); },
  remove(key) { localStorage.removeItem(`hhg:${key}`); },
};
const state = {
  page: 'chat', conversations: store.get('conversations', []), currentId: null,
  health: null, latency: null, lastResponse: null, recording: false,
  theme: store.get('theme', 'dark'), density: store.get('density', 'comfortable'), tasks: store.get('tasks', []), lastRequest: null,
};
const $ = (selector) => document.querySelector(selector);
const app = $('#app');
function escapeText(value) { return String(value ?? ''); }
function toast(message) { const el = document.createElement('div'); el.className = 'toast'; el.textContent = message; document.body.append(el); setTimeout(() => el.remove(), 3500); }
function titleFor(query) { const words = query.trim().split(/\s+/).slice(0, 6); return words.join(' ').replace(/[?.!,]+$/, '') || 'New chat'; }
function newConversation() { const conversation = { id: crypto.randomUUID(), title: 'New chat', createdAt: new Date().toISOString(), messages: [] }; state.conversations.unshift(conversation); state.currentId = conversation.id; persistConversations(); return conversation; }
function currentConversation() { return state.conversations.find(item => item.id === state.currentId) || null; }
function persistConversations() { store.set('conversations', state.conversations.slice(0, 40)); }
function ensureConversation() { return currentConversation() || newConversation(); }
function icon(name) { return ({home:'⌂', chat:'◌', agents:'✦', research:'⌕', tools:'▣', console:'◈', tasks:'▤', library:'▥', skills:'◉', settings:'⚙'}[name] || '•'); }
function shell() {
  app.innerHTML = `<aside class="sidebar"><div class="brand"><span class="brand-mark">▲</span><span class="brand-text">Odysseus AI</span></div>
    <div class="group"><div class="group-label">Workspace</div>${nav('chat','New Chat')}${nav('chats','Chats')}</div>
    <div class="group"><div class="group-label">Intelligence</div>${nav('agents','Agents')}${nav('research','Deep Research')}${nav('tools','Tools')}</div>
    <div class="group"><div class="group-label">Operations</div>${nav('console','Console')}${nav('tasks','Tasks')}${nav('library','Library')}${nav('skills','Skills')}</div>
    <div class="group"><div class="group-label">System</div>${nav('settings','Settings')}</div>
    <div class="sidebar-bottom"><div class="profile"><div class="avatar">HH</div><div><b>Local workspace</b><small id="side-status">Checking status...</small></div></div></div></aside>
    <main class="main"><div class="topbar"><button class="icon-btn mobile-menu" aria-label="Open navigation">☰</button><span class="eyebrow">HHG Goa 2026 · Voice RAG Workspace</span><span class="status"><i class="dot"></i><span id="status">Checking workspace...</span></span></div><div id="view" class="content"></div></main>`;
  document.querySelectorAll('[data-page]').forEach(button => button.addEventListener('click', () => navigate(button.dataset.page)));
  $('.mobile-menu').addEventListener('click', () => $('.sidebar').classList.toggle('open'));
  document.documentElement.dataset.theme = state.theme;
  document.documentElement.dataset.density = state.density;
}
function nav(page, label) { return `<button class="nav-item ${state.page === page ? 'active' : ''}" data-page="${page}"><span class="nav-icon">${icon(page)}</span><span>${label}</span></button>`; }
function navigate(page) { state.page = page; shell(); render(); }
function pageHeader(title, subtitle) { return `<h1 class="page-title">${title}</h1><p class="page-subtitle">${subtitle}</p>`; }
function chatView() {
  const conversation = ensureConversation();
  return `<section class="view"><div class="hero"><h1>${conversation.messages.length ? escapeText(conversation.title) : 'Welcome back.'}</h1><p>${conversation.messages.length ? 'Continue your grounded workspace conversation.' : 'Ask your grounded knowledge base anything.'}</p></div><div class="conversation" id="conversation">${conversation.messages.map(messageHtml).join('')}</div><form class="composer" id="ask-form"><textarea id="query" placeholder="Ask the knowledge base..." aria-label="Ask the knowledge base" required></textarea><div class="composer-actions"><div class="tool-row"><button type="button" class="icon-btn" id="voice" title="Record voice query">♩</button><button type="button" class="icon-btn" id="upload-audio" title="Upload audio file (.mp3, .wav, .m4a, .webm)">📁</button><input type="file" id="audio-file-input" class="hidden-file-input" accept=".mp3,.wav,.m4a,.webm,audio/*"><span id="record-state" class="eyebrow">Text, voice, or audio file query</span></div><button class="send" id="send" title="Send query">↑</button></div></form><div class="quick-grid">${quick('◌','Chat','Ask grounded questions','What is the speed of light?')}${quick('✦','Research','Search indexed context','How does photosynthesis work?')}${quick('⌕','Explain','Get a concise explanation','What is machine learning?')}${quick('⌁','Explore','Inspect a knowledge topic','What are the major bones in the human body?')}</div><div class="lower" style="margin-top:15px">${healthPanel()}${latencyPanel()}</div></section>`;
}
function quick(symbol, title, description, query) { return `<button class="quick" data-query="${escapeText(query)}"><span class="quick-icon">${symbol}</span><strong>${title}</strong><span>${description}</span></button>`; }
function messageHtml(message) {
  if (message.role === 'user') return `<div class="message user"><div class="bubble">${escapeText(message.content)}</div></div>`;
  const data = message.data || {}; const grounded = data.grounded; const sources = Array.isArray(data.sources) ? data.sources : [];
  const breakdown = Object.entries(data.latency || {}).map(([key, value]) => `<span>${key.replace('_ms','').replaceAll('_',' ')} <b>${Number(value).toFixed(2)} ms</b></span>`).join('');
  const sourceHtml = sources.length ? `<div class="sources">${sources.map((source, index) => { const text = source.text || source.document || ''; const meta = source.chunk_strategy || source.passage_id || 'Retrieved passage'; const detail = document.createElement('div'); detail.textContent = text; return `<details class="source"><summary>[${index + 1}] ${escapeText(meta)}</summary><p>${escapeText(detail.textContent)}</p></details>`; }).join('')}</div>` : '';
  return `<div class="message assistant"><div class="bubble">${escapeText(message.content)}<div class="message-meta"><span class="pill ${grounded ? '' : 'warn'}">${grounded ? '● Grounded' : '⚠ Needs review'}</span>${data.latency?.total_ms != null ? `<span>${Number(data.latency.total_ms).toFixed(2)} ms</span>` : ''}</div>${sourceHtml}${breakdown ? `<details style="margin-top:9px"><summary class="muted">Latency breakdown</summary><div class="latency-breakdown">${breakdown}</div></details>` : ''}</div></div>`;
}
function healthPanel() { return `<section class="panel"><div class="panel-head"><h2>Workspace signals</h2><button class="refresh" id="refresh-health">Refresh</button></div><div id="health-content" class="empty">Loading workspace status...</div></section>`; }
function latencyPanel() { return `<section class="panel"><div class="panel-head"><h2>Latency report</h2><button class="refresh" id="refresh-latency">Refresh</button></div><div id="latency-content" class="empty">Loading report...</div></section>`; }
function render() { const view = $('#view'); if (state.page === 'chat') view.innerHTML = chatView(); else view.innerHTML = pageView(state.page); bindView(); if (state.page === 'chat') { refreshHealth(); refreshLatency(); } }
function bindView() {
  document.querySelectorAll('[data-query]').forEach(button => button.addEventListener('click', () => { if (state.page !== 'chat') { navigate('chat'); setTimeout(() => { $('#query').value = button.dataset.query; submitText(button.dataset.query); }, 0); } else { $('#query').value = button.dataset.query; $('#query').focus(); } }));
  $('#agent-form')?.addEventListener('submit', event => { event.preventDefault(); const value = $('#agent-query').value.trim(); if (value) { navigate('chat'); setTimeout(() => submitText(value), 0); } });
  $('#ask-form')?.addEventListener('submit', event => { event.preventDefault(); submitText($('#query').value); });
  $('#voice')?.addEventListener('click', toggleRecording);
  $('#upload-audio')?.addEventListener('click', () => $('#audio-file-input')?.click());
  $('#audio-file-input')?.addEventListener('change', event => { const file = event.target.files?.[0]; if (file) processAudioFile(file, 'upload'); event.target.value = ''; });
  $('#refresh-health')?.addEventListener('click', refreshHealth); $('#refresh-latency')?.addEventListener('click', refreshLatency);
  $('#clear-history')?.addEventListener('click', () => { state.conversations = []; state.currentId = null; persistConversations(); toast('Chat history cleared'); navigate('chat'); }); $('#new-chat')?.addEventListener('click', () => { newConversation(); navigate('chat'); });
  $('#task-form')?.addEventListener('submit', addTask); document.querySelectorAll('[data-task]').forEach(button => button.addEventListener('click', () => updateTask(button.dataset.task, button.dataset.action)));
  $('#theme')?.addEventListener('change', event => { state.theme = event.target.value; store.set('theme', state.theme); document.documentElement.dataset.theme = state.theme; }); $('#density')?.addEventListener('change', event => { state.density = event.target.value; store.set('density', state.density); document.documentElement.dataset.density = state.density; toast('Density preference saved'); });
}
async function submitText(rawQuery) { const query = rawQuery.trim(); if (!query || state.recording) return; const conversation = ensureConversation(); conversation.title = conversation.messages.length ? conversation.title : titleFor(query); conversation.messages.push({ role:'user', content:query }); state.lastRequest = { method:'POST', path:'/ask', body:{query, k:5}, at:new Date().toISOString() }; render(); const send = $('#send'); if (send) send.disabled = true; const pending = { role:'assistant', content:'Retrieving context and generating a grounded answer...', data:{grounded:false} }; conversation.messages.push(pending); render(); try { const data = await API.ask(query); pending.content = data.answer || 'The service returned no answer.'; pending.data = data; state.lastResponse = data; } catch (error) { pending.content = friendlyError(error); pending.data = { grounded:false, error:error.message }; toast(error.message); } persistConversations(); render(); }
function friendlyError(error) { return `Unable to generate an answer.\n\n${error.message || 'The RAG service could not be reached.'}`; }
async function refreshHealth() { try { state.health = await API.health(); const rag = state.health.rag || {}; $('#status').textContent = rag.healthy ? 'Workspace online' : 'RAG unavailable'; $('#side-status').textContent = rag.healthy ? `${rag.total_documents ?? 0} indexed chunks` : 'RAG unavailable'; const host = $('#health-content'); if (host) host.innerHTML = `<div class="stat-row"><span>Knowledge chunks</span><b>${rag.total_documents ?? 0}</b></div><div class="stat-row"><span>RAG status</span><b>${rag.healthy ? 'Healthy' : 'Unavailable'}</b></div><div class="stat-row"><span>Queries tracked</span><b>${state.health.queries_tracked ?? 0}</b></div><div class="stat-row"><span>STT provider</span><b>${escapeText(state.health.stt?.provider || 'unknown')}</b></div>${rag.total_documents === 0 ? '<p class="muted">Knowledge base is empty. Run <b>scripts/mock_ingest.py</b> to add local test documents.</p>' : ''}`; } catch { $('#status').textContent = 'API unavailable'; $('#side-status').textContent = 'Connection failed'; const host = $('#health-content'); if (host) { host.className = 'empty'; host.textContent = 'Unable to reach the workspace health service.'; } } }
async function refreshLatency() { try { state.latency = await API.latency(); const host = $('#latency-content'); if (!host) return; if (state.latency.message) { host.className = 'empty'; host.textContent = 'No latency data yet. Run a query to start collecting metrics.'; return; } const total = state.latency.stages?.total_ms || {}; host.className = 'metric-grid'; host.innerHTML = ['p50','p70','p90','p100'].map(key => `<div class="metric"><span>${key}</span><b>${total[key] != null ? Number(total[key]).toFixed(2) + ' ms' : '—'}</b></div>`).join(''); } catch { const host = $('#latency-content'); if (host) host.textContent = 'Latency report unavailable.'; } }
async function processAudioFile(file, source = 'voice') {
  const conversation = ensureConversation();
  const stateLabel = $('#record-state');
  if (stateLabel) { stateLabel.textContent = 'Transcribing audio...'; stateLabel.className = 'recording'; }
  const send = $('#send'); if (send) send.disabled = true;
  const pendingUser = { role: 'user', content: source === 'upload' ? `📁 Audio upload: ${file.name}` : '🎤 Recorded voice query...' };
  const pendingAssistant = { role: 'assistant', content: 'Transcribing audio → Searching knowledge base → Generating answer...', data: { grounded: false } };
  conversation.messages.push(pendingUser, pendingAssistant);
  render();

  try {
    if ($('#record-state')) $('#record-state').textContent = 'Searching knowledge base...';
    const data = await API.voice(file);
    if (data.transcript) {
      pendingUser.content = source === 'upload' ? `📁 Audio transcript: "${data.transcript}"` : `🎤 Voice transcript: "${data.transcript}"`;
      conversation.title = conversation.messages.length > 2 ? conversation.title : titleFor(data.transcript);
    }
    pendingAssistant.content = data.answer || 'No answer returned.';
    pendingAssistant.data = data;
    state.lastResponse = data;
  } catch (error) {
    pendingAssistant.content = friendlyError(error);
    pendingAssistant.data = { grounded: false, error: error.message };
    toast(error.message || 'Audio RAG pipeline error');
  } finally {
    if ($('#record-state')) { $('#record-state').textContent = 'Text, voice, or audio file query'; $('#record-state').className = 'eyebrow'; }
    if (send) send.disabled = false;
    persistConversations();
    render();
  }
}
async function toggleRecording() {
  if (state.recording) { if (state.recorder) state.recorder.stop(); return; }
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) { toast('Voice recording is not supported by this browser.'); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({audio:true});
    const chunks = [];
    const recorder = new MediaRecorder(stream);
    state.recording = true; state.recorder = recorder;
    $('#voice').textContent = '■';
    $('#record-state').textContent = 'Listening...'; $('#record-state').className = 'recording';
    recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    recorder.onstop = async () => {
      stream.getTracks().forEach(track => track.stop());
      state.recording = false;
      $('#voice').textContent = '♩';
      const file = new File([new Blob(chunks, {type: recorder.mimeType || 'audio/webm'})], 'voice.webm', {type: recorder.mimeType || 'audio/webm'});
      await processAudioFile(file, 'voice');
    };
    recorder.start();
  } catch {
    toast('Microphone permission was denied or unavailable.');
    state.recording = false;
    $('#voice').textContent = '♩';
  }
}
function pageView(page) {
  const pages = { agents: ["Agents", "Run the actual RAG Answer Agent against your indexed knowledge base.", `<div class="feature-card"><h3>RAG Answer Agent</h3><p>Guardrails → Retrieval → LLM → Groundedness</p><span class="tag">Available · POST /ask</span><form id="agent-form" class="form-row" style="margin-top:16px"><input class="text-input" id="agent-query" placeholder="Enter a research question" required><button class="secondary">Run agent</button></form></div>`], research: ["Knowledge Base Research", "Research indexed knowledge with grounded retrieval. This workspace does not claim to search the public web.", `<div class="feature-card"><h3>Indexed-context research</h3><p>Ask a question and inspect the returned answer, sources, grounding, and latency.</p><button class="secondary" data-query="Summarize the indexed knowledge">Start research</button></div>`], tools: ["Tools", "Actual capabilities exposed by the current FastAPI service.", `<div class="cards">${tool('RAG Query','Available','POST /ask')}${tool('Voice RAG','Available','POST /ask/voice')}${tool('Speech Transcription','Available','POST /transcribe')}${tool('Health Monitor','Available','GET /health')}${tool('Latency Analytics','Available','GET /latency/report')}</div>`], console: ["Console", "Safe operational metadata and the most recent request inspector.", `<div class="cards">${metricCard('API status', state.health?.status || 'Loading')}${metricCard('RAG status', state.health?.rag?.healthy ? 'Healthy' : 'Unknown')}${metricCard('Embedding', state.health?.rag?.lanes?.[0]?.name || 'Unknown')}${metricCard('STT provider', state.health?.stt?.provider || 'Unknown')}${metricCard('Indexed chunks', state.health?.rag?.total_documents ?? 'Unknown')}${metricCard('Queries', state.health?.queries_tracked ?? 'Unknown')}</div><details class="panel" style="margin-top:14px"><summary>Last request / response inspector</summary><pre class="muted" style="white-space:pre-wrap">${escapeText(JSON.stringify({request:state.lastRequest,response:state.lastResponse}, null, 2))}</pre></details><p><a class="secondary" href="/docs" target="_blank" rel="noreferrer">Open API Docs</a></p>`], tasks: ["Tasks", "Keep lightweight research workflow tasks in this browser.", `<form id="task-form" class="form-row"><input class="text-input" id="task-input" placeholder="Add a workspace task" required><button class="secondary">Add task</button></form><div class="task-list">${state.tasks.length ? state.tasks.map(task => `<label class="task ${task.done ? 'done' : ''}"><input type="checkbox" data-task="${task.id}" data-action="toggle" ${task.done ? 'checked' : ''}><span>${escapeText(task.text)}</span><button type="button" class="secondary" data-task="${task.id}" data-action="delete">Delete</button></label>`).join('') : '<span class="muted">No tasks yet.</span>'}</div>`], library: ["Library", "The searchable knowledge layer behind this workspace.", `<div class="cards">${metricCard('Source','ai4bharat/MSMARCO-XI')}${metricCard('Documents', state.health?.rag?.total_documents ?? 'Unknown')}${metricCard('Embedding', state.health?.rag?.lanes?.[0]?.model || 'FastEmbed')}${metricCard('Vector store','ChromaDB')}</div><div class="panel" style="margin-top:14px"><h3>Local ingestion</h3><p class="muted">For a local smoke test, run:</p><pre class="muted">C:/Python313/python.exe scripts/mock_ingest.py</pre><p class="muted">For MSMARCO-XI ingestion:</p><pre class="muted">C:/Python313/python.exe scripts/ingest_dataset.py --limit 1000</pre></div>`], skills: ["Skills", "The capabilities actually implemented in the current application.", `<div class="cards">${tool('Retrieval','Hybrid vector + keyword search','70% vector · 30% keyword')}${tool('Embeddings','FastEmbed','all-MiniLM-L6-v2')}${tool('Speech','Local Whisper / Sarvam / endpoint','STT providers')}${tool('Groundedness','Retrieved-context validation','Output guardrail')}${tool('Guardrails','Input + output validation','Safety checks')}${tool('Telemetry','Latency tracking','P50 · P70 · P90 · P100')}</div>`], settings: ["Settings", "Frontend preferences only. Backend environment settings remain read-only and private.", `<div class="panel"><div class="stat-row"><span>Theme</span><select class="text-input" id="theme"><option value="dark">Dark workspace</option><option value="dim">Dim workspace</option></select></div><div class="stat-row"><span>Density</span><select class="text-input" id="density"><option value="comfortable">Comfortable</option><option value="compact">Compact</option></select></div><div class="stat-row"><span>Chat history</span><button class="secondary" id="clear-history">Clear local history</button></div><p class="muted">API keys and .env values are never displayed or edited here.</p></div>`], chats: ["Chats", "Local browser history for your workspace conversations.", `<div class="chat-list">${state.conversations.length ? state.conversations.map(c => `<button class="chat-item" data-conversation="${c.id}"><span>${escapeText(c.title)}</span><small>${new Date(c.createdAt).toLocaleDateString()}</small></button>`).join('') : '<span class="muted">No saved conversations yet. Start a new chat.</span>'}</div><button class="secondary" id="new-chat" style="margin-top:14px">New Chat</button>`]};
  const [title, subtitle, body] = pages[page] || pages.chat;
  const requirements = page === 'skills' ? `<div class="panel" style="margin-top:14px"><div class="panel-head"><h2>HHG Goa requirement coverage</h2><span class="tag">Implemented in backend</span></div><div class="stat-row"><span>Voice path</span><b>STT → retrieval → answer</b></div><div class="stat-row"><span>Chunking</span><b>Fixed · sentence · semantic · metadata</b></div><div class="stat-row"><span>Latency target</span><b>&lt; 200 ms excluding STT</b></div><div class="stat-row"><span>Analytics</span><b>P50 · P70 · P90 · P100</b></div><div class="stat-row"><span>Harness</span><b>Structured I/O · retry · recovery</b></div><div class="stat-row"><span>Guardrails</span><b>Input safety · off-topic · groundedness</b></div></div>` : '';
  return `<section class="view">${pageHeader(title, subtitle)}${body}${requirements}</section>`;
}
function tool(title, status, detail) { return `<article class="feature-card"><h3>${title}</h3><p>${detail}</p><span class="tag">${status}</span></article>`; } function metricCard(title, value) { return `<article class="feature-card"><p>${title}</p><h3 style="margin-top:8px">${escapeText(value)}</h3></article>`; }
function addTask(event) { event.preventDefault(); const text = $('#task-input').value.trim(); if (!text) return; state.tasks.push({id:crypto.randomUUID(), text, done:false}); store.set('tasks', state.tasks); render(); }
function updateTask(id, action) { const task = state.tasks.find(item => item.id === id); if (action === 'delete') state.tasks = state.tasks.filter(item => item.id !== id); else if (task) task.done = !task.done; store.set('tasks', state.tasks); render(); }
function bindGlobal() { document.addEventListener('click', event => { const button = event.target.closest('[data-conversation]'); if (button) { state.currentId = button.dataset.conversation; navigate('chat'); } }); document.addEventListener('keydown', event => { if (event.key === 'Enter' && !event.shiftKey && event.target.id === 'query') { event.preventDefault(); $('#ask-form')?.requestSubmit(); } }); }
shell(); bindGlobal(); render(); setInterval(() => { if (state.page === 'chat') refreshHealth(); }, 12000);
