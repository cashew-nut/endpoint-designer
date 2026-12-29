/* The precedent atlas inside a chat, as an MCP App (spec 2026-01-26). This page runs in the host's sandboxed iframe:
 * it can reach nothing but the host, over postMessage (JSON-RPC). The host passes on the `show_graph` call that opened
 * it; the graph itself is fetched in parts with the app-only tool `graph_data`, because hosts put large tool results
 * in a file instead of handing them to the page. */
(() => {
  const $ = s => document.querySelector(s);
  const INLINE_HEIGHT = 640;
  const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  for (const [family, weight, b64] of /*__FONTS__*/ []) document.fonts.add(new FontFace(family, bytes(b64), { weight }));
  document.body.classList.add('app');
  const boot = document.createElement('div');
  boot.className = 'boot'; boot.setAttribute('role', 'status');
  document.body.append(boot);
  function say(title, text = '', progress = null) {
    boot.hidden = false; boot.replaceChildren();
    const b = document.createElement('b'); b.textContent = title; boot.append(b);
    if (text) { const p = document.createElement('p'); p.textContent = text; boot.append(p); }
    if (progress) { const el = document.createElement('progress'); el.max = progress[1]; el.value = progress[0]; boot.append(el); }
  }

  /* ---- JSON-RPC with the host */
  let nextId = 1;
  const waiting = new Map();
  const post = msg => window.parent.postMessage({ jsonrpc: '2.0', ...msg }, '*');
  const notify = (method, params = {}) => post({ method, params });
  function request(method, params, seconds = 60) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { waiting.delete(id); reject(new Error(`${method}: no answer after ${seconds} s`)); }, seconds * 1000);
      waiting.set(id, { resolve, reject, timer });
      post({ id, method, params });
    });
  }
  let toolInput = {}, resolveResult;
  const toolResult = new Promise(r => { resolveResult = r; });
  const on = {
    'ui/notifications/tool-input': p => { toolInput = p.arguments || {}; },
    'ui/notifications/tool-result': p => resolveResult(p),
    'ui/notifications/tool-cancelled': p => resolveResult({ isError: true, content: [{ type: 'text', text: p.reason || 'The call was cancelled.' }] }),
    'ui/notifications/host-context-changed': p => { Object.assign(ctx, p); fromHost(); },
  };
  window.addEventListener('message', ev => {
    const m = ev.data;
    if (ev.source !== window.parent || !m || m.jsonrpc !== '2.0') return;
    if (m.method && m.id !== undefined) {
      if (m.method === 'ping' || m.method === 'ui/resource-teardown') post({ id: m.id, result: {} });
      else post({ id: m.id, error: { code: -32601, message: `Method not found: ${m.method}` } });
    } else if (m.method) on[m.method]?.(m.params || {});
    else if (waiting.has(m.id)) {
      const w = waiting.get(m.id); waiting.delete(m.id); clearTimeout(w.timer);
      m.error ? w.reject(new Error(m.error.message || 'The host refused.')) : w.resolve(m.result);
    }
  });

  /* ---- what the host says about itself */
  let ctx = {}, can = {}, atlas = null;
  const theme = () => ctx.theme || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
  const inline = () => (ctx.displayMode || 'inline') === 'inline';
  let shown = null;
  function fromHost() {
    if (atlas) { if (theme() !== shown) atlas.setTheme(theme()); atlas.wheelZoom(!inline()); }
    else document.documentElement.dataset.theme = theme();
    shown = theme();
    const safe = ctx.safeAreaInsets || {}, root = document.documentElement.style;
    for (const side of ['top', 'right', 'bottom', 'left']) root.setProperty(`--safe-${side[0]}`, `${Number(safe[side]) || 0}px`);
    $('#expand').hidden = !(inline() && (ctx.availableDisplayModes || []).includes('fullscreen'));
    $('#picture').hidden = !can.downloadFile;
    // In the conversation the page sets its own height; in a panel it fills what it is given.
    const box = ctx.containerDimensions || {};
    if (inline() && box.height === undefined) notify('ui/notifications/size-changed', { height: Math.min(INLINE_HEIGHT, box.maxHeight || INLINE_HEIGHT) });
  }

  /* ---- the graph */
  const textOf = r => (r?.content || []).filter(c => c.type === 'text').map(c => c.text).join('\n');
  async function part(args, i) {
    const r = await request('tools/call', { name: 'graph_data', arguments: { ...args, part: i } }, 120);
    if (r.isError) throw new Error(textOf(r));
    return JSON.parse(textOf(r));
  }
  async function fetchGraph(args, again = true) {
    const first = await part(args, 0), got = [first.data];
    for (let i = 1; i < first.parts; i++) {
      say('Loading the graph', '', [i, first.parts]);
      const p = await part(args, i);
      if (p.version !== first.version) {  // the database was rebuilt in between
        if (again) return fetchGraph(args, false);
        throw new Error('The database is being rebuilt. Ask for the graph again when the build is done.');
      }
      got.push(p.data);
    }
    return new Response(new Blob([bytes(got.join(''))]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
  }

  /* ---- what the page tells the host */
  let ready = false, timer, last = '';
  function tellClaude() {  // context for Claude's next answer; it does not start one
    if (!ready || !can.updateModelContext) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      const sel = atlas.describeSelection();
      const text = `The user is looking at the precedent atlas (${atlas.title()}, ${atlas.view()} view) and has ${sel ? `selected ${sel}` : 'nothing selected'}.`;
      if (text === last) return;
      last = text;
      request('ui/update-model-context', { content: [{ type: 'text', text }] }).catch(() => {});
    }, 300);
  }
  document.addEventListener('click', ev => {
    const a = ev.target.closest?.('a[href^="http"]');
    if (!a) return;
    ev.preventDefault();
    request('ui/open-link', { url: a.href }).catch(() => atlas?.toast('The link was not opened'));
  });
  $('#expand').onclick = async () => {
    try { const r = await request('ui/request-display-mode', { mode: 'fullscreen' }); if (r?.mode) { ctx.displayMode = r.mode; fromHost(); } } catch {}
  };
  let saving = false;
  $('#picture').onclick = async () => {
    if (saving || !atlas) return;
    saving = true;
    try {
      const uri = await atlas.picture();
      if (!uri) { atlas.toast('Switch to Network or Strata to save a picture'); return; }
      const name = atlas.title().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 60) || 'graph';
      const r = await request('ui/download-file', { contents: [{ type: 'resource', resource: {
        uri: `file:///precedent-${name}.png`, mimeType: 'image/png', blob: uri.split(',')[1] } }] }, 600);
      atlas.toast(r?.isError ? 'The picture was not saved' : 'Picture saved');
    } catch { atlas.toast('The picture was not saved'); }
    finally { saving = false; }
  };

  (async () => {
    say('Loading the graph');
    try {
      const init = await request('ui/initialize', { protocolVersion: '2026-01-26',
        appInfo: { name: 'precedent-atlas', version: '1.0.0' },
        appCapabilities: { availableDisplayModes: ['inline', 'fullscreen'] } });
      ctx = init.hostContext || {}; can = init.hostCapabilities || {};
      notify('ui/notifications/initialized');
      fromHost();
      const result = await toolResult;
      if (result.isError) { say('No graph to show', textOf(result).replace(/^Error executing tool \w+: /, '')); return; }
      // The call's own arguments will do if the host left the structured part out.
      const want = result.structuredContent?.graph || toolInput;
      const args = Object.fromEntries(['focus', 'indication'].filter(k => want[k] != null).map(k => [k, want[k]]));
      const data = await fetchGraph(args);
      data.secondary = !!want.secondary;
      say('Drawing the graph');
      await new Promise(r => setTimeout(r, 30));  // let that paint: the layout holds the thread
      atlas = startAtlas(data, { theme: theme(), view: want.view, select: result.structuredContent?.graph?.select,
        onChange: tellClaude, onReady: () => { boot.hidden = true; ready = true; } });
      fromHost();
    } catch (e) { say('The graph could not be loaded', e.message); }
  })();
})();
