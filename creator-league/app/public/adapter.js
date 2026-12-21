/* Gives league.html the same `claude.use('db'|'user')` surface the Claude artifact runtime provided,
   backed by this server. Everything is scoped to the league in ?l=ID. */
(() => {
  const lid = new URLSearchParams(location.search).get('l');
  if (!lid) { location.replace('/'); return; }
  const base = '/api/l/' + encodeURIComponent(lid);
  const api = async (url, method = 'GET', body) => {
    const r = await fetch(url, { method, credentials: 'same-origin', headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    if (r.status === 401) { location.href = '/?next=' + encodeURIComponent(location.pathname + location.search); throw { code: 'auth', message: 'Log in first' }; }
    if (!r.ok) throw { code: 'http', message: j.error || 'Error ' + r.status };
    return j;
  };
  let metaP = null; const meta = () => (metaP ||= api(base + '/meta'));
  const clone = (x) => (x === undefined ? undefined : JSON.parse(JSON.stringify(x)));
  const md = { fromCache: false, hasPendingWrites: false };
  const snapDoc = (id, exists, data) => ({ id, exists, data: () => clone(data), metadata: md });
  const q = (p) => encodeURIComponent(p);

  const listeners = new Set();
  const matches = (l, path) => l.col ? path.startsWith(l.path + '/') && path.split('/').length === l.path.split('/').length + 1 : path === l.path;
  const run = async (l) => { try { l.fn(await l.load()); } catch (_) { /* keep last view */ } };
  const pending = new Map();
  const schedule = (l) => { if (pending.has(l)) return; pending.set(l, setTimeout(() => { pending.delete(l); run(l); }, 40)); };

  let es = null;
  const connect = () => {
    if (es) return;
    es = new EventSource(base + '/events');
    es.onmessage = (e) => { let m; try { m = JSON.parse(e.data); } catch { return; } listeners.forEach((l) => { if (matches(l, m.path)) schedule(l); }); };
    es.onopen = () => listeners.forEach(schedule);
  };

  const docRef = (path) => {
    const id = path.split('/').pop();
    const load = async () => { const j = await api(base + '/doc?path=' + q(path)); return snapDoc(id, j.exists, j.data); };
    return {
      id, path,
      get: load,
      set: async (d) => { await api(base + '/doc?path=' + q(path), 'PUT', { data: d }); },
      update: async (d) => { await api(base + '/doc?path=' + q(path), 'PATCH', { data: d }); },
      delete: async () => { await api(base + '/doc?path=' + q(path), 'DELETE'); },
      acquire: async (o = {}) => api(base + '/lock', 'POST', { path, ttlMs: Math.min(o.ttlMs || 1500, 1500) }),
      onSnapshot: (fn) => { const l = { path, col: false, fn, load }; listeners.add(l); connect(); run(l); return () => listeners.delete(l); },
    };
  };
  const colRef = (path) => {
    const load = async () => {
      const j = await api(base + '/col?path=' + q(path));
      const docs = j.docs.map((d) => snapDoc(d.id, true, d.data));
      return { docs, size: docs.length, empty: !docs.length, metadata: md };
    };
    return {
      path, doc: (id) => docRef(path + '/' + id), get: load,
      onSnapshot: (fn) => { const l = { path, col: true, fn, load }; listeners.add(l); connect(); run(l); return () => listeners.delete(l); },
    };
  };
  const db = { doc: docRef, collection: colRef };
  const user = {
    id: async () => (await meta()).me.id,
    isOwner: async () => (await meta()).isOwner,
    canEdit: async () => (await meta()).isOwner,
    can: async () => true,
    profiles: async (ids) => (await api(base + '/profiles', 'POST', { ids })).profiles,
  };
  const ready = (async () => {
    const m = await meta();
    window.__LEAGUE = { id: lid, name: m.league.name, code: m.league.code, isOwner: m.isOwner };
    try { window.__POOL = await (await fetch('/pool.json')).json(); } catch { window.__POOL = []; }
    document.title = m.league.name + ' · Creator League';
  })();
  window.claude = { use: async (n) => { if (n !== 'db' && n !== 'user') return null; try { await ready; } catch { return null; } return n === 'db' ? db : user; } };
})();
