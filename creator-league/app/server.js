'use strict';
/* Creator League server: zero dependencies. Node 22.5+ (built-in SQLite). */
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { DatabaseSync } = require('node:sqlite');

const PORT = +process.env.PORT || 3000;
const DATA_DIR = process.env.DATA_DIR || path.join(__dirname, 'data');
fs.mkdirSync(DATA_DIR, { recursive: true });
const db = new DatabaseSync(path.join(DATA_DIR, 'league.db'));
db.exec(`
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL, salt TEXT NOT NULL, hash TEXT NOT NULL, created INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id TEXT NOT NULL, exp INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS leagues(id TEXT PRIMARY KEY, code TEXT UNIQUE NOT NULL, name TEXT NOT NULL, owner_id TEXT NOT NULL, created INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS members(league_id TEXT NOT NULL, user_id TEXT NOT NULL, joined INTEGER NOT NULL, PRIMARY KEY(league_id,user_id));
CREATE TABLE IF NOT EXISTS docs(league_id TEXT NOT NULL, path TEXT NOT NULL, data TEXT NOT NULL, updated INTEGER NOT NULL, PRIMARY KEY(league_id,path));
CREATE TABLE IF NOT EXISTS locks(league_id TEXT NOT NULL, path TEXT NOT NULL, holder TEXT, until INTEGER NOT NULL, PRIMARY KEY(league_id,path));
`);
const q = (sql) => db.prepare(sql);
const rid = (n = 12) => crypto.randomBytes(n).toString('base64url');
const MAX_LEAGUES_PER_USER = 10, MAX_MEMBERS = 24, MAX_DOC = 200 * 1024, MAX_DOCS = 5000;

/* ---------- helpers ---------- */
const send = (res, code, obj, headers = {}) => {
  const body = JSON.stringify(obj);
  res.writeHead(code, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', ...headers });
  res.end(body);
};
const readJson = (req) => new Promise((resolve, reject) => {
  let size = 0; const chunks = [];
  req.on('data', (c) => { size += c.length; if (size > MAX_DOC + 4096) { reject({ code: 413, msg: 'Too large' }); req.destroy(); } else chunks.push(c); });
  req.on('end', () => { try { resolve(chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {}); } catch { reject({ code: 400, msg: 'Bad JSON' }); } });
  req.on('error', () => reject({ code: 400, msg: 'Bad request' }));
});
const cookies = (req) => Object.fromEntries((req.headers.cookie || '').split(';').map((s) => s.trim().split('=')).filter((a) => a[0]).map(([k, ...v]) => [k, decodeURIComponent(v.join('='))]));
const isHttps = (req) => (req.headers['x-forwarded-proto'] || '').split(',')[0] === 'https' || !!req.socket.encrypted;
const sessionCookie = (req, token, maxAge) => `sid=${token}; HttpOnly; SameSite=Lax; Path=/; Max-Age=${maxAge}${isHttps(req) ? '; Secure' : ''}`;
const hashPw = (pw, salt) => crypto.scryptSync(pw, salt, 64).toString('hex');
const userFrom = (req) => {
  const t = cookies(req).sid; if (!t) return null;
  const s = q('SELECT user_id, exp FROM sessions WHERE token=?').get(t);
  if (!s || s.exp < Date.now()) return null;
  return q('SELECT id,email,name FROM users WHERE id=?').get(s.user_id) || null;
};
const cleanName = (s) => String(s || '').replace(/[\u0000-\u001f<>]/g, '').trim().slice(0, 40);

/* crude per-IP limiter for auth endpoints */
const hits = new Map();
const limited = (req, key, max, windowMs) => {
  const ip = (req.headers['x-forwarded-for'] || req.socket.remoteAddress || '').split(',')[0].trim();
  const k = key + ip, now = Date.now(), arr = (hits.get(k) || []).filter((t) => now - t < windowMs);
  arr.push(now); hits.set(k, arr);
  return arr.length > max;
};
setInterval(() => { const now = Date.now(); for (const [k, a] of hits) if (!a.some((t) => now - t < 3600e3)) hits.delete(k); q('DELETE FROM sessions WHERE exp<?').run(now); }, 600e3).unref();

/* ---------- realtime (server-sent events) ---------- */
const streams = new Map(); // league_id -> Set(res)
const broadcast = (lid, msg) => { const set = streams.get(lid); if (!set) return; const line = `data: ${JSON.stringify(msg)}\n\n`; for (const r of set) r.write(line); };

/* ---------- doc store ---------- */
const validPath = (p) => typeof p === 'string' && p.length <= 120 && /^[A-Za-z0-9_-]+(\/[A-Za-z0-9_-]+)*$/.test(p);
const isDocPath = (p) => p.split('/').length % 2 === 0;
const merge = (a, b) => {
  const o = { ...(a || {}) };
  for (const k of Object.keys(b)) {
    if (k === '__proto__' || k === 'constructor') continue;
    o[k] = b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && o[k] && typeof o[k] === 'object' && !Array.isArray(o[k]) ? merge(o[k], b[k]) : b[k];
  }
  return o;
};
const getDoc = (lid, p) => { const r = q('SELECT data FROM docs WHERE league_id=? AND path=?').get(lid, p); return r ? JSON.parse(r.data) : undefined; };
const putDoc = (lid, p, data) => {
  const s = JSON.stringify(data);
  if (s.length > MAX_DOC) throw { code: 413, msg: 'Document too large' };
  const n = q('SELECT COUNT(*) c FROM docs WHERE league_id=?').get(lid).c;
  if (n >= MAX_DOCS && getDoc(lid, p) === undefined) throw { code: 413, msg: 'League is full' };
  q('INSERT INTO docs(league_id,path,data,updated) VALUES(?,?,?,?) ON CONFLICT(league_id,path) DO UPDATE SET data=excluded.data, updated=excluded.updated').run(lid, p, s, Date.now());
};
const listCol = (lid, col) => {
  const depth = col.split('/').length + 1;
  return q('SELECT path,data FROM docs WHERE league_id=? AND path LIKE ? ESCAPE \'\\\' ORDER BY path').all(lid, col.replace(/[\\%_]/g, '\\$&') + '/%')
    .filter((r) => r.path.split('/').length === depth).map((r) => ({ id: r.path.split('/').pop(), data: JSON.parse(r.data) }));
};

/* ---------- permissions inside a league ----------
   The commissioner (league owner) may write anything. Members may only do what the rules of the game allow them to. */
const teamsOf = (lid) => listCol(lid, 'teams').map((d) => ({ id: d.id, ...d.data })).sort((a, b) => a.idx - b.idx);
const ownsTeam = (lid, uid, teamId) => { const t = getDoc(lid, 'teams/' + teamId); return !!(t && t.owner === uid); };
function authorize(lid, me, isOwner, method, p, body) {
  if (isOwner) return null;
  const seg = p.split('/'), col = seg[0], id = seg[1];
  const settings = (getDoc(lid, 'league/cfg') || {}).settings || {};
  const deny = (m) => m || 'You cannot do that.';
  if (p === 'league/cfg' || col === 'creators') return deny('Only the commissioner can change that.');
  if (p === 'league/clock') return null;
  if (col === 'log') return method === 'DELETE' ? deny() : null;
  if (col === 'waivers') return method === 'DELETE' ? deny('Only the commissioner processes waivers.') : null;
  if (col === 'claims') { const mid = id.split('_').pop(); return ownsTeam(lid, me.id, mid) ? null : deny('That is not your team.'); }
  if (col === 'picks') {
    if (method === 'DELETE') return deny('Only the commissioner can undo a pick.');
    if (method !== 'PUT' || !body || body.data == null) return deny();
    const teams = teamsOf(lid), M = teams.length, T = M * (settings.rosterSize || 6);
    const k = listCol(lid, 'picks').length;
    if (!M || k >= T) return deny('The draft is over.');
    const r = Math.floor(k / M), i = k % M, snake = settings.draftType !== 'linear';
    const onClock = teams[r % 2 && snake ? M - 1 - i : i];
    if (body.data.k !== k || body.data.m !== onClock.id) return deny('That is not the pick on the clock.');
    return onClock.owner === me.id ? null : deny('It is not your pick.');
  }
  if (col === 'teams') {
    const t = getDoc(lid, p);
    if (method !== 'PATCH' || !t) return deny('Only the commissioner can do that.');
    const keys = Object.keys(body.data || {});
    if (t.owner === me.id) return keys.includes('owner') && body.data.owner && body.data.owner !== me.id ? deny() : null;
    if (!t.owner && keys.length === 1 && keys[0] === 'owner' && body.data.owner === me.id) {
      return teamsOf(lid).some((x) => x.owner === me.id) ? deny('You already have a team.') : null;
    }
    // roster change as part of a trade the requester is accepting
    if (keys.length === 1 && keys[0] === 'roster') {
      const ok = listCol(lid, 'trades').some((x) => x.data.status === 'pending' && ownsTeam(lid, me.id, x.data.to) && (x.data.from === id || x.data.to === id));
      if (ok) return null;
    }
    return deny('That is not your team.');
  }
  if (col === 'trades') {
    if (method === 'PUT') return body && body.data && ownsTeam(lid, me.id, body.data.from) ? null : deny('That is not your team.');
    if (method === 'PATCH') {
      const t = getDoc(lid, p);
      if (t && (ownsTeam(lid, me.id, t.from) || ownsTeam(lid, me.id, t.to))) return null;
      const ks = Object.keys(body.data || {});
      return t && body.data.status === 'void' && ks.every((k) => k === 'status' || k === 'done') ? null : deny();
    }
    return deny();
  }
  if (col === 'weeks') {
    if (!settings.openViews) return deny('Only the commissioner enters weekly views.');
    const ks = Object.keys((body && body.data) || {});
    return method === 'PATCH' && ks.every((k) => k === 'views' || k === 'totals') ? null : deny('Only the commissioner can do that.');
  }
  return deny();
}

/* ---------- routes ---------- */
const mime = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.ico': 'image/x-icon' };
const PUB = path.join(__dirname, 'public');
const serveStatic = (req, res, pathname) => {
  let f = pathname === '/' ? '/index.html' : pathname;
  if (f === '/league') f = '/league.html';
  const full = path.normalize(path.join(PUB, f));
  if (!full.startsWith(PUB + path.sep) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) { res.writeHead(404); return res.end('Not found'); }
  res.writeHead(200, { 'content-type': mime[path.extname(full)] || 'application/octet-stream', 'cache-control': 'no-cache', 'x-content-type-options': 'nosniff', 'referrer-policy': 'same-origin' });
  fs.createReadStream(full).pipe(res);
};

async function api(req, res, url) {
  const m = req.method, p = url.pathname;
  if (m !== 'GET' && !(req.headers['content-type'] || '').startsWith('application/json') && m !== 'DELETE') return send(res, 415, { error: 'JSON only' });

  if (p === '/api/signup' && m === 'POST') {
    if (limited(req, 'signup', 20, 3600e3)) return send(res, 429, { error: 'Too many attempts. Try again later.' });
    const b = await readJson(req), email = String(b.email || '').trim().toLowerCase(), name = cleanName(b.name), pw = String(b.password || '');
    if (!/^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$/.test(email)) return send(res, 400, { error: 'Enter a valid email.' });
    if (!name) return send(res, 400, { error: 'Enter a display name.' });
    if (b.adult !== true) return send(res, 400, { error: 'You must be 18 or older to sign up.' });
    if (pw.length < 8 || pw.length > 200) return send(res, 400, { error: 'Password must be at least 8 characters.' });
    if (q('SELECT 1 FROM users WHERE email=?').get(email)) return send(res, 409, { error: 'That email already has an account. Log in instead.' });
    const id = rid(9), salt = rid(16);
    q('INSERT INTO users(id,email,name,salt,hash,created) VALUES(?,?,?,?,?,?)').run(id, email, name, salt, hashPw(pw, salt), Date.now());
    const token = rid(32); q('INSERT INTO sessions VALUES(?,?,?)').run(token, id, Date.now() + 30 * 864e5);
    return send(res, 200, { user: { id, email, name } }, { 'set-cookie': sessionCookie(req, token, 30 * 86400) });
  }
  if (p === '/api/login' && m === 'POST') {
    if (limited(req, 'login', 15, 600e3)) return send(res, 429, { error: 'Too many attempts. Wait a few minutes.' });
    const b = await readJson(req), email = String(b.email || '').trim().toLowerCase(), pw = String(b.password || '');
    const u = q('SELECT * FROM users WHERE email=?').get(email);
    const ok = u && crypto.timingSafeEqual(Buffer.from(hashPw(pw, u.salt), 'hex'), Buffer.from(u.hash, 'hex'));
    if (!ok) return send(res, 401, { error: 'Wrong email or password.' });
    const token = rid(32); q('INSERT INTO sessions VALUES(?,?,?)').run(token, u.id, Date.now() + 30 * 864e5);
    return send(res, 200, { user: { id: u.id, email: u.email, name: u.name } }, { 'set-cookie': sessionCookie(req, token, 30 * 86400) });
  }
  if (p === '/api/logout' && m === 'POST') {
    const t = cookies(req).sid; if (t) q('DELETE FROM sessions WHERE token=?').run(t);
    return send(res, 200, { ok: true }, { 'set-cookie': sessionCookie(req, '', 0) });
  }

  const me = userFrom(req);
  if (!me) return send(res, 401, { error: 'Log in first.' });

  if (p === '/api/me' && m === 'GET') return send(res, 200, { user: me });
  if (p === '/api/me' && m === 'PATCH') {
    const b = await readJson(req), name = cleanName(b.name);
    if (!name) return send(res, 400, { error: 'Enter a display name.' });
    q('UPDATE users SET name=? WHERE id=?').run(name, me.id);
    return send(res, 200, { user: { ...me, name } });
  }
  if (p === '/api/leagues' && m === 'GET') {
    const rows = q(`SELECT l.id,l.code,l.name,l.owner_id,(SELECT COUNT(*) FROM members x WHERE x.league_id=l.id) AS members FROM leagues l JOIN members mm ON mm.league_id=l.id WHERE mm.user_id=? ORDER BY mm.joined DESC`).all(me.id);
    return send(res, 200, { leagues: rows.map((r) => ({ id: r.id, name: r.name, members: r.members, isOwner: r.owner_id === me.id, code: r.owner_id === me.id ? r.code : undefined })) });
  }
  if (p === '/api/leagues' && m === 'POST') {
    const b = await readJson(req), name = cleanName(b.name) || 'My League';
    if (q('SELECT COUNT(*) c FROM members WHERE user_id=?').get(me.id).c >= MAX_LEAGUES_PER_USER) return send(res, 400, { error: 'You are in the maximum number of leagues.' });
    if (limited(req, 'mkleague', 20, 3600e3)) return send(res, 429, { error: 'Slow down.' });
    const id = rid(9); let code;
    do { code = crypto.randomBytes(4).toString('hex').toUpperCase().slice(0, 6); } while (q('SELECT 1 FROM leagues WHERE code=?').get(code));
    q('INSERT INTO leagues VALUES(?,?,?,?,?)').run(id, code, name, me.id, Date.now());
    q('INSERT INTO members VALUES(?,?,?)').run(id, me.id, Date.now());
    return send(res, 200, { league: { id, name, code, isOwner: true, members: 1 } });
  }
  if (p === '/api/join' && m === 'POST') {
    if (limited(req, 'join', 30, 600e3)) return send(res, 429, { error: 'Too many tries. Wait a few minutes.' });
    const b = await readJson(req), code = String(b.code || '').trim().toUpperCase();
    const l = q('SELECT * FROM leagues WHERE code=?').get(code);
    if (!l) return send(res, 404, { error: 'No league has that code.' });
    if (!q('SELECT 1 FROM members WHERE league_id=? AND user_id=?').get(l.id, me.id)) {
      if (q('SELECT COUNT(*) c FROM members WHERE league_id=?').get(l.id).c >= MAX_MEMBERS) return send(res, 400, { error: 'That league is full.' });
      if (q('SELECT COUNT(*) c FROM members WHERE user_id=?').get(me.id).c >= MAX_LEAGUES_PER_USER) return send(res, 400, { error: 'You are in the maximum number of leagues.' });
      q('INSERT INTO members VALUES(?,?,?)').run(l.id, me.id, Date.now());
    }
    return send(res, 200, { league: { id: l.id, name: l.name } });
  }

  const lm = p.match(/^\/api\/l\/([A-Za-z0-9_-]+)\/(meta|doc|col|events|profiles|lock|leave|rename)$/);
  if (lm) {
    const lid = lm[1], what = lm[2];
    const l = q('SELECT * FROM leagues WHERE id=?').get(lid);
    if (!l || !q('SELECT 1 FROM members WHERE league_id=? AND user_id=?').get(lid, me.id)) return send(res, 404, { error: 'League not found.' });
    const isOwner = l.owner_id === me.id;

    if (what === 'meta' && m === 'GET') return send(res, 200, { league: { id: l.id, name: l.name, code: isOwner ? l.code : undefined }, me: { id: me.id, name: me.name }, isOwner });
    if (what === 'rename' && m === 'POST' && isOwner) { const b = await readJson(req), n = cleanName(b.name); if (n) q('UPDATE leagues SET name=? WHERE id=?').run(n, lid); return send(res, 200, { ok: true }); }
    if (what === 'leave' && m === 'POST') {
      if (isOwner) return send(res, 400, { error: 'The commissioner cannot leave their own league.' });
      q('DELETE FROM members WHERE league_id=? AND user_id=?').run(lid, me.id); return send(res, 200, { ok: true });
    }
    if (what === 'profiles' && m === 'POST') {
      const b = await readJson(req), ids = Array.isArray(b.ids) ? b.ids.slice(0, 50).map(String) : [];
      const out = {};
      for (const id of ids) { const r = q('SELECT u.name FROM users u JOIN members mm ON mm.user_id=u.id WHERE u.id=? AND mm.league_id=?').get(id, lid); if (r) out[id] = { name: r.name }; }
      return send(res, 200, { profiles: out });
    }
    if (what === 'events' && m === 'GET') {
      res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive', 'x-accel-buffering': 'no' });
      res.write(': hi\n\n');
      if (!streams.has(lid)) streams.set(lid, new Set());
      streams.get(lid).add(res);
      const ping = setInterval(() => res.write(': ping\n\n'), 25000);
      req.on('close', () => { clearInterval(ping); streams.get(lid)?.delete(res); });
      return;
    }
    if (what === 'col' && m === 'GET') {
      const col = url.searchParams.get('path'); if (!validPath(col) || isDocPath(col)) return send(res, 400, { error: 'Bad path' });
      return send(res, 200, { docs: listCol(lid, col) });
    }
    if (what === 'doc') {
      const dp = url.searchParams.get('path'); if (!validPath(dp) || !isDocPath(dp)) return send(res, 400, { error: 'Bad path' });
      if (m === 'GET') { const d = getDoc(lid, dp); return send(res, 200, { exists: d !== undefined, data: d }); }
      let b0 = null; if (m === 'PUT' || m === 'PATCH') b0 = await readJson(req);
      const bad = authorize(lid, me, isOwner, m, dp, b0); if (bad) return send(res, 403, { error: bad });
      if (m === 'PUT') { const b = b0; if (!b || typeof b.data !== 'object' || Array.isArray(b.data)) return send(res, 400, { error: 'Bad data' }); putDoc(lid, dp, b.data); broadcast(lid, { path: dp }); return send(res, 200, { ok: true }); }
      if (m === 'PATCH') { const b = b0; const cur = getDoc(lid, dp); if (cur === undefined) return send(res, 404, { error: 'No such doc' }); if (!b || typeof b.data !== 'object' || Array.isArray(b.data)) return send(res, 400, { error: 'Bad data' }); putDoc(lid, dp, merge(cur, b.data)); broadcast(lid, { path: dp }); return send(res, 200, { ok: true }); }
      if (m === 'DELETE') { q('DELETE FROM docs WHERE league_id=? AND path=?').run(lid, dp); broadcast(lid, { path: dp }); return send(res, 200, { ok: true }); }
    }
    if (what === 'lock' && m === 'POST') {
      const b = await readJson(req), lp = String(b.path || ''); if (!validPath(lp)) return send(res, 400, { error: 'Bad path' });
      const ttl = Math.min(Math.max(+b.ttlMs || 4000, 500), 30000), now = Date.now();
      const r = q('SELECT until FROM locks WHERE league_id=? AND path=?').get(lid, lp);
      if (r && r.until > now) return send(res, 200, { acquired: false });
      q('INSERT INTO locks VALUES(?,?,?,?) ON CONFLICT(league_id,path) DO UPDATE SET holder=excluded.holder, until=excluded.until').run(lid, lp, me.id, now + ttl);
      return send(res, 200, { acquired: true });
    }
  }
  return send(res, 404, { error: 'Not found' });
}

const server = http.createServer(async (req, res) => {
  res.setHeader('x-content-type-options', 'nosniff');
  const url = new URL(req.url, 'http://x');
  try {
    if (url.pathname.startsWith('/api/')) return await api(req, res, url);
    if (req.method !== 'GET' && req.method !== 'HEAD') { res.writeHead(405); return res.end(); }
    return serveStatic(req, res, decodeURIComponent(url.pathname));
  } catch (e) {
    if (e && e.code && e.msg) return send(res, e.code, { error: e.msg });
    console.error(e); if (!res.headersSent) send(res, 500, { error: 'Server error' });
  }
});
if (require.main === module) server.listen(PORT, () => console.log('Creator League listening on :' + PORT));
module.exports = { server };
