const { chromium } = require('playwright');
const { spawn } = require('node:child_process');
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
(async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cl-'));
  const srv = spawn('node', ['--no-warnings', path.join(__dirname, 'server.js')], { env: { ...process.env, PORT: '3111', DATA_DIR: dir }, stdio: 'inherit' });
  await new Promise(r => setTimeout(r, 800));
  const B = 'http://localhost:3111', errs = [];
  const b = await chromium.launch();
  const mk = async () => { const c = await b.newContext({ viewport: { width: 430, height: 950 } }); const p = await c.newPage(); p.on('pageerror', e => errs.push(e.message)); return p; };
  const ok = (c, m) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) process.exitCode = 1; };
  try {
    const A = await mk();
    await A.goto(B);
    await A.fill('#name', 'Ari'); await A.fill('#email', 'ari@example.com'); await A.fill('#pw', 'password123');
    await A.click('#go'); await A.waitForTimeout(300);
    ok((await A.locator('#err').innerText()).includes('18'), 'signup blocked without 18+ box');
    await A.check('#adult'); await A.click('#go'); await A.waitForSelector('#mk');
    await A.fill('#lname', 'Test League'); await A.click('#mk'); await A.waitForURL(/league\?l=/);
    await A.waitForSelector('[data-act=setup-blank]');
    ok(true, 'league created, commissioner sees setup');
    await A.fill('#su-teams', 'Ari FC\nBen FC\nCy FC\nDee FC'); await A.fill('#su-roster', '3'); await A.fill('#su-start', '3');
    await A.click('[data-act=setup-blank]'); await A.waitForSelector('[data-tab=league]:visible');
    await A.evaluate(() => { location.hash = '#settings'; }); await A.waitForSelector('.lmhub');
    await A.click('[data-id=invite]'); const code = (await A.locator('b[style*="letter-spacing"]').first().innerText()).trim();
    ok(/^[0-9A-F]{6}$/.test(code), 'invite code shown: ' + code);
    await A.click('[data-act=lmback]'); await A.click('[data-id=managers]'); await A.click('[data-act=claim] >> nth=0'); await A.waitForTimeout(500);

    const F = await mk();
    await F.goto(B + '/?join=' + code);
    await F.fill('#name', 'Ben'); await F.fill('#email', 'ben@example.com'); await F.fill('#pw', 'password123'); await F.check('#adult');
    await F.click('#go'); await F.waitForURL(/league\?l=/); await F.waitForSelector('[data-tab=league]:visible');
    ok(true, 'friend joined by invite link');
    await F.evaluate(() => { location.hash = '#settings'; }); await F.waitForSelector('.lmhub');
    ok((await F.locator('.lmcard').count()) === 9, 'friend sees LM hub');
    await F.click('[data-id=managers]'); await F.waitForSelector('[data-act=claim]');
    await F.waitForTimeout(4200); await F.click('[data-act=claim] >> nth=0'); await F.waitForTimeout(800);
    await F.fill('input[data-mname]:not([disabled])', 'Ben Boys'); await F.press('input[data-mname]:not([disabled])', 'Tab'); await F.waitForTimeout(600);
    await A.waitForTimeout(800);
    const seenByA = await A.locator('input[data-mname]').evaluateAll(els => els.map(e => e.value));
    ok(seenByA.includes('Ben Boys'), 'realtime: commissioner sees friend renamed team ' + JSON.stringify(seenByA));
    const names = await A.locator('#view table td.l').allInnerTexts();
    ok(names.some(n => n.includes('Ben')), 'owner display name shown: ' + JSON.stringify(names));
    // friend cannot change league settings (owner-only doc)
    const res = await F.evaluate(async () => { const id = new URLSearchParams(location.search).get('l'); const r = await fetch('/api/l/' + id + '/doc?path=league/cfg', { method: 'PATCH', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ data: { settings: { starters: 1 } } }) }); return r.status; });
    ok(res === 403, 'friend blocked from league/cfg (403)');
    // outsider cannot read league
    const O = await mk(); await O.goto(B);
    await O.fill('#name', 'Eve'); await O.fill('#email', 'eve@example.com'); await O.fill('#pw', 'password123'); await O.check('#adult'); await O.click('#go'); await O.waitForSelector('#mk');
    const lid = new URL(A.url()).searchParams.get('l');
    const r2 = await O.evaluate(async (id) => (await fetch('/api/l/' + id + '/col?path=teams')).status, lid);
    ok(r2 === 404, 'non-member cannot read league (404)');
    // draft order is enforced by the server
    const rawPick = (page, k, m) => page.evaluate(async ([k, m]) => { const id = new URLSearchParams(location.search).get('l'); const r = await fetch('/api/l/' + id + '/doc?path=picks/p' + String(k).padStart(3, '0'), { method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ data: { k, m, c: 'c0' + (k + 1) } }) }); return r.status; }, [k, m]);
    const idsByIdx = await A.evaluate(async () => { const id = new URLSearchParams(location.search).get('l'); const r = await (await fetch('/api/l/' + id + '/col?path=teams')).json(); return r.docs.sort((a, b) => a.data.idx - b.data.idx).map(d => d.id); });
    ok((await rawPick(F, 0, idsByIdx[0])) === 403, 'friend cannot pick while it is the commissioner\'s turn (403)');
    ok((await rawPick(F, 1, idsByIdx[1])) === 403, 'friend cannot skip ahead (403)');
    // draft works across two users
    await A.evaluate(() => { location.hash = '#draft'; }); await A.waitForSelector('[data-act=draftpick]');
    await A.click('[data-act=draftpick] >> nth=0'); await A.waitForTimeout(700);
    await F.evaluate(() => { location.hash = '#draft'; }); await F.waitForTimeout(500);
    ok((await F.locator('.cell.f').count()) >= 1, 'draft pick synced to friend');
    await F.waitForTimeout(1800); await F.waitForSelector('[data-act=draftpick]:not([disabled])'); await F.click('[data-act=draftpick]:not([disabled]) >> nth=0'); await F.waitForTimeout(800);
    ok((await F.locator('.cell.f').count()) >= 2, 'friend can pick on his own turn');
    ok((await rawPick(F, 2, idsByIdx[2])) === 403, 'friend cannot pick for an unclaimed team on the clock (403)');
    ok((await F.locator('[data-act=draftpick]:not([disabled])').count()) === 0, 'friend\'s Draft buttons are off when it is not his turn');
    ok(errs.length === 0, 'no page errors ' + JSON.stringify(errs));
  } catch (e) { console.error('TEST ERROR', e.message); process.exitCode = 1; }
  await b.close(); srv.kill();
})();
