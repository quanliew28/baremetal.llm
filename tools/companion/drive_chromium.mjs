// Drives the page in a headless Chromium against a fake phone. Installs nothing:
// it needs node 22 or later and a Chromium that is already here.
//
//   node drive_chromium.mjs /path/to/chrome-headless-shell
//
// getUserMedia is replaced by one that gives a tone and a drawn picture: on the
// Mac this was written on, the real call never returned in headless Chromium,
// with fake devices too. So the browser's question and the choice of device are
// NOT checked by this; the worklet, the policy, what is sent, the states, the
// stopping of tracks and the lamps are.
import { spawn } from 'node:child_process';
import assert from 'node:assert';
import { createServer } from 'node:http';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const chromium = process.argv[2];
if (!chromium) { console.error('usage: node drive_chromium.mjs <chromium>'); process.exit(2); }
const here = dirname(fileURLToPath(import.meta.url));
const wait = ms => new Promise(done => setTimeout(done, ms));

// The fake phone: a chat that answers, and remembers what it was sent.
const phone = { version: 1, lines: [], busy: false, speaking: false, said: 0, talk: 0, pieces: 0, more: false, heard: [], sent: [], got: [], stops: 0, media: [] };
const change = f => { f(); phone.version++; };
// The phone's sound: a second of silence for each sentence made so far.
const PIECE = 24000;
function wav() {
  const n = phone.pieces * PIECE, b = Buffer.alloc(44 + n * 2);
  b.write('RIFF'); b.writeUInt32LE(36 + n * 2, 4); b.write('WAVEfmt ', 8); b.writeUInt32LE(16, 16);
  b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(24000, 24); b.writeUInt32LE(48000, 28);
  b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(n * 2, 40);
  return b;
}
// Two sentences, the second after the first has been playing for a while.
function sayTwo(talk) {
  const made = (ms, pieces, more) => setTimeout(() => {
    if (phone.talk === talk) change(() => { phone.pieces = pieces; phone.more = more; phone.busy = more; });
  }, ms);
  made(300, 1, true);
  made(1800, 2, false);
}
const fake = createServer(async (q, r) => {
  const parts = [];
  for await (const p of q) parts.push(p);
  const body = Buffer.concat(parts), url = new URL(q.url, 'http://x'), path = url.pathname;
  const answer = (data, kind = 'application/json') => {
    const out = Buffer.isBuffer(data) ? data : Buffer.from(JSON.stringify(data));
    r.writeHead(200, { 'Content-Type': kind, 'Content-Length': out.length });
    r.end(out);
  };
  phone.got.push(path);
  if (path === '/api/chat') {
    for (let i = 0; i < 20 && url.searchParams.get('v') === String(phone.version); i++) await wait(100);
    return answer({ v: String(phone.version), from: 0, have: 0, keep: '0', busy: phone.busy, ready: true, sees: true,
      speaking: phone.speaking, said: phone.said, talk: phone.talk, samples: phone.pieces * PIECE, more: phone.more, cut: false, note: '', used: 1, room: 2048, lines: phone.lines });
  }
  if (path === '/api/said') return answer(wav(), 'audio/wav');
  if (path === '/api/sound' || path === '/api/picture') {
    if (url.searchParams.get('at') === '0') phone.media.push({ path, query: url.searchParams, parts: [] });
    phone.media.at(-1).parts.push(body);
  }
  if (path === '/api/stop') change(() => { phone.stops++; phone.talk = phone.pieces = 0; phone.more = phone.busy = false; });
  if (path === '/api/send') {
    change(() => { phone.sent.push(body.toString()); phone.lines.push({ role: 'user', struck: false, text: body.toString() }); phone.busy = true; phone.talk = phone.pieces = 0; phone.more = false; });
    setTimeout(() => change(() => phone.lines.push({ role: 'reply', struck: false, text: 'Answer ' + phone.sent.length })), 300);
    setTimeout(() => change(() => { if (!phone.more) phone.busy = false; }), 600);
  }
  if (path === '/api/speak') {
    const talk = phone.sent.length;
    change(() => { phone.talk = talk; phone.more = phone.busy = true; });
    sayTwo(talk);
  }
  answer({});
});
await new Promise(done => fake.listen(0, '127.0.0.1', done));

const port = 18000 + process.pid % 1000;
const companion = spawn('python3', ['-B', join(here, 'companion.py'), '127.0.0.1:' + fake.address().port, '--port', String(port)],
  { stdio: ['ignore', 'pipe', 'ignore'] });
process.on('exit', () => companion.kill());
await new Promise(done => companion.stdout.once('data', done));
const origin = 'http://127.0.0.1:' + port;

const profile = mkdtempSync(join(tmpdir(), 'companion-'));
const browser = spawn(chromium, ['--headless', '--use-fake-device-for-media-stream', '--remote-debugging-port=0',
  '--user-data-dir=' + profile, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const address = await new Promise(done => {
  let seen = '';
  browser.stderr.on('data', d => { seen += d; const m = seen.match(/ws:\/\/\S+/); if (m) done(m[0]); });
});

const socket = new WebSocket(address);
await new Promise(done => socket.onopen = done);
let next = 0, session;
const waiting = new Map(), complaints = [];
socket.onmessage = e => {
  const m = JSON.parse(e.data);
  if (m.id) return waiting.get(m.id)(m);
  if (m.method === 'Runtime.exceptionThrown') complaints.push(m.params.exceptionDetails.text + ' ' + m.params.exceptionDetails.exception?.description);
  if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error' && !m.params.entry.url?.endsWith('favicon.ico')) complaints.push(m.params.entry.text);
};
function send(method, params = {}, sessionId = session) {
  const id = ++next;
  socket.send(JSON.stringify({ id, method, params, sessionId }));
  return new Promise((done, fail) => waiting.set(id, m => m.error ? fail(new Error(method + ': ' + m.error.message)) : done(m.result)));
}
const run = async expression => {
  const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true, userGesture: true });
  if (r.exceptionDetails) throw new Error(expression + ': ' + r.exceptionDetails.exception.description);
  return r.result.value;
};
async function until(expression, ms = 8000) {
  for (const end = Date.now() + ms; Date.now() < end; await wait(50)) if (await run(expression)) return;
  throw new Error('never: ' + expression + ' | state: ' + await run("$('state').textContent + ' / ' + $('say').textContent"));
}
const centre = id => run(`(() => { const e = document.getElementById('${id}'); e.scrollIntoView({block:'center'});
  const b = e.getBoundingClientRect(); return [b.x + b.width / 2, b.y + b.height / 2]; })()`);
const mouse = async (type, id) => {
  const [x, y] = await centre(id);
  await send('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 });
};
const click = async id => { await mouse('mousePressed', id); await mouse('mouseReleased', id); };
const key = async type => send('Input.dispatchKeyEvent', { type, key: ' ', code: 'Space', windowsVirtualKeyCode: 32 });
const done = name => console.log('ok   ' + name);
// What the tracks really are, seen from outside the page's own code.
const liveNow = kind => run(`window.tracks.filter(t => t.kind === '${kind}' && t.readyState === 'live').length`);
async function lamps(audio, video, when) {
  assert.deepStrictEqual([await liveNow('audio'), await liveNow('video')], [audio, video], 'live tracks ' + when);
  assert.deepStrictEqual(await run("[$('miclamp').classList.contains('live'), $('camlamp').classList.contains('live')]"),
    [!!audio, !!video], 'lamps ' + when);
}

try {
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' }, undefined);
  session = (await send('Target.attachToTarget', { targetId, flatten: true }, undefined)).sessionId;
  for (const domain of ['Page', 'Runtime', 'Log']) await send(domain + '.enable');
  // A tab that is not in front is made to wait for the microphone.
  await send('Page.bringToFront');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `window.tracks = [];
    navigator.mediaDevices.getUserMedia = async want => {
      let stream;
      if (want.audio) {
        const context = new AudioContext(), tone = context.createOscillator(), out = context.createMediaStreamDestination();
        tone.frequency.value = 440;
        const gain = window.gain = context.createGain();
        tone.connect(gain).connect(out);
        tone.start();
        await context.resume();
        stream = out.stream;
      } else {
        const canvas = Object.assign(document.createElement('canvas'), { width: 1920, height: 1280 }), g = canvas.getContext('2d');
        let n = 0;
        const paint = () => { g.fillStyle = n++ % 2 ? '#246' : '#642'; g.fillRect(0, 0, 1920, 1280); };
        paint();
        stream = canvas.captureStream(15);
        setInterval(paint, 60);
      }
      tracks.push(...stream.getTracks());
      return stream;
    };` });
  await send('Page.navigate', { url: origin + '/' });
  await until("document.readyState === 'complete' && $('ask').open");
  await run("$('code').value = '483920'; document.querySelector('#ask button').click()");
  await until("!$('talk').disabled");
  await lamps(0, 0, 'at the start');
  done('the page opens under its policy, and nothing is captured');

  await mouse('mousePressed', 'talk');
  await until("machine.state === 'listening'");
  await lamps(1, 0, 'while talking');
  await wait(1500);
  assert(!phone.got.includes('/api/sound'), 'nothing is sent while talking');
  await mouse('mouseReleased', 'talk');
  await until("machine.state === 'speaking'");
  await lamps(0, 0, 'while the reply is spoken');
  await until("machine.state === 'idle'");
  const first = phone.media[0], sound = Buffer.concat(first.parts);
  assert.strictEqual(sound.length, 2 * Number(first.query.get('n')));
  const seconds = sound.length / 2 / 16000;
  assert(seconds > 1.2 && seconds < 2.0, 'seconds: ' + seconds);
  let loudest = 0;
  for (let i = 0; i < sound.length; i += 2) loudest = Math.max(loudest, Math.abs(sound.readInt16LE(i)));
  assert(loudest > 30000, 'a full-scale tone; loudest ' + loudest);
  let crossings = 0;
  for (let i = 2; i < sound.length; i += 2) if (sound.readInt16LE(i - 2) < 0 && sound.readInt16LE(i) >= 0) crossings++;
  assert(Math.abs(crossings / seconds - 440) < 10, 'the tone at 16 kHz: ' + crossings / seconds + ' Hz');
  assert.deepStrictEqual(phone.sent, ['Answer what is said.']);
  assert.match(await run("$('times').textContent"), /Capture .* Upload .* First word .* First sound/);
  assert.strictEqual(await run('player.context.state'), 'running');
  done('push-to-talk: ' + seconds.toFixed(2) + ' s of 16 kHz sound, reply, speech played, ' + await run("$('times').textContent"));

  await run("$('aloud').checked = false; $('talk').focus()");
  await key('keyDown'); await key('keyUp');
  await until("machine.state === 'listening'");
  await wait(800);
  await key('keyDown'); await key('keyUp');
  await until("machine.state === 'idle' && $('log').textContent.includes('Answer 2')");
  await lamps(0, 0, 'after a turn by keyboard');
  done('keyboard: a tap starts, the next one stops');

  await key('keyDown'); await key('keyUp');
  await until("machine.state === 'listening'");
  const before = phone.got.filter(p => p === '/api/sound').length;
  await click('cancel');
  await until("machine.state === 'idle'");
  await wait(300);
  await lamps(0, 0, 'after Cancel');
  assert.strictEqual(phone.got.filter(p => p === '/api/sound').length, before);
  done('cancel: nothing is sent');

  await click('handsfree');
  await until("machine.state === 'listening'");
  await lamps(1, 0, 'hands-free');
  // Headless has no other window to hide behind, so hiding is told to the page.
  await run("Object.defineProperty(document, 'hidden', { configurable: true, get: () => true }); document.dispatchEvent(new Event('visibilitychange'))");
  await lamps(0, 0, 'on a hidden page');
  assert.deepStrictEqual(await run("[machine.state, machine.handsFree]"), ['idle', false]);
  await run('delete document.hidden');
  done('hands-free opens the microphone; hiding the page stops it');

  const sounds = () => phone.media.filter(m => m.path === '/api/sound').length, had = sounds();
  await run("$('aloud').checked = true");
  await click('handsfree');
  await until("machine.state === 'listening'");
  await wait(700);
  await run('gain.gain.value = 0');
  await until("machine.state === 'speaking'");
  assert.strictEqual(sounds(), had + 1, 'the pause sent it');
  await lamps(0, 0, 'while speaking, hands-free too');
  assert(await run("player.playing.size > 0"));
  await until("machine.state === 'listening'");
  await lamps(1, 0, 'listening again after the reply');
  await click('handsfree');
  await until("machine.state === 'idle'");
  await lamps(0, 0, 'hands-free off');
  done('hands-free: a pause sends, the reply is spoken, then it listens again');

  await mouse('mousePressed', 'talk');
  await until("machine.state === 'listening'");
  await wait(600);
  await mouse('mouseReleased', 'talk');
  await until("machine.state === 'speaking'");
  const stops = phone.stops;
  await mouse('mousePressed', 'talk');
  await until("machine.state === 'listening'");
  assert.strictEqual(await run('player.playing.size'), 0, 'talking stops the playing');
  await lamps(1, 0, 'after talking over the reply');
  await mouse('mouseReleased', 'talk');
  await click('cancel');
  await until("machine.state === 'idle'");
  await lamps(0, 0, 'after that');
  done('talking over a spoken reply stops it and listens (' + (phone.stops - stops) + ' stop sent: the reply was already made)');

  await click('writedown');
  await mouse('mousePressed', 'talk');
  await until("machine.state === 'listening'");
  await wait(600);
  await mouse('mouseReleased', 'talk');
  await until("machine.state === 'speaking'");
  assert.strictEqual(phone.sent.at(-1), 'Write down exactly what is said.');
  assert.strictEqual(await run("$('writedown').getAttribute('aria-pressed')"), 'false');
  await until("machine.state === 'generatingAudio'");
  await until("machine.state === 'speaking'");
  await until("machine.state === 'idle'");
  assert.strictEqual(await run('player.playing.size'), 0);
  done('a task button sends its question; two pieces play, the second when it comes');

  await click('camon');
  await until("!$('capture').disabled");
  await lamps(0, 1, 'with the preview');
  await click('capture');
  await until("!$('stillbox').hidden");
  await lamps(0, 0, 'after capture');
  const size = await run('[still.w, still.h]');
  await click('rotate');
  assert.deepStrictEqual(await run('[still.w, still.h]'), [size[1], size[0]]);
  await run("$('cl').value = 25; $('cl').dispatchEvent(new Event('input'))");
  await click('retake');
  await until("!$('capture').disabled");
  await click('capture');
  await click('rotate');
  await run("$('cl').value = 25; $('cl').dispatchEvent(new Event('input'))");
  assert(!phone.got.includes('/api/picture'), 'no frame before Send');
  await run("document.querySelector('[data-ask]').click()");
  await click('sendpic');
  await until("machine.state === 'idle' && $('log').textContent.includes('Read the text')");
  const picture = phone.media.at(-1), w = Number(picture.query.get('w')), h = Number(picture.query.get('h'));
  assert.strictEqual(Buffer.concat(picture.parts).length, w * h * 3);
  assert(w * h <= 2 * 1024 * 1024);
  assert.strictEqual(w, size[1] - Math.round(size[1] * 0.25));
  assert.strictEqual(phone.sent.at(-1), 'Read the text in this picture.');
  done('camera: ' + size.join(' x ') + ' captured, turned, cropped, sent as ' + w + ' x ' + h + ' RGB');

  await click('camon');
  await until("!$('capture').disabled");
  await run("$('keep').checked = true");
  await click('capture');
  await lamps(0, 1, 'kept on');
  await click('camoff');
  await lamps(0, 0, 'after Stop camera');
  done('the camera stays on only when asked to');

  assert.deepStrictEqual(complaints, []);
  done('no error and no policy violation in the console');
} catch (e) {
  console.error(e);
  process.exitCode = 1;
} finally {
  browser.kill();
  companion.kill();
  fake.close();
  fake.closeAllConnections();
  socket.close();
  await wait(500);
  rmSync(profile, { recursive: true, force: true });
}
// Processes of the browser may still hold its pipe open.
process.exit();
