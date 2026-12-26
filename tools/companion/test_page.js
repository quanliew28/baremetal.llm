// The page's pure functions. Run by test_companion.py: node test_page.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const page = fs.readFileSync(path.join(__dirname, 'page.html'), 'utf8');
const block = name => page.match(new RegExp('<script id="' + name + '"[^>]*>([\\s\\S]*?)</script>'))[1];
// The app and worklet blocks are only checked for their syntax.
new vm.Script(block('app'));
new vm.Script(block('worklet'));
const names = 'resample, wavSamples, schedule, pcm16, level, newVad, hear, newMachine, step, tick, LIMITS, fit, turn, cropRect, crop, rgb';
const p = vm.runInThisContext('(() => {' + block('pure') + '\nreturn {' + names + '}; })()');

let count = 0;
function test(name, work) {
  try { work(); count++; }
  catch (e) { console.error('FAILED: ' + name); throw e; }
}

const tone = (hz, from, seconds) => Float32Array.from({ length: Math.round(from * seconds) }, (_, i) => 0.5 * Math.sin(2 * Math.PI * hz * i / from));

// The strength of one frequency, away from the ends.
function strength(samples, hz, rate) {
  const part = samples.subarray(800, samples.length - 800);
  let re = 0, im = 0;
  for (let i = 0; i < part.length; i++) {
    re += part[i] * Math.cos(2 * Math.PI * hz * i / rate);
    im += part[i] * Math.sin(2 * Math.PI * hz * i / rate);
  }
  return 2 * Math.hypot(re, im) / part.length;
}
const db = (got, of) => 20 * Math.log10(got / of);

for (const from of [48000, 44100, 96000, 22050]) {
  test('tones pass from ' + from, () => {
    for (const hz of [100, 1000, 3000, 6500]) {
      const out = p.resample(tone(hz, from, 1), from);
      assert.strictEqual(out.length, 16000);
      assert(Math.abs(db(strength(out, hz, 16000), 0.5)) < 0.2, from + ' ' + hz + ': ' + db(strength(out, hz, 16000), 0.5));
    }
  });
  test('tones above 8 kHz are stopped from ' + from, () => {
    for (const hz of [8500, 9000, 10000, 10900]) {
      const out = p.resample(tone(hz, from, 1), from);
      const left = db(p.level(out.subarray(800, out.length - 800)) * Math.SQRT2, 0.5);
      assert(left < -60, from + ' ' + hz + ': ' + left);
    }
  });
}
for (const from of [8000, 16000]) {
  test('a tone from ' + from, () => {
    const out = p.resample(tone(1000, from, 1), from);
    assert.strictEqual(out.length, 16000);
    assert(Math.abs(db(strength(out, 1000, 16000), 0.5)) < 0.2);
  });
}
test('nothing and very little', () => {
  assert.strictEqual(p.resample(new Float32Array(0), 48000).length, 0);
  assert.strictEqual(p.resample(new Float32Array(5), 48000).length, 1);
});
test('samples are clamped to 16 bits', () => {
  assert.deepStrictEqual(Array.from(p.pcm16(Float32Array.of(0, 0.5, 1, -1, 2, -2))), [0, 16384, 32767, -32768, 32767, -32768]);
});

test('speech is found and its end', () => {
  let v = p.newVad(), events = [];
  const feed = (rms, blocks) => { for (let i = 0; i < blocks; i++) { const r = p.hear(v, rms, 20); v = r.vad; if (r.event) events.push(r.event); } };
  feed(0.004, 50);
  feed(0.2, 3);
  assert.deepStrictEqual(events, []);
  feed(0.2, 3);
  assert.deepStrictEqual(events, ['start']);
  feed(0.004, 39);
  assert.deepStrictEqual(events, ['start']);
  feed(0.004, 1);
  assert.deepStrictEqual(events, ['start', 'end']);
});
test('silence alone ends after 30 s', () => {
  let v = p.newVad(), n = 0, event = null;
  while (!event) { ({ vad: v, event } = p.hear(v, 0.003, 20)); n++; }
  assert.strictEqual(event, 'silence');
  assert.strictEqual(n, 1500);
});

const states = Object.keys(p.LIMITS);
const events = ['talkPressed', 'talkReleased', 'handsFreeOn', 'handsFreeOff', 'permissionGranted', 'permissionDenied',
  'speechStart', 'speechEnd', 'tooLong', 'stopAndSend', 'silence', 'send', 'submitted', 'transcribed', 'noSpeech',
  'textStarted', 'speechQueued', 'playbackStarted', 'playbackGap', 'playbackDone', 'playbackFailed', 'replyDone', 'progress', 'cancel',
  'cancelDone', 'failed', 'reset', 'micLost'];
const run = (list, m = p.newMachine()) => list.reduce((m, e) => p.step(m, e, 0), m);

test('a turn with push-to-talk', () => {
  const seen = [];
  let m = p.newMachine();
  for (const e of ['talkPressed', 'permissionGranted', 'talkReleased', 'submitted', 'transcribed', 'textStarted',
    'speechQueued', 'playbackStarted', 'playbackDone']) { m = p.step(m, e, 0); seen.push(m.state); }
  assert.deepStrictEqual(seen, ['requestingPermission', 'listening', 'endpointDetected', 'transcribing', 'thinking',
    'generatingText', 'generatingAudio', 'speaking', 'idle']);
});
test('hands-free listens again, and opens the microphone anew', () => {
  const m = run(['handsFreeOn', 'permissionGranted', 'speechStart', 'speechEnd', 'submitted', 'transcribed', 'replyDone']);
  assert.strictEqual(m.state, 'requestingPermission');
  assert.strictEqual(m.turn, 2);
  assert(m.handsFree);
});
test('released before the microphone opened', () => {
  assert.strictEqual(run(['talkPressed', 'talkReleased', 'permissionGranted']).state, 'idle');
});
test('talking over a reply', () => {
  const speaking = run(['talkPressed', 'permissionGranted', 'talkReleased', 'submitted', 'transcribed',
    'speechQueued', 'playbackStarted']);
  const m = p.step(speaking, 'talkPressed', 0);
  assert.strictEqual(m.state, 'interrupted');
  assert.strictEqual(p.step(m, 'cancelDone', 0).state, 'requestingPermission');
  assert.strictEqual(run(['talkReleased', 'cancelDone'], m).state, 'idle');
});

// Every state that the events lead to, from a new machine.
const reached = new Map([['idle|false|false', p.newMachine()]]);
for (const m of reached.values())
  for (const e of events) {
    const n = p.step(m, e, 0), key = [n.state, n.handsFree, n.held].join('|');
    if (!reached.has(key)) reached.set(key, n);
  }

test('all states but recovering are reached by events', () => {
  const got = new Set([...reached.values()].map(m => m.state));
  assert.deepStrictEqual(states.filter(s => !got.has(s)), ['recovering']);
});
test('every state comes back to idle by time alone', () => {
  for (const s of states) {
    let m = { ...p.newMachine(), state: s, handsFree: true }, now = 0;
    for (let i = 0; i < 5 && m.state !== 'idle'; i++) m = p.tick(m, now += 200000);
    assert.strictEqual(m.state, 'idle', s);
  }
});
test('and by Cancel at once, but for a stop that is on its way', () => {
  for (const m of reached.values()) {
    let n = p.step(m, 'cancel', 0);
    if (n.state === 'cancelling') n = p.step(n, 'cancel', 0);
    assert.strictEqual(n.state, 'idle', m.state);
  }
});
test('hands-free is off in idle and after an error', () => {
  for (const m of reached.values())
    for (const e of events) {
      const n = p.step(m, e, 0);
      if (n.state === 'error' || (n.state === 'idle' && m.state !== 'idle')) assert(!n.handsFree, m.state + ' ' + e);
    }
});

test('a picture is never larger than 2 M pixels', () => {
  for (const [w, h] of [[1920, 1080], [4032, 3024], [1, 5000000], [5000000, 1], [1448, 1448]]) {
    const s = p.fit(w, h);
    assert(s.w * s.h <= 2 * 1024 * 1024 && s.w >= 1 && s.h >= 1, w + 'x' + h);
  }
  assert.deepStrictEqual(p.fit(640, 480), { w: 640, h: 480 });
});
// Pixels numbered in their red byte.
const picture = n => Uint8ClampedArray.from({ length: n * 4 }, (_, i) => i % 4 ? 255 : i / 4);
const reds = d => Array.from(d.filter((_, i) => i % 4 === 0));
test('a quarter turn, and four of them', () => {
  const t = p.turn(picture(6), 3, 2);
  assert.deepStrictEqual([t.w, t.h, reds(t.data)], [2, 3, [3, 0, 4, 1, 5, 2]]);
  let a = { data: picture(6), w: 3, h: 2 };
  for (let i = 0; i < 4; i++) a = p.turn(a.data, a.w, a.h);
  assert.deepStrictEqual(a, { data: picture(6), w: 3, h: 2 });
});
test('cropping', () => {
  assert.deepStrictEqual(p.cropRect(100, 50, 10, 20, 30, 40), { x: 10, y: 10, w: 60, h: 20 });
  assert.deepStrictEqual(p.cropRect(10, 10, 99, 99, 99, 99), { x: 9, y: 9, w: 1, h: 1 });
  assert.deepStrictEqual(p.cropRect(10, 10, 'x', -5, '', 500), { x: 0, y: 0, w: 10, h: 1 });
  const c = p.crop(picture(12), 4, { x: 1, y: 1, w: 2, h: 2 });
  assert.deepStrictEqual(reds(c.data), [5, 6, 9, 10]);
});
test('RGBA becomes RGB', () => {
  assert.deepStrictEqual(Array.from(p.rgb(Uint8ClampedArray.of(1, 2, 3, 4, 5, 6, 7, 8))), [1, 2, 3, 5, 6, 7]);
});

test('the sound that grows is read from where it was left', () => {
  const bytes = new ArrayBuffer(44 + 8), view = new DataView(bytes);
  [16384, -16384, 32767, -32768].forEach((v, i) => view.setInt16(44 + 2 * i, v, true));
  assert.deepStrictEqual(Array.from(p.wavSamples(bytes, 0)), [0.5, -0.5, 32767 / 32768, -1]);
  assert.deepStrictEqual(Array.from(p.wavSamples(bytes, 3)), [-1]);
  assert.strictEqual(p.wavSamples(bytes, 9).length, 0);
});
test('pieces follow each other, and a late one leaves a pause', () => {
  const first = p.schedule(0, 5, 2);
  assert.deepStrictEqual(first, { at: 5, end: 7, gap: 0 });
  assert.deepStrictEqual(p.schedule(first.end, 6, 1), { at: 7, end: 8, gap: 0 });
  assert.deepStrictEqual(p.schedule(first.end, 7.5, 1), { at: 7.5, end: 8.5, gap: 0.5 });
});
test('a reply spoken in pieces waits for the next one', () => {
  let m = run(['talkPressed', 'permissionGranted', 'talkReleased', 'submitted', 'transcribed', 'speechQueued', 'playbackStarted']);
  m = p.step(m, 'playbackGap', 0);
  assert.strictEqual(m.state, 'generatingAudio');
  assert.strictEqual(run(['playbackStarted', 'playbackDone'], m).state, 'idle');
});

console.log(count + ' page tests passed');
