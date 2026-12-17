// A tiny fake DOM that runs teleop/portal/static/control_panel.js under node, for
// test_control_panel_page.py: no browser runs in CI. It drives the panel through the same
// window.KrabbyTeleopControl hooks teleop_session.js provides. Exits non-zero on a failed check.
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const html = fs.readFileSync(process.argv[2], 'utf8');
const source = fs.readFileSync(process.argv[3], 'utf8');

class El {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.attrs = {};
    this.listeners = {};
    this.textContentValue = '';
    this.hidden = false;
    this.disabled = false;
    this.value = '';
    this.className = '';
  }
  get textContent() {
    return this.children.length ? this.children.map((c) => c.textContent).join('') : this.textContentValue;
  }
  set textContent(v) {
    this.children = [];
    this.textContentValue = String(v);
  }
  get firstChild() { return this.children[0] || null; }
  appendChild(c) { this.children.push(c); return c; }
  removeChild(c) { this.children.splice(this.children.indexOf(c), 1); return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(type, fn, capture) { (this.listeners[type] = this.listeners[type] || []).push({ fn, capture: !!capture }); }
  click() { (this.listeners.click || []).forEach((l) => l.fn({})); }
}

// Every id the panel looks up must be in the page, and the page's ids in the panel must resolve.
const elements = {};
for (const m of html.matchAll(/id="([^"]+)"/g)) elements[m[1]] = new El('x');
elements.holdIdDefault = null;
elements.ctlHoldS.value = '5';

const docListeners = {};
const intervals = [];
let nowMs = 1000;
const document = {
  hidden: false,
  getElementById: (id) => elements[id] || null,
  createElement: (tag) => new El(tag),
  addEventListener(type, fn, capture) { (docListeners[type] = docListeners[type] || []).push({ fn, capture: !!capture }); },
};
const sent = [];
let open = false;
const callbacks = { message: [], open: [], close: [] };
const hooks = {
  sendCmd(msg) { if (!open) return false; sent.push(JSON.parse(JSON.stringify(msg))); return true; },
  isOpen: () => open,
  onMessage: (fn) => callbacks.message.push(fn),
  onOpen: (fn) => callbacks.open.push(fn),
  onClose: (fn) => callbacks.close.push(fn),
};
const window = { KrabbyTeleopControl: hooks };
const context = vm.createContext({
  window, document, console, Date, JSON, Math, isFinite, parseFloat, Object, String, Number, RegExp, Array,
  performance: { now: () => nowMs },
  setInterval: (fn, ms) => { intervals.push(fn); return intervals.length; },
});
vm.runInContext(source, context, { filename: 'control_panel.js' });

let checks = 0;
const ok = (cond, what) => { checks += 1; assert.ok(cond, what); };
const tick = (ms) => { nowMs += ms; intervals.forEach((f) => f()); };
const fire = (list, arg) => list.forEach((f) => f(arg));
const text = (id) => elements[id].textContent;
const keydown = (key) => (docListeners.keydown || []).forEach((l) => l.fn({ key, keyCode: key === 'Escape' ? 27 : 0, repeat: false }));

function board(leg, over) {
  const joint = (n) => ({ joint_id: n, name: 'ABC'[n - 1], position: 1.5, hall: 533, duty: 0, current_ma: 120, fault: false, driver_fault: false, pot_stuck: false, calibrating: false, active: true, lower: false, upper: false, inhibited: false, board_cal_bit: false, homed_this_boot: 'unknown', age_s: 0.02, status_age_s: 0.03 });
  return Object.assign({ leg_id: leg, present: true, bus: 'can0', stale: false, telemetry_age_s: 0.02, status_age_s: 0.03, rebooted: false, reboots: 0, last_reboot_age_s: null, node_flags: { READY: true, NO_CONFIG: false, CMD_TIMEOUT: false, FAULT_LATCHED: false, SENSOR_ERROR: false, NODE_INVALID: false }, joints: [joint(1), joint(2), joint(3)] }, over || {});
}
function state(over) {
  return Object.assign({
    type: 'state', v: 1, you: 'page:3', freshness_dropped: 0, log: { state: 'up' },
    owners: [{ owner: 'page:3', kind: 'page', info: {}, worst_gap_s: 0.04 }],
    core: { mode: 'stopped', latch: { reason: 'HAL started', source: 'start', age_s: 3 }, failed: null, routine: null, confirmed_off: { state: 'nothing_sent', boards: [] } },
    robot: { v: 1, stale_after_s: 0.15, boards: [board(1), board(2, { stale: true, telemetry_age_s: 1.4, node_flags: { READY: false, NO_CONFIG: false, CMD_TIMEOUT: true, FAULT_LATCHED: true, SENSOR_ERROR: false, NODE_INVALID: false }, rebooted: true, reboots: 1 })] },
  }, over || {});
}

// 1. Nothing connected: STOP is enabled, says it was not sent, and the others are disabled.
ok(!elements.ctlStop.disabled, 'STOP enabled with nothing connected');
elements.ctlStop.click();
ok(/NOT SENT/.test(text('ctlStopAck')), 'STOP says it was not sent: ' + text('ctlStopAck'));
ok(sent.length === 0, 'nothing sent');
ok(elements.ctlRelease.disabled && elements.ctlStartZeroHold.disabled, 'release and start disabled while closed');
ok(/not open/.test(text('ctlWarnings')), 'link warning when the channel is closed');

// 2. The channel opens: the page asks for state (answer 4), with v, id and a Date.now() send time.
open = true;
const before = Date.now();
fire(callbacks.open);
ok(sent.length === 1 && sent[0].name === 'state' && sent[0].on === true, 'state on at connect');
ok(sent[0].v === 1 && typeof sent[0].id === 'string' && sent[0].type === 'cmd', 'cmd shape');
ok(sent[0].sent_ms >= before && sent[0].sent_ms <= Date.now() + 1, 'sent_ms is Date.now() (epoch ms)');
ok(!elements.ctlRelease.disabled && !elements.ctlStartZeroHold.disabled, 'buttons enabled while open');

// 3. State arrives: the line, the grid, no warnings.
fire(callbacks.message, state());
ok(/page:3/.test(text('ctlYou')), 'you');
ok(/Mode: stopped/.test(text('ctlMode')), 'mode');
ok(/HAL started/.test(text('ctlLatch')), 'latch reason');
ok(/nothing sent/.test(text('ctlOff')), 'confirmed-off line');
ok(elements.ctlGrid.children.length >= 3, 'grid built (head + 2 boards)');
const board2 = elements.ctlGrid.children[2];
ok(/STALE/.test(board2.children[0].textContent) && /REBOOTED/.test(board2.children[0].textContent) && /FAULT_LATCHED/.test(board2.children[0].textContent), 'board 2 head: stale, rebooted, fault: ' + board2.children[0].textContent);
ok(board2.children[1].getAttribute('data-stale') === '1', 'stale joints marked');
ok(elements.ctlCutPower.hidden === true, 'no cut-power warning');
ok(elements.ctlWarnings.children.length === 0, 'no warnings: ' + elements.ctlWarnings.textContent);

// 4. STOP: button and Esc; ids unique; ack shown.
elements.ctlStop.click();
const stop1 = sent[sent.length - 1];
ok(stop1.name === 'stop' && stop1.v === 1, 'STOP sent');
fire(callbacks.message, { type: 'ack', v: 1, id: stop1.id, name: 'stop', ok: true, reason: null, warnings: ['run log down'], seq: 9 });
ok(/STOP ack/.test(text('ctlStopAck')) && /run log down/.test(text('ctlStopAck')), 'ack with its warning shown: ' + text('ctlStopAck'));
const escCaptured = (docListeners.keydown || []).some((l) => l.capture);
ok(escCaptured, 'Esc handler is a capture-phase keydown on document');
keydown('Escape');
const stop2 = sent[sent.length - 1];
ok(stop2.name === 'stop' && stop2.id !== stop1.id, 'Esc sends STOP with a new id');
keydown('a');
ok(sent[sent.length - 1] === stop2, 'other keys send nothing');

// 5. Zero-hold: args, the limit, the local refusal over 900 s.
elements.ctlHoldS.value = '5';
elements.ctlStartZeroHold.click();
const start = sent[sent.length - 1];
ok(start.name === 'routine_start' && start.routine === 'zero_hold' && start.args.hold_s === 5 && start.limit_s === 7, 'zero_hold 5 s: limit 7');
const count = sent.length;
fire(callbacks.message, { type: 'ack', v: 1, id: start.id, name: 'routine_start', ok: false, reason: 'no baseline yet (needs 250 ms of timed messages first)', warnings: [], seq: 10 });
ok(/no baseline yet/.test(text('ctlAcks')), 'a refusal is shown with its reason');
elements.ctlHoldS.value = '899';
elements.ctlStartZeroHold.click();
ok(sent.length === count, 'S + 2 > 900 is refused locally, nothing sent');
ok(/refused here/.test(text('ctlAcks')), 'local refusal shown');
elements.ctlHoldS.value = '898';
elements.ctlStartZeroHold.click();
ok(sent.length === count + 1 && sent[sent.length - 1].limit_s === 900, '898 + 2 = 900 is allowed');
ok(elements.applyCatalogStreams.disabled === true, 'Apply disabled while a routine_start waits for its ack');
fire(callbacks.message, { type: 'ack', v: 1, id: sent[sent.length - 1].id, name: 'routine_start', ok: true, reason: null, warnings: [], seq: 11 });
ok(elements.applyCatalogStreams.disabled === true, 'Apply stays locked between the start\'s ok ack and the next state');

// 6. This page owns a routine: Apply disabled, then enabled again after.
const running = state({ core: { mode: 'routine', latch: null, failed: null, routine: { name: 'zero_hold', args: { hold_s: 5 }, owner: 'page:3', time_left_s: 3.21, limit_s: 7 }, confirmed_off: { state: 'streaming', boards: [] } } });
fire(callbacks.message, running);
ok(elements.applyCatalogStreams.disabled === true, 'Apply disabled while this page owns a routine');
ok(/OWNS/.test(text('ctlYou')) && /page:3 \(this page\)/.test(text('ctlOwner')), 'owner line');
ok(/zero_hold/.test(text('ctlRoutine')) && /3\.2 s left/.test(text('ctlRoutine')), 'routine and time left: ' + text('ctlRoutine'));
fire(callbacks.message, state({ core: { mode: 'stopped', latch: { reason: 'routine ended', source: 'page:3', age_s: 0.1 }, failed: null, routine: null, confirmed_off: { state: 'pending', boards: [] } } }));
ok(elements.applyCatalogStreams.disabled === false, 'Apply enabled again after the routine');
// Another commander's routine does not lock Apply; a tool owner is described.
fire(callbacks.message, state({ owners: [{ owner: 'page:3', kind: 'page', info: {}, worst_gap_s: 0 }, { owner: 'tool:1', kind: 'tool', info: { pid: 4242, tty: 'pts/3', host: 'desk', via: 'relay' }, worst_gap_s: 0.1 }], core: { mode: 'routine', latch: null, failed: null, routine: { name: 'zero_hold', args: {}, owner: 'tool:1', time_left_s: 1, limit_s: 5 }, confirmed_off: { state: 'streaming', boards: [] } } }));
ok(/tool:1 \(pid 4242, tty pts\/3, host desk, relay\)/.test(text('ctlOwner')), 'tool owner described: ' + text('ctlOwner'));
ok(elements.applyCatalogStreams.disabled === false, 'a tool\'s routine does not lock Apply');

// 7. Cut power: big warning when a stop is not confirmed.
fire(callbacks.message, state({ core: { mode: 'stopped', latch: { reason: 'STOP', source: 'page:3', age_s: 1 }, failed: null, routine: null, confirmed_off: { state: 'not_confirmed', warning: 'NOT CONFIRMED OFF: CUT MAIN POWER', boards: [{ leg_id: 4, confirmed: false, reason: 'duty nonzero', faults: [] }] } } }));
ok(elements.ctlCutPower.hidden === false && /CUT MAIN POWER/.test(text('ctlCutPower')) && /leg 4: duty nonzero/.test(text('ctlCutPower')), 'cut-power warning');
fire(callbacks.message, state({ core: { mode: 'stopped', latch: null, failed: null, routine: null, confirmed_off: { state: 'confirmed', boards: [] } } }));
ok(elements.ctlCutPower.hidden === true && /CONFIRMED OFF/.test(text('ctlOff')), 'cleared once confirmed');

// 8. Control core off, version mismatch, a version refusal.
fire(callbacks.message, state({ core: null }));
ok(/Control core off/.test(text('ctlWarnings')), 'control core off warning');
fire(callbacks.message, state({ v: 2 }));
ok(/Version mismatch/.test(text('ctlWarnings')), 'state version warning');
fire(callbacks.message, { type: 'ack', v: 1, id: 'x', name: 'release', ok: false, reason: 'unsupported version 2 (this HAL speaks 1)', warnings: [], seq: null });
ok(/refused a command's version/.test(text('ctlWarnings')), 'ack version refusal warning');

// 9. The link: no state for more than 0.5 s names its age.
fire(callbacks.message, state());
tick(300);
ok(!/No state for/.test(text('ctlWarnings')), 'no link warning at 0.3 s');
tick(400);
ok(/No state for 0\.7 s/.test(text('ctlWarnings')), 'link warning with its age: ' + text('ctlWarnings'));

// 10. The hidden tab, while this page owns a routine.
fire(callbacks.message, running);
document.hidden = true;
(docListeners.visibilitychange || []).forEach((l) => l.fn());
document.hidden = false;
(docListeners.visibilitychange || []).forEach((l) => l.fn());
ok(/tab was hidden/.test(text('ctlWarnings')), 'hidden-tab warning on return');

// 11. The channel closes: a pending STOP says it may not have arrived; a new peer asks for state again.
elements.ctlStop.click();
open = false;
fire(callbacks.close);
ok(/may not have reached/.test(text('ctlStopAck')), 'STOP pending at close: ' + text('ctlStopAck'));
ok(/not open/.test(text('ctlWarnings')), 'closed warning');
open = true;
const n = sent.length;
fire(callbacks.open);
ok(sent.length === n + 1 && sent[sent.length - 1].name === 'state' && sent[sent.length - 1].on === true, 'state asked again on the next channel');
ok(new Set(sent.map((m) => m.id)).size === sent.length, 'every cmd id is unique');

// 12. STATUS has its own age: fresh TELEMETRY with old STATUS still marks the board.
fire(callbacks.message, state({ robot: { v: 1, stale_after_s: 0.15, boards: [board(1, { status_age_s: 30 })] } }));
const b1 = elements.ctlGrid.children[1];
ok(/STATUS STALE \(30\.00 s old\)/.test(b1.children[0].textContent), 'STATUS age shown: ' + b1.children[0].textContent);
ok(b1.children[0].getAttribute('data-stale') === '1' && b1.children[1].getAttribute('data-stale') === '1', 'old STATUS marks the board and its joints');

// 13. The state goes old while the channel is open: confirmed off is not shown as current.
fire(callbacks.message, state({ core: { mode: 'stopped', latch: null, failed: null, routine: null, confirmed_off: { state: 'confirmed', boards: [] } } }));
ok(/Confirmed off: CONFIRMED OFF/.test(text('ctlOff')), 'confirmed off while current');
tick(700);
ok(/UNKNOWN/.test(text('ctlOff')) && elements.ctlOff.getAttribute('data-kind') === 'bad', 'old state: confirmed off UNKNOWN: ' + text('ctlOff'));

// 14. The channel closes after a confirmed-off state: nothing keeps reading as current.
fire(callbacks.message, state({ core: { mode: 'stopped', latch: null, failed: null, routine: null, confirmed_off: { state: 'confirmed', boards: [] } } }));
open = false;
fire(callbacks.close);
tick(30000);
ok(!/CONFIRMED OFF/.test(text('ctlOff')) && !/stopped/.test(text('ctlMode')), 'closed: no old safety line: ' + text('ctlOff') + ' / ' + text('ctlMode'));
ok(/no current state/.test(elements.ctlGrid.children[1].children[0].textContent), 'closed: grid rows marked not current');
ok(/state is unknown/.test(text('ctlWarnings')), 'closed warning says the state is unknown');

// 15. An alarm survives the close (round 2, finding 1): NOT CONFIRMED stays up, marked as from the
// last state, while the reassuring lines go; a state arriving while closed is dropped (finding 2);
// a new state on the next channel decides again.
open = true;
fire(callbacks.open);
fire(callbacks.message, state({ core: { mode: 'stopped', latch: { reason: 'board 3 stale', source: 'routine', age_s: 0.5 }, failed: null, routine: null, confirmed_off: { state: 'not_confirmed', warning: 'NOT CONFIRMED OFF: CUT MAIN POWER', boards: [{ leg_id: 3, confirmed: false, reason: 'silent', faults: [] }] } } }));
ok(elements.ctlCutPower.hidden === false, 'cut power shown while open');
open = false;
fire(callbacks.close);
tick(30000);
ok(elements.ctlCutPower.hidden === false && /CUT MAIN POWER/.test(text('ctlCutPower')) && /leg 3: silent/.test(text('ctlCutPower')), 'cut power stays up after the close: ' + text('ctlCutPower'));
ok(/last state before the control channel closed/.test(text('ctlCutPower')), 'the held alarm says it is from the last state');
ok(!/stopped/.test(text('ctlMode')), 'the other lines still blank after the close');
fire(callbacks.message, state({ core: { mode: 'stopped', latch: null, failed: null, routine: null, confirmed_off: { state: 'confirmed', boards: [] } } }));
ok(!/CONFIRMED OFF/.test(text('ctlOff')) && elements.ctlCutPower.hidden === false, 'a state arriving while closed is dropped: ' + text('ctlOff'));
open = true;
fire(callbacks.open);
ok(elements.ctlCutPower.hidden === false, 'the held alarm stays until a new state arrives');
fire(callbacks.message, state({ core: { mode: 'stopped', latch: null, failed: null, routine: null, confirmed_off: { state: 'confirmed', boards: [] } } }));
ok(elements.ctlCutPower.hidden === true && /CONFIRMED OFF/.test(text('ctlOff')), 'a new state clears it');
// A failed bus owner: the HAL exits and so closes the channel; the box stays.
fire(callbacks.message, state({ core: { mode: 'failed', latch: null, failed: 'send failed on can0', routine: null, confirmed_off: { state: 'pending', boards: [] } } }));
open = false;
fire(callbacks.close);
ok(elements.ctlCutPower.hidden === false && /BUS OWNER FAILED: send failed on can0/.test(text('ctlCutPower')), 'failed bus owner stays up after the close');
// A confirmed state at close holds nothing.
open = true;
fire(callbacks.open);
fire(callbacks.message, state({ core: { mode: 'stopped', latch: null, failed: null, routine: null, confirmed_off: { state: 'confirmed', boards: [] } } }));
open = false;
fire(callbacks.close);
ok(elements.ctlCutPower.hidden === true, 'no alarm held after a confirmed state');

console.log('control_panel: ' + checks + ' checks ok');
