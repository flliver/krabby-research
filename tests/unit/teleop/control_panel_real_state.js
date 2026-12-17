// Feeds one real `state` message (a JSON file) to teleop/portal/static/control_panel.js under a
// minimal fake DOM and prints what the panel rendered, as JSON, for test_control_panel_real_state.py.
// Usage: node control_panel_real_state.js <portal_viewer.html> <control_panel.js> <state.json>
'use strict';
const fs = require('fs');
const vm = require('vm');

const html = fs.readFileSync(process.argv[2], 'utf8');
const source = fs.readFileSync(process.argv[3], 'utf8');
const message = JSON.parse(fs.readFileSync(process.argv[4], 'utf8'));

class El {
  constructor() {
    this.children = [];
    this.attrs = {};
    this.textContentValue = '';
    this.hidden = false;
    this.disabled = false;
    this.value = '';
    this.className = '';
  }
  get textContent() {
    return this.children.length ? this.children.map((c) => c.textContent).join('') : this.textContentValue;
  }
  set textContent(v) { this.children = []; this.textContentValue = String(v); }
  get firstChild() { return this.children[0] || null; }
  appendChild(c) { this.children.push(c); return c; }
  removeChild(c) { this.children.splice(this.children.indexOf(c), 1); return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener() {}
}

const elements = {};
for (const m of html.matchAll(/id="([^"]+)"/g)) elements[m[1]] = new El();
elements.ctlHoldS.value = '5';

const callbacks = { message: [], open: [], close: [] };
const hooks = {
  sendCmd: () => true,
  isOpen: () => true, // the channel is open
  onMessage: (fn) => callbacks.message.push(fn),
  onOpen: (fn) => callbacks.open.push(fn),
  onClose: (fn) => callbacks.close.push(fn),
};
const context = vm.createContext({
  window: { KrabbyTeleopControl: hooks },
  document: {
    hidden: false,
    getElementById: (id) => elements[id] || null,
    createElement: () => new El(),
    addEventListener() {},
  },
  console, Date, JSON, Math, isFinite, parseFloat, Object, String, Number, RegExp, Array,
  performance: { now: () => 1000 },
  setInterval: () => 1,
});
vm.runInContext(source, context, { filename: 'control_panel.js' });

// The panel's own onOpen cleared its state; the message arrives after it, as on the page.
callbacks.message.forEach((f) => f(message));

const text = (id) => elements[id].textContent;
const grid = elements.ctlGrid.children.slice(1).map((body) => ({
  head: body.children[0].textContent,
  stale: body.children[0].getAttribute('data-stale'),
  joints: body.children.slice(1).map((row) => row.children.map((c) => c.textContent)),
}));
const all = {};
for (const id of Object.keys(elements)) all[id] = elements[id].textContent;

process.stdout.write(JSON.stringify({
  ctlYou: text('ctlYou'),
  ctlMode: text('ctlMode'),
  ctlOwner: text('ctlOwner'),
  ctlRoutine: text('ctlRoutine'),
  ctlLatch: text('ctlLatch'),
  ctlOff: text('ctlOff'),
  ctlCutPower: text('ctlCutPower'),
  ctlCutPowerHidden: elements.ctlCutPower.hidden,
  ctlGridNote: text('ctlGridNote'),
  ctlGrid: text('ctlGrid'),
  ctlWarnings: text('ctlWarnings'),
  applyDisabled: elements.applyCatalogStreams.disabled,
  grid,
  all,
}) + '\n');
