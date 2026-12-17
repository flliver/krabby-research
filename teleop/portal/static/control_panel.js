/*
 * P2 B6: the local page's control panels (STOP, release, zero-hold, the line, the status grid and
 * the warnings). Local page only: the fleet's pages don't include this file.
 *
 * It talks through window.KrabbyTeleopControl (teleop_session.js): `cmd` messages out on the
 * krabby-control-v1 channel, `ack` and `state` messages in from krabby-telemetry-v1. The schema is
 * firmware/stm/control_msgs.py. Plain ES5, no modules, like teleop_session.js.
 *
 * Every cmd carries v: 1, a unique id and sent_ms: Date.now(). It must be Date.now(): the page's
 * control frames send sent_browser_ms: Date.now(), and the HAL's freshness check keeps one running
 * minimum of (arrival - send time) per connection across both, so another clock would make every
 * command look stale, or fresh, wrongly. Ages shown here use performance.now() (they are
 * differences on this page only).
 */
(function () {
  'use strict';

  var VERSION = 1;
  var STATE_WINDOW_MS = 500; // no state for longer than this: the link warning
  var STATE_RETRY_MS = 2000; // re-ask for state while none has arrived
  var MAX_LIMIT_S = 900; // a routine's time limit: the HAL's cap
  var LIMIT_MARGIN_S = 2; // limit_s = hold_s + 2, as B5's tool sends
  var ACK_LOG_MAX = 8;
  var RENDER_MS = 100;

  var root = document.getElementById('controlPanel');
  if (!root) {
    return;
  }
  var ctl = window.KrabbyTeleopControl;

  function $(id) {
    return document.getElementById(id);
  }

  var els = {
    warnings: $('ctlWarnings'),
    cutPower: $('ctlCutPower'),
    stop: $('ctlStop'),
    stopAck: $('ctlStopAck'),
    youLine: $('ctlYou'),
    modeLine: $('ctlMode'),
    ownerLine: $('ctlOwner'),
    routineLine: $('ctlRoutine'),
    latchLine: $('ctlLatch'),
    offLine: $('ctlOff'),
    ownersLine: $('ctlOwners'),
    release: $('ctlRelease'),
    holdS: $('ctlHoldS'),
    start: $('ctlStartZeroHold'),
    localNote: $('ctlLocalNote'),
    acks: $('ctlAcks'),
    grid: $('ctlGrid'),
    gridNote: $('ctlGridNote'),
    apply: $('applyCatalogStreams')
  };

  // ---- state of this panel ----
  var sessionTag = Date.now().toString(36);
  var seq = 0;
  var pending = {}; // cmd id -> {name, at}
  var lastState = null; // the newest `state` message on this peer
  var lastStateAt = null; // performance.now() when it arrived
  var openedAt = null; // performance.now() when this peer's control channel opened
  var lastStateRequestAt = null;
  var stopAck = null; // {text, kind}
  var acks = []; // newest first
  var versionRefusal = null; // an ack's reason refusing the version
  var startPending = false; // a routine_start sent, no ack yet
  var startAckedOk = false; // its ack said ok, and no state has arrived since: still locked
  var heldAlarm = null; // an alarming core (not confirmed off, or failed) kept through a close
  var hiddenAt = null; // Date.now() when the tab was hidden while this page owned a routine
  var hiddenNote = null; // shown after the tab comes back
  var gridRows = {}; // leg id -> {head, joints: [cells]}

  function isOpen() {
    return !!(ctl && ctl.isOpen && ctl.isOpen());
  }

  function ageMs(since) {
    return since === null ? null : performance.now() - since;
  }

  // ---- small formatting helpers ----
  function fmt(v, digits) {
    if (v === null || v === undefined || typeof v !== 'number' || !isFinite(v)) {
      return '—';
    }
    return v.toFixed(digits);
  }

  function clock(d) {
    function two(n) {
      return (n < 10 ? '0' : '') + n;
    }
    return two(d.getHours()) + ':' + two(d.getMinutes()) + ':' + two(d.getSeconds());
  }

  function setText(el, text) {
    if (el && el.textContent !== text) {
      el.textContent = text;
    }
  }

  function setKind(el, kind) {
    if (el && el.getAttribute('data-kind') !== kind) {
      el.setAttribute('data-kind', kind);
    }
  }

  // ---- sending ----
  function send(name, fields) {
    seq += 1;
    var id = 'pg' + sessionTag + '-' + seq;
    var msg = { type: 'cmd', v: VERSION, id: id, name: name, sent_ms: Date.now() };
    if (fields) {
      for (var key in fields) {
        if (Object.prototype.hasOwnProperty.call(fields, key)) {
          msg[key] = fields[key];
        }
      }
    }
    var sent = !!(ctl && ctl.sendCmd && ctl.sendCmd(msg));
    if (sent) {
      pending[id] = { name: name, at: performance.now() };
    }
    return { id: id, sent: sent };
  }

  function requestState() {
    lastStateRequestAt = performance.now();
    send('state', { on: true });
  }

  function doStop(source) {
    var res = send('stop');
    if (res.sent) {
      stopAck = { text: 'STOP sent (' + source + ') at ' + clock(new Date()) + '; waiting for its ack…', kind: 'wait', at: performance.now(), id: res.id };
    } else {
      stopAck = {
        text: 'STOP NOT SENT (' + source + ') at ' + clock(new Date()) + ': the control channel is not open. It did not reach the robot.',
        kind: 'bad'
      };
    }
    render();
  }

  function doRelease() {
    var res = send('release');
    pushLocal('release', res.sent ? 'sent' : 'NOT SENT: the control channel is not open');
    render();
  }

  function doStartZeroHold() {
    var hold = parseFloat(els.holdS.value);
    if (!isFinite(hold) || hold <= 0) {
      pushLocal('routine_start', 'refused here: hold seconds must be a number above 0');
      render();
      return;
    }
    var limit = hold + LIMIT_MARGIN_S;
    if (limit > MAX_LIMIT_S) {
      pushLocal(
        'routine_start',
        'refused here: ' + hold + ' s + ' + LIMIT_MARGIN_S + ' s limit is over ' + MAX_LIMIT_S + ' s'
      );
      render();
      return;
    }
    var res = send('routine_start', { routine: 'zero_hold', args: { hold_s: hold }, limit_s: limit });
    if (res.sent) {
      startPending = true;
      hiddenNote = null;
      pushLocal('routine_start', 'zero_hold ' + hold + ' s (limit ' + limit + ' s) sent; waiting for its ack…');
    } else {
      pushLocal('routine_start', 'NOT SENT: the control channel is not open');
    }
    render();
  }

  function pushLocal(name, text) {
    acks.unshift({ at: new Date(), name: name, text: text, kind: /NOT SENT|refused/.test(text) ? 'bad' : 'wait' });
    acks.length = Math.min(acks.length, ACK_LOG_MAX);
  }

  // ---- receiving ----
  function onAck(msg) {
    var known = pending[msg.id];
    delete pending[msg.id];
    var name = msg.name;
    var warnings = (msg.warnings || []).slice();
    var text = msg.ok ? 'ok' : 'REFUSED: ' + (msg.reason || 'no reason given');
    if (warnings.length) {
      text += ' [warnings: ' + warnings.join('; ') + ']';
    }
    if (msg.seq !== null && msg.seq !== undefined) {
      text += ' (log seq ' + msg.seq + ')';
    }
    var kind = msg.ok ? (warnings.length ? 'warn' : 'ok') : 'bad';
    if (name === 'stop') {
      stopAck = { text: 'STOP ack at ' + clock(new Date()) + ': ' + text, kind: kind };
    }
    if (name === 'routine_start') {
      startPending = false;
      // Until the next state shows the routine, ownsRoutine() can't see it: keep Apply locked.
      startAckedOk = !!msg.ok;
    }
    if (!msg.ok && /unsupported version/i.test(msg.reason || '')) {
      versionRefusal = msg.reason;
    }
    if (name === 'state' && msg.ok) {
      return; // the 10 Hz subscription's ack: not worth a line
    }
    acks.unshift({ at: new Date(), name: String(name), text: text, kind: kind, known: !!known });
    acks.length = Math.min(acks.length, ACK_LOG_MAX);
    render();
  }

  function onState(msg) {
    // States come on the telemetry channel, which can outlive the control channel's close by a
    // message: one arriving while closed would read as current, so it is dropped.
    if (!isOpen()) return;
    lastState = msg;
    heldAlarm = null; // a current state says for itself whether to alarm
    lastStateAt = performance.now();
    startAckedOk = false;
    render();
  }

  function onMessage(msg) {
    if (!msg) return;
    if (msg.type === 'ack') {
      onAck(msg);
    } else if (msg.type === 'state') {
      onState(msg);
    }
  }

  function onOpen() {
    // A new peer: a new owner id, so the last peer's state says nothing about this one.
    openedAt = performance.now();
    lastState = null;
    lastStateAt = null;
    pending = {};
    startPending = false;
    requestState(); // answer 4: the robot sends `state` only to a page that asks
    render();
  }

  function onClose() {
    // The robot's state is unknown from here on: drop it, so no line (confirmed off above all)
    // keeps showing the last peer's value as if current. The grid's rows go back to waiting.
    // An alarm is the exception: a NOT CONFIRMED or a failed bus owner stays up until a new
    // state arrives, because a HAL that fails exits and so closes this channel itself.
    if (isAlarming(core())) heldAlarm = core();
    lastState = null;
    lastStateAt = null;
    startAckedOk = false;
    if (stopAck && stopAck.kind === 'wait') {
      stopAck = { text: stopAck.text + ' The control channel closed before its ack arrived: it may not have reached the robot.', kind: 'bad' };
    }
    openedAt = null;
    pending = {};
    startPending = false;
    render();
  }

  // ---- what the state says ----
  function core() {
    return lastState ? lastState.core : null;
  }

  function ownsRoutine() {
    var c = core();
    return !!(isOpen() && lastState && c && c.routine && c.routine.owner === lastState.you);
  }

  function ownerInfo(owner) {
    var list = (lastState && lastState.owners) || [];
    for (var i = 0; i < list.length; i++) {
      if (list[i].owner === owner) return list[i];
    }
    return null;
  }

  function describeOwner(owner) {
    if (!owner) return '—';
    var text = owner;
    if (lastState && owner === lastState.you) {
      return text + ' (this page)';
    }
    var entry = ownerInfo(owner);
    var info = entry && entry.info;
    if (info && (owner.indexOf('tool') === 0 || entry.kind === 'tool')) {
      var parts = [];
      if (info.pid !== undefined && info.pid !== null) parts.push('pid ' + info.pid);
      if (info.tty) parts.push('tty ' + info.tty);
      if (info.host) parts.push('host ' + info.host);
      if (info.via) parts.push(info.via);
      if (parts.length) text += ' (' + parts.join(', ') + ')';
    }
    return text + ' (another commander)';
  }

  // ---- rendering ----
  function addWarning(list, kind, text) {
    list.push({ kind: kind, text: text });
  }

  function computeWarnings() {
    var list = [];
    var open = isOpen();
    if (!open) {
      addWarning(
        list,
        'bad',
        'Control channel not open: nothing sent here reaches the robot, STOP included, and the robot\'s state is unknown (the lines below show nothing until it reopens). Commands are disabled except STOP, which says when it was not sent.'
      );
    } else {
      var since = lastStateAt !== null ? ageMs(lastStateAt) : ageMs(openedAt);
      if (lastStateAt === null) {
        if (since !== null && since > STATE_WINDOW_MS) {
          addWarning(list, 'bad', 'No state from the robot yet (' + fmt(since / 1000, 1) + ' s since the channel opened). What the panels show is not current.');
        }
      } else if (since > STATE_WINDOW_MS) {
        addWarning(list, 'bad', 'No state for ' + fmt(since / 1000, 1) + ' s (limit ' + STATE_WINDOW_MS / 1000 + ' s): the link or the robot has stalled. What the panels show is ' + fmt(since / 1000, 1) + ' s old.');
      }
    }
    if (lastState && lastState.v !== VERSION) {
      addWarning(list, 'bad', 'Version mismatch: the robot\'s state message is v' + lastState.v + ', this page speaks v' + VERSION + '.');
    }
    if (versionRefusal) {
      addWarning(list, 'bad', 'The robot refused a command\'s version: ' + versionRefusal);
    }
    if (lastState && lastState.core === null) {
      addWarning(list, 'warn', 'Control core off: the HAL runs without --control-core, so every command is refused. STOP does nothing here either.');
    }
    if (document.hidden && ownsRoutine()) {
      addWarning(list, 'warn', 'This tab is hidden: a routine this page owns ends when the tab is hidden (the browser slows its 50 Hz frames).');
    }
    if (hiddenNote) {
      addWarning(list, 'warn', hiddenNote);
    }
    if (lastState && lastState.log && lastState.log.state && lastState.log.state !== 'up') {
      addWarning(list, 'warn', 'Run log ' + lastState.log.state + (lastState.log.reason ? ': ' + lastState.log.reason : '') + '. Commands still work, and their acks say so.');
    }
    return list;
  }

  function renderWarnings() {
    var list = computeWarnings();
    var host = els.warnings;
    if (!host) return;
    var key = JSON.stringify(list);
    if (host.getAttribute('data-key') === key) return;
    host.setAttribute('data-key', key);
    while (host.firstChild) host.removeChild(host.firstChild);
    list.forEach(function (w) {
      var p = document.createElement('p');
      p.className = 'ctl-warning';
      p.setAttribute('data-kind', w.kind);
      p.textContent = w.text;
      host.appendChild(p);
    });
  }

  function isAlarming(c) {
    return !!(c && ((c.confirmed_off && c.confirmed_off.state === 'not_confirmed') || c.mode === 'failed'));
  }

  function renderCutPower() {
    var c = core();
    var held = false;
    if (!c && heldAlarm) {
      c = heldAlarm;
      held = true;
    }
    var box = els.cutPower;
    if (!box) return;
    var lines = [];
    if (c && c.confirmed_off && c.confirmed_off.state === 'not_confirmed') {
      lines.push(c.confirmed_off.warning || 'NOT CONFIRMED OFF: CUT MAIN POWER');
      (c.confirmed_off.boards || []).forEach(function (b) {
        if (!b.confirmed) {
          var faults = (b.faults || []).length ? ' [' + b.faults.join(', ') + ']' : '';
          lines.push('leg ' + b.leg_id + ': ' + (b.reason || 'not confirmed') + faults);
        }
      });
    }
    if (c && c.mode === 'failed') {
      lines.push('BUS OWNER FAILED: ' + (c.failed || 'no reason') + ' (the HAL exits; check the robot is off, and cut main power if it is not)');
    }
    if (held && lines.length) {
      lines.push('From the last state before the control channel closed: the robot\'s state is unknown now. This stays until a new state arrives.');
    }
    var hidden = lines.length === 0;
    var key = lines.join('\n');
    if (box.getAttribute('data-key') !== key) {
      box.setAttribute('data-key', key);
      while (box.firstChild) box.removeChild(box.firstChild);
      lines.forEach(function (line, i) {
        var p = document.createElement('p');
        p.className = i === 0 ? 'ctl-cutpower-head' : 'ctl-cutpower-line';
        p.textContent = line;
        box.appendChild(p);
      });
    }
    box.hidden = hidden;
  }

  function renderStop() {
    if (!(ctl && ctl.onMessage)) {
      setText(els.stopAck, 'The control hooks are missing (teleop_session.js did not load first). STOP cannot be sent from this page.');
      setKind(els.stopAck, 'bad');
      return;
    }
    if (stopAck && stopAck.kind === 'wait' && pending[stopAck.id] && performance.now() - stopAck.at > 1000) {
      setText(els.stopAck, stopAck.text + ' NO ACK after ' + fmt((performance.now() - stopAck.at) / 1000, 1) + ' s: do not rely on it; cut power if the robot moves.');
      setKind(els.stopAck, 'bad');
    } else if (stopAck) {
      setText(els.stopAck, stopAck.text);
      setKind(els.stopAck, stopAck.kind);
    } else {
      setText(els.stopAck, 'STOP: not pressed yet. Esc also sends it, from anywhere on this page.');
      setKind(els.stopAck, 'idle');
    }
  }

  function renderLine() {
    var c = core();
    if (!lastState) {
      setText(els.youLine, 'This page: unknown (no state yet)');
      setText(els.modeLine, 'Mode: —');
      setText(els.ownerLine, 'Owner: —');
      setText(els.routineLine, 'Routine: —');
      setText(els.latchLine, 'Stop latch: —');
      setText(els.ownersLine, '');
      return;
    }
    setText(els.youLine, 'This page: ' + lastState.you + (ownsRoutine() ? ' — it OWNS the running routine' : ''));
    if (!c) {
      setText(els.modeLine, 'Mode: — (control core off)');
      setText(els.ownerLine, 'Owner: —');
      setText(els.routineLine, 'Routine: —');
      setText(els.latchLine, 'Stop latch: —');
    } else {
      setText(els.modeLine, 'Mode: ' + c.mode + (c.mode === 'failed' && c.failed ? ' (' + c.failed + ')' : ''));
      if (c.routine) {
        setText(els.ownerLine, 'Owner: ' + describeOwner(c.routine.owner));
        var args = c.routine.args ? JSON.stringify(c.routine.args) : '';
        setText(
          els.routineLine,
          'Routine: ' + c.routine.name + ' ' + args + ' — ' + fmt(c.routine.time_left_s, 1) + ' s left of ' + fmt(c.routine.limit_s, 1) + ' s'
        );
      } else {
        setText(els.ownerLine, 'Owner: none');
        setText(els.routineLine, 'Routine: none');
      }
      if (c.latch) {
        setText(
          els.latchLine,
          'Stop latch: STOPPED — ' + (c.latch.reason || 'no reason') + ' (from ' + (c.latch.source || '?') + ', ' + fmt(c.latch.age_s, 1) + ' s ago). Release clears it once confirmed off.'
        );
      } else {
        setText(els.latchLine, 'Stop latch: not latched');
      }
    }
    var owners = (lastState.owners || []).map(function (o) {
      return o.owner + (o.owner === lastState.you ? ' (you)' : '') + ' worst gap ' + fmt(o.worst_gap_s, 3) + ' s';
    });
    var extra = 'freshness dropped: ' + lastState.freshness_dropped;
    setText(els.ownersLine, 'Commanders: ' + (owners.length ? owners.join('; ') : 'none') + ' · ' + extra);
  }

  var OFF_TEXT = {
    nothing_sent: 'nothing sent since the HAL started',
    streaming: 'SET_DUTY streaming: the robot is being driven',
    pending: 'stop sent, waiting for the boards to confirm they are off…',
    confirmed: 'CONFIRMED OFF',
    no_boards: 'no boards were present at the stop',
    not_confirmed: 'NOT CONFIRMED OFF'
  };

  function renderOff() {
    var c = core();
    if (!c || !c.confirmed_off) {
      setText(els.offLine, 'Confirmed off: —');
      setKind(els.offLine, 'idle');
      return;
    }
    var st = c.confirmed_off.state;
    var age = ageMs(lastStateAt);
    if (age !== null && age > STATE_WINDOW_MS) {
      setText(els.offLine, 'Confirmed off: UNKNOWN — the last state (' + (OFF_TEXT[st] || st) + ') is ' + fmt(age / 1000, 1) + ' s old');
      setKind(els.offLine, 'bad');
      return;
    }
    setText(els.offLine, 'Confirmed off: ' + (OFF_TEXT[st] || st));
    setKind(els.offLine, st === 'confirmed' ? 'ok' : st === 'not_confirmed' ? 'bad' : st === 'streaming' || st === 'pending' ? 'warn' : 'idle');
  }

  function renderAcks() {
    var host = els.acks;
    if (!host) return;
    var key = JSON.stringify(
      acks.map(function (a) {
        return [a.at.getTime(), a.name, a.text, a.kind];
      })
    );
    if (host.getAttribute('data-key') === key) return;
    host.setAttribute('data-key', key);
    while (host.firstChild) host.removeChild(host.firstChild);
    acks.forEach(function (a) {
      var li = document.createElement('li');
      li.setAttribute('data-kind', a.kind);
      li.textContent = clock(a.at) + ' ' + a.name + ': ' + a.text;
      host.appendChild(li);
    });
  }

  function renderButtons() {
    var open = isOpen();
    if (els.release) els.release.disabled = !open;
    if (els.start) els.start.disabled = !open || startPending;
    if (els.holdS) els.holdS.disabled = !open;
    // A second offer (the camera's Apply) ends a routine this page owns (decision 3).
    var lock = ownsRoutine() || startPending || startAckedOk;
    if (els.apply) {
      if (els.apply.disabled !== lock) {
        els.apply.disabled = lock;
      }
      var title = lock ? 'Disabled while this page owns a routine: a new offer would end it.' : '';
      if ((els.apply.getAttribute('title') || '') !== title) {
        if (title) els.apply.setAttribute('title', title);
        else els.apply.removeAttribute('title');
      }
    }
    if (els.localNote) {
      setText(els.localNote, lock ? 'Camera Apply is disabled while this page owns a routine.' : '');
    }
  }

  // ---- the status grid ----
  var BOARD_FLAGS = ['READY', 'NO_CONFIG', 'CMD_TIMEOUT', 'FAULT_LATCHED', 'SENSOR_ERROR', 'NODE_INVALID'];
  var BOARD_FAULT_FLAGS = { FAULT_LATCHED: true, SENSOR_ERROR: true, NODE_INVALID: true };
  var JOINT_FLAGS = ['fault', 'driver_fault', 'pot_stuck', 'calibrating', 'active', 'lower', 'upper', 'inhibited'];
  var JOINT_FAULT_FLAGS = { fault: true, driver_fault: true, pot_stuck: true };
  var COLUMNS = ['joint', 'position', 'count', 'duty', 'current mA', 'flags', 'cal bit', 'homed', 'age s'];

  function ensureGridHead() {
    var table = els.grid;
    if (!table || table.getAttribute('data-built') === '1') return;
    table.setAttribute('data-built', '1');
    var head = document.createElement('thead');
    var tr = document.createElement('tr');
    COLUMNS.forEach(function (name) {
      var th = document.createElement('th');
      th.textContent = name;
      tr.appendChild(th);
    });
    head.appendChild(tr);
    table.appendChild(head);
  }

  function buildBoard(leg) {
    var body = document.createElement('tbody');
    var head = document.createElement('tr');
    head.className = 'ctl-board-head';
    var cell = document.createElement('td');
    cell.colSpan = COLUMNS.length;
    head.appendChild(cell);
    body.appendChild(head);
    var joints = [];
    for (var j = 0; j < 3; j++) {
      var tr = document.createElement('tr');
      var cells = [];
      for (var k = 0; k < COLUMNS.length; k++) {
        var td = document.createElement('td');
        tr.appendChild(td);
        cells.push(td);
      }
      body.appendChild(tr);
      joints.push({ row: tr, cells: cells });
    }
    els.grid.appendChild(body);
    return { body: body, head: head, headCell: cell, joints: joints, leg: leg };
  }

  function flagText(obj, names, faultSet) {
    var set = [];
    var fault = false;
    names.forEach(function (n) {
      if (obj && obj[n]) {
        set.push(n);
        if (faultSet[n]) fault = true;
      }
    });
    return { text: set.join(' '), fault: fault };
  }

  function renderGrid() {
    if (!els.grid) return;
    ensureGridHead();
    var robot = lastState ? lastState.robot : null;
    if (!robot || !robot.boards) {
      setText(els.gridNote, lastState ? 'No robot state (the HAL has no STM board link).' : 'Waiting for the robot’s state…');
      // Rows drawn from an earlier state are not current: blank them rather than keep old values.
      Object.keys(gridRows).forEach(function (leg) {
        var row = gridRows[leg];
        setText(row.headCell, 'Board ' + leg + ' · no current state');
        row.head.setAttribute('data-stale', '1');
        row.joints.forEach(function (r) {
          r.cells.forEach(function (cell, i) {
            setText(cell, i === 0 ? cell.textContent : '—');
          });
          r.row.setAttribute('data-stale', '1');
        });
      });
      return;
    }
    setText(els.gridNote, 'Boards seen: ' + robot.boards.filter(function (b) { return b.present; }).length + ' of ' + robot.boards.length + '. Values older than ' + fmt(robot.stale_after_s, 2) + ' s are marked STALE.');
    robot.boards.forEach(function (board) {
      var row = gridRows[board.leg_id];
      if (!row) {
        row = gridRows[board.leg_id] = buildBoard(board.leg_id);
      }
      var parts = ['Board ' + board.leg_id];
      if (!board.present) {
        parts.push('NOT PRESENT');
      } else {
        parts.push('present on ' + (board.bus || '?'));
      }
      if (board.stale) {
        parts.push('STALE (telemetry ' + (board.telemetry_age_s === null ? 'never seen' : fmt(board.telemetry_age_s, 2) + ' s old') + ')');
      }
      // STATUS fields (the board's flags, current, driver fault, inhibited) have their own age
      // (robot_state.py): fresh TELEMETRY says nothing about them.
      var statusStale =
        board.present && (board.status_age_s === null || board.status_age_s === undefined || board.status_age_s > robot.stale_after_s);
      if (statusStale) {
        parts.push('STATUS STALE (' + (board.status_age_s === null || board.status_age_s === undefined ? 'never seen' : fmt(board.status_age_s, 2) + ' s old') + '): flags and current not current');
      }
      var rowStale = board.stale || statusStale;
      var flags = flagText(board.node_flags, BOARD_FLAGS, BOARD_FAULT_FLAGS);
      parts.push('flags: ' + (flags.text || 'none'));
      if (board.rebooted) {
        parts.push('REBOOTED x' + board.reboots + (board.last_reboot_age_s !== null && board.last_reboot_age_s !== undefined ? ' (' + fmt(board.last_reboot_age_s, 1) + ' s ago)' : ''));
      }
      setText(row.headCell, parts.join(' · '));
      row.head.setAttribute('data-stale', rowStale ? '1' : '0');
      row.head.setAttribute('data-fault', flags.fault || board.rebooted || !board.present ? '1' : '0');
      (board.joints || []).forEach(function (joint, idx) {
        var r = row.joints[idx];
        if (!r) return;
        var jf = flagText(joint, JOINT_FLAGS, JOINT_FAULT_FLAGS);
        var values = [
          joint.name !== undefined ? String(joint.name) : String(idx + 1),
          fmt(joint.position, 2),
          fmt(joint.hall, 0),
          fmt(joint.duty, 3),
          fmt(joint.current_ma, 0),
          jf.text || '—',
          joint.board_cal_bit === null || joint.board_cal_bit === undefined ? '—' : joint.board_cal_bit ? '1' : '0',
          String(joint.homed_this_boot),
          fmt(joint.age_s, 2)
        ];
        values.forEach(function (v, i) {
          setText(r.cells[i], v);
        });
        r.row.setAttribute('data-stale', rowStale ? '1' : '0');
        r.row.setAttribute('data-fault', jf.fault ? '1' : '0');
      });
    });
  }

  function render() {
    renderWarnings();
    renderCutPower();
    renderStop();
    renderLine();
    renderOff();
    renderAcks();
    renderButtons();
    renderGrid();
  }

  // ---- wiring ----
  // STOP, the cut-power box and the warnings live in this panel, so it stays open.
  if ('open' in root) {
    root.open = true;
    root.addEventListener('toggle', function () {
      if (!root.open) root.open = true;
    });
  }
  if (els.stop) {
    els.stop.addEventListener('click', function () {
      doStop('button');
    });
  }
  // Esc sends STOP from any focus, inputs included: a capture-phase listener on the document runs
  // before any element's own handler can swallow the key.
  document.addEventListener(
    'keydown',
    function (ev) {
      if (ev.key === 'Escape' || ev.key === 'Esc' || ev.keyCode === 27) {
        if (!ev.repeat) {
          doStop('Esc');
        }
      }
    },
    true
  );
  if (els.release) {
    els.release.addEventListener('click', doRelease);
  }
  if (els.start) {
    els.start.addEventListener('click', doStartZeroHold);
  }
  document.addEventListener('visibilitychange', function () {
    if (document.hidden) {
      hiddenAt = ownsRoutine() ? Date.now() : null;
    } else if (hiddenAt !== null) {
      var secs = (Date.now() - hiddenAt) / 1000;
      hiddenNote =
        'This tab was hidden for ' + fmt(secs, 0) + ' s while this page owned a routine. A hidden tab slows the page’s 50 Hz frames, so that routine ends (the stop latches). Check the line above and the confirmed-off line, then release.';
      hiddenAt = null;
      render();
    }
  });

  if (ctl && ctl.onMessage) {
    ctl.onMessage(onMessage);
    ctl.onOpen(onOpen);
    ctl.onClose(onClose);
    if (isOpen()) {
      onOpen();
    }
  } else {
    addInitWarning();
  }

  function addInitWarning() {
    setText(els.stopAck, 'The control hooks are missing (teleop_session.js did not load first). STOP cannot be sent from this page.');
    setKind(els.stopAck, 'bad');
  }

  setInterval(function () {
    if (isOpen() && lastStateAt === null && (lastStateRequestAt === null || performance.now() - lastStateRequestAt > STATE_RETRY_MS)) {
      requestState(); // the first ask may have raced the robot's telemetry channel
    }
    render();
  }, RENDER_MS);
  render();
})();
