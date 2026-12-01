#pragma once

#include <stdint.h>

// fw3 review round 2 (A1): when the board last did src work in its loop.
// No src hook runs before the frozen sketch reads a C line (it reads the 'C',
// then readStringUntil('\n') at once), so a C line cut short (its read waited
// out the command port's Stream timeout for bytes that came late) is told
// apart by its dispatch coming that long after the board's last loop work:
// a whole line is read within a few ms of it. The stamps sit at the end of
// the src work in each pass (ActuatorManager, the robot calibration, the
// leader's IMU and power-monitor reads, whose I2C recovery can block), so the
// sketch-only work between a stamp and the next C read stays well under the
// timeout (a blocking telemetry or forwarded-line print, the OLED write).
// A V answered in the same batch just before a C blocks up to 600 ms: send V
// alone. Times are the caller's millis() (or RobotCalibrationHooks::nowMs()).
struct LoopActivity
{
    uint32_t lastMs;
    bool stamped;
    uint32_t lastCutCLineMs;  // the last "ERR C refused (line cut short)" line
    bool cutCLinePrinted;
};

inline LoopActivity &loopActivity()
{
    static LoopActivity state = {0, false, 0, false};
    return state;
}

// At most one "ERR C refused (line cut short)" line per intervalMs (host
// review round 3, A2): a burst of late or typed C lines prints once.
inline bool mayPrintCutShortCLine(uint32_t nowMs, uint32_t intervalMs)
{
    LoopActivity &state = loopActivity();
    if (state.cutCLinePrinted && static_cast<uint32_t>(nowMs - state.lastCutCLineMs) < intervalMs)
        return false;
    state.cutCLinePrinted = true;
    state.lastCutCLineMs = nowMs;
    return true;
}

inline void noteLoopActivity(uint32_t nowMs)
{
    LoopActivity &state = loopActivity();
    state.lastMs = nowMs;
    state.stamped = true;
}

// Forgets the last stamp and the refusal line's rate limit (a board's boot).
inline void resetLoopActivity()
{
    loopActivity().stamped = false;
    loopActivity().cutCLinePrinted = false;
}

// True when the last stamp is ms or more old, or when there is none yet: a C
// read before the board's first loop pass finished is judged cut (round-2
// review F5; a host waits for the boot lines before it sends C).
inline bool isLoopActivityOlderThan(uint32_t nowMs, uint32_t ms)
{
    const LoopActivity &state = loopActivity();
    return !state.stamped || static_cast<uint32_t>(nowMs - state.lastMs) >= ms;
}

// Stamps with clock() when it goes out of scope: at every return of the src
// call it guards.
class LoopActivityStampOnExit
{
public:
    explicit LoopActivityStampOnExit(uint32_t (*clock)()) : clock_(clock) {}
    ~LoopActivityStampOnExit() { noteLoopActivity(clock_()); }

private:
    LoopActivityStampOnExit(const LoopActivityStampOnExit &);
    LoopActivityStampOnExit &operator=(const LoopActivityStampOnExit &);

    uint32_t (*clock_)();
};
