// fw3 DECISIONS.md D8/D9: before/after numbers for the T law. Not part of any build;
// see tlaw_results.txt for how it was compiled and run (native, against the test fakes).
// Before/after numbers for the fw3 T law: compiled once against the base
// (9922c9e3) actuator_manager.h and once against the fw3 one.
#include "actuator_manager.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace fakeArduino { uint32_t now; int modes[32], digital[32], pwm[32], analog[32]; std::deque<int> readings[32]; std::vector<Event> events; }
Print Serial;
FakeEEPROM EEPROM;
int32_t g_count[6];
int32_t hallHwGetEdgeCount(uint8_t slot) { return g_count[slot]; }
bool hallHwHasQuadrature() { return true; }
using namespace fakeArduino;

struct Plant {
    double x = 0, v = 0; bool moving = false; int breakaway = 45, hold = 30; double tau = 0.155, maxCoast = 17, fixedCoast = -1;
    double coastLeft = 0; int coastSign = 0; bool stuck = false; int starts = 0, reversals = 0, lastSign = 0;
    void step(int s, bool en, uint32_t dtMs) {
        double dt = dtMs / 1000.0; int m = en ? std::abs(s) : 0; int sign = s > 0 ? 1 : -1;
        if (!stuck && m > 0 && m >= (moving ? hold : breakaway)) {
            if (!moving) { ++starts; if (lastSign && sign != lastSign) ++reversals; lastSign = sign; }
            moving = true; coastLeft = 0; v = sign * (m - hold + 10); x += v * dt; return; }
        if (moving) { moving = false; coastSign = v > 0 ? 1 : -1; coastLeft = fixedCoast >= 0 ? fixedCoast : std::min(maxCoast, std::fabs(v) * tau); v = 0; }
        if (coastLeft > 0) { double st = std::min(coastLeft, std::max(1.0, coastLeft) * dt / 0.1); x += coastSign * st; coastLeft -= st; }
    }
};

LinearActuator *makeHall() {
    g_count[0] = 0;
    LinearActuator *a = new LinearActuator("FLHL", 0, 1, 2, 3, 4, 0);
    a->init();
    a->setControlConfig(LinearActuator::ControlConfig(5, 10, 20, 10, 2.0f));
    a->setSensor(JointSensor::Hall); a->setHome(); a->minStop = 0; a->maxStop = 1069; a->encFlags |= ACTUATOR_FLAG_LIMITS_VALID;
    return a;
}
int driven() { return digital[2] ? pwm[0] - pwm[1] : 0; }
float frac(int e) { return (e + 0.5f) / 1069.0f; }

// Runs until ms or the target stops; returns time of stop (0: none). trace every 50 ms.
uint32_t run(LinearActuator &a, Plant &p, uint32_t loopMs, uint32_t ms, std::vector<std::pair<uint32_t,int>> *trace = nullptr) {
    uint32_t start = now;
    for (uint32_t t = 0; t < ms; t += loopMs) {
        now += loopMs; p.step(driven(), digital[2] != 0, loopMs); g_count[0] = -(int32_t)std::lround(p.x); a.update();
        if (trace) trace->push_back({now - start, a.currentPwm});
        if (!a.hasTarget) return now - start;
    }
    return 0;
}

int main() {
    printf("== stuck joint (T lead 600 from rest): PWM over time, ERR STALL trip\n");
    for (uint32_t loop : {10u, 30u, 50u}) {
        now = 1000; LinearActuator *a = makeHall(); Plant p; p.stuck = true;
        a->setTarget(frac(600)); std::vector<std::pair<uint32_t,int>> tr;
        uint32_t trip = run(*a, p, loop, 4000, &tr);
        auto pwmAt = [&](uint32_t ms) { int v = 0; for (auto &s : tr) if (s.first <= ms) v = s.second; return v; };
        printf("loop %2u ms: PWM@100ms %3d @200 %3d @300 %3d @600 %3d @1000 %3d; trip %u ms, ERR_STALL %d\n", loop,
               pwmAt(100), pwmAt(200), pwmAt(300), pwmAt(600), pwmAt(1000), trip, (a->encFlags & ACTUATOR_FLAG_ERR_STALL) ? 1 : 0);
        delete a;
    }
    printf("== loaded breakaway (needs PWM B to move, hold 60; lead 150)\n");
    for (int b : {110, 130}) for (uint32_t loop : {10u, 50u}) {
        now = 5000; LinearActuator *a = makeHall(); Plant p; p.x = 400; p.breakaway = b; p.hold = 60; g_count[0] = -400;
        a->setTarget(frac(550)); std::vector<std::pair<uint32_t,int>> tr;
        run(*a, p, loop, 4000, &tr);
        uint32_t at = 0; for (auto &s : tr) if (!at && s.second >= b) at = s.first;
        printf("breakaway %d loop %2u: PWM reaches %d at %u ms; moved %d starts %d; ERR_STALL %d; x %.0f\n", b, loop, b, at,
               p.starts > 0, p.starts, (a->encFlags & ACTUATOR_FLAG_ERR_STALL) ? 1 : 0, p.x);
        delete a;
    }
    printf("== small errors in the air (breakaway 40/50/59, hold breakaway-15), 10 ms loop: final |error| (max over 8..59)\n");
    for (int b : {40, 50, 59}) {
        double worst = 0; int worstE = 0, maxRev = 0; int unfixed = 0;
        for (int e = 8; e < 60; e += 1) for (int sg : {1, -1}) {
            now = 0; LinearActuator *a = makeHall(); Plant p; p.x = 500; p.breakaway = b; p.hold = b - 15; g_count[0] = -500;
            a->setTarget(frac(500 + sg * e)); int target = a->currentTarget; run(*a, p, 10, 5000);
            double err = std::fabs(p.x - target); if (err > worst) { worst = err; worstE = sg * e; }
            if (err >= 8) ++unfixed; maxRev = std::max(maxRev, p.reversals); delete a; }
        printf("breakaway %d: worst final |error| %.1f (start error %d), %d of 104 left >= 8, max reversals %d\n", b, worst, worstE, unfixed, maxRev);
    }
    printf("== limit cycle (breakaway 45 hold 30), errors 8..300, 10 s: starts, reversals, PWM nonzero after 5 s\n");
    for (double fc : {-1.0, 9.0, 17.0}) {
        int maxStarts = 0, maxRev = 0, cyc = 0; double worst = 0;
        for (int e : {8, 12, 20, 30, 45, 59, 80, 120, 300}) {
            now = 0; LinearActuator *a = makeHall(); Plant p; p.x = 400; p.fixedCoast = fc; g_count[0] = -400;
            a->setTarget(frac(400 + e)); std::vector<std::pair<uint32_t,int>> tr; run(*a, p, 10, 10000, &tr);
            for (auto &s : tr) if (s.first > 5000 && s.second != 0) { ++cyc; break; }
            maxStarts = std::max(maxStarts, p.starts); maxRev = std::max(maxRev, p.reversals);
            worst = std::max(worst, std::fabs(p.x - a->currentTarget)); delete a; }
        printf("coast %s: max starts %d, max reversals %d, runs still driving after 5 s %d, worst final |error| %.1f\n",
               fc < 0 ? "min(17, 0.155 v)" : (fc == 9.0 ? "fixed 9" : "fixed 17"), maxStarts, maxRev, cyc, worst);
    }
    printf("== C6 sag on a loaded held joint (breakaway 100 hold 60): outcome\n");
    for (int sag : {9, 12, 20, 33}) {
        now = 0; LinearActuator *a = makeHall(); Plant p; p.x = 600; p.breakaway = 100; p.hold = 60; g_count[0] = -600;
        a->setTarget(frac(600)); run(*a, p, 10, 500); p.x -= sag;
        std::vector<std::pair<uint32_t,int>> tr; uint32_t stop = run(*a, p, 10, 6000, &tr);
        int peak = 0; for (auto &s : tr) peak = std::max(peak, std::abs(s.second));
        printf("sag %2d: stop at %u ms after the sag (0 = still holding/driving), peak PWM %d, ERR_STALL %d, homed %d, hasTarget %d, x %.0f\n",
               sag, stop, peak, (a->encFlags & ACTUATOR_FLAG_ERR_STALL) ? 1 : 0, (a->encFlags & ACTUATOR_FLAG_HOMED) ? 1 : 0, a->hasTarget, p.x);
        delete a;
    }
    return 0;
}
