#pragma once

#include <stdint.h>

#include "../cli/actuator_calibration_command.h"
#include "../controller/board_role.h"
#include "actuator_constants.h"
#include "loop_activity.h"
#include "calibration_text_sink.h"
#include "robot_calibration.h"

// The sketch's calibration command glue, shared by arduino.ino and the host
// sim so that tests exercise the code the robot runs. `Board` is the board's
// own calibration: anything with isCalibrating(), startCalibration(passes, pwm)
// and abortCalibration(cause), i.e. ActuatorManager.

// FRONT leads; UNKNOWN is a leader on a single-board bench.
inline bool isCalibrationLeaderRole(BoardRole role)
{
    return role == ROLE_FRONT || role == ROLE_UNKNOWN;
}

// H, J, B and T stop calibration before they run: the leader's robot sequence
// (it sends H to the followers first), then this board's own pass. No-op when
// idle (a follower's robot sequence is always idle). The sketch calls this for
// every T, B, J and H line before it reads the rest of the line, so it is also
// where those lines feed the host watchdog (and an H re-arms it).
template <typename Board>
inline void abortBoardCalibrationForCommand(
    RobotCalibration &robot,
    RobotCalibrationHooks &hooks,
    Board &board,
    char command)
{
    board.noteHostCommand(command);
    // Where the leader sends its followers H when it refuses a line whole or
    // its watchdog stops the robot (ActuatorManager); nullptr on a follower.
    board.setFollowerLinks(hooks.followerLink(ROLE_LEFT), hooks.followerLink(ROLE_RIGHT));
    robot.abort(hooks, command);
    board.abortCalibration(command);
}

// The board index (0 FRONT, 1 LEFT, 2 RIGHT) whose legs a role drives;
// UNKNOWN (a single leader on the bench) drives FRONT's names.
inline uint8_t calibrationBoardIndex(BoardRole role)
{
    return role == ROLE_LEFT ? 1U : role == ROLE_RIGHT ? 2U : 0U;
}

// The leader relays `C <word>` to every follower link.
inline void relayCalibrationWordToFollowers(RobotCalibrationHooks &hooks, const char *flashLine)
{
    const BoardRole followers[] = {ROLE_LEFT, ROLE_RIGHT};
    for (const BoardRole follower : followers)
    {
        CalibrationTextSink *link = hooks.followerLink(follower);
        if (link == nullptr)
            continue;
        link->printFlash(flashLine);
        link->endLine();
    }
}

// C [ACTUATOR] [LEGS] [SEEK|SWEEP] [pwm] on a board with role `role`, after
// parsing. Every C line feeds the host watchdog. Invalid: "CAL ROBOT ERROR
// <usage>" on a leader, "CAL <ROLE> ERROR <usage>" on a follower; nothing
// moves. KeepAlive (C KA): nothing else on a follower; the leader relays it to
// its followers. WatchdogStatus (C WDOG): the board's WDOG line, and the
// leader relays it. Run: refused with "CAL ROBOT|<ROLE> ERROR watchdog
// stopped: send H first" while the watchdog is latched; else the leader starts
// the whole robot on the selected legs (which answers "CAL ROBOT BUSY" while
// one runs); a follower runs the passes on its selected legs, answers "CAL
// <ROLE> BUSY" while it is calibrating, or "CAL <ROLE> ERROR no leg of this
// board" for a leg list without one of its legs. Followers never forward
// calibration commands. PowerSensor is not handled here.
template <typename Board>
inline void dispatchActuatorCalibrationCommand(
    BoardRole role,
    ActuatorCalibrationCommandKind kind,
    const ActuatorCalibrationRequest &request,
    CalibrationTextSink &out,
    RobotCalibration &robot,
    RobotCalibrationHooks &hooks,
    Board &board)
{
    // A C line dispatched the command port's Stream timeout or more after
    // the board's last loop work had its read wait out that timeout: it may
    // have been cut short (a typed "C WDOG" read as "C", a bare C that runs
    // the whole robot). A run or a malformed line is refused whole: nothing
    // starts and nothing stops (a running calibration goes on). ERR, not a
    // CAL ROBOT line, so a host's calibration wait does not take it for the
    // run's end (host review round 2, A1). At most one such line per second.
    // A keep-alive or status query parsed whole (exactly "C KA" / "C WDOG")
    // has nothing to lose: it is only late (a V or a cut line ahead of it in
    // the batch), so it is accepted and relayed, and still feeds the
    // followers (host review round 3, A2).
    const bool late = isLoopActivityOlderThan(hooks.nowMs(), ACTUATOR_SERIAL_LINE_TIMEOUT_MS);
    const bool cutShort = late && kind != ActuatorCalibrationCommandKind::KeepAlive &&
        kind != ActuatorCalibrationCommandKind::WatchdogStatus;
    const uint32_t now = hooks.nowMs();
    RobotLoopActivityStamp stamp{hooks};
    const bool isLeader = isCalibrationLeaderRole(role);
    board.noteHostCommand('C');
    board.setFollowerLinks(hooks.followerLink(ROLE_LEFT), hooks.followerLink(ROLE_RIGHT));
    if (cutShort)
    {
        if (mayPrintCutShortCLine(now, ACTUATOR_T_REFUSED_LOG_INTERVAL_MS))
        {
            out.printFlash(KRABBY_FLASH_LITERAL("ERR C refused (line cut short): send each line in one write"));
            out.endLine();
        }
        return;
    }
    if (kind == ActuatorCalibrationCommandKind::KeepAlive)
    {
        if (isLeader)
            relayCalibrationWordToFollowers(hooks, KRABBY_FLASH_LITERAL("C KA"));
        return;
    }
    if (kind == ActuatorCalibrationCommandKind::WatchdogStatus)
    {
        board.printWatchdogStatus(out);
        if (isLeader)
            relayCalibrationWordToFollowers(hooks, KRABBY_FLASH_LITERAL("C WDOG"));
        return;
    }
    if (kind == ActuatorCalibrationCommandKind::Invalid)
    {
        out.printFlash(KRABBY_FLASH_LITERAL("CAL "));
        if (isLeader)
            out.printFlash(KRABBY_FLASH_LITERAL("ROBOT"));
        else
            out.printText(boardRoleLabel(role));
        out.printFlash(KRABBY_FLASH_LITERAL(" ERROR "));
        printActuatorCalibrationUsage(out);
        out.endLine();
        return;
    }
    if (kind != ActuatorCalibrationCommandKind::Run)
        return;

    if (board.isWatchdogStopped())
    {
        out.printFlash(KRABBY_FLASH_LITERAL("CAL "));
        if (isLeader)
            out.printFlash(KRABBY_FLASH_LITERAL("ROBOT"));
        else
            out.printText(boardRoleLabel(role));
        out.printFlash(KRABBY_FLASH_LITERAL(" ERROR watchdog stopped: send H first"));
        out.endLine();
        return;
    }
    const uint8_t boardLegs = calibrationBoardLegs(request.legMask, calibrationBoardIndex(role));
    if (isLeader)
    {
        // The robot's own legs on this board; robot.start runs only boards
        // with a selected leg.
        if (!robot.isActive())
            board.setCalibrationLegs(request.legMask == 0 ? 0 : boardLegs);
        robot.start(hooks, request.passes, request.pwm, request.legMask);
        return;
    }
    if (board.isCalibrating())
    {
        out.printFlash(KRABBY_FLASH_LITERAL("CAL "));
        out.printText(boardRoleLabel(role));
        out.printFlash(KRABBY_FLASH_LITERAL(" BUSY"));
        out.endLine();
        return;
    }
    if (request.legMask != 0 && boardLegs == 0)
    {
        out.printFlash(KRABBY_FLASH_LITERAL("CAL "));
        out.printText(boardRoleLabel(role));
        out.printFlash(KRABBY_FLASH_LITERAL(" ERROR no leg of this board"));
        out.endLine();
        return;
    }
    board.setCalibrationLegs(boardLegs);
    board.startCalibration(request.passes, request.pwm);
}

// Leader V: ask the followers for their versions only while no robot
// calibration runs. Asking blocks the loop for up to 300 ms per follower and
// reads the follower links outside the line forwarding, which can split or
// drop a follower's CAL line (and with it a PASS_DONE the robot waits for);
// during calibration the leader answers with its own version and "-" for each
// follower instead.
inline bool shouldQueryFollowerVersions(const RobotCalibration &robot)
{
    return !robot.isActive();
}
