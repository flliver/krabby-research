#pragma once

// CI generates compiler flags to override these — do not edit by hand.
// Local/development builds get the "dev-local" defaults.
//
// A tagged hex (firmware/fixround-outputs/*/MANIFEST.md) is built with a
// temporary copy of this file: three defines (KRABBY_FW_VERSION,
// KRABBY_FW_BRANCH, KRABBY_FW_COMMIT_ID) followed by this file's contents, so
// the pin-revision logic below survives.
#include "board_pins.h"

#ifndef KRABBY_FW_VERSION
#define KRABBY_FW_VERSION "dev-local"
#endif
#ifndef KRABBY_FW_BRANCH
#define KRABBY_FW_BRANCH "dev-local"
#endif

// F8 (fw3): the pin revision rides in VER's commit token, "<commit>-REV3", so
// V tells a Rev 2 hex from a Rev 3 one while the version token stays exactly
// the tag (hosts match it exactly, and the commit token by prefix). A build
// that defines KRABBY_FW_COMMIT itself (older CI flags) keeps it as given.
#define KRABBY_FW_STRINGIFY_(value) #value
#define KRABBY_FW_STRINGIFY(value) KRABBY_FW_STRINGIFY_(value)
#define KRABBY_FW_PIN_TAG "REV" KRABBY_FW_STRINGIFY(KRABBY_PIN_REV)
#ifndef KRABBY_FW_COMMIT
#ifndef KRABBY_FW_COMMIT_ID
#define KRABBY_FW_COMMIT_ID "dev-local"
#endif
#define KRABBY_FW_COMMIT KRABBY_FW_COMMIT_ID "-" KRABBY_FW_PIN_TAG
#endif
