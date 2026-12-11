#ifndef WFC3D_COMMON_DEFS_H_
#define WFC3D_COMMON_DEFS_H_

#include <stdint.h>

// Unique handler id = line number of the declaration below.
#define DECLARE_EVENT_HANDLER(handler) \
    const unsigned int event_ ## handler = __LINE__; \
    void handler ();
#define __event__(handler) event_ ## handler

#endif
