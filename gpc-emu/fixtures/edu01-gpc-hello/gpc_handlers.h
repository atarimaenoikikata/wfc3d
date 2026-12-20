#ifndef EDU01_GPC_HANDLERS_H
#define EDU01_GPC_HANDLERS_H

#define DECLARE_EVENT_HANDLER(handler) \
    const unsigned int event_##handler = __LINE__; \
    void handler ();

#define __event__(handler) event_##handler

DECLARE_EVENT_HANDLER(echo_mq);

#endif
