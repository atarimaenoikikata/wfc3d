#ifndef DEF_HANDLERS_H_
#define DEF_HANDLERS_H_

#define DECLARE_EVENT_HANDLER(handler) \
            const unsigned int event_ ## handler =__LINE__; \
            void handler ();

#define __event__(handler) event_ ## handler

DECLARE_EVENT_HANDLER(run_range_demo);

#endif
