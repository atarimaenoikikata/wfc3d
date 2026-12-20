#ifndef IO_CTL_H
#define IO_CTL_H
#define IOC_MAGIC 'q'
#include <linux/ioctl.h>

//Chardev ioctl for gpc instances
#define CORE_COUNT 24
#define MAX_CARD_COUNT 4

//gpc states
#define gpc_init                     0
#define gpc_boot                     1
#define gpc_boot_ok                  2
#define gpc_boot_err                 3
#define gpc_ready                    4
#define gpc_busy                     5

struct rawbin_t
{
        int size;
        char *data;
};

#define GPC_REBOOT   _IOW(IOC_MAGIC, 1, struct rawbin_t)       //universal write operation to device IO port
#define GPC_IS_IDLE  _IOR(IOC_MAGIC, 2, bool*)                //universal read operation from IO port
#define GPC_START    _IOW(IOC_MAGIC, 3, unsigned long*)       //universal write operation to device IO port

//Chardev ioctl for info

struct lnh_nfo
{
        char is_present;
        char state;
        int dev_open;
        char mgmt_state;
        unsigned int structure_cardinality[8];
        unsigned char subtree_empty[8];
        unsigned char subtree_overflow[8];
        unsigned char subtree_structure[8];
};

// Структура для передачи информации о всех ядрах
struct lnh_nfo_all
{
    unsigned long long int token;
    struct lnh_nfo nfo[MAX_CARD_COUNT][CORE_COUNT];
};

#define INFO_READ_ALL    _IOR(IOC_MAGIC, 4, struct lnh_nfo_all)     // чтение информации о всех ядрах

//Chardev ioctl for info

//Internal gpc status for mgmt
#define mgmt_not_present        0 //GPC is not present
#define mgmt_released           1 //GPC core is ready for dev open
#define mgmt_allocated          2 //GPC core is leased for dev open
//Mgmt request status
#define mgmt_request_ok         0 //GPC allocated for user process
#define mgmt_request_err        1 //GPC not allocated

struct lnh_mgmt
{
        char status;
        unsigned long long int token;           //if status is MGMT_OK, returns random token for device leasing
        unsigned int minor;                     //return the minor of the leased device
};

#define MGMT_ALLOCATE      _IOW(IOC_MAGIC, 5, struct lnh_mgmt)     //universal mgmt request of device
#define MGMT_RELEASE       _IOW(IOC_MAGIC, 6, struct lnh_mgmt)     //universal mgmt request of device

#endif