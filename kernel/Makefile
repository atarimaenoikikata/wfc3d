#
# Build GPC software kernel and host-side helpers.
#
.PHONY: all clean

all: sw-kernel-app

sw-kernel-app:
	make -C sw-kernel-lib
	make -C sw-kernel

clean:
	make -C sw-kernel clean
	make -C sw-kernel-lib clean
