#
# Build GPC software kernel and host-side helpers.
#
.PHONY: all clean

ifdef PROFILE
PROFILES = $(PROFILE)
else
PROFILES = full wfc wfc_canopy hier hybrid hybrid_canopy primitives primitives_canopy pruned pruned_canopy layers morton graph percolation regions
endif

all: sw-kernel-app

sw-kernel-app:
	make -C sw-kernel-lib
	for p in $(PROFILES); do \
		make -C sw-kernel PROFILE=$$p || exit 1; \
	done
	if [ -f sw-kernel/sw_kernel_full.rawbinary ]; then \
		cp sw-kernel/sw_kernel_full.rawbinary sw-kernel/sw_kernel.rawbinary; \
	fi

clean:
	for p in $(PROFILES); do \
		make -C sw-kernel PROFILE=$$p clean || exit 1; \
	done
	rm -rf sw-kernel/obj
	rm -f sw-kernel/sw_kernel.rawbinary sw-kernel/sw_kernel*.elf \
		sw-kernel/sw_kernel*.dump sw-kernel/sw_kernel*.rawbinary \
		sw-kernel/*.map
	make -C sw-kernel-lib clean
