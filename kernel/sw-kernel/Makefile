SW_KERNEL_LIB_DIR = ../sw-kernel-lib
AUX_INCLUDE = -I../include

# Kernel image profiles.  Each profile compiles only the modules it needs;
# keep the names and module sets in sync with wfc3d/profiles.py.
PROFILE ?= full
TARGET = sw_kernel_$(PROFILE).rawbinary sw_kernel_$(PROFILE).dump
# Profile-specific object directory: the same sources are compiled with
# different module defines for each image.
OBJ_DIR = obj/$(PROFILE)
include $(SW_KERNEL_LIB_DIR)/default.mk

ifeq ($(PROFILE),full)
PROFILE_DEFS = -DMOD_WFC -DMOD_WFC_HIER -DMOD_CANOPY -DMOD_LAYERS -DMOD_EMIT_WFC \
               -DMOD_EMIT_CANOPY -DMOD_PRIMITIVES -DMOD_PRUNE -DMOD_MORTON
else ifeq ($(PROFILE),wfc)
PROFILE_DEFS = -DMOD_WFC
else ifeq ($(PROFILE),hier)
PROFILE_DEFS = -DMOD_WFC -DMOD_WFC_HIER
else ifeq ($(PROFILE),wfc_canopy)
PROFILE_DEFS = -DMOD_WFC -DMOD_CANOPY
else ifeq ($(PROFILE),hybrid)
PROFILE_DEFS = -DMOD_WFC -DMOD_LAYERS -DMOD_EMIT_WFC
else ifeq ($(PROFILE),hybrid_canopy)
PROFILE_DEFS = -DMOD_WFC -DMOD_CANOPY -DMOD_LAYERS -DMOD_EMIT_WFC \
               -DMOD_EMIT_CANOPY
else ifeq ($(PROFILE),primitives)
PROFILE_DEFS = -DMOD_LAYERS -DMOD_PRIMITIVES
else ifeq ($(PROFILE),primitives_canopy)
PROFILE_DEFS = -DMOD_LAYERS -DMOD_PRIMITIVES -DMOD_CANOPY -DMOD_EMIT_CANOPY
else ifeq ($(PROFILE),pruned)
PROFILE_DEFS = -DMOD_LAYERS -DMOD_PRIMITIVES -DMOD_PRUNE
else ifeq ($(PROFILE),pruned_canopy)
PROFILE_DEFS = -DMOD_LAYERS -DMOD_PRIMITIVES -DMOD_PRUNE -DMOD_CANOPY -DMOD_EMIT_CANOPY
else ifeq ($(PROFILE),layers)
PROFILE_DEFS = -DMOD_LAYERS
else ifeq ($(PROFILE),morton)
PROFILE_DEFS = -DMOD_LAYERS -DMOD_MORTON
else ifeq ($(PROFILE),graph)
PROFILE_DEFS = -DMOD_LAYERS -DMOD_MORTON -DMOD_GRAPH
else ifeq ($(PROFILE),percolation)
PROFILE_DEFS = -DMOD_LAYERS -DMOD_MORTON -DMOD_PERC
else ifeq ($(PROFILE),regions)
PROFILE_DEFS = -DMOD_LAYERS -DMOD_MORTON -DMOD_REGIONS
else
$(error unknown PROFILE '$(PROFILE)')
endif

CXXFLAGS += $(PROFILE_DEFS)
CFLAGS += $(PROFILE_DEFS)
