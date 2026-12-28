CXX := /usr/bin/clang++
CXXFLAGS := -std=c++20 -O3 -march=native -fPIC -Wall -Wextra -Wno-unused-parameter -pthread
LDFLAGS := -shared -pthread
BUILD_DIR := build

TARGETS := $(BUILD_DIR)/libfill_holes.dylib $(BUILD_DIR)/libsurface_cover.dylib $(BUILD_DIR)/libuv_raster.dylib

all: $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libfill_holes.dylib: fill_holes_ext.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<

$(BUILD_DIR)/libsurface_cover.dylib: surface_cover_ext.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<

$(BUILD_DIR)/libuv_raster.dylib: uv_raster_ext.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
