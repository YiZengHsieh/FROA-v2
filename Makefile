# ARCH selects the CPU type; README.md names the values that reproduce the stored runs bit for bit
ARCH ?= native
CXXFLAGS = -O3 -march=$(ARCH) -std=c++17 -w
SRC = src/main.cpp src/optimizers.hpp src/dispatch_data.hpp src/wind.hpp
all: bench17 bench22 bench_omp bench17x bench22x
bench17: $(SRC)
	$(CXX) $(CXXFLAGS) -Isrc -Ithird_party/cec2017 src/main.cpp -o $@
bench22: $(SRC)
	$(CXX) $(CXXFLAGS) -DCEC22 -Isrc -Ithird_party/cec2022 src/main.cpp -o $@
bench_omp: $(SRC)
	$(CXX) $(CXXFLAGS) -fopenmp -Isrc -Ithird_party/cec2017 src/main.cpp -o $@
bench17x: $(SRC)
	$(CXX) $(CXXFLAGS) -DEXT -Isrc -Ithird_party/cec2017 src/main.cpp -o $@
bench22x: $(SRC)
	$(CXX) $(CXXFLAGS) -DEXT -DCEC22 -Isrc -Ithird_party/cec2022 src/main.cpp -o $@
