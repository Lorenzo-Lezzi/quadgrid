## OVERRIDE THE FLAGS THAT ARE NOT SUITABLE FOR YOUR MACHINE (DEFAULTS ARE DEFINED BELOW) :
## CXX      =
## CPPFLAGS =
## CXXFLAGS =

CXX = nvcc
CPPFLAGS ?= -I../../include -I../json/single_include/nlohmann/ -I../json/single_include
CXXFLAGS ?= -std=c++20 -O4 -arch=sm_89 -DNDEBUG -DUSE_THRUST --extended-lambda
QUADGRIDSRC ?= ../../src/particles.cpp

TARGET = simulazione

all: $(TARGET)

$(TARGET): tension_rif.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -x cu $(QUADGRIDSRC) tension_rif.cpp -o $(TARGET)

clean:
	$(RM) *.o $(TARGET) parallel_tensiontest_out
