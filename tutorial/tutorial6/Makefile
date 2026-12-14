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

$(TARGET): branching_finale_pacs.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -x cu $(QUADGRIDSRC) branching_finale_pacs.cpp -o $(TARGET)

clean:
	$(RM) *.o $(TARGET) parallel_branching_out
