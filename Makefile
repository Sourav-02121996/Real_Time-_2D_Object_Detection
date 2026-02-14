CXX = clang++
CXXFLAGS = -std=c++17 -O2 -Wall -Iinclude $(shell pkg-config --cflags opencv4)
LDFLAGS = $(shell pkg-config --libs opencv4)

SRCDIR = src
OBJDIR = build

# Source files
SRCS = $(SRCDIR)/main.cpp \
       $(SRCDIR)/thresholding.cpp \
       $(SRCDIR)/morphology.cpp \
       $(SRCDIR)/segmentation.cpp \
       $(SRCDIR)/features.cpp \
       $(SRCDIR)/classifier.cpp \
       $(SRCDIR)/embedding.cpp \
       $(SRCDIR)/utils.cpp \
       utilities.cpp

OBJS = $(patsubst %.cpp,$(OBJDIR)/%.o,$(notdir $(SRCS)))

TARGET = objrec

all: dirs $(TARGET)

dirs:
	@mkdir -p $(OBJDIR) data assets

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(OBJDIR)/%.o: $(SRCDIR)/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJDIR)/utilities.o: utilities.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf $(OBJDIR) $(TARGET)

.PHONY: all clean dirs
