
NVCC        = nvcc
NVCC_FLAGS  = -O3 -std=c++17 -Iinclude
LD_FLAGS    = -lcudart
EXE         = bin/ARTTV

OBJS        = obj/main.o obj/ART.o obj/support.o

# Target rules
objects = obj/main.o obj/ART.o obj/support.o
all: $(objects)
	$(NVCC) $(NVCC_FLAGS) $(EXTRA_NVCCFLAGS) $(GENCODE_FLAGS) $(objects) -o bin/ARTTV

obj/main.o: src/main.cu
	$(NVCC) -x cu $(NVCC_FLAGS) $(EXTRA_NVCCFLAGS) $(GENCODE_FLAGS) $(INCLUDES) -dc $< -o $@	
 
obj/%.o: src/%.cu
	$(NVCC) -x cu $(NVCC_FLAGS) $(EXTRA_NVCCFLAGS) $(GENCODE_FLAGS) $(INCLUDES) -dc $< -o $@

run: all
	./bin/ARTTV

clean:
	rm -vf obj/* bin/ARTTV
