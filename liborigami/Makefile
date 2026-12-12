CC = gcc
CFLAGS = -O2 -Wall -Wextra -Wpedantic -std=c11 -fPIC -Isrc
LDFLAGS = -shared -lm

SRCS = src/cadnano_parse.c src/lattice.c src/topology.c src/sim_prep.c src/cJSON.c
OBJS = $(SRCS:.c=.o)
TEST_SRCS = $(wildcard tests/test_*.c)
TEST_BINS = $(TEST_SRCS:.c=)

.PHONY: all clean test

all: liborigami.so

liborigami.so: $(OBJS)
	$(CC) $(LDFLAGS) -o $@ $^

src/%.o: src/%.c src/origami.h
	$(CC) $(CFLAGS) -c -o $@ $<

# Test binaries link statically against object files (not shared lib)
tests/test_%: tests/test_%.c $(OBJS)
	$(CC) $(CFLAGS) -o $@ $< $(OBJS) -lm

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do echo "=== $$t ==="; ./$$t || exit 1; done
	@echo "All tests passed."

clean:
	rm -f src/*.o liborigami.so tests/test_parse tests/test_topology tests/test_sim_prep
