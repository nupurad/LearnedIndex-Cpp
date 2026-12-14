// Minimal consumer of the installed C++ library.
#include <cstdio>

#include "learnedindex/learnedindex.h"

int main() {
  const auto keys = learnedindex::data::sequential(10'000, 0);
  learnedindex::SPlusTree tree;
  tree.build(keys);
  const learnedindex::Position p = tree.lookup(4321);
  std::printf("C++ consumer: position %d (expected 4321)\n", p);
  return p == 4321 ? 0 : 1;
}
