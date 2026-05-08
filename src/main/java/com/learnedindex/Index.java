package com.learnedindex;

public interface Index {

    void build(long[] sortedKeys);

    int lookup(long key);

    String name();

    long estimatedMemoryBytes();
}
