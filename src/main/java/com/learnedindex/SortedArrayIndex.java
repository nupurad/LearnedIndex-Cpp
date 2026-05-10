package com.learnedindex;

import java.util.Arrays;

public final class SortedArrayIndex implements Index {

    private long[] keys;

    @Override
    public void build(long[] sortedKeys) {
        if (sortedKeys == null || sortedKeys.length == 0) {
            throw new IllegalArgumentException("sortedKeys must be non-empty");
        }
        this.keys = sortedKeys;
    }

    @Override
    public int lookup(long key) {
        int idx = Arrays.binarySearch(keys, key);
        return idx >= 0 ? idx : -1;
    }

    @Override
    public String name() {
        return "SortedArrayBinarySearch";
    }

    @Override
    public long estimatedMemoryBytes() {
        return 0L;
    }
}
