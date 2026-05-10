package com.learnedindex;

import java.util.TreeMap;

public final class TreeMapIndex implements Index {

    private TreeMap<Long, Integer> tree;
    private long entryCount;

    @Override
    public void build(long[] sortedKeys) {
        if (sortedKeys == null || sortedKeys.length == 0) {
            throw new IllegalArgumentException("sortedKeys must be non-empty");
        }
        tree = new TreeMap<>();
        for (int i = 0; i < sortedKeys.length; i++) {
            tree.put(sortedKeys[i], i);
        }
        entryCount = sortedKeys.length;
    }

    @Override
    public int lookup(long key) {
        Integer pos = tree.get(key);
        return pos == null ? -1 : pos;
    }

    @Override
    public String name() {
        return "java.util.TreeMap";
    }

    @Override
    public long estimatedMemoryBytes() {
        return entryCount * 88L + 64L;
    }
}
