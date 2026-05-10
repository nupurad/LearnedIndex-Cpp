package com.learnedindex;

public final class BPlusTree implements Index {

    public static final int DEFAULT_ORDER = 256;

    private final int order;
    private Node root;
    private long leafCount;
    private long internalCount;

    public BPlusTree() {
        this(DEFAULT_ORDER);
    }

    public BPlusTree(int order) {
        if (order < 4) {
            throw new IllegalArgumentException(
                    "order must be >= 4, got " + order);
        }
        this.order = order;
    }

    @Override
    public void build(long[] sortedKeys) {
        if (sortedKeys == null || sortedKeys.length == 0) {
            throw new IllegalArgumentException("sortedKeys must be non-empty");
        }
        final int n = sortedKeys.length;
        final int leafCap = order - 1;

        int numLeaves = (n + leafCap - 1) / leafCap;
        Node[] currentLevel = new Node[numLeaves];
        for (int li = 0; li < numLeaves; li++) {
            int from = li * leafCap;
            int to = Math.min(from + leafCap, n);
            int count = to - from;

            LeafNode leaf = new LeafNode(leafCap);
            System.arraycopy(sortedKeys, from, leaf.keys, 0, count);
            for (int i = 0; i < count; i++) {
                leaf.values[i] = from + i;
            }
            leaf.numKeys = count;
            currentLevel[li] = leaf;
        }
        leafCount = numLeaves;

        internalCount = 0;
        while (currentLevel.length > 1) {
            int childrenPerParent = order;
            int numParents =
                    (currentLevel.length + childrenPerParent - 1)
                            / childrenPerParent;
            Node[] nextLevel = new Node[numParents];

            for (int pi = 0; pi < numParents; pi++) {
                int from = pi * childrenPerParent;
                int to = Math.min(from + childrenPerParent, currentLevel.length);
                int childCount = to - from;

                InternalNode parent = new InternalNode(order);
                for (int c = 0; c < childCount; c++) {
                    parent.children[c] = currentLevel[from + c];
                    if (c > 0) {
                        parent.keys[c - 1] = currentLevel[from + c].firstKey();
                    }
                }
                parent.numChildren = childCount;
                parent.numKeys = childCount - 1;
                nextLevel[pi] = parent;
                internalCount++;
            }
            currentLevel = nextLevel;
        }
        this.root = currentLevel[0];
    }

    @Override
    public int lookup(long key) {
        Node node = root;

        while (node instanceof InternalNode) {
            InternalNode in = (InternalNode) node;
            int childIdx = upperBound(in.keys, in.numKeys, key);
            node = in.children[childIdx];
        }

        LeafNode leaf = (LeafNode) node;
        int pos = exactBinarySearch(leaf.keys, leaf.numKeys, key);
        if (pos < 0) return -1;
        return leaf.values[pos];
    }

    private static int upperBound(long[] keys, int numKeys, long target) {
        int lo = 0;
        int hi = numKeys;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (keys[mid] <= target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    private static int exactBinarySearch(long[] keys, int numKeys, long target) {
        int lo = 0;
        int hi = numKeys - 1;
        while (lo <= hi) {
            int mid = (lo + hi) >>> 1;
            long midVal = keys[mid];
            if (midVal < target) {
                lo = mid + 1;
            } else if (midVal > target) {
                hi = mid - 1;
            } else {
                return mid;
            }
        }
        return -1;
    }

    @Override
    public String name() {
        return String.format("BPlusTree(order=%d)", order);
    }

    @Override
    public long estimatedMemoryBytes() {
        long perLeaf = 72L + 12L * (order - 1);
        long perInternal = 40L + 16L + 8L * (order - 1) + 16L + 4L * order;
        return leafCount * perLeaf + internalCount * perInternal;
    }

    private static abstract class Node {
        abstract long firstKey();
    }

    private static final class InternalNode extends Node {
        final long[] keys;
        final Node[] children;
        int numKeys;
        int numChildren;

        InternalNode(int order) {
            this.keys = new long[order - 1];
            this.children = new Node[order];
        }

        @Override
        long firstKey() {
            Node n = children[0];
            while (n instanceof InternalNode) {
                n = ((InternalNode) n).children[0];
            }
            return ((LeafNode) n).keys[0];
        }
    }

    private static final class LeafNode extends Node {
        final long[] keys;
        final int[] values;
        int numKeys;

        LeafNode(int capacity) {
            this.keys = new long[capacity];
            this.values = new int[capacity];
        }

        @Override
        long firstKey() {
            return keys[0];
        }
    }
}
