# LearnedIndex

A Java implementation of the **Recursive Model Index (RMI)** from
Kraska et al., *"The Case for Learned Index Structures"* (SIGMOD 2018),
benchmarked against three traditional index implementations on
synthetic key distributions.

The thesis: a B-tree is just a function `key -> position`, and you can
train an actual model to do that. On read-only sorted integer data, a
two-stage RMI delivers large lookup speedups and order-of-magnitude
memory reduction compared to standard balanced-tree indexes.

