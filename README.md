# mini-projects

A curated, growing collection of small, **finished** engineering mini-projects — each one
self-contained, typed and tested. A new one is added every few days, spanning algorithms and
data structures, ML/DS, NLP, data engineering, and developer tooling.

Every project lives in its own folder under [`projects/`](projects) as a standalone
[uv](https://docs.astral.sh/uv/) project with the same quality bar (ruff + mypy `--strict` +
pytest). CI runs each project's checks on every push, so everything here stays green.

## Projects

| Date | Project | Description |
|---|---|---|
| 2026-12-26 | [heap-sort](projects/2026-12-26-heap-sort) | Heap sort algorithm with guaranteed O(n log n) complexity |
| 2026-12-23 | [max-subarray](projects/2026-12-23-max-subarray) | Maximum sum contiguous subarray using Kadane's algorithm |
| 2026-12-21 | [merge-sort](projects/2026-12-21-merge-sort) | Stable divide-and-conquer sorting with guaranteed O(n log n) complexity |
| 2026-12-19 | [deque](projects/2026-12-19-deque) | Double-ended queue with O(1) push, pop, and peek on both ends |
| 2026-12-16 | [majority-element](projects/2026-12-16-majority-element) | Boyer-Moore majority voting for finding dominant elements |
| 2026-12-14 | [min-window-substring](projects/2026-12-14-min-window-substring) | Find minimum window substring containing all pattern characters |
| 2026-12-12 | [coin-change](projects/2026-12-12-coin-change) | Minimum coin change solver with dynamic programming |
| 2026-12-09 | [merge-intervals](projects/2026-12-09-merge-intervals) | Merge overlapping intervals with sorting and linear sweep |
| 2026-12-07 | [minimum-spanning-tree](projects/2026-12-07-minimum-spanning-tree) | Minimum spanning tree using Kruskal's algorithm with Union-Find |
| 2026-12-05 | [decision-tree](projects/2026-12-05-decision-tree) | Decision tree classifier with entropy-based information gain splitting |
| 2026-12-02 | [bitset](projects/2026-12-02-bitset) | Space-efficient bit vector for set operations and membership testing |
| 2026-11-30 | [sliding-window-max](projects/2026-11-30-sliding-window-max) | Sliding window maximum using deque with O(n) time complexity |
| 2026-11-28 | [astar](projects/2026-11-28-astar) | A* pathfinding algorithm with customizable heuristics and graph support |
| 2026-11-25 | [naive-bayes](projects/2026-11-25-naive-bayes) | Gaussian Naive Bayes classifier for binary and multiclass classification |
| 2026-11-23 | [graph-traversal](projects/2026-11-23-graph-traversal) | BFS and DFS graph traversal, path finding, and connected components |
| 2026-11-21 | [convex-hull](projects/2026-11-21-convex-hull) | Graham scan algorithm for convex hull computation |
| 2026-11-18 | [prime-sieve](projects/2026-11-18-prime-sieve) | Sieve of Eratosthenes for prime enumeration, primality testing, and factorization |
| 2026-11-16 | [knapsack](projects/2026-11-16-knapsack) | 0/1 knapsack solver with dynamic programming and item backtracking |
| 2026-11-14 | [fraction-arithmetic](projects/2026-11-14-fraction-arithmetic) | Immutable rational numbers with automatic simplification and arithmetic operations |
| 2026-11-11 | [tarjan-scc](projects/2026-11-11-tarjan-scc) | Tarjan's algorithm for finding strongly connected components in directed graphs |
| 2026-11-09 | [quicksort](projects/2026-11-09-quicksort) | Quicksort with Lomuto partitioning and median-of-three pivot selection |
| 2026-11-07 | [lis](projects/2026-11-07-lis) | Longest increasing subsequence solver with O(n log n) dynamic programming |
| 2026-11-04 | [segment-tree](projects/2026-11-04-segment-tree) | Segment tree for efficient range minimum queries and point updates |
| 2026-11-02 | [rabin-karp](projects/2026-11-02-rabin-karp) | Rolling hash substring matching with Rabin-Karp algorithm |
| 2026-10-31 | [binary-search-tree](projects/2026-10-31-binary-search-tree) | Self-balancing binary search tree with insert, search, delete, and traversal |
| 2026-10-28 | [kmp](projects/2026-10-28-kmp) | Knuth-Morris-Pratt string pattern matching with failure function |
| 2026-10-26 | [markov-chain](projects/2026-10-26-markov-chain) | Markov chain text generator with variable-order models |
| 2026-10-24 | [skip-list](projects/2026-10-24-skip-list) | Probabilistic data structure with O(log n) search, insert, and delete |
| 2026-10-21 | [topological-sort](projects/2026-10-21-topological-sort) | Topological sorting of directed acyclic graphs using Kahn's algorithm |
| 2026-10-19 | [dijkstra](projects/2026-10-19-dijkstra) | Dijkstra's algorithm for shortest paths in weighted graphs |
| 2026-10-17 | [fenwick-tree](projects/2026-10-17-fenwick-tree) | Fenwick tree for efficient range sum queries and point updates |
| 2026-10-14 | [consistent-hashing](projects/2026-10-14-consistent-hashing) | Consistent hashing for distributed caching and load balancing |
| 2026-10-12 | [lcs](projects/2026-10-12-lcs) | Longest common subsequence using dynamic programming |
| 2026-10-10 | [quantile-estimator](projects/2026-10-10-quantile-estimator) | Streaming quantile estimation using reservoir sampling |
| 2026-10-07 | [soundex](projects/2026-10-07-soundex) | Soundex phonetic algorithm for fuzzy string matching |
| 2026-10-05 | [ngram-model](projects/2026-10-05-ngram-model) | N-gram language model for text analysis and prediction |
| 2026-10-03 | [tokenizer](projects/2026-10-03-tokenizer) | Flexible text tokenizer with whitespace, punctuation, regex, and camelCase strategies |
| 2026-09-30 | [classification-metrics](projects/2026-09-30-classification-metrics) | Precision, recall, F1, ROC-AUC, and confusion matrix for binary classification |
| 2026-09-28 | [expr-eval](projects/2026-09-28-expr-eval) | Recursive descent parser and evaluator for arithmetic expressions |
| 2026-09-26 | [knn-classifier](projects/2026-09-26-knn-classifier) | K-nearest neighbors classifier with Euclidean distance and majority voting |
| 2026-09-23 | [huffman-coding](projects/2026-09-23-huffman-coding) | Huffman coding for lossless data compression with variable-length prefix codes |
| 2026-09-21 | [pca](projects/2026-09-21-pca) | Principal component analysis for dimensionality reduction |
| 2026-09-16 | [logistic-regression](projects/2026-09-16-logistic-regression) | Binary logistic regression with gradient descent optimization |
| 2026-09-14 | [linear-regression](projects/2026-09-14-linear-regression) | Simple linear regression with fitted line prediction and R² evaluation |
| 2026-09-12 | [trie](projects/2026-09-12-trie) | Prefix tree for efficient string storage, search, and autocomplete |
| 2026-09-09 | [json-schema-validator](projects/2026-09-09-json-schema-validator) | Strict JSON schema validator with type checking and detailed error reporting |
| 2026-09-07 | [min-heap](projects/2026-09-07-min-heap) | Binary min-heap with O(log n) push and pop operations |
| 2026-09-05 | [running-stats](projects/2026-09-05-running-stats) | Streaming mean and variance using Welford's algorithm |
| 2026-09-02 | [bloom-filter](projects/2026-09-02-bloom-filter) | Space-efficient Bloom filter for probabilistic set membership testing |
| 2026-08-31 | [tfidf](projects/2026-08-31-tfidf) | TF-IDF (term frequency–inverse document frequency) vectorizer |
| 2026-08-29 | [kmeans](projects/2026-08-29-kmeans) | K-means clustering from scratch with k-means++ initialization |
| 2026-08-26 | [reservoir-sampling](projects/2026-08-26-reservoir-sampling) | Select k random items from a stream in a single pass (Algorithm R) |
| 2026-08-24 | [edit-distance](projects/2026-08-24-edit-distance) | Levenshtein distance and fuzzy string matching |
| 2026-08-22 | [union-find](projects/2026-08-22-union-find) | Fast, typed union-find with path compression and union by rank |
| 2026-08-19 | [lru-cache](projects/2026-08-19-lru-cache) | Fast, typed LRU cache with O(1) get and put operations |
| 2026-08-16 | [cosine-topk](projects/2026-08-16-cosine-topk) | In-memory top-k vector similarity search (cosine), pure Python |
