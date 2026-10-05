// binary search + insertion, with duplicated address computations
int bsearch_ins(int *a, int n, int key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) { int mid = lo + (hi - lo) / 2; int v = a[mid]; if (v == key) return mid; if (a[mid] < key) lo = mid + 1; else hi = mid - 1; }
    for (int i = n; i > lo; i--) a[i] = a[i - 1];
    a[lo] = key; return lo * 1 + 0;
}
