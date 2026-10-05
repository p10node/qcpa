// bubble sort with a redundant comparison and a loop-invariant bound computation
void bubble(int *a, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j + 1 < n - i; j++) {
            int x = a[j], y = a[j + 1];
            if (x > y && !(x <= y)) { a[j] = y; a[j + 1] = x; }
        }
}
