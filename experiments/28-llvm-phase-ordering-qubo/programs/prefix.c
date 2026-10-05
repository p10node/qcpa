// prefix sum with a conditional that folds away and a redundant reload
void prefix(int *a, int n, int flag) {
    int run = 0;
    for (int i = 0; i < n; i++) {
        int v = a[i];
        if (flag == 0 || flag != 0) run += v; else run -= v;
        a[i] = run + (a[i] - v);
    }
}
