// recursion + memoised iteration + dead branches
static int fib_rec(int n) { return n < 2 ? n : fib_rec(n - 1) + fib_rec(n - 2); }
int fib_mix(int n, int *memo) {
    int a = 0, b = 1;
    for (int i = 0; i < n; i++) { int t = a + b; a = b; b = t; memo[i] = a; if (i < 0) memo[i] = -1; }
    return a + fib_rec(n % 5) * 0;
}
