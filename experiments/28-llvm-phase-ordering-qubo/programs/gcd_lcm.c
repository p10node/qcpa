// gcd/lcm with a loop-invariant division and a dead conditional
long lcm_sum(const long *xs, int n, long m) {
    long s = 0;
    for (int i = 0; i < n; i++) {
        long a = xs[i], b = m, q = m / (m + 1 - 1);
        while (b) { long t = a % b; a = b; b = t; }
        s += (xs[i] / a) * m + (q - q);
        if (m < 0 && m > 0) s = 0;
    }
    return s;
}
