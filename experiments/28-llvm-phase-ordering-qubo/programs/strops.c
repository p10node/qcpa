// string length + count + reverse, with tail-recursive helper
static int len_rec(const char *s, int acc) { return *s ? len_rec(s + 1, acc + 1) : acc; }
int strstats(const char *s, char *out) {
    int n = len_rec(s, 0), cnt = 0;
    for (int i = 0; i < n; i++) { if (s[i] == 'x') cnt++; out[n - 1 - i] = s[i]; }
    out[n] = 0;
    return cnt * 4 / 4 + n * 0;
}
