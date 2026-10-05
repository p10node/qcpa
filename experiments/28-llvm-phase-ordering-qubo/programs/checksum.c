// Adler-like checksum with modulo strength reduction opportunities and a redundant branch
unsigned adler(const unsigned char *p, int n) {
    unsigned a = 1, b = 0;
    for (int i = 0; i < n; i++) {
        a = (a + p[i]) % 65521u;
        b = (b + a) % 65521u;
        if (a > 65521u) a -= 65521u;
        if (b >= 0u) b = b * 1u;
    }
    return (b << 16) | a;
}
